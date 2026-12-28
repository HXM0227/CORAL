#!/usr/bin/env python3
"""Complete bc."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import io
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import field_residual as m
import train_ridge_encoder as hybrid
import train_c_ranker as ceval
import c_bounded as bounded
import c_ranking_loss as ranking

f,b,r,rt,st,n = m.f,m.b,m.r,m.rt,m.st,m.n
train,transfer,control,base,enc = m.train,m.transfer,m.control,m.base,m.enc
require = m.require
VERSION='CORAL-SystemResidual-BC-full'
PREFIX,STATUS='system_bc','complete_system_BC_full_development'
ARMS=('reference','contextual','contextual_zero_latent')
TASKS=('B','C')


def contextual_state(z, inputs):
    """Local, within-type deviation, Pack and Vehicle; no entity IDs/labels."""
    types, exists = inputs['entity_type'], inputs['entity_exists']
    relative = torch.zeros_like(z)
    for kind in range(5):
        members=(types==kind)&exists
        mean=(z*members[...,None]).sum(1)/members.sum(1).clamp(min=1)[:,None]
        relative += (z-mean[:,None])*members[...,None]
    groups=[]
    for kind in (n.PACK,n.VEHICLE):
        members=(types==kind)&exists
        groups.append(((z*members[...,None]).sum(1)/members.sum(1).clamp(min=1)[:,None])[:,None].expand_as(z))
    return torch.cat((z,relative,*groups),-1)*exists[...,None]


class ContextB(enc.FrozenHybridReadout):
    """Legal history mean + original linear head + field-specific context readout."""
    def __init__(self,encoder,models,use_latent=True):
        super().__init__(encoder,'B',models,True)
        self.use_latent=use_latent
        # Nonlinearity is on permitted fixed features, all head weights zero.
        self.head.context_weight=nn.Parameter(torch.zeros(len(n.FIELDS),4*encoder.width+enc.FEATURE_WIDTH,
                                                          device=next(encoder.parameters()).device))

    def forward(self,inputs,base=None):
        require(set(inputs)==n.INPUT_KEYS,'Only permitted B inputs')
        ids,exists=enc.field_ids(inputs),inputs['entity_exists']
        with torch.no_grad():
            state=self.encoder(inputs)
            z=state['encoded'][:,-1]
            if not self.use_latent: z=torch.zeros_like(z)
            context=torch.tanh(contextual_state(z,inputs))
            phi=state['statistics']
            stats=torch.asinh(self.head.prior.normalize(phi,ids).float())
            features=torch.cat((context[:,:,None].expand(-1,-1,n.CHANNELS,-1),stats),-1)
        correction=self.head.statistical_correction(phi,ids)+self.head.neural(z)
        correction=correction+(features*self.head.context_weight[ids.clamp(min=0)]).sum(-1)
        require(isinstance(base,torch.Tensor) and base.shape==correction.shape and base.device==correction.device
                and bool(torch.isfinite(base).all()),'B needs finite legal history base')
        return {'b':torch.where(exists[...,None],base.detach()+correction,0.)}


class ContextCHead(bounded.BoundedHead):
    def __init__(self,width,models,budget):
        super().__init__(width,models,budget)
        self.output=nn.Linear(2*enc.FEATURE_WIDTH+4*width+1,1,bias=False)
        nn.init.zeros_(self.output.weight)

    def correction(self,features,cells):
        raw=self.output(features).squeeze(-1).double()
        require(bool(torch.isfinite(raw).all()),'Nonfinite contextual C scores')
        half=self.pair_budget/2
        unit=raw/(half+raw.abs())
        delta=half*(unit-bounded.c.masked_mean(unit[...,None],cells).squeeze(-1))
        return torch.where(cells,delta,0.)


class ContextC(bounded.FrozenBoundedCRanker):
    def __init__(self,encoder,models,budget,use_latent=True):
        super().__init__(encoder,models,budget)
        self.use_latent=use_latent
        self.head=ContextCHead(encoder.width,models,budget).to(next(encoder.parameters()).device)

    def forward(self,inputs,base=None):
        require(set(inputs)==n.INPUT_KEYS,'Only permitted C inputs')
        with torch.no_grad():
            state=self.encoder(inputs)
            ids=enc.field_ids(inputs)
            phi=torch.asinh(self.head.prior.normalize(state['statistics'],ids).float()[...,:2,:].flatten(-2))
            z=state['encoded'][:,-1]
            if not self.use_latent: z=torch.zeros_like(z)
            prior,available=bounded.c.history_prior(inputs)
            features=torch.cat((phi,torch.tanh(contextual_state(z,inputs)),available.float()[...,None]),-1)
        cells=(inputs['entity_type']==n.CELL)&inputs['entity_exists']
        score=torch.where(cells,prior+self.head.correction(features,cells),0.)
        return {'c':score,'c_probability':torch.sigmoid(score+self.head.offset.double()).float()*cells,
                'prior_available':available}


def make_model(encoder,task,arm,models,pair_budget):
    require(task in TASKS and arm in ARMS,'Unknown task/arm')
    if task=='B':
        return (hybrid.make_readout(encoder,task,models,'statistics_neural') if arm=='reference' else
                ContextB(encoder,models,arm=='contextual'))
    return (bounded.FrozenBoundedCRanker(encoder,models,pair_budget) if arm=='reference' else
            ContextC(encoder,models,pair_budget,arm=='contextual'))


class Progress(m.cp.Progress):
    def __init__(self,steps,vehicles):
        super().__init__(0,steps,vehicles)
        self.limits={f'{task}/{arm}/{phase}':count for task in TASKS for arm in ARMS
                     for phase,count in (('zero',vehicles),('head',steps),('final',vehicles))}
        self.limits['commit']=1; self.done=dict.fromkeys(self.limits,0)
        self.active='B/reference'

    def write(self,text):
        self.pending+=text
        while '\n' in self.pending:
            line,self.pending=self.pending.split('\n',1)
            phase='head' if ' frozen head ' in line else 'zero' if ' zero validation ' in line else 'final' if ' final validation ' in line else None
            match=re.search(r' (\d+)/(\d+)(?: |$)',line)
            if phase and match:
                key=self.active+'/'+phase
                require(int(match[2])==self.limits[key],'Progress budget differs')
                self.update(key,int(match[1]),line[match.end():])
            elif line:
                self.stream.write(line+'\n'); self.stream.flush()
        return len(text)


@torch.no_grad()
def source_probe(model,task,examples):
    """Connectivity on fixed source examples; not proof of generalization gain."""
    device=next(model.parameters()).device
    rows=[]; model.eval()
    for example in examples:
        inputs,targets,history=st.collate([example])
        inputs=n.to_device(inputs,device); history=history.to(device)
        original=model(inputs,history)[task.lower()]
        def zero(module,args,state): return dict(state,encoded=torch.zeros_like(state['encoded']))
        hook=model.encoder.neural.register_forward_hook(zero)
        try: removed=model(inputs,history)[task.lower()]
        finally: hook.remove()
        mask=targets[task.lower()+'_mask'].to(device)
        require(bool(mask.any()),'No real source supervision for probe')
        change=float((original-removed)[mask].abs().max())
        require(bool(torch.isfinite(original[mask]).all()) and bool(torch.isfinite(removed[mask]).all()),'Nonfinite probe')
        rows.append(dict(vehicle_id=example['audit']['vehicle_id'],window_id=example['audit']['window_id'],change=change))
    maximum=max(x['change'] for x in rows)
    return dict(task=task,maximum_latent_zero_output_change=maximum,depends_on_shared_state=maximum>1e-12,
                scope='source_connectivity_not_validation_gain',rows=rows)


def reuse_zero(model,task,weight_sha,encoder_sha,folder,digest,ctx):
    """All trainable head parameters zero: exact legal mean/prior, same encoder.

    Rebind a verified full reference evaluation; never reuse final scores.
    """
    require(all(not bool(p.count_nonzero()) for p in model.head.parameters()),'Nonzero initial head')
    if task=='C': model.head.assert_initial()
    source=folder.parent/('reference_'+task)
    report_path=source/'validation/zero/validation_report.json'
    old=transfer.verify_validation(source,dict(path=report_path.relative_to(source).as_posix(),sha256=f.sha256(report_path)),ctx.archives)
    require(old['stage']=='zero' and old['task']==task and old['encoder_sha256']==encoder_sha,'Zero reference mismatch')
    initial=torch.load(source/'head_000000.pt',map_location='cpu',weights_only=True)
    require(f.sha256(source/'head_000000.pt')==old['head_sha256'],'Reference zero checkpoint mismatch')
    base.reuse.equal_state({k:v for k,v in initial['head'].items() if k.startswith('prior.')},
                          {'prior.'+k:v for k,v in model.head.prior.state_dict().items()},'Zero priors differ')
    out=folder/'validation/zero';out.mkdir(parents=True,exist_ok=True)
    token=b.canonical_hash(dict(config=digest,head=weight_sha,encoder=encoder_sha,task=task,stage='zero'))
    path=out/'validation_report.json'
    if path.exists():
        record=dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))
        report=transfer.verify_validation(folder,record,ctx.archives)
        require(report['token']==token and report['zero_result_reused'],'Zero reuse changed')
        return record
    files={name:sha for name,sha in old['files'].items() if name!='shared_state_probe.json'}
    for name,sha in files.items():base.copy_bound(report_path.parent/name,out/name,sha)
    records=[]
    for item in old['vehicle_records']:
        base.copy_bound(report_path.parent/item['record'],out/item['record'],item['record_sha256'])
        state=b.read_json(report_path.parent/item['state']);state['token']=token
        f.atomic_json(out/item['state'],state)
        records.append(dict(item,state_sha256=f.sha256(out/item['state'])))
    report=dict(old,token=token,head_sha256=weight_sha,files=files,vehicle_records=records,
                zero_result_reused=True,actual_model_forward_at_zero=False,
                zero_reuse_basis='all_weights_zero_identical_priors_and_legal_inputs;same_encoder',
                elapsed_seconds_this_completed_validation_attempt=0.)
    f.atomic_json(path,report)
    return dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))


def task_api(wrapper,task,arm,models,pair_budget,examples):
    def factory(encoder,requested):
        require(requested==task,'Wrong task')
        return make_model(encoder,task,arm,models,pair_budget)
    def evaluate(model,requested,stage,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references):
        evaluator=hybrid.evaluate if task=='B' else ceval.evaluate
        record=(reuse_zero(model,task,weight_sha,encoder_sha,folder,digest,ctx) if stage=='zero' and arm!='reference' else
                evaluator(model,requested,stage,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references))
        path=folder/record['path']; report=b.read_json(path)
        probe_path=path.parent/'shared_state_probe.json'
        probe_token=b.canonical_hash(dict(head=weight_sha,encoder=encoder_sha,config=digest,task=task,stage=stage))
        if probe_path.exists():
            require(b.read_json(probe_path).get('token')==probe_token,'Probe identity changed')
            if probe_path.name in report['files']:
                require(report['files'][probe_path.name]==f.sha256(probe_path),'Probe changed')
            else:
                require(b.read_json(probe_path)==dict(source_probe(model,task,examples),token=probe_token),'Uncommitted probe differs')
        else:
            # No optimizer or dataset sampling in this diagnostic.
            f.atomic_json(probe_path,dict(source_probe(model,task,examples),token=probe_token))
        report['files'][probe_path.name]=f.sha256(probe_path)
        report.update(full_development_validation=True,pilot_only=False,target_used=False)
        f.atomic_json(path,report)
        return dict(path=record['path'],sha256=f.sha256(path))
    shared=SimpleNamespace(**dict(vars(st),load_encoder_payload=wrapper.load_encoder_payload,
                                encoder_digest=wrapper.encoder_digest,FrozenTaskReadout=factory))
    neural=SimpleNamespace(**dict(vars(n),supervised_loss=ranking.supervised_loss)) if task=='C' else n
    return base.seeds.le.make_api(transfer,dict(st=shared,n=neural,evaluate=evaluate,TASKS=(task,),ARCHITECTURES=ARMS))


def authenticate(args):
    root=args.parent_dir.resolve()
    parent=control.completed_input(root,m.PREFIX,m.STATUS); control.check_code(parent['config'])
    nested=SimpleNamespace(parent_dir=Path(parent['config']['parent_dir']),output_dir=args.output_dir,
                           device=parent['config']['device'],resume=args.resume)
    longroot,longcfg,inherited,ctx,_,_,_,payload,wrapper=m.fusion.authenticate(nested)
    out=ctx.output_dir
    require(root!=out and root not in out.parents and out not in root.parents,'Output overlaps SystemResidual parent')
    require(all(parent['config'][k]==longcfg[k] for k in control.BINDINGS+control.RUNTIME),'Parent protocol mismatch')
    a_job=next(e['job'] for e in parent['jobs'] if e['label']=='SystemResidual')
    encoder_file=root/'SystemResidual/encoder.pt'
    require(f.sha256(encoder_file)==a_job['encoder_sha256']==f.sha256(longroot/'P/encoder.pt'),'A encoder differs')
    require(wrapper.encoder_digest(wrapper.load_encoder_payload(payload))==payload['encoder_digest'],'Encoder digest differs')
    hierarchy_root=Path(longcfg['parent_hierarchy_dir'])
    hierarchy_report=control.completed_input(hierarchy_root,m.cp.parent.PREFIX,m.cp.parent.STATUS)
    control.check_code(hierarchy_report['config'])
    records={}
    for task in TASKS:
        job=next(e['job'] for e in hierarchy_report['jobs'] if e['label']=='H2res_P' and e['job']['task']==task)
        folder=hierarchy_root/'H2res/P'/(job['architecture']+'_'+task)
        require(f.sha256(folder/job['head_checkpoint'])==job['head_checkpoint_sha256'],'Reference head changed')
        transfer.verify_validation(folder,job['evaluations']['final'],ctx.archives)
        logs=r.read_csv(folder/'training_log.csv')
        require(len(logs)==inherited.steps==job['completed_optimizer_updates'],'Original B/C budget mismatch')
        initial=torch.load(folder/'head_000000.pt',map_location='cpu',weights_only=True)
        models=base.reuse.ranker.models_from_head(initial['head'])
        records[task]=dict(folder=folder,logs=logs,initial=initial,models=models,reference_files={str(path):f.sha256(path)
            for path in (hierarchy_root/(m.cp.parent.PREFIX+'_run_report.json'),folder/'head_000000.pt',folder/job['head_checkpoint'],folder/'training_log.csv')})
    a_head=torch.load(root/'SystemResidual/fixed_linear_head.pt',map_location='cpu',weights_only=True)['head']
    a_prior={k:v for k,v in a_head.items() if k.startswith('prior.')}
    for record in records.values():
        base.reuse.equal_state(a_prior,{k:v for k,v in record['initial']['head'].items() if k.startswith('prior.')},'ABC source statistics differ')
    return root,parent,inherited,ctx,payload,wrapper,encoder_file,records,hierarchy_report['config']['source_pair_budget'],a_job


def full_inventory(ctx,connection):
    plan=[]
    cars=sorted(v for v,role in ctx.roles.items() if role=='validation')
    require(cars,'No registered development validation vehicles')
    for number,car in enumerate(cars,1):
        fields={t:sorted(base.d.task_fields(car,t,ctx.qualified)) for t in TASKS}
        counts=dict.fromkeys(TASKS,0)
        for row,_ in base.d.window_rows(connection,car):
            for task in TASKS:
                if fields[task] and base.d.candidate(row,task): counts[task]+=1
        plan.extend(dict(task=t,vehicle_id=car,candidate_windows=counts[t],qualified_fields=fields[t],
                         reason='eligible' if fields[t] else 'no_original_qualified_fields') for t in TASKS)
        print(f'[INVENTORY] {100*number/len(cars):.2f}% {number}/{len(cars)}',flush=True)
    return plan


def aggregate(out,runs):
    tables={(e['task'],e['label']):base.results.inherited.final_tables(e) for e in runs}
    for key in ('summary','per_vehicle','coverage'):
        train.atomic_csv(out/('results_'+key+'.csv'),[dict(row,label=label) for (task,label),data in tables.items() for row in data[key]])
    fields,cars=[],[]
    for task in TASKS:
        strong='history_mean' if task=='B' else 'history_relative_bias'
        for left,right,method in (('contextual','reference','neural'),('contextual','contextual_zero_latent','neural'),
                                  ('contextual','contextual',strong),('reference','reference',strong)):
            p,q=tables[(task,left)],tables[(task,right)]
            control.same_coverage(p['coverage'],q['coverage'],('task','scope','field','vehicle_id'))
            scope='shared_statistical' if method!='neural' else None
            choose=base.results.choose
            paired=control.paired_tables(choose(p['per_vehicle'],scope=scope),choose(q['per_vehicle'],method,scope),
                                         choose(p['summary'],scope=scope),choose(q['summary'],method,scope))
            label=left+'_vs_'+(right if method=='neural' else 'strong')
            fields.extend(dict(row,comparison=label) for row in paired[0]); cars.extend(dict(row,comparison=label) for row in paired[1])
    summary=base.results.intervals(cars)
    for name,rows in (('comparison_fields',fields),('comparison_per_vehicle',cars),('comparison_summary',summary)):
        train.atomic_csv(out/(name+'.csv'),rows)
    return summary


def run(args):
    with m.cp.checking('Authenticate SystemResidual, frozen shared encoder and original B/C source protocol'):
        root,parent,inherited,ctx,payload,wrapper,encoder_file,records,pair_budget,a_job=authenticate(args)
    with contextlib.closing(sqlite3.connect((ctx.baseline_dir/'index.sqlite').as_uri()+'?mode=ro',uri=True)) as connection:
        plan=full_inventory(ctx,connection)
        config=rt.make_config(ctx,inherited,VERSION,(sys.modules[__name__],m,hybrid,ceval,bounded,ranking),dict(
            parent_dir=str(root),parent_report_sha256=f.sha256(root/(m.PREFIX+'_run_report.json')),
            encoder_sha256=f.sha256(encoder_file),source_pair_budget=pair_budget,validation_inventory=plan,
            BC_reference_files={t:rec['reference_files'] for t,rec in records.items()},
            tasks=list(TASKS),arms=list(ARMS),encoder_frozen=True,A_unchanged=True,pilot_only=False,
            target_used=False,full_development_validation=True,confirmatory_result=False,
            minimum_windows=b.MIN_WINDOWS,minimum_blocks=b.MIN_BLOCKS,
            B_candidate='history_mean_plus_linear_plus_field_context_asinh_tanh',
            C_candidate='history_relative_bias_plus_source_bounded_context_asinh_tanh',
            C_loss='original_NDCG_pairwise',matched_capacity_vs_reference=False,matched_zero_latent=True))
        for key in control.BINDINGS+control.RUNTIME:
            require(config[key]==parent['config'][key],'Frozen protocol changed: '+key)
        for name,sha in parent['config']['code_sha256'].items():
            require(name not in config['code_sha256'] or config['code_sha256'][name]==sha,'Code conflict')
            config['code_sha256'][name]=sha
        digest=b.canonical_hash(config)
        progress=Progress(inherited.steps,len(plan)//2)
        with rt.run_directory(ctx,inherited,config,PREFIX) as out:
            try:
                done=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
                if done is not None:
                    progress.done=dict(progress.limits);progress.update('commit',1,'verified complete; no training')
                    print((out/'summary_report.txt').read_text(encoding='utf-8'),end='');return done
                f.atomic_json(out/(PREFIX+'_status.json'),dict(status='training_BC_heads',completion_expected=False))
                train.atomic_csv(out/'vehicle_inventory.csv',plan)
                base.copy_bound(encoder_file,out/'encoder.pt',config['encoder_sha256'])
                identity=dict(encoder_file='encoder.pt',encoder_sha256=config['encoder_sha256'],encoder_digest=payload['encoder_digest'])
                dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,
                                                  ctx.train_settings['example_cache_mib']*2**20)
                coverage=r.read_csv(ctx.supervised_dir/'validation_coverage.csv'); metrics=r.read_csv(ctx.supervised_dir/'validation_per_vehicle.csv')
                runs=[]; probes=[]; ledger=[]
                for task in TASKS:
                    record=records[task]; examples=base.temporal.fixed_examples(dataset,task)
                    choose=lambda row:row['architecture']=='hierarchical' and row['task']==task and row['checkpoint_selection']=='fixed_final'
                    refs=([row for row in coverage if choose(row)],[row for row in metrics if choose(row)])
                    require(refs[0] and refs[1],'Missing full original denominator/reference')
                    for arm in ARMS:
                        progress.active=task+'/'+arm
                        folder=out/(arm+'_'+task)
                        if (folder/'state.json').exists():
                            _,saved,state=transfer.verify_job(folder,digest,inherited.steps,identity,ctx)
                            progress.update(progress.active+'/head',saved['completed_steps'],'verified checkpoint')
                            for phase in ('zero','final'):
                                if phase in state['evaluations']:
                                    progress.update(progress.active+'/'+phase,len(plan)//2,'verified evaluation')
                        dataset.bind(task,record['logs'],config['settings'])
                        api=task_api(wrapper,task,arm,record['models'],pair_budget,examples)
                        with contextlib.redirect_stdout(progress),m.cp.checking(task+'/'+arm+' training/full validation'):
                            job=api.train_job(arm,task,dataset,out,digest,ctx,config['settings'],identity,payload,connection,refs)
                        base.seeds.source_log_check(r.read_csv(folder/'training_log.csv'),record['logs'])
                        require(job['encoder_sha256']==identity['encoder_sha256'] and
                                job['encoder_digest_before']==job['encoder_digest_after']==identity['encoder_digest'],'Shared encoder changed')
                        for phase in ('zero','final'):
                            transfer.verify_validation(folder,job['evaluations'][phase],ctx.archives)
                            progress.update(progress.active+'/'+phase,len(plan)//2)
                        progress.update(progress.active+'/head',inherited.steps)
                        probe=b.read_json(folder/'validation/final/shared_state_probe.json')
                        probes.append(dict(task=task,arm=arm,**{k:probe[k] for k in ('maximum_latent_zero_output_change','depends_on_shared_state')}))
                        runs.append(dict(task=task,label=arm,root=str(out),job=job))
                        ledger.append(dict(task=task,arm=arm,parameters=job['trainable_parameter_count'],updates=job['completed_optimizer_updates'],
                                           train_seconds=job['train_seconds_excluding_validation']))
                    left=torch.load(out/('contextual_'+task)/'head_000000.pt',map_location='cpu',weights_only=True)
                    right=torch.load(out/('contextual_zero_latent_'+task)/'head_000000.pt',map_location='cpu',weights_only=True)
                    base.reuse.equal_state(left['head'],right['head'],'Matched head initialization changed')
                    require(left['optimizer']==right['optimizer'],'Matched optimizer changed')
                    reference=torch.load(out/('reference_'+task)/'head_000000.pt',map_location='cpu',weights_only=True)
                    base.reuse.equal_state(reference['head'],record['initial']['head'],'Original head initialization changed')
                summary=aggregate(out,runs)
                train.atomic_csv(out/'source_dependence.csv',probes); train.atomic_csv(out/'resource_ledger.csv',ledger)
                lineage=dict(encoder=identity,A_parent=str(root),A_head_sha256=a_job['head_checkpoint_sha256'],
                             A_encoder_sha256=a_job['encoder_sha256'],source_statistics_identical=True,
                             encoder_unchanged=True,primary_BC_arm='contextual',primary_fixed_before_validation=True,
                             BC_heads={t:dict(file='contextual_'+t+'/'+next(e['job']['head_checkpoint'] for e in runs if e['task']==t and e['label']=='contextual'),
                                             sha256=next(e['job']['head_checkpoint_sha256'] for e in runs if e['task']==t and e['label']=='contextual')) for t in TASKS})
                f.atomic_json(out/'abc_lineage.json',lineage)
                report=dict(status=STATUS,config=config,config_sha256=digest,jobs=runs,new_pretrain_updates=0,
                            new_head_updates=6*inherited.steps,encoder_unchanged=True,A_unchanged=True,
                            target_used=False,pilot_only=False,full_development_validation=True,confirmatory_result=False,
                            training_roles=['source'],evaluation_roles=['validation'],automatic_model_promotion=False,
                            physical_units_verified=parent['physical_units_verified'],source_dependence=probes)
                lines=['SYSTEM_BC_FULL','status='+STATUS,'encoder_frozen=True;A_unchanged=True;new_pretrain_updates=0',
                       'new_head_updates='+str(report['new_head_updates']),'MODEL task arm metric vehicles value']
                for row in r.read_csv(out/'results_summary.csv'):
                    if row['scope']=='shared_statistical' and row['field']==transfer.OVERALL and row['method'] in ('neural','history_mean','history_relative_bias'):
                        for metric in (('normalized_mae',) if row['task']=='B' else ('ndcg','recall')):
                            lines.append('MODEL '+' '.join((row['task'],row['label']+'/'+row['method'],metric,row['vehicles_scored'],row[metric+'_vehicle_macro'])))
                lines.append('RESULT task comparison metric vehicles left right benefit lower upper')
                for row in summary:
                    if row['scope']=='shared_statistical':
                        lines.append('RESULT '+' '.join(str(row[k]) for k in ('task','comparison','metric','vehicles_scored','left_macro','right_macro','benefit','vehicle_interval_lower','vehicle_interval_upper')))
                lines+=['single_seed_development;no_target_confirmation;no_automatic_promotion','END_SYSTEM_BC_FULL']
                (out/'summary_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
                rt.write_completed(out,PREFIX,report);progress.update('commit',1,'report and hashes committed')
                print('\n'.join(lines),flush=True);return report
            except (Exception,KeyboardInterrupt) as exc:
                rt.fail(out,PREFIX,exc);raise


def load_bundle(root,device='cpu',arm='contextual'):
    """Load A and B/C with literally one shared encoder object; no promotion."""
    root=Path(root).resolve(); report=control.completed_input(root,PREFIX,STATUS);control.check_code(report['config'])
    require(arm in ARMS,'Unknown arm')
    lineage=b.read_json(root/'abc_lineage.json'); parent=Path(lineage['A_parent'])
    require(f.sha256(parent/(m.PREFIX+'_run_report.json'))==report['config']['parent_report_sha256'],'A parent changed')
    a=m.load_readout(parent,device=device)
    require(f.sha256(parent/'SystemResidual/encoder.pt')==lineage['encoder']['encoder_sha256']==f.sha256(root/'encoder.pt'),'ABC encoder mismatch')
    models=base.reuse.ranker.models_from_head(a.baseline.head.state_dict());result={'A':a}
    for task in TASKS:
        job=next(e['job'] for e in report['jobs'] if e['task']==task and e['label']==arm)
        path=root/(arm+'_'+task)/job['head_checkpoint']
        require(f.sha256(path)==job['head_checkpoint_sha256'],'B/C head changed')
        result[task]=make_model(a.encoder,task,arm,models,report['config']['source_pair_budget']).to(device)
        result[task].head.load_state_dict(torch.load(path,map_location=device,weights_only=True)['head'],strict=True)
        result[task].requires_grad_(False).eval()
    require(all(model.encoder is a.encoder for model in result.values()),'ABC must share one encoder object')
    return result


def self_test():
    import unittest
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    import test_a_budget as budget
    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root=fixture.ComponentHierarchyCampaignTests.root
            with contextlib.redirect_stdout(io.StringIO()):
                budget.run(SimpleNamespace(hierarchy_dir=cls.root/'hierarchy',output_dir=cls.root/'bc_long',pretrain_steps=4,device='cpu',resume=True))
                cls.parent=cls.root/'bc_parent'
                m.run(SimpleNamespace(parent_dir=cls.root/'bc_long',output_dir=cls.parent,device='cpu',resume=True,audit_only=False))
                cls.before={p:f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
                cls.report=run(cls.args('bc'))

        @classmethod
        def args(cls,name):
            return SimpleNamespace(parent_dir=cls.parent,output_dir=cls.root/name,resume=True)

        def test_all_BC_heads_and_lineage(self):
            self.assertEqual(self.report['new_pretrain_updates'],0)
            self.assertEqual(self.report['new_head_updates'],12)
            self.assertEqual({(e['task'],e['label']) for e in self.report['jobs']},{(t,a) for t in TASKS for a in ARMS})
            for p,sha in self.before.items(): self.assertEqual(f.sha256(p),sha,str(p))
            self.assertEqual({x['vehicle_id'] for x in self.report['config']['validation_inventory']},{'1 (2)'})
            bundle=load_bundle(self.root/'bc')
            self.assertTrue(all(model.encoder is bundle['A'].encoder for model in bundle.values()))
            self.assertIs(bundle['A'].baseline.encoder,bundle['B'].encoder)
            self.assertEqual(len({e['job']['encoder_sha256'] for e in self.report['jobs']}),1)

        def test_no_target_or_encoder_training_on_completed_resume(self):
            with contextlib.redirect_stdout(io.StringIO()),patch.object(torch.optim,'AdamW',side_effect=AssertionError('No training')):
                self.assertEqual(run(self.args('bc')),self.report)

        def test_model_zero_state_bounds_and_latent_dependence(self):
            import test_neural_pipeline as nf
            a=m.load_readout(self.parent)
            priors=base.reuse.ranker.models_from_head(a.baseline.head.state_dict())
            ep=nf.motor_episode(cells=20,motors=2); row,settings=nf.window(ep)
            inputs=n.collate_examples([n.make_example(ep,row,nf.fixtures.scaler(),settings,'C')])[0]
            history=torch.randn(1,inputs['x'].shape[2],n.CHANNELS)
            for task in TASKS:
                models={arm:make_model(a.encoder,task,arm,priors,0.02) for arm in ARMS}
                with torch.no_grad():
                    expected=models['reference'](inputs,history)[task.lower()]
                    for arm in ARMS:
                        torch.testing.assert_close(models[arm](inputs,history)[task.lower()],expected,atol=0,rtol=0)
                full,zero=models['contextual'],models['contextual_zero_latent']
                with torch.no_grad():
                    for param in full.head.parameters(): param.fill_(0.02)
                zero.head.load_state_dict(full.head.state_dict())
                with torch.no_grad():
                    left=full(inputs,history)[task.lower()];right=zero(inputs,history)[task.lower()]
                self.assertGreater(float((left-right).abs().max()),1e-12)
                if task=='C':
                    cells=(inputs['entity_type']==n.CELL)&inputs['entity_exists']
                    delta=(left-bounded.c.history_prior(inputs)[0])[cells]
                    self.assertLessEqual(float(delta.max()-delta.min()),0.02+1e-10)
                full.zero_grad(set_to_none=True)
                full(inputs,history)[task.lower()].square().sum().backward()
                self.assertTrue(all(p.grad is None for p in full.encoder.parameters()))
                self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in full.head.parameters()))

        def test_full_evaluation_and_training_resume_exact(self):
            original_verify=base.d.Archives.verify
            def guard(archives,ep):
                if ep['vehicle_id']=='1 (3)':raise AssertionError('Target accessed')
                return original_verify(archives,ep)
            atomic=f.atomic_json
            for phase in ('head','validation'):
                hit=[]
                def interrupt(path,value):
                    atomic(path,value);path=Path(path)
                    wanted=(path.parent.name=='contextual_B' and path.name=='state.json' and value.get('completed_steps')==1) if phase=='head' else (path.parent.name=='final' and path.name.endswith('.state.json'))
                    if wanted and not hit:hit.append(path);raise KeyboardInterrupt()
                args=self.args('resume_'+phase)
                with contextlib.redirect_stdout(io.StringIO()),patch.object(base.d.Archives,'verify',new=guard):
                    with patch.object(f,'atomic_json',new=interrupt),self.assertRaises(KeyboardInterrupt):run(args)
                    self.assertTrue(hit)
                    recovered=run(args)
                for e in recovered['jobs']:
                    folder=e['label']+'_'+e['task'];name=e['job']['head_checkpoint']
                    left=torch.load(self.root/'bc'/folder/name,map_location='cpu',weights_only=True)['head']
                    right=torch.load(args.output_dir/folder/name,map_location='cpu',weights_only=True)['head']
                    base.reuse.equal_state(left,right,'Resumed tensors differ')

        def test_nonzero_heads_counterfactuals_and_mixed_batch(self):
            import test_neural_pipeline as nf
            bundle=load_bundle(self.root/'bc')
            class Adapter(nn.Module):
                def __init__(self,model,task):
                    super().__init__();self.model,self.task=model,task
                def forward(self,inputs):
                    shape=(inputs['x'].shape[0],inputs['x'].shape[2],n.CHANNELS)
                    history=torch.zeros(shape,device=inputs['x'].device)
                    return {self.task.lower():self.model(inputs,history)[self.task.lower()]}
            for task in TASKS:
                model=bundle[task]
                with torch.no_grad():
                    for p in model.head.parameters():p.normal_(0,0.01)
                adapter=Adapter(model,task)
                ep=nf.motor_episode(cells=20,motors=2);row,settings=nf.window(ep)
                self.assertTrue(all(n.check_neural_window(ep,row,nf.fixtures.scaler(),settings,adapter).values()))
                examples=[]
                for cells,motors in ((80,1),(200,2)):
                    ep=nf.motor_episode(cells=cells,motors=motors);row,settings=nf.window(ep)
                    examples.append(n.make_example(ep,row,nf.fixtures.scaler(),settings,task))
                mixed=n.collate_examples(examples)[0];single=n.collate_examples(examples[:1])[0]
                with torch.no_grad():
                    both,alone=adapter(mixed)[task.lower()],adapter(single)[task.lower()]
                torch.testing.assert_close(both[:1,:alone.shape[1]],alone,atol=2e-6,rtol=2e-5)

        def test_tampered_parent_rejected(self):
            path=self.parent/'SystemResidual/encoder.pt';raw=path.read_bytes()
            try:
                path.write_bytes(raw+b' ')
                with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(ValueError):run(self.args('tampered'))
            finally:path.write_bytes(raw)

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--parent-dir',type=Path,help='Completed field_residual directory')
    cli.add_argument('--output-dir',type=Path,help='Separate output directory')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--self-test',action='store_true')
    args=cli.parse_args()
    if args.self_test:sys.exit(self_test())
    if args.parent_dir is None or args.output_dir is None:cli.error('--parent-dir and --output-dir required')
    try:run(args)
    except (Exception,KeyboardInterrupt) as exc:cli.exit(1,'B/C stopped; checkpoints retained: '+str(exc)+'\n')
