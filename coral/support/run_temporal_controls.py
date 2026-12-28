#!/usr/bin/env python3
"""Run temporal controls."""
import sys
sys.dont_write_bytecode = True

import csv
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import run_c_temporal_control as c_stage
import temporal_control as models

stage=c_stage.stage
ab_stage=c_stage.inherited.ab_stage
f,b,r,rt,control,enc,train,transfer=stage.f,stage.b,stage.r,stage.rt,stage.control,stage.enc,stage.train,stage.transfer
require=rt.require
VERSION,PREFIX,STATUS,SEEDS,TASKS=models.VERSION,models.PREFIX,models.STATUS,models.SEEDS,models.TASKS


def authenticate(args):
    ctx,old,scale,lineage,runs,normal=c_stage.authenticate(args)
    ab=control.completed_input(args.seed_controls_dir,ab_stage.PREFIX,ab_stage.STATUS)
    for entry in ab["jobs"]:
        seed,arm=entry["seed"],entry["arm"];job=entry["job"];task=job["task"]
        root=c_stage.inherited.roots(args,seed,arm);folder=root/(job["architecture"]+"_"+task)
        saved=torch.load(folder/job["head_checkpoint"],map_location="cpu",weights_only=True)
        identity=lineage[(seed,arm)];info=dict(encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
        verified,_,_=transfer.verify_job(folder,saved["config_sha256"],old["config"]["settings"]["steps"],info,ctx)
        require(verified==job,"Original AB job binding differs")
        runs.append(dict(seed=seed,arm=arm,root=root,job=job,reused=True))
    reused=None
    if args.reuse_c_control_dir is not None:
        root=args.reuse_c_control_dir
        reused=control.completed_input(root,c_stage.PREFIX,c_stage.STATUS);control.check_code(reused["config"])
        require(reused["version"]==c_stage.VERSION and reused["config"]["version"]==c_stage.VERSION
                and reused["inherited_C_seed_config_sha256"]==old["config_sha256"]
                and reused["inherited_source_scale_sha256"]==f.sha256(args.bounded_dir/"source_scale.json")
                and reused["existing_seeds"]==list(SEEDS) and reused["added_training_seeds"]==[]
                and not reused["target_used"] and not reused["shared_encoder_updated"] and reused["original_C_unchanged"]
                and reused["training_roles"]==["source"] and reused["evaluation_roles"]==["validation"]
                and all(reused["config"][k]==old["config"][k] for k in control.BINDINGS+control.RUNTIME),"Completed C control provenance differs")
        require(len(reused["jobs"])==9 and {(e["seed"],e["arm"]) for e in reused["jobs"]}=={(s,a) for s in SEEDS for a in ("P","R","S")},"C control inventory differs")
        original={(e["seed"],e["arm"]):e["job"] for e in runs if e["job"]["task"]=="C"}
        for entry in reused["jobs"]:
            if entry["arm"]!="S":
                require(entry["job"]==original[(entry["seed"],entry["arm"])] and entry["reused"],"C control original candidate changed");continue
            seed=entry["seed"];identity=lineage[(seed,"P")];folder=root/("seed_"+str(seed))
            rt.check_files(folder,{"encoder.pt":identity["encoder_sha256"]})
            info=dict(encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
            job,saved,_=transfer.verify_job(folder/(models.ARM+"_C"),reused["config_sha256"],old["config"]["settings"]["steps"],info,ctx)
            require(job==entry["job"] and float(saved["head"]["pair_budget"])==scale["pair_budget"]
                    and all(torch.equal(v,saved["head"][k]) for k,v in normal["head"].items() if k.startswith("prior.")),"Reused S C checkpoint differs")
            models.assert_masked(saved["head"],"C",ctx.train_settings["width"])
            runs.append(dict(seed=seed,arm="S",root=folder,job=job,reused=True))
    return ctx,old,ab,scale,lineage,runs,normal,reused


def fixed_examples(dataset,task):
    result=[dataset.example(index,task) for car in sorted(dataset.pools[task])[:8] for index in dataset.pools[task][car][:2]]
    require(result and all(stage.d.real_count(e)>0 for e in result),"No legal fixed source "+task+" queries")
    return result


@torch.no_grad()
def ab_probe(path,model,examples,token):
    anchor=path.with_name(path.stem+"_state.json")
    if anchor.exists():
        state=b.read_json(anchor);require(state["token"]==token and state["sha256"]==f.sha256(path),"AB source probe changed")
        return b.read_json(path)
    require(not path.exists(),"Uncommitted AB source probe needs integrity review")
    device=next(model.parameters()).device
    if device.type=="cuda":torch.cuda.synchronize(device)
    started=time.perf_counter();rows=[];model.eval();task=model.task
    for example in examples:
        inputs,target,base=stage.st.collate([example]);mask=target[task.lower()+"_mask"].to(device)
        inputs=stage.n.to_device(inputs,device);base=base.to(device)
        actual=model(inputs,base)[task.lower()]
        def zero(module,arguments,state):return dict(state,encoded=torch.zeros_like(state["encoded"]))
        handle=model.encoder.neural.register_forward_hook(zero)
        try:ablated=model(inputs,base)[task.lower()]
        finally:handle.remove()
        require(bool(mask.any()) and bool(torch.isfinite(actual[mask]).all()) and bool(torch.isfinite(ablated[mask]).all()),"Invalid AB source diagnostic")
        rows.append(dict(vehicle_id=example["audit"]["vehicle_id"],window_id=example["audit"]["window_id"],real_elements=int(mask.sum()),
            maximum_latent_zero_output_change=float((actual-ablated)[mask].abs().max())))
    if device.type=="cuda":torch.cuda.synchronize(device)
    result=dict(task=task,token=token,rows=rows,source_signature=b.canonical_hash([(e["audit"]["vehicle_id"],e["audit"]["window_id"]) for e in examples]),
        temporal_weight_norm=float(model.head.neural.weight.norm()),maximum_latent_zero_output_change=max(e["maximum_latent_zero_output_change"] for e in rows),
        diagnostic_forward_calls=2*len(rows),elapsed_seconds_this_completed_probe=time.perf_counter()-started,
        dependence_scope="source_output_connectivity_only_not_validation_gain")
    f.atomic_json(path,result);f.atomic_json(anchor,dict(token=token,sha256=f.sha256(path)))
    return result


def ab_api(priors,old_root,examples):
    original=ab_stage.zero_evaluator(old_root)
    def evaluate(model,task,phase,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references):
        out=folder/"validation"/phase;out.mkdir(parents=True,exist_ok=True)
        token=b.canonical_hash(dict(config=digest,head=weight_sha,encoder=encoder_sha,task=task,stage=phase))
        ab_probe(out/"source_probe.json",model,examples[task],token)
        record=original(model,task,phase,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references)
        path=r.inside(folder,record["path"]);report=b.read_json(path)
        report["files"].update({name:f.sha256(out/name) for name in ("source_probe.json","source_probe_state.json")})
        f.atomic_json(path,report);return dict(path=record["path"],sha256=f.sha256(path))
    shared=SimpleNamespace(**dict(vars(stage.st),load_encoder_payload=enc.load_encoder_payload,encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder,task:models.StatisticsReadout(encoder,task,priors)))
    return stage.le.make_api(transfer,dict(st=shared,evaluate=evaluate,TASKS=("A","B"),ARCHITECTURES=(models.ARM,)))


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    protected=[Path(__file__).resolve().parent]+[v if v.is_dir() else v.parent for k,v in vars(args).items() if isinstance(v,Path) and k!="output_dir"]
    require(all(args.output_dir!=p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected),"Output overlaps protected inputs/code")
    print("Authenticate original ABC and optional completed C control; only new S heads train...",flush=True)
    ctx,old,ab,scale,lineage,runs,saved,reused=authenticate(args)
    args.steps=old["config"]["settings"]["steps"]
    config=rt.make_config(ctx,args,VERSION,(sys.modules[__name__],models,c_stage,c_stage.model),dict(tasks=list(TASKS),seeds=list(SEEDS),added_seeds=[],
        c_seed_controls_dir=str(args.c_seed_controls_dir),inherited_C_seed_config_sha256=old["config_sha256"],inherited_AB_config_sha256=ab["config_sha256"],
        original_C_report_sha256=f.sha256(args.c_seed_controls_dir/(c_stage.inherited.PREFIX+"_run_report.json")),
        original_AB_report_sha256=f.sha256(args.seed_controls_dir/(ab_stage.PREFIX+"_run_report.json")),
        reuse_c_control_dir=str(args.reuse_c_control_dir) if reused else None,reused_C_control_config_sha256=reused["config_sha256"] if reused else None,
        reused_C_control_report_sha256=f.sha256(args.reuse_c_control_dir/(c_stage.PREFIX+"_run_report.json")) if reused else None,
        source_pair_budget=scale["pair_budget"],source_scale_sha256=f.sha256(args.bounded_dir/"source_scale.json"),
        intervention="ABC_neural_state_input_zero;AB_bias_retained;statistics_priors_and_original_loss_retained",
        capacities={t:models.capacity(t,ctx.train_settings["width"]) for t in TASKS},
        C_loss=old["config"]["loss"],AB_loss="unchanged_original_supervised_loss",source_order="fixed_original_per_task",
        comparisons=[x[0] for x in models.COMPARISONS],new_pretrain_updates=0,new_original_head_updates=0,
        same_allocated_parameters=True,same_effective_capacity=False,total_FLOPs_matched=False,
        training_roles=["source"],evaluation_roles=["validation"],confirmatory_result=False,
        bootstrap="20000_vehicle_percentile_after_fixed_seed_mean;seed20261029;no_training_seed_resampling"))
    config["code_sha256"].update(old["config"]["code_sha256"])
    for k in control.RUNTIME:require(config[k]==old["config"][k],"ABC control runtime/budget differs: "+k)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            done=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if done is not None:
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return done
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="training_ABC_statistics_controls",completion_expected=False))
            for name in ("source_scale.json","source_scale_per_vehicle.csv"):
                stage.previous.old_c.copy_bound(args.bounded_dir/name,out/name,f.sha256(args.bounded_dir/name))
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            examples={task:fixed_examples(dataset,task) for task in TASKS};priors=stage.c.models_from_head(saved["head"])
            apis={"AB":ab_api(priors,args.ridge_shared_dir,examples),"C":c_stage.task_api(priors,scale["pair_budget"],stage.evaluate_api(args.c_structure_dir,examples["C"]))}
            references={};logs={};initials={}
            covers,metrics=r.read_csv(ctx.supervised_dir/"validation_coverage.csv"),r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            for task in TASKS:
                first=next(e for e in runs if e["seed"]==17 and e["arm"]=="P" and e["job"]["task"]==task)
                folder=Path(first["root"])/(first["job"]["architecture"]+"_"+task)
                logs[task]=r.read_csv(folder/"training_log.csv");initials[task]=torch.load(folder/"head_000000.pt",map_location="cpu",weights_only=True)
                select=lambda row:row["architecture"]=="hierarchical" and row["task"]==task and row["checkpoint_selection"]=="fixed_final"
                references[task]=([row for row in covers if select(row)],[row for row in metrics if select(row)])
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
            try:
                for seed in SEEDS:
                    folder=out/("seed_"+str(seed));folder.mkdir(exist_ok=True);identity=lineage[(seed,"P")]
                    stage.previous.old_c.copy_bound(identity["actual_encoder_file"],folder/"encoder.pt",identity["encoder_sha256"])
                    payload=torch.load(folder/"encoder.pt",map_location="cpu",weights_only=True)
                    info=dict(architecture=models.ARM,encoder_file="encoder.pt",encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
                    settings=dict(config["settings"],seed=seed)
                    for task in TASKS:
                        if task=="C" and reused:continue
                        dataset.bind(task,logs[task],settings)
                        job=apis["C" if task=="C" else "AB"].train_job(models.ARM,task,dataset,folder,digest,ctx,settings,info,payload,connection,references[task])
                        initial=torch.load(folder/(models.ARM+"_"+task)/"head_000000.pt",map_location="cpu",weights_only=True)
                        require(initial["optimizer"]==initials[task]["optimizer"] and initial["head"].keys()==initials[task]["head"].keys()
                                and all(torch.equal(v,initials[task]["head"][k]) for k,v in initial["head"].items()),"ABC matched initial head/optimizer differs")
                        runs.append(dict(seed=seed,arm="S",root=folder,job=job,reused=False))
            finally:connection.close()
            budgets,ledger,source_rows,usage=[],[],[],[]
            for entry in runs:
                job=entry["job"];task=job["task"];folder=Path(entry["root"])/(job["architecture"]+"_"+task)
                actual=r.read_csv(folder/"training_log.csv");cap=config["capacities"][task]
                require(len(actual)==len(logs[task])==args.steps and job["trainable_parameter_count"]==cap["allocated_parameters"],"ABC matched capacity/update count differs")
                for left,right in zip(actual,logs[task]):control.check_budget(left,right)
                if entry["arm"]=="S":
                    checkpoint=torch.load(folder/job["head_checkpoint"],map_location="cpu",weights_only=True)
                    models.assert_masked(checkpoint["head"],task,config["settings"]["width"])
                    initial=torch.load(folder/"head_000000.pt",map_location="cpu",weights_only=True)
                    require(initial["optimizer"]==initials[task]["optimizer"] and initial["head"].keys()==initials[task]["head"].keys()
                            and all(torch.equal(v,initials[task]["head"][k]) for k,v in initial["head"].items()),"Reused control initialization differs")
                budgets.append(dict(training_seed=entry["seed"],arm=entry["arm"],task=task,reused=entry["reused"],updates=len(actual),
                    allocated_parameters=cap["allocated_parameters"],retained_path_parameters=cap["retained_path_parameters"] if entry["arm"]=="S" else cap["allocated_parameters"],
                    source_sequence_budget_sha256=b.canonical_hash([[control.budget_value(row,k) for k in control.BUDGET_KEYS] for row in actual])))
                validation_seconds=sum(b.read_json(r.inside(folder,v["path"]))["elapsed_seconds_this_completed_validation_attempt"] for v in job["evaluations"].values())
                probe_seconds=0.;probe_calls=0
                phases=("zero","final") if task=="C" or entry["arm"]=="S" else ("final",)
                for phase in phases:
                    if task=="C":
                        path=r.inside(folder,job["evaluations"][phase]["path"]).parent/"source_probe.json";probe=b.read_json(path)
                        norm,maximum=probe["source_neural_weight_norm"],probe["maximum_latent_zero_score_change"]
                    else:
                        if entry["arm"]=="S":path=r.inside(folder,job["evaluations"][phase]["path"]).parent/"source_probe.json";probe=b.read_json(path)
                        else:
                            directory=out/"source_diagnostics"/(str(entry["seed"])+"_"+entry["arm"]+"_"+task);directory.mkdir(parents=True,exist_ok=True)
                            path=directory/"probe.json";identity=lineage[(entry["seed"],entry["arm"])]
                            encoder=enc.load_encoder_payload(torch.load(identity["actual_encoder_file"],map_location="cpu",weights_only=True),ctx.device)
                            reference=enc.FrozenHybridReadout(encoder,task,priors,True);reference.head.load_state_dict(torch.load(folder/job["head_checkpoint"],map_location="cpu",weights_only=True)["head"])
                            token=b.canonical_hash(dict(config=digest,head=job["head_checkpoint_sha256"],encoder=job["encoder_sha256"],task=task,stage=phase))
                            probe=ab_probe(path,reference,examples[task],token)
                        norm,maximum=probe["temporal_weight_norm"],probe["maximum_latent_zero_output_change"]
                    require({(v["vehicle_id"],v["window_id"]) for v in probe["rows"]}=={(e["audit"]["vehicle_id"],e["audit"]["window_id"]) for e in examples[task]},"ABC source probe selection differs")
                    inherited_probe=task=="C" and entry["reused"]
                    if not inherited_probe:probe_seconds+=probe["elapsed_seconds_this_completed_probe"];probe_calls+=probe["diagnostic_forward_calls"]
                    if entry["arm"]=="S":require(norm==0. and maximum==0.,"ABC statistics head still uses temporal state")
                    source_rows.extend(dict(v,training_seed=entry["seed"],arm=entry["arm"],task=task,stage=phase,probe_reused=inherited_probe) for v in probe["rows"])
                    usage.append(dict(training_seed=entry["seed"],arm=entry["arm"],task=task,stage=phase,temporal_weight_norm=norm,
                        maximum_latent_zero_output_change=maximum,shared_state_dependence_on_fixed_source=norm>0 and maximum>1e-12,probe_reused=inherited_probe))
                ledger.append(dict(training_seed=entry["seed"],arm=entry["arm"],task=task,reused=entry["reused"],recorded_updates=len(actual),new_updates=0 if entry["reused"] else len(actual),
                    recorded_train_seconds=job["train_seconds_excluding_validation"],new_train_seconds=0. if entry["reused"] else job["train_seconds_excluding_validation"],
                    new_validation_seconds=0. if entry["reused"] else validation_seconds,new_source_probe_seconds=probe_seconds,new_source_probe_forward_calls=probe_calls))
            updates={t:sum(v["new_updates"] for v in ledger if v["task"]==t) for t in TASKS}
            require(updates=={t:0 if t=="C" and reused else 3*args.steps for t in TASKS},"Unexpected ABC new control budget")
            for name,rows in (("matched_source_budgets.csv",budgets),("resource_ledger.csv",ledger),("fixed_source_results.csv",source_rows),("source_dependence.csv",usage)):
                train.atomic_csv(out/name,rows)
            summary=models.aggregate(out,runs,args.ridge_dir);models.archive_controls(out,runs,lineage,scale["pair_budget"],digest)
            stage.previous.old_c.copy_bound(args.c_seed_controls_dir/"ABC_encoder_alignment.csv",out/"original_ABC_encoder_alignment.csv",old["files"]["ABC_encoder_alignment.csv"])
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,jobs=[dict(e,root=str(e["root"])) for e in runs],
                new_control_updates_by_task=updates,new_control_updates=sum(updates.values()),new_original_head_updates=0,new_pretrain_updates=0,added_training_seeds=[],
                C_control_reused=reused is not None,source_pair_budget=scale["pair_budget"],source_scale_refitted=False,shared_encoder_updated=False,
                original_ABC_unchanged=True,original_ABC_new_full_validation=False,source_sequence_and_supervision_matched=True,
                same_allocated_parameters=True,same_effective_capacity=False,training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                committed_new_train_seconds=sum(v["new_train_seconds"] for v in ledger),completed_new_validation_seconds=sum(v["new_validation_seconds"] for v in ledger),
                new_source_probe_seconds=sum(v["new_source_probe_seconds"] for v in ledger),new_source_probe_forward_calls=sum(v["new_source_probe_forward_calls"] for v in ledger),total_historical_GPU_cost_known=False)
            lines=["ABC_TEMPORAL_CONTROLS","existing_seeds=17,29,43;added_seeds=none","original_ABC_unchanged=True;new_pretrain_updates=0",
                "new_control_updates="+str(updates),"C_control_reused="+str(reused is not None),"source_pair_budget="+str(scale["pair_budget"]),
                "RESULT_COLUMNS task comparison metric vehicles candidate reference benefit_higher_better positive_seeds negative_seeds vehicle_lower vehicle_upper"]
            for row in summary:
                if row["scope"]=="shared_statistical":lines.append("RESULT "+" ".join(str(row[k]) for k in ("task","comparison","metric","vehicles_scored","candidate_macro","reference_macro","benefit","positive_seeds","negative_seeds","vehicle_interval_lower","vehicle_interval_upper")))
            for task in TASKS:lines.append("CAPACITY "+task+" "+str(config["capacities"][task]))
            lines.extend(["same_effective_capacity=False;development_only=True;no_temporal_state_is_not_no_history","END_ABC_TEMPORAL_CONTROLS"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report);print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc);raise


def parser():
    result=c_stage.parser();result.description=__doc__
    result.add_argument("--reuse-c-control-dir",type=Path,help="Optional complete immutable C-only control; missing/incomplete input stops")
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,"ABC temporal controls stopped; committed checkpoints retained: "+str(exc)+"\n")
