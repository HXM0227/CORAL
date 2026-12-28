#!/usr/bin/env python3
"""Train local encoder."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_encoder as le
import pretrain_encoder as pre
import diagnose_shared as diag
import random_frozen_control as control

f,b,n,st,rt = control.f,control.b,control.n,control.st,control.rt
d,r,train,transfer = control.d,control.r,control.train,control.transfer
VERSION = "CORAL-local-context-structural-test"
STATUS = "complete_local_shared_experiment"
require = rt.require


def apis():
    """Isolated function bindings preserve every frozen module's globals."""
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=le.load_encoder_payload))
    return (le.make_api(pre, dict(st=shared,new_model=le.new_model,ARCHITECTURES=le.VARIANTS,VERSION=VERSION)),
            le.make_api(transfer,dict(st=shared,ARCHITECTURES=le.VARIANTS,VERSION=VERSION)),
            le.make_api(diag,dict(st=shared)))


class MatchedPretrainData(st.PretrainData):
    """Check real source presentations against the old run before updates."""
    def bind(self, logs, settings):
        require(len(logs)==settings["steps"],"Original pretraining update count differs")
        self.logs,self.match_settings = logs,settings

    def sample(self, objective, ordinal, batch_size):
        examples = super().sample(objective,ordinal,batch_size)
        settings = self.match_settings
        objective_ordinal,micro = divmod(ordinal,settings["accumulation"])
        positions = [i for i,x in enumerate(st.SCHEDULE) if x==objective]
        cycle,within = divmod(objective_ordinal,len(positions))
        step = cycle*len(st.SCHEDULE)+positions[within]
        require(step < len(self.logs),"Unexpected pretraining source update")
        if micro==0:
            self.order,self.fields,self.cars,self.caches = [],Counter(),Counter(),Counter()
            self.elements,self.tokens,self.fallback = 0,0,0
        for example in examples:
            pre._budgets(example,self.fields,self.cars,self.caches,self.order)
            self.elements += d.real_count(example)
            if objective=="future":
                self.fallback += int((example["targets"]["b_mask"] & ~example["past_available"]).sum())
        self.tokens += train.effective_tokens(st.collate(examples)[0])
        if micro+1==settings["accumulation"]:
            row=self.logs[step]
            actual=dict(step=step+1,objective=objective,objective_update_ordinal=objective_ordinal,
                        sample_signature=b.canonical_hash(self.order),real_supervision_elements=self.elements,
                        effective_entity_patch_tokens=self.tokens,supervision_by_field=dict(self.fields),
                        source_window_presentations_by_vehicle=dict(self.cars),original_cache_presentations=dict(self.caches),
                        source_window_presentations=len(self.order),source_center_fallback_real_elements=self.fallback)
            for key,value in actual.items():
                expected = row[key]
                if isinstance(value,dict):
                    import json
                    expected=json.loads(expected) if isinstance(expected,str) else expected
                elif isinstance(value,int):
                    expected=int(expected)
                require(value==expected,"Original/new pretraining source sequence or budget differs: "+key)
            lr=train.learning_rate(step+1,settings["steps"],settings["learning_rate"],settings["warmup_fraction"])
            require(math.isclose(lr,float(row["learning_rate"]),rel_tol=1e-12,abs_tol=1e-15),"Original/new pretraining learning rate differs")
        return examples


def diagnostic_evidence(folder):
    """Read existing source fits and paired fields; never tune from scores."""
    fits=r.read_csv(folder/"probe_source_fit.csv")
    validation=r.read_csv(folder/"probe_summary.csv")
    require(fits and validation,"Completed diagnostic source/validation tables required")
    vehicles=r.read_csv(folder/"probe_per_vehicle.csv")
    parsed=[]
    for row in vehicles:
        value=dict(row)
        for key in ("windows","elements"):value[key]=int(row[key])
        for key in ("mae","mse"):
            value[key]=float(row[key])
            require(math.isfinite(value[key]) and value[key]>=0,"Invalid existing per-vehicle diagnostic error")
        parsed.append(value)
    checked=diag.aggregate_probe_metrics(parsed)
    identity=("architecture",)+diag.PROBE_KEYS+("method",)
    old_index={tuple(row[k] for k in identity):row for row in validation}
    require(len(old_index)==len(validation)==len(checked),"Existing diagnostic summary grid differs")
    for row in checked:
        original=old_index[tuple(row[k] for k in identity)]
        require(all(row[k]==int(original[k]) for k in ("vehicles","windows","elements")),"Existing diagnostic vehicle coverage differs")
        require(all(math.isclose(row[k],float(original[k]),rel_tol=1e-12,abs_tol=1e-12) for k in ("mae_vehicle_macro","mse_vehicle_macro")),"Existing diagnostic vehicle/field macro differs")
    metrics={(row["architecture"],)+tuple(row[k] for k in diag.PROBE_KEYS):row for row in validation if row["method"]=="probe"}
    require(len(metrics)==sum(row["method"]=="probe" for row in validation),"Duplicate diagnostic probe summary")
    rows=[]
    for row in fits:
        key=(row["architecture"],)+tuple(row[k] for k in diag.PROBE_KEYS)
        mse,constant=float(row["source_mse"]),float(row["source_intercept_mse"])
        require(math.isfinite(mse) and math.isfinite(constant) and mse>=0 and constant>=0,"Invalid source diagnostic MSE")
        match=metrics.get(key)
        value={k:row[k] for k in ("architecture",)+diag.PROBE_KEYS}
        value.update(source_vehicles=int(row["source_vehicles"]),source_elements=int(row["source_elements"]),
                     source_mse=mse,source_constant_mse=constant,
                     source_fit_fraction=None if constant<=1e-12 else mse/constant,
                     validation_mse=None if match is None else float(match["mse_vehicle_macro"]),
                     validation_mae=None if match is None else float(match["mae_vehicle_macro"]))
        rows.append(value)
    require({row["target"] for row in rows}=={"restore","future_residual","history_level","history_change"},"Diagnostic target inventory differs")
    return rows


def compare_logs(current,previous,keys):
    require(len(current)==len(previous),"Matched update count differs")
    for left,right in zip(current,previous):
        for key in keys:
            require(str(left[key])==str(right[key]),"Matched committed source log differs: "+key)


def model_costs(settings,pretrain_dir,pretrained):
    initial=control.initial_payload(pretrain_dir,pretrained,"hierarchical")
    baseline=pre.new_model("hierarchical",settings,torch.device("cpu"))
    baseline_count=sum(p.numel() for p in baseline.parameters())
    result=[]; first=None
    for variant in le.VARIANTS:
        model=le.new_model(variant,settings,torch.device("cpu"))
        state=st.encoder_state(model)
        require(all(key in state and torch.equal(value,state[key]) for key,value in initial["encoder_state"].items()),"New encoder common initialization differs from original step zero")
        if first is not None:
            require(set(first)==set(model.state_dict()) and all(torch.equal(value,model.state_dict()[key]) for key,value in first.items()),"Candidate/ablation initial tensors differ")
        first={key:value.detach().clone() for key,value in model.state_dict().items()}
        total=sum(p.numel() for p in model.parameters())
        result.append(dict(architecture=variant,output_width=model.width,total_parameters=total,
                           encoder_parameters=sum(v.numel() for v in state.values()),baseline_total_parameters=baseline_count,
                           extra_parameters_vs_baseline=total-baseline_count,
                           common_original_initial_tensors_match=True,base_visibility="hierarchical",
                           route_input="local_patch" if variant=="local_context" else "final_context",
                           matrix_operations_equal_within_new_pair=True))
    require(result[0]["total_parameters"]==result[1]["total_parameters"],"Candidate/ablation capacity differs")
    return result


def fixed_references(ctx,task):
    choose=lambda row:row["architecture"]=="hierarchical" and row["checkpoint_selection"]=="fixed_final" and row["task"]==task
    return ([row for row in r.read_csv(ctx.supervised_dir/"validation_coverage.csv") if choose(row)],
            [row for row in r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv") if choose(row)])


def run_pretraining(ctx,args,out,digest,config,old,api):
    out.mkdir(exist_ok=True)
    pool=old["source_pool"]
    require(b.canonical_hash(pool)==old["source_pool_sha256"],"Original source pool changed")
    dataset=MatchedPretrainData(ctx.supervised_dir,ctx.source_manifest,pool,ctx.scaler,ctx.settings,cache_mib=ctx.train_settings["example_cache_mib"])
    logs=r.read_csv(args.pretrain_dir/"hierarchical/training_log.csv")
    compare_logs(logs,r.read_csv(args.pretrain_dir/"flat/training_log.csv"),
                 ("objective","sample_signature","real_supervision_elements","supervision_by_field","source_window_presentations_by_vehicle","effective_entity_patch_tokens"))
    jobs=[]
    for variant in le.VARIANTS:
        checks=out/"source_checks"/variant; checks.mkdir(parents=True,exist_ok=True)
        factory=lambda unused,settings,device:le.new_model(variant,settings,device)
        check_api=le.make_api(pre,dict(new_model=factory))
        check_api.source_checks(ctx,pool,checks,digest)
        dataset.bind(logs,config["settings"])
        jobs.append(api.train_job(variant,dataset,pool,out,digest,config["settings"],ctx.device))
    api.paired_source_check(jobs,out)
    for job in jobs:
        compare_logs(r.read_csv(out/job["architecture"]/"training_log.csv"),logs,
                     ("objective","objective_update_ordinal","sample_signature","real_supervision_elements","supervision_by_field","source_window_presentations_by_vehicle","original_cache_presentations","source_window_presentations","effective_entity_patch_tokens"))
    return jobs


def run_transfer(ctx,args,out,digest,config,jobs,api):
    out.mkdir(exist_ok=True)
    dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
    connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
    result=[]
    try:
        for info in jobs:
            variant=info["architecture"]
            payload=torch.load(r.inside(args.output_dir/"pretrain",info["encoder_file"]),map_location="cpu",weights_only=True)
            for task in transfer.TASKS:
                logs=r.read_csv(args.transfer_dir/("hierarchical_"+task)/"training_log.csv")
                dataset.bind(task,logs,config["head_settings"])
                result.append(api.train_job(variant,task,dataset,out,digest,ctx,config["head_settings"],info,payload,connection,fixed_references(ctx,task)))
    finally:
        connection.close()
    api.aggregate(out,result,ctx)
    for job in result:
        compare_logs(r.read_csv(out/(job["architecture"]+"_"+job["task"])/"training_log.csv"),
                     r.read_csv(args.transfer_dir/("hierarchical_"+job["task"])/"training_log.csv"),control.BUDGET_KEYS)
    return result


def comparisons(out,reference):
    old_rows=r.read_csv(reference/"transfer_per_vehicle.csv")
    old_summary=r.read_csv(reference/"transfer_summary.csv")
    new_rows=r.read_csv(out/"transfer_per_vehicle.csv")
    new_summary=r.read_csv(out/"transfer_summary.csv")
    fields,vehicles,summaries=[],[],[]
    for against in ("context_only","flat","hierarchical"):
        right_rows=new_rows if against=="context_only" else old_rows
        right_summary=new_summary if against=="context_only" else old_summary
        def chosen(rows,name):
            return [dict(row,architecture="paired_structure") for row in rows if row["architecture"]==name and row["stage"]=="final"]
        pair=control.paired_tables(chosen(new_rows,"local_context"),chosen(right_rows,against),chosen(new_summary,"local_context"),chosen(right_summary,against))
        for destination,rows in zip((fields,vehicles,summaries),pair):
            for row in rows:
                row.pop("architecture")
                difference=row["P_minus_R"]
                benefit=row.get("P_benefit")
                if benefit is None and difference is not None:
                    benefit=-difference if row["metric"]=="normalized_mae" else difference
                row.update(candidate="local_context",reference=against,
                           candidate_benefit=benefit)
                destination.append(row)
    for name,rows in (("structure_comparison_fields.csv",fields),("structure_comparison_vehicles.csv",vehicles),("structure_comparison_summary.csv",summaries)):
        train.atomic_csv(out/name,rows)
    return summaries


def full_results(out,reference,diagnostic):
    """Keep all four encoders and fixed strong references, within each scope."""
    references={}
    for row in r.read_csv(diagnostic/"full_task_decomposition.csv"):
        identity=(row["task"],row["scope"],row["field"],row["metric"])
        value=None if row["strong_reference"]=="" else float(row["strong_reference"])
        if identity in references:
            require(references[identity][1]==value,"Historical strong references disagree across architectures")
        references[identity]=(row["strong_reference_method"],value)
    rows=[]
    for folder in (reference,out):
        for row in r.read_csv(folder/"transfer_summary.csv"):
            if row["stage"]!="final" or row["method"]!="neural":continue
            for metric in (("ndcg","recall") if row["task"]=="C" else ("normalized_mae",)):
                method,value=references[(row["task"],row["scope"],row["field"],metric)]
                score=float(row[metric+"_vehicle_macro"])
                rows.append(dict(architecture=row["architecture"],task=row["task"],scope=row["scope"],field=row["field"],metric=metric,
                                 vehicles=int(row["vehicles_scored"]),score=score,strong_reference_method=method,strong_reference=value,
                                 score_minus_reference=None if value is None else score-value))
    train.atomic_csv(out/"full_model_results.csv",rows)
    return rows


def run_mechanism(ctx,args,out,digest,jobs,head_jobs,diagnostic,api):
    out.mkdir(exist_ok=True)
    selected=b.read_json(args.diagnostic_dir/"diagnostic_selection.json")
    connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        require(selected==diag.selection(ctx,connection,diagnostic["config"]["windows_per_vehicle"]),"Original fixed diagnostic selection differs")
    finally:
        connection.close()
    options=SimpleNamespace(**dict(vars(args),pretrain_dir=args.output_dir/"pretrain",transfer_dir=args.output_dir/"transfer",
                                   max_elements=diagnostic["config"]["max_elements"],ridge_alpha=diagnostic["config"]["ridge_alpha"]))
    dataset=transfer.SourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
    metrics,audits,unsupported,source=[],[],[],[]
    for variant in le.VARIANTS:
        values=api.run_architecture(ctx,dataset,selected,variant,dict(jobs=jobs),dict(jobs=head_jobs),out/variant,digest,options)
        for destination,rows in zip((metrics,audits,unsupported,source),values):destination.extend(rows)
    old=r.read_csv(args.diagnostic_dir/"probe_per_vehicle.csv")
    keys=diag.PROBE_KEYS+("method","vehicle_id")
    old_index={tuple(row[k] for k in keys):row for row in old if row["architecture"]=="hierarchical"}
    for variant in le.VARIANTS:
        current={tuple(row[k] for k in keys):row for row in metrics if row["architecture"]==variant}
        require(set(current)==set(old_index),"Fixed mechanism probe field/vehicle grid differs")
        require(all(int(row["windows"])==current[key]["windows"] and int(row["elements"])==current[key]["elements"] for key,row in old_index.items()),"Fixed mechanism probe denominators differ")
    for name,rows in (("probe_per_vehicle.csv",metrics),("probe_summary.csv",diag.aggregate_probe_metrics(metrics)),("probe_source_fit.csv",source),("sample_coverage.csv",audits)):
        train.atomic_csv(out/name,rows)
    f.atomic_json(out/"unsupported_probe_fields.json",unsupported)
    # Pair identical fields first, then equal fields within each vehicle.
    current={tuple(row[k] for k in ("architecture",)+keys):row for row in metrics}
    paired=[]
    for row in metrics:
        if row["architecture"]!="local_context" or row["stage"]!="final" or row["method"]!="probe":continue
        identity=tuple(row[k] for k in keys)
        reference=current[("context_only",)+identity]
        previous=old_index[identity]
        value={k:row[k] for k in diag.PROBE_KEYS+("vehicle_id",)}
        value.update(windows=row["windows"],elements=row["elements"],candidate_mae=row["mae"],ablation_mae=reference["mae"],
                     previous_hierarchical_mae=float(previous["mae"]),candidate_benefit=reference["mae"]-row["mae"])
        paired.append(value)
    train.atomic_csv(out/"mechanism_paired_fields.csv",paired)
    grouped=defaultdict(lambda:defaultdict(list))
    for row in paired:grouped[(row["target"],row["base_kind"])][row["vehicle_id"]].append(row)
    summary=[]
    for (target,kind),cars in sorted(grouped.items()):
        a=[np.mean([r["candidate_mae"] for r in rows]) for rows in cars.values()]
        z=[np.mean([r["ablation_mae"] for r in rows]) for rows in cars.values()]
        previous=[np.mean([r["previous_hierarchical_mae"] for r in rows]) for rows in cars.values()]
        delta=np.asarray(z)-a
        summary.append(dict(target=target,base_kind=kind,vehicles=len(cars),candidate_mae=float(np.mean(a)),ablation_mae=float(np.mean(z)),
                            previous_hierarchical_mae=float(np.mean(previous)),candidate_benefit=float(delta.mean()),
                            median_vehicle_benefit=float(np.median(delta)),candidate_better=int((delta>0).sum()),
                            ablation_better=int((delta<0).sum()),tied=int((delta==0).sum())))
    train.atomic_csv(out/"mechanism_comparison.csv",summary)
    return summary


def format_report(report,summary,mechanism,results):
    lines=["LOCAL_SHARED","config_sha256="+report["config_sha256"],
           "development shared pretraining + identical frozen ABC heads; one candidate and one route ablation",
           "COMPARISON candidate reference task metric vehicles candidate_macro reference_macro candidate_benefit candidate_better reference_better tied"]
    for row in summary:
        if row["scope"]=="all_real" and row["field"]==transfer.OVERALL:
            lines.append("COMPARISON "+" ".join(str(row[k]) for k in ("candidate","reference","task","metric","vehicles_scored","P_macro","R_macro","candidate_benefit","P_better","R_better","tied")))
    lines.append("RESULT model task scope metric vehicles score strong_method strong_value score_minus_reference")
    for row in results:
        if row["architecture"] in le.VARIANTS and row["scope"]=="shared_statistical" and row["field"]==transfer.OVERALL:
            lines.append("RESULT "+" ".join(str(row[k]) for k in ("architecture","task","scope","metric","vehicles","score","strong_reference_method","strong_reference","score_minus_reference")))
    lines.append("MECHANISM target base_kind vehicles candidate_mae ablation_mae previous_hierarchical_mae candidate_benefit candidate_better ablation_better")
    for row in mechanism:
        lines.append("MECHANISM "+" ".join(str(row[k]) for k in ("target","base_kind","vehicles","candidate_mae","ablation_mae","previous_hierarchical_mae","candidate_benefit","candidate_better","ablation_better")))
    for row in report["model_costs"]:
        lines.append("COST "+" ".join(str(row[k]) for k in ("architecture","output_width","total_parameters","extra_parameters_vs_baseline")))
    for row in report["pretraining_jobs"]:
        lines.append("ENCODER "+" ".join(str(row[k]) for k in ("architecture","completed_optimizer_updates","encoder_sha256","train_seconds","peak_allocated_bytes")))
    lines += ["matched_original_pretrain_and_head_source_budgets=True","full_original_ABC_denominators_and_statistics_verified=True",
              "same_encoder_SHA_for_ABC=True","fixed_mechanism_probe_selection_and_coverage=True","mechanism_claim_not_automatically_decided=True","END_LOCAL_SHARED"]
    return "\n".join(lines)+"\n"


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","scaler-file","input-validation-file","baseline-dir","supervised-dir","pretrain-dir","transfer-dir","diagnostic-dir","output-dir"):
        result.add_argument("--"+name,type=Path,required=True)
    result.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    result.add_argument("--resume",action="store_true")
    return result


def run(args):
    for key in ("pretrain_dir","transfer_dir","diagnostic_dir","output_dir"):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    for path in (args.pretrain_dir,args.transfer_dir,args.diagnostic_dir):
        require(args.output_dir!=path and path not in args.output_dir.parents and args.output_dir not in path.parents,"Output overlaps immutable structural references")
    print("Checking completed pretraining, transfer and diagnostic artifacts...",flush=True)
    old=control.completed_input(args.pretrain_dir,"pretrain","complete_shared_pretraining")
    previous=control.completed_input(args.transfer_dir,"transfer",transfer.STATUS)
    diagnostic=control.completed_input(args.diagnostic_dir,"diagnostic",diag.STATUS)
    original_control=Path(diagnostic["config"]["control_dir"]).expanduser().resolve()
    require(args.output_dir!=original_control and original_control not in args.output_dir.parents
            and args.output_dir not in original_control.parents,"Output overlaps the immutable random-control reference")
    args.steps=old["config"]["settings"]["steps"]
    ctx=rt.preflight(args)
    for value in (old,previous,diagnostic):
        control.check_code(value["config"])
        require(value["training_roles"]==["source"] and not value["target_used"],"Reference role boundary differs")
        for key,expected in (("SUPERVISED_report_sha256",f.sha256(ctx.supervised_dir/"run_report.json")),("source_manifest_sha256",ctx.SUPERVISED_report["source_manifest_sha256"]),
                             ("scaler_sha256",f.sha256(ctx.scaler_file)),("input_validation_sha256",f.sha256(ctx.input_validation_file)),("index_sha256",ctx.index["sha256"])):
            require(value["config"][key]==expected,"Reference data binding differs: "+key)
    require(not old["validation_used"] and not old["C_supervision_used"] and not old["supervised_SUPERVISED_initialization"],"Original pretraining provenance differs")
    require(previous["pretrain_report_sha256"]==f.sha256(args.pretrain_dir/"pretrain_run_report.json")
            and diagnostic["config"]["input_report_sha256"]["pretrain_dir"]==f.sha256(args.pretrain_dir/"pretrain_run_report.json")
            and diagnostic["config"]["input_report_sha256"]["transfer_dir"]==f.sha256(args.transfer_dir/"transfer_run_report.json"),"Reference linkage differs")
    config=rt.make_config(ctx,args,VERSION,(sys.modules[__name__],le,pre,diag,control,transfer,st,rt,f,b,n,control.p,d,control.m,train,r,control.br),
        dict(pretrain_dir=str(args.pretrain_dir),transfer_dir=str(args.transfer_dir),diagnostic_dir=str(args.diagnostic_dir),
             report_sha256={key:f.sha256(getattr(args,key)/name) for key,name in (("pretrain_dir","pretrain_run_report.json"),("transfer_dir","transfer_run_report.json"),("diagnostic_dir","diagnostic_run_report.json"))},
             variants=list(le.VARIANTS),head_settings=previous["config"]["settings"],base_visibility="hierarchical",
             candidate="local_context",ablation="context_only",training_roles=["source"],evaluation_roles=["validation"],
             target_used=False,confirmatory_result=False,mechanism_diagnostic_config=diagnostic["config_sha256"]))
    require(config["settings"]==old["config"]["settings"],"Original pretraining optimization settings differ")
    for key in control.RUNTIME:
        if key!="settings":
            require(config[key]==old["config"][key]==previous["config"][key],"Original/new runtime differs: "+key)
    costs=model_costs(config["settings"],args.pretrain_dir,old)
    digest=b.canonical_hash(config)
    pre_api,transfer_api,diag_api=apis()
    with rt.run_directory(ctx,args,config,"local") as out:
        try:
            report=rt.read_completed(out,"local",digest,STATUS)
            if report is not None:
                print((out/"summary_report.txt").read_text(),end="",flush=True)
                return report
            f.atomic_json(out/"local_status.json",dict(status="source_pretraining_then_frozen_ABC_and_fixed_diagnostics",completion_expected=False))
            train.atomic_csv(out/"input_diagnostic_source_fit_audit.csv",diagnostic_evidence(args.diagnostic_dir))
            train.atomic_csv(out/"model_costs.csv",costs)
            jobs=run_pretraining(ctx,args,out/"pretrain",digest,config,old,pre_api)
            head_jobs=run_transfer(ctx,args,out/"transfer",digest,config,jobs,transfer_api)
            summary=comparisons(out/"transfer",args.transfer_dir)
            results=full_results(out/"transfer",args.transfer_dir,args.diagnostic_dir)
            mechanism=run_mechanism(ctx,args,out/"mechanism",digest,jobs,head_jobs,diagnostic,diag_api)
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,pretraining_jobs=jobs,transfer_jobs=head_jobs,model_costs=costs,
                        training_roles=["source"],evaluation_roles=["validation"],target_used=False,source_scaler_refitted=False,
                        original_results_modified=False,same_encoder_SHA_reused_for_ABC=True,matched_original_source_budgets=True,
                        fixed_mechanism_probe_coverage=True,full_original_task_denominator_match=True,confirmatory_result=False,
                        mechanism_established=False,comparison_scope="single-seed development; original baselines have fewer parameters; candidate/ablation matched")
            (out/"summary_report.txt").write_text(format_report(report,summary,mechanism,results),encoding="utf-8")
            rt.write_completed(out,"local",report)
            print((out/"summary_report.txt").read_text(),end="",flush=True)
            return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,sqlite3.Error,csv.Error,KeyboardInterrupt) as exc:
            rt.fail(out,"local",exc)
            raise


if __name__=="__main__":
    parser_=parser()
    try:run(parser_.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,sqlite3.Error,csv.Error) as exc:
        parser_.exit(2,f"Local shared encoder stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
