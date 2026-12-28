#!/usr/bin/env python3
"""Train c bounded."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import train_c_ranking as previous
import c_bounded as bounded

f,b,n,st,rt = previous.f,previous.b,previous.n,previous.st,previous.rt
c,enc,le,control = previous.c,previous.enc,previous.le,previous.control
r,d,train,transfer = previous.r,previous.d,previous.train,previous.transfer
require = rt.require
VERSION,PREFIX,STATUS,ARMS = bounded.VERSION,bounded.PREFIX,bounded.STATUS,bounded.ARMS


def calibrate(dataset, out, digest):
    """All frozen source C windows, median within car then across cars."""
    folder=out/"source_calibration";folder.mkdir(exist_ok=True)
    cars=sorted(dataset.pools["C"])
    require(bool(cars), "No source C calibration pool")
    records=[];seconds=0.
    for number,car in enumerate(cars,1):
        indices=dataset.pools["C"][car]
        signature=b.canonical_hash([dataset.records[index] for index in indices])
        path=folder/(hashlib.sha256(car.encode()).hexdigest()+".json")
        state_path=path.with_suffix(".state.json")
        if state_path.exists():
            state=b.read_json(state_path)
            require(state["config_sha256"] == digest and state["sha256"] == f.sha256(path), "Source calibration checkpoint differs")
            row=b.read_json(path)
            require(row["vehicle_id"] == car and row["source_records_sha256"] == signature, "Source calibration pool changed")
        else:
            started=time.perf_counter();gaps=[]
            for index in indices:
                example=dataset.example(index,"C")
                require(example["audit"]["vehicle_id"] == car, "Source calibration car changed")
                inputs,_=n.collate_examples([example])
                gap=bounded.positive_gap(inputs)
                if gap is not None:gaps.append(gap)
            row=dict(vehicle_id=car,source_records_sha256=signature,source_queries=len(indices),informative_queries=len(gaps),
                     no_positive_gap_queries=len(indices)-len(gaps),median_positive_gap=float(np.median(gaps)) if gaps else None,
                     elapsed_seconds=time.perf_counter()-started)
            f.atomic_json(path,row)
            f.atomic_json(state_path,dict(config_sha256=digest,sha256=f.sha256(path)))
        records.append(row);seconds+=row["elapsed_seconds"]
        print(f"C source-only scale {number}/{len(cars)} {car}",flush=True)
    values=[row["median_positive_gap"] for row in records if row["median_positive_gap"] is not None]
    require(values and all(math.isfinite(value) and value>0 for value in values), "No informative legal source prior gap; no C head trained")
    budget=float(np.median(values))
    result=dict(config_sha256=digest,pair_budget=budget,source_vehicles=len(records),informative_vehicles=len(values),
                input_presentations=sum(row["source_queries"] for row in records),source_target_values_used_for_scale=False,
                common_loader_constructs_source_targets=True,encoder_forward_calls=0,new_optimizer_updates=0,
                rule="median_across_informative_source_vehicles_of_within_vehicle_median_of_window_positive_adjacent_legal_prior_gaps",
                elapsed_seconds=seconds,files={path.name:f.sha256(path) for path in sorted(folder.glob("*.json"))})
    path=out/"source_scale.json"
    if path.exists():require(b.read_json(path)==result,"Completed source scale changed")
    else:f.atomic_json(path,result)
    train.atomic_csv(out/"source_scale_per_vehicle.csv",records)
    return result


def evaluate_api(old_root, examples):
    def evaluate(model,task,stage,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references):
        require(task=="C","Bounded experiment is C-only")
        out=folder/"validation"/stage;out.mkdir(parents=True,exist_ok=True)
        token=b.canonical_hash(dict(config=digest,head=weight_sha,encoder=encoder_sha,task=task,stage=stage))
        previous.probe_record(out/"source_probe.json",model,examples,token)
        path=out/"validation_report.json"
        if stage=="final":
            previous.old_c.evaluate(model,task,stage,weight_sha,encoder_sha,folder,digest,ctx,connection,settings,references)
            report=b.read_json(path)
        else:
            require(stage=="zero","Unknown C phase")
            model.head.assert_initial()
            source=old_root/"prior_linear_C"
            saved=torch.load(source/"head_000000.pt",map_location="cpu",weights_only=True)["head"]
            current=model.head.prior.state_dict()
            require(all(torch.equal(value.cpu(),saved["prior."+key].cpu()) for key,value in current.items()),"C zero source buffers differ")
            require(not any(bool(torch.count_nonzero(value)) for value in model.head.parameters()),"C zero readout is not exactly zero")
            original=source/"validation/zero/validation_report.json"
            reference=transfer.verify_validation(source,dict(path=original.relative_to(source).as_posix(),sha256=f.sha256(original)),ctx.archives)
            require(reference["task"]=="C" and reference["stage"]=="zero" and reference["head_sha256"]==f.sha256(source/"head_000000.pt"),"Original zero binding differs")
            if path.exists():
                record=dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))
                report=transfer.verify_validation(folder,record,ctx.archives)
                require(report["token"]==token and report["zero_result_reused"],"Bounded zero reuse differs")
                return record
            for name,sha in reference["files"].items():previous.old_c.copy_bound(r.inside(original.parent,name),r.inside(out,name),sha)
            records=[]
            for item in reference["vehicle_records"]:
                previous.old_c.copy_bound(r.inside(original.parent,item["record"]),r.inside(out,item["record"]),item["record_sha256"])
                state=b.read_json(r.inside(original.parent,item["state"]));state["token"]=token
                f.atomic_json(r.inside(out,item["state"]),state)
                records.append(dict(record=item["record"],record_sha256=item["record_sha256"],state=item["state"],state_sha256=f.sha256(r.inside(out,item["state"]))))
            report=dict(reference,token=token,head_sha256=weight_sha,encoder_sha256=encoder_sha,vehicle_records=records,
                        zero_result_reused=True,new_full_validation_forward=False,original_validation_report_sha256=f.sha256(original),
                        zero_reuse_basis="all_readout_weights_zero;identical_source_buffers;unchanged_history_prior;bounded_correction_algebraically_zero",
                        elapsed_seconds_this_completed_validation_attempt=0.)
        report["files"].update({name:f.sha256(out/name) for name in ("source_probe.json","source_probe_state.json")})
        f.atomic_json(path,report)
        return dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))
    return evaluate


def task_api(models,budget,evaluate):
    shared=SimpleNamespace(**dict(vars(st),load_encoder_payload=enc.load_encoder_payload,encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder,task:bounded.FrozenBoundedCRanker(encoder,models,budget)))
    neural=SimpleNamespace(**dict(vars(n),supervised_loss=previous.rank.supervised_loss))
    return le.make_api(transfer,dict(st=shared,n=neural,evaluate=evaluate,ARCHITECTURES=ARMS,TASKS=("C",)))


def compare(out,jobs,args,ranking,huber):
    tables={name:[] for name in ("summary","per_vehicle","coverage")};by_arm={}
    for root,job in [(out,job) for job in jobs]+[(args.ranking_dir,job) for job in ranking["jobs"]]+[(args.c_structure_dir,huber)]:
        data=previous.tables_for(root,job);by_arm[job["architecture"]]=data
        for name in tables:tables[name].extend(data[name])
    for name,rows in tables.items():train.atomic_csv(out/("transfer_"+name+".csv"),rows)
    def select(rows,method="neural",scope=None):
        return [dict(row,architecture="paired_C",method="neural") for row in rows if row["stage"]=="final" and row["method"]==method and (scope is None or row["scope"]==scope)]
    results=[[],[],[]];candidate=by_arm[ARMS[0]]
    for label,arm,method in (("bounded_vs_unbounded","rank_pretrained","neural"),("pretrained_vs_random",ARMS[1],"neural"),
                             ("bounded_vs_Huber","prior_linear","neural"),("bounded_vs_history_prior",ARMS[0],"history_relative_bias")):
        reference=by_arm[arm];scope="shared_statistical" if method!="neural" else None
        pairs=control.paired_tables(select(candidate["per_vehicle"],scope=scope),select(reference["per_vehicle"],method,scope),
                                    select(candidate["summary"],scope=scope),select(reference["summary"],method,scope))
        for target,rows in zip(results,pairs):target.extend(dict(row,comparison=label) for row in rows)
    for name,rows in zip(("comparison_fields.csv","comparison_per_vehicle.csv","comparison_summary.csv"),results):train.atomic_csv(out/name,rows)
    return results[-1]


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    protected=[Path(__file__).resolve().parent]+[value if value.is_dir() else value.parent for key,value in vars(args).items() if isinstance(value,Path) and key!="output_dir"]
    require(all(args.output_dir!=path and args.output_dir not in path.parents and path not in args.output_dir.parents for path in protected),"Output overlaps protected input/code")
    ctx,old,structure,original,info,payload,heads,huber=previous.authenticate(args)
    ranking=control.completed_input(args.ranking_dir,previous.PREFIX,previous.STATUS)
    require(ranking["config_sha256"]==args.expected_ranking_config,"Unexpected original ranking configuration")
    control.check_code(ranking["config"])
    require(ranking["config"]["original_C_report_sha256"]==f.sha256(args.c_structure_dir/"c_structure_run_report.json")
            and ranking["encoder_sha256"]==info["encoder_sha256"] and ranking["retained_AB_sha256"]=={key:heads[key]["sha256"] for key in ("A","B")}
            and all(ranking["config"][key]==structure["config"][key] for key in control.BINDINGS+control.RUNTIME),"Ranking provenance differs")
    args.steps=huber["completed_optimizer_updates"]
    modules=(sys.modules[__name__],bounded,previous,previous.rank,previous.old_c,c,enc,previous.old_c.prior,le,control,transfer,st,rt,f,b,n,control.p,d,previous.m,train,r,previous.old_c.prior.br,previous.pretrain)
    config=rt.make_config(ctx,args,VERSION,modules,dict(ranking_report_sha256=f.sha256(args.ranking_dir/"c_ranking_run_report.json"),
        original_C_report_sha256=f.sha256(args.c_structure_dir/"c_structure_run_report.json"),encoder_sha256=info["encoder_sha256"],tasks=["C"],architectures=list(ARMS),
        primary_C_variant=ARMS[0],loss=ranking["config"]["loss"],readout="395_linear_weights;explicit_prior_feature_removed;centered_softsign_residual;source_gap_pair_bound",
        source_scale_rule="all_frozen_source_C_queries;median_positive_adjacent_legal_prior_gap_per_query;median_within_car;median_across_informative_cars",
        encoder_frozen=True,training_roles=["source"],evaluation_roles=["validation"],confirmatory_result=False))
    for key in control.RUNTIME:require(config[key]==ranking["config"][key],"Original/new runtime or budget differs: "+key)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            finished=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if finished is not None:
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return finished
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="calibrating_source_then_training_C_heads",completion_expected=False))
            manifest=previous.old_c.retain(out,args,info,heads)
            initial=control.initial_payload(args.pretrain_dir,original,"hierarchical")
            random_job=next(job for job in ranking["jobs"] if job["architecture"]=="rank_random")
            random_file=args.ranking_dir/"random_encoder/encoder.pt"
            previous.old_c.copy_bound(random_file,out/"random_encoder/encoder.pt",random_job["encoder_sha256"])
            random_payload=torch.load(random_file,map_location="cpu",weights_only=True)
            random_digest=enc.encoder_digest(enc.load_encoder_payload(random_payload))
            require(random_digest==random_job["encoder_digest_before"]==random_job["encoder_digest_after"]==enc.encoder_digest(enc.load_encoder_payload(enc.export_payload(initial)))
                    and ranking["paired_initial_checkpoint_sha256"]==initial["original_checkpoint_sha256"],"Random encoder is not the original paired step-zero")
            random_info=dict(encoder_file="random_encoder/encoder.pt",encoder_sha256=f.sha256(random_file),encoder_digest=random_digest)
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            scale=calibrate(dataset,out,digest);budget=scale["pair_budget"]
            examples=previous.fixed_source_examples(dataset)
            models=c.models_from_head(heads["C"]["saved"]["head"])
            api=task_api(models,budget,evaluate_api(args.c_structure_dir,examples))
            logs=r.read_csv(args.ranking_dir/"rank_pretrained_C/training_log.csv")
            coverage,metrics=r.read_csv(ctx.supervised_dir/"validation_coverage.csv"),r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            choose=lambda row:row["architecture"]=="hierarchical" and row["task"]=="C" and row["checkpoint_selection"]=="fixed_final"
            refs=([row for row in coverage if choose(row)],[row for row in metrics if choose(row)])
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True);jobs=[]
            try:
                for arm,epayload,einfo in ((ARMS[0],payload,info),(ARMS[1],random_payload,random_info)):
                    dataset.bind("C",logs,config["settings"])
                    jobs.append(api.train_job(arm,"C",dataset,out,digest,ctx,config["settings"],dict(einfo,architecture=arm),epayload,connection,refs))
            finally:connection.close()
            initials=[torch.load(out/(job["architecture"]+"_C/head_000000.pt"),map_location="cpu",weights_only=True) for job in jobs]
            require(initials[0]["optimizer"]==initials[1]["optimizer"] and initials[0]["head"].keys()==initials[1]["head"].keys()
                    and all(torch.equal(value,initials[1]["head"][key]) for key,value in initials[0]["head"].items()),"P/R initial head/optimizer differs")
            budgets=[];source_rows=[];usage={};probe_seconds=0.
            for job in jobs:
                require(job["trainable_parameter_count"]==395,"Unexpected bounded C capacity")
                folder=out/(job["architecture"]+"_C");actual=r.read_csv(folder/"training_log.csv")
                require(len(actual)==len(logs)==job["completed_optimizer_updates"],"Head update inventory differs")
                for left,right in zip(actual,logs):control.check_budget(left,right)
                budgets.append(dict(architecture=job["architecture"],head_parameters=395,updates=len(actual),source_sequence_and_budget_sha256=b.canonical_hash([[control.budget_value(row,key) for key in control.BUDGET_KEYS] for row in actual])))
                for phase in ("zero","final"):
                    probe=b.read_json(folder/"validation"/phase/"source_probe.json");probe_seconds+=probe["elapsed_seconds_this_completed_probe"]
                    source_rows.extend(dict(row,architecture=job["architecture"],stage=phase,diagnostic_reused=False) for row in probe["rows"])
                    if phase=="final":usage[job["architecture"]]={key:probe[key] for key in ("source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")}
            old_rows=r.read_csv(args.ranking_dir/"fixed_source_results.csv")
            require({(row["vehicle_id"],row["window_id"]) for row in old_rows}=={(ex["audit"]["vehicle_id"],ex["audit"]["window_id"]) for ex in examples},"Fixed source diagnostic selection changed")
            source_rows.extend(dict(row,diagnostic_reused=True) for row in old_rows)
            train.atomic_csv(out/"fixed_source_results.csv",source_rows);train.atomic_csv(out/"matched_budgets.csv",budgets)
            paired=compare(out,jobs,args,ranking,huber)
            candidate=next(job for job in jobs if job["architecture"]==ARMS[0])
            manifest.update(version=VERSION,config_sha256=digest,primary_C_variant=ARMS[0])
            manifest["heads"]["C"]=dict(file=ARMS[0]+"_C/"+candidate["head_checkpoint"],sha256=candidate["head_checkpoint_sha256"],config_sha256=digest,branch="learned_bounded_shared_encoder_C",uses_shared_state=True)
            f.atomic_json(out/"bundle_manifest.json",manifest)
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,jobs=jobs,encoder_sha256=info["encoder_sha256"],encoder_digest=info["encoder_digest"],
                random_encoder_sha256=random_info["encoder_sha256"],retained_AB_sha256={key:heads[key]["sha256"] for key in ("A","B")},
                shared_encoder_updated=False,AB_retrained=False,AB_new_evaluation=False,source_scaler_refitted=False,source_Ridge_refitted=False,
                primary_C_variant=ARMS[0],primary_result="fixed_final_no_prior_fallback",new_C_head_updates=sum(job["completed_optimizer_updates"] for job in jobs),
                source_pair_budget=budget,source_scale_sha256=f.sha256(out/"source_scale.json"),scale_calibration=scale,
                shared_state_source_diagnostics=usage,new_source_probe_seconds=probe_seconds,
                new_committed_head_train_seconds=sum(job["train_seconds_excluding_validation"] for job in jobs),
                new_completed_validation_seconds=sum(b.read_json(r.inside(out/(job["architecture"]+"_C"),record["path"]))["elapsed_seconds_this_completed_validation_attempt"] for job in jobs for record in job["evaluations"].values()),
                training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                P_R_parameters_matched=True,parameters_matched_to_old_unbounded=False,bounded_head_parameters=395,old_unbounded_allocated_parameters=397,
                pairwise_score_change_bound=budget,same_source_training_sequence=True,total_FLOPs_matched=False,
                inherited_ranking_report_sha256=f.sha256(args.ranking_dir/"c_ranking_run_report.json"))
            lines=["C_BOUNDED","config_sha256="+digest,"encoder_sha256="+info["encoder_sha256"],"source_pair_budget="+str(budget),
                "PRIMARY_C=bounded_pretrained_fixed_final;historical_prior_is_reference_only",
                "RESULT_COLUMNS comparison metric vehicles candidate reference candidate_minus_reference candidate_better reference_better tied"]
            for row in paired:
                if row["scope"]=="shared_statistical" and row["field"]==transfer.OVERALL:
                    lines.append("RESULT "+" ".join(str(row[key]) for key in ("comparison","metric","vehicles_scored","P_macro","R_macro","P_minus_R","P_better","R_better","tied")))
            for arm,entry in usage.items():lines.append("SOURCE_DEPENDENCE "+arm+" "+" ".join(str(entry[key]) for key in ("source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")))
            lines.extend(["A_B_and_shared_encoder_updated=False","new_C_updates="+str(report["new_C_head_updates"]),"head_parameters=395;prior_linear_allocated_parameters=397","END_C_BOUNDED"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report)
            print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc);raise


def parser():
    result=previous.parser()
    result.description=__doc__
    result.add_argument("--ranking-dir",type=Path,required=True)
    result.add_argument("--expected-ranking-config",required=True)
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,"Bounded C experiment stopped; committed checkpoints retained: "+str(exc)+"\n")
