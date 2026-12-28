#!/usr/bin/env python3
"""Train c ranking."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import train_c_ranker as old_c
import pretrain_encoder as pretrain
import c_ranking_loss as rank

f, b, n, st, rt = old_c.f, old_c.b, old_c.n, old_c.st, old_c.rt
c, enc, le, control = old_c.c, old_c.enc, old_c.le, old_c.control
r, d, train, transfer, m = old_c.r, old_c.d, old_c.train, old_c.transfer, old_c.m
require = rt.require
VERSION, PREFIX, STATUS, ARMS = rank.VERSION, rank.PREFIX, rank.STATUS, rank.ARMS


def fixed_source_examples(dataset):
    result = []
    for vehicle in sorted(dataset.pools["C"])[:8]:
        for index in dataset.pools["C"][vehicle][:2]:
            result.append(dataset.example(index, "C"))
    require(result and all(d.real_count(example) > 0 for example in result), "No fixed legal source C examples")
    return result


def probe_record(path, model, examples, token):
    anchor = path.with_name(path.stem + "_state.json")
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["token"] == token and state["sha256"] == f.sha256(path), "Fixed source probe changed")
        return b.read_json(path)
    require(not path.exists(), "Uncommitted source probe needs integrity review")
    device=next(model.parameters()).device
    if device.type=="cuda":torch.cuda.synchronize(device)
    started=time.perf_counter()
    result = dict(rank.source_probe(model, examples), token=token,
        source_signature=b.canonical_hash([(ex["audit"]["vehicle_id"],ex["audit"]["window_id"]) for ex in examples]))
    if device.type=="cuda":torch.cuda.synchronize(device)
    result["elapsed_seconds_this_completed_probe"]=time.perf_counter()-started
    f.atomic_json(path, result)
    f.atomic_json(anchor, dict(token=token, sha256=f.sha256(path)))
    return result


def evaluator(old_root, examples):
    def evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        require(task == "C", "C-only objective experiment cannot evaluate A/B")
        out = folder / "validation" / stage
        out.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=stage))
        probe_record(out/"source_probe.json", model, examples, token)
        path = out/"validation_report.json"
        if stage == "final":
            old_c.evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references)
            report = b.read_json(path)
        else:
            require(stage == "zero", "Unknown C phase")
            source = old_root/"prior_linear_C"
            saved = torch.load(source/"head_000000.pt", map_location="cpu", weights_only=True)
            model.head.assert_initial()
            current = model.head.state_dict()
            require(current.keys() == saved["head"].keys() and all(torch.equal(v.cpu(),saved["head"][key].cpu()) for key,v in current.items()), "C zero head/buffers differ")
            original = source/"validation/zero/validation_report.json"
            original_report = transfer.verify_validation(source,dict(path=original.relative_to(source).as_posix(),sha256=f.sha256(original)),ctx.archives)
            require(original_report["stage"] == "zero" and original_report["task"] == "C"
                    and original_report["head_sha256"] == f.sha256(source/"head_000000.pt"), "Original zero C binding differs")
            if path.exists():
                record = dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))
                report = transfer.verify_validation(folder,record,ctx.archives)
                require(report["token"] == token and report["zero_result_reused"] is True, "C zero reuse changed")
                return record
            for name,sha in original_report["files"].items():
                old_c.copy_bound(r.inside(original.parent,name),r.inside(out,name),sha)
            records=[]
            for item in original_report["vehicle_records"]:
                old_c.copy_bound(r.inside(original.parent,item["record"]),r.inside(out,item["record"]),item["record_sha256"])
                state=b.read_json(r.inside(original.parent,item["state"]));state["token"]=token
                f.atomic_json(r.inside(out,item["state"]),state)
                records.append(dict(record=item["record"],record_sha256=item["record_sha256"],state=item["state"],state_sha256=f.sha256(r.inside(out,item["state"]))))
            report=dict(original_report,token=token,head_sha256=weight_sha,encoder_sha256=encoder_sha,vehicle_records=records,
                zero_result_reused=True,new_full_validation_forward=False,original_validation_report_sha256=f.sha256(original),
                elapsed_seconds_this_completed_validation_attempt=0.)
        report["files"].update({name:f.sha256(out/name) for name in ("source_probe.json","source_probe_state.json")})
        f.atomic_json(path,report)
        return dict(path=path.relative_to(folder).as_posix(),sha256=f.sha256(path))
    return evaluate


def task_api(models, evaluate):
    shared=SimpleNamespace(**dict(vars(st),load_encoder_payload=enc.load_encoder_payload,encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder,task:c.FrozenCRanker(encoder,models,"prior_linear")))
    neural=SimpleNamespace(**dict(vars(n),supervised_loss=rank.supervised_loss))
    return le.make_api(transfer,dict(st=shared,n=neural,evaluate=evaluate,ARCHITECTURES=ARMS,TASKS=("C",)))


def authenticate(args):
    old=control.completed_input(args.ridge_shared_dir,"ridge_shared",old_c.prior.STATUS)
    previous=control.completed_input(args.c_structure_dir,"c_structure",old_c.STATUS)
    require(old["config_sha256"] == args.expected_ridge_config and previous["config_sha256"] == args.expected_c_config,"Unexpected original configuration")
    ctx=rt.preflight(args,require_abc=True)
    original_pretrain,_,_,_=old_c.prior.check_inputs(ctx,args)
    info,payload,heads=old_c.retained_inputs(ctx,args,old)
    control.check_code(previous["config"])
    require(previous["config"]["original_report_sha256"] == f.sha256(args.ridge_shared_dir/"ridge_shared_run_report.json")
            and previous["config"]["encoder_sha256"] == info["encoder_sha256"]
            and previous["retained_AB_sha256"] == {key:heads[key]["sha256"] for key in ("A","B")}
            and all(previous["config"][key] == old["config"][key] for key in control.BINDINGS+control.RUNTIME),"Original C/AB provenance differs")
    for label,folder in (("pretrain",args.pretrain_dir),("transfer",args.transfer_dir),("ridge",args.ridge_dir)):
        require(old["config"][label+"_report_sha256"] == f.sha256(folder/(label+"_run_report.json")),"Upstream original reference changed")
    origin=next(job for job in original_pretrain["jobs"] if job["architecture"]=="hierarchical")
    base=torch.load(r.inside(args.pretrain_dir,origin["encoder_file"]),map_location="cpu",weights_only=True)
    require(enc.encoder_digest(enc.load_encoder_payload(enc.export_payload(base))) == info["encoder_digest"],"C is not using the original AB pretrained state")
    huber=next(job for job in previous["jobs"] if job["architecture"]=="prior_linear")
    require(huber["encoder_sha256"] == info["encoder_sha256"] and previous["primary_C_variant"]=="prior_contrast","Huber control identity differs")
    return ctx,old,previous,original_pretrain,info,payload,heads,huber


def random_export(out, original, args, digest):
    base=control.initial_payload(args.pretrain_dir,original,"hierarchical")
    payload=enc.export_payload(base)
    folder=out/"random_encoder";folder.mkdir(exist_ok=True)
    file,anchor=folder/"encoder.pt",folder/"state.json"
    if anchor.exists():
        state=b.read_json(anchor)
        require(state["config_sha256"]==digest and state["encoder_digest"]==payload["encoder_digest"],"Random encoder anchor differs")
        rt.check_files(folder,{"encoder.pt":state["encoder_sha256"]})
        payload=torch.load(file,map_location="cpu",weights_only=True)
        require(enc.encoder_digest(enc.load_encoder_payload(payload))==state["encoder_digest"],"Random encoder tensor differs")
    else:
        require(not (out/"rank_random_C/state.json").exists(),"Random encoder anchor missing after training")
        control.p.atomic_torch(file,payload)
        f.atomic_json(anchor,dict(config_sha256=digest,encoder_sha256=f.sha256(file),encoder_digest=payload["encoder_digest"]))
    return dict(encoder_file="random_encoder/encoder.pt",encoder_sha256=f.sha256(file),encoder_digest=payload["encoder_digest"]),payload,base


def check_budget_and_initial(out, jobs, old_root, huber):
    expected=r.read_csv(old_root/"prior_linear_C/training_log.csv")
    old_initial=torch.load(old_root/"prior_linear_C/head_000000.pt",map_location="cpu",weights_only=True)
    rows=[]
    for job in jobs:
        folder=out/(job["architecture"]+"_C")
        initial=torch.load(folder/"head_000000.pt",map_location="cpu",weights_only=True)
        require(initial["optimizer"]==old_initial["optimizer"] and initial["head"].keys()==old_initial["head"].keys()
                and all(torch.equal(value,old_initial["head"][key]) for key,value in initial["head"].items()),"C initial head or optimizer differs from Huber control")
        require(job["trainable_parameter_count"]==huber["trainable_parameter_count"],"C readout parameter count changed")
        logs=r.read_csv(folder/"training_log.csv")
        require(len(logs)==len(expected)==job["completed_optimizer_updates"],"C update inventory differs")
        for actual,reference in zip(logs,expected):control.check_budget(actual,reference)
        rows.append(dict(architecture=job["architecture"],updates=len(logs),head_parameters=job["trainable_parameter_count"],
            real_label_elements=sum(int(row["real_supervision_elements"]) for row in logs),
            effective_entity_patch_tokens=sum(int(row["effective_entity_patch_tokens"]) for row in logs),
            source_window_presentations=sum(sum(control.budget_value(row,"source_window_presentations_by_vehicle").values()) for row in logs),
            source_sequence_and_budget_sha256=b.canonical_hash([[control.budget_value(row,key) for key in control.BUDGET_KEYS] for row in logs])))
    train.atomic_csv(out/"matched_budgets.csv",rows)


def tables_for(root,job):
    folder=root/(job["architecture"]+"_C")
    result={name:[] for name in ("summary","per_vehicle","coverage")}
    for stage,record in job["evaluations"].items():
        path=r.inside(folder,record["path"]).parent
        for name in result:
            result[name].extend(dict(row,architecture=job["architecture"],encoder_sha256=job["encoder_sha256"],stage=stage)
                               for row in r.read_csv(path/("validation_"+name+".csv")))
    return result


def comparisons(out,jobs,old_root,huber):
    all_tables={name:[] for name in ("summary","per_vehicle","coverage")}
    by_arm={}
    for root,job in [(out,job) for job in jobs]+[(old_root,huber)]:
        tables=tables_for(root,job)
        by_arm[job["architecture"]]=tables
        for name in all_tables:all_tables[name].extend(tables[name])
    for name,rows in all_tables.items():train.atomic_csv(out/("transfer_"+name+".csv"),rows)
    fields,vehicles,summary=[],[],[]
    def choose(rows,method="neural",scope=None):
        return [dict(row,architecture="paired_C",method="neural") for row in rows if row["stage"]=="final" and row.get("method")==method and (scope is None or row["scope"]==scope)]
    p=by_arm["rank_pretrained"]
    for label,ref,method in (("rank_vs_Huber",by_arm["prior_linear"],"neural"),("pretrained_vs_random",by_arm["rank_random"],"neural"),("rank_vs_history_prior",p,"history_relative_bias")):
        scope="shared_statistical" if method=="history_relative_bias" else None
        pairs=control.paired_tables(choose(p["per_vehicle"],scope=scope),choose(ref["per_vehicle"],method,scope),choose(p["summary"],scope=scope),choose(ref["summary"],method,scope))
        for target,rows in zip((fields,vehicles,summary),pairs):target.extend(dict(row,comparison=label) for row in rows)
    for name,rows in (("comparison_fields.csv",fields),("comparison_per_vehicle.csv",vehicles),("comparison_summary.csv",summary)):
        train.atomic_csv(out/name,rows)
    return summary


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    protected=[Path(__file__).resolve().parent]+[value if value.is_dir() else value.parent for key,value in vars(args).items() if isinstance(value,Path) and key!="output_dir"]
    require(all(args.output_dir!=path and args.output_dir not in path.parents and path not in args.output_dir.parents for path in protected),"Output overlaps protected input/code")
    print("Authenticating completed seed17 C/AB and paired source-only pretraining...",flush=True)
    ctx,old,previous,original,info,payload,heads,huber=authenticate(args)
    args.steps=huber["completed_optimizer_updates"]
    modules=(sys.modules[__name__],rank,old_c,c,enc,old_c.prior,le,control,transfer,st,rt,f,b,n,control.p,d,m,train,r,old_c.prior.br,pretrain)
    config=rt.make_config(ctx,args,VERSION,modules,dict(ridge_shared_dir=str(args.ridge_shared_dir),c_structure_dir=str(args.c_structure_dir),pretrain_dir=str(args.pretrain_dir),
        original_ridge_report_sha256=f.sha256(args.ridge_shared_dir/"ridge_shared_run_report.json"),original_C_report_sha256=f.sha256(args.c_structure_dir/"c_structure_run_report.json"),
        original_pretrain_report_sha256=f.sha256(args.pretrain_dir/"pretrain_run_report.json"),encoder_sha256=info["encoder_sha256"],
        tasks=["C"],architectures=list(ARMS),primary_C_variant="rank_pretrained",loss="detached_NDCG_weighted_pair_logistic;linear_gain;top_ceil_10percent;tie_expected_absolute_discount;query_normalized;sigma1",
        readout="unchanged_prior_linear_396_features_plus_offset",pair_block=rank.PAIR_BLOCK,encoder_frozen=True,
        training_roles=["source"],evaluation_roles=["validation"],confirmatory_result=False,source_probe_rule="first8_sorted_source_vehicles_first2_original_C_records"))
    for key in control.RUNTIME:require(config[key]==previous["config"][key],"Original/new runtime or head budget differs: "+key)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            report=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if report is not None:
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True)
                return report
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="training_C_ranking_heads_only",completion_expected=False))
            manifest=old_c.retain(out,args,info,heads)
            models=c.models_from_head(heads["C"]["saved"]["head"])
            random_info,random_payload,initial=random_export(out,original,args,digest)
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            examples=fixed_source_examples(dataset)
            api=task_api(models,evaluator(args.c_structure_dir,examples))
            old_logs=r.read_csv(args.c_structure_dir/"prior_linear_C/training_log.csv")
            coverage,metrics=r.read_csv(ctx.supervised_dir/"validation_coverage.csv"),r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            choose=lambda row:row["architecture"]=="hierarchical" and row["task"]=="C" and row["checkpoint_selection"]=="fixed_final"
            refs=([row for row in coverage if choose(row)],[row for row in metrics if choose(row)])
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
            jobs=[]
            try:
                for arm,encoder_info,encoder_payload in ((ARMS[0],info,payload),(ARMS[1],random_info,random_payload)):
                    dataset.bind("C",old_logs,config["settings"])
                    jobs.append(api.train_job(arm,"C",dataset,out,digest,ctx,config["settings"],dict(encoder_info,architecture=arm),encoder_payload,connection,refs))
            finally:connection.close()
            check_budget_and_initial(out,jobs,args.c_structure_dir,huber)
            old_probe_folder=out/"huber_reference";old_probe_folder.mkdir(exist_ok=True)
            source_rows=[];usage={};probe_seconds=[]
            for root,job,epayload in [(out,job,payload if job["architecture"]==ARMS[0] else random_payload) for job in jobs]+[(args.c_structure_dir,huber,payload)]:
                for stage in ("zero","final"):
                    folder=root/(job["architecture"]+"_C")
                    if root==out:
                        result=b.read_json(folder/"validation"/stage/"source_probe.json")
                    else:
                        file=folder/("head_000000.pt" if stage=="zero" else job["head_checkpoint"])
                        model=c.FrozenCRanker(enc.load_encoder_payload(epayload,ctx.device),models,"prior_linear")
                        model.head.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["head"],strict=True)
                        result=probe_record(old_probe_folder/("source_probe_"+stage+".json"),model,examples,b.canonical_hash(dict(config=digest,head=f.sha256(file))))
                    source_rows.extend(dict(row,architecture=job["architecture"],stage=stage) for row in result["rows"])
                    probe_seconds.append(result["elapsed_seconds_this_completed_probe"])
                    if stage=="final":usage[job["architecture"]]={key:result[key] for key in ("source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")}
            train.atomic_csv(out/"fixed_source_results.csv",source_rows)
            train.atomic_csv(out/"parameter_counts.csv",[dict(architecture=job["architecture"],trainable_head_parameters=job["trainable_parameter_count"],
                ranking_weight_parameters=job["trainable_parameter_count"]-1,calibration_offset_affects_ranking=False,
                calibration_offset_receives_loss_gradient=job["architecture"]=="prior_linear",encoder_frozen=True,
                updates=job["completed_optimizer_updates"],new_updates=0 if job["architecture"]=="prior_linear" else job["completed_optimizer_updates"])
                for job in jobs+[huber]])
            paired=comparisons(out,jobs,args.c_structure_dir,huber)
            manifest.update(version=VERSION,config_sha256=digest,primary_C_variant="rank_pretrained")
            candidate=next(job for job in jobs if job["architecture"]==ARMS[0])
            manifest["heads"]["C"]=dict(file="rank_pretrained_C/"+candidate["head_checkpoint"],sha256=candidate["head_checkpoint_sha256"],config_sha256=digest,
                branch="learned_shared_encoder_C_linear_ranking_loss",uses_shared_state=True)
            f.atomic_json(out/"bundle_manifest.json",manifest)
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,jobs=jobs,encoder_digest=info["encoder_digest"],
                encoder_sha256=info["encoder_sha256"],random_encoder_sha256=random_info["encoder_sha256"],paired_initial_checkpoint_sha256=initial["original_checkpoint_sha256"],
                retained_AB_sha256={key:heads[key]["sha256"] for key in ("A","B")},same_encoder_SHA_for_primary_ABC=True,
                shared_encoder_updated=False,AB_retrained=False,AB_new_evaluation=False,source_scaler_refitted=False,source_Ridge_refitted=False,
                primary_C_variant="rank_pretrained",primary_result="fixed_final_no_prior_fallback",new_C_head_updates=sum(job["completed_optimizer_updates"] for job in jobs),
                reused_Huber_control=dict(root=str(args.c_structure_dir),job=huber),shared_state_source_diagnostics=usage,
                fixed_source_probe_queries_per_arm_phase=len(examples),fixed_source_probe_queries_total=len(examples)*6,diagnostic_forward_calls_total=len(examples)*12,
                source_probe_scope="fixed_source_only_not_extra_optimizer_updates_or_confirmatory_evidence",
                training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                new_committed_head_train_seconds=sum(job["train_seconds_excluding_validation"] for job in jobs),
                new_source_probe_seconds=sum(probe_seconds),
                new_completed_validation_seconds=sum(b.read_json(r.inside(out/(job["architecture"]+"_C"),record["path"]))["elapsed_seconds_this_completed_validation_attempt"] for job in jobs for record in job["evaluations"].values()),
                timing_scope="committed_train_completed_full_validation_and_fixed_source_probes;other_preflight_copy_and_interrupted_time_excluded",
                ranking_capacity_matched=True,Huber_calibration_offset_not_used_by_pair_loss=True,parameter_count_matched=True,total_FLOPs_matched=False)
            lines=["C_RANKING_LOSS","config_sha256="+digest,"encoder_sha256="+info["encoder_sha256"],
                "PRIMARY_C=rank_pretrained_fixed_final;historical_prior_is_reference_only",
                "RESULT_COLUMNS comparison metric vehicles candidate reference candidate_minus_reference candidate_better reference_better tied"]
            for row in paired:
                if row["scope"]=="shared_statistical" and row["field"]==transfer.OVERALL:
                    lines.append("RESULT "+" ".join(str(row[key]) for key in ("comparison","metric","vehicles_scored","P_macro","R_macro","P_minus_R","P_better","R_better","tied")))
            for arm,data in usage.items():lines.append("SOURCE_DEPENDENCE "+arm+" "+str(data["source_neural_weight_norm"])+" "+str(data["maximum_latent_zero_score_change"])+" "+str(data["shared_state_dependence_on_fixed_source"]))
            lines.extend(["A_B_and_shared_encoder_updated=False","new_C_updates="+str(report["new_C_head_updates"]),"no_new_validation_or_target_selection_rule=True","END_C_RANKING_LOSS"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report)
            print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True)
            return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc)
            raise


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","scaler-file","input-validation-file","baseline-dir","supervised-dir","pretrain-dir","transfer-dir","ridge-dir","ridge-shared-dir","c-structure-dir","output-dir"):
        result.add_argument("--"+name,type=Path,required=True)
    result.add_argument("--expected-ridge-config",required=True)
    result.add_argument("--expected-c-config",required=True)
    result.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    result.add_argument("--resume",action="store_true")
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,f"C ranking experiment stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
