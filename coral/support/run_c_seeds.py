#!/usr/bin/env python3
"""Run c seeds."""
import sys
sys.dont_write_bytecode = True

import csv
import sqlite3
from pathlib import Path

import numpy as np
import torch

import train_c_bounded as stage
import run_seed_controls as ab_stage
import c_seed_results as results

f,b,n,rt,r = stage.f,stage.b,stage.n,stage.rt,stage.r
control,enc,d,train,transfer = stage.control,stage.enc,stage.d,stage.train,stage.transfer
require=rt.require
VERSION,PREFIX,STATUS,SEEDS=results.VERSION,results.PREFIX,results.STATUS,results.SEEDS


def roots(args,seed,arm):
    return args.ridge_shared_dir if seed==17 and arm=="P" else args.seed_controls_dir/("seed_"+str(seed))/arm


def authenticate(args):
    ctx,old,structure,pretrain,info,payload,heads,huber=stage.previous.authenticate(args)
    ranking=control.completed_input(args.ranking_dir,stage.previous.PREFIX,stage.previous.STATUS)
    bounded=control.completed_input(args.bounded_dir,stage.PREFIX,stage.STATUS)
    ab=control.completed_input(args.seed_controls_dir,ab_stage.PREFIX,ab_stage.STATUS)
    require(ranking["config_sha256"]==args.expected_ranking_config and bounded["config_sha256"]==args.expected_bounded_config
            and ab["config_sha256"]==args.expected_ab_config,"Unexpected completed C/AB configuration")
    for report in (ranking,bounded,ab):control.check_code(report["config"])
    rt.check_files(args.seed_controls_dir,ab["nested_completion_files"])
    require(bounded["config"]["ranking_report_sha256"]==f.sha256(args.ranking_dir/"c_ranking_run_report.json")
            and bounded["config"]["original_C_report_sha256"]==f.sha256(args.c_structure_dir/"c_structure_run_report.json"),"Bounded C upstream binding differs")
    require(ab["config"]["seeds"]==list(SEEDS) and ab["all_seed_results_retained"] and ab["source_sequence_and_supervision_matched"]
            and ab["source_order_fixed_across_seeds"] and ab["random_encoder_is_corresponding_original_step_zero"],"AB seed protocol differs")
    for report in (bounded,ab):
        require(not report["target_used"] and report["training_roles"]==["source"] and report["evaluation_roles"]==["validation"],"Unexpected training/evaluation role")
        require(all(report["config"][key]==old["config"][key] for key in control.BINDINGS+control.RUNTIME),"Common data/runtime/budget differs")
    require(bounded["encoder_sha256"]==info["encoder_sha256"] and bounded["retained_AB_sha256"]=={key:heads[key]["sha256"] for key in ("A","B")}
            and not bounded["shared_encoder_updated"] and not bounded["AB_retrained"] and bounded["primary_C_variant"]==stage.ARMS[0],"Bounded primary/AB differs")
    scale=b.read_json(args.bounded_dir/"source_scale.json")
    require(scale["config_sha256"]==bounded["config_sha256"] and f.sha256(args.bounded_dir/"source_scale.json")==bounded["source_scale_sha256"]
            and scale["pair_budget"]==bounded["source_pair_budget"] and not scale["source_target_values_used_for_scale"]
            and scale["encoder_forward_calls"]==scale["new_optimizer_updates"]==0,"Source scale binding differs")
    scale_rows=r.read_csv(args.bounded_dir/"source_scale_per_vehicle.csv")
    medians=[float(row["median_positive_gap"]) for row in scale_rows if row["median_positive_gap"]!=""]
    require(len(scale_rows)==scale["source_vehicles"] and len(medians)==scale["informative_vehicles"] and float(np.median(medians))==scale["pair_budget"]
            and sum(int(row["source_queries"]) for row in scale_rows)==scale["input_presentations"],"Source scale aggregate differs")
    lineage={}
    rows=r.read_csv(args.seed_controls_dir/"encoder_lineage.csv")
    require(len(rows)==6 and {(int(row["training_seed"]),row["arm"]) for row in rows}=={(seed,arm) for seed in SEEDS for arm in ("P","R")},"AB encoder inventory differs")
    for row in rows:
        seed,arm=int(row["training_seed"]),row["arm"]
        root=roots(args,seed,arm);file=root/("shared_encoder/encoder.pt" if seed==17 and arm=="P" else "encoder.pt")
        rt.check_files(root,{file.relative_to(root).as_posix():row["encoder_sha256"]})
        loaded=torch.load(file,map_location="cpu",weights_only=True)
        require(enc.encoder_digest(enc.load_encoder_payload(loaded))==row["encoder_digest"],"AB encoder tensor differs")
        lineage[(seed,arm)]=dict(row,actual_encoder_file=file)
    c17={};saved17={}
    for arm in ("P","R"):
        architecture=stage.ARMS[0 if arm=="P" else 1];identity=lineage[(17,arm)]
        einfo=dict(encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
        job,saved,state=transfer.verify_job(args.bounded_dir/(architecture+"_C"),bounded["config_sha256"],bounded["config"]["settings"]["steps"],einfo,ctx)
        require(job is not None and job==next(job for job in bounded["jobs"] if job["architecture"]==architecture)
                and float(saved["head"]["pair_budget"])==scale["pair_budget"],"Seed17 C reuse binding differs")
        c17[arm]=dict(seed=17,arm=arm,root=args.bounded_dir,job=job,reused=True);saved17[arm]=saved
    normalization={key:value for key,value in saved17["P"]["head"].items() if key.startswith("prior.")}
    ab_index={}
    for entry in ab["jobs"]:
        seed,arm,job=entry["seed"],entry["arm"],entry["job"];task=job["task"]
        identity=lineage[(seed,arm)];root=roots(args,seed,arm)
        file=root/(job["architecture"]+"_"+task)/job["head_checkpoint"]
        require(job["encoder_sha256"]==identity["encoder_sha256"] and job["encoder_digest_before"]==job["encoder_digest_after"]==identity["encoder_digest"],"AB job and lineage differ")
        rt.check_files(root,{file.relative_to(root).as_posix():job["head_checkpoint_sha256"]})
        saved=torch.load(file,map_location="cpu",weights_only=True)
        require(saved["task"]==task and saved["architecture"]=="statistics_neural" and saved["encoder_sha256"]==identity["encoder_sha256"]
                and saved["encoder_digest"]==identity["encoder_digest"] and saved["completed_steps"]==bounded["config"]["settings"]["steps"],"AB head identity differs")
        buffers={key:value for key,value in saved["head"].items() if key.startswith("prior.")}
        require(buffers.keys()==normalization.keys() and all(torch.equal(value,buffers[key]) for key,value in normalization.items()),"AB/C source normalization differs")
        ab_index[(seed,arm,task)]=dict(entry,root=root)
    require(set(ab_index)=={(seed,arm,task) for seed in SEEDS for arm in ("P","R") for task in ("A","B")},"AB head inventory differs")
    for saved in saved17.values():require(all(torch.equal(value,saved["head"][key]) for key,value in normalization.items()),"C17 P/R normalization differs")
    return ctx,bounded,ab,scale,lineage,c17,ab_index,saved17["P"]


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    protected=[Path(__file__).resolve().parent]+[value if value.is_dir() else value.parent for key,value in vars(args).items() if isinstance(value,Path) and key!="output_dir"]
    require(all(args.output_dir!=path and args.output_dir not in path.parents and path not in args.output_dir.parents for path in protected),"Output overlaps protected inputs/code")
    print("Authenticate completed C, all six AB encoder files and common source normalization...",flush=True)
    ctx,bounded,ab,scale,lineage,c17,ab_index,saved=authenticate(args)
    args.steps=bounded["config"]["settings"]["steps"]
    config=rt.make_config(ctx,args,VERSION,(sys.modules[__name__],results),dict(seeds=list(SEEDS),tasks=["C"],primary_result="fixed_final_all_three_seeds",
        bounded_dir=str(args.bounded_dir),seed_controls_dir=str(args.seed_controls_dir),ranking_dir=str(args.ranking_dir),
        inherited_bounded_config_sha256=bounded["config_sha256"],inherited_AB_config_sha256=ab["config_sha256"],
        bounded_report_sha256=f.sha256(args.bounded_dir/"c_bounded_run_report.json"),
        AB_report_sha256=f.sha256(args.seed_controls_dir/"seed_controls_run_report.json"),AB_lineage_sha256=f.sha256(args.seed_controls_dir/"encoder_lineage.csv"),
        source_scale_sha256=f.sha256(args.bounded_dir/"source_scale.json"),source_pair_budget=scale["pair_budget"],source_scale_refitted=False,
        source_order="fixed_original",head_definition=bounded["config"]["readout"],loss=bounded["config"]["loss"],
        main_comparisons=["P_vs_history_prior","P_vs_R"],secondary_comparisons=["R_vs_history_prior"],
        new_pretrain_updates=0,new_AB_updates=0,training_roles=["source"],evaluation_roles=["validation"],confirmatory_result=False))
    config["code_sha256"].update(bounded["config"]["code_sha256"]);config["code_sha256"].update(ab["config"]["code_sha256"])
    for key in control.RUNTIME:require(config[key]==bounded["config"][key],"Runtime or budget differs: "+key)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            finished=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if finished is not None:
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return finished
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="training_only_seed29_43_C_heads",completion_expected=False))
            for name in ("source_scale.json","source_scale_per_vehicle.csv"):
                stage.previous.old_c.copy_bound(args.bounded_dir/name,out/name,bounded["files"][name])
            for name,sha in scale["files"].items():stage.previous.old_c.copy_bound(args.bounded_dir/"source_calibration"/name,out/"source_calibration"/name,sha)
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            examples=stage.previous.fixed_source_examples(dataset)
            api=stage.task_api(stage.c.models_from_head(saved["head"]),scale["pair_budget"],stage.evaluate_api(args.c_structure_dir,examples))
            source_log=r.read_csv(args.bounded_dir/(stage.ARMS[0]+"_C/training_log.csv"))
            other_log=r.read_csv(args.bounded_dir/(stage.ARMS[1]+"_C/training_log.csv"))
            require(len(source_log)==len(other_log)==args.steps,"Seed17 source log length differs")
            for left,right in zip(source_log,other_log):control.check_budget(left,right)
            old_initial=torch.load(args.bounded_dir/(stage.ARMS[0]+"_C/head_000000.pt"),map_location="cpu",weights_only=True)
            covers,metrics=r.read_csv(ctx.supervised_dir/"validation_coverage.csv"),r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            select=lambda row:row["architecture"]=="hierarchical" and row["task"]=="C" and row["checkpoint_selection"]=="fixed_final"
            references=([row for row in covers if select(row)],[row for row in metrics if select(row)])
            runs=[c17["P"],c17["R"]];budgets=[]
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
            try:
                for seed in SEEDS[1:]:
                    settings=dict(config["settings"],seed=seed)
                    for arm in ("P","R"):
                        architecture=stage.ARMS[0 if arm=="P" else 1];identity=lineage[(seed,arm)]
                        folder=out/("seed_"+str(seed))/arm;folder.mkdir(parents=True,exist_ok=True)
                        stage.previous.old_c.copy_bound(identity["actual_encoder_file"],folder/"encoder.pt",identity["encoder_sha256"])
                        payload=torch.load(folder/"encoder.pt",map_location="cpu",weights_only=True)
                        einfo=dict(architecture=architecture,encoder_file="encoder.pt",encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
                        dataset.bind("C",source_log,settings)
                        job=api.train_job(architecture,"C",dataset,folder,digest,ctx,settings,einfo,payload,connection,references)
                        initial=torch.load(folder/(architecture+"_C/head_000000.pt"),map_location="cpu",weights_only=True)
                        require(initial["optimizer"]==old_initial["optimizer"] and initial["head"].keys()==old_initial["head"].keys()
                                and all(torch.equal(value,old_initial["head"][key]) for key,value in initial["head"].items()),"C initial head or optimizer differs")
                        runs.append(dict(seed=seed,arm=arm,root=folder,job=job,reused=False))
            finally:connection.close()
            source_rows=[];usage=[];ledger=[]
            for entry in runs:
                job=entry["job"];folder=Path(entry["root"])/(job["architecture"]+"_C")
                logs=r.read_csv(folder/"training_log.csv")
                require(len(logs)==args.steps and job["trainable_parameter_count"]==395,"C head budget differs")
                for actual,expected in zip(logs,source_log):control.check_budget(actual,expected)
                budgets.append(dict(training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"],updates=len(logs),parameters=395,
                    source_sequence_budget_sha256=b.canonical_hash([[control.budget_value(row,key) for key in control.BUDGET_KEYS] for row in logs])))
                seconds=0.;probe_seconds=0.
                for phase,record in job["evaluations"].items():
                    path=r.inside(folder,record["path"]);report=b.read_json(path);seconds+=report["elapsed_seconds_this_completed_validation_attempt"]
                    probe=b.read_json(path.parent/"source_probe.json");probe_seconds+=probe["elapsed_seconds_this_completed_probe"]
                    require({(row["vehicle_id"],row["window_id"]) for row in probe["rows"]}=={(ex["audit"]["vehicle_id"],ex["audit"]["window_id"]) for ex in examples},"Source probe selection changed")
                    source_rows.extend(dict(row,training_seed=entry["seed"],arm=entry["arm"],stage=phase,reused=entry["reused"]) for row in probe["rows"])
                    if phase=="final":usage.append(dict(training_seed=entry["seed"],arm=entry["arm"],**{key:probe[key] for key in ("source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")}))
                ledger.append(dict(training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"],recorded_updates=job["completed_optimizer_updates"],new_updates=0 if entry["reused"] else job["completed_optimizer_updates"],
                    recorded_train_seconds=job["train_seconds_excluding_validation"],new_train_seconds=0. if entry["reused"] else job["train_seconds_excluding_validation"],new_validation_seconds=0. if entry["reused"] else seconds,new_source_probe_seconds=0. if entry["reused"] else probe_seconds))
            new_updates=sum(row["new_updates"] for row in ledger);require(new_updates==4*args.steps,"Unexpected new C updates")
            train.atomic_csv(out/"matched_source_budgets.csv",budgets);train.atomic_csv(out/"fixed_source_results.csv",source_rows);train.atomic_csv(out/"source_dependence.csv",usage);train.atomic_csv(out/"resource_ledger.csv",ledger)
            summary=results.aggregate(out,runs)
            results.archive_ABC(out,runs,ab_index,lineage,scale["pair_budget"],digest)
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,jobs=[dict(entry,root=str(entry["root"])) for entry in runs],
                new_C_updates=new_updates,new_pretrain_updates=0,new_AB_updates=0,seed17_C_reused=True,source_pair_budget=scale["pair_budget"],source_scale_refitted=False,
                inherited_source_scale_config_sha256=scale["config_sha256"],inherited_source_scale_sha256=f.sha256(out/"source_scale.json"),
                source_sequence_and_supervision_matched=True,encoder_files_exact_AB_SHA=True,ABC_source_normalization_matched=True,
                training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                inherited_C_config_sha256=bounded["config_sha256"],inherited_AB_config_sha256=ab["config_sha256"],
                committed_new_train_seconds=sum(row["new_train_seconds"] for row in ledger),completed_new_validation_seconds=sum(row["new_validation_seconds"] for row in ledger),new_source_probe_seconds=sum(row["new_source_probe_seconds"] for row in ledger),
                bootstrap="20000_pointwise_vehicle_percentile_after_fixed_seed_mean;seed=20261029;no_training_seed_resampling",total_historical_GPU_cost_known=False)
            lines=["C_SEED_CONTROLS","seeds=17,29,43","source_pair_budget="+str(scale["pair_budget"]),"seed17_C_reused=True",f"new_C_updates={new_updates}","new_AB_and_pretrain_updates=0",
                "RESULT_COLUMNS comparison metric vehicles candidate reference candidate_minus_reference seed_benefit_std positive_seeds negative_seeds vehicle_interval_lower vehicle_interval_upper"]
            for row in summary:
                if row["scope"]=="shared_statistical":lines.append("RESULT "+" ".join(str(row[key]) for key in ("comparison","metric","vehicles_scored","candidate_macro","reference_macro","benefit","seed_macro_benefit_std","positive_seeds","negative_seeds","vehicle_interval_lower","vehicle_interval_upper")))
            for row in usage:lines.append("SOURCE_DEPENDENCE "+" ".join(str(row[key]) for key in ("training_seed","arm","source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")))
            lines.extend(["ABC_encoder_SHA_and_source_normalization_matched=True","end_to_end_scratch_comparison=False","END_C_SEED_CONTROLS"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report)
            print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc);raise


def parser():
    result=stage.parser();result.description=__doc__
    for name in ("bounded-dir","seed-controls-dir"):result.add_argument("--"+name,type=Path,required=True)
    for name in ("expected-bounded-config","expected-ab-config"):result.add_argument("--"+name,required=True)
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,"C seed stage stopped; committed checkpoints retained: "+str(exc)+"\n")
