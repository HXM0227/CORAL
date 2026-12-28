#!/usr/bin/env python3
"""Run c temporal control."""
import sys
sys.dont_write_bytecode = True

import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import torch

import run_c_seeds as inherited
import c_temporal_control as model

stage=inherited.stage
f,b,r,rt,control,enc,train,transfer=stage.f,stage.b,stage.r,stage.rt,stage.control,stage.enc,stage.train,stage.transfer
require=rt.require
VERSION,PREFIX,STATUS,SEEDS=model.VERSION,model.PREFIX,model.STATUS,model.SEEDS


def authenticate(args):
    ctx,bounded,ab,scale,lineage,c17,ab_index,saved=inherited.authenticate(args)
    old=control.completed_input(args.c_seed_controls_dir,inherited.PREFIX,inherited.STATUS)
    require(old["config_sha256"]==args.expected_c_seed_config,"Unexpected completed C seed configuration")
    control.check_code(old["config"])
    require(old["inherited_C_config_sha256"]==bounded["config_sha256"] and old["inherited_AB_config_sha256"]==ab["config_sha256"]
            and old["inherited_source_scale_sha256"]==f.sha256(args.bounded_dir/"source_scale.json")
            and old["config"]["seeds"]==list(SEEDS) and not old["target_used"]
            and old["training_roles"]==["source"] and old["evaluation_roles"]==["validation"]
            and all(old["config"][k]==bounded["config"][k] for k in control.BINDINGS+control.RUNTIME),"Completed C common bindings differ")
    require(len(old["jobs"])==6 and {(e["seed"],e["arm"]) for e in old["jobs"]}=={(s,a) for s in SEEDS for a in ("P","R")},"Completed C inventory differs")
    runs=[]
    for entry in old["jobs"]:
        seed,arm=entry["seed"],entry["arm"];identity=lineage[(seed,arm)]
        # Use the committed portable snapshots; never trust report root paths.
        folder=args.c_seed_controls_dir/("seed_"+str(seed))/arm
        manifest=b.read_json(folder/"abc_manifest.json");info=manifest["encoder"];head=manifest["heads"]["C"]
        require(manifest["parent_config_sha256"]==old["config_sha256"] and manifest["training_seed"]==seed and manifest["arm"]==arm
                and manifest["pair_budget"]==scale["pair_budget"] and info["sha256"]==identity["encoder_sha256"]
                and info["digest"]==identity["encoder_digest"] and head["sha256"]==entry["job"]["head_checkpoint_sha256"],"C snapshot binding differs")
        rt.check_files(folder,{info["file"]:info["sha256"],head["file"]:head["sha256"]})
        # Evaluations/logs stay in their original committed job folders.
        root=args.bounded_dir if seed==17 else args.c_seed_controls_dir/("seed_"+str(seed))/arm
        einfo=dict(encoder_sha256=info["sha256"],encoder_digest=info["digest"])
        job,checkpoint,_=transfer.verify_job(root/(entry["job"]["architecture"]+"_C"),head["config_sha256"],old["config"]["settings"]["steps"],einfo,ctx)
        require(job==entry["job"] and checkpoint["head"].keys()==saved["head"].keys()
                and all(torch.equal(v,checkpoint["head"][k]) for k,v in saved["head"].items() if k.startswith("prior."))
                and float(checkpoint["head"]["pair_budget"])==scale["pair_budget"],"C job/source normalization differs")
        runs.append(dict(seed=seed,arm=arm,root=root,job=job,reused=True))
    return ctx,old,scale,lineage,runs,saved


def task_api(models,budget,evaluate):
    shared=SimpleNamespace(**dict(vars(stage.st),load_encoder_payload=enc.load_encoder_payload,encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder,task:model.FrozenStatisticsCRanker(encoder,models,budget)))
    neural=SimpleNamespace(**dict(vars(stage.n),supervised_loss=stage.previous.rank.supervised_loss))
    return stage.le.make_api(transfer,dict(st=shared,n=neural,evaluate=evaluate,ARCHITECTURES=(model.ARM,),TASKS=("C",)))


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    protected=[Path(__file__).resolve().parent]+[v if v.is_dir() else v.parent for k,v in vars(args).items() if isinstance(v,Path) and k!="output_dir"]
    require(all(args.output_dir!=p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected),"Output overlaps protected inputs/code")
    print("Authenticate completed C/AB; only three statistics-only C heads can train...",flush=True)
    ctx,old,scale,lineage,runs,saved=authenticate(args)
    args.steps=old["config"]["settings"]["steps"]
    config=rt.make_config(ctx,args,VERSION,(sys.modules[__name__],model),dict(seeds=list(SEEDS),tasks=["C"],architectures=[model.ARM],
        c_seed_controls_dir=str(args.c_seed_controls_dir),inherited_C_seed_config_sha256=old["config_sha256"],
        inherited_C_seed_report_sha256=f.sha256(args.c_seed_controls_dir/(inherited.PREFIX+"_run_report.json")),
        source_pair_budget=scale["pair_budget"],source_scale_sha256=f.sha256(args.bounded_dir/"source_scale.json"),
        intervention="zero_neural_columns_inside_C_head_for_all_training_and_evaluation;retain_statistics_and_history_prior",
        comparisons=[x[0] for x in model.COMPARISONS],primary_comparisons=["P_vs_S","R_vs_S","S_vs_history_prior"],
        allocated_parameters=2*enc.FEATURE_WIDTH+ctx.train_settings["width"]+1,effective_input_weights=2*enc.FEATURE_WIDTH+1,
        loss=old["config"]["loss"],head_definition=old["config"]["head_definition"],source_order="fixed_original",
        encoder_updated=False,new_pretrain_updates=0,new_AB_updates=0,new_original_C_updates=0,source_scale_refitted=False,
        same_allocated_parameters=True,same_effective_capacity=False,total_FLOPs_matched=False,
        training_roles=["source"],evaluation_roles=["validation"],confirmatory_result=False))
    config["code_sha256"].update(old["config"]["code_sha256"])
    for k in control.RUNTIME:require(config[k]==old["config"][k],"Control runtime/budget differs: "+k)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            done=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if done is not None:
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return done
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="training_statistics_only_C_controls",completion_expected=False))
            for name in ("source_scale.json","source_scale_per_vehicle.csv"):
                stage.previous.old_c.copy_bound(args.bounded_dir/name,out/name,f.sha256(args.bounded_dir/name))
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            examples=stage.previous.fixed_source_examples(dataset)
            api=task_api(stage.c.models_from_head(saved["head"]),scale["pair_budget"],stage.evaluate_api(args.c_structure_dir,examples))
            first=next(e for e in runs if e["seed"]==17 and e["arm"]=="P")
            source=Path(first["root"])/(first["job"]["architecture"]+"_C")
            source_log=r.read_csv(source/"training_log.csv")
            original_initial=torch.load(source/"head_000000.pt",map_location="cpu",weights_only=True)
            covers,metrics=r.read_csv(ctx.supervised_dir/"validation_coverage.csv"),r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            choose=lambda row:row["architecture"]=="hierarchical" and row["task"]=="C" and row["checkpoint_selection"]=="fixed_final"
            refs=([row for row in covers if choose(row)],[row for row in metrics if choose(row)])
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
            try:
                for seed in SEEDS:
                    folder=out/("seed_"+str(seed));folder.mkdir(exist_ok=True)
                    identity=lineage[(seed,"P")]
                    stage.previous.old_c.copy_bound(identity["actual_encoder_file"],folder/"encoder.pt",identity["encoder_sha256"])
                    payload=torch.load(folder/"encoder.pt",map_location="cpu",weights_only=True)
                    info=dict(architecture=model.ARM,encoder_file="encoder.pt",encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"])
                    settings=dict(config["settings"],seed=seed);dataset.bind("C",source_log,settings)
                    job=api.train_job(model.ARM,"C",dataset,folder,digest,ctx,settings,info,payload,connection,refs)
                    initial=torch.load(folder/(model.ARM+"_C/head_000000.pt"),map_location="cpu",weights_only=True)
                    require(initial["optimizer"]==original_initial["optimizer"] and initial["head"].keys()==original_initial["head"].keys()
                            and all(torch.equal(v,original_initial["head"][k]) for k,v in initial["head"].items()),"Matched control initialization differs")
                    runs.append(dict(seed=seed,arm="S",root=folder,job=job,reused=False))
            finally:connection.close()
            budgets,ledger,source_rows,usage=[],[],[],[]
            for entry in runs:
                job=entry["job"];folder=Path(entry["root"])/(job["architecture"]+"_C");logs=r.read_csv(folder/"training_log.csv")
                require(len(logs)==len(source_log)==args.steps and job["trainable_parameter_count"]==config["allocated_parameters"],"Control update/capacity differs")
                for actual,expected in zip(logs,source_log):control.check_budget(actual,expected)
                if entry["arm"]=="S":
                    state=torch.load(folder/job["head_checkpoint"],map_location="cpu",weights_only=True)["head"]
                    start=2*enc.FEATURE_WIDTH
                    require(not bool(torch.count_nonzero(state["output.weight"][:,start:start+config["settings"]["width"]])),"Control learned temporal coefficients")
                budgets.append(dict(training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"],updates=len(logs),
                    allocated_parameters=job["trainable_parameter_count"],effective_input_weights=config["effective_input_weights"] if entry["arm"]=="S" else job["trainable_parameter_count"],
                    source_sequence_budget_sha256=b.canonical_hash([[control.budget_value(row,k) for k in control.BUDGET_KEYS] for row in logs])))
                seconds=probe_seconds=0.
                for phase,record in job["evaluations"].items():
                    path=r.inside(folder,record["path"]);validation=b.read_json(path);probe=b.read_json(path.parent/"source_probe.json")
                    seconds+=validation["elapsed_seconds_this_completed_validation_attempt"];probe_seconds+=probe["elapsed_seconds_this_completed_probe"]
                    require({(v["vehicle_id"],v["window_id"]) for v in probe["rows"]}=={(e["audit"]["vehicle_id"],e["audit"]["window_id"]) for e in examples},"Fixed source queries differ")
                    if entry["arm"]=="S":require(probe["source_neural_weight_norm"]==0. and probe["maximum_latent_zero_score_change"]==0. and not probe["shared_state_dependence_on_fixed_source"],"Control still uses temporal state")
                    source_rows.extend(dict(v,training_seed=entry["seed"],arm=entry["arm"],stage=phase,reused=entry["reused"]) for v in probe["rows"])
                    if phase=="final":usage.append(dict(training_seed=entry["seed"],arm=entry["arm"],**{k:probe[k] for k in ("source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")}))
                ledger.append(dict(training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"],recorded_updates=len(logs),new_updates=0 if entry["reused"] else len(logs),
                    recorded_train_seconds=job["train_seconds_excluding_validation"],new_train_seconds=0. if entry["reused"] else job["train_seconds_excluding_validation"],
                    new_validation_seconds=0. if entry["reused"] else seconds,new_source_probe_seconds=0. if entry["reused"] else probe_seconds))
            require(sum(v["new_updates"] for v in ledger)==3*args.steps,"Unexpected attribution training budget")
            for name,rows in (("matched_source_budgets.csv",budgets),("resource_ledger.csv",ledger),("fixed_source_results.csv",source_rows),("source_dependence.csv",usage)):
                train.atomic_csv(out/name,rows)
            summary=model.aggregate(out,runs)
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,jobs=[dict(e,root=str(e["root"])) for e in runs],
                new_C_updates=3*args.steps,new_pretrain_updates=0,new_AB_updates=0,new_original_C_updates=0,added_training_seeds=[],existing_seeds=list(SEEDS),
                source_pair_budget=scale["pair_budget"],source_scale_refitted=False,original_C_unchanged=True,AB_new_evaluation=False,shared_encoder_updated=False,
                source_sequence_and_supervision_matched=True,same_allocated_parameters=True,same_effective_capacity=False,
                inherited_C_seed_config_sha256=old["config_sha256"],inherited_source_scale_sha256=f.sha256(out/"source_scale.json"),
                training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                committed_new_train_seconds=sum(v["new_train_seconds"] for v in ledger),completed_new_validation_seconds=sum(v["new_validation_seconds"] for v in ledger),
                new_source_probe_seconds=sum(v["new_source_probe_seconds"] for v in ledger),total_historical_GPU_cost_known=False,
                statistical_boundary="fixed_seed_mean_then_vehicle_bootstrap;no_seed_resampling;no_equivalence_claim;development_only")
            lines=["C_TEMPORAL_CONTROL","existing_seeds=17,29,43;added_seeds=none","original_C_unchanged=True;new_AB_and_pretrain_updates=0",
                "new_statistics_C_updates="+str(3*args.steps),"source_pair_budget="+str(scale["pair_budget"]),
                f"allocated_parameters={config['allocated_parameters']};S_effective_input_weights={config['effective_input_weights']};same_effective_capacity=False",
                "RESULT_COLUMNS comparison metric vehicles candidate reference difference positive_seeds negative_seeds vehicle_lower vehicle_upper"]
            for row in summary:
                if row["scope"]=="shared_statistical":lines.append("RESULT "+" ".join(str(row[k]) for k in ("comparison","metric","vehicles_scored","candidate_macro","reference_macro","benefit","positive_seeds","negative_seeds","vehicle_interval_lower","vehicle_interval_upper")))
            for row in usage:lines.append("SOURCE_DEPENDENCE "+" ".join(str(row[k]) for k in ("training_seed","arm","source_neural_weight_norm","maximum_latent_zero_score_change","shared_state_dependence_on_fixed_source")))
            lines.extend(["no_model_selection=True;confirmatory_result=False;no_temporal_state_is_not_no_history","END_C_TEMPORAL_CONTROL"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report)
            print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True);return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc);raise


def parser():
    result=inherited.parser();result.description=__doc__
    result.add_argument("--c-seed-controls-dir",type=Path,required=True)
    result.add_argument("--expected-c-seed-config",required=True)
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,"C attribution stage stopped; committed checkpoints retained: "+str(exc)+"\n")
