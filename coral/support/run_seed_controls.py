#!/usr/bin/env python3
"""Run seed controls."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import torch

import freeze_candidate as freeze
import pretrain_encoder as pretrain
import seed_control_results as results

hybrid = freeze.campaign.prior
f, b, n, st, rt = hybrid.f, hybrid.b, hybrid.n, hybrid.st, hybrid.rt
r, d, train, transfer, control = hybrid.r, hybrid.d, hybrid.train, hybrid.transfer, hybrid.control
enc, le, require = hybrid.enc, hybrid.le, rt.require
VERSION = "CORAL-seed-controls"
PREFIX = "seed_controls"
STATUS = "complete_multiseed_hybrid_controls"
SEEDS = (17, 29, 43)
TASKS = ("A", "B")


def source_log_check(actual, expected, pretraining=False):
    require(len(actual) == len(expected) and actual, "Source update inventory differs")
    if not pretraining:
        for left, right in zip(actual, expected):
            control.check_budget(left, right)
        return
    keys = ("step", "objective", "objective_update_ordinal", "sample_signature", "real_supervision_elements",
            "supervision_by_field", "source_window_presentations_by_vehicle", "original_cache_presentations",
            "source_window_presentations", "effective_entity_patch_tokens", "learning_rate")
    for left, right in zip(actual, expected):
        require(all(left[key] == right[key] for key in keys), "Pretraining fixed source sequence/budget differs")


def pretrained_seed(out, seed, ctx, original, old_root, digest):
    """Only initialization/optimization RNG changes; sample/mask sequence is fixed."""
    if seed == SEEDS[0]:
        return old_root, original, True
    folder = out / ("seed_" + str(seed)) / "pretrain"
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(original["config"]["settings"], seed=seed)
    config = dict(version=VERSION, parent_config_sha256=digest, settings=settings,
                  source_pool_sha256=original["source_pool_sha256"], initialization_seed=seed)
    stage_digest = b.canonical_hash(config)
    path = folder / "pretrain_config.json"
    if path.exists():
        require(b.read_json(path) == config, "Seed pretraining configuration changed")
    else:
        require(not any(folder.iterdir()), "Foreign seed pretraining directory")
        f.atomic_json(path, config)
    report = rt.read_completed(folder, "pretrain", stage_digest, "complete_seed_pretraining", repair_status=False)
    if report is not None:
        return folder, report, False
    dataset = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, original["source_pool"], ctx.scaler, ctx.settings,
                             cache_mib=ctx.train_settings["example_cache_mib"])
    job = pretrain.train_job("hierarchical", dataset, original["source_pool"], folder, stage_digest, settings, ctx.device)
    source_log_check(r.read_csv(folder / "hierarchical/training_log.csv"), r.read_csv(old_root / "hierarchical/training_log.csv"), True)
    report = dict(status="complete_seed_pretraining", config=config, config_sha256=stage_digest, jobs=[job],
                  source_pool_sha256=original["source_pool_sha256"], training_roles=["source"], target_used=False,
                  validation_used=False, C_supervision_used=False, source_sequence_fixed_to_original=True)
    rt.write_completed(folder, "pretrain", report)
    return folder, report, False


def encoder_export(folder, base_payload, digest):
    folder.mkdir(parents=True, exist_ok=True)
    payload = enc.export_payload(base_payload)
    anchor, file = folder / "encoder_state.json", folder / "encoder.pt"
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["config_sha256"] == digest and state["encoder_digest"] == payload["encoder_digest"], "Export binding changed")
        rt.check_files(folder, {"encoder.pt": state["encoder_sha256"]})
        payload = torch.load(file, map_location="cpu", weights_only=True)
        require(enc.encoder_digest(enc.load_encoder_payload(payload)) == state["encoder_digest"], "Export tensor changed")
    else:
        require(not list(folder.glob("statistics_neural_*/state.json")), "Missing encoder export after task updates")
        control.p.atomic_torch(file, payload)
        f.atomic_json(anchor, dict(config_sha256=digest, encoder_sha256=f.sha256(file), encoder_digest=payload["encoder_digest"]))
    return dict(encoder_file="encoder.pt", encoder_sha256=f.sha256(file), encoder_digest=payload["encoder_digest"]), payload


def zero_evaluator(old_root):
    """Reuse authenticated baseline-only zero predictions, with explicit lineage.

    All trainable tensors must be zero and every fixed head buffer identical.
    No old final score is substituted for a new model evaluation.
    """
    def evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        if stage == "final":
            return hybrid.evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references)
        require(stage == "zero" and task in TASKS, "Unexpected seed experiment evaluation")
        require(all(bool((value == 0).all()) for value in model.head.parameters()), "Zero reuse requires exact zero corrections")
        source_folder = old_root / ("statistics_neural_" + task)
        saved = torch.load(source_folder / "head_000000.pt", map_location="cpu", weights_only=True)
        current = model.head.state_dict()
        require(set(current) == set(saved["head"]) and all(torch.equal(value.cpu(), saved["head"][name].cpu()) for name, value in current.items()), "Zero head/prior buffers differ from original")
        old_path = source_folder / "validation/zero/validation_report.json"
        record = dict(path=old_path.relative_to(source_folder).as_posix(), sha256=f.sha256(old_path))
        source_report = transfer.verify_validation(source_folder, record, ctx.archives)
        require(source_report["head_sha256"] == f.sha256(source_folder / "head_000000.pt")
                and source_report["actual_model_forward_at_zero"] is True, "Original zero model forward not authenticated")
        target = folder / "validation/zero"
        target.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=stage))
        path = target / "validation_report.json"
        if path.exists():
            record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
            report = transfer.verify_validation(folder, record, ctx.archives)
            require(report["token"] == token and report["reused_baseline_only_zero"] is True, "Reused zero validation changed")
            return record
        records = []
        for name, sha in source_report["files"].items():
            freeze.campaign.copy_bound(r.inside(old_path.parent, name), r.inside(target, name), sha)
        for item in source_report["vehicle_records"]:
            freeze.campaign.copy_bound(r.inside(old_path.parent, item["record"]), r.inside(target, item["record"]), item["record_sha256"])
            state = b.read_json(r.inside(old_path.parent, item["state"]))
            state["token"] = token
            f.atomic_json(r.inside(target, item["state"]), state)
            records.append(dict(record=item["record"], record_sha256=item["record_sha256"], state=item["state"], state_sha256=f.sha256(r.inside(target, item["state"]))))
        report = dict(source_report, token=token, head_sha256=weight_sha, encoder_sha256=encoder_sha, vehicle_records=records,
            actual_model_forward_at_zero=False, original_actual_forward_at_zero=True, reused_baseline_only_zero=True,
            original_validation_report_sha256=f.sha256(old_path), newly_evaluated=False,
            elapsed_seconds_this_completed_validation_attempt=0.)
        f.atomic_json(path, report)
        return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
    return evaluate


def head_api(models, old_root):
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=enc.load_encoder_payload, encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder, task: hybrid.make_readout(encoder, task, models, "statistics_neural")))
    return le.make_api(transfer, dict(st=shared, evaluate=zero_evaluator(old_root), TASKS=TASKS, ARCHITECTURES=("statistics_neural",)))


def match_heads(p, q):
    """P/R parameter and optimizer equality include fixed buffers, not encoders."""
    pj, rj = p["job"], q["job"]
    require(all(pj[key] == rj[key] for key in ("task", "completed_optimizer_updates", "trainable_parameter_count", "unique_source_vehicles", "unique_source_windows")), "P/R head capacity or pool differs")
    saved = [torch.load(entry["root"] / ("statistics_neural_" + entry["job"]["task"]) / "head_000000.pt", map_location="cpu", weights_only=True) for entry in (p,q)]
    require(saved[0]["optimizer"] == saved[1]["optimizer"] and set(saved[0]["head"]) == set(saved[1]["head"])
            and all(torch.equal(value, saved[1]["head"][key]) for key,value in saved[0]["head"].items()), "P/R initial heads or optimizers differ")
    logs = [r.read_csv(entry["root"] / ("statistics_neural_" + entry["job"]["task"]) / "training_log.csv") for entry in (p,q)]
    source_log_check(*logs)
    return dict(training_seed=p["seed"], task=pj["task"], updates=pj["completed_optimizer_updates"],
        trainable_head_parameters=pj["trainable_parameter_count"], source_sequence_budget_sha256=b.canonical_hash([
            [control.budget_value(row,key) for key in control.BUDGET_KEYS] for row in logs[0]]),
        window_presentations=sum(sum(control.budget_value(row,"source_window_presentations_by_vehicle").values()) for row in logs[0]),
        real_supervision_elements=sum(int(row["real_supervision_elements"]) for row in logs[0]),
        effective_entity_patch_tokens=sum(int(row["effective_entity_patch_tokens"]) for row in logs[0]))


def authenticate(args):
    candidate = freeze.verify(args.candidate_dir)
    require(f.sha256(args.candidate_dir / "candidate_manifest.json") == args.expected_candidate_sha256, "Wrong frozen candidate manifest")
    control.check_code(dict(code_sha256=candidate["code_sha256"]))
    require(candidate["heads"]["C"]["branch"] == "history_relative_bias" and candidate["heads"]["C"]["uses_shared_state"] is False, "Fixed C prior required")
    ctx = rt.preflight(args, require_abc=True)
    old_pretrain, previous, ridge, models = hybrid.check_inputs(ctx, args)
    old = control.completed_input(args.ridge_shared_dir, "ridge_shared", hybrid.STATUS)
    require(old["config_sha256"] == candidate["source_runs"]["ridge_shared"] and old["encoder_frozen"]
            and not old["target_used"] and old["training_roles"] == ["source"], "Frozen source candidate differs")
    require(old["shared_encoder"]["encoder_sha256"] == candidate["encoder"]["sha256"]
            and all(old["config"][key] == old_pretrain["config"][key] for key in control.BINDINGS), "Original encoder/data differs")
    for label, folder in (("pretrain",args.pretrain_dir),("transfer",args.transfer_dir),("ridge",args.ridge_dir)):
        require(old["config"][label+"_report_sha256"] == f.sha256(folder/(label+"_run_report.json")), "Historical input run reference changed")
    require(candidate["input_protocol"]["split"] == ctx.scaler["split"], "Vehicle split changed")
    require(old["config"]["settings"] == candidate["input_protocol"]["training_settings"]
            and old_pretrain["config"]["settings"] == candidate["input_protocol"]["pretraining_settings"]
            and old["config"]["settings"]["seed"] == SEEDS[0], "Original settings/seed changed")
    p_jobs = {job["task"]:job for job in old["jobs"] if job["architecture"]=="statistics_neural"}
    for task in TASKS:
        require(p_jobs[task]["head_checkpoint_sha256"] == candidate["heads"][task]["sha256"], "Frozen A/B head differs")
    return ctx, candidate, old_pretrain, old, models


def run(args):
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.expanduser().resolve())
    for key,value in vars(args).items():
        if isinstance(value,Path) and key!="output_dir":
            protected=value if value.is_dir() else value.parent
            require(args.output_dir!=protected and args.output_dir not in protected.parents and protected not in args.output_dir.parents, "Output overlaps an immutable input")
    code=Path(__file__).resolve().parent
    require(args.output_dir!=code and code not in args.output_dir.parents and args.output_dir not in code.parents, "Output overlaps code")
    print("Authenticate frozen full candidate and original source-only artifacts...",flush=True)
    ctx,candidate,old_pretrain,old,models=authenticate(args)
    args.steps=old["config"]["settings"]["steps"]
    config=rt.make_config(ctx,args,VERSION,(sys.modules[__name__],results),dict(
        candidate_dir=str(args.candidate_dir),candidate_manifest_sha256=args.expected_candidate_sha256,
        pretrain_dir=str(args.pretrain_dir),transfer_dir=str(args.transfer_dir),ridge_dir=str(args.ridge_dir),ridge_shared_dir=str(args.ridge_shared_dir),
        original_ridge_report_sha256=f.sha256(args.ridge_shared_dir/"ridge_shared_run_report.json"),
        original_pretrain_report_sha256=f.sha256(args.pretrain_dir/"pretrain_run_report.json"),
        original_transfer_report_sha256=f.sha256(args.transfer_dir/"transfer_run_report.json"),
        original_ridge_baseline_report_sha256=f.sha256(args.ridge_dir/"ridge_run_report.json"),
        seeds=list(SEEDS),tasks=list(TASKS),source_order="fixed_original;initialization_and_optimization_RNG_only",
        main_comparison="P_vs_R",secondary_comparisons=["P_vs_statistics","P_vs_strong"],
        C_branch="history_relative_bias;inherited_once;no_C_training",primary_result="fixed_final_all_seeds",
        zero_validation="algebraic_authenticated_prior_only_reuse;no_new_zero_forward",
        end_to_end_scratch_comparison=False,confirmatory_result=False))
    config["code_sha256"].update(candidate["code_sha256"])
    for key in control.RUNTIME:
        require(config[key]==old["config"][key],"Runtime or fixed budget changed: "+key)
    digest=b.canonical_hash(config)
    with rt.run_directory(ctx,args,config,PREFIX) as out:
        try:
            completed=rt.read_completed(out,PREFIX,digest,STATUS,repair_status=False)
            if completed is not None:
                rt.check_files(out,completed["nested_completion_files"])
                print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True)
                return completed
            f.atomic_json(out/(PREFIX+"_status.json"),dict(status="training_fixed_initialization_seeds",completion_expected=False))
            dataset=control.MatchedSourceData(ctx.supervised_dir,ctx.source_manifest,ctx.scaler,ctx.settings,ctx.qualified,ctx.train_settings["example_cache_mib"]*2**20)
            api=head_api(models,args.ridge_shared_dir)
            original_logs={task:r.read_csv(args.ridge_shared_dir/("statistics_neural_"+task)/"training_log.csv") for task in TASKS}
            original_jobs={job["task"]:job for job in old["jobs"] if job["architecture"]=="statistics_neural"}
            statistics=[dict(root=args.ridge_shared_dir,job=job) for job in old["jobs"] if job["architecture"]=="statistics_only" and job["task"] in TASKS]
            old_coverage=r.read_csv(ctx.supervised_dir/"validation_coverage.csv");old_metrics=r.read_csv(ctx.supervised_dir/"validation_per_vehicle.csv")
            runs,lineage,pretrain_records,budget_checks=[],[],[],[]
            connection=sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro",uri=True)
            try:
                for seed in SEEDS:
                    print(f"Seed {seed}: original source order, fixed-final P/R A/B heads",flush=True)
                    pre_root,pre_report,reused=pretrained_seed(out,seed,ctx,old_pretrain,args.pretrain_dir,digest)
                    pre_job=next(job for job in pre_report["jobs"] if job["architecture"]=="hierarchical")
                    pretrain_records.append(dict(seed=seed,reused=reused,source_root=str(pre_root),job=pre_job))
                    initial=control.initial_payload(pre_root,pre_report,"hierarchical")
                    source_log_check(r.read_csv(pre_root/"hierarchical/training_log.csv"),r.read_csv(args.pretrain_dir/"hierarchical/training_log.csv"),True)
                    for arm in ("P","R"):
                        head_root=out/("seed_"+str(seed))/arm
                        if arm=="P" and seed==SEEDS[0]:
                            info=old["shared_encoder"]
                            payload=torch.load(r.inside(args.ridge_shared_dir,info["encoder_file"]),map_location="cpu",weights_only=True)
                            head_root=args.ridge_shared_dir
                        else:
                            base=torch.load(r.inside(pre_root,pre_job["encoder_file"]),map_location="cpu",weights_only=True) if arm=="P" else initial
                            info,payload=encoder_export(head_root,base,digest)
                        lineage.append(dict(training_seed=seed,arm=arm,encoder_file=str(r.inside(head_root,info["encoder_file"])),
                            encoder_sha256=info["encoder_sha256"],encoder_digest=info["encoder_digest"],
                            paired_initial_checkpoint_file=str(pre_root/"hierarchical/checkpoint_000000.pt"),
                            paired_initial_checkpoint_sha256=initial["original_checkpoint_sha256"],
                            paired_initial_backbone_digest=initial["encoder_digest"],pretraining_updates=pre_job["completed_optimizer_updates"] if arm=="P" else 0,
                            reused_original_P=arm=="P" and seed==SEEDS[0]))
                        for task in TASKS:
                            settings=dict(old["config"]["settings"],seed=seed)
                            dataset.bind(task,original_logs[task],settings)
                            choose=lambda row:row["architecture"]=="hierarchical" and row["task"]==task and row["checkpoint_selection"]=="fixed_final"
                            refs=([row for row in old_coverage if choose(row)],[row for row in old_metrics if choose(row)])
                            reused_head=arm=="P" and seed==SEEDS[0]
                            job=original_jobs[task] if reused_head else api.train_job("statistics_neural",task,dataset,head_root,digest,ctx,settings,info,payload,connection,refs)
                            source_log_check(r.read_csv(head_root/("statistics_neural_"+task)/"training_log.csv"),original_logs[task])
                            runs.append(dict(seed=seed,arm=arm,root=head_root,job=job,reused=reused_head))
                    for task in TASKS:
                        pair=[entry for entry in runs if entry["seed"]==seed and entry["job"]["task"]==task]
                        budget_checks.append(match_heads(*pair))
            finally:
                connection.close()
            require(len({row["paired_initial_backbone_digest"] for row in lineage})==len(SEEDS),"Different initialization seeds produced duplicate initial backbone state")
            # C is a single inherited deterministic reference, never three fake repeats.
            for name in ("candidate_summary.csv","candidate_per_vehicle.csv","candidate_coverage.csv"):
                rows=[row for row in r.read_csv(args.candidate_dir/name) if row["task"]=="C"]
                train.atomic_csv(out/name.replace("candidate_","C_reference_"),rows)
            freeze.campaign.copy_bound(args.candidate_dir/"training_budgets.csv",out/"inherited_development_budgets.csv",candidate["files"]["training_budgets.csv"])
            final=results.summarize_runs(out,runs,statistics,args.ridge_dir,SEEDS)
            train.atomic_csv(out/"encoder_lineage.csv",lineage);train.atomic_csv(out/"matched_source_budgets.csv",budget_checks)
            ledger=[]
            for entry in pretrain_records:
                job=entry["job"]
                ledger.append(dict(phase="pretrain",seed=entry["seed"],arm="P",task="shared_AB",reused=entry["reused"],
                    optimizer_updates=job["completed_optimizer_updates"],new_optimizer_updates=0 if entry["reused"] else job["completed_optimizer_updates"],
                    recorded_train_seconds=job["train_seconds"],recorded_validation_seconds=0.,new_validation_seconds=0.,trainable_head_parameters=""))
            for entry in runs+[dict(seed=SEEDS[0],arm="statistics_shared_reference",reused=True,**entry) for entry in statistics]:
                job=entry["job"]
                folder=entry["root"]/(job["architecture"]+"_"+job["task"])
                validation_seconds=sum(b.read_json(r.inside(folder,record["path"]))["elapsed_seconds_this_completed_validation_attempt"] for record in job["evaluations"].values())
                ledger.append(dict(phase="head",seed=entry["seed"],arm=entry["arm"],task=job["task"],reused=entry["reused"],
                    optimizer_updates=job["completed_optimizer_updates"],new_optimizer_updates=0 if entry["reused"] else job["completed_optimizer_updates"],
                    recorded_train_seconds=job["train_seconds_excluding_validation"],recorded_validation_seconds=validation_seconds,
                    new_validation_seconds=0. if entry["reused"] else validation_seconds,trainable_head_parameters=job["trainable_parameter_count"]))
            train.atomic_csv(out/"resource_ledger.csv",ledger)
            new_head=sum(row["new_optimizer_updates"] for row in ledger if row["phase"]=="head")
            new_pretrain=sum(row["new_optimizer_updates"] for row in ledger if row["phase"]=="pretrain")
            require(new_head==(2*len(SEEDS)-1)*len(TASKS)*args.steps and new_pretrain==(len(SEEDS)-1)*old_pretrain["config"]["settings"]["steps"],"Unexpected new training budget")
            report=dict(status=STATUS,version=VERSION,config=config,config_sha256=digest,
                jobs=[dict(entry,root=str(entry["root"])) for entry in runs],pretraining=pretrain_records,
                nested_completion_files={str((Path(entry["source_root"])/"completion_state.json").relative_to(out).as_posix()):f.sha256(Path(entry["source_root"])/"completion_state.json") for entry in pretrain_records if not entry["reused"]},
                new_head_updates=new_head,new_pretrain_updates=new_pretrain,C_new_updates=0,C_new_evaluation=False,
                P_R_head_capacity_and_initial_state_matched=True,source_sequence_and_supervision_matched=True,
                random_encoder_is_corresponding_original_step_zero=True,source_order_fixed_across_seeds=True,
                statistics_reference_shared_not_independent_repeats=True,all_seed_results_retained=True,
                training_roles=["source"],evaluation_roles=["validation"],target_used=False,confirmatory_result=False,
                bootstrap_unit="vehicle_after_training_seed_mean;pointwise_percentile_2000;conditional_on_these_seeds",
                committed_new_stage_seconds=sum((0. if row["reused"] else row["recorded_train_seconds"])+row["new_validation_seconds"] for row in ledger),
                timing_scope="committed_train_and_completed_validation_attempts;excludes_preflight_copy_analysis_and_uncommitted_interruptions",
                total_historical_GPU_cost_known=False,end_to_end_scratch_comparison=False)
            lines=["SEED_CONTROLS","seeds="+",".join(map(str,SEEDS)),"source_sequence=fixed_original",f"new_pretrain_updates={new_pretrain}",f"new_head_updates={new_head}",
                "RESULT_COLUMNS comparison task vehicles P_nMAE reference_nMAE benefit_reference_minus_P seed_benefit_std positive_seeds negative_seeds vehicle_interval_lower vehicle_interval_upper"]
            for row in final:
                if row["scope"]=="shared_statistical":
                    lines.append("RESULT "+" ".join(str(row[key]) for key in ("comparison","task","vehicles_scored","P_macro","reference_macro","candidate_benefit","seed_macro_benefit_std","positive_seeds","negative_seeds","vehicle_bootstrap_percentile_lower","vehicle_bootstrap_percentile_upper")))
            c_reference=next(row for row in r.read_csv(out/"C_reference_summary.csv") if row["scope"]=="shared_statistical" and row["field"]==transfer.OVERALL)
            lines.extend(["C_REFERENCE inherited_once "+" ".join(c_reference[key] for key in ("vehicles_scored","ndcg_vehicle_macro","recall_vehicle_macro")),
                "C_branch=history_relative_bias;inherited_once;new_C_updates=0","end_to_end_scratch_comparison=False","END_SEED_CONTROLS"])
            (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
            rt.write_completed(out,PREFIX,report)
            print((out/"summary_report.txt").read_text(encoding="utf-8"),end="",flush=True)
            return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,PREFIX,exc)
            raise


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","scaler-file","input-validation-file","baseline-dir","supervised-dir","pretrain-dir","transfer-dir","ridge-dir","ridge-shared-dir","candidate-dir","output-dir"):
        result.add_argument("--"+name,type=Path,required=True)
    result.add_argument("--expected-candidate-sha256",required=True)
    result.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    result.add_argument("--resume",action="store_true")
    return result


if __name__=="__main__":
    cli=parser()
    try:run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,f"Seed controls stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
