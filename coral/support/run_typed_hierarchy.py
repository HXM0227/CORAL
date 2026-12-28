#!/usr/bin/env python3
"""Run typed hierarchy."""
import sys
sys.dont_write_bytecode = True
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import torch
import run_structure_controls as base
import run_pretrain_budgets as budget
import budget_validation as validation
import typed_encoder as typed
import typed_results as results

f, b, r, rt, st = base.f, base.b, base.r, base.rt, base.st
control, train, transfer, require = base.control, base.train, base.transfer, base.require
VERSION, PREFIX, STATUS = "CORAL-typed-hierarchy-pilot", "typed", "complete_typed_hierarchy_pilot"


def pilot_inputs(args, ctx, original, info, heads, plan):
    """Authenticate the already evaluated 1x/R pilot, including its zero reference."""
    root = args.budget_pilot_dir
    config = b.read_json(root / "budget_config.json")
    digest = b.canonical_hash(config)
    control.check_code(config)
    report = b.read_json(root / "pilot_4x_report.json")
    require(report["config_sha256"] == digest and report["config"] == config and report["status"] == "pilot_4x_ready_pending_16x", "Expected the completed 4x pilot receipt")
    require(config["original_ABC_report_sha256"] == f.sha256(args.temporal_control_dir / "temporal_control_run_report.json"), "Pilot uses another original ABC run")
    require(all(config[key] == original["config"][key] for key in control.BINDINGS + control.RUNTIME), "Pilot data/runtime differs")
    require(plan == b.read_json(root / "pilot_selection.json") and report["selection_sha256"] == b.canonical_hash(plan), "Pilot subset/protocol changed")
    point_config = dict(parent_config_sha256=digest, factor=4)
    require(rt.read_completed(root / "P4", "point", b.canonical_hash(point_config), "complete_budget_point", repair_status=False) is not None, "4x run incomplete")
    runs, refs, zeros = [], {}, {}
    for arm, old_label in (("P", "P1"), ("R", "R")):
        encoder_file = root / old_label / "encoder.pt"
        require(f.sha256(encoder_file) == info[arm]["encoder_sha256"], "Old pilot encoder differs")
        for task in ("A", "B", "C"):
            entry = next(e for e in report["jobs"] if e["label"] == old_label and e["job"]["task"] == task)
            job = entry["job"]
            folder = root / old_label / (job["architecture"]+"_"+task)
            require(job["head_checkpoint_sha256"] == heads[(arm, task)]["sha256"] and
                    job["encoder_sha256"] == info[arm]["encoder_sha256"], "Old pilot checkpoint differs")
            require(f.sha256(folder / job["head_checkpoint"]) == job["head_checkpoint_sha256"], "Old pilot head SHA differs")
            record = job["evaluations"]["final"]
            saved = transfer.verify_validation(folder, record, ctx.archives)
            expected = b.canonical_hash(dict(config=digest, head=job["head_checkpoint_sha256"], encoder=info[arm]["encoder_sha256"], task=task, stage="final"))
            require(saved["token"] == expected and saved["selection_sha256"] == report["selection_sha256"] and saved["pilot_only"], "Old pilot evaluation binding differs")
            runs.append(dict(label="H0_"+arm, root=root / old_label, job=job, reused=True))
            if arm == "P":
                zero_path = folder / "validation/zero/validation_report.json"
                zero = transfer.verify_validation(folder, dict(path=zero_path.relative_to(folder).as_posix(), sha256=f.sha256(zero_path)), ctx.archives)
                expected_zero = b.canonical_hash(dict(config=digest, head=f.sha256(folder / "head_000000.pt"), encoder=info[arm]["encoder_sha256"], task=task, stage="zero"))
                require(zero["token"] == expected_zero and zero["selection_sha256"] == report["selection_sha256"], "Pilot zero reference binding differs")
                refs[task] = validation.references(folder, record)
                zeros[task] = folder
    return runs, refs, zeros, digest


def source_checks(ctx, pool, settings, out, digest, pre_api):
    report = pre_api.source_checks(ctx, pool, out, digest)
    require(report["training_performed"] is False, "Source check must not optimize")
    return report


def load_bundle(out, variant="hierarchical", arm="P", device="cpu"):
    out = Path(out).resolve()
    config = b.read_json(out / "typed_config.json")
    require(variant in ("hierarchical", "flat") and arm in ("P", "R"), "Unknown typed arm")
    control.check_code(config)
    point = out / variant
    digest = b.canonical_hash(config)
    stage_config = dict(parent_config_sha256=digest, variant=variant)
    complete = rt.read_completed(point, "variant", b.canonical_hash(stage_config), "complete_typed_variant", repair_status=False)
    require(complete is not None, "Typed variant incomplete")
    folder = point / arm
    manifest = b.read_json(folder / "abc_manifest.json")
    require(manifest["parent_config_sha256"] == digest, "Typed ABC parent differs")
    identity = manifest["encoder"]
    rt.check_files(folder, {identity["encoder_file"]: identity["encoder_sha256"]})
    wrapper = typed.wrapper_api()
    payload = torch.load(folder / identity["encoder_file"], map_location="cpu", weights_only=True)
    require(payload["base_payload"]["architecture"] == variant, "Typed variant mislabeled")
    encoder = wrapper.load_encoder_payload(payload, device)
    models = {}
    for task, record in manifest["heads"].items():
        rt.check_files(folder, {record["file"]: record["sha256"]})
        saved = torch.load(folder / record["file"], map_location="cpu", weights_only=True)
        require(saved["encoder_sha256"] == identity["encoder_sha256"] and saved["encoder_digest"] == identity["encoder_digest"]
                and saved["config_sha256"] == digest and saved["completed_steps"] == config["settings"]["steps"], "Typed head binding differs")
        prior = base.reuse.ranker.models_from_head(saved["head"])
        model = (base.reuse.bounded.FrozenBoundedCRanker(encoder, prior, manifest["source_pair_budget"]) if task == "C" else
                 base.seeds.hybrid.make_readout(encoder, task, prior, "statistics_neural"))
        model.head.load_state_dict(saved["head"], strict=True)
        models[task] = model
    require(set(models) == {"A", "B", "C"}, "Incomplete typed ABC bundle")
    return base.reuse.ranker.RetainedABC(encoder, models["A"], models["B"], models["C"]).to(device).requires_grad_(False).eval()


def run(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    protected = [Path(__file__).resolve().parent] + [v if v.is_dir() else v.parent for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"]
    require(all(args.output_dir != p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected), "Output overlaps protected input/code")
    ctx, abc, current, old, compatible, inherited, info, heads, initials, logs = base.authenticate(args)
    require(old["config"]["settings"]["seed"] == 17 and old["config"]["settings"]["width"] == 64, "Typed pilot requires seed17/D64")
    args.steps = abc["config"]["settings"]["steps"]
    connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro", uri=True)
    try:
        plan = validation.selection(ctx, connection, args.pilot_vehicles, args.pilot_windows, args.pilot_min_windows, args.pilot_min_blocks)
        runs, refs, zeros, pilot_digest = pilot_inputs(args, ctx, abc, info, heads, plan)
        config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], typed, results, budget, validation, base, base.reuse, base.results), dict(
            inputs={k: str(v) for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"},
            original_ABC_report_sha256=f.sha256(args.temporal_control_dir / "temporal_control_run_report.json"),
            original_pretrain_report_sha256=f.sha256(args.pretrain_dir / "pretrain_run_report.json"),
            pilot_config_sha256=pilot_digest, selection_sha256=b.canonical_hash(plan),
            variants=["hierarchical", "flat"], pretraining_settings=old["config"]["settings"], source_pool_sha256=old["source_pool_sha256"],
            parameterization="independent_Q_K_V_O_by_entity_type;shared_FFN;original_masks_and_temporal",
            initialization="copies_of_original_random_spatial_projections;no_trained_weights_loaded", source_pair_budget=current["source_pair_budget"],
            pilot_only=True, training_roles=["source"], evaluation_roles=["validation"], target_used=False, confirmatory_result=False))
        for record in (old, abc):
            for name, sha in record["config"]["code_sha256"].items():
                require(name not in config["code_sha256"] or config["code_sha256"][name] == sha, "Dependency SHA conflict")
                config["code_sha256"][name] = sha
        for key in control.RUNTIME:
            require(config[key] == abc["config"][key], "Runtime/budget changed: " + key)
        digest = b.canonical_hash(config)
        pre_api, wrapper = typed.pretrain_api(), typed.wrapper_api()
        new_base = SimpleNamespace(**dict(vars(base), enc=wrapper))
        task_helpers = base.seeds.le.make_api(budget, dict(base=new_base))
        exporters = base.seeds.le.make_api(base.seeds, dict(enc=wrapper))
        with rt.run_directory(ctx, args, config, PREFIX) as out:
            try:
                done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
                if done is not None:
                    print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                    return done
                f.atomic_json(out / "typed_status.json", dict(status="running_typed_pilot", completion_expected=False))
                f.atomic_json(out / "pilot_selection.json", plan)
                dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"]*2**20)
                examples = {t: base.temporal.fixed_examples(dataset, t) for t in ("A", "B", "C")}
                resources, dependence, budgets, pretraining = [], [], [], []
                for variant in ("hierarchical", "flat"):
                    if variant == "flat" and args.stop_after == "hierarchical":
                        break
                    point = out / variant
                    point.mkdir(exist_ok=True)
                    stage_config = dict(parent_config_sha256=digest, variant=variant)
                    stage_digest = b.canonical_hash(stage_config)
                    finished = rt.read_completed(point, "variant", stage_digest, "complete_typed_variant", repair_status=False)
                    if finished is not None:
                        runs.extend(dict(e, root=point / e["arm"]) for e in finished["jobs"])
                        for destination, name in ((resources,"resources"),(dependence,"dependence"),(budgets,"budgets"),(pretraining,"pretraining")):
                            destination.extend(finished[name])
                        continue
                    pre_root = point / "pretrain"
                    pre_root.mkdir(exist_ok=True)
                    source_checks(ctx, old["source_pool"], old["config"]["settings"], pre_root, stage_digest, pre_api)
                    pre_data = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, old["source_pool"], ctx.scaler, ctx.settings, cache_mib=ctx.train_settings["example_cache_mib"])
                    pre_job = pre_api.train_job(variant, pre_data, old["source_pool"], pre_root, stage_digest, old["config"]["settings"], ctx.device)
                    actual = r.read_csv(pre_root / variant / "training_log.csv")
                    base.seeds.source_log_check(actual, r.read_csv(args.pretrain_dir / "hierarchical/training_log.csv"), True)
                    zero = torch.load(pre_root / variant / "checkpoint_000000.pt", map_location="cpu", weights_only=True)
                    old_zero = torch.load(args.pretrain_dir / "hierarchical/checkpoint_000000.pt", map_location="cpu", weights_only=True)
                    common = {k:v for k,v in zero["model"].items() if not k.startswith("spatial.")}
                    base.reuse.equal_state(common, {k:v for k,v in old_zero["model"].items() if not k.startswith("spatial.")}, "Nonspatial initial tensors changed")
                    reference = dict(config=old["config"], config_sha256=stage_digest, files={variant+"/checkpoint_000000.pt":f.sha256(pre_root / variant / "checkpoint_000000.pt")})
                    payloads = dict(P=torch.load(pre_root / variant / "encoder.pt", map_location="cpu", weights_only=True), R=typed.initial_payload(pre_root, reference, variant))
                    point_runs, point_usage, point_budgets, point_resources = [], [], [], []
                    label = "H1" if variant == "hierarchical" else "F1"
                    for arm in ("P", "R"):
                        folder = point / arm
                        identity, payload = exporters.encoder_export(folder, payloads[arm], digest)
                        jobs = []
                        for task in ("A", "B", "C"):
                            api = task_helpers.task_api(task, heads[(arm, task)]["saved"]["head"], current["source_pair_budget"],
                                validation.evaluator(task, plan, ctx), zeros[task], initials[(arm, task)], examples[task])
                            dataset.bind(task, logs[(arm, task)], config["settings"])
                            architecture = "bounded_pretrained" if task == "C" else "statistics_neural"
                            job = api.train_job(architecture, task, dataset, folder, digest, ctx, config["settings"], identity, payload, connection, refs[task])
                            task_folder = folder / (architecture+"_"+task)
                            current_logs = r.read_csv(task_folder / "training_log.csv")
                            base.seeds.source_log_check(current_logs, logs[(arm, task)])
                            require(job["completed_optimizer_updates"] == args.steps and job["trainable_parameter_count"] == {"A":4722,"B":2447,"C":395}[task], "Task head capacity/budget differs")
                            point_budgets.append(dict(variant=variant, arm=arm, task=task, updates=args.steps, source_sequence_budget_sha256=base.budget_signature(current_logs)))
                            probe = b.read_json(task_folder / "validation/final/source_probe.json")
                            norm = probe["source_neural_weight_norm"] if task == "C" else probe["temporal_weight_norm"]
                            change = probe["maximum_latent_zero_score_change"] if task == "C" else probe["maximum_latent_zero_output_change"]
                            point_usage.append(dict(variant=variant, arm=arm, task=task, weight_norm=norm, maximum_latent_zero_output_change=change, depends_on_shared_state=norm>0 and change>1e-12))
                            evaluation = transfer.verify_validation(task_folder, job["evaluations"]["final"], ctx.archives)
                            point_resources.append(dict(variant=variant, arm=arm, task=task, updates=args.steps, train_seconds=job["train_seconds_excluding_validation"],
                                final_validation_seconds=evaluation["elapsed_seconds_this_completed_validation_attempt"]))
                            jobs.append(job)
                            point_runs.append(dict(label=label+"_"+arm, arm=arm, root=folder, job=job, reused=False))
                        budget.archive(folder, identity, jobs, digest, current["source_pair_budget"])
                    parameter_count = sum(v.numel() for v in payloads["P"]["encoder_state"].values())
                    pre_record = dict(variant=variant, pure_encoder_parameters=parameter_count, **pre_job)
                    rt.write_completed(point, "variant", dict(status="complete_typed_variant", config=stage_config, config_sha256=stage_digest,
                        jobs=[dict(e,root=str(e["root"])) for e in point_runs], resources=point_resources, budgets=point_budgets, dependence=point_usage, pretraining=[pre_record]))
                    runs.extend(point_runs); resources.extend(point_resources); budgets.extend(point_budgets); dependence.extend(point_usage); pretraining.append(pre_record)
                summary = results.aggregate(out, runs)
                for name, rows in (("resource_ledger.csv",resources),("matched_source_budgets.csv",budgets),("source_dependence.csv",dependence)):
                    train.atomic_csv(out / name,rows)
                old_count = sum(v.numel() for v in torch.load(args.pretrain_dir / "hierarchical/encoder.pt", map_location="cpu", weights_only=True)["encoder_state"].values())
                train.atomic_csv(out / "parameter_counts.csv", [dict(variant="old_hierarchical",pure_encoder_parameters=old_count)]+[
                    dict(variant="typed_"+x["variant"],pure_encoder_parameters=x["pure_encoder_parameters"]) for x in pretraining])
                if len(pretraining) == 2:
                    require(pretraining[0]["pure_encoder_parameters"] == pretraining[1]["pure_encoder_parameters"], "Typed H/F capacity differs")
                report = dict(status=STATUS if args.stop_after == "flat" else "hierarchical_pilot_ready_flat_pending", config=config, config_sha256=digest,
                    jobs=[dict(e,root=str(e["root"])) for e in runs], pretraining=pretraining,
                    new_pretrain_updates=sum(x["completed_optimizer_updates"] for x in pretraining), new_head_updates=sum(x["updates"] for x in resources),
                    training_roles=["source"], evaluation_roles=["validation"], target_used=False, pilot_only=True, confirmatory_result=False,
                    same_encoder_ABC=True, source_normalization_unchanged=True, original_results_modified=False)
                lines = ["TYPED_HIERARCHY_PILOT", "status="+report["status"], "seed=17;pilot_only=True;original_1x_budget=True",
                    f'new_pretrain_updates={report["new_pretrain_updates"]};new_head_updates={report["new_head_updates"]}',
                    "RESULT task comparison metric vehicles left right benefit lower upper"]
                for row in summary:
                    if row["scope"] == "shared_statistical":
                        lines.append("RESULT "+" ".join(str(row[k]) for k in ("task","comparison","metric","vehicles_scored","left_macro","right_macro","benefit","vehicle_interval_lower","vehicle_interval_upper")))
                lines += ["H1_vs_H0_changes_parameter_count;H1_vs_F1_is_matched_type_parameters", "no_relation_shuffle_or_pooling_test_yet", "END_TYPED_HIERARCHY_PILOT"]
                (out / "summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
                if args.stop_after == "flat":
                    rt.write_completed(out,PREFIX,report)
                else:
                    f.atomic_json(out / "hierarchical_pilot_report.json",report)
                    f.atomic_json(out / "typed_status.json",dict(status=report["status"],completion_expected=False))
                print((out / "summary_report.txt").read_text(encoding="utf-8"),end="",flush=True)
                return report
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error,KeyboardInterrupt) as exc:
                rt.fail(out,PREFIX,exc)
                raise
    finally:
        connection.close()


def parser():
    cli = base.parser()
    cli.description = __doc__
    cli.add_argument("--budget-pilot-dir", type=Path, required=True)
    cli.add_argument("--pilot-vehicles", type=int, default=12)
    cli.add_argument("--pilot-windows", type=int, default=24)
    cli.add_argument("--pilot-min-windows", type=int, default=8)
    cli.add_argument("--pilot-min-blocks", type=int, default=3)
    cli.add_argument("--stop-after", choices=("hierarchical","flat"), default="hierarchical")
    return cli


if __name__ == "__main__":
    cli=parser()
    try:
        run(cli.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,csv.Error,sqlite3.Error) as exc:
        cli.exit(1,"Typed pilot stopped; checkpoints retained: "+str(exc)+"\n")
