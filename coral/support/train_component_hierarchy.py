#!/usr/bin/env python3
"""Train component hierarchy."""


import sys
sys.dont_write_bytecode = True
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import torch
import run_typed_hierarchy as typed_run
import component_hierarchy as hierarchy
import component_hierarchy_results as results

base, budget, validation = typed_run.base, typed_run.budget, typed_run.validation
f, b, r, rt, st = base.f, base.b, base.r, base.rt, base.st
control, train, transfer, require = base.control, base.train, base.transfer, base.require
VERSION, PREFIX, STATUS = "CORAL-component-hierarchy-training", "component_hierarchy", "complete_component_hierarchy_pilot"
# H2abs also exports the grouped zero-step encoder as the shared random arm.
POINTS = (("H1res", ("P",)), ("H2abs", ("P", "R")), ("H2res", ("P",)))
LABELS = {("H1res", "P"): "H1res_P", ("H2abs", "P"): "H2abs_P", ("H2abs", "R"): "H2_R", ("H2res", "P"): "H2res_P"}
HEAD_PARAMETERS = {"A": 4722, "B": 2447, "C": 395}


def typed_parent(args, ctx, plan, pilot_digest, settings):
    """Authenticate the completed typed hierarchical P/R arm for reuse without forwards."""
    root = args.typed_dir
    config = b.read_json(root / "typed_config.json")
    digest = b.canonical_hash(config)
    control.check_code(config)
    require(config["pilot_config_sha256"] == pilot_digest and config["selection_sha256"] == b.canonical_hash(plan)
            and b.read_json(root / "pilot_selection.json") == plan, "Typed pilot used another subset or 4x pilot")
    require(config["pretraining_settings"] == settings, "Typed pilot used other pretraining settings")
    stage = dict(parent_config_sha256=digest, variant="hierarchical")
    finished = rt.read_completed(root / "hierarchical", "variant", b.canonical_hash(stage), "complete_typed_variant", repair_status=False)
    require(finished is not None, "Typed hierarchical arm is incomplete")
    runs = []
    for entry in finished["jobs"]:
        folder = root / "hierarchical" / entry["arm"]
        job = entry["job"]
        task_folder = folder / (job["architecture"] + "_" + job["task"])
        require(f.sha256(task_folder / job["head_checkpoint"]) == job["head_checkpoint_sha256"], "Typed head SHA differs")
        transfer.verify_validation(task_folder, job["evaluations"]["final"], ctx.archives)
        runs.append(dict(label=entry["label"], arm=entry["arm"], root=folder, job=job, reused=True))
    require(sorted(e["label"] for e in runs) == ["H1_P"] * 3 + ["H1_R"] * 3, "Typed hierarchical arm grid differs")
    zero = root / "hierarchical/pretrain/hierarchical/checkpoint_000000.pt"
    return runs, digest, torch.load(zero, map_location="cpu", weights_only=True)["model"]


def load_bundle(out, label="H2res_P", device="cpu"):
    out = Path(out).resolve()
    config = b.read_json(out / (PREFIX + "_config.json"))
    digest = b.canonical_hash(config)
    control.check_code(config)
    point, arm = next((p, a) for (p, a), name in LABELS.items() if name == label)
    stage = dict(parent_config_sha256=digest, point=point)
    require(rt.read_completed(out / point, "point", b.canonical_hash(stage), "complete_hierarchy_point", repair_status=False) is not None,
            "Hierarchy hierarchy point incomplete")
    folder = out / point / arm
    manifest = b.read_json(folder / "abc_manifest.json")
    require(manifest["parent_config_sha256"] == digest, "Hierarchy hierarchy ABC parent differs")
    identity = manifest["encoder"]
    rt.check_files(folder, {identity["encoder_file"]: identity["encoder_sha256"]})
    payload = torch.load(folder / identity["encoder_file"], map_location="cpu", weights_only=True)
    encoder = hierarchy.VARIANTS[point].wrapper_api().load_encoder_payload(payload, device)
    models = {}
    for task, record in manifest["heads"].items():
        rt.check_files(folder, {record["file"]: record["sha256"]})
        saved = torch.load(folder / record["file"], map_location="cpu", weights_only=True)
        require(saved["encoder_sha256"] == identity["encoder_sha256"] and saved["encoder_digest"] == identity["encoder_digest"]
                and saved["config_sha256"] == digest and saved["completed_steps"] == config["settings"]["steps"], "Hierarchy hierarchy head binding differs")
        prior = base.reuse.ranker.models_from_head(saved["head"])
        model = (base.reuse.bounded.FrozenBoundedCRanker(encoder, prior, manifest["source_pair_budget"]) if task == "C" else
                 base.seeds.hybrid.make_readout(encoder, task, prior, "statistics_neural"))
        model.head.load_state_dict(saved["head"], strict=True)
        models[task] = model
    require(set(models) == {"A", "B", "C"}, "Incomplete hierarchy hierarchy ABC bundle")
    return base.reuse.ranker.RetainedABC(encoder, models["A"], models["B"], models["C"]).to(device).requires_grad_(False).eval()


def check_zero(point, zero, typed_zero, zeros):
    """Each new arm starts from the typed H1 random draws; only the grouped mix logits are new."""
    if point == "H1res":
        base.reuse.equal_state(zero, typed_zero, "H1res step zero differs from typed H1")
    elif point == "H2abs":
        require(set(zero) - set(typed_zero) == {"spatial.mix"} and not bool(zero["spatial.mix"].any()), "Grouped mix logits must start at zero")
        base.reuse.equal_state({k: v for k, v in zero.items() if k != "spatial.mix"}, typed_zero, "H2 step zero differs from typed H1")
    else:
        base.reuse.equal_state(zero, zeros["H2abs"], "H2res step zero differs from H2abs")
    zeros[point] = zero


def train_point(point, arms, c):
    """Pretrain one arm, then train and score frozen-encoder A/B/C heads; c holds the shared run state."""
    args, ctx, old, current, digest, settings = c.args, c.ctx, c.old, c.current, c.digest, c.settings
    variant = hierarchy.VARIANTS[point]
    folder_root = c.out / point
    stage = dict(parent_config_sha256=digest, point=point)
    stage_digest = b.canonical_hash(stage)
    pre_api, wrapper = variant.pretrain_api(), variant.wrapper_api()
    task_helpers = base.seeds.le.make_api(budget, dict(base=SimpleNamespace(**dict(vars(base), enc=wrapper))))
    exporters = base.seeds.le.make_api(base.seeds, dict(enc=wrapper))
    pre_root = folder_root / "pretrain"
    pre_root.mkdir(parents=True, exist_ok=True)
    require(pre_api.source_checks(ctx, old["source_pool"], pre_root, stage_digest)["training_performed"] is False, "Source check must not optimize")
    pre_data = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, old["source_pool"], ctx.scaler, ctx.settings, cache_mib=ctx.train_settings["example_cache_mib"])
    pre_job = pre_api.train_job("hierarchical", pre_data, old["source_pool"], pre_root, stage_digest, old["config"]["settings"], ctx.device)
    base.seeds.source_log_check(r.read_csv(pre_root / "hierarchical/training_log.csv"), r.read_csv(args.pretrain_dir / "hierarchical/training_log.csv"), True)
    zero_file = pre_root / "hierarchical/checkpoint_000000.pt"
    check_zero(point, torch.load(zero_file, map_location="cpu", weights_only=True)["model"], c.typed_zero, c.zeros)
    payloads = dict(P=torch.load(pre_root / "hierarchical/encoder.pt", map_location="cpu", weights_only=True))
    if "R" in arms:
        reference = dict(config=old["config"], config_sha256=stage_digest, files={"hierarchical/checkpoint_000000.pt": f.sha256(zero_file)})
        payloads["R"] = variant.initial_payload(pre_root, reference, "hierarchical")
    runs, usage, budgets, resources = [], [], [], []
    for arm in arms:
        folder = folder_root / arm
        identity, payload = exporters.encoder_export(folder, payloads[arm], digest)
        jobs = []
        for task in ("A", "B", "C"):
            api = task_helpers.task_api(task, c.heads[(arm, task)]["saved"]["head"], current["source_pair_budget"],
                                        validation.evaluator(task, c.plan, ctx), c.zero_folders[task], c.initials[(arm, task)], c.examples[task])
            c.dataset.bind(task, c.logs[(arm, task)], settings)
            architecture = "bounded_pretrained" if task == "C" else "statistics_neural"
            job = api.train_job(architecture, task, c.dataset, folder, digest, ctx, settings, identity, payload, c.connection, c.refs[task])
            task_folder = folder / (architecture + "_" + task)
            current_logs = r.read_csv(task_folder / "training_log.csv")
            base.seeds.source_log_check(current_logs, c.logs[(arm, task)])
            require(job["completed_optimizer_updates"] == args.steps and job["trainable_parameter_count"] == HEAD_PARAMETERS[task],
                    "Task head capacity/budget differs")
            budgets.append(dict(point=point, arm=arm, task=task, updates=args.steps, source_sequence_budget_sha256=base.budget_signature(current_logs)))
            probe = b.read_json(task_folder / "validation/final/source_probe.json")
            norm = probe["source_neural_weight_norm"] if task == "C" else probe["temporal_weight_norm"]
            change = probe["maximum_latent_zero_score_change"] if task == "C" else probe["maximum_latent_zero_output_change"]
            usage.append(dict(point=point, arm=arm, task=task, weight_norm=norm, maximum_latent_zero_output_change=change,
                              depends_on_shared_state=norm > 0 and change > 1e-12))
            evaluation = transfer.verify_validation(task_folder, job["evaluations"]["final"], ctx.archives)
            resources.append(dict(point=point, arm=arm, task=task, updates=args.steps, train_seconds=job["train_seconds_excluding_validation"],
                                  final_validation_seconds=evaluation["elapsed_seconds_this_completed_validation_attempt"]))
            jobs.append(job)
            runs.append(dict(label=LABELS[(point, arm)], arm=arm, root=folder, job=job, reused=False))
        budget.archive(folder, identity, jobs, digest, current["source_pair_budget"])
    record = dict(point=point, pure_encoder_parameters=sum(v.numel() for v in payloads["P"]["encoder_state"].values()),
                  train_seconds=pre_job["train_seconds"], **{k: pre_job[k] for k in ("completed_optimizer_updates", "encoder_sha256", "encoder_digest")})
    rt.write_completed(folder_root, "point", dict(status="complete_hierarchy_point", config=stage, config_sha256=stage_digest,
        jobs=[dict(e, root=str(e["root"])) for e in runs], resources=resources, budgets=budgets, dependence=usage, pretraining=[record]))
    return runs, resources, budgets, usage, record


def format_report(report, summary):
    lines = ["HIERARCHY_HIERARCHY_PILOT", "status=" + report["status"], "seed=17;pilot_only=True;original_1x_budget=True",
             f'new_pretrain_updates={report["new_pretrain_updates"]};new_head_updates={report["new_head_updates"]}',
             "RESULT task comparison metric vehicles left right benefit lower upper"]
    for row in summary:
        if row["scope"] == "shared_statistical":
            lines.append("RESULT " + " ".join(str(row[k]) for k in ("task", "comparison", "metric", "vehicles_scored", "left_macro", "right_macro",
                                                                   "benefit", "vehicle_interval_lower", "vehicle_interval_upper")))
    lines += ["H1_R_vs_H0_R_is_identical_initial_function_pilot_noise_floor;C_pilot_cannot_resolve_structure_below_it",
              "flat_and_relation_shuffle_controls_not_run", "END_HIERARCHY_HIERARCHY_PILOT"]
    return "\n".join(lines) + "\n"


def run(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    protected = [Path(__file__).resolve().parent] + [v if v.is_dir() else v.parent for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"]
    require(all(args.output_dir != p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected), "Output overlaps protected input/code")
    ctx, abc, current, old, compatible, inherited, info, heads, initials, logs = base.authenticate(args)
    require(old["config"]["settings"]["seed"] == 17 and old["config"]["settings"]["width"] == 64, "Hierarchy hierarchy pilot requires seed17/D64")
    args.steps = abc["config"]["settings"]["steps"]
    connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        plan = validation.selection(ctx, connection, args.pilot_vehicles, args.pilot_windows, args.pilot_min_windows, args.pilot_min_blocks)
        runs, refs, zero_folders, pilot_digest = typed_run.pilot_inputs(args, ctx, abc, info, heads, plan)
        typed_runs, typed_digest, typed_zero = typed_parent(args, ctx, plan, pilot_digest, old["config"]["settings"])
        runs += typed_runs
        config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], hierarchy, results, typed_run, typed_run.typed, typed_run.results,
                                                     budget, validation, base, base.reuse, base.results), dict(
            inputs={k: str(v) for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"},
            original_ABC_report_sha256=f.sha256(args.temporal_control_dir / "temporal_control_run_report.json"),
            original_pretrain_report_sha256=f.sha256(args.pretrain_dir / "pretrain_run_report.json"),
            pilot_config_sha256=pilot_digest, typed_config_sha256=typed_digest, selection_sha256=b.canonical_hash(plan),
            points=[point for point, _ in POINTS], labels=sorted(LABELS.values()),
            pretraining_settings=old["config"]["settings"], source_pool_sha256=old["source_pool_sha256"],
            changes=dict(H1res="typed_spatial;visible_mean_residual_recovery", H2abs="type_grouped_attention;absolute_recovery",
                         H2res="type_grouped_attention;visible_mean_residual_recovery"),
            initialization="typed_H1_random_draws;grouped_mix_logits_zero;no_trained_weights_loaded",
            source_pair_budget=current["source_pair_budget"], pilot_only=True, training_roles=["source"],
            evaluation_roles=["validation"], target_used=False, confirmatory_result=False))
        for record in (old, abc):
            for name, sha in record["config"]["code_sha256"].items():
                require(name not in config["code_sha256"] or config["code_sha256"][name] == sha, "Dependency SHA conflict")
                config["code_sha256"][name] = sha
        for key in control.RUNTIME:
            require(config[key] == abc["config"][key], "Runtime/budget changed: " + key)
        digest = b.canonical_hash(config)
        with rt.run_directory(ctx, args, config, PREFIX) as out:
            try:
                done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
                if done is not None:
                    print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                    return done
                f.atomic_json(out / "component_hierarchy_status.json", dict(status="running_component_hierarchy_pilot", completion_expected=False))
                f.atomic_json(out / "pilot_selection.json", plan)
                dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                                                    ctx.train_settings["example_cache_mib"] * 2**20)
                state = SimpleNamespace(args=args, ctx=ctx, old=old, current=current, digest=digest, settings=config["settings"],
                                        heads=heads, initials=initials, logs=logs, plan=plan, refs=refs, zero_folders=zero_folders,
                                        dataset=dataset, examples={t: base.temporal.fixed_examples(dataset, t) for t in ("A", "B", "C")},
                                        connection=connection, out=out, typed_zero=typed_zero, zeros={})
                resources, dependence, budgets, pretraining = [], [], [], []
                for point, arms in POINTS:
                    stage = dict(parent_config_sha256=digest, point=point)
                    finished = rt.read_completed(out / point, "point", b.canonical_hash(stage), "complete_hierarchy_point", repair_status=False)
                    if finished is None:
                        point_runs, point_resources, point_budgets, point_usage, record = train_point(point, arms, state)
                    else:
                        zero_file = out / point / "pretrain/hierarchical/checkpoint_000000.pt"
                        check_zero(point, torch.load(zero_file, map_location="cpu", weights_only=True)["model"], typed_zero, state.zeros)
                        point_runs = [dict(e, root=out / point / e["arm"]) for e in finished["jobs"]]
                        point_resources, point_budgets, point_usage = finished["resources"], finished["budgets"], finished["dependence"]
                        record = finished["pretraining"][0]
                    runs.extend(point_runs); resources.extend(point_resources); budgets.extend(point_budgets)
                    dependence.extend(point_usage); pretraining.append(record)
                summary = results.aggregate(out, runs)
                for name, rows in (("resource_ledger.csv", resources), ("matched_source_budgets.csv", budgets),
                                   ("source_dependence.csv", dependence), ("pretraining.csv", pretraining)):
                    train.atomic_csv(out / name, rows)
                count = lambda path: sum(v.numel() for v in torch.load(path, map_location="cpu", weights_only=True)["encoder_state"].values())
                train.atomic_csv(out / "parameter_counts.csv", [
                    dict(variant="H0_old_hierarchical", pure_encoder_parameters=count(args.pretrain_dir / "hierarchical/encoder.pt")),
                    dict(variant="H1_typed_hierarchical", pure_encoder_parameters=count(args.typed_dir / "hierarchical/pretrain/hierarchical/encoder.pt"))]
                    + [dict(variant=x["point"], pure_encoder_parameters=x["pure_encoder_parameters"]) for x in pretraining])
                report = dict(status=STATUS, config=config, config_sha256=digest, jobs=[dict(e, root=str(e["root"])) for e in runs],
                              pretraining=pretraining, new_pretrain_updates=sum(x["completed_optimizer_updates"] for x in pretraining),
                              new_head_updates=sum(x["updates"] for x in resources), training_roles=["source"], evaluation_roles=["validation"],
                              target_used=False, pilot_only=True, confirmatory_result=False, same_encoder_ABC=True,
                              source_normalization_unchanged=True, original_results_modified=False)
                (out / "summary_report.txt").write_text(format_report(report, summary), encoding="utf-8")
                rt.write_completed(out, PREFIX, report)
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return report
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error, KeyboardInterrupt) as exc:
                rt.fail(out, PREFIX, exc)
                raise
    finally:
        connection.close()


def parser():
    cli = base.parser()
    cli.description = __doc__
    for name in ("budget-pilot-dir", "typed-dir"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name, default in (("pilot-vehicles", 12), ("pilot-windows", 24), ("pilot-min-windows", 8), ("pilot-min-blocks", 3)):
        cli.add_argument("--" + name, type=int, default=default)
    return cli


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error) as exc:
        cli.exit(1, "Hierarchy hierarchy pilot stopped; checkpoints retained: " + str(exc) + "\n")
