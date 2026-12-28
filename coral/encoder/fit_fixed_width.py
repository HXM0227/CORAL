#!/usr/bin/env python3
"""Fit fixed width."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import compare_abc as comparison
import c_ranking_loss as ranking
import fixed_width_encoder as net
import training_checks as probe

frozen_encoder, pilot, n, require = net.frozen_encoder, net.pilot, net.n, net.require
f, b, r, rt, train, control, bc = frozen_encoder.f, frozen_encoder.b, frozen_encoder.r, frozen_encoder.rt, frozen_encoder.train, frozen_encoder.control, frozen_encoder.bc
PREFIX, STATUS = "fixed_width_encoder", "complete_fixed_width_encoder_development"
EVAL_PREFIX, EVAL_STATUS = "evaluate_fixed_width", "complete_saved_fixed_width_full_development"
VERSION = "CORAL-fixed_width-temporal-rules"
TASKS = frozen_encoder.TASKS
EXTERNAL = ("random_forest", "transformer")
METRIC_COLUMNS = ("mae", "rmse", "normalized_mae", "ndcg", "recall")
B_ANCHOR, C_RELEVANCE = .20, .25


def table(rows, cars, task, method):
    """Prepare exactly one model's vehicle and field rows and recompute its pilot macro."""
    selected, numerical = [], []
    for row in rows:
        if (row["vehicle_id"] not in cars or row["scope"] != comparison.SCOPE or
                row["task"] != task or row["method"] != method):
            continue
        item = dict(row, architecture="CORAL", stage="final", method="neural")
        selected.append(item)
        typed = dict(item, common_qualified=f.truth(item["common_qualified"]),
                     common_windows=int(item["common_windows"]), common_elements=int(item["common_elements"]))
        for metric in METRIC_COLUMNS:
            typed[metric] = float(item[metric]) if item[metric] not in ("", None) else None
        numerical.append(typed)
    summary = [dict(row, architecture="CORAL", stage="final") for row in comparison.m.summarize(numerical)]
    require(any(row["field"] == comparison.OVERALL for row in summary),
            f"{task}/{method} has no qualified vehicles in the selected cohort")
    return selected, summary


def pair(left, right, label):
    fields, cars, _ = control.paired_tables(left[0], right[0], left[1], right[1])
    return [dict(row, comparison=label) for row in fields], [dict(row, comparison=label) for row in cars]


def external_tables(directory, reference, provenance, bindings, cars):
    """Authenticate the published row table without loading or running external estimators."""
    root = directory.resolve()
    config = b.read_json(root / (comparison.PREFIX + "_config.json"))
    report_file = root / (comparison.PREFIX + "_run_report.json")
    report, marker = b.read_json(report_file), b.read_json(root / "completion_state.json")
    digest = b.canonical_hash(config)
    require(config == report["config"] and digest == report["config_sha256"] == marker["config_sha256"]
            and marker["report_sha256"] == f.sha256(report_file) and marker["files"] == report["files"]
            and report["status"] == comparison.STATUS and config["version"] == comparison.VERSION
            and report["full_development_cohort"] and report["target_used"] is False
            and set(TASKS) <= set(config["tasks"]) and set(EXTERNAL) <= set(config["models"])
            and config["training_roles"] == ["source"] and config["evaluation_roles"] == ["validation"]
            and config["scope"] == comparison.SCOPE and config["a_query_rule"] == "all_original_positions_in_frozen_mask"
            and all(config["frozen_encoder"][key] == provenance[key] for key in ("encoder_sha256", "heads_sha256", "report_sha256"))
            and all(config[key] == bindings[key] for key in control.BINDINGS),
            "External results do not match the trained frozen_encoder, split and ABC protocol")
    name = "per_vehicle_fields.csv"
    rt.check_files(root, {name: report["files"][name]})
    with (root / name).open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["vehicle_id"] in cars
                and row["method"] in (*EXTERNAL, comparison.CORAL) and row["scope"] == comparison.SCOPE]
    result = {}
    for task in TASKS:
        baseline = reference[task]["frozen_encoder"]
        match, _ = pair(baseline, table(rows, cars, task, comparison.CORAL), "verify_external_frozen_encoder")
        require(all(row["P_minus_R"] in (0., None) for row in match), "External frozen_encoder field scores differ")
        result[task] = {method: table(rows, cars, task, method) for method in EXTERNAL}
        for method, data in result[task].items():
            control.same_coverage(baseline[0], data[0], ("scope", "task", "field", "vehicle_id"))
    return result, dict(directory=str(root), report_sha256=marker["report_sha256"],
                        per_vehicle_fields_sha256=report["files"][name], fit_seed=config["baseline_options"]["seed"])


def prepare(args):
    require(args.steps > 0 and args.checkpoint_every > 0 and args.source_vehicles >= 0 and args.validation_vehicles >= 0
            and args.seed >= 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0, "Invalid training budget")
    out = args.output_dir.resolve()
    protected = [Path(__file__).resolve().parent, args.frozen_encoder_dir.resolve()]
    if args.comparison_dir:
        protected.append(args.comparison_dir.resolve())
    require(all(out != p and out not in p.parents and p not in out.parents for p in protected),
            "Output directory overlaps code or previous results")
    original, records, provenance = comparison.authenticate_reference(args)
    count = sum(role == "validation" for role in original.roles.values())
    ctx = pilot.select_pilot(original, args.source_vehicles, args.validation_vehicles or count)
    cars = set(ctx.pilot["validation_vehicles"])
    reference = {task: {"frozen_encoder": table(records[task]["per_vehicle"], cars, task, "neural")} for task in TASKS}
    reference["C"]["history_relative_bias"] = table(records["C"]["per_vehicle"], cars, "C", "history_relative_bias")
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], net, comparison, comparison.models, pilot, frozen_encoder,
        ranking, probe, comparison.evaluator, comparison.m, net.enc, bc.base.results, bc, bc.ceval, bc.hybrid,
        frozen_encoder.m, rt, train, b, f, r, n, control, frozen_encoder.st, comparison.d), dict(
        encoder_version=net.VERSION, parent_encoder_version=net.PARENT_VERSION, frozen_encoder=provenance,
        scaler_file=str(ctx.scaler_file), input_validation_file=str(ctx.input_validation_file),
        variants=list(net.VARIANTS if not args.full_only else ("full",)), primary_variant="full",
        inventory=ctx.pilot, adaptation_seed=args.seed, optimizer="AdamW", learning_rate=args.learning_rate,
        weight_decay=1e-4, warmup_fraction=.05, checkpoint_every=args.checkpoint_every,
        B_teacher_L1_weight=B_ANCHOR, C_relevance_MSE_weight=C_RELEVANCE, loss_weights_ABC=[1, 1, 1],
        width=net.WIDTH, temporal_heads=net.HEADS, field_rules=net.RULES,
        training_roles=["source"], evaluation_roles=["validation"], target_used=False,
        selection="fixed_final", evaluation_scope=comparison.SCOPE,
        full_development_validation=len(cars) == count))
    old_config = b.read_json(args.frozen_encoder_dir / (frozen_encoder.PREFIX + "_config.json"))
    control.check_code(old_config)
    for name, sha in old_config["code_sha256"].items():
        require(config["code_sha256"].get(name, sha) == sha, "frozen_encoder dependency conflict: " + name)
        config["code_sha256"][name] = sha
    if args.comparison_dir:
        external, config["external_comparison"] = external_tables(args.comparison_dir, reference, provenance, config, cars)
        for task in TASKS:
            reference[task].update(external[task])
    return ctx, config, records, reference


def initialize(parent, config, device):
    additions, bundles = {}, {}
    for variant in config["variants"]:
        torch.manual_seed(config["adaptation_seed"])
        part = net.Additions(parent["A"].encoder.width, variant).to(device)
        additions[variant] = part
        bundles[variant] = net.make_bundle(parent, part)
    return nn.ModuleDict(additions), bundles


def fit_loss(output, old, targets, task):
    if task == "C":
        loss, count = ranking.supervised_loss(output, targets)
        require(loss is not None and count > 0, "Empty C supervision")
        relevance = comparison.models.supervised_loss(output["c_probability"], targets, "C")
        return loss + C_RELEVANCE * relevance
    key = task.lower()
    loss = pilot.field_error(output[key], targets[key], targets, key)
    if task == "B":
        loss = loss + B_ANCHOR * pilot.field_error(output[key], old[key], targets, key)
    return loss


@torch.no_grad()
def check_zero(parent, bundle, dataset, device):
    rows = []
    for task in TASKS:
        for sample in bc.base.temporal.fixed_examples(dataset, task)[:2]:
            inputs, _, base = frozen_encoder.st.collate([sample])
            inputs, base = n.to_device(inputs, device), base.to(device)
            actual, expected = bundle[task](inputs, base), parent[task](inputs, base)
            for key in expected:
                require(torch.equal(actual[key], expected[key]), f"{task}/{key} at step zero differs from frozen_encoder")
            rows.append(dict(task=task, vehicle_id=sample["audit"]["vehicle_id"],
                             window_id=sample["audit"]["window_id"], maximum_absolute_difference=0.))
    return rows


def fit(parent, additions, dataset, ctx, config, out):
    folder = (out / "fit").resolve()
    folder.mkdir(exist_ok=True)
    marker, token = folder / "state.json", b.canonical_hash(config)
    settings = config["settings"]
    steps, batch, accum = (settings[k] for k in ("steps", "batch_size", "accumulation"))
    schedule = pilot.SourceSchedule(dataset, ctx.roles, config["adaptation_seed"])
    optimizer = torch.optim.AdamW(additions.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    logs, exposures, previous = [], {task: Counter() for task in TASKS}, None
    if marker.exists():
        state = b.read_json(marker)
        require(state["token"] == token, "Checkpoint configuration changed")
        previous = state["checkpoint"]
        rt.check_files(folder, {previous: state["sha256"]})
        saved = torch.load(folder / previous, map_location=ctx.device, weights_only=True)
        logs = saved["logs"]
        require(saved["token"] == token and len(logs) == state["step"] <= steps
                and [v["step"] for v in logs] == list(range(1, len(logs) + 1)), "Checkpoint steps differ")
        additions.load_state_dict(saved["additions"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        exposures = {task: Counter(saved["exposures"][task]) for task in TASKS}
        train.atomic_csv(folder / "training_log.csv", logs)
    for step in range(len(logs) + 1, steps + 1):
        lr = train.learning_rate(step, steps, config["learning_rate"], config["warmup_fraction"])
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        log = dict(step=step, learning_rate=lr)
        for task in TASKS:
            ids, real = [], 0
            losses = dict.fromkeys(additions, 0.)
            for micro in range(accum):
                indices = schedule.indices(task, (step - 1) * accum + micro, batch)
                exposures[task].update(indices)
                examples = [dataset.example(i, task) for i in indices]
                ids.extend((ex["audit"]["vehicle_id"], ex["audit"]["window_id"]) for ex in examples)
                inputs, targets, base = frozen_encoder.st.collate(examples)
                inputs, targets = n.to_device(inputs, ctx.device), n.to_device(targets, ctx.device)
                positions = net.query_positions(inputs, task)
                latent, history = net.prepare_history(parent[task].encoder, inputs, positions)
                old = net.parent_output(parent[task], inputs, base.to(ctx.device), latent)
                real += int(targets[task.lower() + "_mask"].sum())
                offset = parent[task].head.offset if task == "C" else None
                for variant, part in additions.items():
                    prediction = part.heads[task](part.branch(history), inputs, positions, old, offset)
                    loss = fit_loss(prediction, old, targets, task)
                    require(bool(torch.isfinite(loss)), f"Nonfinite {variant}/{task} loss on source")
                    (loss / (len(TASKS) * accum)).backward()
                    losses[variant] += float(loss.detach()) / accum
            log.update({variant + "_" + task + "_loss": loss for variant, loss in losses.items()})
            log.update({task + "_sample_sha256": b.canonical_hash(ids), task + "_window_presentations": len(ids),
                        task + "_real_elements": real})
        for variant, part in additions.items():
            norm = nn.utils.clip_grad_norm_(part.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            log[variant + "_gradient_norm"] = float(norm)
        optimizer.step()
        logs.append(log)
        if step % config["checkpoint_every"] == 0 or step == steps:
            name = f"update_{step:06d}.pt"
            probe.atomic_torch(folder / name, dict(token=token, logs=logs, additions=additions.state_dict(),
                optimizer=optimizer.state_dict(), exposures={task: dict(values) for task, values in exposures.items()}))
            f.atomic_json(marker, dict(token=token, step=step, checkpoint=name, sha256=f.sha256(folder / name)))
            train.atomic_csv(folder / "training_log.csv", logs)
            if previous is not None and previous != name:
                (folder / previous).unlink(missing_ok=True)
            previous = name
        if step == 1 or step % settings["log_every"] == 0 or step == steps:
            print(f"[SOURCE] {step}/{steps}  A={log['full_A_loss']:.5f}  B={log['full_B_loss']:.5f}  C={log['full_C_loss']:.5f}", flush=True)
    coverage = []
    for task in TASKS:
        for car, indices in sorted(dataset.pools[task].items()):
            coverage.append(dict(task=task, vehicle_id=car, source_window_pool=len(indices),
                distinct_windows=sum(i in exposures[task] for i in indices),
                presentations_per_variant=sum(exposures[task][i] for i in indices)))
        require(sum(v["presentations_per_variant"] for v in coverage if v["task"] == task) == steps * batch * accum,
                "Incomplete source sample accounting")
    train.atomic_csv(folder / "source_coverage.csv", coverage)


def export_module(module, path, metadata):
    state = {key: value.detach().cpu() for key, value in module.state_dict().items()}
    digest = frozen_encoder.tensor_digest(state)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(saved["identity"] == metadata and digest == frozen_encoder.tensor_digest(saved["state"]),
                "Existing fixed_width export differs: " + str(path))
    else:
        probe.atomic_torch(path, dict(identity=metadata, state=state))
    return f.sha256(path)


@torch.no_grad()
def dependence(model, dataset, device):

    task, changes = model.task, []
    for sample in bc.base.temporal.fixed_examples(dataset, task):
        inputs, targets, base = frozen_encoder.st.collate([sample])
        inputs, base = n.to_device(inputs, device), base.to(device)
        key = task.lower()
        actual = model(inputs, base)[key]
        hook = model.encoder.branch.register_forward_hook(lambda _, __, state: torch.zeros_like(state))
        try:
            delta = (actual - model(inputs, base)[key])[targets[key + "_mask"].to(device)]
        finally:
            hook.remove()
        # C must change relative cell scores, not just add a constant to a query.
        value = delta.max() - delta.min() if task == "C" else delta.abs().max()
        changes.append(float(value))
    return dict(task=task, source_windows=len(changes), maximum_change=max(changes),
                depends_on_new_shared_features=max(changes) > 1e-12)


def evaluate(bundles, exports, records, reference, config, ctx, out):
    fields, vehicles = [], []
    cars = set(ctx.pilot["validation_vehicles"])
    digest = b.canonical_hash(config)
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for task in TASKS:
            candidates = {}
            for variant, bundle in bundles.items():
                folder = out / variant / task
                model = bundle[task].eval()
                evaluate_task = bc.ceval.evaluate if task == "C" else bc.hybrid.evaluate
                bound = exports[variant]
                record = evaluate_task(model, task, "final", bound["heads_sha256"], bound["encoder_sha256"], folder,
                    digest, ctx, connection, ctx.train_settings, (records[task]["coverage"], records[task]["per_vehicle"]))
                report = frozen_encoder.transfer.verify_validation(folder, record, ctx.archives)
                require(report["registered_validation_vehicles"] == len(cars), "Development cohort changed")
                path = folder / "validation/final"
                coverage = r.read_csv(path / "validation_coverage.csv")
                expected = [row for row in records[task]["coverage"] if row["vehicle_id"] in cars]
                control.same_coverage(coverage, expected, ("task", "scope", "field", "vehicle_id"))
                candidates[variant] = table(r.read_csv(path / "validation_per_vehicle.csv"), cars, task, "neural")
            comparisons = [(variant + "_vs_frozen_encoder", data, reference[task]["frozen_encoder"]) for variant, data in candidates.items()]
            others = {**{k: v for k, v in reference[task].items() if k != "frozen_encoder"},
                      **{k: v for k, v in candidates.items() if k != "full"}}
            comparisons.extend(("full_vs_" + name, candidates["full"], data) for name, data in others.items())
            for label, left, right in comparisons:
                paired_fields, paired_cars = pair(left, right, label)
                fields.extend(paired_fields)
                vehicles.extend(paired_cars)
    summary = bc.base.results.intervals(vehicles)
    for row in summary:
        row["training_seed"] = config["adaptation_seed"]
        row["interval_scope"] = "pointwise_paired_vehicles_conditional_on_fixed_development_runs"
    for name, rows in (("comparison_fields", fields), ("comparison_per_vehicle", vehicles), ("comparison_summary", summary)):
        train.atomic_csv(out / (name + ".csv"), rows)
    return summary


def publish(out, prefix, report, description):
    rows = report["comparisons"]
    main = [row for row in rows if row["comparison"] == "full_vs_frozen_encoder"]
    require({(row["task"], row["metric"]) for row in main} == set(comparison.FROZEN_ENCODER_SCORES), "Incomplete ABC evaluation")
    report["all_primary_point_estimates_improved"] = all(row["benefit"] > 0 for row in main if row["metric"] != "recall")
    lines = ["CORAL fixed_width", description, "task metric comparison scored_vehicles left right benefit lower95 upper95"]
    for row in rows:
        lines.append(" ".join(str(row[key]) for key in ("task", "metric", "comparison", "vehicles_scored",
            "left_macro", "right_macro", "benefit", "vehicle_interval_lower", "vehicle_interval_upper")))
    (out / "summary_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rt.write_completed(out, prefix, report)
    print("\n".join(lines), flush=True)
    return report


def run(args):
    ctx, config, records, reference = prepare(args)
    token = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, token, STATUS)
            if done is not None:
                print("Verified completed fixed_width run:", out, flush=True)
                return done
            print(f"[fixed_width] {len(ctx.pilot['source_vehicles'])} source, {len(ctx.pilot['validation_vehicles'])} validation vehicles; {config['variants']}", flush=True)
            parent = frozen_encoder.load_bundle(args.frozen_encoder_dir, str(ctx.device))
            before = frozen_encoder.tensor_digest(parent["A"].encoder.state_dict()), frozen_encoder.heads_digest(parent)
            additions, bundles = initialize(parent, config, ctx.device)
            dataset = pilot.PilotSourceData(ctx)
            train.atomic_csv(out / "zero_equivalence.csv", check_zero(parent, bundles["full"], dataset, ctx.device))
            fit(parent, additions, dataset, ctx, config, out)
            exports = {}
            for variant, part in additions.items():
                folder = out / variant
                folder.mkdir(exist_ok=True)
                lineage = dict(encoder_version=net.VERSION, parent_encoder_version=net.PARENT_VERSION, variant=variant,
                    parent_encoder_sha256=config["frozen_encoder"]["encoder_sha256"], config_sha256=token)
                encoder_sha = export_module(part.branch, folder / "shared_encoder.pt", lineage)
                heads_sha = export_module(part.heads, folder / "task_heads.pt", dict(lineage, encoder_sha256=encoder_sha,
                    parent_heads_sha256=config["frozen_encoder"]["heads_sha256"]))
                exports[variant] = dict(encoder_sha256=encoder_sha, heads_sha256=heads_sha,
                    new_encoder_parameters=sum(p.numel() for p in part.branch.parameters()),
                    new_head_parameters=sum(p.numel() for p in part.heads.parameters()),
                    same_encoder_object_for_ABC=all(model.encoder is bundles[variant]["A"].encoder for model in bundles[variant].values()))
            probes = [dependence(bundles["full"][task], dataset, ctx.device) for task in TASKS]
            train.atomic_csv(out / "source_dependence.csv", probes)
            summary = evaluate(bundles, exports, records, reference, config, ctx, out)
            require(before == (frozen_encoder.tensor_digest(parent["A"].encoder.state_dict()), frozen_encoder.heads_digest(parent)),
                    "Inherited encoder or old task head changed")
            report = dict(status=STATUS, config=config, config_sha256=token, exports=exports, source_dependence=probes,
                evaluated_tasks=list(TASKS), adaptation_steps_per_variant=args.steps, target_used=False, automatic_promotion=False,
                full_development_validation=config["full_development_validation"], same_vehicle_frozen_encoder_reference="saved_candidate_rows",
                comparisons=summary)
            return publish(out, PREFIX, report, f"source={len(ctx.pilot['source_vehicles'])}  "
                f"validation={len(ctx.pilot['validation_vehicles'])}  seed={args.seed}  steps={args.steps}")
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def load_bundle(directory, device="cpu", variant="full"):
    root = Path(directory).resolve()
    report = control.completed_input(root, PREFIX, STATUS)
    config = report["config"]
    control.check_code(config)
    require(variant in config["variants"], "This fixed_width variant was not fitted")
    old = config["frozen_encoder"]
    parent_dir = Path(old["directory"])
    rt.check_files(parent_dir, {frozen_encoder.PREFIX + "_run_report.json": old["report_sha256"],
                                "shared_encoder.pt": old["encoder_sha256"], "frozen_heads.pt": old["heads_sha256"]})
    parent = frozen_encoder.load_bundle(parent_dir, device)
    part = net.Additions(parent["A"].encoder.width, variant).to(device)
    identity = dict(encoder_version=net.VERSION, parent_encoder_version=net.PARENT_VERSION, variant=variant,
                    parent_encoder_sha256=old["encoder_sha256"], config_sha256=report["config_sha256"])
    node = report["exports"][variant]
    for name, module, expected, sha in (
        ("shared_encoder.pt", part.branch, identity, node["encoder_sha256"]),
        ("task_heads.pt", part.heads, dict(identity, encoder_sha256=node["encoder_sha256"],
                                           parent_heads_sha256=old["heads_sha256"]), node["heads_sha256"])):
        require(sha == report["files"][variant + "/" + name], "fixed_width export binding changed")
        saved = torch.load(root / variant / name, map_location=device, weights_only=True)
        require(saved["identity"] == expected, "fixed_width export lineage differs")
        module.load_state_dict(saved["state"], strict=True)
    bundle = net.make_bundle(parent, part)
    return {task: model.requires_grad_(False).eval() for task, model in bundle.items()}


def evaluate_saved(args):
    root, output = args.run_dir.resolve(), args.output_dir.resolve()
    require(root != output and root not in output.parents and output not in root.parents, "Output overlaps fitted fixed_width")
    fitted = control.completed_input(root, PREFIX, STATUS)
    old = fitted["config"]
    control.check_code(old)
    external = old.get("external_comparison")
    inherited = SimpleNamespace(frozen_encoder_dir=Path(old["frozen_encoder"]["directory"]), scaler_file=Path(old["scaler_file"]),
        input_validation_file=Path(old["input_validation_file"]), comparison_dir=Path(external["directory"]) if external else None,
        output_dir=output, device=old["device"], source_vehicles=old["inventory"]["requested_source_vehicles"],
        validation_vehicles=0, seed=old["adaptation_seed"], steps=old["settings"]["steps"], learning_rate=old["learning_rate"],
        checkpoint_every=old["checkpoint_every"], full_only=True)
    ctx, config, records, reference = prepare(inherited)
    require(config["full_development_validation"] and config["frozen_encoder"] == old["frozen_encoder"]
            and config.get("external_comparison") == external and all(config[k] == old[k] for k in control.BINDINGS),
            "Saved-weight evaluation data or comparison changed")
    config.update(operation="evaluate_saved_full_variant", fitted_dir=str(root), training_roles=[],
                  fitted_report_sha256=f.sha256(root / (PREFIX + "_run_report.json")), fitted_weights=fitted["exports"]["full"])
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, EVAL_PREFIX) as out:
        try:
            done = rt.read_completed(out, EVAL_PREFIX, digest, EVAL_STATUS)
            if done is not None:
                print("Verified saved-weight evaluation:", out, flush=True)
                return done
            model = load_bundle(root, str(ctx.device))
            summary = evaluate({"full": model}, fitted["exports"], records, reference, config, ctx, out)
            report = dict(status=EVAL_STATUS, config=config, config_sha256=digest, evaluated_tasks=list(TASKS),
                          new_optimizer_updates=0, target_used=False, automatic_promotion=False,
                          full_development_validation=True, same_vehicle_frozen_encoder_reference="saved_candidate_rows", comparisons=summary)
            return publish(out, EVAL_PREFIX, report, f"fixed fitted weights  updates=0  validation={len(ctx.pilot['validation_vehicles'])}")
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, EVAL_PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen-encoder-dir", type=Path, required=True)
    cli.add_argument("--scaler-file", type=Path, required=True)
    cli.add_argument("--input-validation-file", type=Path, required=True)
    cli.add_argument("--comparison-dir", type=Path, help="Completed external baseline run for same-vehicle comparisons")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--source-vehicles", type=int, default=24, help="0 selects all frozen source vehicles")
    cli.add_argument("--validation-vehicles", type=int, default=12, help="0 selects the full development cohort")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--steps", type=int, default=512)
    cli.add_argument("--learning-rate", type=float, default=3e-4)
    cli.add_argument("--checkpoint-every", type=int, default=32)
    cli.add_argument("--full-only", action="store_true", help="Fit only the primary fixed_width variant")
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    if sys.argv[1:2] == ["evaluate"]:
        cli = argparse.ArgumentParser(description="Evaluate the fitted full fixed_width on all registered development vehicles")
        cli.add_argument("--run-dir", type=Path, required=True)
        cli.add_argument("--output-dir", type=Path, required=True)
        cli.add_argument("--resume", action="store_true")
        evaluate_saved(cli.parse_args(sys.argv[2:]))
    else:
        run(parser().parse_args())
