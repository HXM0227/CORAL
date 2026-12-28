"""Evaluate series."""
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import sqlite3

import torch

import evaluation_protocol as evaluation
import train_series as validation
import series_adapters as models

abc, rt, b, f = validation.abc, validation.rt, validation.b, validation.f
PREFIX, STATUS = "evaluate_series", "complete_evaluate_series"
SCOPE = "internal_development_holdout_supplement"
DENOMINATORS = ("candidate_windows", "label_qualified", "label_windows", "label_elements",
                "paired_windows", "paired_elements", "paired_qualified")


def archived_denominators(path, keys):
    rows = [row for row in abc.r.read_csv(path) if row["method"] == "decay_gating"]
    by_key = {tuple(row[key] for key in keys): row for row in rows}
    rt.require(rows and len(by_key) == len(rows), f"Missing or duplicate EVALUATION denominator rows: {path}")
    return by_key


def check_denominators(rows, archived, keys, names, *, by_field):
    relevant = [row for row in rows if row["method"] in names]
    expected = {(key, method) for key in archived for method in names}
    actual = {(tuple(row[key] for key in keys), row["method"]) for row in relevant}
    rt.require(len(actual) == len(relevant) and actual == expected,
               "The SERIES and archived EVALUATION vehicle/field grids differ")
    cols = (*DENOMINATORS, "label_time_blocks", "paired_time_blocks") if by_field else DENOMINATORS
    for row in relevant:
        key = tuple(row[column] for column in keys)
        old = archived[key]
        for col in cols:
            reference = f.truth(old[col]) if col.endswith("_qualified") else int(old[col])
            rt.require(row[col] == reference, f"EVALUATION denominator differs for {key}/{row['method']}: {col}")
        # Both common sets must contain every qualified label; equal sizes then
        # identify the same scored labels, rather than just equally sized sets.
        counts = ("windows", "elements", "time_blocks") if by_field else ("windows", "elements")
        for unit in counts:
            rt.require(row["paired_" + unit] == row["label_" + unit],
                       f"EVALUATION/SERIES common support does not cover all labels: {key}/{row['method']}")
    return relevant


def check_validation(root, ctx):
    report = b.read_json(root / (validation.PREFIX + "_run_report.json"))
    digest = report["config_sha256"]
    rt.read_completed(root, validation.PREFIX, digest, validation.STATUS, repair_status=False)
    cfg = report["config"]
    rt.require(cfg["version"] == validation.VERSION and not report["target_used"]
               and report["fitted_model_tasks"] == len(models.METHODS) * len(models.TASKS)
               and report["scored_model_tasks"] == len(models.METHODS) * len(models.TASKS)
               and cfg["validation_scope"] == abc.SCOPE and cfg["source_protocol"] == "SUPERVISED"
               and cfg["fit_protocol"] == validation.FIT_PROTOCOL
               and cfg["libraries"]["pypots"] == version("pypots") and cfg["torch"] == str(torch.__version__),
               "Unexpected SERIES validation configuration or runtime")
    for key, value in evaluation.art.context_bindings(ctx).items():
        rt.require(cfg[key] == value, f"EVALUATION and SERIES inputs differ: {key}")
    code = {Path(module.__file__).name: f.sha256(Path(module.__file__)) for module in validation.code_modules()}
    rt.require(cfg["code_sha256"] == code, "SERIES validation code changed before holdout scoring")
    frozen = b.read_json(root / "frozen_models.json")
    rt.require(frozen["config_sha256"] == digest, "SERIES selection/config mismatch")
    checkpoints = {(row["train_task"], row["method"]): row for row in frozen["checkpoints"]}
    expected = {(task, name) for task in models.TASKS for name in models.METHODS}
    rt.require(set(checkpoints) == expected and len(frozen["checkpoints"]) == len(expected),
               "Incomplete independent SERIES task checkpoints")
    evaluations = {(row["task"], row["method"]): (row["train_task"], row["model_sha256"])
                   for row in frozen["evaluations"]}
    linked = {key: (key[0], row["sha256"]) for key, row in checkpoints.items()}
    rt.require(evaluations == linked and len(frozen["evaluations"]) == len(linked),
               "Validation results do not match each task's own checkpoint")
    opts = cfg["options"]
    for (task, method), row in checkpoints.items():
        expected_path = f"{task}/{method}/fit/step_{opts['neural_steps']}.pt"
        rt.require(row["checkpoint"] == expected_path and row["updates"] == opts["neural_steps"]
                   and row["width"] == opts["width"] and row["objective"] == validation.FIT_PROTOCOL["objectives"][task]
                   and report["files"].get(expected_path) == row["sha256"],
                   f"Unexpected fixed-final checkpoint for {task}/{method}")
    return cfg, digest, checkpoints


def restore_models(root, checkpoints, task, steps, interface, ctx):
    networks = {}
    for method in models.METHODS:
        row = checkpoints[task, method]
        model = models.make_model(method, task, steps, interface, row["width"],
                                  ctx.settings["grid_seconds"])
        path = abc.r.inside(root, row["checkpoint"])
        rt.require(f.sha256(path) == row["sha256"], f"Changed SERIES weights: {task}/{method}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        rt.require(saved.get("task") == task and saved.get("method") == method,
                   f"Wrong SERIES checkpoint task or model: {task}/{method}")
        model.load_state_dict(saved["model"], strict=True)
        networks[method] = model.requires_grad_(False).eval().to(ctx.device)
    return networks


def run(args):
    root, evaluation_dir, out = (path.expanduser().resolve() for path in (args.validation_dir, args.evaluation_dir, args.output_dir))
    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    report = b.read_json(evaluation_dir / evaluation.REPORT)
    rt.require(report["status"] == "complete_evaluation_target" and report["freeze_sha256"] == evaluation_digest,
               "EVALUATION result does not match the archived holdout freeze")
    anchors = ("denominators_per_vehicle_field.csv", "denominators_per_vehicle.csv")
    rt.check_files(evaluation_dir, {filename: report["files"][filename] for filename in anchors})

    request = plan["request"]
    ctx, split, steps = evaluation.open_context(dict(request, paths=dict(request["paths"], output_dir=str(out))))
    rt.require(split == plan["split"] and steps == plan["protocol"]["steps"]
               and evaluation.art.context_bindings(ctx) == plan["context_sha256"]
               and evaluation.runtime(ctx, plan["baseline_jobs"]) == plan["runtime"],
               "EVALUATION data, split or runtime differs from the frozen protocol")
    for path in (root, evaluation_dir):
        rt.require(out != path and out not in path.parents and path not in out.parents,
                   f"SERIES output overlaps an archived result directory: {path}")
    # Keep the target registration and scoring code tied to their original freeze.

    for name, digest in plan["files"].items():
        path = Path(name)
        if path.suffix == ".py" or path == ctx.baseline_dir / "task_qualification.csv":
            rt.require(f.sha256(path) == digest, f"EVALUATION frozen dependency changed: {path}")

    val_cfg, val_digest, checkpoints = check_validation(root, ctx)
    opts = val_cfg["options"]
    caps = [opts[k] for k in ("max_cells", "max_probes", "max_motors")]
    evaluation.check_series_capacities(ctx, split["target"], {"SERIES": {"all": {"capacities": caps}}})
    interface = models.Interface(*caps)
    options = dict(request["options"], batch_size=opts["eval_batch_size"])
    config = dict(version=validation.VERSION, scope=SCOPE, evaluation_dir=str(evaluation_dir), validation_dir=str(root),
                  evaluation_freeze_sha256=evaluation_digest, evaluation_report_sha256=f.sha256(evaluation_dir / evaluation.REPORT),
                  evaluation_denominators={name: report["files"][name] for name in anchors},
                  validation_config_sha256=val_digest,
                  validation_report_sha256=f.sha256(root / (validation.PREFIX + "_run_report.json")),
                  code_sha256={Path(module.__file__).name: f.sha256(Path(module.__file__))
                               for module in (sys.modules[__name__], validation, models, evaluation, evaluation.scoring, evaluation.art)},
                  scoring_options=options, checkpoint_selection=val_cfg["fit_protocol"]["selection"])
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        if rt.read_completed(out, PREFIX, digest, STATUS):
            print((out / "run_summary.txt").read_text(encoding="utf-8"), end="", flush=True)
            return
        stage = "target registration"
        try:
            field_keys, vehicle_keys = ("vehicle_id", "task", "field"), ("vehicle_id", "task")
            old_fields = archived_denominators(evaluation_dir / anchors[0], field_keys)
            old_vehicles = archived_denominators(evaluation_dir / anchors[1], vehicle_keys)
            registration = evaluation.registered_records(ctx.baseline_dir / "task_qualification.csv", split, "target")
            field_rows, field_coverage, vehicle_coverage = [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                for task in models.TASKS:
                    stage = f"restore target models {task}"
                    folder = out / "checkpoints" / task
                    folder.mkdir(parents=True, exist_ok=True)
                    networks = restore_models(root, checkpoints, task, steps, interface, ctx)
                    for i, car in enumerate(split["target"], 1):
                        stage = f"target scoring {task}/{car}"
                        result = evaluation.vehicle_result(folder, digest, ctx, car, task, lambda: evaluation.scoring.score_vehicle(
                            ctx, connection, car, task, {}, {}, networks, options, registration[car, task]))
                        field_rows.extend(row for row in result["scores"] if row["method"] in networks)
                        field_coverage.extend(result["field_coverage"])
                        vehicle_coverage.extend(result["vehicle_coverage"])
                        print(f"[SERIES target {task}] {i}/{len(split['target'])} {car}", flush=True)
                    del networks

            stage = "compare EVALUATION denominators"
            field_coverage = check_denominators(field_coverage, old_fields, field_keys, models.METHODS, by_field=True)
            vehicle_coverage = check_denominators(vehicle_coverage, old_vehicles, vehicle_keys, models.METHODS,
                                                  by_field=False)
            scores = abc.m.summarize(field_rows)
            matrix = accuracy_matrix_with_windows(scores, vehicle_coverage)
            stage = "publish target results"
            for name, rows in (("scores_target", scores), ("per_vehicle_fields_target", field_rows),
                               ("denominators_per_vehicle_field_target", field_coverage),
                               ("denominators_per_vehicle_target", vehicle_coverage), ("table_abc_target", matrix)):
                abc.train.atomic_csv(out / (name + ".csv"), rows)
            validation.summary(out, stage, SCOPE, matrix=matrix, options=opts)
            rt.write_completed(out, PREFIX, dict(status=STATUS, config=config, config_sha256=digest,
                                                 scope=SCOPE, evaluation_freeze_sha256=evaluation_digest,
                                                 optimizer_updates=0, target_vehicles=len(split["target"]),
                                                 scored_model_tasks=len(models.METHODS) * len(models.TASKS)))
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            validation.summary(out, stage, SCOPE, error=exc, options=opts)
            raise


def accuracy_matrix_with_windows(scores, coverage):
    matrix = validation.accuracy_matrix(scores)
    for entry in matrix:
        for task in models.TASKS:
            rows = [row for row in coverage if row["method"] == entry["method"] and row["task"] == task]
            qualified = [row for row in rows if row["paired_qualified"]]
            rt.require(entry[task.lower() + "_vehicles"] == len(qualified), f"Unexpected vehicle macro count: {task}")
            entry[task.lower() + "_windows"] = sum(row["paired_windows"] for row in qualified)
    return matrix


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("validation-dir", "evaluation-dir", "output-dir"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--resume", action="store_true")
    run(cli.parse_args())
