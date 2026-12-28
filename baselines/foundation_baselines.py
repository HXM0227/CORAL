"""Foundation baselines."""
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import closing
from importlib.metadata import version
import math
from pathlib import Path
import sqlite3
import time

import torch

import train_series as series_training
import evaluate_series as holdout
import foundation_models as models

abc, rt, b, f, d, n = series_training.abc, series_training.rt, series_training.b, series_training.f, series_training.d, series_training.n
evaluation = holdout.evaluation
PREFIX, STATUS = "foundation_baselines", "complete_foundation_baselines"
VERSION = "CORAL-foundation-baselines"
INITIALIZATION = "random_from_config"
METHOD_TASKS = {(task, method) for task in models.TASKS for method in models.MODELS}
ANCHORS = ("denominators_per_vehicle_field.csv", "denominators_per_vehicle.csv")


def code_modules():
    return (sys.modules[__name__], models, *series_training.code_modules(), holdout, evaluation, evaluation.art, evaluation.scoring)


def versions():
    packages = [package for _, package in models.MODELS.values()]
    return {p: version(p) for p in (*packages, "transformers", "huggingface-hub", "safetensors")}


def build(ctx, config, method, task):
    opts = config["options"]
    interface = models.Interface(opts["max_cells"], opts["max_probes"], opts["max_motors"])
    settings = config["encoder_configs"][method]
    return models.TaskModel(method, task, settings, interface, opts["width"], opts["series_chunk"]).to(ctx.device)


def fit(ctx, source, method, task, folder, args, config, token):

    folder.mkdir(parents=True, exist_ok=True)
    schedule, usage, target_count = abc.fitting.source_schedule(ctx, source, task, args)
    schedule_hash = b.canonical_hash(schedule)
    torch.manual_seed(args.seed)
    model = build(ctx, config, method, task)
    protocol = series_training.FIT_PROTOCOL
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol["learning_rate"],
                                  weight_decay=protocol["weight_decay"])
    identity = dict(task=task, method=method, initialization=INITIALIZATION)
    state = abc.fitting.cached_state(folder, "state.json", token)
    done, elapsed = 0, 0.
    if state is not None:
        done, elapsed = state["step"], state["train_seconds"]
        path = folder / f"step_{done}.pt"
        rt.require(0 < done <= args.neural_steps and state["schedule"] == schedule_hash
                   and set(state["files"]) == {path.name}
                   and all(state.get(k) == v for k, v in identity.items()), "Changed TSFM training state")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        rt.require(all(saved.get(k) == v for k, v in identity.items()), "Wrong TSFM task or model checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.random.set_rng_state(saved["cpu_rng"])
        if ctx.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], ctx.device)
        del saved
    previous = folder / f"step_{done}.pt"
    series_training.synchronize(ctx.device)
    start = time.perf_counter()
    model.train()
    for index in range(done, args.neural_steps):
        step = index + 1
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = abc.train.learning_rate(
            step, args.neural_steps, protocol["learning_rate"], protocol["warmup_fraction"])
        first = index * args.neural_accumulation
        for batch in schedule[first:first+args.neural_accumulation]:
            inputs, labels = n.collate_examples([source.example(i, task) for i in batch])
            prediction = model(n.to_device(inputs, ctx.device))
            loss = abc.models.supervised_loss(prediction, n.to_device(labels, ctx.device), task)
            rt.require(bool(torch.isfinite(loss)), "Nonfinite source loss")
            (loss / args.neural_accumulation).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), protocol["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step == args.neural_steps:
            series_training.synchronize(ctx.device)
            path = folder / f"step_{step}.pt"
            series_training.probe.atomic_torch(path, dict(**identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                           cpu_rng=torch.random.get_rng_state(),
                                           cuda_rng=torch.cuda.get_rng_state(ctx.device) if ctx.device.type == "cuda" else None))
            state = dict(**identity, token=token, step=step, schedule=schedule_hash, files={path.name: f.sha256(path)},
                         train_seconds=elapsed + time.perf_counter() - start)
            f.atomic_json(folder / "state.json", state)
            if previous.exists() and previous != path:
                previous.unlink()
            previous = path
            print(f"[{task}/{method}] {step}/{args.neural_steps} updates", flush=True)
    abc.train.atomic_csv(folder / "source_usage.csv", usage)
    record = dict(method=method, train_task=task, initialization=INITIALIZATION,
                  objective=protocol["objectives"][task], updates=state["step"],
                  checkpoint=previous.relative_to(ctx.output_dir).as_posix(), sha256=state["files"][previous.name],
                  train_seconds=state["train_seconds"], schedule_sha256=schedule_hash, source_vehicles=len(usage),
                  window_presentations=len(schedule) * args.neural_batch_size, target_presentations=target_count,
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model.eval(), record


def run_summary(out, scope, options, *, rows=None, error=None, stage=None):
    lines = [f"{VERSION} | {scope} | {out}",
             (f"Source recipe: seed={options['seed']}, steps={options['neural_steps']}, "
              f"batch={options['neural_batch_size']}, accumulation={options['neural_accumulation']}")]
    if error is not None:
        lines.append(f"Failed at {stage}: {type(error).__name__}: {error}")
    else:
        lines.append("Complete: 2 randomly initialized architectures x 3 independently supervised tasks")
        for row in rows:
            lines.append(f"{row['method']} | A nMAE={row['a_nmae']:.6f} (n={row['a_vehicles']})"
                         f" | B nMAE={row['b_nmae']:.6f} (n={row['b_vehicles']})"
                         f" | C NDCG={row['c_ndcg']:.6f}, Recall={row['c_recall']:.6f} (n={row['c_vehicles']})")
    message = "\n".join(lines) + "\n"
    path = out / "run_summary.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(message, encoding="utf-8")
    temporary.replace(path)
    print(message, end="", flush=True)


def matrix(scores, coverage=None):
    overall = {(row["task"], row["method"]): row for row in abc.m.summarize(scores) if row["field"] == abc.OVERALL}
    rt.require(set(overall) == METHOD_TASKS, "Incomplete TSFM ABC scores")
    result = []
    for method in models.MODELS:
        a, forecast, c = (overall[task, method] for task in models.TASKS)
        recall = c["recall_vehicle_macro"]
        rt.require(recall is not None and math.isfinite(recall) and 0 <= recall <= 1, "Invalid C Recall")
        row = dict(method=method, architecture_reference=models.MODELS[method][0], initialization=INITIALIZATION,
                   a_nmae=series_training.metric_value(a, "A"), b_nmae=series_training.metric_value(forecast, "B"),
                   c_ndcg=series_training.metric_value(c, "C"), c_recall=recall)
        for task in models.TASKS:
            prefix = task.lower()
            row[prefix + "_vehicles"] = overall[task, method]["vehicles_scored"]
            if coverage is not None:
                matched = [item for item in coverage if item["method"] == method and item["task"] == task
                           and item["paired_qualified"]]
                rt.require(len(matched) == row[prefix + "_vehicles"], f"Vehicle macro count differs: {task}/{method}")
                row[prefix + "_windows"] = sum(item["paired_windows"] for item in matched)
        result.append(row)
    return result


def validation(args):
    ctx = rt.preflight(args)
    torch.set_num_threads(args.threads)
    options = {key: val for key, val in vars(args).items() if not isinstance(val, Path) and key not in ("phase", "resume")}
    config = rt.make_config(ctx, argparse.Namespace(steps=args.neural_steps), VERSION, code_modules(),
                            dict(options=options, libraries=versions(), target_used=False, source_protocol="SUPERVISED",
                                 validation_scope=abc.SCOPE, fit_protocol=series_training.FIT_PROTOCOL,
                                 initialization=INITIALIZATION, external_pretraining=False,
                                 encoder_configs=models.ENCODER_CONFIGS))
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        if rt.read_completed(out, PREFIX, digest, STATUS):
            print((out / "run_summary.txt").read_text(encoding="utf-8"), end="", flush=True)
            return
        stage = "SUPERVISED source preparation"
        try:
            source = d.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings,
                                  ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            refs = series_training.series.references(ctx)
            fits, evaluations, coverage, scores = [], [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                for task in models.TASKS:
                    for method in models.MODELS:
                        root = out / task / method
                        stage = f"source fit {task}/{method}"
                        model, record = fit(ctx, source, method, task, root / "fit", args, config,
                                            b.canonical_hash([digest, task, method]))
                        fits.append(record)
                        stage = f"validation {task}/{method}"
                        token = b.canonical_hash([digest, task, method, record["sha256"]])
                        support, rows = abc.evaluate(ctx, connection, task, {}, {method: model}, [method],
                                                     args, refs[task], root / "validation", token)
                        scores.extend(row for row in rows if row["method"] == method)
                        coverage.extend(dict(row, model=method) for row in support)
                        evaluations.append(dict(task=task, method=method, train_task=task, model_sha256=record["sha256"]))
                        del model
            stage = "publish validation results"
            table = matrix(scores)
            for name, rows in (("source_fit", fits), ("evaluations", evaluations), ("validation_coverage", coverage),
                               ("per_vehicle_fields", scores), ("table_tsfm_abc_validation", table)):
                abc.train.atomic_csv(out / (name + ".csv"), rows)
            f.atomic_json(out / "frozen_models.json", dict(config_sha256=digest, checkpoints=fits, evaluations=evaluations))
            run_summary(out, "validation", options, rows=table)
            rt.write_completed(out, PREFIX, dict(status=STATUS, config=config, config_sha256=digest,
                                                 target_used=False, fitted_model_tasks=len(fits),
                                                 scored_model_tasks=len(evaluations)))
        except (Exception, KeyboardInterrupt) as error:
            rt.fail(out, PREFIX, error)
            run_summary(out, "validation", options, stage=stage, error=error)
            raise


def check_validation(root, ctx):
    report = b.read_json(root / (PREFIX + "_run_report.json"))
    digest = report["config_sha256"]
    rt.read_completed(root, PREFIX, digest, STATUS, repair_status=False)
    cfg = report["config"]
    rt.require(cfg["version"] == VERSION and not report["target_used"]
               and report["fitted_model_tasks"] == report["scored_model_tasks"] == len(METHOD_TASKS)
               and cfg["initialization"] == INITIALIZATION and cfg["external_pretraining"] is False
               and cfg["encoder_configs"] == models.ENCODER_CONFIGS
               and cfg["fit_protocol"] == series_training.FIT_PROTOCOL and cfg["source_protocol"] == "SUPERVISED"
               and cfg["validation_scope"] == abc.SCOPE and cfg["libraries"] == versions()
               and cfg["torch"] == str(torch.__version__)
               and cfg["code_sha256"] == {Path(m.__file__).name: f.sha256(Path(m.__file__)) for m in code_modules()},
               "Unexpected TSFM validation protocol, code or dependencies")
    rt.require(all(cfg[k] == val for k, val in evaluation.art.context_bindings(ctx).items()),
               "TSFM validation and EVALUATION used different data")
    frozen = b.read_json(root / "frozen_models.json")
    rt.require(frozen["config_sha256"] == digest, "Frozen TSFM manifest differs")
    checkpoints = {(row["train_task"], row["method"]): row for row in frozen["checkpoints"]}
    rt.require(set(checkpoints) == METHOD_TASKS and len(frozen["checkpoints"]) == len(METHOD_TASKS),
               "Expected six independent TSFM checkpoints")
    observed = {(r["task"], r["method"]): (r["train_task"], r["model_sha256"]) for r in frozen["evaluations"]}
    expected = {key: (key[0], row["sha256"]) for key, row in checkpoints.items()}
    rt.require(observed == expected and len(frozen["evaluations"]) == len(METHOD_TASKS),
               "TSFM validation does not link each task to its own weights")
    for (task, method), row in checkpoints.items():
        updates = cfg["options"]["neural_steps"]
        path = f"{task}/{method}/fit/step_{updates}.pt"
        rt.require(row["checkpoint"] == path and row["updates"] == updates
                   and row["initialization"] == INITIALIZATION
                   and row["objective"] == series_training.FIT_PROTOCOL["objectives"][task]
                   and report["files"].get(path) == row["sha256"], f"Unexpected checkpoint for {task}/{method}")
    return cfg, digest, checkpoints


def restore(ctx, root, cfg, checkpoints, method, task):
    row = checkpoints[task, method]
    path = abc.r.inside(root, row["checkpoint"])
    rt.require(f.sha256(path) == row["sha256"], f"Changed TSFM weights: {task}/{method}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    rt.require(saved.get("task") == task and saved.get("method") == method
               and saved.get("initialization") == INITIALIZATION,
               f"Wrong TSFM checkpoint identity: {task}/{method}")
    model = build(ctx, cfg, method, task)
    model.load_state_dict(saved["model"], strict=True)
    return model.requires_grad_(False).eval()


def target(args):
    root, evaluation_dir, out = (path.resolve() for path in (args.validation_dir, args.evaluation_dir, args.output_dir))
    for origin in (root, evaluation_dir):
        rt.require(out != origin and out not in origin.parents and origin not in out.parents,
                   f"Output overlaps a completed run: {origin}")
    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    report_path = evaluation_dir / evaluation.REPORT
    report = b.read_json(report_path)
    rt.require(report["status"] == "complete_evaluation_target" and report["freeze_sha256"] == evaluation_digest,
               "Expected a completed EVALUATION freeze and result")
    rt.check_files(evaluation_dir, {name: report["files"][name] for name in ANCHORS})
    request = plan["request"]
    ctx, split, steps = evaluation.open_context(dict(request, paths=dict(request["paths"], output_dir=str(out))))
    rt.require(split == plan["split"] and steps == plan["protocol"]["steps"]
               and evaluation.art.context_bindings(ctx) == plan["context_sha256"]
               and evaluation.runtime(ctx, plan["baseline_jobs"]) == plan["runtime"], "EVALUATION context differs from frozen protocol")
    for name, digest in plan["files"].items():
        path = Path(name)
        if path.suffix == ".py" or path == ctx.baseline_dir / "task_qualification.csv":
            rt.require(f.sha256(path) == digest, f"EVALUATION frozen dependency changed: {path}")
    cfg, val_digest, checkpoints = check_validation(root, ctx)
    opts = cfg["options"]
    caps = [opts["max_cells"], opts["max_probes"], opts["max_motors"]]
    evaluation.check_series_capacities(ctx, split["target"], {"SERIES": {"TSFM": {"capacities": caps}}})
    options = dict(request["options"], batch_size=opts["eval_batch_size"])
    config = dict(version=VERSION, scope=holdout.SCOPE, evaluation_dir=str(evaluation_dir), validation_dir=str(root),
                  evaluation_freeze_sha256=evaluation_digest, evaluation_report_sha256=f.sha256(report_path),
                  validation_sha256=val_digest, validation_report_sha256=f.sha256(root / (PREFIX + "_run_report.json")),
                  scoring_options=options)
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as folder:
        if rt.read_completed(folder, PREFIX, digest, STATUS):
            print((folder / "run_summary.txt").read_text(encoding="utf-8"), end="", flush=True)
            return
        stage = "EVALUATION target registration"
        try:
            registrations = evaluation.registered_records(ctx.baseline_dir / "task_qualification.csv", split, "target")
            fields, vehicles, scores = [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                for task in models.TASKS:
                    for method in models.MODELS:
                        stage = f"target {task}/{method}"
                        model = restore(ctx, root, cfg, checkpoints, method, task)
                        ckpts = folder / "checkpoints" / task / method
                        ckpts.mkdir(parents=True, exist_ok=True)
                        for i, car in enumerate(split["target"], 1):
                            record = evaluation.vehicle_result(ckpts, digest, ctx, car, task, lambda: evaluation.scoring.score_vehicle(
                                ctx, connection, car, task, {}, {}, {method: model}, options, registrations[car, task]))
                            fields.extend(row for row in record["field_coverage"] if row["method"] == method)
                            vehicles.extend(row for row in record["vehicle_coverage"] if row["method"] == method)
                            scores.extend(row for row in record["scores"] if row["method"] == method)
                            print(f"[target {task}/{method}] {i}/{len(split['target'])} {car}", flush=True)
                        del model
            stage = "compare EVALUATION denominators and publish results"
            field_keys, vehicle_keys = ("vehicle_id", "task", "field"), ("vehicle_id", "task")
            fields = holdout.check_denominators(fields, holdout.archived_denominators(evaluation_dir / ANCHORS[0], field_keys),
                                                field_keys, models.MODELS, by_field=True)
            vehicles = holdout.check_denominators(vehicles, holdout.archived_denominators(evaluation_dir / ANCHORS[1], vehicle_keys),
                                                  vehicle_keys, models.MODELS, by_field=False)
            table = matrix(scores, vehicles)
            for name, rows in ((ANCHORS[0], fields), (ANCHORS[1], vehicles),
                               ("per_vehicle_fields.csv", scores), ("table_tsfm_abc_target.csv", table)):
                abc.train.atomic_csv(folder / name, rows)
            run_summary(folder, holdout.SCOPE, opts, rows=table)
            rt.write_completed(folder, PREFIX, dict(status=STATUS, config=config, config_sha256=digest,
                                                    optimizer_updates=0, scored_model_tasks=len(METHOD_TASKS)))
        except (Exception, KeyboardInterrupt) as error:
            rt.fail(folder, PREFIX, error)
            run_summary(folder, holdout.SCOPE, opts, stage=stage, error=error)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="phase", required=True)

    train = series_training.parser()
    train.add_argument("--series-chunk", type=abc.positive, default=128)
    stages.add_parser("validation", parents=[train], add_help=False)
    score = stages.add_parser("target")
    for name in ("validation-dir", "evaluation-dir", "output-dir"):
        score.add_argument("--" + name, type=Path, required=True)
    score.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    args = parser().parse_args()
    (validation if args.phase == "validation" else target)(args)
