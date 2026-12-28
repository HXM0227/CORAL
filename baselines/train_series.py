"""Train series."""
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

import series_baselines as series
import series_adapters as full_models

abc, rt, b, f, d, n, probe = series.abc, series.rt, series.b, series.f, series.d, series.n, series.probe
synchronize = series.synchronize
PREFIX, STATUS, VERSION = "train_series", "complete_train_series_validation", "CORAL-series-training"
FIT_PROTOCOL = dict(selection="fixed_final", optimizer="AdamW", learning_rate=abc.models.LEARNING_RATE,
                    weight_decay=.0001, warmup_fraction=.05, learning_rate_schedule="cosine",
                    gradient_clip=1., objectives={"A": "window_field_balanced_mae",
                                                  "B": "window_field_balanced_mae",
                                                  "C": "window_balanced_relevance_mse"})


def code_modules():
    return (sys.modules[__name__], full_models, series, series.models, abc, abc.fitting, abc.models,
            abc.evaluator, abc.r, rt, b, d, n, f, probe, abc.m, abc.train,
            abc.train_support_encoder)


def fit(ctx, source, method, task, folder, args, token, interface):
    folder.mkdir(parents=True, exist_ok=True)
    schedule, usage, target_count = abc.fitting.source_schedule(ctx, source, task, args)
    schedule_hash = b.canonical_hash(schedule)
    steps = len(source.example(schedule[0][0], task)["inputs"]["elapsed_seconds"])
    torch.manual_seed(args.seed)
    model = full_models.make_model(method, task, steps, interface, args.width, ctx.settings["grid_seconds"]).to(ctx.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=FIT_PROTOCOL["learning_rate"],
                                  weight_decay=FIT_PROTOCOL["weight_decay"])
    state = abc.fitting.cached_state(folder, "state.json", token)
    elapsed, done = 0., 0
    identity = dict(task=task, method=method)
    if state:
        done, elapsed = state["step"], state["train_seconds"]
        path = folder / f"step_{done}.pt"
        rt.require(0 < done <= args.neural_steps and set(state["files"]) == {path.name}
                   and state["schedule"] == schedule_hash
                   and all(state.get(key) == value for key, value in identity.items()),
                   "Changed training checkpoint or schedule")
        saved = torch.load(path, map_location=ctx.device, weights_only=True)
        rt.require(all(saved.get(key) == value for key, value in identity.items()), "Wrong checkpoint task or model")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
    synchronize(ctx.device)
    start = time.perf_counter()
    previous = folder / f"step_{done}.pt"
    model.train()
    for idx in range(done, args.neural_steps):
        step = idx+1
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = abc.train.learning_rate(
            step, args.neural_steps, FIT_PROTOCOL["learning_rate"], FIT_PROTOCOL["warmup_fraction"])
        first = idx * args.neural_accumulation
        for batch in schedule[first:first+args.neural_accumulation]:
            examples = [source.example(i, task) for i in batch]
            inputs, labels = n.collate_examples(examples)
            pred = model(n.to_device(inputs, ctx.device))
            loss = abc.models.supervised_loss(pred, n.to_device(labels, ctx.device), task)
            rt.require(bool(torch.isfinite(loss)), "Nonfinite source loss")
            (loss / args.neural_accumulation).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), FIT_PROTOCOL["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0 or step == args.neural_steps:
            synchronize(ctx.device)
            path = folder / f"step_{step}.pt"
            probe.atomic_torch(path, dict(**identity, model=model.state_dict(), optimizer=optimizer.state_dict()))
            state = dict(**identity, token=token, step=step, schedule=schedule_hash,
                         train_seconds=elapsed+time.perf_counter()-start, files={path.name: f.sha256(path)})
            f.atomic_json(folder / "state.json", state)
            if previous.exists() and previous != path:
                previous.unlink()
            previous = path
            print(f"[{task}/{method}] {step}/{args.neural_steps} updates", flush=True)
    abc.train.atomic_csv(folder / "source_usage.csv", usage)
    model.eval()
    return model, dict(method=method, train_task=task, objective=FIT_PROTOCOL["objectives"][task],
                       train_seconds=state["train_seconds"], updates=state["step"], width=args.width,
                       checkpoint=previous.relative_to(ctx.output_dir).as_posix(), sha256=state["files"][previous.name],
                       parameters=sum(p.numel() for p in model.parameters()), source_vehicles=len(usage),
                       window_presentations=len(schedule) * args.neural_batch_size,
                       target_presentations=target_count, schedule_sha256=schedule_hash)


def metric_value(row, task):
    metric = "ndcg" if task == "C" else "normalized_mae"
    value = row.get(metric + "_vehicle_macro")
    rt.require(value is not None and math.isfinite(value) and value >= 0
               and (task != "C" or value <= 1) and row["vehicles_scored"] > 0,
               f"No valid {metric} score for {task}/{row['method']}")
    return value


def accuracy_matrix(scores):
    overall = {(row["task"], row["method"]): row for row in scores
               if row["field"] == abc.OVERALL and row["method"] in full_models.METHODS}
    expected = {(task, method) for task in full_models.TASKS for method in full_models.METHODS}
    rt.require(set(overall) == expected, f"Incomplete SERIES matrix: {sorted(expected - set(overall))}")
    matrix = []
    for method in full_models.METHODS:
        a, b_score, c = (overall[task, method] for task in full_models.TASKS)
        recall = c["recall_vehicle_macro"]
        rt.require(recall is not None and math.isfinite(recall) and 0 <= recall <= 1,
                   f"No valid Recall for C/{method}")
        matrix.append(dict(method=method, a_nmae=metric_value(a, "A"), b_nmae=metric_value(b_score, "B"),
                           c_ndcg=metric_value(c, "C"), c_recall=recall,
                           a_vehicles=a["vehicles_scored"], b_vehicles=b_score["vehicles_scored"],
                           c_vehicles=c["vehicles_scored"]))
    return matrix


def summary(out, stage, scope, *, matrix=None, error=None, options=None):
    lines = [f"{VERSION} | {scope}", f"Output: {out}"]
    if options:
        lines.append(f"Source fit per model/task: seed={options['seed']}, updates={options['neural_steps']}, "
                     f"batch={options['neural_batch_size']}, accumulation={options['neural_accumulation']}, "
                     f"width={options['width']}")
    if error is not None:
        lines.append(f"Failed at {stage}: {type(error).__name__}: {error}")
    else:
        lines.append("Complete: 6 architectures x 3 separately trained tasks")
        for row in matrix:
            lines.append(f"{row['method']:13} A nMAE {float(row['a_nmae']):.6f} (n={row['a_vehicles']})"
                         f" | B nMAE {float(row['b_nmae']):.6f} (n={row['b_vehicles']})"
                         f" | C NDCG {float(row['c_ndcg']):.6f}, Recall {float(row['c_recall']):.6f}"
                         f" (n={row['c_vehicles']})")
    message = "\n".join(lines)
    path = out / "run_summary.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(message + "\n", encoding="utf-8")
    temporary.replace(path)
    print(message, flush=True)


def run(args):
    ctx = rt.preflight(args)
    torch.set_num_threads(args.threads)
    interface = full_models.Interface(args.max_cells, args.max_probes, args.max_motors)
    options = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "resume"}
    config = rt.make_config(ctx, argparse.Namespace(steps=args.neural_steps), VERSION, code_modules(),
                            dict(options=options, libraries={"pypots": version("pypots")}, target_used=False,
                                 source_protocol="SUPERVISED", validation_scope=abc.SCOPE, methods=list(full_models.METHODS),
                                 fit_protocol=FIT_PROTOCOL,
                                 task_adapters=dict(A="frozen_point30_remove_right_aligned_patch",
                                                    B="direct_H300_or_masked_future_readout",
                                                    C="direct_low_voltage_relevance_from_L300")))
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        if rt.read_completed(out, PREFIX, digest, STATUS):
            print((out / "run_summary.txt").read_text(encoding="utf-8"), end="", flush=True)
            return
        stage = "source preparation"
        try:
            source = d.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings,
                                  ctx.qualified, ctx.train_settings["example_cache_mib"]*2**20)
            refs = series.references(ctx)
            scores, fits, evaluations, coverage_rows, field_rows = [], [], [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                for task in full_models.TASKS:
                    for method in full_models.METHODS:
                        folder = out / task / method
                        stage = f"source fit {task}/{method}"
                        model, record = fit(ctx, source, method, task, folder / "fit", args,
                                            b.canonical_hash([digest, task, method]), interface)
                        fits.append(record)
                        stage = f"validation {task}/{method}"
                        start = time.perf_counter()
                        token = b.canonical_hash([digest, task, method, record["sha256"]])
                        coverage, rows = abc.evaluate(ctx, conn, task, {}, {method: model}, [method], args,
                                                      refs[task], folder / "validation", token)
                        rows = [row for row in rows if row["method"] == method]
                        scores.extend(abc.m.summarize(rows))
                        field_rows.extend(rows)
                        coverage_rows.extend(dict(row, model=method) for row in coverage)
                        evaluations.append(dict(task=task, method=method, train_task=record["train_task"],
                                                model_sha256=record["sha256"],
                                                validation_wall_seconds_this_invocation=time.perf_counter()-start))
                        del model
            stage = "publish validation results"
            matrix = accuracy_matrix(scores)
            for name, rows in (("scores", scores), ("source_fit", fits),
                               ("evaluations", evaluations), ("per_vehicle_fields", field_rows),
                               ("validation_coverage", coverage_rows), ("table_abc_validation", matrix)):
                abc.train.atomic_csv(out / (name + ".csv"), rows)
            f.atomic_json(out / "frozen_models.json", dict(config_sha256=digest, checkpoints=fits,
                          evaluations=[{k: v for k, v in row.items() if k != "validation_wall_seconds_this_invocation"}
                                       for row in evaluations]))
            summary(out, stage, "validation", matrix=matrix, options=options)
            rt.write_completed(out, PREFIX, dict(status=STATUS, config=config, config_sha256=digest,
                                                 target_used=False, fitted_model_tasks=len(fits),
                                                 scored_model_tasks=len(evaluations)))
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            summary(out, stage, "validation", error=exc, options=options)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data-dir", "supervised-dir", "baseline-dir", "scaler-file", "input-validation-file", "output-dir"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--width", type=int, choices=(16, 32, 64), default=abc.models.WIDTH)
    for key, default in (("seed", 17), ("threads", 4), ("neural-steps", 2000), ("neural-batch-size", 4),
                         ("neural-accumulation", 4), ("eval-batch-size", 4),
                         ("max-cells", 324), ("max-probes", 64), ("max-motors", 4)):
        cli.add_argument("--" + key, type=abc.positive, default=default)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
