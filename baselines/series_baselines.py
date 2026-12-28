"""Series baselines."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import sqlite3
import time

import torch
import compare_abc as abc
import training_checks as probe
import series_models as models

rt, b, f, d, n = abc.rt, abc.b, abc.f, abc.d, abc.n
PREFIX, STATUS = "series", "complete_series_validation"
REQUIRED = models.IMPUTERS + models.FORECASTERS
OPTIONAL = "chronos_bolt"


def references(ctx):
    grid = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for i, table in enumerate(("coverage", "per_vehicle")):
        for row in abc.r.read_csv(ctx.supervised_dir / ("validation_" + table + ".csv")):
            if row["architecture"] == "hierarchical" and row["checkpoint_selection"] == "fixed_final":
                grid[row["task"]][row["vehicle_id"]][i].append(row)
    return grid


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit(ctx, source, method, task, folder, args, token, interface):
    folder.mkdir(parents=True, exist_ok=True)
    schedule, usage, _ = abc.fitting.source_schedule(ctx, source, task, args)
    schedule_hash = b.canonical_hash(schedule)
    steps = len(source.example(schedule[0][0], task)["inputs"]["elapsed_seconds"])
    torch.manual_seed(args.seed)
    model = models.SeriesModel(method, steps, interface, args.width).to(ctx.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.0001)
    state = abc.fitting.cached_state(folder, "state.json", token)
    elapsed, done = 0., 0
    if state:
        done, elapsed = state["step"], state["train_seconds"]
        path = folder / f"step_{done}.pt"
        rt.require(set(state["files"]) == {path.name} and state["schedule"] == schedule_hash,
                   "Changed training checkpoint or schedule")
        saved = torch.load(path, map_location=ctx.device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    synchronize(ctx.device)
    start = time.perf_counter()
    previous = folder / f"step_{done}.pt"
    for idx in range(done, args.neural_steps):
        if state and state.get("budget_reached"):
            break
        optimizer.zero_grad(set_to_none=True)
        first = idx * args.neural_accumulation
        for batch in schedule[first:first+args.neural_accumulation]:
            examples = [source.example(i, task) for i in batch]
            inputs, labels = n.collate_examples(examples)
            pred = model(n.to_device(inputs, ctx.device))
            loss = abc.models.supervised_loss(pred, n.to_device(labels, ctx.device), task)
            rt.require(bool(torch.isfinite(loss)), "Nonfinite source loss")
            (loss / args.neural_accumulation).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step = idx+1
        spent = elapsed + time.perf_counter()-start
        if step % 25 == 0 or step == args.neural_steps or spent >= args.fit_seconds:
            synchronize(ctx.device)
            path = folder / f"step_{step}.pt"
            probe.atomic_torch(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict()))
            state = dict(token=token, step=step, schedule=schedule_hash, train_seconds=elapsed+time.perf_counter()-start,
                         files={path.name: f.sha256(path)}, budget_reached=spent >= args.fit_seconds)
            f.atomic_json(folder / "state.json", state)
            if previous.exists() and previous != path:
                previous.unlink()
            previous = path
            print(f"[{method}] {step}/{args.neural_steps} updates", flush=True)
    used_batches = state["step"] * args.neural_accumulation
    if used_batches < len(usage):
        raise RuntimeError(f"{method}: budget ended before all eligible source vehicles were visited "
                           f"({used_batches} batches, {len(usage)} vehicles); fit is incomplete")
    seen = defaultdict(set)
    counts = defaultdict(int)
    actual_targets = 0
    for group in schedule[:used_batches]:
        for index in group:
            row = source.records[index]
            car = row["window"]["vehicle_id"]
            seen[car].add(index)
            counts[car] += 1
            actual_targets += row["real_targets"][task]
    abc.train.atomic_csv(folder / "source_usage.csv", [
        dict(row, presented_windows=counts[row["vehicle_id"]], unique_presented_windows=len(seen[row["vehicle_id"]]))
        for row in usage])
    model.eval()
    return model, dict(method=method, train_task=task, train_seconds=state["train_seconds"], updates=state["step"],
                       checkpoint=previous.relative_to(ctx.output_dir).as_posix(), sha256=state["files"][previous.name],
                       parameters=sum(p.numel() for p in model.parameters()), source_vehicles=len(usage),
                       target_presentations=actual_targets, schedule_sha256=schedule_hash,
                       budget_reached=state.get("budget_reached", False))


def run(args):
    methods = [m for m in (*REQUIRED, OPTIONAL) if m in args.models]
    if OPTIONAL in methods:
        rt.require(args.bolt_source, "--bolt-source must identify the pretrained checkpoint and corpus/model card")
        rt.require(args.bolt_dir and args.bolt_dir.is_dir(), "--bolt-dir must point to local Chronos-Bolt weights")
        weights = {p.relative_to(args.bolt_dir).as_posix(): f.sha256(p) for p in sorted(args.bolt_dir.rglob("*"))
                   if p.is_file() and ".cache" not in p.parts}
        rt.require("config.json" in weights and any(k.endswith(".safetensors") for k in weights),
                   "Missing local Bolt config or safetensors")
    else:
        weights = {}
    ctx = rt.preflight(args)
    torch.set_num_threads(args.threads)
    interface = models.Interface(args.max_cells, args.max_probes, args.max_motors)
    deps = {"pypots": version("pypots")} if set(methods).intersection(models.IMPUTERS) else {}
    if weights:
        deps.update({k: version(k) for k in ("chronos-forecasting", "transformers")})
    options = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "resume"}
    config = rt.make_config(ctx, argparse.Namespace(steps=args.neural_steps), "CORAL-series-baselines",
                            (sys.modules[__name__], models, abc, abc.fitting, abc.models, abc.evaluator, abc.r,
                             rt, b, d, n, f, probe, abc.m, abc.train, abc.train_support_encoder),
                            dict(options=options, libraries=deps, external_weights=weights, source_protocol="SUPERVISED",
                                 validation_scope=abc.SCOPE, target_used=False,
                                 external_pretraining=(dict(model_family="Chronos-Bolt", adaptation="none",
                                                       provenance=args.bolt_source) if weights else {}),
                                 c_rule="negative_B_cell_voltage_at_H300", selection="minimum validation nMAE; tie uses first registered trial"))
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        if rt.read_completed(out, PREFIX, digest, STATUS):
            return
        try:
            source = d.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                                  ctx.train_settings["example_cache_mib"]*2**20)
            refs = references(ctx)
            scores, fits, evaluations, coverage_rows, field_rows = [], [], [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro"
            trials = []
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                def evaluate(model, record, query, name, folder):
                    token = b.canonical_hash([digest, record["sha256"], name, query])
                    start = time.perf_counter()
                    coverage, rows = abc.evaluate(ctx, conn, query, {}, {name: model}, [name], args,
                                                  refs[query], folder, token)
                    rows = [row for row in rows if row["method"] == name]
                    summary = abc.m.summarize(rows)
                    overall = next((row for row in summary if row["field"] == abc.OVERALL), None)
                    rt.require(overall is not None, "No qualified validation score for "+name)
                    timing = dict(task=query, method=name, model_sha256=record["sha256"],
                                  validation_wall_seconds_this_invocation=time.perf_counter()-start)
                    return summary, [dict(row, model=name) for row in coverage], rows, timing

                def publish(result):
                    summary, coverage, rows, timing = result
                    scores.extend(summary)
                    coverage_rows.extend(coverage)
                    field_rows.extend(rows)
                    evaluations.append(timing)

                for method in methods:
                    task = "A" if method in models.IMPUTERS else "B"
                    grid = [(args.width, args.learning_rate)]
                    if args.tune and method != OPTIONAL:
                        grid = [(w, lr) for w in (16, 32, 64) for lr in (.001, .0003)]
                        if method == "dlinear":  # no width parameter in DLinear
                            grid = [(args.width, .001), (args.width, .0003)]
                    best_score, best = float("inf"), None
                    for trial, (width, lr) in enumerate(grid, 1):
                        folder = out / method / f"trial_{trial}"
                        trial_args = argparse.Namespace(**vars(args))
                        trial_args.width, trial_args.learning_rate = width, lr
                        trial_args.fit_seconds = args.fit_seconds / len(grid)
                        if method == OPTIONAL:
                            model = models.BoltForecast(args.bolt_dir, ctx.device, interface).eval()
                            record = dict(method=method, train_task="external_zero_shot", updates=0, train_seconds=0.,
                                          checkpoint=str(args.bolt_dir.resolve()), sha256=b.canonical_hash(weights),
                                          parameters=sum(p.numel() for p in model.pipeline.model.parameters()),
                                          source_vehicles=0, target_presentations=0, schedule_sha256="")
                        else:
                            model, record = fit(ctx, source, method, task, folder / "fit", trial_args,
                                                b.canonical_hash([digest, method, trial]), interface)
                        result = evaluate(model, record, task, method, folder / task / "validation")
                        overall = next(row for row in result[0] if row["field"] == abc.OVERALL)
                        score = overall["normalized_mae_vehicle_macro"]
                        rt.require(score is not None and 0 <= score < float("inf"), "Invalid validation nMAE")
                        trials.append(dict(record, trial=trial, width=width, learning_rate=lr,
                                           validation_nmae=score, fit_limit_seconds=trial_args.fit_seconds,
                                           **{"validation_wall_seconds_this_invocation":
                                              result[3]["validation_wall_seconds_this_invocation"]}))
                        if score < best_score:
                            best_score, best = score, (model, dict(record, trial=trial, width=width,
                                                       learning_rate=lr), folder, result)
                    model, record, folder, result = best
                    fits.append(record)
                    publish(result)
                    if method in ("patchtst", "itransformer"):
                        publish(evaluate(models.RankVoltage(model).eval(), record, "C", method+"_voltage_rank",
                                         folder / "C" / "validation"))
                    del best, model
            for name, rows in (("trials", trials), ("scores", scores), ("source_fit", fits), ("evaluations", evaluations),
                               ("per_vehicle_fields", field_rows), ("validation_coverage", coverage_rows)):
                abc.train.atomic_csv(out / (name+".csv"), rows)
            f.atomic_json(out / "frozen_models.json", dict(config_sha256=digest, checkpoints=fits,
                          evaluations=[{k:v for k,v in row.items() if k != "validation_wall_seconds_this_invocation"}
                                       for row in evaluations]))
            rt.write_completed(out, PREFIX, dict(status=STATUS, config=config, config_sha256=digest,
                                                 target_used=False, scored_model_tasks=len(evaluations)))
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data-dir", "supervised-dir", "baseline-dir", "scaler-file", "input-validation-file", "output-dir"):
        cli.add_argument("--"+key, required=True, type=Path)
    cli.add_argument("--models", nargs="+", choices=(*REQUIRED, OPTIONAL), default=list(REQUIRED))
    cli.add_argument("--bolt-dir", type=Path)
    cli.add_argument("--bolt-source", help="Checkpoint origin and external pretraining corpus/model card")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--tune", action="store_true", help="Validation grid (up to six configurations, shared fit budget)")
    cli.add_argument("--width", type=int, choices=(16, 32, 64), default=32)
    cli.add_argument("--learning-rate", type=float, choices=(.001, .0003), default=.001)
    for key, default in (("seed", 17), ("threads", 4), ("neural-steps", 400), ("neural-batch-size", 4),
                         ("neural-accumulation", 1), ("eval-batch-size", 4), ("fit-seconds", 2400),
                         ("max-cells", 200), ("max-probes", 64), ("max-motors", 4)):
        cli.add_argument("--"+key, type=abc.positive, default=default)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
