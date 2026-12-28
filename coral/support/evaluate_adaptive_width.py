"""Evaluate adaptive width."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import torch

import fit_adaptive_width as pilot

v = pilot.v
metrics = v.control.m
ARMS = ("fixed_width", "adaptive_width")
PREFIX, STATUS = "adaptive_width_full_eval", "complete_adaptive_width_full_development"


@torch.inference_mode()
def compare_window(model, example, anchor, row, device):
    inputs, _, base = v.frozen_encoder.st.collate([example])
    inputs, base = v.n.to_device(inputs, device), base.to(device)
    outputs, elapsed = {}, {}
    width, history_available = None, None
    # Balance the order while measuring each standalone deployed forward.
    order = ARMS if int(pilot.digest(row["window_id"])[0], 16) % 2 else reversed(ARMS)
    for arm in order:
        pilot.sync(device)
        start = time.perf_counter()
        if arm == "fixed_width":
            output = model.model(inputs, base)
        else:
            width, _, history_available = model.encoder.decide(inputs, model.model.task, anchor, row, "history")
            output = model.encoder(model.model, inputs, base, width)
        pilot.sync(device)
        elapsed[arm] = (time.perf_counter() - start) * 1000
        outputs[arm] = {key: value[0].cpu().numpy() for key, value in output.items()}
    return outputs, width, history_available, elapsed


def score_vehicle(model, ctx, car, task, windows, reference):
    counters = {arm: defaultdict(v.b.new_counter) for arm in ARMS}
    fields = pilot.d.task_fields(car, task, ctx.qualified)
    pool = [(row, episode) for row, episode in windows if pilot.d.candidate(row, task)] if fields else []
    archives = {}
    if pool:
        first, ep_info = min(windows, key=lambda pair: int(pair[0]["input_end_ns"]))
        anchor = pilot.profile(ctx, first, ep_info, task)
        archives[ep_info["file"]] = ep_info
    cost = dict(vehicle_id=car, task=task, windows=len(pool), narrow=0, wide=0, with_history=0,
                fixed_width_ms=0., adaptive_width_ms=0., fixed_width_rule_MACs=0, adaptive_width_rule_MACs=0)
    timings = {arm: [] for arm in ARMS}
    for row, episode in pool:
        archives[episode["file"]] = episode
        ep, local = ctx.archives.bounded(row, episode)
        ex = v.n.make_example(ep, local, ctx.scaler, ctx.settings, pilot.d.TASK_PHASE[task], ctx.qualified[car])
        ex["past_base"] = (torch.from_numpy(v.bc.hybrid.br.protocol_base(ep, local, ctx.scaler)[0])
                           if task == "B" else torch.zeros_like(ex["targets"]["b"]))
        out, width, available, elapsed = compare_window(model, ex, anchor, row, ctx.device)
        cost["wide" if width == 12 else "narrow"] += 1
        cost["with_history"] += int(available)
        single = {k: x.unsqueeze(0) for k, x in ex["inputs"].items()}
        queries = v.net.query_positions(single, task).numel()
        unit = queries * single["x"].shape[2] * v.n.CHANNELS * (v.net.enc.FEATURE_WIDTH + 3*v.net.WIDTH)
        cost["fixed_width_rule_MACs"] += 12*unit
        cost["adaptive_width_rule_MACs"] += width*unit
        baseline = metrics.statistical_predictions(ep, local, ctx.scaler, task, ex)
        block = int(row["time_block"])
        ranking = None
        if task == "C" and pilot.d.real_count(ex):
            ranking = v.f.ranking_target(ep, int(row["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"])
        for arm in ARMS:
            timings[arm].append(elapsed[arm])
            cost[arm+"_ms"] += elapsed[arm]
            pred = out[arm][task.lower()]
            v.require(np.isfinite(pred).all(), "Nonfinite prediction for "+arm+"/"+row["window_id"])
            if task == "C":
                ready = out[arm]["prior_available"][ex["layout"]["cell"]]
                v.require(np.array_equal(ready, np.isfinite(baseline["history_relative_bias"])), "C prior availability differs")
                metrics.add_ranking(counters[arm], ex, pred, baseline, ranking, block)
            else:
                metrics.add_regression(counters[arm], ex, pred, baseline, fields, ctx.scaler, block)
    scores = []
    for arm in ARMS:
        coverage, records = metrics.finalize(counters[arm], car, task, ctx.registered, ctx.scaler)
        v.frozen_encoder.transfer.check_reference(coverage, records, *reference)
        scores.extend(dict(r, arm=arm) for r in records if r["method"] == "neural" and r["scope"] == v.comparison.SCOPE)
    return dict(scores=scores, cost=cost, timings=timings, archives=list(archives.values()))


def vehicle_record(folder, token, car, task, ctx, compute):
    path = folder / (pilot.digest(car)+"_"+task+".json")
    marker = path.with_suffix(".state.json")
    if marker.exists():
        state = v.b.read_json(marker)
        v.require(state["token"] == token, "Vehicle checkpoint context changed")
        v.rt.check_files(folder, {path.name: state["sha256"]})
        result = v.b.read_json(path)
        v.require(result["cost"]["vehicle_id"] == car and result["cost"]["task"] == task, "Wrong vehicle checkpoint")
        for episode in result["archives"]:
            ctx.archives.verify(episode)
    else:
        result = compute()
        v.f.atomic_json(path, result)
        v.f.atomic_json(marker, dict(token=token, sha256=v.f.sha256(path)))
    return result


def summarize(out, records, costs, cars, seed, timings):
    v.train.atomic_csv(out/"scored_fields.csv", records)
    v.train.atomic_csv(out/"compute_by_vehicle.csv", costs)
    # Existing comparison helpers consume the serialized CSV empty-value convention.
    rows = v.r.read_csv(out/"scored_fields.csv")
    vehicles, fields = [], []
    for task in v.TASKS:
        tables = {arm: v.table([r for r in rows if r["arm"] == arm], cars, task, "neural") for arm in ARMS}
        fs, vs = v.pair(tables["adaptive_width"], tables["fixed_width"], "adaptive_width_vs_fixed_width")
        vehicles.extend(vs)
        fields.extend(fs)
    v.train.atomic_csv(out/"comparison_fields.csv", fields)
    v.train.atomic_csv(out/"comparison_per_vehicle.csv", vehicles)
    summary = []
    for r in v.bc.base.results.intervals(vehicles):
        cost = [x for x in costs if x["task"] == r["task"]]
        count = sum(x["windows"] for x in cost)
        latency = {}
        for arm in ARMS:
            times = timings[r["task"], arm]
            v.require(len(times) == count > 0, "Timing count differs from evaluated windows")
            latency[arm+"_p50_ms"], latency[arm+"_p95_ms"] = map(float, np.percentile(times, [50, 95]))
        summary.append(dict(task=r["task"], metric=r["metric"], vehicles=r["vehicles_scored"],
            fixed_width=r["right_macro"], adaptive_width=r["left_macro"], benefit=r["benefit"], lower95=r["vehicle_interval_lower"],
            upper95=r["vehicle_interval_upper"], better=r["better_vehicles"], worse=r["worse_vehicles"], tied=r["tied_vehicles"],
            training_seed=seed, forward_windows=count, **latency, wide=sum(x["wide"] for x in cost),
            narrow=sum(x["narrow"] for x in cost), with_history=sum(x["with_history"] for x in cost),
            **{arm+"_rule_MACs": sum(x[arm+"_rule_MACs"] for x in cost) for arm in ARMS},
            **{arm+"_mean_forward_ms": sum(x[arm+"_ms"] for x in cost)/count for arm in ARMS}))
    v.require({(r["task"],r["metric"]) for r in summary} == set(v.comparison.FROZEN_ENCODER_SCORES), "Incomplete ABC comparison")
    v.train.atomic_csv(out/"comparison_summary.csv", summary)
    cols = "task metric vehicles fixed_width adaptive_width benefit lower95 upper95 better worse tied".split()
    lines = ["Full development | adaptive_width vs fixed_width full | zero training updates", " ".join(cols)]
    lines += [" ".join(str(r[k]) for k in cols) for r in summary]
    (out/"summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def run(args):
    root, out = args.run_dir.resolve(), args.output_dir.resolve()
    fitted = v.control.completed_input(root, pilot.PREFIX, pilot.STATUS)
    cfg = fitted["config"]
    v.control.check_code(cfg)
    parent = Path(cfg["parent_dir"]).resolve()
    for path in (root, parent):
        v.require(out != path and out not in path.parents and path not in out.parents, "Output overlaps trained weights")
    v.rt.check_files(parent, {v.PREFIX+"_run_report.json": cfg["parent_report_sha256"]})
    old = v.b.read_json(parent/(v.PREFIX+"_run_report.json"))["config"]
    prep = SimpleNamespace(frozen_encoder_dir=Path(old["frozen_encoder"]["directory"]), scaler_file=Path(old["scaler_file"]),
        input_validation_file=Path(old["input_validation_file"]), comparison_dir=None, output_dir=out,
        device=cfg["device"], source_vehicles=cfg["inventory"]["requested_source_vehicles"], validation_vehicles=0,
        seed=cfg["seed"], steps=1, learning_rate=.0003, checkpoint_every=32, full_only=True)
    ctx, binding, records, _ = v.prepare(prep)
    v.require(binding["full_development_validation"] and binding["frozen_encoder"] == old["frozen_encoder"]
              and all(cfg[k] == binding[k] for k in v.control.BINDINGS), "Frozen data lineage changed")
    cars = sorted(car for car, role in ctx.roles.items() if role == "validation")
    v.require(set(cars) == set(ctx.pilot["validation_vehicles"]), "Validation inventory differs")
    config = dict(version="adaptive_width-full-direct-1", fitted_dir=str(root), fitted_report_sha256=v.f.sha256(root/(pilot.PREFIX+"_run_report.json")),
        encoder_sha256=fitted["files"]["encoder.pt"], parent_export=cfg["parent_export"], parent_dir=str(parent),
        parent_report_sha256=cfg["parent_report_sha256"], validation_vehicles=cars, evaluation_roles=["validation"],
        training_roles=[], new_optimizer_updates=0, target_used=False, seed=cfg["seed"], device=str(ctx.device),
        scope=v.comparison.SCOPE, batch_size=1, arms=list(ARMS), code_sha256={**cfg["code_sha256"], Path(__file__).name:v.f.sha256(Path(__file__))},
        **{k:binding[k] for k in (*v.control.BINDINGS,"python","torch","numpy","pandas","cuda_runtime","device_name","precision","deterministic_algorithms","tf32_matmul","tf32_cudnn")})
    token = v.b.canonical_hash(config)
    references = defaultdict(list)
    for task in v.TASKS:
        for table in ("coverage","per_vehicle"):
            for r in records[task][table]:
                references[task, table, r["vehicle_id"]].append(r)
    with v.rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            if not v.rt.read_completed(out, PREFIX, token, STATUS):
                bundle = pilot.load_bundle(root, str(ctx.device))
                folder = out/"vehicles"
                folder.mkdir(exist_ok=True)
                rows, costs, timings = [], [], defaultdict(list)
                with closing(sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
                    for i, car in enumerate(cars, 1):
                        windows = list(pilot.d.window_rows(db, car))
                        for task in v.TASKS:
                            ref = tuple(references[task,k,car] for k in ("coverage","per_vehicle"))
                            result = vehicle_record(folder, token, car, task, ctx,
                                lambda: score_vehicle(bundle[task],ctx,car,task,windows,ref))
                            rows.extend(result["scores"])
                            costs.append(result["cost"])
                            for arm in ARMS:
                                timings[task, arm].extend(result["timings"][arm])
                        print(f"[validation] {i}/{len(cars)} {car}", flush=True)
                summary = summarize(out, rows, costs, set(cars), cfg["seed"], timings)
                v.rt.write_completed(out, PREFIX, dict(status=STATUS, config=config, config_sha256=token,
                    full_development_validation=True, target_used=False, new_optimizer_updates=0, comparisons=summary))
            print((out/"summary_report.txt").read_text(encoding="utf-8"))
        except (Exception, KeyboardInterrupt) as exc:
            v.rt.fail(out, PREFIX, exc)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Completed adaptive_width pilot")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
