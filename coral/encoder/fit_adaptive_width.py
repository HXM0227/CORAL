"""Fit adaptive width."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import math
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import torch

import adaptive_width_encoder as net
import fit_fixed_width as v

PREFIX, STATUS = "adaptive_width", "complete_adaptive_width_mechanism_pilot"
d = v.comparison.d
require = v.require


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def tensors(example, device):
    inputs, targets, base = v.frozen_encoder.st.collate([example])
    return v.n.to_device(inputs, device), v.n.to_device(targets, device), base.to(device)


def endpoints(output, targets, task):
    key = task.lower()
    require(bool(torch.isfinite(output[key]).all()), "Nonfinite prediction")
    if task != "C":
        return dict(nMAE=float(v.pilot.field_error(output[key], targets[key], targets, key)))
    mask = targets["c_mask"][0]
    y = targets["c"][0, mask].cpu().numpy()
    scores = output["c"][0, mask].cpu().numpy()
    relevant = (y > 0) & (y >= np.percentile(y, 90))
    ndcg, recall = v.b.tie_aware_ranking(scores, y, np.ones(len(y), bool), relevant, math.ceil(.1 * len(y)))
    return dict(NDCG=ndcg, Recall=recall)


def gain(narrow, wide):
    return narrow["nMAE"] - wide["nMAE"] if "nMAE" in narrow else wide["NDCG"] - narrow["NDCG"]


def fit(bundle, rules, data, ctx, args, out, token):
    schedule = v.pilot.SourceSchedule(data, ctx.roles, args.seed)
    opt = torch.optim.AdamW(rules.parameters(), lr=.0003, weight_decay=.0001)
    logs = []
    marker = out / "fit_state.json"
    if marker.exists():
        saved = v.b.read_json(marker)
        v.rt.check_files(out, {saved["file"]: saved["sha256"]})
        state = torch.load(out / saved["file"], map_location=ctx.device, weights_only=True)
        require(state["token"] == token, "Width checkpoint lineage changed")
        logs = state["logs"]
        rules.load_state_dict(state["rules"])
        opt.load_state_dict(state["optimizer"])
    for step in range(len(logs), args.steps):
        opt.zero_grad(set_to_none=True)
        log = dict(step=step + 1)
        for task, model in bundle.items():
            idx, = schedule.indices(task, step, 1)
            example = data.example(idx, task)
            inputs, targets, base = tensors(example, ctx.device)
            shared = net.prepare(model, inputs, base)
            with torch.no_grad():
                old = model(inputs, base)
            log[task + "_window"] = example["audit"]["window_id"]
            for width in net.WIDTHS:
                output = net.predict(model, inputs, shared, rules, width)
                if step == 0 and width == net.WIDTHS[-1]:
                    for key in old:
                        torch.testing.assert_close(output[key], old[key], rtol=1e-5, atol=1e-6)
                loss = v.fit_loss(output, old, targets, task)
                require(bool(torch.isfinite(loss)), "Nonfinite source loss")
                (loss / (len(net.WIDTHS) * len(bundle))).backward()
                log[f"{task}_{width}"] = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(rules.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        logs.append(log)
        if (step + 1) % 32 == 0 or step + 1 == args.steps:
            path = out / f"fit_{step+1}.pt"
            v.probe.atomic_torch(path, dict(token=token, logs=logs, rules=rules.state_dict(), optimizer=opt.state_dict()))
            v.f.atomic_json(marker, dict(file=path.name, sha256=v.f.sha256(path)))
            print("[source ABC]", step+1, "/", args.steps, flush=True)
    v.train.atomic_csv(out / "training_log.csv", logs)


def profile(ctx, row, episode, task):
    # This path never builds a target. Use exactly the parent's masking protocol.
    ep, local = ctx.archives.bounded(row, episode)
    masked = task == "A"
    seed = int(digest(row["window_id"])[:8], 16)
    allowed, _ = v.f.make_input(ep, int(local["input_index_start"]), int(local["input_index_end"]), ctx.scaler,
        scenario="point" if masked else "none", seed=seed, fraction=.3, block_seconds=60,
        pack_voltage_policy="remove" if masked else "keep")
    inputs, _, _ = v.n.encode_inputs(allowed)
    feat = net.descriptor({k: x.unsqueeze(0) for k, x in inputs.items()}, inputs["x"].shape[0]-1)
    return row, feat


@torch.no_grad()
def calibrate(bundle, rules, data, ctx, args):
    audit, current, combined, gains, weights = [], [], [], [], []
    for task, model in bundle.items():
        task_gains = []
        for car, indices in sorted(data.pools[task].items()):
            first = min(indices, key=lambda i: int(data.records[i]["window"]["input_end_ns"]))
            record = data.records[first]
            # Source manifest rows have cache-relative indices; load the authenticated cache.
            example = data.example(first, task)
            anchor_inputs = {k: x.unsqueeze(0) for k, x in example["inputs"].items()}
            anchor = record["window"], net.descriptor(anchor_inputs, example["inputs"]["x"].shape[0]-1)
            for i in sorted(indices, key=lambda i: digest(data.records[i]["window"]["window_id"]))[:args.windows]:
                row = data.records[i]["window"]
                inputs, targets, base = tensors(data.example(i, task), ctx.device)
                x, z, available = net.routing_features(inputs, task, anchor, row)
                shared = net.prepare(model, inputs, base)
                metrics = [endpoints(net.predict(model, inputs, shared, rules, w), targets, task) for w in (4, 12)]
                g = gain(*metrics)
                current.append(x.cpu())
                combined.append(z.cpu())
                task_gains.append(g)
                audit.append(dict(task=task, vehicle_id=car, window_id=row["window_id"], gain=g,
                                  history_available=available, anchor=anchor[0]["window_id"]))
        # Each task contributes equal total weight. Convert unlike endpoint units
        # to source-only standard deviations before fitting one common ABC router.
        scale = max(float(np.std(task_gains)), 1e-8)
        center = float(np.mean(task_gains))
        gains.extend((g - center) / scale for g in task_gains)
        weights.extend([1. / len(task_gains)] * len(task_gains))
    routers = dict(current=net.fit_router(current, gains, weights), history=net.fit_router(combined, gains, weights))
    return routers, audit


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def score_window(model, rules, routers, args, example, row, anchor, device):
    task = model.task
    inputs, targets, base = tensors(example, device)
    encoder = net.SharedWidthEncoder(model.encoder, rules, routers)
    metrics = {}
    shared = net.prepare(model, inputs, base)
    for width in net.WIDTHS:
        metrics[width] = endpoints(net.predict(model, inputs, shared, rules, width), targets, task)
    costs = shared[0].statistics.numel() // v.net.enc.FEATURE_WIDTH * (v.net.enc.FEATURE_WIDTH + 3 * v.net.WIDTH)
    wid = row["window_id"]
    result = dict(task=task, vehicle_id=row["vehicle_id"], window_id=wid, anchor=anchor[0]["window_id"],
                  slot_MACs=costs, real_elements=int(targets[task.lower()+"_mask"].sum()))
    order = sorted(("parent", "fixed8", "history", "current", "random"), key=lambda arm: digest(wid+arm))
    for arm in order:
        sync(device)
        begin = time.perf_counter()
        if arm == "parent":
            output = model(inputs, base)
            width = 12
        else:
            if arm == "fixed8":
                width = 8
            elif arm == "random":
                width = 4 if int(digest(str(args.seed)+wid), 16) % 2 == 0 else 12
            else:
                width, score, available = encoder.decide(inputs, task, anchor, row, arm)
                result[arm+"_score"] = score
                if arm == "history":
                    result["history_available"] = available
            output = encoder(model, inputs, base, width)
        sync(device)
        result[arm+"_ms"] = 1000 * (time.perf_counter()-begin)
        result[arm+"_width"] = width
        for key, value in endpoints(output, targets, task).items():
            result[arm+"_"+key] = value
    for width, values in metrics.items():
        for key, value in values.items():
            result[f"w{width}_{key}"] = value
    result["gain"] = gain(metrics[4], metrics[12])
    return result


@torch.no_grad()
def evaluate(bundle, rules, routers, ctx, args):
    rows, coverage = [], []
    with closing(sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for car in ctx.pilot["validation_vehicles"]:
            windows = list(d.window_rows(db, car))
            for task, model in bundle.items():
                pool = [(r,e) for r,e in windows if d.candidate(r, task)] if d.task_fields(car, task, ctx.qualified) else []
                selected = sorted(pool, key=lambda pair: digest(pair[0]["window_id"]))[:args.windows]
                used = 0
                if selected:
                    first = min(windows, key=lambda pair: int(pair[0]["input_end_ns"]))
                    anchor = profile(ctx, *first, task)
                for row, episode in selected:
                    ep, local = ctx.archives.bounded(row, episode)
                    ex = v.n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], ctx.qualified[car])
                    if not ex["targets"][task.lower()+"_mask"].any():
                        continue
                    ex["past_base"] = (torch.from_numpy(v.bc.hybrid.br.protocol_base(ep, local, ctx.scaler)[0])
                                       if task == "B" else torch.zeros_like(ex["targets"]["b"]))
                    rows.append(score_window(model, rules, routers, args, ex, row, anchor, ctx.device))
                    used += 1
                coverage.append(dict(task=task, vehicle_id=car, candidate=len(pool), sampled=len(selected), scored=used))
            print("[validation]", car, flush=True)
    return rows, coverage


def summarize(rows, seed):
    # Replay head-to-head allocations at identical rule MACs in each cost stratum.
    # Ranking a whole development stratum is retrospective and never used by the online policy.
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["vehicle_id"], row["slot_MACs"]].append(row)
    policies = ("history", "current", "random", "oracle")
    for group in groups.values():
        count = len(group)//2
        for row in group:
            row["matched_stratum_windows"] = len(group)
            row["matched_stratum_wide"] = count
        for arm in policies:
            def priority(r):
                if arm == "random":
                    return digest(str(seed)+r["window_id"])
                return r["gain"] if arm == "oracle" else r[arm+"_score"]
            ordered = sorted(group, key=lambda r: (priority(r), digest(r["window_id"])), reverse=True)
            for i, r in enumerate(ordered):
                width = 12 if i < count else 4
                key = "matched_"+arm
                r[key+"_width"] = width
                for metric in (("NDCG","Recall") if r["task"] == "C" else ("nMAE",)):
                    r[key+"_"+metric] = r[f"w{width}_{metric}"]
    arms = ["parent","fixed8","w4","w12","random","current","history"] + ["matched_"+p for p in policies]
    vehicles, summary = [], []
    for task in v.TASKS:
        selected = [r for r in rows if r["task"] == task]
        require(selected, "No scored pilot windows for "+task)
        for metric in (("NDCG","Recall") if task == "C" else ("nMAE",)):
            for arm in arms:
                by_car = []
                reference = "matched_current" if arm.startswith("matched_") else "parent"
                for car in sorted({r["vehicle_id"] for r in selected}):
                    car_rows = [r for r in selected if r["vehicle_id"] == car]
                    avg = lambda key: float(np.mean([r[key] for r in car_rows]))
                    value, ref = avg(arm+"_"+metric), avg(reference+"_"+metric)
                    diff = value-ref if task == "C" else ref-value
                    rec = dict(task=task, metric=metric, arm=arm, vehicle_id=car, windows=len(car_rows),
                               value=value, reference=reference, benefit=diff)
                    vehicles.append(rec)
                    by_car.append(rec)
                diffs = np.array([r["benefit"] for r in by_car])
                draws = np.random.default_rng(seed).choice(diffs, (2000,len(diffs))).mean(1)
                latency = [r[arm+"_ms"] for r in selected if arm+"_ms" in r]
                widths = [int(arm[1:]) if arm in ("w4","w12") else r[arm+"_width"] for r in selected]
                summary.append(dict(task=task, metric=metric, arm=arm, vehicles=len(by_car), windows=len(selected),
                    value=float(np.mean([r["value"] for r in by_car])), reference=reference, benefit=float(diffs.mean()),
                    lower95=float(np.quantile(draws,.025)), upper95=float(np.quantile(draws,.975)),
                    rule_MACs=sum(w*r["slot_MACs"] for w,r in zip(widths,selected)), wide_windows=widths.count(12),
                    p50_ms=float(np.median(latency)) if latency else None,
                    p95_ms=float(np.percentile(latency,95)) if latency else None))
    return vehicles, summary


def run(args):
    root, out = args.run_dir.resolve(), args.output_dir.resolve()
    require(out != root and root not in out.parents and out not in root.parents, "Output overlaps parent")
    require(0 < args.source_vehicles <= 24 and 0 < args.validation_vehicles <= 12 and
            args.steps > 0 and args.windows > 1 and args.seed >= 0, "Invalid small-vehicle pilot budget")
    fitted = v.control.completed_input(root, v.PREFIX, v.STATUS)
    parent_cfg = fitted["config"]
    v.control.check_code(parent_cfg)
    prep = SimpleNamespace(frozen_encoder_dir=Path(parent_cfg["frozen_encoder"]["directory"]), scaler_file=Path(parent_cfg["scaler_file"]),
        input_validation_file=Path(parent_cfg["input_validation_file"]), comparison_dir=None, output_dir=out,
        device=parent_cfg["device"], source_vehicles=args.source_vehicles, validation_vehicles=args.validation_vehicles,
        seed=args.seed, steps=args.steps, learning_rate=.0003, checkpoint_every=32, full_only=True)
    ctx, binding, _, _ = v.prepare(prep)
    require(binding["frozen_encoder"] == parent_cfg["frozen_encoder"] and all(binding[k] == parent_cfg[k] for k in v.control.BINDINGS),
            "Parent data changed")
    config = v.rt.make_config(ctx, args, "adaptive_width-pilot-1", (sys.modules[__name__],net,v), dict(
        encoder_version="decay_gating", candidate_name="adaptive_width", parent_encoder_version="fixed_width", variant="vehicle_history",
        parent_dir=str(root), parent_export=fitted["exports"]["full"], parent_report_sha256=v.f.sha256(root/(v.PREFIX+"_run_report.json")),
        inventory=ctx.pilot, seed=args.seed, windows_per_task_vehicle=args.windows, actual_batch_size=1,
        actual_accumulation=1, optimizer_lr=.0003, widths=list(net.WIDTHS), training_roles=["source"],
        evaluation_roles=["validation"], target_used=False))
    config["settings"].update(batch_size=1, accumulation=1, seed=args.seed, learning_rate=.0003,
                              weight_decay=.0001, gradient_clip=1., warmup_fraction=0., checkpoint_every=32)
    config["code_sha256"].update(binding["code_sha256"])
    token = v.b.canonical_hash(config)
    with v.rt.run_directory(ctx, args, config, PREFIX) as out:
        done = v.rt.read_completed(out, PREFIX, token, STATUS)
        if done:
            print((out/"summary_report.txt").read_text(encoding="utf-8"))
            return
        bundle = v.load_bundle(root, str(ctx.device))
        rules = net.WidthRules(bundle["A"].encoder.branch)
        data = v.pilot.PilotSourceData(ctx)
        fit(bundle, rules, data, ctx, args, out, token)
        routers, audit = calibrate(bundle, rules, data, ctx, args)
        v.train.atomic_csv(out/"source_routing.csv", audit)
        v.probe.atomic_torch(out/"encoder.pt", dict(config_sha256=token, parent=config["parent_export"],
            encoder_version="decay_gating", parent_encoder_version="fixed_width", candidate_name="adaptive_width",
            rules=rules.state_dict(), routers=routers))
        rows, coverage = evaluate(bundle, rules, routers, ctx, args)
        v.train.atomic_csv(out/"coverage.csv", coverage)
        vehicles, summary = summarize(rows, args.seed)
        for name, records in (("windows",rows),("per_vehicle",vehicles),("summary",summary)):
            v.train.atomic_csv(out/(name+".csv"),records)
        lines = ["adaptive_width | small-vehicle development | fixed final", "task metric arm vehicles windows value benefit reference rule_MACs"]
        lines += [" ".join(str(r[k]) for k in lines[1].split()) for r in summary]
        (out/"summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
        v.rt.write_completed(out, PREFIX, dict(config=config, config_sha256=token, status=STATUS,
            comparisons=summary, pilot_only=True, automatic_promotion=False, target_used=False))
        print("\n".join(lines))


def load_bundle(directory, device="cpu"):
    root = Path(directory).resolve()
    report = v.control.completed_input(root, PREFIX, STATUS)
    cfg = report["config"]
    v.control.check_code(cfg)
    parent_dir = Path(cfg["parent_dir"])
    v.rt.check_files(parent_dir, {v.PREFIX+"_run_report.json": cfg["parent_report_sha256"]})
    bundle = v.load_bundle(parent_dir, device)
    saved = torch.load(root/"encoder.pt", map_location="cpu", weights_only=True)
    require(saved["config_sha256"] == report["config_sha256"] and saved["parent"] == cfg["parent_export"],
            "Width export lineage changed")
    rules = net.WidthRules(bundle["A"].encoder.branch)
    rules.load_state_dict(saved["rules"])
    encoder = net.SharedWidthEncoder(bundle["A"].encoder, rules, saved["routers"])
    return {task: net.RoutedTask(model, encoder).requires_grad_(False).eval() for task, model in bundle.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed fixed_width training directory with full variant")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--source-vehicles", type=int, default=12)
    parser.add_argument("--validation-vehicles", type=int, default=6)
    parser.add_argument("--windows", type=int, default=32, help="Maximum sampled windows per car and task for router fit and evaluation")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
