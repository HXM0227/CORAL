"""Train pair batch32."""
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

import train_width_comparison as pair

p, v, ev = pair.p, pair.v, pair.evaluation
BATCH = 32


def select_widths(inputs, task, anchor, rows, router):
    """Vectorized original descriptor, with a separate causal query boundary for every window."""
    clean = v.frozen_encoder.m.SystemReadout.permitted_channels(inputs)
    batch, times = clean.shape[:2]
    visible, slots = clean[..., 1], clean[..., 7]
    if task == "A":
        requested = (clean[..., 5].bool() & slots.bool()).any(dim=(2, 3))
        clock = torch.arange(times, device=clean.device)
        end = torch.where(requested, clock, times-1).amin(1)
        keep = (clock <= end[:, None])[:, :, None, None]
        visible, slots = visible * keep, slots * keep
    values = clean[..., 0].asinh()
    features = []
    for kind in range(5):
        member = (inputs["entity_type"] == kind)[:, None, :, None]
        weight = visible * member
        count = weight.sum((1,2,3))
        features.extend(((values*weight).sum((1,2,3))/count.clamp_min(1),
                         (values.abs()*weight).sum((1,2,3))/count.clamp_min(1),
                         count/(slots*member).sum((1,2,3)).clamp_min(1)))
    current = torch.stack(features, dim=-1).double().cpu()
    old, descriptor = anchor
    v.require(len(rows) == batch and all(r["vehicle_id"] == old["vehicle_id"] for r in rows), "Wrong vehicle history")
    ready = torch.tensor([int(old["input_end_ns"]) < int(r["span_start_ns"]) for r in rows])
    x = torch.cat((current, descriptor.cpu()[None]*ready[:, None], ready[:, None]), dim=1)
    scores = ((x-router["mean"])/router["scale"] * router["coef"]).sum(1)
    return (scores > router["threshold"]).to(inputs["x"].device), int(ready.sum())


def routed_output(model, inputs, base, wide, rules):
    task = model.task
    h, temporal, old = p.net.prepare(model, inputs, base)

    delta = temporal.new_empty((*h.statistics.shape[:-1], v.net.WIDTH))
    for width, take in ((4, ~wide), (12, wide)):
        indices = take.nonzero(as_tuple=True)[0]
        if indices.numel():
            sub = SimpleNamespace(statistics=h.statistics.index_select(0, indices), fields=h.fields.index_select(0, indices))
            delta.index_copy_(0, indices, rules(sub, width))
    valid = h.exists[..., None] & (h.fields >= 0)
    state = model.encoder.branch.norm(temporal + delta) * valid[:, None, :, :, None]
    offset = model.parent.head.offset if task == "C" else None
    return model.head(state, inputs, h.positions, old, offset)


@torch.inference_mode()
def forward_batch(bundles, rules, router, task, examples, rows, anchor, device):
    x, _, base = v.frozen_encoder.st.collate(examples)
    x, base = v.n.to_device(x, device), base.to(device)
    outputs, elapsed = {}, {}
    arms = pair.ARMS if int(p.digest(rows[0]["window_id"])[0],16) % 2 else reversed(pair.ARMS)
    for arm in arms:
        model = bundles[arm][task]
        p.sync(device)
        start = time.perf_counter()
        if arm == "fixed_width":
            result = model(x, base)
        else:
            wide, ready = select_widths(x,task,anchor,rows,router)
            result = routed_output(model,x,base,wide,rules)
        p.sync(device)
        elapsed[arm] = 1000*(time.perf_counter()-start)
        outputs[arm] = {k: val.cpu().numpy() for k,val in result.items()}
    return outputs, wide.cpu().tolist(), ready, elapsed


def vehicle(bundles, rules, router, ctx, car, task, windows, refs):
    fields = p.d.task_fields(car,task,ctx.qualified)
    pool = [(r,e) for r,e in windows if p.d.candidate(r,task)] if fields else []
    counters = {arm: defaultdict(v.b.new_counter) for arm in pair.ARMS}
    archives, batches = {}, []
    if pool:
        first, info = min(windows,key=lambda item:int(item[0]["input_end_ns"]))
        anchor = p.profile(ctx,first,info,task)
        archives[info["file"]] = info
    for start in range(0,len(pool),BATCH):
        chunk = pool[start:start+BATCH]
        examples, references = [], []
        for row, info in chunk:
            archives[info["file"]] = info
            ep, local = ctx.archives.bounded(row,info)
            ex = v.n.make_example(ep,local,ctx.scaler,ctx.settings,p.d.TASK_PHASE[task],ctx.qualified[car])
            ex["past_base"] = (torch.from_numpy(v.bc.hybrid.br.protocol_base(ep,local,ctx.scaler)[0])
                               if task == "B" else torch.zeros_like(ex["targets"]["b"]))
            examples.append(ex)
            baseline = ev.metrics.statistical_predictions(ep,local,ctx.scaler,task,ex)
            rank = None
            if task == "C" and p.d.real_count(ex):
                rank = v.f.ranking_target(ep,int(row["input_end_ns"]),300,ctx.scaler["fields"]["cell"]["resolution"],
                    ctx.settings["future_tolerance_seconds"],ctx.settings["min_future_fraction"],ctx.settings["min_cell_fraction"])
            references.append((baseline,rank))
        outputs, wide, ready, ms = forward_batch(bundles,rules,router,task,examples,[r for r,_ in chunk],anchor,ctx.device)
        batches.append(dict(vehicle_id=car,task=task,windows=len(chunk),wide=sum(wide),with_history=ready,
                            fixed_width_ms=ms["fixed_width"],adaptive_width_ms=ms["adaptive_width"]))
        for i, ((row,_),ex,(baseline,rank)) in enumerate(zip(chunk,examples,references)):
            size = ex["inputs"]["x"].shape[1]
            block = int(row["time_block"])
            for arm in pair.ARMS:
                pred = outputs[arm][task.lower()][i]
                pred = pred[:, :size] if task == "A" else pred[:size]
                v.require(np.isfinite(pred).all(), "Nonfinite prediction "+row["window_id"])
                if task == "C":
                    ready_cells = outputs[arm]["prior_available"][i,ex["layout"]["cell"]]
                    v.require(np.array_equal(ready_cells,np.isfinite(baseline["history_relative_bias"])),"C prior mismatch")
                    ev.metrics.add_ranking(counters[arm],ex,pred,baseline,rank,block)
                else:
                    ev.metrics.add_regression(counters[arm],ex,pred,baseline,fields,ctx.scaler,block)
    scores = []
    for arm in pair.ARMS:
        coverage, records = ev.metrics.finalize(counters[arm],car,task,ctx.registered,ctx.scaler)
        v.frozen_encoder.transfer.check_reference(coverage,records,*refs)
        scores.extend(dict(r,arm=arm) for r in records if r["method"]=="neural" and r["scope"]==v.comparison.SCOPE)
    return dict(scores=scores,batches=batches,archives=list(archives.values()),cost=dict(vehicle_id=car,task=task))


def evaluate(ctx,bundles,rules,routers,records,cfg,out):
    folder = out/"validation"
    folder.mkdir(exist_ok=True)
    cars = set(ctx.pilot["validation_vehicles"])
    refs = defaultdict(list)
    for task in v.TASKS:
        for name in ("coverage","per_vehicle"):
            for row in records[task][name]:
                refs[task,name,row["vehicle_id"]].append(row)
    scores, batches = [], []
    token = v.b.canonical_hash(cfg)
    with closing(sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for i, car in enumerate(sorted(cars),1):
            v.require(ctx.roles[car]=="validation","Invalid development role")
            windows = list(p.d.window_rows(db,car))
            for task in v.TASKS:
                ref = tuple(refs[task,k,car] for k in ("coverage","per_vehicle"))
                result = ev.vehicle_record(folder,token,car,task,ctx,lambda: vehicle(
                    bundles,rules,routers["history"],ctx,car,task,windows,ref))
                scores.extend(result["scores"])
                batches.extend(result["batches"])
            print(f"[validation batch32] {i}/{len(cars)} {car}",flush=True)
    v.train.atomic_csv(out/"scored_fields.csv",scores)
    v.train.atomic_csv(out/"batch_timings.csv",batches)
    rows = v.r.read_csv(out/"scored_fields.csv")
    fields, vehicles = [], []
    for task in v.TASKS:
        tables = [v.table([r for r in rows if r["arm"]==arm],cars,task,"neural") for arm in ("adaptive_width","fixed_width")]
        fs, vs = v.pair(*tables,"adaptive_width_vs_fixed_width")
        fields.extend(fs)
        vehicles.extend(vs)
    v.train.atomic_csv(out/"comparison_fields.csv",fields)
    v.train.atomic_csv(out/"comparison_per_vehicle.csv",vehicles)
    summary = v.bc.base.results.intervals(vehicles)
    for row in summary:
        timings = [b for b in batches if b["task"]==row["task"]]
        full = [b for b in timings if b["windows"]==BATCH]
        row.update(fixed_width=row["right_macro"],adaptive_width=row["left_macro"],batches=len(timings),full_batches=len(full),
                   windows=sum(b["windows"] for b in timings),wide=sum(b["wide"] for b in timings))
        for arm in pair.ARMS:
            latencies = [b[arm+"_ms"] for b in full]
            row[arm+"_batch32_p50_ms"] = float(np.median(latencies)) if full else None
            row[arm+"_batch32_p95_ms"] = float(np.percentile(latencies,95)) if full else None
            row[arm+"_windows_per_second"] = row["windows"]*1000/sum(b[arm+"_ms"] for b in timings)
    v.require({(r["task"],r["metric"]) for r in summary}==set(v.comparison.FROZEN_ENCODER_SCORES),"Incomplete paired results")
    v.train.atomic_csv(out/"comparison_summary.csv",summary)
    cols = "task metric vehicles_scored fixed_width adaptive_width benefit vehicle_interval_lower vehicle_interval_upper fixed_width_batch32_p50_ms adaptive_width_batch32_p50_ms fixed_width_windows_per_second adaptive_width_windows_per_second".split()
    lines = [f"Full source | train 32 | inference 32 | {cfg['settings']['steps']} updates per arm"," ".join(cols)]
    lines += [" ".join(str(r[k]) for k in cols) for r in summary]
    (out/"summary_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


def run(args):
    root, out = args.run_dir.resolve(), args.output_dir.resolve()
    v.require(out != root and root not in out.parents and out not in root.parents, "Output overlaps trained fixed_width")
    v.require(min(args.min_steps, args.checkpoint_every) > 0, "Invalid training budget")
    fitted = v.control.completed_input(root, v.PREFIX, v.STATUS)
    old = fitted["config"]
    v.control.check_code(old)
    prep = SimpleNamespace(frozen_encoder_dir=Path(old["frozen_encoder"]["directory"]), scaler_file=Path(old["scaler_file"]),
        input_validation_file=Path(old["input_validation_file"]), comparison_dir=None, output_dir=out, device=old["device"],
        source_vehicles=0, validation_vehicles=0, seed=17, steps=args.min_steps, learning_rate=.0003,
        checkpoint_every=args.checkpoint_every, full_only=True)
    ctx, cfg, records, _ = v.prepare(prep)
    v.require(cfg["frozen_encoder"] == old["frozen_encoder"] and all(cfg[k] == old[k] for k in v.control.BINDINGS)
              and ctx.pilot["all_source_vehicles_selected"] and cfg["full_development_validation"], "Full cohort lineage changed")
    data = v.pilot.PilotSourceData(ctx)
    steps = max(args.min_steps, pair.coverage_steps(data.pools, BATCH))
    cfg["settings"].update(steps=steps, batch_size=BATCH, accumulation=1, seed=17, learning_rate=.0003,
                           weight_decay=cfg["weight_decay"], warmup_fraction=cfg["warmup_fraction"], checkpoint_every=args.checkpoint_every)
    cfg.update(version="CORAL-full-source-fixed_width-pair-b32-1", inference_batch_size=BATCH, encoder_versions={"fixed_width":"fixed_width","adaptive_width":"decay_gating"},
        encoder_version="paired", parent_encoder_version="fixed_width", parent_dir=str(root), parent_export=fitted["exports"]["full"],
        parent_report_sha256=v.f.sha256(root/(v.PREFIX+"_run_report.json")), variants=list(pair.ARMS), primary_variant="adaptive_width",
        trainable="independent_fixed_width_branch_and_ABC_residual_heads", widths_by_arm={"fixed_width":[12],"adaptive_width":[4,8,12]},
        min_steps=args.min_steps, router_fit_role="source_all_task_windows")
    for module in (p, p.net, ev, pair, sys.modules[__name__]):
        path = Path(module.__file__)
        cfg["code_sha256"][path.name] = v.f.sha256(path)
    token = v.b.canonical_hash(cfg)
    with v.rt.run_directory(ctx, args, cfg, pair.PREFIX) as out:
        try:
            if not v.rt.read_completed(out, pair.PREFIX, token, pair.STATUS):
                print(f"[full source] {len(ctx.pilot['source_vehicles'])} vehicles, {steps} updates per arm", flush=True)
                origin = v.load_bundle(root, str(ctx.device))
                parts, bundles, rules = pair.initialize(origin)
                pair.fit(parts, rules, origin, data, ctx, cfg, out)
                exports = {}
                for arm in pair.ARMS:
                    folder = out/arm
                    folder.mkdir(exist_ok=True)
                    identity = dict(variant=arm, encoder_version=cfg["encoder_versions"][arm], parent_encoder_version="fixed_width",
                                    parent=cfg["parent_export"], config_sha256=token)
                    enc_sha = v.export_module(parts[arm].branch, folder/"encoder.pt", identity)
                    heads_sha = v.export_module(parts[arm].heads, folder/"heads.pt", dict(identity, encoder_sha256=enc_sha))
                    exports[arm] = dict(encoder_sha256=enc_sha, heads_sha256=heads_sha)
                for part in parts.values():
                    part.requires_grad_(False).eval()
                routers = pair.calibrate(bundles, rules, data, ctx, out, token)
                exports["adaptive_width"]["routers_sha256"] = v.f.sha256(out/"routers.pt")
                summary = evaluate(ctx, bundles, rules, routers, records, cfg, out)
                v.rt.write_completed(out, pair.PREFIX, dict(status=pair.STATUS, config=cfg, config_sha256=token, exports=exports,
                    comparisons=summary, target_used=False, updates_per_arm=steps, updates_per_residual_head=steps))
            print((out/"summary_report.txt").read_text(encoding="utf-8"))
        except (Exception, KeyboardInterrupt) as exc:
            v.rt.fail(out, pair.PREFIX, exc)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed fixed_width pilot training directory containing full")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-steps", type=int, default=16000)
    parser.add_argument("--checkpoint-every", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
