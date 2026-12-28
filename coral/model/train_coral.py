#!/usr/bin/env python3
"""Train the shared CORAL model with physics-aware task heads."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import math
from pathlib import Path
import random
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import coral_model as coral_net
import train_physics_controls as physics_training


v = physics_training.v
frozen_encoder, n, enc, require = physics_training.frozen_encoder, physics_training.n, physics_training.enc, physics_training.require
f, b, r, rt, train, control, bc, d = physics_training.f, physics_training.b, physics_training.r, physics_training.rt, physics_training.train, physics_training.control, physics_training.bc, physics_training.d
pair32 = physics_training.pair32
metrics_mod = physics_training.metrics_mod

VERSION = "CORAL-training"
PREFIX = "coral_forecast"
STATUS = "complete_coral_validation"
ARM = coral_net.VARIANT
TASKS = ("A", "B", "C")
TRAIN_TASKS = ("A", "B")
B_LOSS_WEIGHT = 1.5


def _fetch_ab_batches(schedule, data, step_ordinal, batch_size, pin):
    out = {}
    for task in TRAIN_TASKS:
        ids = schedule.indices(task, step_ordinal, batch_size)
        examples = [data.example(i, task) for i in ids]
        inputs, targets, _ = frozen_encoder.st.collate(examples)
        out[task] = (ids, physics_training._pin_dict(inputs, pin), physics_training._pin_dict(targets, pin))
    return out


@torch.no_grad()
def verify_step0_equivalence(parent_decay_gating, bundle, data, ctx, out):

    rows = []
    dev = ctx.device
    for task in TASKS:
        examples = bc.base.temporal.fixed_examples(data, task)
        for ex in examples:
            inputs, _, _ = frozen_encoder.st.collate([ex])
            inputs_d = n.to_device(inputs, dev)
            base_d = (coral_net.gpu_protocol_base(inputs_d, bundle["B"].encoder.additions.field_available)[0]
                      if task == "B" else None)
            expected = parent_decay_gating[task](inputs_d, base_d) if task == "B" else parent_decay_gating[task](inputs_d)
            actual = bundle[task](inputs_d, base=base_d) if task == "B" else bundle[task](inputs_d)
            max_diff = 0.0
            for key in expected:
                if actual[key].dtype == torch.bool:
                    require(torch.equal(actual[key], expected[key]), f"Step-0 bool mismatch on {task}/{key}")
                    diff = 0.0
                else:
                    diff = float((actual[key] - expected[key]).abs().max().item())
                max_diff = max(max_diff, diff)
            require(max_diff <= 1e-6, f"coral step-0 drift on {task}: {max_diff}")
            rows.append(dict(
                arm=ARM, task=task, vehicle_id=ex["audit"]["vehicle_id"],
                window_id=ex["audit"]["window_id"], max_abs_diff=max_diff,
            ))
    train.atomic_csv(out / "zero_equivalence.csv", rows)
    return rows


def fit_coral(parent_decay_gating, additions, data, ctx, cfg, out):

    token = b.canonical_hash(cfg)
    settings = cfg["settings"]
    steps, batch_size = settings["steps"], settings["batch_size"]
    b_weight = float(cfg["b_loss_weight"])
    dev = ctx.device
    pin = torch.device(dev).type == "cuda"
    schedule = physics_training.MultiVehicleSchedule(data, ctx.roles, cfg["adaptation_seed"], cfg.get("cars_per_batch", 8))
    trainable_params = [p for p in additions.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    counts = {t: Counter() for t in TRAIN_TASKS}
    logs, previous = [], None
    folder = (out / "fit").resolve()
    folder.mkdir(exist_ok=True)
    marker = folder / "state.json"

    if marker.exists():
        state = b.read_json(marker)
        previous = state["file"]
        rt.check_files(folder, {previous: state["sha256"]})
        saved = torch.load(folder / previous, map_location=dev, weights_only=True)
        logs = saved["logs"]
        require(saved["token"] == token and len(logs) == state["step"] <= steps, "Changed coral fit checkpoint")
        additions.load_state_dict(saved["additions"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        counts = {t: Counter(saved["counts"][t]) for t in TRAIN_TASKS}

    start_step = len(logs) + 1
    if start_step > steps:
        return logs

    additions.train()
    phys_center, phys_scale, field_avail = additions.phys_center, additions.phys_scale, additions.field_available
    parent_enc = parent_decay_gating["A"].encoder
    workers = max(1, int(cfg.get("workers", 4)))
    prefetch_depth = max(2, workers)

    t_start = time.perf_counter()
    last_log_t = t_start
    denom_w = 1.0 + b_weight
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for s in range(start_step, min(start_step + prefetch_depth, steps + 1)):
            pending.append((s, pool.submit(_fetch_ab_batches, schedule, data, s - 1, batch_size, pin)))

        for step in range(start_step, steps + 1):
            step_id, fut = pending.popleft()
            require(step_id == step, "Prefetch step mismatch")
            next_s = step + prefetch_depth
            if next_s <= steps:
                pending.append((next_s, pool.submit(_fetch_ab_batches, schedule, data, next_s - 1, batch_size, pin)))
            step_batches = fut.result()

            lr = train.learning_rate(step, steps, cfg["learning_rate"], cfg["warmup_fraction"])
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            log = dict(step=step, lr=lr)

            for task in TRAIN_TASKS:
                ids, inputs_cpu, targets_cpu = step_batches[task]
                counts[task].update(ids)
                inputs_d = physics_training._to_device_nb(inputs_cpu, dev)
                targets_d = physics_training._to_device_nb(targets_cpu, dev)

                with torch.no_grad():
                    positions = coral_net.fixed_width.query_positions(inputs_d, task)
                    latent, decay_gating_state, history = coral_net.prepare_coral_history(
                        parent_enc, inputs_d, positions, phys_center, phys_scale
                    )
                    base_d = (coral_net.gpu_protocol_base(inputs_d, field_avail)[0]
                              if task == "B" else targets_d["b"].new_zeros(targets_d["b"].shape))
                    frozen_encoder_old = coral_net.fixed_width.parent_output(parent_decay_gating[task].parent, inputs_d, base_d, latent)
                    old_decay_gating = parent_decay_gating[task].head(decay_gating_state, inputs_d, positions, frozen_encoder_old, None)

                state = additions.branch(history)
                pred = additions.heads[task](state, history, inputs_d, positions, old_decay_gating)
                key = task.lower()
                loss = physics_training.vectorized_field_mae(pred[key], targets_d[key], targets_d[key + "_mask"], targets_d["field_index"], task)
                w = b_weight if task == "B" else 1.0
                (loss * (w / denom_w)).backward()
                log[f"{ARM}_{task}_loss"] = loss.detach()

            nn.utils.clip_grad_norm_(trainable_params, settings["gradient_clip"], error_if_nonfinite=True)
            opt.step()

            for key in list(log):
                if isinstance(log[key], torch.Tensor):
                    val = float(log[key].cpu().item())
                    require(math.isfinite(val), f"Nonfinite {key} at step {step}")
                    log[key] = val
            logs.append(log)

            if step % cfg["checkpoint_every"] == 0 or step == steps:
                name = f"fit_{step:06d}.pt"
                v.probe.atomic_torch(folder / name, dict(
                    token=token, additions=additions.state_dict(), optimizer=opt.state_dict(),
                    logs=logs, counts={t: dict(c) for t, c in counts.items()},
                ))
                f.atomic_json(marker, dict(step=step, file=name, sha256=f.sha256(folder / name)))
                if previous and previous != name:
                    (folder / previous).unlink(missing_ok=True)
                previous = name
                train.atomic_csv(folder / "training_log.csv", logs)

            now = time.perf_counter()
            if step == start_step or step % 50 == 0 or step == steps or (now - last_log_t) >= 15.0:
                last_log_t = now
                rate = (step - start_step + 1) / max(now - t_start, 1e-6)
                eta_m = (steps - step) / max(rate, 1e-6) / 60.0
                print(
                    f"[coral FIT] {step:4d}/{steps} ({rate:5.2f} step/s, ETA {eta_m:5.1f}m) | "
                    f"A={log[f'{ARM}_A_loss']:.4f} B={log[f'{ARM}_B_loss']:.4f}",
                    flush=True,
                )

    coverage = []
    for task in TRAIN_TASKS:
        for car, pool_ids in sorted(data.pools[task].items()):
            coverage.append(dict(
                task=task, vehicle_id=car, available_windows=len(pool_ids),
                presented_windows=sum(counts[task][i] for i in pool_ids),
                unique_windows=sum(1 for i in pool_ids if counts[task][i] > 0),
            ))
    train.atomic_csv(folder / "source_coverage.csv", coverage)
    train.atomic_csv(folder / "training_log.csv", logs)
    return logs


@torch.no_grad()
def score_vehicle_coral(parent_decay_gating, additions, ctx, car, task, windows, reference, eval_batch_size, val_pool):

    dev = ctx.device
    fields = d.task_fields(car, task, ctx.qualified)
    counters = defaultdict(b.new_counter)
    timings = []
    archives = {}
    pool = [(row, ep) for row, ep in windows if d.candidate(row, task)] if fields else []
    chunks = [pool[i:i + eval_batch_size] for i in range(0, len(pool), eval_batch_size)]
    key = task.lower()
    parent_enc = parent_decay_gating["A"].encoder
    phys_center, phys_scale, field_avail = additions.phys_center, additions.phys_scale, additions.field_available
    additions.eval()

    pending = val_pool.submit(physics_training._prepare_val_chunk, ctx, car, task, chunks[0]) if chunks else None
    for idx, chunk in enumerate(chunks):
        if pending is not None:
            examples, metadata, arch = pending.result()
            pending = (val_pool.submit(physics_training._prepare_val_chunk, ctx, car, task, chunks[idx + 1])
                       if idx + 1 < len(chunks) else None)
        else:
            examples, metadata, arch = physics_training._prepare_val_chunk(ctx, car, task, chunk)
        archives.update(arch)
        inputs, _, _ = frozen_encoder.st.collate(examples)
        inputs_d = n.to_device(inputs, dev)

        physics_training._sync(dev)
        t0 = time.perf_counter()
        positions = coral_net.fixed_width.query_positions(inputs_d, task)
        latent, decay_gating_state, history = coral_net.prepare_coral_history(parent_enc, inputs_d, positions, phys_center, phys_scale)
        base_d = (coral_net.gpu_protocol_base(inputs_d, field_avail)[0]
                  if task == "B" else inputs_d["x"].new_zeros((len(examples), inputs_d["x"].shape[2], n.CHANNELS)))
        frozen_encoder_old = coral_net.fixed_width.parent_output(parent_decay_gating[task].parent, inputs_d, base_d, latent)
        offset = parent_decay_gating[task].parent.head.offset if task == "C" else None
        old_decay_gating = parent_decay_gating[task].head(decay_gating_state, inputs_d, positions, frozen_encoder_old, offset)
        state = additions.branch(history)
        out_coral = (additions.heads["C"](state, history, inputs_d, positions, old_decay_gating, offset)
                   if task == "C" else additions.heads[task](state, history, inputs_d, positions, old_decay_gating))
        physics_training._sync(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings.append(dict(vehicle_id=car, task=task, windows=len(chunk), coral_ms=elapsed_ms))

        preds_np = out_coral[key].cpu().numpy()
        ready_ref = out_coral["prior_available"].cpu().numpy() if task == "C" else None

        for i, (ex, (baseline, rank, block)) in enumerate(zip(examples, metadata)):
            size = ex["inputs"]["x"].shape[1]
            pred = preds_np[i, :, :size] if task == "A" else preds_np[i, :size]
            require(np.isfinite(pred).all(), f"Nonfinite {ARM}/{task} prediction")
            if task == "C":
                cell_idx = ex["layout"]["cell"]
                require(np.array_equal(ready_ref[i, cell_idx], np.isfinite(baseline["history_relative_bias"])),
                        "C prior availability mismatch")
                metrics_mod.add_ranking(counters, ex, pred, baseline, rank, block)
            else:
                metrics_mod.add_regression(counters, ex, pred, baseline, fields, ctx.scaler, block)

    coverage, scored = metrics_mod.finalize(counters, car, task, ctx.registered, ctx.scaler)
    frozen_encoder.transfer.check_reference(coverage, scored, *reference)
    scored_out = [dict(row, arm=ARM) for row in scored if row["method"] == "neural" and row["scope"] == v.comparison.SCOPE]
    return dict(scores=scored_out, timings=timings, archives=list(archives.values()),
                cost=dict(vehicle_id=car, task=task, candidate_windows=len(pool)))


def load_physics_control_references(physics_control_dir, cars):

    if physics_control_dir is None:
        return {}, None
    root = physics_control_dir.expanduser().resolve()
    sf_path = root / "scored_fields.csv"
    if not sf_path.is_file():
        print(f"[WARN] --physics-control-dir missing scored_fields.csv ({sf_path}); skipping physics_control comparison", flush=True)
        return {}, None
    rows = r.read_csv(sf_path)
    out = {t: {} for t in TASKS}
    found = []
    for arm in ("physics_control_phys", "physics_control_full"):
        sub = [row for row in rows if row.get("arm") == arm]
        if sub:
            found.append(arm)
            for t in TASKS:
                out[t][arm] = v.table(sub, cars, t, "neural")
    return out, dict(directory=str(root), arms=found, scored_fields_sha256=f.sha256(sf_path))


def evaluate_all_validation(parent_decay_gating, additions, ctx, records, ref_tables, cfg, out):
    folder = (out / "validation").resolve()
    folder.mkdir(exist_ok=True)
    cars = sorted(ctx.pilot["validation_vehicles"])
    car_set = set(cars)
    refs = defaultdict(list)
    for task in TASKS:
        for name in ("coverage", "per_vehicle"):
            for row in records[task][name]:
                refs[task, name, row["vehicle_id"]].append(row)

    scores, timings = [], []
    token = b.canonical_hash(cfg)
    eval_batch = cfg["eval_batch_size"]
    with ThreadPoolExecutor(max_workers=2) as val_pool, \
            closing(sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for i, car in enumerate(cars, 1):
            require(ctx.roles[car] == "validation", f"Forbidden non-validation role during eval: {car}")
            windows = list(d.window_rows(db, car))
            for task in TASKS:
                ref = tuple(refs[task, k, car] for k in ("coverage", "per_vehicle"))
                result = pair32.ev.vehicle_record(
                    folder, token, car, task, ctx,
                    lambda: score_vehicle_coral(parent_decay_gating, additions, ctx, car, task, windows, ref, eval_batch, val_pool),
                )
                scores.extend(result["scores"])
                timings.extend(result["timings"])
            if i == 1 or i % 15 == 0 or i == len(cars):
                print(f"[coral VALIDATION] {i:3d}/{len(cars)} {car}", flush=True)

    train.atomic_csv(out / "scored_fields.csv", scores)
    train.atomic_csv(out / "batch_timings.csv", timings)

    rows = r.read_csv(out / "scored_fields.csv")
    coral_tables = {t: v.table(rows, car_set, t, "neural") for t in TASKS}

    all_fields, all_cars = [], []
    for task in TASKS:
        pairs_to_run = []
        for ref_name in ("physics_control_phys", "physics_control_full", "decay_gating", "frozen_encoder"):
            if ref_name in ref_tables[task]:
                pairs_to_run.append((f"{ARM}_vs_{ref_name}", coral_tables[task], ref_tables[task][ref_name]))
        ext_targets = {"A": ("random_forest", "xgboost", "lightgbm"), "B": ("mlp",), "C": ("transformer",)}[task]
        for ext_name in ext_targets:
            if ext_name in ref_tables[task]:
                pairs_to_run.append((f"{ARM}_vs_{ext_name}", coral_tables[task], ref_tables[task][ext_name]))
        for label, left, right in pairs_to_run:
            fs, vs = v.pair(left, right, label)
            all_fields.extend(fs)
            all_cars.extend(vs)

    summary = bc.base.results.intervals(all_cars)
    for row in summary:
        t_rows = [t for t in timings if t["task"] == row["task"]]
        full_b = [t for t in t_rows if t["windows"] == eval_batch]
        total_w = sum(t["windows"] for t in t_rows)
        row["training_seed"] = cfg["adaptation_seed"]
        row["coral_win_per_s"] = total_w * 1000.0 / max(sum(t["coral_ms"] for t in t_rows), 1e-6)
        row["coral_p50_ms"] = float(np.median([t["coral_ms"] for t in full_b])) if full_b else None

    train.atomic_csv(out / "comparison_fields.csv", all_fields)
    train.atomic_csv(out / "comparison_per_vehicle.csv", all_cars)
    train.atomic_csv(out / "comparison_summary.csv", summary)

    field_breakdown = []
    for task in ("A", "B"):
        for comp in sorted({row["comparison"] for row in all_fields if row["task"] == task}):
            sub = [row for row in all_fields if row["task"] == task and row["comparison"] == comp and row["common_qualified"]]
            by_f = defaultdict(list)
            for row in sub:
                by_f[row["field"]].append(row)
            for fld, grp in sorted(by_f.items()):
                field_breakdown.append(dict(
                    task=task, comparison=comp, field=fld, vehicles=len(grp),
                    left_mean=float(np.mean([x["P"] for x in grp])),
                    right_mean=float(np.mean([x["R"] for x in grp])),
                    benefit=float(np.mean([x["P_benefit"] for x in grp])),
                    wins=sum(1 for x in grp if x["P_benefit"] > 0),
                    losses=sum(1 for x in grp if x["P_benefit"] < 0),
                ))
    train.atomic_csv(out / "field_breakdown.csv", field_breakdown)
    return summary, field_breakdown


def export_coral(additions, out, cfg, token):
    folder = out / ARM
    folder.mkdir(exist_ok=True)
    additions.requires_grad_(False).eval()
    identity = dict(
        encoder_version=coral_net.VERSION,
        parent_encoder_version=coral_net.PARENT_VERSION,
        variant=ARM,
        parent_decay_gating_dir=cfg["seed17_dir"],
        parent_decay_gating_exports=cfg["decay_gating_exports"],
        adaptation_seed=cfg["adaptation_seed"],
        config_sha256=token,
    )
    enc_sha = v.export_module(additions.branch, folder / "coral_model.pt", identity)
    heads_sha = v.export_module(additions.heads, folder / "heads_coral.pt", dict(identity, encoder_sha256=enc_sha))
    buf_path = folder / "scaler_buffers.pt"
    v.probe.atomic_torch(buf_path, dict(
        identity=identity,
        phys_center=additions.phys_center.detach().cpu(),
        phys_scale=additions.phys_scale.detach().cpu(),
        field_available=additions.field_available.detach().cpu(),
    ))
    return dict(
        encoder_sha256=enc_sha,
        heads_sha256=heads_sha,
        scaler_buffers_sha256=f.sha256(buf_path),
        new_encoder_params=sum(p.numel() for p in additions.branch.parameters()),
        new_head_params=sum(p.numel() for p in additions.heads.parameters()),
        total_new_params=sum(p.numel() for p in additions.parameters()),
        new_weights_kb=((folder / "coral_model.pt").stat().st_size + (folder / "heads_coral.pt").stat().st_size) / 1024.0,
    )


def load_coral_bundle(directory, device="cpu"):

    root = Path(directory).resolve()
    report = control.completed_input(root, PREFIX, STATUS)
    cfg = report["config"]
    control.check_code(cfg)
    parent_decay_gating, _, _ = physics_training.load_frozen_decay_gating(cfg["seed17_dir"], device)
    part = coral_net.CoralAdapters().to(device)
    bufs = torch.load(root / ARM / "scaler_buffers.pt", map_location=device, weights_only=True)
    part.phys_center.copy_(bufs["phys_center"])
    part.phys_scale.copy_(bufs["phys_scale"])
    part.field_available.copy_(bufs["field_available"])
    exp = report["exports"]
    rt.check_files(root, {
        f"{ARM}/coral_model.pt": exp["encoder_sha256"],
        f"{ARM}/heads_coral.pt": exp["heads_sha256"],
        f"{ARM}/scaler_buffers.pt": exp["scaler_buffers_sha256"],
    })
    part.branch.load_state_dict(torch.load(root / ARM / "coral_model.pt", map_location=device, weights_only=True)["state"], strict=True)
    part.heads.load_state_dict(torch.load(root / ARM / "heads_coral.pt", map_location=device, weights_only=True)["state"], strict=True)
    bundle = coral_net.make_bundle(parent_decay_gating, part)
    return {t: m.requires_grad_(False).eval() for t, m in bundle.items()}


def format_report(cfg, exp, summary, field_breakdown):
    lines = [
        f"CORAL Validation | steps={cfg['settings']['steps']} | batch={cfg['settings']['batch_size']} | "
        f"seed={cfg['adaptation_seed']} | source={len(cfg['inventory']['source_vehicles'])} | "
        f"val={len(cfg['inventory']['validation_vehicles'])} | b_loss_weight={cfg['b_loss_weight']} | "
        f"head_c_frozen=True | target_used=False",
        f"PARAMS: {ARM}: {exp['total_new_params']} params (enc={exp['new_encoder_params']}, "
        f"heads={exp['new_head_params']}, {exp['new_weights_kb']:.1f} KB)",
        "",
        "=== OVERALL PAIRED SUMMARY (validation only; positive benefit = coral better) ===",
        "task metric comparison vehicles left right benefit lower95 upper95 wins losses",
    ]
    for row in summary:
        lines.append(" ".join(str(row[k]) for k in (
            "task", "metric", "comparison", "vehicles_scored", "left_macro", "right_macro",
            "benefit", "vehicle_interval_lower", "vehicle_interval_upper", "better_vehicles", "worse_vehicles",
        )))
    lines.extend(["", "=== FULL FIELD BREAKDOWN (Task A vs RF/physics_control_phys/decay_gating & Task B vs MLP/physics_control_phys/decay_gating) ===",
                  "task comparison field vehicles left right benefit wins losses"])
    show_comps = {
        f"{ARM}_vs_physics_control_phys", f"{ARM}_vs_decay_gating", f"{ARM}_vs_random_forest", f"{ARM}_vs_mlp",
    }
    for row in field_breakdown:
        if row["comparison"] in show_comps:
            lines.append(
                f"{row['task']} {row['comparison']} {row['field']} {row['vehicles']} "
                f"{row['left_mean']:.5f} {row['right_mean']:.5f} {row['benefit']:+.5f} {row['wins']} {row['losses']}"
            )
    return "\n".join(lines) + "\n"


def run(args):
    physics_training._configure_cuda_perf(args.device)
    seed17_dir = args.seed17_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    require(out_dir != seed17_dir and seed17_dir not in out_dir.parents and out_dir not in seed17_dir.parents,
            "coral output_dir must be separate from frozen decay_gating seed17_dir")

    parent_decay_gating, ref_decay_gating, parent_fixed_width = physics_training.load_frozen_decay_gating(seed17_dir, args.device)
    old_decay_gating = ref_decay_gating["config"]
    old_fixed_width = parent_fixed_width["config"]
    comp_dir = args.comparison_dir.expanduser().resolve() if args.comparison_dir else (
        Path(old_fixed_width["external_comparison"]["directory"]).resolve() if old_fixed_width.get("external_comparison") else None
    )

    prep = SimpleNamespace(
        frozen_encoder_dir=Path(old_decay_gating["frozen_encoder"]["directory"]),
        scaler_file=Path(old_decay_gating["scaler_file"]),
        input_validation_file=Path(old_decay_gating["input_validation_file"]),
        comparison_dir=None,
        output_dir=out_dir,
        device=args.device,
        source_vehicles=args.source_vehicles,
        validation_vehicles=args.validation_vehicles,
        seed=args.seed,
        steps=args.steps,
        learning_rate=args.learning_rate,
        checkpoint_every=args.checkpoint_every,
        full_only=True,
    )
    ctx, cfg, records, _ = v.prepare(prep)
    require(cfg["frozen_encoder"] == old_decay_gating["frozen_encoder"] and all(cfg[k] == old_decay_gating[k] for k in control.BINDINGS),
            "coral data, scaler, or frozen_encoder lineage differs from frozen decay_gating")

    cars = set(ctx.pilot["validation_vehicles"])
    ref_tables = {t: {"frozen_encoder": v.table(records[t]["per_vehicle"], cars, t, "neural")} for t in TASKS}
    decay_gating_rows = [row for row in r.read_csv(seed17_dir / "scored_fields.csv") if row["arm"] == "fixed_width"]
    for t in TASKS:
        ref_tables[t]["decay_gating"] = v.table(decay_gating_rows, cars, t, "neural")
        control.same_coverage(ref_tables[t]["frozen_encoder"][0], ref_tables[t]["decay_gating"][0], ("scope", "task", "field", "vehicle_id"))

    physics_control_tables, physics_control_meta = load_physics_control_references(args.physics_control_dir, cars)
    for t in TASKS:
        ref_tables[t].update(physics_control_tables.get(t, {}))

    ext_meta = None
    if comp_dir is not None and comp_dir.is_dir():
        ext_tables, ext_meta = physics_training.load_external_validation(comp_dir, records, cfg["frozen_encoder"], cfg, cars)
        for t in TASKS:
            ref_tables[t].update(ext_tables[t])

    eval_from = args.eval_from.expanduser().resolve() if args.eval_from else None
    if eval_from is not None:
        require(out_dir != eval_from and eval_from not in out_dir.parents and out_dir not in eval_from.parents,
                "--output-dir must be separate from --eval-from")
        for fn in ("coral_model.pt", "heads_coral.pt", "scaler_buffers.pt"):
            require((eval_from / ARM / fn).is_file(), f"Missing exported coral file in --eval-from: {eval_from / ARM / fn}")

    cfg["settings"].update(
        steps=args.steps, batch_size=args.batch_size, accumulation=1, seed=args.seed,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_fraction=0.05, checkpoint_every=args.checkpoint_every,
    )
    cfg.update(
        version=VERSION,
        encoder_version=coral_net.VERSION,
        parent_encoder_version=coral_net.PARENT_VERSION,
        variant=ARM,
        seed17_dir=str(seed17_dir),
        seed17_report_sha256=f.sha256(seed17_dir / (pair32.pair.PREFIX + "_run_report.json")),
        decay_gating_exports=ref_decay_gating["exports"]["fixed_width"],
        physics_control_reference=physics_control_meta,
        external_comparison=ext_meta,
        eval_from=(dict(
            directory=str(eval_from),
            encoder_sha256=f.sha256(eval_from / ARM / "coral_model.pt"),
            heads_sha256=f.sha256(eval_from / ARM / "heads_coral.pt"),
            scaler_buffers_sha256=f.sha256(eval_from / ARM / "scaler_buffers.pt"),
        ) if eval_from is not None else None),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        b_loss_weight=args.b_loss_weight,
        slow_b_anchor_weight=0.0,
        head_c_frozen=True,
        eval_batch_size=args.eval_batch_size,
        cars_per_batch=args.cars_per_batch,
        workers=args.workers,
        example_cache_mib=args.example_cache_mib,
        training_roles=["source"],
        evaluation_roles=["validation"],
        target_used=False,
    )
    for mod in (coral_net, coral_net.physics_net, physics_training, pair32, pair32.pair, sys.modules[__name__]):
        path = Path(mod.__file__)
        cfg["code_sha256"][path.name] = f.sha256(path)
    token = b.canonical_hash(cfg)

    with rt.run_directory(ctx, args, cfg, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, token, STATUS)
            if done is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"))
                return done

            print(
                f"[coral] device={ctx.device} | source={len(ctx.pilot['source_vehicles'])} | "
                f"validation={len(ctx.pilot['validation_vehicles'])} | steps={args.steps} | "
                f"batch={args.batch_size} | seed={args.seed} | b_w={args.b_loss_weight} | "
                f"head_c_frozen=True | eval_from={eval_from is not None} | target_used=False",
                flush=True,
            )
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            if torch.device(ctx.device).type == "cuda":
                torch.cuda.manual_seed_all(args.seed)

            data = physics_training.FastPhysicsSourceData(ctx, cache_mib=args.example_cache_mib)
            additions = coral_net.CoralAdapters(scaler=ctx.scaler).to(ctx.device)
            bundle = coral_net.make_bundle(parent_decay_gating, additions)

            if eval_from is not None:
                enc_p = torch.load(eval_from / ARM / "coral_model.pt", map_location=ctx.device, weights_only=True)
                head_p = torch.load(eval_from / ARM / "heads_coral.pt", map_location=ctx.device, weights_only=True)
                buf_p = torch.load(eval_from / ARM / "scaler_buffers.pt", map_location=ctx.device, weights_only=True)
                require(enc_p["identity"]["encoder_version"] == coral_net.VERSION
                        and enc_p["identity"]["parent_decay_gating_exports"] == cfg["decay_gating_exports"],
                        "Exported coral weights do not match frozen decay_gating lineage")
                additions.phys_center.copy_(buf_p["phys_center"])
                additions.phys_scale.copy_(buf_p["phys_scale"])
                additions.field_available.copy_(buf_p["field_available"])
                additions.branch.load_state_dict(enc_p["state"], strict=True)
                additions.heads.load_state_dict(head_p["state"], strict=True)
                print(f"[coral] Loaded pre-trained exported weights from {eval_from} (0 retraining steps)", flush=True)
                exports = export_coral(additions, out, cfg, token)

                for rel in ("fit/training_log.csv", "zero_equivalence.csv"):
                    src_f = eval_from / rel
                    if src_f.is_file():
                        dst_f = out / rel
                        dst_f.parent.mkdir(parents=True, exist_ok=True)
                        dst_f.write_bytes(src_f.read_bytes())
            else:
                verify_step0_equivalence(parent_decay_gating, bundle, data, ctx, out)
                fit_coral(parent_decay_gating, additions, data, ctx, cfg, out)
                exports = export_coral(additions, out, cfg, token)

            b_ex = bc.base.temporal.fixed_examples(data, "B")[0]
            b_in, _, _ = frozen_encoder.st.collate([b_ex])
            bc_reuse = coral_net.verify_bc_reuse(bundle, n.to_device(b_in, ctx.device))
            f.atomic_json(out / "bc_reuse_check.json", bc_reuse)

            summary, field_breakdown = evaluate_all_validation(parent_decay_gating, additions, ctx, records, ref_tables, cfg, out)
            text = format_report(cfg, exports, summary, field_breakdown)
            (out / "summary_report.txt").write_text(text, encoding="utf-8")
            report = dict(
                status=STATUS, config=cfg, config_sha256=token, exports=exports,
                bc_reuse=bc_reuse, comparisons=summary, target_used=False,
                full_development_validation=cfg["full_development_validation"],
            )
            rt.write_completed(out, PREFIX, report)
            print(text, flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed17-dir", type=Path, required=True,
                     help="Completed decay_gating seed17 batch32 run directory")
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="New output directory for coral run")
    cli.add_argument("--physics-control-dir", type=Path, default=None,
                     help="Optional completed physics_control ablation directory for direct coral vs physics_control_phys/physics_control_full pairing")
    cli.add_argument("--eval-from", type=Path, default=None,
                     help="Load already-trained exported coral weights from a prior directory and run validation only")
    cli.add_argument("--comparison-dir", type=Path, default=None,
                     help="Completed external baseline directory (auto-detected from decay_gating parent if omitted)")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--source-vehicles", type=int, default=0, help="0 = all 374 frozen source vehicles")
    cli.add_argument("--validation-vehicles", type=int, default=0, help="0 = all 125 frozen validation vehicles")
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--cars-per-batch", type=int, default=8)
    cli.add_argument("--eval-batch-size", type=int, default=32)
    cli.add_argument("--learning-rate", type=float, default=1e-3)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--b-loss-weight", type=float, default=B_LOSS_WEIGHT)
    cli.add_argument("--checkpoint-every", type=int, default=100)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--example-cache-mib", type=int, default=2048)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
