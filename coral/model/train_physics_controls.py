#!/usr/bin/env python3
"""Train physics controls."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
import math
from pathlib import Path
import random
import sqlite3
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import physics_features as physics_net
import train_pair_batch32 as pair32

v = pair32.v
frozen_encoder, n, enc, require = v.frozen_encoder, v.n, physics_net.enc, v.require
f, b, r, rt, train, control, bc, d = v.f, v.b, v.r, v.rt, v.train, v.control, v.bc, pair32.p.d
metrics_mod = pair32.ev.metrics

VERSION = "CORAL-physics_control-ablation"
PREFIX = "physics_control_ablation"
STATUS = "complete_physics_control_validation_ablation"
ARMS = physics_net.VARIANTS
TASKS = v.TASKS        # ("A", "B", "C")
SLOW_B_ANCHOR = 0.02
C_RELEVANCE = v.C_RELEVANCE
EXTERNAL_METHODS = ("random_forest", "xgboost", "lightgbm", "mlp", "transformer")


def _configure_cuda_perf(device):
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def load_frozen_decay_gating(seed17_dir, device="cpu"):

    source = Path(seed17_dir).resolve()
    ref = control.completed_input(source, pair32.pair.PREFIX, pair32.pair.STATUS)
    old = ref["config"]
    control.check_code(old)
    require(
        old["version"] == "CORAL-full-source-fixed_width-pair-b32-1"
        and old["adaptation_seed"] == 17
        and old["widths_by_arm"]["fixed_width"] == [12]
        and ref["target_used"] is False,
        "Expected the completed seed17 fixed-width decay_gating batch32 run",
    )
    parent_fixed_width_dir = Path(old["parent_dir"]).resolve()
    rt.check_files(parent_fixed_width_dir, {v.PREFIX + "_run_report.json": old["parent_report_sha256"]})
    parent_fixed_width = control.completed_input(parent_fixed_width_dir, v.PREFIX, v.STATUS)
    require(parent_fixed_width["exports"]["full"] == old["parent_export"], "Parent fixed_width export mismatch")

    bundle = v.load_bundle(parent_fixed_width_dir, device)
    export = ref["exports"]["fixed_width"]
    identity = dict(
        variant="fixed_width",
        encoder_version=old["encoder_versions"]["fixed_width"],
        parent_encoder_version="fixed_width",
        parent=old["parent_export"],
        config_sha256=ref["config_sha256"],
    )
    enc_path = source / "fixed_width" / "encoder.pt"
    heads_path = source / "fixed_width" / "heads.pt"
    rt.check_files(source, {"fixed_width/encoder.pt": export["encoder_sha256"], "fixed_width/heads.pt": export["heads_sha256"]})
    saved_enc = torch.load(enc_path, map_location=device, weights_only=True)
    saved_heads = torch.load(heads_path, map_location=device, weights_only=True)
    require(saved_enc["identity"] == identity, "decay_gating encoder lineage mismatch")
    require(saved_heads["identity"] == dict(identity, encoder_sha256=export["encoder_sha256"]), "decay_gating heads lineage mismatch")

    bundle["A"].encoder.branch.load_state_dict(saved_enc["state"], strict=True)
    for task in TASKS:
        prefix = task + "."
        sub_state = {k[len(prefix):]: val for k, val in saved_heads["state"].items() if k.startswith(prefix)}
        require(sub_state, f"Missing decay_gating head weights for task {task}")
        bundle[task].head.load_state_dict(sub_state, strict=True)
    for model in bundle.values():
        model.requires_grad_(False).eval()
    return bundle, ref, parent_fixed_width


class FastPhysicsSourceData(d.SourceData):
    """Thread-safe source dataset skipping CPU protocol_base (computed vectorized on GPU)."""

    def __init__(self, ctx, cache_mib=2048):
        super().__init__(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                         int(cache_mib) * 2**20)
        self.selected = set(ctx.pilot["source_vehicles"])
        self.pools = {task: {car: ids for car, ids in self.pools[task].items() if car in self.selected}
                      for task in TASKS}
        require(all(self.pools[task] for task in TASKS), "Empty source task pool")
        self._lock = threading.Lock()

    def example(self, index, task):
        record = self.records[index]
        require(record["window"]["vehicle_id"] in self.selected, "Attempt to read non-source window")
        key = (index, task)
        with self._lock:
            cached = self.examples.get(key)
            if cached is not None:
                return cached
        path = (self.out / record["cache_file"]).resolve()
        if self.out not in path.parents:
            raise ValueError("Source cache path out of bounds")
        with self._lock:
            is_verified = path in self.verified
        if not is_verified:
            if f.sha256(path) != record["cache_sha256"]:
                raise ValueError("Source window cache SHA changed")
            with self._lock:
                self.verified.add(path)
        ep = f.open_episode(path)
        value = n.make_example(ep, record["window"], self.scaler, self.settings,
                               d.TASK_PHASE[task], self.qualified.get(record["window"]["vehicle_id"], {}))
        if d.real_count(value) != record["real_targets"][task]:
            raise ValueError("Cached real target count changed")
        # Dummy zero past_base keeps collate interface identical; Task B computes exact base on GPU.
        value["past_base"] = torch.zeros_like(value["targets"]["b"])
        with self._lock:
            existing = self.examples.get(key)
            if existing is not None:
                return existing
            return self.examples.put(key, value)


def _pin_dict(tensors, pin):
    if not pin:
        return tensors
    return {k: (val.pin_memory() if isinstance(val, torch.Tensor) else val) for k, val in tensors.items()}


def _to_device_nb(tensors, device):
    nb = torch.device(device).type == "cuda"
    return {k: val.to(device, non_blocking=nb) for k, val in tensors.items()}


def vectorized_field_mae(prediction, target, mask, field_index, task, field_filter=None):

    B = mask.shape[0]
    if task == "A":
        ids = field_index[:, None].expand_as(mask)
    else:
        ids = field_index
    eff_mask = mask if field_filter is None else (mask & field_filter)
    ids_flat = ids.reshape(B, -1).clamp_min(0)
    m_flat = eff_mask.reshape(B, -1)
    err_flat = torch.where(eff_mask, (prediction - target).abs(), 0.0).reshape(B, -1)
    n_fields = len(n.FIELDS)
    counts = err_flat.new_zeros((B, n_fields)).scatter_add_(1, ids_flat, m_flat.to(err_flat.dtype))
    sums = err_flat.new_zeros((B, n_fields)).scatter_add_(1, ids_flat, err_flat)
    present = counts > 0
    per_field = torch.where(present, sums / counts.clamp_min(1.0), 0.0)
    n_present = present.sum(dim=1)
    win_valid = n_present > 0
    if not bool(win_valid.any()):
        return err_flat.sum() * 0.0
    win_mean = torch.where(win_valid, per_field.sum(dim=1) / n_present.clamp_min(1).to(err_flat.dtype), 0.0)
    return win_mean.sum() / win_valid.sum().clamp_min(1).to(err_flat.dtype)


def vectorized_c_loss(output, targets):

    scores = output["c"].double()
    prob = output["c_probability"]
    mask = targets["c_mask"]
    gain = targets["c"].double()
    B, E = scores.shape
    with torch.no_grad():
        s = scores.detach()
        s_sort = s.masked_fill(~mask, -torch.inf)
        sorted_s, order = torch.sort(s_sort, dim=1, descending=True, stable=True)
        ranks = torch.arange(E, device=s.device)[None, :]
        n_elig = mask.sum(dim=1, keepdim=True)
        k_top = ((n_elig.double() * 0.1).ceil()).long().clamp_min(1)
        valid_sorted = ranks < n_elig
        positional = torch.where(ranks < k_top, 1.0 / torch.log2(ranks.double() + 2.0), 0.0)
        ideal_g, _ = torch.sort(torch.where(mask, gain, -1.0), dim=1, descending=True)
        idcg = (ideal_g.clamp_min(0.0) * positional).sum(dim=1)

        same_sorted = (sorted_s[:, :, None] == sorted_s[:, None, :]) & valid_sorted[:, :, None] & valid_sorted[:, None, :]
        counts_sorted = same_sorted.sum(dim=-1).double()
        mean_sorted = (same_sorted.double() * positional[:, None, :]).sum(dim=-1) / counts_sorted.clamp_min(1.0)
        pos_diff = (positional[:, :, None] - positional[:, None, :]).abs()
        row_diff = (same_sorted.double() * pos_diff).sum(dim=-1)
        block_diff = (same_sorted.double() * row_diff[:, None, :]).sum(dim=-1)
        within_sorted = torch.where(
            counts_sorted > 1.0,
            block_diff / (counts_sorted * (counts_sorted - 1.0)).clamp_min(1.0),
            0.0,
        )
        inv = torch.empty_like(order)
        inv.scatter_(1, order, ranks.expand_as(order))
        mean_disc = mean_sorted.gather(1, inv)
        within = within_sorted.gather(1, inv)

        pair_valid = mask[:, :, None] & mask[:, None, :]
        s_clean = torch.where(mask, s, 0.0)
        tied = (s_clean[:, :, None] == s_clean[:, None, :]) & pair_valid
        dist = torch.where(tied, within[:, :, None], (mean_disc[:, :, None] - mean_disc[:, None, :]).abs())
        diff_gain = torch.where(pair_valid, (gain[:, :, None] - gain[:, None, :]).clamp_min(0.0), 0.0)
        informative = (idcg > 0.0) & (n_elig.squeeze(1) >= 2)
        weight = torch.where(pair_valid & informative[:, None, None],
                             diff_gain * dist / idcg.clamp_min(1e-30)[:, None, None], 0.0)
        weight_sum = weight.sum(dim=(1, 2))
        active = weight_sum > 0.0
        margin = torch.where(pair_valid, s_clean[:, :, None] - s_clean[:, None, :], 0.0)
        value = torch.where(active, (weight * F.softplus(-margin)).sum(dim=(1, 2)) / weight_sum.clamp_min(1e-30), 0.0)
        push = weight * torch.sigmoid(-margin)
        grad = torch.where(active[:, None] & mask,
                           (push.sum(dim=1) - push.sum(dim=2)) / weight_sum.clamp_min(1e-30)[:, None], 0.0)
    clean_scores = torch.where(mask, scores, 0.0)
    rank_loss = (value + ((clean_scores - clean_scores.detach()) * grad).sum(dim=1)).mean()
    rel_err = torch.where(mask, (prob - targets["c"]).square(), 0.0)
    rel_loss = (rel_err.sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()
    return rank_loss + C_RELEVANCE * rel_loss


def compute_task_loss(pred, old_decay_gating, history, targets, task):
    if task == "C":
        return vectorized_c_loss(pred, targets)
    key = task.lower()
    err = vectorized_field_mae(pred[key], targets[key], targets[key + "_mask"], targets["field_index"], task)
    if task == "B" and SLOW_B_ANCHOR > 0.0:
        slow_mask = ~history.has_phys[:, 0]
        anchor = vectorized_field_mae(pred[key], old_decay_gating[key], targets[key + "_mask"], targets["field_index"], task, slow_mask)
        return err + SLOW_B_ANCHOR * anchor
    return err


@torch.no_grad()
def verify_gpu_protocol_base_and_zero(parent_decay_gating, bundles, dataset, ctx, out):
    """Verify exact GPU protocol_base vs CPU b_readout.protocol_base, step-0 equivalence, and B/C reuse."""
    dev = ctx.device
    field_avail = bundles["physics_control_full"]["A"].encoder.additions.field_available
    base_rows = []
    for sample in bc.base.temporal.fixed_examples(dataset, "B")[:4]:
        wid = sample["audit"]["window_id"]
        rec = next(rec for rec in dataset.records if rec["window"]["window_id"] == wid)
        ep = f.open_episode((dataset.out / rec["cache_file"]).resolve())
        t0 = time.perf_counter()
        cpu_base, cpu_avail = bc.hybrid.br.protocol_base(ep, rec["window"], ctx.scaler)
        cpu_ms = 1000.0 * (time.perf_counter() - t0)
        inputs, _, _ = frozen_encoder.st.collate([sample])
        inputs_d = n.to_device(inputs, dev)
        _sync(dev)
        t1 = time.perf_counter()
        gpu_base, gpu_avail = physics_net.gpu_protocol_base(inputs_d, field_avail)
        _sync(dev)
        gpu_ms = 1000.0 * (time.perf_counter() - t1)
        max_diff = float(np.abs(gpu_base[0].cpu().numpy() - cpu_base).max())
        avail_eq = bool(np.array_equal(gpu_avail[0].cpu().numpy(), cpu_avail))
        require(max_diff <= 1e-5 and avail_eq,
                f"GPU protocol_base mismatch on {wid}: max_diff={max_diff}, avail_eq={avail_eq}")
        base_rows.append(dict(window_id=wid, max_abs_diff=max_diff, avail_exact=avail_eq,
                              cpu_ms=cpu_ms, gpu_ms=gpu_ms))
    train.atomic_csv(out / "gpu_protocol_base_check.csv", base_rows)

    zero_rows = []
    for arm, bundle in bundles.items():
        for task in TASKS:
            for sample in bc.base.temporal.fixed_examples(dataset, task)[:2]:
                inputs, _, _ = frozen_encoder.st.collate([sample])
                inputs_d = n.to_device(inputs, dev)
                base_d = physics_net.gpu_protocol_base(inputs_d, field_avail)[0] if task == "B" else torch.zeros_like(sample["targets"]["b"])[None].to(dev)
                actual = bundle[task](inputs_d, base_d)
                expected = parent_decay_gating[task](inputs_d, base_d)
                for key in expected:
                    if actual[key].dtype == torch.bool or expected[key].dtype == torch.bool:
                        require(torch.equal(actual[key], expected[key]), f"{arm}/{task}/{key} step-0 bool mismatch")
                    else:
                        diff = float((actual[key] - expected[key]).abs().max().item())
                        require(diff == 0.0, f"{arm}/{task}/{key} step-0 diff={diff}")
                zero_rows.append(dict(arm=arm, task=task, vehicle_id=sample["audit"]["vehicle_id"],
                                      window_id=sample["audit"]["window_id"], max_abs_diff=0.0))
        # Also verify exact B/C encoder reuse with zero drift
        b_ex = bc.base.temporal.fixed_examples(dataset, "B")[0]
        b_in, _, _ = frozen_encoder.st.collate([b_ex])
        physics_net.verify_bc_reuse(bundle, n.to_device(b_in, dev))
    train.atomic_csv(out / "zero_equivalence.csv", zero_rows)
    return base_rows, zero_rows


def initialize_arms(parent_decay_gating, scaler, seed, device):
    parts = nn.ModuleDict()
    bundles = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        if torch.device(device).type == "cuda":
            torch.cuda.manual_seed_all(seed)
        part = physics_net.PhysicsAdapters(variant=arm, scaler=scaler).to(device)
        parts[arm] = part
        bundles[arm] = physics_net.make_bundle(parent_decay_gating, part)
    return parts, bundles


class MultiVehicleSchedule:
    """Balanced multi-vehicle batch sampler (e.g., 8 distinct cars x 8 windows = 64).

    Eliminates single-vehicle gradient oscillation under large batch sizes while
    guaranteeing equal vehicle exposure and seed-bound reproducibility.
    """

    def __init__(self, dataset, roles, seed, cars_per_batch=8):
        self.dataset, self.seed, self.cars_per_batch = dataset, int(seed), max(1, int(cars_per_batch))
        self.cache = {}
        self.cars = {}
        for task, pool in dataset.pools.items():
            require(all(roles.get(v) == "source" for v in pool), f"Non-source training pool for {task}")
            self.cars[task] = sorted(pool)
            require(self.cars[task], f"Empty source pool for {task}")

    def _perm(self, key, size):
        if key not in self.cache:
            if len(self.cache) > 8192:
                self.cache.clear()
            salt = int(hashlib.sha256(repr((self.seed, key)).encode()).hexdigest()[:16], 16)
            self.cache[key] = np.random.default_rng(salt).permutation(size)
        return self.cache[key]

    def indices(self, task, step_ordinal, batch_size):
        cars = self.cars[task]
        n_cars = len(cars)
        k_cars = min(self.cars_per_batch, n_cars, batch_size)
        base_q, rem = divmod(batch_size, k_cars)
        out = []
        for slot_i in range(k_cars):
            veh_draw = step_ordinal * k_cars + slot_i
            sweep, pos = divmod(veh_draw, n_cars)
            car = cars[int(self._perm(("cars", task, sweep), n_cars)[pos])]
            choices = self.dataset.pools[task][car]
            n_win = len(choices)
            take = base_q + (1 if slot_i < rem else 0)
            stride = base_q + (1 if rem > 0 else 0)
            for offset in range(take):
                win_ord = sweep * stride + offset
                cycle, idx = divmod(win_ord, n_win)
                order = self._perm(("windows", task, car, cycle), n_win)
                out.append(choices[int(order[idx])])
        return out


def _fetch_step_batches(schedule, data, step_ordinal, batch_size, pin):
    """Load and collate A, B, C source batches for one optimizer step in a worker thread."""
    out = {}
    for task in TASKS:
        ids = schedule.indices(task, step_ordinal, batch_size)
        examples = [data.example(i, task) for i in ids]
        inputs, targets, _ = frozen_encoder.st.collate(examples)
        out[task] = (ids, _pin_dict(inputs, pin), _pin_dict(targets, pin))
    return out


def fit_paired(parent_decay_gating, parts, data, ctx, cfg, out):

    token = b.canonical_hash(cfg)
    settings = cfg["settings"]
    steps, batch_size = settings["steps"], settings["batch_size"]
    dev = ctx.device
    pin = torch.device(dev).type == "cuda"
    schedule = MultiVehicleSchedule(data, ctx.roles, cfg["adaptation_seed"], cfg.get("cars_per_batch", 8))
    opt = torch.optim.AdamW(parts.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    counts = {t: Counter() for t in TASKS}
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
        require(saved["token"] == token and len(logs) == state["step"] <= steps, "Changed physics_control fit checkpoint")
        parts.load_state_dict(saved["parts"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        counts = {t: Counter(saved["counts"][t]) for t in TASKS}

    start_step = len(logs) + 1
    if start_step > steps:
        return logs

    parts.train()
    ref_additions = parts[ARMS[0]]
    phys_center, phys_scale, field_avail = ref_additions.phys_center, ref_additions.phys_scale, ref_additions.field_available
    parent_enc = parent_decay_gating["A"].encoder
    workers = max(1, int(cfg.get("workers", 4)))
    prefetch_depth = max(2, workers)

    t_start = time.perf_counter()
    last_log_t = t_start
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for s in range(start_step, min(start_step + prefetch_depth, steps + 1)):
            pending.append((s, pool.submit(_fetch_step_batches, schedule, data, s - 1, batch_size, pin)))

        for step in range(start_step, steps + 1):
            step_id, fut = pending.popleft()
            require(step_id == step, "Prefetch step mismatch")
            next_s = step + prefetch_depth
            if next_s <= steps:
                pending.append((next_s, pool.submit(_fetch_step_batches, schedule, data, next_s - 1, batch_size, pin)))
            step_batches = fut.result()

            lr = train.learning_rate(step, steps, cfg["learning_rate"], cfg["warmup_fraction"])
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            log = dict(step=step, lr=lr)

            for task in TASKS:
                ids, inputs_cpu, targets_cpu = step_batches[task]
                counts[task].update(ids)
                inputs_d = _to_device_nb(inputs_cpu, dev)
                targets_d = _to_device_nb(targets_cpu, dev)

                with torch.no_grad():
                    positions = physics_net.fixed_width.query_positions(inputs_d, task)
                    latent, decay_gating_state, history = physics_net.prepare_physics_control_history(
                        parent_enc, inputs_d, positions, phys_center, phys_scale
                    )
                    base_d = (physics_net.gpu_protocol_base(inputs_d, field_avail)[0]
                              if task == "B" else targets_d["b"].new_zeros(targets_d["b"].shape))
                    frozen_encoder_old = physics_net.fixed_width.parent_output(parent_decay_gating[task].parent, inputs_d, base_d, latent)
                    offset = parent_decay_gating[task].parent.head.offset if task == "C" else None
                    old_decay_gating = parent_decay_gating[task].head(decay_gating_state, inputs_d, positions, frozen_encoder_old, offset)

                for arm in ARMS:
                    part = parts[arm]
                    state = part.branch(history)
                    if task == "C":
                        pred = part.heads["C"](state, history, inputs_d, positions, old_decay_gating, offset)
                    else:
                        pred = part.heads[task](state, history, inputs_d, positions, old_decay_gating)
                    loss = compute_task_loss(pred, old_decay_gating, history, targets_d, task)
                    (loss / len(TASKS)).backward()
                    log[f"{arm}_{task}_loss"] = loss.detach()

            for arm in ARMS:
                nn.utils.clip_grad_norm_(parts[arm].parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            opt.step()

            # Convert detached scalar tensors to Python floats once per step
            for key in list(log):
                if isinstance(log[key], torch.Tensor):
                    val = float(log[key].cpu().item())
                    require(math.isfinite(val), f"Nonfinite {key} at step {step}")
                    log[key] = val
            logs.append(log)

            if step % cfg["checkpoint_every"] == 0 or step == steps:
                name = f"fit_{step:06d}.pt"
                v.probe.atomic_torch(folder / name, dict(
                    token=token, parts=parts.state_dict(), optimizer=opt.state_dict(),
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
                eta_min = (steps - step) / max(rate, 1e-6) / 60.0
                print(
                    f"[physics_control SOURCE] {step:4d}/{steps} ({rate:5.2f} step/s, ETA {eta_min:4.1f}m) | "
                    f"phys A={log['physics_control_phys_A_loss']:.4f} B={log['physics_control_phys_B_loss']:.4f} C={log['physics_control_phys_C_loss']:.4f} | "
                    f"full A={log['physics_control_full_A_loss']:.4f} B={log['physics_control_full_B_loss']:.4f} C={log['physics_control_full_C_loss']:.4f}",
                    flush=True,
                )

    coverage = []
    for task in TASKS:
        for car, pool_ids in sorted(data.pools[task].items()):
            coverage.append(dict(
                task=task, vehicle_id=car, distinct_windows=len(pool_ids),
                seen_windows=sum(1 for i in pool_ids if counts[task][i] > 0),
                presentations_per_arm=sum(counts[task][i] for i in pool_ids),
            ))
    train.atomic_csv(folder / "source_coverage.csv", coverage)
    train.atomic_csv(folder / "training_log.csv", logs)
    return logs


def _fast_history_predict(values, visible, original, age, times, query_times, methods=b.REGRESSION_METHODS):

    q = np.atleast_1d(query_times).astype(float)
    t_len, c_len = values.shape
    if c_len == 0 or t_len == 0:
        return b.history_predict(values, visible, original, age, times, q, methods)
    obs = np.asarray(original, dtype=bool) & np.asarray(visible, dtype=bool)
    carry0 = np.asarray(visible[0], dtype=bool) & (~np.asarray(original[0], dtype=bool))
    y_obs = np.where(obs, values, 0.0).astype(float)
    t_obs = times[:, None].astype(float) - np.where(obs, age, 0.0).astype(float)
    if not (np.isfinite(y_obs).all() and np.isfinite(t_obs).all()):
        raise ValueError("Invalid permitted history observations")
    t_masked = np.where(obs, t_obs, -np.inf)
    prev_max = np.vstack((np.full((1, c_len), -np.inf), np.maximum.accumulate(t_masked, axis=0)[:-1]))
    if np.any(obs & (t_obs <= prev_max)):
        raise ValueError("Duplicate or non-monotonic observation timestamps")
    if carry0.any():
        t0 = times[0] - age[0, carry0].astype(float)
        y0 = values[0, carry0].astype(float)
        first_obs_t = np.where(obs[:, carry0], t_obs[:, carry0], np.inf).min(axis=0)
        if not (np.isfinite(t0).all() and np.isfinite(y0).all()) or np.any(t0 > first_obs_t):
            return b.history_predict(values, visible, original, age, times, q, methods)
    res = {m: np.full((len(q), c_len), np.nan) for m in methods}
    res["source_median"][:] = 0.0
    rows = np.arange(t_len)[:, None]
    last_mask, t_last, y_last = obs.copy(), t_obs.copy(), y_obs.copy()
    if carry0.any():
        last_mask[0, carry0] = True
        t_last[0, carry0] = times[0] - age[0, carry0].astype(float)
        y_last[0, carry0] = values[0, carry0].astype(float)
    in_last = last_mask[None, :, :] & (t_last[None, :, :] <= q[:, None, None])
    avail_last = in_last.any(axis=1)
    pos_last = np.where(in_last, rows[None, :, :], 0).max(axis=1)
    res["last"][avail_last] = np.take_along_axis(y_last, pos_last, axis=0)[avail_last]
    in_obs = obs[None, :, :] & (t_obs[None, :, :] <= q[:, None, None])
    avail = in_obs.any(axis=1)
    if not avail.any():
        return res
    pos = np.where(in_obs, rows[None, :, :], 0).max(axis=1)
    t_z = np.where(obs, t_obs, 0.0)
    count = np.take_along_axis(np.cumsum(obs, axis=0), pos, axis=0)[avail]
    sy = np.take_along_axis(np.cumsum(y_obs, axis=0), pos, axis=0)[avail]
    mean = sy / count
    res["history_mean"][avail] = mean
    if "linear_trend" in res:
        sx = np.take_along_axis(np.cumsum(t_z, axis=0), pos, axis=0)[avail]
        sxx = np.take_along_axis(np.cumsum(t_z * t_z, axis=0), pos, axis=0)[avail]
        sxy = np.take_along_axis(np.cumsum(t_z * y_obs, axis=0), pos, axis=0)[avail]
        denom = sxx - sx * sx / count
        if np.any(denom[count > 1] <= 0):
            raise ValueError("Degenerate observation timestamps")
        slope = np.divide(sxy - sx * sy / count, denom, out=np.zeros(len(count)), where=count > 1)
        q_full = np.broadcast_to(q[:, None], (len(q), c_len))[avail]
        res["linear_trend"][avail] = mean + slope * (q_full - sx / count)
    return res


def _fast_derived_predictions(inputs, field, query_times):
    cells = inputs["cell_visible"]
    dense = cells.mean(axis=1) >= 0.9 if cells.shape[1] else np.zeros(len(cells), bool)
    if field == "cell_relative":
        values, visible = inputs[field], cells & dense[:, None]
        original = inputs["cell_original"] & visible
        age = inputs["cell_age_seconds"]
    else:
        values = inputs[field][:, None]
        visible = (inputs["cell_spread_visible"] & dense)[:, None]
        original = (dense & (inputs["cell_original"].mean(axis=1) >= 0.9))[:, None] if cells.shape[1] else visible.copy()
        age = np.zeros(values.shape)
    return _fast_history_predict(values, visible, original, age, inputs["elapsed_seconds"], query_times)


def _fast_statistical_predictions(ep, row, scaler, task, example):
    seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
    inputs, _ = f.make_input(
        ep, int(row["input_index_start"]), int(row["input_index_end"]), scaler,
        scenario="point" if task == "A" else "none", seed=seed, fraction=0.3,
        pack_voltage_policy="remove" if task == "A" else "keep",
    )
    if task == "C":
        p = _fast_history_predict(inputs["cell_values"], inputs["cell_visible"], inputs["cell_original"],
                                  inputs["cell_age_seconds"], inputs["elapsed_seconds"], [300.0])
        bias = _fast_derived_predictions(inputs, "cell_relative", [0.0])
        return {"current_low_voltage": -p["last"][0],
                "history_relative_bias": -bias["history_mean"][0],
                "predicted_voltage_trend": -p["linear_trend"][0]}
    methods = b.REGRESSION_METHODS[:-1] if task == "A" else b.REGRESSION_METHODS
    target_key = "a" if task == "A" else "b"
    predictions = {method: np.full(tuple(example["targets"][target_key].shape), np.nan) for method in methods}
    query = inputs["elapsed_seconds"] if task == "A" else [300.0]
    for group in ("scalar", "cell", "probe") + (("motor",) if "motor_values" in ep else ()):
        values = _fast_history_predict(
            inputs[f"{group}_values"], inputs[f"{group}_visible"], inputs[f"{group}_original"],
            inputs[f"{group}_age_seconds"], inputs["elapsed_seconds"], query, methods,
        )
        for column in range(ep[group + "_values"].shape[1]):
            if group == "scalar" and "motor_values" in ep and f.SCALAR_NAMES[column] in f.MOTOR_FIELDS:
                continue
            entity, channel = metrics_mod.slot(group, column, example["layout"])
            for method in methods:
                if task == "A":
                    predictions[method][:, entity, channel] = values[method][:, column]
                else:
                    predictions[method][entity, channel] = values[method][0, column]
    if task == "B":
        for field in ("cell_relative", "cell_spread"):
            values = _fast_derived_predictions(inputs, field, [300.0])
            for method in methods:
                if field == "cell_relative":
                    predictions[method][example["layout"]["cell"], 1] = values[method][0]
                else:
                    predictions[method][example["layout"]["pack"], 5] = values[method][0, 0]
    return predictions


def _prepare_val_chunk(ctx, car, task, chunk):
    examples, metadata, archives = [], [], {}
    for row, info in chunk:
        archives[info["file"]] = info
        ep, local = ctx.archives.bounded(row, info)
        ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], ctx.qualified[car])
        # Task B base computed on GPU inside fused forward (zero CPU protocol_base cost!).
        ex["past_base"] = torch.zeros_like(ex["targets"]["b"])
        baseline = _fast_statistical_predictions(ep, local, ctx.scaler, task, ex)
        rank = None
        if task == "C" and d.real_count(ex):
            rank = f.ranking_target(ep, int(row["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                                    ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"],
                                    ctx.settings["min_cell_fraction"])
        examples.append(ex)
        metadata.append((baseline, rank, int(row["time_block"])))
    return examples, metadata, archives


def _copy_shared_counter_meta(dst, src):
    for key in ("candidate", "labels", "common", "label_elements", "common_elements"):
        dst[key] = src[key]
    dst["label_blocks"] = set(src["label_blocks"])
    dst["common_blocks"] = set(src["common_blocks"])
    dst["method_elements"] = Counter(src["method_elements"])
    dst["method_windows"] = Counter(src["method_windows"])
    for sum_key in ("sum_abs", "sum_sq", "sum_ndcg", "sum_recall"):
        for method, val in src[sum_key].items():
            if method != "neural":
                dst[sum_key][method] = val


@torch.inference_mode()
def score_vehicle_fused(parent_decay_gating, parts, ctx, car, task, windows, ref, eval_batch=32, executor=None):

    fields = d.task_fields(car, task, ctx.qualified)
    sorted_fields = sorted(fields)
    pool = [(row, info) for row, info in windows if d.candidate(row, task)] if fields else []
    counters = {arm: defaultdict(b.new_counter) for arm in ARMS}
    arm0, other_arms = ARMS[0], ARMS[1:]
    archives = {}
    timings = []
    chunks = [pool[s:s + eval_batch] for s in range(0, len(pool), eval_batch)]
    pending = executor.submit(_prepare_val_chunk, ctx, car, task, chunks[0]) if (executor and chunks) else None

    parent_enc = parent_decay_gating["A"].encoder
    ref_add = parts[arm0]
    phys_center, phys_scale, field_avail = ref_add.phys_center, ref_add.phys_scale, ref_add.field_available
    dev = ctx.device
    key = task.lower()

    for idx, chunk in enumerate(chunks):
        if pending is not None:
            examples, metadata, arch = pending.result()
            pending = executor.submit(_prepare_val_chunk, ctx, car, task, chunks[idx + 1]) if idx + 1 < len(chunks) else None
        else:
            examples, metadata, arch = _prepare_val_chunk(ctx, car, task, chunk)
        archives.update(arch)
        inputs, _, _ = frozen_encoder.st.collate(examples)
        inputs_d = n.to_device(inputs, dev)

        _sync(dev)
        t0 = time.perf_counter()
        positions = physics_net.fixed_width.query_positions(inputs_d, task)
        latent, decay_gating_state, history = physics_net.prepare_physics_control_history(parent_enc, inputs_d, positions, phys_center, phys_scale)
        base_d = (physics_net.gpu_protocol_base(inputs_d, field_avail)[0]
                  if task == "B" else inputs_d["x"].new_zeros((len(examples), inputs_d["x"].shape[2], n.CHANNELS)))
        frozen_encoder_old = physics_net.fixed_width.parent_output(parent_decay_gating[task].parent, inputs_d, base_d, latent)
        offset = parent_decay_gating[task].parent.head.offset if task == "C" else None
        old_decay_gating = parent_decay_gating[task].head(decay_gating_state, inputs_d, positions, frozen_encoder_old, offset)
        _sync(dev)
        shared_ms = 1000.0 * (time.perf_counter() - t0)

        arm_preds, arm_ms = {}, {}
        ready_ref = None
        for arm in ARMS:
            part = parts[arm]
            _sync(dev)
            ta = time.perf_counter()
            state = part.branch(history)
            out = (part.heads["C"](state, history, inputs_d, positions, old_decay_gating, offset)
                   if task == "C" else part.heads[task](state, history, inputs_d, positions, old_decay_gating))
            _sync(dev)
            arm_ms[arm] = shared_ms + 1000.0 * (time.perf_counter() - ta)
            arm_preds[arm] = out[key].cpu().numpy()
            if task == "C" and ready_ref is None:
                ready_ref = out["prior_available"].cpu().numpy()
        timings.append(dict(vehicle_id=car, task=task, windows=len(chunk),
                            physics_control_phys_ms=arm_ms["physics_control_phys"], physics_control_full_ms=arm_ms["physics_control_full"]))

        for i, (ex, (baseline, rank, block)) in enumerate(zip(examples, metadata)):
            size = ex["inputs"]["x"].shape[1]
            if task == "C":
                cell_idx = ex["layout"]["cell"]
                ready = ready_ref[i, cell_idx]
                require(np.array_equal(ready, np.isfinite(baseline["history_relative_bias"])), "C prior availability mismatch")
            sliced = {}
            for arm in ARMS:
                pred = arm_preds[arm][i, :, :size] if task == "A" else arm_preds[arm][i, :size]
                require(np.isfinite(pred).all(), f"Nonfinite {arm}/{task} prediction")
                sliced[arm] = pred

            if task == "C":
                metrics_mod.add_ranking(counters[arm0], ex, sliced[arm0], baseline, rank, block)
                labels = ex["targets"]["c_mask"].numpy()[cell_idx]
                if labels.any():
                    base_ready = all(len(sc) and np.isfinite(sc).all() for sc in baseline.values())
                    for arm in other_arms:
                        ndcg, rec = b.tie_aware_ranking(np.asarray(sliced[arm])[cell_idx], rank["relevance"],
                                                        labels, rank["relevant_set"], rank["k"])
                        c_all = counters[arm][("low_voltage_ranking", "all_real")]
                        c_all["sum_ndcg"]["neural"] += ndcg
                        c_all["sum_recall"]["neural"] += rec
                        if base_ready:
                            c_sh = counters[arm][("low_voltage_ranking", "shared_statistical")]
                            c_sh["sum_ndcg"]["neural"] += ndcg
                            c_sh["sum_recall"]["neural"] += rec
            else:
                metrics_mod.add_regression(counters[arm0], ex, sliced[arm0], baseline, fields, ctx.scaler, block)
                target = ex["targets"][key].numpy()
                mask_raw = ex["targets"][key + "_mask"].numpy() & np.isfinite(target)
                if mask_raw.any():
                    ids = ex["targets"]["field_index"].numpy()
                    if key == "a":
                        ids = np.broadcast_to(ids, target.shape)
                    base_finite = np.ones(target.shape, dtype=bool)
                    for b_pred in baseline.values():
                        base_finite &= np.isfinite(b_pred)
                    for field in sorted_fields:
                        sel_all = mask_raw & (ids == n.FIELD_ID[field])
                        if not sel_all.any():
                            continue
                        scale = ctx.scaler["fields"][field]["scale"]
                        t_all = target[sel_all]
                        sel_com = sel_all & base_finite
                        has_com = bool(sel_com.any())
                        t_com = target[sel_com] if has_com else None
                        for arm in other_arms:
                            p_arm = sliced[arm]
                            err = (p_arm[sel_all] - t_all).astype(float) * scale
                            c_all = counters[arm][(field, "all_real")]
                            c_all["sum_abs"]["neural"] += float(np.abs(err).mean())
                            c_all["sum_sq"]["neural"] += float(np.square(err).mean())
                            if has_com:
                                err_c = (p_arm[sel_com] - t_com).astype(float) * scale
                                c_sh = counters[arm][(field, "shared_statistical")]
                                c_sh["sum_abs"]["neural"] += float(np.abs(err_c).mean())
                                c_sh["sum_sq"]["neural"] += float(np.square(err_c).mean())

    for arm in other_arms:
        for cs_key, c0 in counters[arm0].items():
            _copy_shared_counter_meta(counters[arm][cs_key], c0)

    scores = []
    for arm in ARMS:
        coverage, rows = metrics_mod.finalize(counters[arm], car, task, ctx.registered, ctx.scaler)
        frozen_encoder.transfer.check_reference(coverage, rows, *ref)
        scores.extend(dict(row, arm=arm) for row in rows if row["method"] == "neural" and row["scope"] == v.comparison.SCOPE)
    return dict(scores=scores, timings=timings, archives=list(archives.values()),
                cost=dict(vehicle_id=car, task=task, candidate_windows=len(pool)))


def load_external_validation(comparison_dir, records, provenance, bindings, cars):
    """Authenticate saved external baseline validation rows (RF/XGB/LGB/MLP/Transformer)."""
    root = Path(comparison_dir).resolve()
    config = b.read_json(root / (v.comparison.PREFIX + "_config.json"))
    report_file = root / (v.comparison.PREFIX + "_run_report.json")
    report, marker = b.read_json(report_file), b.read_json(root / "completion_state.json")
    digest = b.canonical_hash(config)
    require(
        config == report["config"]
        and digest == report["config_sha256"] == marker["config_sha256"]
        and marker["report_sha256"] == f.sha256(report_file)
        and marker["files"] == report["files"]
        and report["status"] == v.comparison.STATUS
        and report["target_used"] is False
        and config["training_roles"] == ["source"]
        and config["evaluation_roles"] == ["validation"]
        and all(config["frozen_encoder"][k] == provenance[k] for k in ("encoder_sha256", "heads_sha256", "report_sha256"))
        and all(config[k] == bindings[k] for k in control.BINDINGS),
        "External ABC comparison does not match frozen frozen_encoder/split/protocol",
    )
    name = "per_vehicle_fields.csv"
    rt.check_files(root, {name: report["files"][name]})
    available = [m for m in EXTERNAL_METHODS if m in config["models"]]
    with (root / name).open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["vehicle_id"] in cars and row["scope"] == v.comparison.SCOPE
                and row["method"] in (*available, v.comparison.CORAL)]
    result = {t: {} for t in TASKS}
    for task in TASKS:
        ref_frozen_encoder = v.table(records[task]["per_vehicle"], cars, task, "neural")
        check, _ = v.pair(ref_frozen_encoder, v.table(rows, cars, task, v.comparison.CORAL), "verify_frozen_encoder")
        require(all(row["P_minus_R"] in (0.0, None) for row in check), "External frozen_encoder scores differ")
        for method in available:
            tab = v.table(rows, cars, task, method)
            control.same_coverage(ref_frozen_encoder[0], tab[0], ("scope", "task", "field", "vehicle_id"))
            result[task][method] = tab
    return result, dict(directory=str(root), report_sha256=marker["report_sha256"],
                        per_vehicle_fields_sha256=report["files"][name], methods=available)


def evaluate_all_validation(parent_decay_gating, parts, ctx, records, ref_tables, cfg, out):
    """Run strictly validation-only fused 2-arm evaluation and produce paired reports."""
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
                    lambda: score_vehicle_fused(parent_decay_gating, parts, ctx, car, task, windows, ref, eval_batch, val_pool),
                )
                scores.extend(result["scores"])
                timings.extend(result["timings"])
            if i == 1 or i % 10 == 0 or i == len(cars):
                print(f"[physics_control VALIDATION] {i:3d}/{len(cars)} {car}", flush=True)

    train.atomic_csv(out / "scored_fields.csv", scores)
    train.atomic_csv(out / "batch_timings.csv", timings)

    rows = r.read_csv(out / "scored_fields.csv")
    arm_tables = {
        task: {arm: v.table([row for row in rows if row["arm"] == arm], car_set, task, "neural") for arm in ARMS}
        for task in TASKS
    }

    all_fields, all_cars = [], []
    for task in TASKS:
        pairs_to_run = [("physics_control_full_vs_physics_control_phys", arm_tables[task]["physics_control_full"], arm_tables[task]["physics_control_phys"])]
        for arm in ARMS:
            for ref_name in ("decay_gating", "frozen_encoder"):
                if ref_name in ref_tables[task]:
                    pairs_to_run.append((f"{arm}_vs_{ref_name}", arm_tables[task][arm], ref_tables[task][ref_name]))
        ext_targets = {"A": ("random_forest", "xgboost", "lightgbm"), "B": ("mlp",), "C": ("transformer",)}[task]
        for arm in ARMS:
            for ext_name in ext_targets:
                if ext_name in ref_tables[task]:
                    pairs_to_run.append((f"{arm}_vs_{ext_name}", arm_tables[task][arm], ref_tables[task][ext_name]))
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
        row["physics_control_phys_win_per_s"] = total_w * 1000.0 / max(sum(t["physics_control_phys_ms"] for t in t_rows), 1e-6)
        row["physics_control_full_win_per_s"] = total_w * 1000.0 / max(sum(t["physics_control_full_ms"] for t in t_rows), 1e-6)
        row["physics_control_phys_p50_ms"] = float(np.median([t["physics_control_phys_ms"] for t in full_b])) if full_b else None
        row["physics_control_full_p50_ms"] = float(np.median([t["physics_control_full_ms"] for t in full_b])) if full_b else None

    train.atomic_csv(out / "comparison_fields.csv", all_fields)
    train.atomic_csv(out / "comparison_per_vehicle.csv", all_cars)
    train.atomic_csv(out / "comparison_summary.csv", summary)

    # Field-level breakdown for Task A & B (especially motor_torque, speed, motor_speed, pack_current, cell)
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


def export_arms(parts, out, cfg, token):
    exports = {}
    for arm in ARMS:
        folder = out / arm
        folder.mkdir(exist_ok=True)
        part = parts[arm]
        part.requires_grad_(False).eval()
        identity = dict(
            encoder_version=physics_net.VERSION,
            parent_encoder_version=physics_net.PARENT_VERSION,
            variant=arm,
            parent_decay_gating_dir=cfg["seed17_dir"],
            parent_decay_gating_exports=cfg["decay_gating_exports"],
            adaptation_seed=cfg["adaptation_seed"],
            config_sha256=token,
        )
        enc_sha = v.export_module(part.branch, folder / "physics_features.pt", identity)
        heads_sha = v.export_module(part.heads, folder / "heads_physics_control.pt", dict(identity, encoder_sha256=enc_sha))
        buf_path = folder / "scaler_buffers.pt"
        v.probe.atomic_torch(buf_path, dict(
            identity=identity,
            phys_center=part.phys_center.detach().cpu(),
            phys_scale=part.phys_scale.detach().cpu(),
            field_available=part.field_available.detach().cpu(),
        ))
        exports[arm] = dict(
            encoder_sha256=enc_sha,
            heads_sha256=heads_sha,
            scaler_buffers_sha256=f.sha256(buf_path),
            new_encoder_params=sum(p.numel() for p in part.branch.parameters()),
            new_head_params=sum(p.numel() for p in part.heads.parameters()),
            total_new_params=sum(p.numel() for p in part.parameters()),
            new_weights_kb=(
                (folder / "physics_features.pt").stat().st_size + (folder / "heads_physics_control.pt").stat().st_size
            ) / 1024.0,
        )
    return exports


def load_physics_control_bundle(directory, variant="physics_control_full", device="cpu"):

    require(variant in ARMS, f"Unknown physics_control variant: {variant}")
    root = Path(directory).resolve()
    report = control.completed_input(root, PREFIX, STATUS)
    cfg = report["config"]
    control.check_code(cfg)
    parent_decay_gating, _, _ = load_frozen_decay_gating(cfg["seed17_dir"], device)
    part = physics_net.PhysicsAdapters(variant=variant).to(device)
    bufs = torch.load(root / variant / "scaler_buffers.pt", map_location=device, weights_only=True)
    part.phys_center.copy_(bufs["phys_center"])
    part.phys_scale.copy_(bufs["phys_scale"])
    part.field_available.copy_(bufs["field_available"])
    exp = report["exports"][variant]
    rt.check_files(root, {
        f"{variant}/physics_features.pt": exp["encoder_sha256"],
        f"{variant}/heads_physics_control.pt": exp["heads_sha256"],
        f"{variant}/scaler_buffers.pt": exp["scaler_buffers_sha256"],
    })
    part.branch.load_state_dict(torch.load(root / variant / "physics_features.pt", map_location=device, weights_only=True)["state"], strict=True)
    part.heads.load_state_dict(torch.load(root / variant / "heads_physics_control.pt", map_location=device, weights_only=True)["state"], strict=True)
    bundle = physics_net.make_bundle(parent_decay_gating, part)
    return {t: m.requires_grad_(False).eval() for t, m in bundle.items()}


def format_report(cfg, exports, summary, field_breakdown, base_rows):
    lines = [
        f"CORAL physics_control Paired Validation Ablation | steps={cfg['settings']['steps']} | batch={cfg['settings']['batch_size']} | "
        f"source={len(cfg['inventory']['source_vehicles'])} | val={len(cfg['inventory']['validation_vehicles'])} | target_used=False",
        "PARAMS: " + " | ".join(
            f"{arm}: {exports[arm]['total_new_params']} params ({exports[arm]['new_weights_kb']:.1f} KB)"
            for arm in ARMS
        ),
        "GPU_PROTOCOL_BASE: " + (
            f"max_abs_diff={max(x['max_abs_diff'] for x in base_rows):.2e} | "
            f"mean_cpu={np.mean([x['cpu_ms'] for x in base_rows]):.2f}ms vs mean_gpu={np.mean([x['gpu_ms'] for x in base_rows]):.2f}ms"
        ),
        "",
        "=== OVERALL PAIRED SUMMARY (validation only; positive benefit = left better) ===",
        "task metric comparison vehicles left right benefit lower95 upper95 wins losses",
    ]
    for row in summary:
        lines.append(" ".join(str(row[k]) for k in (
            "task", "metric", "comparison", "vehicles_scored", "left_macro", "right_macro",
            "benefit", "vehicle_interval_lower", "vehicle_interval_upper", "better_vehicles", "worse_vehicles",
        )))
    lines += [
        "",
        "=== KEY TRANSIENT & CELL FIELD BREAKDOWN ===",
        "task comparison field vehicles left right benefit wins losses",
    ]
    focus_fields = {"motor_torque", "speed", "motor_speed", "pack_current", "cell"}
    focus_comps = {
        "physics_control_full_vs_physics_control_phys", "physics_control_full_vs_decay_gating", "physics_control_phys_vs_decay_gating",
        "physics_control_full_vs_random_forest", "physics_control_phys_vs_random_forest",
        "physics_control_full_vs_xgboost", "physics_control_full_vs_mlp", "physics_control_phys_vs_mlp",
    }
    for row in field_breakdown:
        if row["field"] in focus_fields and row["comparison"] in focus_comps:
            lines.append(
                f"{row['task']} {row['comparison']} {row['field']} {row['vehicles']} "
                f"{row['left_mean']:.5f} {row['right_mean']:.5f} {row['benefit']:+.5f} {row['wins']} {row['losses']}"
            )
    return "\n".join(lines) + "\n"


def run(args):
    seed17_dir = args.seed17_dir.resolve()
    out_dir = args.output_dir.resolve()
    require(seed17_dir != out_dir and seed17_dir not in out_dir.parents and out_dir not in seed17_dir.parents,
            "Output directory overlaps parent decay_gating seed17 directory")
    require(args.steps > 0 and args.batch_size > 0 and args.checkpoint_every > 0 and args.learning_rate > 0,
            "Invalid training hyperparameters")
    _configure_cuda_perf(args.device)

    parent_decay_gating, ref_decay_gating, parent_fixed_width = load_frozen_decay_gating(seed17_dir, args.device)
    old_decay_gating = ref_decay_gating["config"]
    old_fixed_width = parent_fixed_width["config"]

    comp_dir = args.comparison_dir.resolve() if args.comparison_dir else (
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
            "physics_control data, scaler, or frozen_encoder lineage differs from frozen decay_gating")

    cars = set(ctx.pilot["validation_vehicles"])
    ref_tables = {t: {"frozen_encoder": v.table(records[t]["per_vehicle"], cars, t, "neural")} for t in TASKS}

    decay_gating_rows = [row for row in r.read_csv(seed17_dir / "scored_fields.csv") if row["arm"] == "fixed_width"]
    for t in TASKS:
        ref_tables[t]["decay_gating"] = v.table(decay_gating_rows, cars, t, "neural")
        control.same_coverage(ref_tables[t]["frozen_encoder"][0], ref_tables[t]["decay_gating"][0], ("scope", "task", "field", "vehicle_id"))

    ext_meta = None
    if comp_dir is not None and comp_dir.is_dir():
        ext_tables, ext_meta = load_external_validation(comp_dir, records, cfg["frozen_encoder"], cfg, cars)
        for t in TASKS:
            ref_tables[t].update(ext_tables[t])

    cfg["settings"].update(
        steps=args.steps, batch_size=args.batch_size, accumulation=1, seed=args.seed,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_fraction=0.05, checkpoint_every=args.checkpoint_every,
    )
    cfg.update(
        version=VERSION,
        encoder_version=physics_net.VERSION,
        parent_encoder_version=physics_net.PARENT_VERSION,
        variants=list(ARMS),
        primary_variant="physics_control_full",
        seed17_dir=str(seed17_dir),
        seed17_report_sha256=f.sha256(seed17_dir / (pair32.pair.PREFIX + "_run_report.json")),
        decay_gating_exports=ref_decay_gating["exports"]["fixed_width"],
        external_comparison=ext_meta,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        slow_B_anchor_weight=SLOW_B_ANCHOR,
        eval_batch_size=args.eval_batch_size,
        cars_per_batch=args.cars_per_batch,
        workers=args.workers,
        example_cache_mib=args.example_cache_mib,
        training_roles=["source"],
        evaluation_roles=["validation"],
        target_used=False,
        gpu_vectorized_protocol_base=True,
    )
    for mod in (physics_net, pair32, pair32.pair, sys.modules[__name__]):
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
                f"[physics_control] device={ctx.device} | source={len(ctx.pilot['source_vehicles'])} | "
                f"validation={len(ctx.pilot['validation_vehicles'])} | steps={args.steps} | "
                f"batch={args.batch_size} | arms={list(ARMS)} | target_used=False",
                flush=True,
            )
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            if torch.device(ctx.device).type == "cuda":
                torch.cuda.manual_seed_all(args.seed)

            data = FastPhysicsSourceData(ctx, cache_mib=args.example_cache_mib)
            parts, bundles = initialize_arms(parent_decay_gating, ctx.scaler, args.seed, ctx.device)
            base_rows, _ = verify_gpu_protocol_base_and_zero(parent_decay_gating, bundles, data, ctx, out)
            fit_paired(parent_decay_gating, parts, data, ctx, cfg, out)
            exports = export_arms(parts, out, cfg, token)
            # Post-train exact B/C reuse check on trained weights
            b_ex = bc.base.temporal.fixed_examples(data, "B")[0]
            b_in, _, _ = frozen_encoder.st.collate([b_ex])
            bc_reuse = {arm: physics_net.verify_bc_reuse(bundles[arm], n.to_device(b_in, ctx.device)) for arm in ARMS}
            f.atomic_json(out / "bc_reuse_check.json", bc_reuse)

            summary, field_breakdown = evaluate_all_validation(parent_decay_gating, parts, ctx, records, ref_tables, cfg, out)
            text = format_report(cfg, exports, summary, field_breakdown, base_rows)
            (out / "summary_report.txt").write_text(text, encoding="utf-8")
            report = dict(
                status=STATUS, config=cfg, config_sha256=token, exports=exports,
                bc_reuse=bc_reuse, gpu_protocol_base=base_rows,
                comparisons=summary, target_used=False,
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
                     help="New output directory for physics_control paired ablation")
    cli.add_argument("--comparison-dir", type=Path, default=None,
                     help="Completed external baseline directory (auto-detected from fixed_width parent if omitted)")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--source-vehicles", type=int, default=0, help="0 = all 374 frozen source vehicles")
    cli.add_argument("--validation-vehicles", type=int, default=0, help="0 = all 125 frozen validation vehicles")
    cli.add_argument("--steps", type=int, default=2000)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--cars-per-batch", type=int, default=8)
    cli.add_argument("--eval-batch-size", type=int, default=32)
    cli.add_argument("--learning-rate", type=float, default=1e-3)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--checkpoint-every", type=int, default=100)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--example-cache-mib", type=int, default=2048)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
