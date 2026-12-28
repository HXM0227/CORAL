#!/usr/bin/env python3
"""Execute multi-task requests with caching and width-aware batching."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing, nullcontext
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import sampling_keys as sampling
import heapq
import io
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import threading
import time
import warnings

import numpy as np
import torch

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    def threadpool_limits(limits=None):
        return nullcontext()

import b_readout
import coral_model as coral_net
import train_coral as coral_training
import evaluate_coral
import evaluation_protocol as evaluation


abc, b, d, f, r, rt, require = evaluation.abc, evaluation.b, evaluation.d, evaluation.f, evaluation.art.r, evaluation.abc.rt, evaluation.require
n = abc.n
PREFIX = "serving"
STATUS = "complete_serving_engine"
VERSION = "CORAL-serving_engine"
MIB = 1024 ** 2

WIDTH_GROUP_SPECS = (
    (0, "B0_sys(<=10)", 0, 10),
    (1, "B1_compact(11-140)", 11, 140),
    (2, "B2_mid(141-180)", 141, 180),
    (3, "B3_large(>180)", 181, 10**9),
)
WIDTH_GROUP_NAMES = {bid: name for bid, name, _, _ in WIDTH_GROUP_SPECS}
DEFAULT_SPECIALISTS = {"A": "random_forest", "B": "mlp", "C": "transformer"}
SKLEARN_PARALLEL_FILTER = "ignore::UserWarning:sklearn.utils.parallel"


def width_group_id_for_width(entity_width: int) -> int:
    w = int(entity_width)
    for bid, _, lo, hi in WIDTH_GROUP_SPECS:
        if lo <= w <= hi:
            return bid
    return 3


def configure_warning_hygiene():
    warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\.parallel.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    existing = os.environ.get("PYTHONWARNINGS", "").strip()
    parts = [item.strip() for item in existing.split(",") if item.strip()] if existing else []
    if SKLEARN_PARALLEL_FILTER not in parts:
        parts.append(SKLEARN_PARALLEL_FILTER)
        os.environ["PYTHONWARNINGS"] = ",".join(parts)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class ServingRequest:
    request_id: int
    vehicle_id: str
    window_id: str
    episode_id: str
    cutoff_ns: int
    cell_count: int
    probe_count: int
    motor_count: int
    entity_width: int
    width_group_id: int
    tasks: tuple           # subset of ("A", "B", "C"), non-empty
    query_type: str        # e.g. "ABC", "BC", "A", "B", "AB"
    archive_sha256: str


# 1. Hardware Resource Sampler & Anti-Throttling Thermal/Power Drift Probe


class ResourceMonitor:
    """Measure process RSS peak (10ms polling) and CUDA peak allocated/reserved memory."""

    def __init__(self, device):
        self.device = device
        self.row = {}

    def _rss(self):
        if psutil is not None:
            return int(self._proc.memory_info().rss)
        return 0

    def __enter__(self):
        sync_device(self.device)
        self._proc = psutil.Process() if psutil is not None else None
        self.rss_before = self._rss()
        self.rss_peak = self.rss_before
        self._stop = threading.Event()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self._proc is not None:
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        else:
            self._thread = None
        return self

    def _sample(self):
        while not self._stop.wait(0.01):
            self.rss_peak = max(self.rss_peak, self._rss())

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        rss_after = self._rss()
        cuda = self.device.type == "cuda"
        self.row = dict(
            rss_before_mib=self.rss_before / MIB,
            rss_peak_mib=max(self.rss_peak, rss_after) / MIB,
            rss_after_mib=rss_after / MIB,
            cuda_peak_allocated_mib=(torch.cuda.max_memory_allocated(self.device) / MIB) if cuda else None,
            cuda_peak_reserved_mib=(torch.cuda.max_memory_reserved(self.device) / MIB) if cuda else None,
        )


def sample_hardware_operating_data(device):
    """Best-effort snapshot of CPU frequency/load and NVIDIA GPU temp/power/clocks."""
    snap = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        cpu_freq_mhz=None,
        cpu_percent=None,
        gpu_temp_c=None,
        gpu_power_w=None,
        gpu_sm_clock_mhz=None,
    )
    if psutil is not None:
        try:
            freq = psutil.cpu_freq()
            if freq is not None:
                snap["cpu_freq_mhz"] = float(freq.current)
        except Exception:
            pass
        try:
            snap["cpu_percent"] = float(psutil.cpu_percent(interval=None))
        except Exception:
            pass
    if device.type == "cuda":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.current.sm",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=2.0, text=True,
            ).strip().splitlines()
            if out:
                parts = [p.strip() for p in out[0].split(",")]
                if len(parts) >= 3:
                    snap["gpu_temp_c"] = float(parts[0]) if parts[0] not in ("", "N/A") else None
                    snap["gpu_power_w"] = float(parts[1]) if parts[1] not in ("", "N/A") else None
                    snap["gpu_sm_clock_mhz"] = float(parts[2]) if parts[2] not in ("", "N/A") else None
        except Exception:
            pass
    return snap


@torch.inference_mode()
def run_anchor_probe(bundle, anchor_batch, device, reps=5):
    """Fixed anchor forward pass to detect Windows sleep/thermal/CPU throttling drift (>10%)."""
    collated = n.to_device(anchor_batch, device)
    enc_coral = bundle["B"].encoder
    pos = coral_net.fixed_width.query_positions(collated, "B")
    # Warm 1 step then time `reps` passes
    _ = enc_coral(collated, pos)
    sync_device(device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = enc_coral(collated, pos)
        sync_device(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


# 2. Causal Replay Inputs, Bounded LRU Cache & Multi-Tenant Workload Builder


def causal_span(episode, cutoff_ns):
    end = np.searchsorted(episode["raw_time_ns"], cutoff_ns, side="right")
    return {key: value[:end] if f.row_array(key) else value for key, value in episode.items()}


def encode_history(ep, row, scaler, kind):
    masked = (kind == "masked")
    seed = int(hashlib.sha256(row["window_id"].encode("utf-8")).hexdigest()[:8], 16)
    allowed, _ = f.make_input(
        ep, int(row["input_index_start"]), int(row["input_index_end"]), scaler,
        scenario="point" if masked else "none", seed=seed, fraction=0.3,
        pack_voltage_policy="remove" if masked else "keep",
    )
    inputs, layout, fields = n.encode_inputs(allowed)
    return dict(inputs=inputs, layout=layout, fields=fields)


def assign_multitenant_query(window_id: str, has_cells: bool, avail_tasks: set, seed: int):
    """Deterministically assign realistic multi-tenant query type respecting vehicle capability."""
    h = int(hashlib.sha256(f"{sampling.QUERY}{seed}:{window_id}".encode("utf-8")).hexdigest()[:8], 16)
    u = (h % 10000) / 10000.0
    if has_cells and {"A", "B", "C"} <= avail_tasks:
        # 40% ABC, 30% BC, 20% A, 10% B
        if u < 0.40:
            return ("A", "B", "C"), "ABC"
        if u < 0.70:
            return ("B", "C"), "BC"
        if u < 0.90:
            return ("A",), "A"
        return ("B",), "B"
    # Cell-less (B0) or partial-task vehicles: 50% AB, 25% A, 25% B (restricted to avail_tasks)
    if {"A", "B"} <= avail_tasks:
        if u < 0.50:
            return ("A", "B"), "AB"
        if u < 0.75:
            return ("A",), "A"
        return ("B",), "B"
    if "B" in avail_tasks:
        return ("B",), "B"
    if "A" in avail_tasks:
        return ("A",), "A"
    return tuple(sorted(avail_tasks)), "".join(sorted(avail_tasks))


def build_serving_workload(ctx, db, cars, windows_per_vehicle, selection_seed, pure_abc=False):


    requests = []
    width_group_car_counts = Counter()
    for car in sorted(cars):
        rows = list(d.window_rows(db, car))
        if not rows:
            continue
        # Select candidates where at least B or A is candidate (prefer joint A+B+C when available)
        joint_abc = [(row, ep) for row, ep in rows if all(d.candidate(row, t) for t in ("A", "B", "C"))]
        joint_ab = [(row, ep) for row, ep in rows if d.candidate(row, "A") and d.candidate(row, "B")]
        any_ab = [(row, ep) for row, ep in rows if d.candidate(row, "B") or d.candidate(row, "A")]
        if pure_abc:
            pool = joint_abc
        else:
            pool = joint_abc if len(joint_abc) >= windows_per_vehicle else (
                joint_ab if len(joint_ab) >= windows_per_vehicle else any_ab
            )
        if not pool:
            continue
        # Round-robin stratified across time blocks for deterministic coverage
        by_block = defaultdict(list)
        for row, info in pool:
            key = hashlib.sha256(f"{sampling.SELECTION}{selection_seed}:{car}:{row['window_id']}".encode("utf-8")).hexdigest()
            by_block[int(row["time_block"])].append((key, row, info))
        for blk in by_block:
            by_block[blk].sort(key=lambda item: item[0])
        blocks = sorted(by_block)
        chosen = []
        pos = {blk: 0 for blk in blocks}
        while len(chosen) < windows_per_vehicle:
            progressed = False
            for blk in blocks:
                if pos[blk] < len(by_block[blk]):
                    _, row, info = by_block[blk][pos[blk]]
                    pos[blk] += 1
                    chosen.append((row, info))
                    progressed = True
                    if len(chosen) >= windows_per_vehicle:
                        break
            if not progressed:
                break

        car_seen_width_group = None
        ep_schema_cache = {}
        for row, info in chosen:
            eid = row["episode_id"]
            if eid not in ep_schema_cache:
                ep, _ = ctx.archives.bounded(row, info)
                has_motor_group = "motor_values" in ep
                ep_schema_cache[eid] = (
                    int(ep["cell_values"].shape[1]),
                    int(ep["probe_values"].shape[1]),
                    len(ep["motor_ids"]) if has_motor_group else 1,
                )
            actual_cell, actual_probe, actual_motor = ep_schema_cache[eid]
            entity_width = actual_cell + actual_probe + actual_motor + 2
            bid = width_group_id_for_width(entity_width)
            car_seen_width_group = bid

            avail_tasks = set()
            if d.candidate(row, "A"):
                avail_tasks.add("A")
            if d.candidate(row, "B"):
                avail_tasks.add("B")
            if actual_cell > 0 and d.candidate(row, "C"):
                avail_tasks.add("C")
            if not avail_tasks:
                avail_tasks.add("B")

            if pure_abc:
                tasks, qtype = ("A", "B", "C"), "ABC"
            else:
                tasks, qtype = assign_multitenant_query(row["window_id"], actual_cell > 0, avail_tasks, selection_seed)

            requests.append(ServingRequest(
                request_id=0,
                vehicle_id=car,
                window_id=row["window_id"],
                episode_id=row["episode_id"],
                cutoff_ns=int(row["input_end_ns"]),
                cell_count=actual_cell,
                probe_count=actual_probe,
                motor_count=actual_motor,
                entity_width=entity_width,
                width_group_id=bid,
                tasks=tasks,
                query_type=qtype,
                archive_sha256=info["sha256"],
            ))
        if car_seen_width_group is not None:
            width_group_car_counts[car_seen_width_group] += 1

    require(requests, "No valid SERVING requests selected")
    # Interleave across vehicles in realistic asynchronous cloud arrival order.
    requests.sort(key=lambda req: (
        hashlib.sha256(f"{sampling.ARRIVAL}{selection_seed}:{req.window_id}".encode("utf-8")).hexdigest(),
        req.window_id,
    ))
    indexed = [
        ServingRequest(
            request_id=idx,
            vehicle_id=req.vehicle_id,
            window_id=req.window_id,
            episode_id=req.episode_id,
            cutoff_ns=req.cutoff_ns,
            cell_count=req.cell_count,
            probe_count=req.probe_count,
            motor_count=req.motor_count,
            entity_width=req.entity_width,
            width_group_id=req.width_group_id,
            tasks=req.tasks,
            query_type=req.query_type,
            archive_sha256=req.archive_sha256,
        )
        for idx, req in enumerate(requests)
    ]
    return indexed, dict(width_group_car_counts)


class ArchiveReader(d.Archives):
    def __init__(self, root, capacity, counters):
        super().__init__(root, capacity)
        self.counters = counters

    def get(self, episode):
        path = self.verify(episode)
        value = self.cache.get(path)
        if value is not None:
            self.counters["archive_hits"] += 1
            return value
        self.counters["archive_reads"] += 1
        return self.cache.put(path, f.open_episode(path))


class ServingInputPipeline:
    """Bounded LRU input pipeline supporting both uncached (P0/P1/P2) and cached (P0_c/P3/P4) modes."""

    LOOKUP = ("SELECT w.row_json, e.row_json FROM windows w JOIN episodes e "
              "ON w.episode = e.episode_id WHERE w.window_id = ?")

    def __init__(self, ctx, db, archive_bytes, feature_bytes):
        self.ctx = ctx
        self.db = db
        self.counts = Counter()
        self.archives = ArchiveReader(ctx.data_dir, archive_bytes, self.counts)
        self.features = d.ByteLRU(feature_bytes)
        self.feature_enabled = feature_bytes > 0
        self._row_cache = {}

    def _lookup(self, req: ServingRequest):
        cached = self._row_cache.get(req.window_id)
        if cached is not None:
            return cached
        raw = self.db.execute(self.LOOKUP, (req.window_id,)).fetchone()
        require(raw is not None, f"Missing SERVING window: {req.window_id}")
        row, episode = map(json.loads, raw)
        require(episode["sha256"] == req.archive_sha256, f"Archive SHA changed: {req.window_id}")
        self._row_cache[req.window_id] = (row, episode)
        return row, episode

    def prepare_batch(self, batch, *, need_cpu_b_history=False, share_window_read=True):
        """Materialize required causal input tensors for a mixed multi-tenant batch."""
        out_masked = {}
        out_visible = {}
        out_b_hist = {}
        for pos_i, req in enumerate(batch):
            need_a = "A" in req.tasks
            need_bc = ("B" in req.tasks) or ("C" in req.tasks)
            need_bh = need_cpu_b_history and ("B" in req.tasks)
            kinds = []
            if need_a:
                kinds.append("masked")
            if need_bc:
                kinds.append("visible")
            if need_bh:
                kinds.append("b_history")

            ep, local_row = None, None
            for kind in kinds:
                key = (req.window_id, kind)
                val = self.features.get(key) if self.feature_enabled else None
                if val is not None:
                    self.counts["feature_hits"] += 1
                else:
                    if self.feature_enabled:
                        self.counts["feature_misses"] += 1
                    if ep is None or not share_window_read:
                        row, info = self._lookup(req)
                        ep, local_row = self.archives.bounded(row, info)
                        ep = causal_span(ep, req.cutoff_ns)
                        self.counts["window_reads"] += 1
                    if kind == "b_history":
                        val = b_readout.protocol_base(ep, local_row, self.ctx.scaler)[0]
                        self.counts["b_history_builds"] += 1
                    else:
                        val = encode_history(ep, local_row, self.ctx.scaler, kind)
                        self.counts["causal_input_builds"] += 1
                    if self.feature_enabled:
                        self.features.put(key, val)
                if kind == "masked":
                    out_masked[pos_i] = val
                elif kind == "visible":
                    out_visible[pos_i] = val
                elif kind == "b_history":
                    out_b_hist[pos_i] = val
        return dict(masked=out_masked, visible=out_visible, b_history=out_b_hist)


def pad_cpu_b_history(entries, device):
    max_e = max(len(arr) for arr in entries)
    buf = np.zeros((len(entries), max_e, n.CHANNELS), dtype=np.float32)
    for idx, arr in enumerate(entries):
        buf[idx, :len(arr)] = arr
    return torch.from_numpy(buf).to(device)


def record_padding(items, counters):
    if not items:
        return
    widths = [int(it["inputs"]["x"].shape[1]) for it in items]
    counters["active_entities"] += sum(widths)
    counters["padded_entities"] += len(widths) * max(widths)
    counters["gpu_batches"] += 1


def forward_coral_a_canonical(model_a, coll_a):


    pos = coral_net.fixed_width.query_positions(coll_a, "A")
    if pos.numel() == 0 or int(pos[0].item()) != 0:
        zero = torch.zeros(1, device=pos.device, dtype=pos.dtype)
        pos = torch.cat((zero, pos), dim=0)
    latent, decay_gating_s, hist, state = model_a.encoder(coll_a, pos)
    frozen_encoder_old = coral_net.fixed_width.parent_output(model_a.parent.parent, coll_a, None, latent)
    old_decay_gating = model_a.parent.head(decay_gating_s, coll_a, pos, frozen_encoder_old, None)
    return model_a.head(state, hist, coll_a, pos, old_decay_gating)["a"]


@torch.inference_mode()
def execute_coral_batch(batch, prepared, bundle, device, *, shared_bc=True, use_gpu_base=True, counters=None):


    if counters is None:
        counters = Counter()
    results = {i: {} for i in range(len(batch))}


    idx_a = [i for i, req in enumerate(batch) if "A" in req.tasks]
    if idx_a:
        items_a = [prepared["masked"][i] for i in idx_a]
        record_padding(items_a, counters)
        coll_a = n.to_device(abc.train_support_encoder.collate_inputs(items_a), device)
        out_a = forward_coral_a_canonical(bundle["A"], coll_a).detach().float().cpu().numpy()
        counters["coral_encoder_calls"] += 1
        counters["coral_encoded_windows"] += len(idx_a)
        for k, i in enumerate(idx_a):
            e_i = items_a[k]["inputs"]["x"].shape[1]
            results[i]["A"] = out_a[k, :, :e_i]


    idx_b = [i for i, req in enumerate(batch) if "B" in req.tasks]
    idx_c = [i for i, req in enumerate(batch) if "C" in req.tasks]

    if not shared_bc:
        # P1 naive: separate encoder forward for B and C.
        if idx_b:
            items_b = [prepared["visible"][i] for i in idx_b]
            record_padding(items_b, counters)
            coll_b = n.to_device(abc.train_support_encoder.collate_inputs(items_b), device)
            base_b = None if use_gpu_base else pad_cpu_b_history([prepared["b_history"][i] for i in idx_b], device)
            out_b = bundle["B"](coll_b, base=base_b)["b"].detach().float().cpu().numpy()
            counters["coral_encoder_calls"] += 1
            counters["coral_encoded_windows"] += len(idx_b)
            for k, i in enumerate(idx_b):
                e_i = items_b[k]["inputs"]["x"].shape[1]
                results[i]["B"] = out_b[k, :e_i]
        if idx_c:
            items_c = [prepared["visible"][i] for i in idx_c]
            record_padding(items_c, counters)
            coll_c = n.to_device(abc.train_support_encoder.collate_inputs(items_c), device)
            out_c = bundle["C"](coll_c)["c"].detach().float().cpu().numpy()
            counters["coral_encoder_calls"] += 1
            counters["coral_encoded_windows"] += len(idx_c)
            for k, i in enumerate(idx_c):
                e_i = items_c[k]["inputs"]["x"].shape[1]
                results[i]["C"] = out_c[k, :e_i]
    else:

        idx_bc = sorted(set(idx_b) | set(idx_c))
        if idx_bc:
            items_bc = [prepared["visible"][i] for i in idx_bc]
            record_padding(items_bc, counters)
            coll_bc = n.to_device(abc.train_support_encoder.collate_inputs(items_bc), device)
            enc_coral = bundle["B"].encoder
            pos = coral_net.fixed_width.query_positions(coll_bc, "B")
            latent, decay_gating_s, hist, state = enc_coral(coll_bc, pos)
            counters["coral_encoder_calls"] += 1
            counters["coral_encoded_windows"] += len(idx_bc)
            counters["coral_encoder_reuses"] += len(set(idx_b) & set(idx_c))

            pos_map = {orig_i: k for k, orig_i in enumerate(idx_bc)}
            if idx_b:
                if use_gpu_base:
                    base_bc, _ = coral_net.gpu_protocol_base(coll_bc, enc_coral.additions.field_available)
                else:
                    # Fallback CPU base aligned to idx_bc
                    e_max = coll_bc["entity_exists"].shape[1]
                    base_np = np.zeros((len(idx_bc), e_max, n.CHANNELS), dtype=np.float32)
                    for orig_i in idx_b:
                        k = pos_map[orig_i]
                        arr = prepared["b_history"][orig_i]
                        base_np[k, :len(arr)] = arr
                    base_bc = torch.from_numpy(base_np).to(device)
                frozen_encoder_b = coral_net.fixed_width.parent_output(bundle["B"].parent.parent, coll_bc, base_bc, latent)
                decay_gating_b = bundle["B"].parent.head(decay_gating_s, coll_bc, pos, frozen_encoder_b, None)
                out_b = bundle["B"].head(state, hist, coll_bc, pos, decay_gating_b)["b"].detach().float().cpu().numpy()
                for orig_i in idx_b:
                    k = pos_map[orig_i]
                    e_i = items_bc[k]["inputs"]["x"].shape[1]
                    results[orig_i]["B"] = out_b[k, :e_i]
            if idx_c:
                frozen_encoder_c = coral_net.fixed_width.parent_output(bundle["C"].parent.parent, coll_bc, None, latent)
                off = bundle["C"].parent.parent.head.offset
                decay_gating_c = bundle["C"].parent.head(decay_gating_s, coll_bc, pos, frozen_encoder_c, off)
                out_c = bundle["C"].head(state, hist, coll_bc, pos, decay_gating_c, off)["c"].detach().float().cpu().numpy()
                for orig_i in idx_c:
                    k = pos_map[orig_i]
                    e_i = items_bc[k]["inputs"]["x"].shape[1]
                    results[orig_i]["C"] = out_c[k, :e_i]
    return results


@torch.inference_mode()
def execute_specialists_batch(batch, prepared, specialists, device, threads, counters=None):
    """Execute P0 external 3-specialist engine (A=RF, B=MLP, C=Transformer) independently."""
    if counters is None:
        counters = Counter()
    results = {i: {} for i in range(len(batch))}
    for task, kind in (("A", "masked"), ("B", "visible"), ("C", "visible")):
        idx_t = [i for i, req in enumerate(batch) if task in req.tasks]
        if not idx_t:
            continue
        items_t = [prepared[kind][i] for i in idx_t]
        tabular, neural = specialists[task]
        if neural:
            record_padding(items_t, counters)
            coll_t = n.to_device(abc.train_support_encoder.collate_inputs(items_t), device)
            model = next(iter(neural.values()))
            out_t = model(coll_t).detach().float().cpu().numpy()
            counters["specialist_calls"] += 1
            counters["specialist_windows"] += len(idx_t)
            for k, i in enumerate(idx_t):
                e_i = items_t[k]["inputs"]["x"].shape[1]
                results[i][task] = out_t[k, :, :e_i] if task == "A" else out_t[k, :e_i]
        else:
            name = next(iter(tabular))
            rows = evaluation.scoring.predict_tabular([it["inputs"] for it in items_t], task, tabular, threads)
            counters["specialist_calls"] += 1
            counters["specialist_windows"] += len(idx_t)
            for k, i in enumerate(idx_t):
                e_i = items_t[k]["inputs"]["x"].shape[1]
                arr = np.asarray(rows[k][name], dtype=np.float32)
                results[i][task] = arr[:, :e_i] if task == "A" else arr[:e_i]
    return results


def materialize_response(task, score, entry, available_fields):
    """Materialize CPU response payload (top-k indices for C; requested valid slots for A/B)."""
    inputs, fields = entry["inputs"], entry["fields"]
    exists = inputs["entity_exists"].numpy()
    if task == "C":
        cells = np.asarray(entry["layout"]["cell"], dtype=np.int64)
        cells = cells[exists[cells]]
        total = len(cells)
        count = math.ceil(0.1 * total) if total > 0 else 0
        ready = cells[np.isfinite(score[cells])] if total > 0 else np.zeros(0, dtype=np.int64)
        if count and len(ready) >= count:
            order = np.lexsort((ready, -score[ready]))[:count]
            return {"indices": ready[order], "scores": score[ready[order]]}, True, (len(ready) == total)
        return {}, False, False

    valid_field = exists[:, None] & (fields >= 0) & available_fields[fields.clip(min=0)]
    if task == "A":
        artificial = inputs["x"].numpy().reshape(*score.shape, n.FLAGS)[..., 5].astype(bool)
        requested = artificial & valid_field
    else:
        requested = valid_field
    values = score.ravel()
    indices = np.flatnonzero(requested)
    ready = indices[np.isfinite(values[indices])]
    if len(ready):
        return {"indices": ready, "values": values[ready]}, True, (len(indices) > 0 and len(ready) == len(indices))
    return {}, False, False


def finalize_batch_responses(batch, results, prepared, available_fields):
    valid_tasks = complete_tasks = valid_reqs = complete_reqs = 0
    for i, req in enumerate(batch):
        req_ok, req_full = True, True
        for task in req.tasks:
            entry = prepared["masked" if task == "A" else "visible"][i]
            _, ok, full = materialize_response(task, results[i][task], entry, available_fields)
            valid_tasks += int(ok)
            complete_tasks += int(full)
            req_ok &= ok
            req_full &= full
        valid_reqs += int(req_ok)
        complete_reqs += int(req_full)
    return dict(
        valid_tasks=valid_tasks, complete_tasks=complete_tasks,
        valid_requests=valid_reqs, complete_requests=complete_reqs,
    )


# 4. Schema-Aware Batch Schedulers (FIFO vs 4-width_group Width Scheduler + SLA)


def make_fifo_batches(requests, batch_size):
    return [requests[i:i + batch_size] for i in range(0, len(requests), batch_size)]


def make_width_aware_batches(requests, batch_size):
    """Form batches by width and flush the remaining requests at the end."""
    queues = {bid: [] for bid, _, _, _ in WIDTH_GROUP_SPECS}
    batches = []
    for req in requests:
        q = queues[req.width_group_id]
        q.append(req)
        if len(q) >= batch_size:
            batches.append(q)
            queues[req.width_group_id] = []
    # Flush partial width_groups ordered smallest-width first (eliminates head-of-line blocking)
    for bid, _, _, _ in WIDTH_GROUP_SPECS:
        if queues[bid]:
            batches.append(queues[bid])
    return batches


def generate_arrival_times_ms(n_requests: int, arrival_rate_rps: float, seed: int) -> np.ndarray:
    """Deterministic Poisson arrival timestamps (ms) for real-GPU SLA micro-batching."""
    rng = np.random.default_rng(int(hashlib.sha256(f"{sampling.POISSON}{seed}:{arrival_rate_rps}".encode()).hexdigest()[:8], 16))
    mean_inter_ms = 1000.0 / float(arrival_rate_rps)
    gaps = rng.exponential(scale=mean_inter_ms, size=n_requests)
    return np.cumsum(gaps) - gaps[0]


@torch.inference_mode()
def run_sla_streaming_replay(requests, pipe, bundle, device, available_fields, *,
                             mode: str, tau_wait_ms: float, max_batch: int,
                             arrival_rate_rps: float, seed: int):
    """Event-driven real-GPU SLA micro-batching replay comparing FIFO (P3-SLA) vs width_aware (P4-SLA).

    Arrival timestamps follow a deterministic Poisson process at `arrival_rate_rps`; every formed
    micro-batch is executed on the REAL GPU (with torch.cuda.synchronize) to obtain actual
    execution time `t_exec_ms`. Tracks exact end-to-end latency (queue + batch_wait + gpu_exec)
    overall and broken down by width group B0 through B3.
    """
    require(mode in ("fifo", "width_aware", "stream1"), f"Unknown SLA mode: {mode}")
    n_req = len(requests)
    arr_ms = generate_arrival_times_ms(n_req, arrival_rate_rps, seed)

    # Queue per lane: FIFO/stream1 uses single lane 0; width_aware uses 4 width lanes 0..3
    lane_ids = (0, 1, 2, 3) if mode == "width_aware" else (0,)
    eff_max_batch = 1 if mode == "stream1" else int(max_batch)
    eff_tau = 0.0 if mode == "stream1" else float(tau_wait_ms)
    queues = {lid: deque() for lid in lane_ids}

    def lane_for(req):
        return req.width_group_id if mode == "width_aware" else 0

    next_i = 0
    sim_now = 0.0
    counters = Counter()
    latencies_all = []
    latencies_by_width_group = defaultdict(list)
    batch_sizes_used = []
    total_gpu_ms = 0.0
    total_wall_s = 0.0

    # Quick warmup on first batch
    warm = requests[:min(eff_max_batch, n_req)]
    prep_w = pipe.prepare_batch(warm, need_cpu_b_history=False, share_window_read=True)
    _ = execute_coral_batch(warm, prep_w, bundle, device, shared_bc=True, use_gpu_base=True)
    sync_device(device)

    with ResourceMonitor(device) as mon:
        wall_t0 = time.perf_counter()
        while next_i < n_req or any(queues[l] for l in lane_ids):
            # Admitting all requests that have arrived by sim_now
            while next_i < n_req and arr_ms[next_i] <= sim_now + 1e-9:
                req = requests[next_i]
                queues[lane_for(req)].append((req, float(arr_ms[next_i])))
                next_i += 1

            # Check if any lane is ready to dispatch (full OR oldest hit tau_wait OR stream exhausted)
            ready_lane = None
            ready_priority = None
            for lid in lane_ids:
                q = queues[lid]
                if not q:
                    continue
                oldest_arr = q[0][1]
                wait_ms = sim_now - oldest_arr
                is_full = len(q) >= eff_max_batch
                is_starved = (wait_ms >= (2.0 * eff_tau - 1e-9)) if eff_tau > 0.0 else False
                is_due = wait_ms >= (eff_tau - 1e-9)
                is_drain = (next_i >= n_req)
                if is_full or is_due or is_drain:
                    if mode == "width_aware":
                        # Backlog-aware work-conserving dispatch with 2*tau starvation guard:
                        #   0: full width_group (narrowest width first -> eliminates HOL blocking)
                        #   1: starvation-guarded or drain (oldest deadline first)
                        #   2: regular due width_group (largest queue first -> avoids tiny-batch GPU starvation)
                        if is_full:
                            prio = (0, lid, oldest_arr)
                        elif is_starved or is_drain:
                            prio = (1, oldest_arr, lid)
                        else:
                            prio = (2, -len(q), oldest_arr)
                    else:
                        prio = (0 if is_full else 1, oldest_arr + eff_tau, lid)
                    if ready_priority is None or prio < ready_priority:
                        ready_priority = prio
                        ready_lane = lid

            if ready_lane is None:
                # Advance virtual clock to the earliest of next arrival or earliest SLA deadline
                next_events = []
                if next_i < n_req:
                    next_events.append(float(arr_ms[next_i]))
                for lid in lane_ids:
                    if queues[lid]:
                        next_events.append(queues[lid][0][1] + eff_tau)
                sim_now = min(next_events)
                continue

            # Pop up to eff_max_batch from ready_lane and execute on REAL GPU.
            q = queues[ready_lane]
            batch_pairs = [q.popleft() for _ in range(min(eff_max_batch, len(q)))]
            batch_reqs = [p[0] for p in batch_pairs]
            batch_sizes_used.append(len(batch_reqs))

            sync_device(device)
            t0 = time.perf_counter()
            prepared = pipe.prepare_batch(batch_reqs, need_cpu_b_history=False, share_window_read=True)
            outputs = execute_coral_batch(
                batch_reqs, prepared, bundle, device,
                shared_bc=True, use_gpu_base=True, counters=counters,
            )
            _ = finalize_batch_responses(batch_reqs, outputs, prepared, available_fields)
            sync_device(device)
            exec_ms = (time.perf_counter() - t0) * 1000.0

            total_gpu_ms += exec_ms
            sim_now += exec_ms
            for req, t_arr in batch_pairs:
                lat = sim_now - t_arr
                latencies_all.append(lat)
                latencies_by_width_group[req.width_group_id].append(lat)
        total_wall_s = time.perf_counter() - wall_t0

    act_e = counters["active_entities"]
    pad_e = counters["padded_entities"]
    pad_ratio = (pad_e / act_e) if act_e > 0 else 1.0
    lat_arr = np.asarray(latencies_all, dtype=np.float64)
    row = dict(
        mode=mode,
        plan=("P4_SLA_width_aware" if mode == "width_aware" else "P3_SLA_fifo" if mode == "fifo" else "P3_stream_b1"),
        tau_wait_ms=eff_tau,
        max_batch=eff_max_batch,
        arrival_rate_rps=float(arrival_rate_rps),
        requests=n_req,
        batches=len(batch_sizes_used),
        mean_batch_size=float(np.mean(batch_sizes_used)),
        padding_ratio=pad_ratio,
        non_pad_utilization_pct=100.0 / pad_ratio,
        achieved_rps=n_req / max(total_wall_s, 1e-9),
        total_exec_seconds=total_gpu_ms / 1000.0,
        p50_ms=float(np.percentile(lat_arr, 50)),
        p95_ms=float(np.percentile(lat_arr, 95)),
        p99_ms=float(np.percentile(lat_arr, 99)),
        mean_lat_ms=float(np.mean(lat_arr)),
        cuda_peak_allocated_mib=mon.row["cuda_peak_allocated_mib"],
        cuda_peak_reserved_mib=mon.row["cuda_peak_reserved_mib"],
        rss_peak_mib=mon.row["rss_peak_mib"],
    )
    width_group_rows = []
    for bid, bname, _, _ in WIDTH_GROUP_SPECS:
        vals = latencies_by_width_group.get(bid, [])
        if vals:
            va = np.asarray(vals, dtype=np.float64)
            width_group_rows.append(dict(
                plan=row["plan"], mode=mode, tau_wait_ms=eff_tau, arrival_rate_rps=float(arrival_rate_rps),
                width_group_id=bid, width_group_name=bname, requests=len(vals),
                p50_ms=float(np.percentile(va, 50)),
                p95_ms=float(np.percentile(va, 95)),
                p99_ms=float(np.percentile(va, 99)),
                mean_lat_ms=float(np.mean(va)),
            ))
    return row, width_group_rows


# 5. Progressive Plan Runner (P0 -> P4) with OOM Safety & Break-Even Cache


PLAN_SPECS = {
    "P0_specialists_nocache": dict(engine="specialists", cache=False, shared_bc=False, gpu_base=False, width_aware=False, share_read=False),
    "P0_specialists_cached":  dict(engine="specialists", cache=True,  shared_bc=False, gpu_base=False, width_aware=False, share_read=True),
    "P1_coral_naive":       dict(engine="coral",         cache=False, shared_bc=False, gpu_base=False, width_aware=False, share_read=False),
    "P2_multiquery_reuse":    dict(engine="coral",         cache=False, shared_bc=True,  gpu_base=True,  width_aware=False, share_read=True),
    "P3_bounded_cache":       dict(engine="coral",         cache=True,  shared_bc=True,  gpu_base=True,  width_aware=False, share_read=True),
    "P4_schema_width_aware":     dict(engine="coral",         cache=True,  shared_bc=True,  gpu_base=True,  width_aware=True,  share_read=True),
}


def run_single_plan(plan_name, workload_tag, requests, batch_size, repeats, warmup_batches,
                    ctx, db, bundle, specialists, available_fields, options,
                    shared_cache_pipe=None):
    """Benchmark one (plan, batch_size) cleanly with OOM guard, VRAM/RSS peak, and latency breakdown."""
    spec = PLAN_SPECS[plan_name]
    device = ctx.device
    batches = make_width_aware_batches(requests, batch_size) if spec["width_aware"] else make_fifo_batches(requests, batch_size)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Select input pipeline
    cache_build_s = None
    cache_bytes_used = 0
    if spec["cache"]:
        if shared_cache_pipe is not None:
            pipe = shared_cache_pipe
            cache_bytes_used = int(pipe.features.used)
        else:
            pipe = ServingInputPipeline(ctx, db, options["archive_cache_mib"] * MIB, options["input_cache_mib"] * MIB)
            t_fill = time.perf_counter()
            for batch in batches:
                pipe.prepare_batch(batch, need_cpu_b_history=False, share_window_read=True)
            cache_build_s = time.perf_counter() - t_fill
            cache_bytes_used = int(pipe.features.used)
    else:
        pipe = ServingInputPipeline(ctx, db, options["archive_cache_mib"] * MIB, 0)

    def exec_one(batch, counters):
        need_bh = (spec["engine"] == "coral" and not spec["gpu_base"])
        sync_device(device)
        t0 = time.perf_counter()
        prepared = pipe.prepare_batch(batch, need_cpu_b_history=need_bh, share_window_read=spec["share_read"])
        t1 = time.perf_counter()
        if spec["engine"] == "coral":
            outputs = execute_coral_batch(
                batch, prepared, bundle, device,
                shared_bc=spec["shared_bc"], use_gpu_base=spec["gpu_base"], counters=counters,
            )
        else:
            outputs = execute_specialists_batch(
                batch, prepared, specialists, device, options["threads"], counters=counters,
            )
        t2 = time.perf_counter()
        resp = finalize_batch_responses(batch, outputs, prepared, available_fields)
        sync_device(device)
        t3 = time.perf_counter()
        return (t3 - t0), (t1 - t0), (t2 - t1), (t3 - t2), resp

    try:
        # Warmup
        for w_i in range(min(warmup_batches, len(batches))):
            exec_one(batches[w_i % len(batches)], Counter())

        # Steady-state timed passes
        counters = Counter()
        pipe_before = pipe.counts.copy()
        batch_lat_ms = []
        full_batch_lat_ms = []
        req_lat_by_width_group = defaultdict(list)
        total_wall = total_prep = total_fwd = total_resp = 0.0
        total_reqs = total_tasks = valid_reqs = complete_reqs = valid_tasks = complete_tasks = 0

        with ResourceMonitor(device) as mon:
            for _ in range(repeats):
                for batch in batches:
                    w_s, p_s, f_s, r_s, resp = exec_one(batch, counters)
                    total_wall += w_s
                    total_prep += p_s
                    total_fwd += f_s
                    total_resp += r_s
                    ms = w_s * 1000.0
                    batch_lat_ms.append(ms)
                    if len(batch) == batch_size:
                        full_batch_lat_ms.append(ms)
                    for req in batch:
                        req_lat_by_width_group[req.width_group_id].append(ms)
                    total_reqs += len(batch)
                    total_tasks += sum(len(req.tasks) for req in batch)
                    valid_reqs += resp["valid_requests"]
                    complete_reqs += resp["complete_requests"]
                    valid_tasks += resp["valid_tasks"]
                    complete_tasks += resp["complete_tasks"]

        pipe_delta = {k: pipe.counts[k] - pipe_before[k] for k in (
            "archive_reads", "archive_hits", "window_reads", "causal_input_builds",
            "b_history_builds", "feature_hits", "feature_misses",
        )}
        act_e = counters["active_entities"]
        pad_e = counters["padded_entities"]
        pad_ratio = (pad_e / act_e) if act_e > 0 else 1.0
        lat_use = np.asarray(full_batch_lat_ms if full_batch_lat_ms else batch_lat_ms, dtype=np.float64)
        row = dict(
            workload=workload_tag,
            plan=plan_name,
            engine=spec["engine"],
            cache="on" if spec["cache"] else "off",
            width_aware=spec["width_aware"],
            shared_bc=spec["shared_bc"],
            gpu_base=spec["gpu_base"],
            batch_size=int(batch_size),
            repeats=int(repeats),
            status="OK",
            unique_requests=len(requests),
            total_requests=total_reqs,
            total_tasks=total_tasks,
            valid_request_rate=(valid_reqs / total_reqs) if total_reqs else 0.0,
            complete_task_rate=(complete_tasks / total_tasks) if total_tasks else 0.0,
            wall_seconds=total_wall,
            prepare_seconds=total_prep,
            forward_seconds=total_fwd,
            response_seconds=total_resp,
            prepare_frac=(total_prep / total_wall) if total_wall > 0 else 0.0,
            windows_per_second=(total_reqs / total_wall) if total_wall > 0 else 0.0,
            queries_per_second=(total_tasks / total_wall) if total_wall > 0 else 0.0,
            batch_p50_ms=float(np.percentile(lat_use, 50)),
            batch_p95_ms=float(np.percentile(lat_use, 95)),
            batch_p99_ms=float(np.percentile(lat_use, 99)),
            padding_ratio=pad_ratio,
            non_pad_utilization_pct=100.0 / pad_ratio,
            coral_encoder_calls=counters["coral_encoder_calls"],
            coral_encoded_windows=counters["coral_encoded_windows"],
            coral_encoder_reuses=counters["coral_encoder_reuses"],
            specialist_calls=counters["specialist_calls"],
            specialist_windows=counters["specialist_windows"],
            cuda_peak_allocated_mib=mon.row["cuda_peak_allocated_mib"],
            cuda_peak_reserved_mib=mon.row["cuda_peak_reserved_mib"],
            rss_peak_mib=mon.row["rss_peak_mib"],
            cache_build_seconds=cache_build_s,
            input_cache_used_mib=cache_bytes_used / MIB,
            **pipe_delta,
        )
        # Summarize batch latency by request width.
        width_group_lat = []
        for bid, bname, _, _ in WIDTH_GROUP_SPECS:
            vals = req_lat_by_width_group.get(bid, [])
            if vals:
                va = np.asarray(vals, dtype=np.float64)
                width_group_lat.append(dict(
                    workload=workload_tag, plan=plan_name, batch_size=int(batch_size),
                    width_group_id=bid, width_group_name=bname, served_requests=len(vals),
                    p50_ms=float(np.percentile(va, 50)),
                    p95_ms=float(np.percentile(va, 95)),
                    p99_ms=float(np.percentile(va, 99)),
                    mean_ms=float(np.mean(va)),
                ))
        return row, width_group_lat
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" not in msg.lower():
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return dict(
            workload=workload_tag, plan=plan_name, engine=spec["engine"],
            cache="on" if spec["cache"] else "off", width_aware=spec["width_aware"],
            shared_bc=spec["shared_bc"], gpu_base=spec["gpu_base"],
            batch_size=int(batch_size), repeats=int(repeats), status="OOM",
            unique_requests=len(requests), total_requests=0, total_tasks=0,
            valid_request_rate=0.0, complete_task_rate=0.0,
            wall_seconds=None, prepare_seconds=None, forward_seconds=None, response_seconds=None,
            prepare_frac=None, windows_per_second=0.0, queries_per_second=0.0,
            batch_p50_ms=None, batch_p95_ms=None, batch_p99_ms=None,
            padding_ratio=None, non_pad_utilization_pct=None,
            coral_encoder_calls=0, coral_encoded_windows=0, coral_encoder_reuses=0,
            specialist_calls=0, specialist_windows=0,
            cuda_peak_allocated_mib=None, cuda_peak_reserved_mib=None, rss_peak_mib=None,
            cache_build_seconds=cache_build_s, input_cache_used_mib=cache_bytes_used / MIB,
            error_message=msg[:240],
        ), []


# 6. Exact Numerical Equivalence Audit (P2 vs P1, P4 vs P1) & Model Footprint


@torch.inference_mode()
def audit_plan_equivalence(requests, batch_size, pipe, bundle, device, available_fields,
                           atol_reuse=1e-4, atol_width_group=5e-4, rtol=1e-5):
    """Verify exact numerical & response equivalence of P2 and P4 relative to P1 across A/B/C."""
    # Collect per-request outputs from P1 (FIFO, independent, CPU base), P2 (FIFO, shared, GPU base),
    # and P4 (width_aware, shared, GPU base).
    out_p1, out_p2, out_p4 = {}, {}, {}
    prep_store = {}

    for batch in make_fifo_batches(requests, batch_size):
        prep = pipe.prepare_batch(batch, need_cpu_b_history=True, share_window_read=True)
        r1 = execute_coral_batch(batch, prep, bundle, device, shared_bc=False, use_gpu_base=False)
        r2 = execute_coral_batch(batch, prep, bundle, device, shared_bc=True, use_gpu_base=True)
        for i, req in enumerate(batch):
            out_p1[req.request_id] = r1[i]
            out_p2[req.request_id] = r2[i]
            prep_store[req.request_id] = {
                k: prep[k][i] for k in ("masked", "visible") if i in prep[k]
            }

    for batch in make_width_aware_batches(requests, batch_size):
        prep = pipe.prepare_batch(batch, need_cpu_b_history=False, share_window_read=True)
        r4 = execute_coral_batch(batch, prep, bundle, device, shared_bc=True, use_gpu_base=True)
        for i, req in enumerate(batch):
            out_p4[req.request_id] = r4[i]

    rows = []
    for label, candidate, tol in (("P2_vs_P1", out_p2, atol_reuse), ("P4_vs_P1", out_p4, atol_width_group)):
        max_diff = {"A": 0.0, "B": 0.0, "C": 0.0}
        max_rel = {"A": 0.0, "B": 0.0, "C": 0.0}
        all_close = {"A": True, "B": True, "C": True}
        checked = {"A": 0, "B": 0, "C": 0}
        c_topk_exact = 0
        c_total = 0
        coverage_exact = True
        for req in requests:
            rid = req.request_id
            for task in req.tasks:
                ref_arr = out_p1[rid][task]
                act_arr = candidate[rid][task]
                require(np.isfinite(ref_arr).all() and np.isfinite(act_arr).all(),
                        f"Nonfinite coral output in equivalence check: {label}/{task}/{req.window_id}")
                abs_d = np.abs(act_arr - ref_arr)
                diff = float(np.max(abs_d, initial=0.0))
                rel = float(np.max(abs_d / np.maximum(np.abs(ref_arr), 1.0), initial=0.0))
                max_diff[task] = max(max_diff[task], diff)
                max_rel[task] = max(max_rel[task], rel)
                if not np.allclose(act_arr, ref_arr, rtol=rtol, atol=tol):
                    all_close[task] = False
                checked[task] += 1
                entry = prep_store[rid]["masked" if task == "A" else "visible"]
                m_ref, ok_ref, full_ref = materialize_response(task, ref_arr, entry, available_fields)
                m_act, ok_act, full_act = materialize_response(task, act_arr, entry, available_fields)
                if (ok_ref, full_ref) != (ok_act, full_act):
                    coverage_exact = False
                if task == "C" and ok_ref and ok_act:
                    c_total += 1
                    if np.array_equal(m_ref["indices"], m_act["indices"]):
                        c_topk_exact += 1
        passed = all(all_close[t] for t in ("A", "B", "C")) and coverage_exact
        require(passed, f"Equivalence check failed for {label}: max_diff={max_diff}, max_rel={max_rel}, atol={tol}, rtol={rtol}, cov={coverage_exact}")
        rows.append(dict(
            comparison=label,
            batch_size=int(batch_size),
            checked_requests=len(requests),
            checked_A=checked["A"], checked_B=checked["B"], checked_C=checked["C"],
            max_abs_diff_A=max_diff["A"],
            max_abs_diff_B=max_diff["B"],
            max_abs_diff_C=max_diff["C"],
            max_rel_diff_A=max_rel["A"],
            max_rel_diff_B=max_rel["B"],
            max_rel_diff_C=max_rel["C"],
            tolerance=tol,
            rtol=rtol,
            coverage_exact=coverage_exact,
            c_topk_exact_matches=c_topk_exact,
            c_topk_total=c_total,
            c_topk_match_rate=(c_topk_exact / c_total) if c_total else 1.0,
            passed=passed,
        ))
    return rows


def torch_param_stats(models):
    params = {id(p): p for mod in models for p in mod.parameters()}
    bufs = {id(b_): b_ for mod in models for b_ in mod.buffers()}
    return dict(
        parameter_count=int(sum(p.numel() for p in params.values())),
        parameter_mib=sum(p.numel() * p.element_size() for p in params.values()) / MIB,
        buffer_mib=sum(b_.numel() * b_.element_size() for b_ in bufs.values()) / MIB,
    )


def standalone_coral_disk_bytes(coral_bundle):

    unified = {}
    seen_ids = set()
    for task in ("A", "B", "C"):
        mod = coral_bundle[task]
        for k, t in list(mod.named_parameters()) + list(mod.named_buffers()):
            tid = id(t)
            if tid not in seen_ids:
                seen_ids.add(tid)
                unified[f"{task}.{k}"] = t.detach().cpu()
    buf = io.BytesIO()
    torch.save(unified, buf)
    return buf.tell()


def build_model_inventory(coral_bundle, coral_dir, specialists, spec_names, coral_restore_s, spec_restore_s, plan):

    coral_total = torch_param_stats(list(coral_bundle.values()))
    coral_inc = torch_param_stats([coral_bundle["A"].encoder.additions])
    coral_standalone_bytes = standalone_coral_disk_bytes(coral_bundle)
    coral_delta_bytes = sum(p.stat().st_size for p in Path(coral_dir).rglob("*.pt") if p.is_file())

    rows = [
        dict(
            system="CORAL",
            component="unified_ABC_total",
            models_deployed=1,
            restore_seconds=coral_restore_s,
            disk_mib=coral_standalone_bytes / MIB,
            **coral_total,
            rf_trees=None,
            rf_tree_nodes=None,
        ),
        dict(
            system="CORAL",
            component="physics_regime_branch_increment",
            models_deployed=1,
            restore_seconds=None,
            disk_mib=coral_delta_bytes / MIB if coral_delta_bytes else None,
            **coral_inc,
            rf_trees=None,
            rf_tree_nodes=None,
        ),
    ]
    spec_total_params = 0
    spec_total_param_mib = 0.0
    spec_total_buf_mib = 0.0
    spec_disk_bytes = 0
    for task in ("A", "B", "C"):
        name = spec_names[task]
        tabular, neural = specialists[task]
        job = plan["baseline_jobs"][task][name]
        disk_b = 0
        if job.get("kind") == "tabular" and isinstance(job.get("weights"), dict):
            disk_b = sum(Path(p).stat().st_size for p in job["weights"].values() if Path(p).is_file())
        elif job.get("checkpoint"):
            cp = Path(job["checkpoint"])
            if cp.is_file():
                disk_b = cp.stat().st_size
            elif cp.is_dir():
                disk_b = sum(p.stat().st_size for p in cp.rglob("*") if p.is_file())
        spec_disk_bytes += disk_b
        if neural:
            st = torch_param_stats(list(neural.values()))
            spec_total_params += st["parameter_count"]
            spec_total_param_mib += st["parameter_mib"]
            spec_total_buf_mib += st["buffer_mib"]
            rows.append(dict(
                system="P0_specialists",
                component=f"{task}/{name}",
                models_deployed=1,
                restore_seconds=None,
                disk_mib=disk_b / MIB if disk_b else None,
                **st,
                rf_trees=None,
                rf_tree_nodes=None,
            ))
        else:
            estimators = tabular[name]
            trees = [tr for mod in estimators.values() for tr in getattr(mod, "estimators_", ()) if hasattr(tr, "tree_")]
            nodes = sum(int(tr.tree_.node_count) for tr in trees)
            rows.append(dict(
                system="P0_specialists",
                component=f"{task}/{name}",
                models_deployed=len(estimators),
                restore_seconds=None,
                disk_mib=disk_b / MIB if disk_b else None,
                parameter_count=None,
                parameter_mib=None,
                buffer_mib=None,
                rf_trees=len(trees),
                rf_tree_nodes=nodes,
            ))
    rows.append(dict(
        system="P0_specialists",
        component="3_specialists_combined",
        models_deployed=3,
        restore_seconds=spec_restore_s,
        disk_mib=spec_disk_bytes / MIB if spec_disk_bytes else None,
        parameter_count=spec_total_params,
        parameter_mib=spec_total_param_mib,
        buffer_mib=spec_total_buf_mib,
        rf_trees=next((r_["rf_trees"] for r_ in rows if r_["rf_trees"] is not None), None),
        rf_tree_nodes=next((r_["rf_tree_nodes"] for r_ in rows if r_["rf_tree_nodes"] is not None), None),
    ))
    return rows


def format_summary_report(cfg, results):
    lines = [
        f"CORAL SERVING (Width-Aware Batching & Multi-Query Engine) | role={cfg['role']} | optimizer_updates=0",
        f"Device: {cfg['device_name']} | coral seed={cfg['coral_seed']} | P0 specialists={cfg['specialists']} | L1 vehicles={cfg['l1_vehicles']} windows={cfg['l1_windows']}",
        "",
        "=== 1. WORKLOAD L1 SCHEMA WIDTH DISTRIBUTION (4 NATURAL WIDTH_GROUPS) ===",
        "width_group_id width_group_name          vehicles  windows  pct_win  min_E  p50_E  max_E",
    ]
    for row in results["width_group_summary"]:
        lines.append(
            f"{row['width_group_id']:9d} {row['width_group_name']:20s} {row['vehicles']:8d} {row['windows']:8d} "
            f"{row['pct_windows']:7.1f}% {row['min_E']:6d} {row['p50_E']:6.1f} {row['max_E']:6d}"
        )

    lines.extend([
        "",
        "=== 2. EXECUTION PLAN WATERFALL (P0 -> P4 ON WORKLOAD L1 MIXED MULTI-TENANT STREAM) ===",
        "plan                    bsz status    win/s    qry/s  pad_x  util%  p50ms  p95ms  p99ms  vram_MiB  enc_reuse  prep%",
    ])
    for row in results["l1_plans"]:
        if row["status"] != "OK":
            lines.append(f"{row['plan']:23s} {row['batch_size']:3d} {row['status']:6s}  (OOM / skipped)")
            continue
        vram = f"{row['cuda_peak_allocated_mib']:8.1f}" if row["cuda_peak_allocated_mib"] is not None else "     N/A"
        lines.append(
            f"{row['plan']:23s} {row['batch_size']:3d} {row['status']:6s} "
            f"{row['windows_per_second']:8.1f} {row['queries_per_second']:8.1f} "
            f"{row['padding_ratio']:6.3f} {row['non_pad_utilization_pct']:6.1f} "
            f"{row['batch_p50_ms']:6.1f} {row['batch_p95_ms']:6.1f} {row['batch_p99_ms']:6.1f} "
            f"{vram} {row['coral_encoder_reuses']:10d} {row['prepare_frac']*100:5.1f}%"
        )

    if results["l1_width_group_lat"]:
        lines.extend([
            "",
            "=== 3. L1 BATCH LATENCY BY WIDTH (P3 FIFO vs P4 WIDTH-AWARE BATCHING) ===",
            "plan                    bsz width_group_name          reqs   p50ms   p95ms   p99ms  meanms",
        ])
        for row in results["l1_width_group_lat"]:
            if row["plan"] in ("P3_bounded_cache", "P4_schema_width_aware"):
                lines.append(
                    f"{row['plan']:23s} {row['batch_size']:3d} {row['width_group_name']:20s} {row['served_requests']:5d} "
                    f"{row['p50_ms']:7.2f} {row['p95_ms']:7.2f} {row['p99_ms']:7.2f} {row['mean_ms']:7.2f}"
                )

    if results["sla_summary"]:
        lines.extend([
            "",
            "=== 4. SLA-CONSTRAINED STREAMING MICRO-BATCHING (REAL-GPU REPLAY: P3-SLA vs P4-SLA) ===",
            "plan              tau_ms arr_rps avg_b  pad_x  util%  ach_rps   p50ms   p95ms   p99ms  vram_MiB",
        ])
        for row in results["sla_summary"]:
            vram = f"{row['cuda_peak_allocated_mib']:8.1f}" if row["cuda_peak_allocated_mib"] is not None else "     N/A"
            lines.append(
                f"{row['plan']:17s} {row['tau_wait_ms']:6.1f} {row['arrival_rate_rps']:7.1f} "
                f"{row['mean_batch_size']:5.1f} {row['padding_ratio']:6.3f} {row['non_pad_utilization_pct']:6.1f} "
                f"{row['achieved_rps']:8.1f} {row['p50_ms']:7.2f} {row['p95_ms']:7.2f} {row['p99_ms']:7.2f} {vram}"
            )
        if results["sla_width_group_lat"]:
            lines.extend(["", "-- SLA Per-width_group p99 Latency (ms) --",
                          "plan              tau_ms width_group_name          reqs   p50ms   p95ms   p99ms"])
            for row in results["sla_width_group_lat"]:
                lines.append(
                    f"{row['plan']:17s} {row['tau_wait_ms']:6.1f} {row['width_group_name']:20s} {row['requests']:5d} "
                    f"{row['p50_ms']:7.2f} {row['p95_ms']:7.2f} {row['p99_ms']:7.2f}"
                )

    if results["l2_scales"]:
        lines.extend([
            "",
            "=== 5. WORKLOAD L2 CLEAN NESTED POPULATION SCALING SCALES (batch=32, input_cache=on) ===",
            "scale          cars  wins plan                    win/s    qry/s  pad_x  util%  p50ms  p95ms  vram_MiB",
        ])
        for row in results["l2_scales"]:
            if row["status"] != "OK":
                lines.append(f"{row['workload']:13s} {row['scale_vehicles']:4d} {row['scale_windows']:5d} {row['plan']:23s} {row['status']}")
                continue
            vram = f"{row['cuda_peak_allocated_mib']:8.1f}" if row["cuda_peak_allocated_mib"] is not None else "     N/A"
            lines.append(
                f"{row['workload']:13s} {row['scale_vehicles']:4d} {row['scale_windows']:5d} {row['plan']:23s} "
                f"{row['windows_per_second']:8.1f} {row['queries_per_second']:8.1f} "
                f"{row['padding_ratio']:6.3f} {row['non_pad_utilization_pct']:6.1f} "
                f"{row['batch_p50_ms']:6.1f} {row['batch_p95_ms']:6.1f} {vram}"
            )

    lines.extend([
        "",
        "=== 6. EXACT NUMERICAL EQUIVALENCE AUDIT (P2 & P4 vs P1) ===",
        "comparison bsz reqs max_diff_A   max_diff_B   max_diff_C   C_topK_match  passed",
    ])
    for row in results["equivalence"]:
        lines.append(
            f"{row['comparison']:10s} {row['batch_size']:3d} {row['checked_requests']:4d} "
            f"{row['max_abs_diff_A']:12.3e} {row['max_abs_diff_B']:12.3e} {row['max_abs_diff_C']:12.3e} "
            f"{row['c_topk_exact_matches']:4d}/{row['c_topk_total']:<4d}     {row['passed']}"
        )

    lines.extend([
        "",
        "=== 7. DEPLOYMENT FOOTPRINT & STARTUP LEDGER (CORAL vs P0 3-Specialists) ===",
        "system           component                        models  params     param_MiB  disk_MiB  restore_s  rf_trees",
    ])
    for row in results["inventory"]:
        pc = f"{row['parameter_count']:10d}" if row["parameter_count"] is not None else "       N/A"
        pm = f"{row['parameter_mib']:9.2f}" if row["parameter_mib"] is not None else "      N/A"
        dm = f"{row['disk_mib']:9.2f}" if row["disk_mib"] is not None else "      N/A"
        rs = f"{row['restore_seconds']:9.3f}" if row["restore_seconds"] is not None else "      N/A"
        rt_ = f"{row['rf_trees']:8d}" if row["rf_trees"] is not None else "     N/A"
        lines.append(
            f"{row['system']:16s} {row['component']:32s} {row['models_deployed']:6d} {pc} {pm} {dm} {rs} {rt_}"
        )

    drift = results["drift_audit"]
    lines.extend([
        "",
        "=== 8. ANTI-THROTTLING HARDWARE DRIFT AUDIT ===",
        f"anchor_baseline_ms={drift['baseline_anchor_ms']:.3f} | anchor_max_drift_pct={drift['max_abs_drift_pct']:.2f}% | "
        f"thermal_or_power_drift_detected={drift['thermal_or_power_drift_detected']} | probes={len(drift['probes'])}",
    ])
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


# 8. Main CLI Entrypoint with Atomic Stage Checkpoints (--resume)


def parse_int_list(raw):
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_float_list(raw):
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def run(args):
    configure_warning_hygiene()
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    coral_dir = args.coral_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()

    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    evaluation_report = b.read_json(evaluation_dir / evaluation.REPORT)
    require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_digest,
            "EVALUATION directory does not hold a completed sealed freeze")
    for p in (evaluation_dir, coral_dir):
        require(out_dir != p and out_dir not in p.parents and p not in out_dir.parents,
                f"Output directory overlaps input directory: {p}")

    request = plan["request"]
    ctx, split, steps = evaluation.open_context(dict(
        request,
        paths=dict(request["paths"], output_dir=str(out_dir)),
        options=dict(request["options"], device=args.device, threads=args.threads),
    ))
    ctx_bindings = evaluation.art.context_bindings(ctx)
    require(split == plan["split"] and steps == plan["protocol"]["steps"] and ctx_bindings == plan["context_sha256"],
            "Context differs from EVALUATION frozen protocol")
    coral_spec = evaluate_coral.check_coral_validation(coral_dir, ctx, ctx_bindings)

    torch.set_num_threads(int(args.threads))
    torch.set_num_interop_threads(1)
    if ctx.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cars = list(split[args.role])
    if args.max_vehicles > 0:
        cars = cars[:args.max_vehicles]
    require(cars, f"No vehicles for role={args.role}")

    batch_sizes = parse_int_list(args.batch_sizes)
    sla_taus = parse_float_list(args.sla_taus_ms)
    scale_tokens = [t.strip() for t in args.scale_vehicles.split(",") if t.strip()]
    spec_names = {
        "A": args.spec_a,
        "B": args.spec_b,
        "C": args.spec_c,
    }
    for task, mname in spec_names.items():
        require(mname in plan["baseline_jobs"][task],
                f"Specialist {task}/{mname} not found in sealed EVALUATION freeze")

    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    device_name = torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else platform.processor() or "CPU"


    print(f"[SERVING] Loading CORAL (seed={coral_spec['seed']}) on {device_name}...", flush=True)
    sync_device(ctx.device)
    t_coral = time.perf_counter()
    coral_bundle = coral_training.load_coral_bundle(coral_spec["directory"], ctx.device)
    sync_device(ctx.device)
    coral_restore_s = time.perf_counter() - t_coral

    print(f"[SERVING] Loading P0 external specialists {spec_names}...", flush=True)
    sync_device(ctx.device)
    t_spec = time.perf_counter()
    specialists = {}
    for task in ("A", "B", "C"):
        mname = spec_names[task]
        job = plan["baseline_jobs"][task][mname]
        specialists[task] = evaluation.art.restore_baselines({mname: job}, task, ctx, steps)
    sync_device(ctx.device)
    spec_restore_s = time.perf_counter() - t_spec

    inventory = build_model_inventory(
        coral_bundle, coral_spec["directory"], specialists, spec_names, coral_restore_s, spec_restore_s, plan
    )
    available_fields = np.asarray([ctx.scaler["fields"][name]["available"] for name in n.FIELDS], dtype=bool)

    # Build Workload L1 (full-spectrum interleaved multi-tenant stream across all vehicles)
    with closing(sqlite3.connect(uri, uri=True)) as db:
        print(f"[SERVING] Building Workload L1 ({len(cars)} {args.role} cars, {args.windows_per_vehicle} win/car)...", flush=True)
        l1_requests, l1_width_group_cars = build_serving_workload(
            ctx, db, cars, int(args.windows_per_vehicle), int(args.selection_seed), pure_abc=bool(args.pure_abc)
        )

    # Compute L1 width_group distribution summary
    width_group_summary = []
    by_b = defaultdict(list)
    for req in l1_requests:
        by_b[req.width_group_id].append(req)
    for bid, bname, _, _ in WIDTH_GROUP_SPECS:
        breqs = by_b.get(bid, [])
        widths = [r_.entity_width for r_ in breqs]
        width_group_summary.append(dict(
            width_group_id=bid, width_group_name=bname,
            vehicles=len({r_.vehicle_id for r_ in breqs}),
            windows=len(breqs),
            pct_windows=(100.0 * len(breqs) / len(l1_requests)) if l1_requests else 0.0,
            min_E=min(widths) if widths else 0,
            p50_E=float(np.median(widths)) if widths else 0.0,
            max_E=max(widths) if widths else 0,
        ))

    # Build Workload L2 nested scales (only when --run-l2 and enough cars)
    l2_scale_specs = []
    if args.run_l2:
        # Deterministically order cars once so scales are strictly nested supersets T1 ⊂ T2 ⊂ T3 ⊂ T4.
        ordered_cars = sorted(cars, key=lambda c: (b.canonical_hash([int(args.selection_seed), c]), c))
        seen_n = set()
        for tok in scale_tokens:
            n_car = len(ordered_cars) if tok.lower() in ("all", "0", "full") else min(int(tok), len(ordered_cars))
            if n_car > 0 and n_car not in seen_n:
                seen_n.add(n_car)
                l2_scale_specs.append((f"L2_T{len(l2_scale_specs)+1}_{n_car:03d}v", ordered_cars[:n_car]))

    config = dict(
        version=VERSION,
        role=args.role,
        device_name=device_name,
        evaluation_dir=str(evaluation_dir),
        evaluation_freeze_sha256=evaluation_digest,
        coral_dir=str(coral_dir),
        coral_seed=int(coral_spec["seed"]),
        specialists=spec_names,
        l1_vehicles=len({r_.vehicle_id for r_ in l1_requests}),
        l1_windows=len(l1_requests),
        l1_workload_sha256=b.canonical_hash([r_.window_id for r_ in l1_requests]),
        windows_per_vehicle=int(args.windows_per_vehicle),
        selection_seed=int(args.selection_seed),
        pure_abc=bool(args.pure_abc),
        batch_sizes=batch_sizes,
        primary_batch=int(args.primary_batch),
        repeats_uncached=int(args.repeats_uncached),
        repeats_cached=int(args.repeats_cached),
        warmup_batches=int(args.warmup_batches),
        sla_taus_ms=sla_taus,
        sla_arrival_rps=float(args.sla_arrival_rps),
        run_sla=bool(args.run_sla),
        run_l2=bool(args.run_l2),
        l2_scales=[name for name, _ in l2_scale_specs],
        threads=int(args.threads),
        input_cache_mib=int(args.input_cache_mib),
        archive_cache_mib=int(args.archive_cache_mib),
        code_sha256={
            Path(mod.__file__).name: f.sha256(Path(mod.__file__))
            for mod in (sys.modules[__name__], coral_net, coral_training, evaluate_coral)
        },
        optimizer_updates=0,
        target_used=(args.role == "target"),
    )
    digest = b.canonical_hash(config)
    options = dict(
        threads=int(args.threads),
        input_cache_mib=int(args.input_cache_mib),
        archive_cache_mib=int(args.archive_cache_mib),
    )

    with rt.run_directory(ctx, args, config, PREFIX) as out:
        done = rt.read_completed(out, PREFIX, digest, STATUS)
        if done is not None:
            print(f"[SERVING] Already completed in {out}. Report:\n" + (out / "summary_report.txt").read_text(encoding="utf-8"))
            return

        ckpt_dir = out / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)

        def load_stage(name):
            p = ckpt_dir / f"{name}.json"
            if p.exists():
                obj = b.read_json(p)
                if obj.get("config_sha256") == digest:
                    return obj["payload"]
            return None

        def save_stage(name, payload):
            f.atomic_json(ckpt_dir / f"{name}.json", dict(config_sha256=digest, payload=payload))

        with closing(sqlite3.connect(uri, uri=True)) as db, threadpool_limits(limits=int(args.threads)):
            # Prepare shared bounded cache pipe for L1 once (also measure exact cold cache build cost!)
            print(f"[SERVING] Pre-populating bounded LRU tensor cache for Workload L1 ({len(l1_requests)} windows)...", flush=True)
            l1_cache_pipe = ServingInputPipeline(ctx, db, options["archive_cache_mib"] * MIB, options["input_cache_mib"] * MIB)
            t_fill0 = time.perf_counter()
            for req in l1_requests:
                l1_cache_pipe.prepare_batch([req], need_cpu_b_history=False, share_window_read=True)
            l1_cache_build_s = time.perf_counter() - t_fill0
            print(f"[SERVING] L1 tensor cache built in {l1_cache_build_s:.2f}s | used={l1_cache_pipe.features.used/MIB:.1f} MiB | items={len(l1_cache_pipe.features.values)}", flush=True)

            # Build fixed Anchor Probe batch (first 16 requests' visible inputs) for anti-throttling check
            anchor_reqs = [r_ for r_ in l1_requests if ("B" in r_.tasks or "C" in r_.tasks)][:min(16, len(l1_requests))]
            anchor_prep = l1_cache_pipe.prepare_batch(anchor_reqs, need_cpu_b_history=False, share_window_read=True)
            anchor_batch = abc.train_support_encoder.collate_inputs([anchor_prep["visible"][i] for i in range(len(anchor_reqs))])

            drift_probes = []
            baseline_anchor_ms = run_anchor_probe(coral_bundle, anchor_batch, ctx.device)
            drift_probes.append(dict(
                stage="baseline", anchor_ms=baseline_anchor_ms, drift_pct=0.0,
                **sample_hardware_operating_data(ctx.device),
            ))
            print(f"[SERVING Probe] baseline anchor={baseline_anchor_ms:.3f} ms", flush=True)

            def probe(stage_label):
                ams = run_anchor_probe(coral_bundle, anchor_batch, ctx.device)
                dpct = 100.0 * (ams - baseline_anchor_ms) / max(baseline_anchor_ms, 1e-6)
                rec = dict(stage=stage_label, anchor_ms=ams, drift_pct=dpct, **sample_hardware_operating_data(ctx.device))
                drift_probes.append(rec)
                if abs(dpct) > 10.0:
                    print(f"[SERVING DRIFT WARNING] stage={stage_label} anchor={ams:.3f}ms ({dpct:+.1f}% vs baseline!)", flush=True)


            eq_rows = load_stage("stage_equivalence")
            if eq_rows is None:
                print(f"[SERVING] Stage 1: Auditing exact numerical equivalence (P2 & P4 vs P1, batch={args.primary_batch})...", flush=True)
                eq_rows = audit_plan_equivalence(
                    l1_requests, int(args.primary_batch), l1_cache_pipe, coral_bundle, ctx.device, available_fields
                )
                for er in eq_rows:
                    print(
                        f"[SERVING]   {er['comparison']} PASSED | max_diff A={er['max_abs_diff_A']:.3e} "
                        f"B={er['max_abs_diff_B']:.3e} C={er['max_abs_diff_C']:.3e} | "
                        f"C_topK={er['c_topk_exact_matches']}/{er['c_topk_total']}",
                        flush=True,
                    )
                save_stage("stage_equivalence", eq_rows)
                probe("after_equivalence")


            l1_stage = load_stage("stage_l1_plans")
            if l1_stage is None:
                l1_plans, l1_width_group_lat = [], []
                # Uncached end-to-end waterfall at primary_batch (P0_nocache, P1, P2)
                for pname in ("P0_specialists_nocache", "P1_coral_naive", "P2_multiquery_reuse"):
                    print(f"[SERVING] Stage 2 L1 uncached: {pname} batch={args.primary_batch}...", flush=True)
                    row, blat = run_single_plan(
                        pname, "L1_mixed", l1_requests, int(args.primary_batch), int(args.repeats_uncached),
                        int(args.warmup_batches), ctx, db, coral_bundle, specialists, available_fields, options,
                    )
                    l1_plans.append(row)
                    l1_width_group_lat.extend(blat)
                    probe(f"L1_{pname}_b{args.primary_batch}")
                # Cached plans across ALL configured batch sizes (P0_cached, P3, P4)
                for bsz in batch_sizes:
                    for pname in ("P0_specialists_cached", "P3_bounded_cache", "P4_schema_width_aware"):
                        print(f"[SERVING] Stage 2 L1 cached: {pname} batch={bsz}...", flush=True)
                        row, blat = run_single_plan(
                            pname, "L1_mixed", l1_requests, int(bsz), int(args.repeats_cached),
                            int(args.warmup_batches), ctx, db, coral_bundle, specialists, available_fields, options,
                            shared_cache_pipe=l1_cache_pipe,
                        )
                        if row["cache_build_seconds"] is None:
                            row["cache_build_seconds"] = l1_cache_build_s
                        l1_plans.append(row)
                        l1_width_group_lat.extend(blat)
                        probe(f"L1_{pname}_b{bsz}")
                l1_stage = dict(plans=l1_plans, width_group_lat=l1_width_group_lat, cache_build_s=l1_cache_build_s)
                save_stage("stage_l1_plans", l1_stage)


            sla_stage = load_stage("stage_sla")
            if sla_stage is None:
                sla_summary, sla_width_group_lat = [], []
                if args.run_sla:
                    print("[SERVING] Stage 3: Running real-GPU SLA streaming micro-batching (batch=1 + FIFO vs width_aware)...", flush=True)
                    # batch=1 streaming baseline
                    r_b1, bl_b1 = run_sla_streaming_replay(
                        l1_requests, l1_cache_pipe, coral_bundle, ctx.device, available_fields,
                        mode="stream1", tau_wait_ms=0.0, max_batch=1,
                        arrival_rate_rps=float(args.sla_arrival_rps), seed=int(args.selection_seed),
                    )
                    sla_summary.append(r_b1)
                    sla_width_group_lat.extend(bl_b1)
                    for tau in sla_taus:
                        for mode in ("fifo", "width_aware"):
                            print(f"[SERVING]   SLA mode={mode} tau={tau}ms max_batch={args.primary_batch}...", flush=True)
                            rs, bl = run_sla_streaming_replay(
                                l1_requests, l1_cache_pipe, coral_bundle, ctx.device, available_fields,
                                mode=mode, tau_wait_ms=float(tau), max_batch=int(args.primary_batch),
                                arrival_rate_rps=float(args.sla_arrival_rps), seed=int(args.selection_seed),
                            )
                            sla_summary.append(rs)
                            sla_width_group_lat.extend(bl)
                    probe("after_sla")
                sla_stage = dict(summary=sla_summary, width_group_lat=sla_width_group_lat)
                save_stage("stage_sla", sla_stage)


            l2_stage = load_stage("stage_l2_scales")
            if l2_stage is None:
                l2_rows, l2_nesting = [], []
                if args.run_l2 and l2_scale_specs:
                    prev_cars = set()
                    prev_wins = set()
                    req_by_car = defaultdict(list)
                    for req in l1_requests:
                        req_by_car[req.vehicle_id].append(req)
                    for scale_idx, (tname, tcars) in enumerate(l2_scale_specs, 1):
                        tcars_set = set(tcars)

                        # already warm in l1_cache_pipe.
                        t_reqs = [req for req in l1_requests if req.vehicle_id in tcars_set]
                        twins_set = {req.window_id for req in t_reqs}
                        require(prev_cars <= tcars_set and prev_wins <= twins_set,
                                f"L2 nesting violation at {tname}")
                        l2_nesting.append(dict(
                            scale_index=scale_idx, scale_name=tname,
                            vehicles=len(tcars_set), windows=len(t_reqs),
                            nested_superset_valid=True,
                        ))
                        prev_cars, prev_wins = tcars_set, twins_set
                        for pname in ("P0_specialists_cached", "P3_bounded_cache", "P4_schema_width_aware"):
                            print(f"[SERVING] Stage 4 L2 {tname} ({len(tcars_set)}v/{len(t_reqs)}w): {pname}...", flush=True)
                            row, _ = run_single_plan(
                                pname, tname, t_reqs, int(args.primary_batch), int(args.repeats_cached),
                                int(args.warmup_batches), ctx, db, coral_bundle, specialists, available_fields, options,
                                shared_cache_pipe=l1_cache_pipe,
                            )
                            row["scale_vehicles"] = len(tcars_set)
                            row["scale_windows"] = len(t_reqs)
                            l2_rows.append(row)
                        probe(f"after_{tname}")
                l2_stage = dict(rows=l2_rows, nesting=l2_nesting)
                save_stage("stage_l2_scales", l2_stage)

        max_drift = max((abs(p["drift_pct"]) for p in drift_probes), default=0.0)
        drift_audit = dict(
            baseline_anchor_ms=baseline_anchor_ms,
            max_abs_drift_pct=max_drift,
            thermal_or_power_drift_detected=(max_drift > 10.0),
            probes=drift_probes,
        )

        results = dict(
            width_group_summary=width_group_summary,
            l1_plans=l1_stage["plans"],
            l1_width_group_lat=l1_stage["width_group_lat"],
            sla_summary=sla_stage["summary"],
            sla_width_group_lat=sla_stage["width_group_lat"],
            l2_scales=l2_stage["rows"],
            l2_nesting=l2_stage["nesting"],
            equivalence=eq_rows,
            inventory=inventory,
            drift_audit=drift_audit,
        )

        # Write all publication CSVs, JSONs, and summary_report.txt
        write_csv(out / "serving_width_group_distribution.csv", width_group_summary)
        write_csv(out / "serving_l1_execution_plans.csv", l1_stage["plans"])
        write_csv(out / "serving_l1_width_group_latency.csv", l1_stage["width_group_lat"])
        write_csv(out / "serving_sla_streaming_summary.csv", sla_stage["summary"])
        write_csv(out / "serving_sla_width_group_latency.csv", sla_stage["width_group_lat"])
        write_csv(out / "serving_l2_scaling_scales.csv", l2_stage["rows"])
        write_csv(out / "serving_l2_nesting_audit.csv", l2_stage["nesting"])
        write_csv(out / "serving_equivalence_audit.csv", eq_rows)
        write_csv(out / "serving_model_inventory.csv", inventory)
        write_csv(out / "serving_hardware_drift_probes.csv", drift_probes)
        f.atomic_json(out / "serving_equivalence_check.json", dict(equivalence=eq_rows, all_passed=all(r_["passed"] for r_ in eq_rows)))

        clip = format_summary_report(config, results)
        (out / "summary_report.txt").write_text(clip, encoding="utf-8")

        report = dict(
            status=STATUS,
            version=VERSION,
            config_sha256=digest,
            config=config,
            drift_audit=drift_audit,
            equivalence_all_passed=all(r_["passed"] for r_ in eq_rows),
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        rt.write_completed(out, PREFIX, report)
        print("\n" + clip, flush=True)


def parser():
    p = argparse.ArgumentParser(description="CORAL SERVING: Width-Aware Batching & Multi-Query Execution Engine")
    p.add_argument("--coral-dir", type=Path, required=True, help="Completed CORAL validation directory")
    p.add_argument("--evaluation-dir", type=Path, required=True, help="Completed sealed EVALUATION freeze directory (for P0 external specialists)")
    p.add_argument("--output-dir", type=Path, required=True, help="New versioned output directory")
    p.add_argument("--role", choices=("target", "validation"), default="target", help="Vehicle role pool (default: target)")
    p.add_argument("--max-vehicles", type=int, default=0, help="Cap vehicles for smoke test (0 = all vehicles in role)")
    p.add_argument("--windows-per-vehicle", type=int, default=12, help="Windows per vehicle for Workload L1/L2")
    p.add_argument("--selection-seed", type=int, default=20261203, help="Deterministic workload & arrival seed")
    p.add_argument("--pure-abc", action="store_true", help="Use pure ABC queries instead of mixed 40/30/20/10 multi-tenant queries")
    p.add_argument("--batch-sizes", default="16,32,64", help="Comma-separated batch sizes for cached L1 plans")
    p.add_argument("--primary-batch", type=int, default=32, help="Primary batch size for P0->P4 waterfall, equivalence, SLA max_batch, and L2")
    p.add_argument("--repeats-uncached", type=int, default=2, help="Steady repeats for uncached plans (P0_nocache, P1, P2)")
    p.add_argument("--repeats-cached", type=int, default=3, help="Steady repeats for cached plans (P0_cached, P3, P4)")
    p.add_argument("--warmup-batches", type=int, default=2, help="Warmup batches before timed steady passes")
    p.add_argument("--run-sla", action=argparse.BooleanOptionalAction, default=True, help="Run SLA micro-batching replay (default: True)")
    p.add_argument("--sla-taus-ms", default="50,100,200", help="Comma-separated SLA wait budgets (ms)")
    p.add_argument("--sla-arrival-rps", type=float, default=80.0, help="Poisson arrival rate (requests/sec) for SLA replay")
    p.add_argument("--run-l2", action=argparse.BooleanOptionalAction, default=True, help="Run L2 nested scaling scales (default: True)")
    p.add_argument("--scale-vehicles", default="12,32,64,all", help="Comma-separated nested vehicle scale sizes for L2")
    p.add_argument("--spec-a", default=DEFAULT_SPECIALISTS["A"], help="P0 Task A external specialist (default: random_forest)")
    p.add_argument("--spec-b", default=DEFAULT_SPECIALISTS["B"], help="P0 Task B external specialist (default: mlp)")
    p.add_argument("--spec-c", default=DEFAULT_SPECIALISTS["C"], help="P0 Task C external specialist (default: transformer)")
    p.add_argument("--input-cache-mib", type=int, default=4096, help="Bounded LRU input tensor cache capacity (MiB)")
    p.add_argument("--archive-cache-mib", type=int, default=2048, help="Bounded archive cache capacity (MiB)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for RF and PyTorch CPU ops")
    p.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    p.add_argument("--resume", action="store_true", help="Resume from atomic stage checkpoints")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
