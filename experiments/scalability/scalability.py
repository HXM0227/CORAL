#!/usr/bin/env python3
"""Replay simultaneous and streaming vehicle requests."""


import sys
sys.dont_write_bytecode = True

import os
import warnings

# Silence sklearn/joblib parallel & version warnings before any library or worker starts
for _mod in (r"sklearn.*", r"joblib.*", r"pypots.*"):
    warnings.filterwarnings("ignore", category=UserWarning, module=_mod)
    warnings.filterwarnings("ignore", category=FutureWarning, module=_mod)
_pw_filters = (
    "ignore::UserWarning:sklearn.utils.parallel",
    "ignore::UserWarning:sklearn",
    "ignore::FutureWarning:sklearn",
)
_pw_existing = [s.strip() for s in os.environ.get("PYTHONWARNINGS", "").split(",") if s.strip()]
for _flt in _pw_filters:
    if _flt not in _pw_existing:
        _pw_existing.append(_flt)
os.environ["PYTHONWARNINGS"] = ",".join(_pw_existing)

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
import gc
import hashlib
import sampling_keys as sampling
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent

import serving_engine as serving


PREFIX = "scalability"
STATUS = "complete_scalability"
VERSION = "CORAL-SCALABILITY"
MIB = serving.MIB
DEFAULT_BURST_POPULATIONS = "10,50,100,300,500,1000,2000"
DEFAULT_SUSTAINED_POPULATIONS = "10,50,100,300,600,900,1000,1200,1500,1800"
DEFAULT_PLANS = "P4_coral_width_batch,P3_coral_fifo,P0_specialists,SERIES_patchtst_gpu,SERIES_itransformer_gpu"
DEFAULT_SLA_THRESHOLDS_MS = (500.0, 1000.0, 2000.0, 5000.0)

SCALABILITY_PLANS = {
    "P4_coral_width_batch": dict(
        label="CORAL (P4, width-aware batching)", engine="coral", mode="width_aware",
        width_aware=True, shared_bc=True, gpu_base=True, source="coral", method="coral",
    ),
    "P3_coral_fifo": dict(
        label="CORAL (P3: FIFO)", engine="coral", mode="fifo",
        width_aware=False, shared_bc=True, gpu_base=True, source="coral", method="coral",
    ),
    "P1_coral_noshare": dict(
        label="CORAL (P1: No-Share)", engine="coral", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=True, source="coral", method="coral",
    ),
    "P0_specialists": dict(
        label="P0 (RF+MLP+Transf.)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="evaluation", method="p0_champions",
    ),
    "SERIES_patchtst_gpu": dict(
        label="PatchTST (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="train_series", method="patchtst",
    ),
    "SERIES_itransformer_gpu": dict(
        label="iTransformer (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="train_series", method="itransformer",
    ),
    "SERIES_timesnet_gpu": dict(
        label="TimesNet (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="train_series", method="timesnet",
    ),
    "SERIES_saits_gpu": dict(
        label="SAITS (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="train_series", method="saits",
    ),
    "TSFM_moment_gpu": dict(
        label="MOMENT-1-Small (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="series_tsfm", method="moment_1_small",
    ),
    "TSFM_chronos_gpu": dict(
        label="Chronos-Bolt (All-GPU)", engine="specialists", mode="fifo",
        width_aware=False, shared_bc=False, gpu_base=False, source="series_tsfm", method="chronos_bolt_small",
    ),
}


# 1. Stratified population Instantiation (Faithful Width Mix from N=10 to N=2000+)


def allocate_stratified_counts(group_sizes: dict, target_n: int) -> dict:
    """Largest-remainder proportional allocation preserving population width mix."""
    serving.require(target_n > 0, f"target_n must be positive, got {target_n}")
    nonempty = {k: int(v) for k, v in group_sizes.items() if int(v) > 0}
    total = sum(nonempty.values())
    serving.require(total > 0, "group_sizes has no positive entries")

    raw = {k: (target_n * cnt) / float(total) for k, cnt in nonempty.items()}
    alloc = {k: int(math.floor(val)) for k, val in raw.items()}
    rem = int(target_n - sum(alloc.values()))
    if rem > 0:
        order = sorted(nonempty.keys(), key=lambda k: (-(raw[k] - alloc[k]), k))
        for k in order[:rem]:
            alloc[k] += 1
    if target_n >= len(nonempty):
        zeros = [k for k in sorted(nonempty) if alloc[k] == 0]
        for zk in zeros:
            donor = max(nonempty.keys(), key=lambda k: (alloc[k], raw[k] - alloc[k], -k))
            if alloc[donor] > 1:
                alloc[donor] -= 1
                alloc[zk] += 1
    assert sum(alloc.values()) == target_n
    return alloc


def index_prototype_pool(base_requests):

    by_car = defaultdict(list)
    car_group = {}
    for req in base_requests:
        by_car[req.vehicle_id].append(req)
        car_group[req.vehicle_id] = int(req.width_group_id)
    for car in by_car:
        by_car[car].sort(key=lambda r: r.window_id)

    cars_by_group = defaultdict(list)
    for car, gid in car_group.items():
        cars_by_group[gid].append(car)
    for gid in cars_by_group:
        cars_by_group[gid].sort(
            key=lambda c: (hashlib.sha256(f"{sampling.VEHICLE_ORDER}{gid}:{c}".encode("utf-8")).hexdigest(), c)
        )
    return dict(by_car), dict(cars_by_group)


def instantiate_population_slots(by_car: dict, cars_by_group: dict, n_vehicles: int):
    """Instantiate `n_vehicles` population members preserving the empirical 4-group width mix."""
    group_sizes = {gid: len(cars) for gid, cars in cars_by_group.items() if cars}
    alloc = allocate_stratified_counts(group_sizes, int(n_vehicles))
    slots = []
    for gid in sorted(alloc):
        cars = cars_by_group[gid]
        need = alloc[gid]
        for idx in range(need):
            proto_car = cars[idx % len(cars)]
            copy_idx = idx // len(cars)
            virt_id = proto_car if copy_idx == 0 else f"{proto_car}__rep{copy_idx}"
            slots.append((virt_id, proto_car, gid))
    return slots, alloc


def _clone_request(proto: serving.ServingRequest, req_id: int, virtual_vehicle_id: str) -> serving.ServingRequest:
    return serving.ServingRequest(
        request_id=int(req_id),
        vehicle_id=virtual_vehicle_id,
        window_id=proto.window_id,
        episode_id=proto.episode_id,
        cutoff_ns=proto.cutoff_ns,
        cell_count=proto.cell_count,
        probe_count=proto.probe_count,
        motor_count=proto.motor_count,
        entity_width=proto.entity_width,
        width_group_id=proto.width_group_id,
        tasks=proto.tasks,
        query_type=proto.query_type,
        archive_sha256=proto.archive_sha256,
    )


def build_burst_snapshot_requests(by_car: dict, cars_by_group: dict, n_vehicles: int,
                                  seed: int, repeat_idx: int = 0):
    """Build a simultaneous single-instant snapshot of `n_vehicles` (1 query per EV)."""
    slots, alloc = instantiate_population_slots(by_car, cars_by_group, n_vehicles)
    raw = []
    proto_seen = set()
    for slot_idx, (virt_id, proto_car, _gid) in enumerate(slots):
        proto_seen.add(proto_car)
        wins = by_car[proto_car]
        h_win = int(hashlib.sha256(
            f"{sampling.BURST_WINDOW}{seed}:{repeat_idx}:{virt_id}:{slot_idx}".encode("utf-8")
        ).hexdigest()[:8], 16)
        proto_req = wins[h_win % len(wins)]
        order_key = hashlib.sha256(
            f"{sampling.BURST_ORDER}{seed}:{repeat_idx}:{virt_id}:{slot_idx}".encode("utf-8")
        ).hexdigest()
        raw.append((order_key, virt_id, proto_req))
    raw.sort(key=lambda item: item[0])
    requests = [_clone_request(item[2], idx, item[1]) for idx, item in enumerate(raw)]
    return requests, len(proto_seen), alloc


def compute_stream_request_count(n_vehicles: int, period_seconds: float,
                                 sim_horizon_seconds: float,
                                 min_requests: int, max_requests: int) -> int:
    """Compute stream length for sustained concurrent replay at rate lambda = N / P."""
    offered_rps = float(n_vehicles) / float(period_seconds)
    target = int(round(offered_rps * float(sim_horizon_seconds)))
    return max(int(min_requests), min(int(max_requests), target))


def build_sustained_stream_requests(by_car: dict, cars_by_group: dict, n_vehicles: int,
                                    n_requests: int, seed: int):
    """Build interleaved multi-period request stream drawn from `n_vehicles` active EVs."""
    slots, alloc = instantiate_population_slots(by_car, cars_by_group, n_vehicles)
    proto_seen = {proto_car for _, proto_car, _ in slots}
    rng = np.random.default_rng(
        int(hashlib.sha256(f"{sampling.STREAM}{seed}:{n_vehicles}:{n_requests}".encode("utf-8")).hexdigest()[:8], 16)
    )
    slot_indices = []
    full_rounds = n_requests // len(slots)
    rem = n_requests % len(slots)
    for _ in range(full_rounds):
        perm = rng.permutation(len(slots))
        slot_indices.extend(int(i) for i in perm)
    if rem > 0:
        perm = rng.permutation(len(slots))[:rem]
        slot_indices.extend(int(i) for i in perm)

    car_cursor = Counter()
    requests = []
    for req_id, s_idx in enumerate(slot_indices):
        virt_id, proto_car, _gid = slots[s_idx]
        wins = by_car[proto_car]
        offset = int(hashlib.sha256(f"{sampling.OFFSET}{seed}:{virt_id}".encode("utf-8")).hexdigest()[:8], 16)
        w_idx = (offset + car_cursor[virt_id]) % len(wins)
        car_cursor[virt_id] += 1
        requests.append(_clone_request(wins[w_idx], req_id, virt_id))
    return requests, len(proto_seen), alloc


def load_train_series_plan_models(train_series_dir: Path, method: str, steps: int,
                             grid_seconds: int, device: torch.device):

    import series_adapters as full_models

    root = Path(train_series_dir).expanduser().resolve()
    report = serving.b.read_json(root / "train_series_run_report.json")
    frozen = serving.b.read_json(root / "frozen_models.json")
    opts = report["config"]["options"]
    caps = (int(opts["max_cells"]), int(opts["max_probes"]), int(opts["max_motors"]))
    interface = full_models.Interface(*caps)
    ckpts = {(row["train_task"], row["method"]): row for row in frozen["checkpoints"]}

    specialists = {}
    disk_bytes = 0
    param_count = 0
    for task in ("A", "B", "C"):
        serving.require((task, method) in ckpts, f"Missing SERIES checkpoint for {task}/{method} in {root}")
        row = ckpts[(task, method)]
        path = (root / row["checkpoint"]).resolve()
        serving.require(path.is_file(), f"Missing SERIES weight file: {path}")
        serving.require(serving.f.sha256(path) == row["sha256"], f"SHA mismatch for SERIES weight: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        serving.require(saved.get("task") == task and saved.get("method") == method,
                   f"Wrong SERIES checkpoint identity: {task}/{method}")
        model = full_models.make_model(method, task, int(steps), interface, int(row["width"]), int(grid_seconds))
        model.load_state_dict(saved["model"], strict=True)
        model.requires_grad_(False).eval().to(device)
        specialists[task] = ({}, {method: model})
        disk_bytes += path.stat().st_size
        param_count += sum(p.numel() for p in model.parameters())
    meta = dict(
        method=method,
        source="train_series",
        fixed_wide_slots=2 + caps[0] + caps[1] + caps[2],
        fixed_wide_features=int(interface.features),
        params=int(param_count),
        disk_mb=disk_bytes / 1e6,
    )
    return specialists, meta


def load_series_tsfm_plan_models(series_tsfm_dir: Path, method: str, device: torch.device):

    import foundation_models as tsfm_models

    root = Path(series_tsfm_dir).expanduser().resolve()
    report = serving.b.read_json(root / "foundation_baselines_run_report.json")
    frozen = serving.b.read_json(root / "frozen_models.json")
    cfg = report["config"]
    opts = cfg["options"]
    caps = (int(opts["max_cells"]), int(opts["max_probes"]), int(opts["max_motors"]))
    interface = tsfm_models.Interface(*caps)
    settings = cfg["encoder_configs"][method]
    ckpts = {(row["train_task"], row["method"]): row for row in frozen["checkpoints"]}

    specialists = {}
    disk_bytes = 0
    param_count = 0
    for task in ("A", "B", "C"):
        serving.require((task, method) in ckpts, f"Missing TSFM checkpoint for {task}/{method} in {root}")
        row = ckpts[(task, method)]
        path = (root / row["checkpoint"]).resolve()
        serving.require(path.is_file(), f"Missing TSFM weight file: {path}")
        serving.require(serving.f.sha256(path) == row["sha256"], f"SHA mismatch for TSFM weight: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        serving.require(saved.get("task") == task and saved.get("method") == method,
                   f"Wrong TSFM checkpoint identity: {task}/{method}")
        model = tsfm_models.TaskModel(
            method, task, settings, interface, int(opts["width"]), int(opts["series_chunk"]),
        )
        model.load_state_dict(saved["model"], strict=True)
        model.requires_grad_(False).eval().to(device)
        specialists[task] = ({}, {method: model})
        disk_bytes += path.stat().st_size
        param_count += sum(p.numel() for p in model.parameters())
    meta = dict(
        method=method,
        source="series_tsfm",
        fixed_wide_slots=2 + caps[0] + caps[1] + caps[2],
        fixed_wide_features=int(interface.features),
        params=int(param_count),
        disk_mb=disk_bytes / 1e6,
    )
    return specialists, meta


def move_plan_models(obj, device: torch.device):

    if obj is None:
        return
    if isinstance(obj, dict) and all(isinstance(v, tuple) and len(v) == 2 for v in obj.values()):
        # specialists dict: {task: (tabular_dict, neural_dict)}
        for _task, (_tab, neural) in obj.items():
            for model in neural.values():
                model.to(device)
    elif isinstance(obj, dict):
        for model in obj.values():
            if hasattr(model, "to"):
                model.to(device)


def release_gpu_cache(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    gc.collect()


def _execute_plan_batch(plan_name, batch_reqs, pipe, bundle, specialists, device,
                        available_fields, threads, counters, fixed_wide_slots: int = 0):
    spec = SCALABILITY_PLANS[plan_name]
    serving.sync_device(device)
    t0 = time.perf_counter()
    prepared = pipe.prepare_batch(batch_reqs, need_cpu_b_history=False, share_window_read=True)
    if spec["engine"] == "coral":
        outputs = serving.execute_coral_batch(
            batch_reqs, prepared, bundle, device,
            shared_bc=spec["shared_bc"], use_gpu_base=spec["gpu_base"], counters=counters,
        )
    else:
        outputs = serving.execute_specialists_batch(
            batch_reqs, prepared, specialists, device, threads, counters=counters,
        )
        if fixed_wide_slots > 0:
            # Record true fixed-width table allocation across every task forward pass
            for task, kind in (("A", "masked"), ("B", "visible"), ("C", "visible")):
                idx_t = [i for i, req in enumerate(batch_reqs) if task in req.tasks]
                if idx_t:
                    counters["fixed_wide_allocated_slots"] += len(idx_t) * int(fixed_wide_slots)
                    counters["fixed_wide_active_slots"] += sum(
                        int(prepared[kind][i]["inputs"]["x"].shape[1]) for i in idx_t
                    )
    resp = serving.finalize_batch_responses(batch_reqs, outputs, prepared, available_fields)
    serving.sync_device(device)
    exec_ms = (time.perf_counter() - t0) * 1000.0
    return exec_ms, resp


@torch.inference_mode()
def run_burst_snapshot_case(plan_name: str, batch_size: int, n_vehicles: int,
                            repeats: int, warmup_batches: int,
                            by_car: dict, cars_by_group: dict,
                            pipe, bundle, specialists, device, available_fields,
                            threads: int, seed: int, fixed_wide_slots: int = 0):
    """Benchmark simultaneous arrival of `n_vehicles` queries at t = 0."""
    spec = SCALABILITY_PLANS[plan_name]
    release_gpu_cache(device)

    try:
        warm_reqs, _, _ = build_burst_snapshot_requests(by_car, cars_by_group, n_vehicles, seed, repeat_idx=999)
        warm_batches = serving.make_width_aware_batches(warm_reqs, batch_size) if spec["width_aware"] else serving.make_fifo_batches(warm_reqs, batch_size)
        for wi in range(min(warmup_batches, len(warm_batches))):
            _execute_plan_batch(
                plan_name, warm_batches[wi], pipe, bundle, specialists,
                device, available_fields, threads, Counter(), fixed_wide_slots=fixed_wide_slots,
            )

        counters = Counter()
        makespans_ms = []
        all_veh_resp_ms = []
        resp_by_group = defaultdict(list)
        total_reqs = total_tasks = valid_reqs = complete_reqs = valid_tasks = complete_tasks = 0
        total_batches = 0
        unique_proto = 0
        width_alloc = {}

        with serving.ResourceMonitor(device) as mon:
            for rep in range(repeats):
                reqs, unique_proto, width_alloc = build_burst_snapshot_requests(
                    by_car, cars_by_group, n_vehicles, seed, repeat_idx=rep,
                )
                batches = serving.make_width_aware_batches(reqs, batch_size) if spec["width_aware"] else serving.make_fifo_batches(reqs, batch_size)
                elapsed_ms = 0.0
                for batch in batches:
                    exec_ms, resp = _execute_plan_batch(
                        plan_name, batch, pipe, bundle, specialists,
                        device, available_fields, threads, counters, fixed_wide_slots=fixed_wide_slots,
                    )
                    elapsed_ms += exec_ms
                    total_batches += 1
                    for req in batch:
                        all_veh_resp_ms.append(elapsed_ms)
                        resp_by_group[req.width_group_id].append(elapsed_ms)
                    total_reqs += len(batch)
                    total_tasks += sum(len(req.tasks) for req in batch)
                    valid_reqs += resp["valid_requests"]
                    complete_reqs += resp["complete_requests"]
                    valid_tasks += resp["valid_tasks"]
                    complete_tasks += resp["complete_tasks"]
                makespans_ms.append(elapsed_ms)

        ms_arr = np.asarray(makespans_ms, dtype=np.float64)
        resp_arr = np.asarray(all_veh_resp_ms, dtype=np.float64)
        mean_makespan_ms = float(np.mean(ms_arr))
        median_makespan_ms = float(np.median(ms_arr))
        total_sec = float(np.sum(ms_arr)) / 1000.0
        if fixed_wide_slots > 0 and counters["fixed_wide_active_slots"] > 0:
            pad_ratio = counters["fixed_wide_allocated_slots"] / counters["fixed_wide_active_slots"]
        else:
            act_e = counters["active_entities"]
            pad_e = counters["padded_entities"]
            pad_ratio = (pad_e / act_e) if act_e > 0 else 1.0

        row = dict(
            part="BURST_burst",
            plan=plan_name,
            plan_label=spec["label"],
            engine=spec["engine"],
            source=spec["source"],
            batch_size=int(batch_size),
            population_vehicles=int(n_vehicles),
            unique_prototype_vehicles=int(unique_proto),
            repeats=int(repeats),
            status="OK",
            tasks_per_snapshot=float(total_tasks / max(repeats, 1)),
            mean_batches_per_snapshot=float(total_batches / max(repeats, 1)),
            makespan_mean_ms=mean_makespan_ms,
            makespan_median_ms=median_makespan_ms,
            makespan_std_ms=float(np.std(ms_arr, ddof=0)),
            makespan_max_ms=float(np.max(ms_arr)),
            vehicles_per_second=(total_reqs / total_sec) if total_sec > 0 else 0.0,
            queries_per_second=(total_tasks / total_sec) if total_sec > 0 else 0.0,
            veh_resp_p50_ms=float(np.percentile(resp_arr, 50)),
            veh_resp_p95_ms=float(np.percentile(resp_arr, 95)),
            veh_resp_p99_ms=float(np.percentile(resp_arr, 99)),
            veh_resp_mean_ms=float(np.mean(resp_arr)),
            fits_10s_cycle=bool(mean_makespan_ms <= 10000.0),
            fits_60s_cycle=bool(mean_makespan_ms <= 60000.0),
            padding_ratio=pad_ratio,
            non_pad_utilization_pct=100.0 / pad_ratio,
            valid_request_rate=(valid_reqs / total_reqs) if total_reqs else 0.0,
            complete_task_rate=(complete_tasks / total_tasks) if total_tasks else 0.0,
            coral_encoder_calls=int(counters["coral_encoder_calls"]),
            coral_encoder_reuses=int(counters["coral_encoder_reuses"]),
            specialist_calls=int(counters["specialist_calls"]),
            cuda_peak_allocated_mib=mon.row["cuda_peak_allocated_mib"],
            cuda_peak_reserved_mib=mon.row["cuda_peak_reserved_mib"],
            rss_peak_mib=mon.row["rss_peak_mib"],
            width_alloc_json=json.dumps({str(k): int(v) for k, v in sorted(width_alloc.items())}),
        )
        group_rows = []
        for gid, gname, _, _ in serving.WIDTH_GROUP_SPECS:
            vals = resp_by_group.get(gid, [])
            if vals:
                va = np.asarray(vals, dtype=np.float64)
                group_rows.append(dict(
                    part="BURST_burst",
                    plan=plan_name,
                    batch_size=int(batch_size),
                    population_vehicles=int(n_vehicles),
                    width_group_id=gid,
                    width_group_name=gname,
                    served_requests=len(vals),
                    p50_ms=float(np.percentile(va, 50)),
                    p95_ms=float(np.percentile(va, 95)),
                    p99_ms=float(np.percentile(va, 99)),
                    mean_ms=float(np.mean(va)),
                ))
        return row, group_rows
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" not in msg.lower():
            raise
        release_gpu_cache(device)
        return dict(
            part="BURST_burst", plan=plan_name, plan_label=spec["label"], engine=spec["engine"],
            source=spec["source"], batch_size=int(batch_size), population_vehicles=int(n_vehicles),
            unique_prototype_vehicles=min(int(n_vehicles), len(by_car)), repeats=int(repeats),
            status="OOM", error_message=msg[:240],
        ), []


@torch.inference_mode()
def run_sustained_streaming_case(plan_name: str, max_batch: int, n_vehicles: int,
                                 period_seconds: float, tau_wait_ms: float,
                                 sim_horizon_seconds: float, min_requests: int,
                                 max_requests: int, by_car: dict, cars_by_group: dict,
                                 pipe, bundle, specialists, device, available_fields,
                                 threads: int, seed: int, fixed_wide_slots: int = 0):
    """Event-driven real-GPU/CPU replay of `n_vehicles` querying once per `period_seconds`."""
    spec = SCALABILITY_PLANS[plan_name]
    mode = spec["mode"]
    offered_rps = float(n_vehicles) / float(period_seconds)
    n_req = compute_stream_request_count(
        n_vehicles, period_seconds, sim_horizon_seconds, min_requests, max_requests,
    )
    requests, unique_proto, width_alloc = build_sustained_stream_requests(
        by_car, cars_by_group, n_vehicles, n_req, seed,
    )
    arr_ms = serving.generate_arrival_times_ms(n_req, offered_rps, seed)
    release_gpu_cache(device)

    lane_ids = (0, 1, 2, 3) if mode == "width_aware" else (0,)
    eff_max_batch = int(max_batch)
    eff_tau = float(tau_wait_ms)
    queues = {lid: deque() for lid in lane_ids}

    def lane_for(req):
        return req.width_group_id if mode == "width_aware" else 0

    try:
        warm = requests[:min(eff_max_batch, n_req)]
        _execute_plan_batch(
            plan_name, warm, pipe, bundle, specialists,
            device, available_fields, threads, Counter(), fixed_wide_slots=fixed_wide_slots,
        )

        next_i = 0
        sim_now = 0.0
        counters = Counter()
        latencies_all = []
        latencies_by_group = defaultdict(list)
        batch_sizes_used = []
        total_exec_ms = 0.0
        total_tasks = valid_reqs = complete_reqs = valid_tasks = complete_tasks = 0

        with serving.ResourceMonitor(device) as mon:
            wall_t0 = time.perf_counter()
            while next_i < n_req or any(queues[l] for l in lane_ids):
                while next_i < n_req and arr_ms[next_i] <= sim_now + 1e-9:
                    req = requests[next_i]
                    queues[lane_for(req)].append((req, float(arr_ms[next_i])))
                    next_i += 1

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
                    next_events = []
                    if next_i < n_req:
                        next_events.append(float(arr_ms[next_i]))
                    for lid in lane_ids:
                        if queues[lid]:
                            next_events.append(queues[lid][0][1] + eff_tau)
                    sim_now = min(next_events)
                    continue

                q = queues[ready_lane]
                batch_pairs = [q.popleft() for _ in range(min(eff_max_batch, len(q)))]
                batch_reqs = [p[0] for p in batch_pairs]
                batch_sizes_used.append(len(batch_reqs))

                exec_ms, resp = _execute_plan_batch(
                    plan_name, batch_reqs, pipe, bundle, specialists,
                    device, available_fields, threads, counters, fixed_wide_slots=fixed_wide_slots,
                )
                total_exec_ms += exec_ms
                sim_now += exec_ms
                total_tasks += sum(len(req.tasks) for req in batch_reqs)
                valid_reqs += resp["valid_requests"]
                complete_reqs += resp["complete_requests"]
                valid_tasks += resp["valid_tasks"]
                complete_tasks += resp["complete_tasks"]

                for req, t_arr in batch_pairs:
                    lat = sim_now - t_arr
                    latencies_all.append(lat)
                    latencies_by_group[req.width_group_id].append(lat)
            real_wall_s = time.perf_counter() - wall_t0

        sim_duration_s = max(sim_now / 1000.0, 1e-9)
        arrival_span_s = max(float(arr_ms[-1]) / 1000.0, 1e-9)
        drain_backlog_ms = max(0.0, sim_now - float(arr_ms[-1]))
        served_rps = n_req / sim_duration_s
        served_qps = total_tasks / sim_duration_s
        capacity_rps = n_req / max(total_exec_ms / 1000.0, 1e-9)
        served_vehicles_per_period = served_rps * float(period_seconds)
        throughput_attainment = served_rps / max(offered_rps, 1e-9)
        busy_frac = total_exec_ms / max(sim_now, 1e-9)
        if fixed_wide_slots > 0 and counters["fixed_wide_active_slots"] > 0:
            pad_ratio = counters["fixed_wide_allocated_slots"] / counters["fixed_wide_active_slots"]
        else:
            act_e = counters["active_entities"]
            pad_e = counters["padded_entities"]
            pad_ratio = (pad_e / act_e) if act_e > 0 else 1.0

        lat_arr = np.asarray(latencies_all, dtype=np.float64)
        p50_ms = float(np.percentile(lat_arr, 50))
        p95_ms = float(np.percentile(lat_arr, 95))
        p99_ms = float(np.percentile(lat_arr, 99))

        row = dict(
            part="STREAMING_sustained",
            plan=plan_name,
            plan_label=spec["label"],
            engine=spec["engine"],
            source=spec["source"],
            mode=mode,
            max_batch=eff_max_batch,
            tau_wait_ms=eff_tau,
            period_seconds=float(period_seconds),
            population_vehicles=int(n_vehicles),
            unique_prototype_vehicles=int(unique_proto),
            offered_rps=offered_rps,
            requests=int(n_req),
            total_tasks=int(total_tasks),
            batches=len(batch_sizes_used),
            mean_batch_size=float(np.mean(batch_sizes_used)),
            status="OK",
            arrival_span_s=arrival_span_s,
            sim_duration_s=sim_duration_s,
            real_wall_s=real_wall_s,
            total_exec_s=total_exec_ms / 1000.0,
            drain_backlog_ms=drain_backlog_ms,
            gpu_busy_frac=busy_frac,
            served_rps=served_rps,
            served_qps=served_qps,
            capacity_rps=capacity_rps,
            served_vehicles_per_period=served_vehicles_per_period,
            throughput_attainment=throughput_attainment,
            p50_ms=p50_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            mean_lat_ms=float(np.mean(lat_arr)),
            sla_500ms_pass=bool(p99_ms <= 500.0 and throughput_attainment >= 0.95),
            sla_1000ms_pass=bool(p99_ms <= 1000.0 and throughput_attainment >= 0.95),
            sla_2000ms_pass=bool(p99_ms <= 2000.0 and throughput_attainment >= 0.95),
            sla_5000ms_pass=bool(p99_ms <= 5000.0 and throughput_attainment >= 0.95),
            padding_ratio=pad_ratio,
            non_pad_utilization_pct=100.0 / pad_ratio,
            valid_request_rate=(valid_reqs / n_req) if n_req else 0.0,
            complete_task_rate=(complete_tasks / total_tasks) if total_tasks else 0.0,
            coral_encoder_calls=int(counters["coral_encoder_calls"]),
            coral_encoder_reuses=int(counters["coral_encoder_reuses"]),
            specialist_calls=int(counters["specialist_calls"]),
            cuda_peak_allocated_mib=mon.row["cuda_peak_allocated_mib"],
            cuda_peak_reserved_mib=mon.row["cuda_peak_reserved_mib"],
            rss_peak_mib=mon.row["rss_peak_mib"],
            width_alloc_json=json.dumps({str(k): int(v) for k, v in sorted(width_alloc.items())}),
        )
        group_rows = []
        for gid, gname, _, _ in serving.WIDTH_GROUP_SPECS:
            vals = latencies_by_group.get(gid, [])
            if vals:
                va = np.asarray(vals, dtype=np.float64)
                group_rows.append(dict(
                    part="STREAMING_sustained",
                    plan=plan_name,
                    max_batch=eff_max_batch,
                    tau_wait_ms=eff_tau,
                    period_seconds=float(period_seconds),
                    population_vehicles=int(n_vehicles),
                    offered_rps=offered_rps,
                    width_group_id=gid,
                    width_group_name=gname,
                    requests=len(vals),
                    p50_ms=float(np.percentile(va, 50)),
                    p95_ms=float(np.percentile(va, 95)),
                    p99_ms=float(np.percentile(va, 99)),
                    mean_ms=float(np.mean(va)),
                ))
        return row, group_rows
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" not in msg.lower():
            raise
        release_gpu_cache(device)
        return dict(
            part="STREAMING_sustained", plan=plan_name, plan_label=spec["label"], engine=spec["engine"],
            source=spec["source"], mode=mode, max_batch=eff_max_batch, tau_wait_ms=eff_tau,
            period_seconds=float(period_seconds), population_vehicles=int(n_vehicles),
            unique_prototype_vehicles=min(int(n_vehicles), len(by_car)),
            offered_rps=offered_rps, requests=int(n_req), status="OOM", error_message=msg[:240],
        ), []


# 6. SLA Capacity Summarizer & Memory Ledger


def summarize_sla_capacity(sustained_rows: list, sla_thresholds_ms=DEFAULT_SLA_THRESHOLDS_MS,
                           min_attainment: float = 0.95) -> list:
    """For each (plan, max_batch, sla_p99_ms), compute max sustainable EV count N_max."""
    by_key = defaultdict(list)
    for row in sustained_rows:
        if row.get("status") != "OK":
            continue
        by_key[(row["plan"], int(row["max_batch"]), float(row["period_seconds"]), float(row["tau_wait_ms"]))].append(row)

    summary = []
    for (plan, bsz, period_s, tau_ms), rows in sorted(by_key.items()):
        rows_sorted = sorted(rows, key=lambda r: int(r["population_vehicles"]))
        peak_served_rps = max(float(r["served_rps"]) for r in rows_sorted)
        peak_qps = max(float(r["served_qps"]) for r in rows_sorted)
        peak_vram = max(
            float(r["cuda_peak_allocated_mib"]) for r in rows_sorted
            if r.get("cuda_peak_allocated_mib") is not None
        ) if any(r.get("cuda_peak_allocated_mib") is not None for r in rows_sorted) else None
        complete_rate = float(np.mean([float(r["complete_task_rate"]) for r in rows_sorted]))

        for sla_ms in sla_thresholds_ms:
            passing = [
                r for r in rows_sorted
                if float(r["p99_ms"]) <= float(sla_ms)
                and float(r["throughput_attainment"]) >= float(min_attainment)
            ]
            if passing:
                best = max(passing, key=lambda r: int(r["population_vehicles"]))
                n_max = int(best["population_vehicles"])
                best_p99 = float(best["p99_ms"])
                best_rps = float(best["served_rps"])
            else:
                n_max = 0
                best_p99 = None
                best_rps = 0.0
            summary.append(dict(
                plan=plan,
                plan_label=SCALABILITY_PLANS[plan]["label"],
                max_batch=bsz,
                period_seconds=period_s,
                tau_wait_ms=tau_ms,
                sla_p99_ms=float(sla_ms),
                max_vehicles_tested_pass=n_max,
                equiv_vehicles_60s=int(round(n_max * (60.0 / period_s))),
                equiv_vehicles_300s=int(round(n_max * (300.0 / period_s))),
                p99_at_n_max_ms=best_p99,
                served_rps_at_n_max=best_rps,
                peak_served_rps=peak_served_rps,
                peak_served_qps=peak_qps,
                complete_task_rate=complete_rate,
                peak_vram_mib=peak_vram,
            ))
    return summary


def build_memory_scaling_ledger(cache_used_mib: float, unique_windows: int,
                                extra_model_meta: dict = None,
                                coral_model_mb: float = 2.39,
                                p0_model_mb: float = 80.02,
                                per_vehicle_model_mb: float = 13.36,
                                population_points=(10, 100, 1000, 10000)):
    """Combine empirical per-window buffer memory with O(1) vs O(N) model footprint."""
    mib_per_window = (cache_used_mib / max(unique_windows, 1)) if unique_windows > 0 else 0.0
    extra = extra_model_meta or {}
    rows = []
    for n_ev in population_points:
        row = dict(
            population_vehicles=int(n_ev),
            coral_model_mb=float(coral_model_mb),
            p0_shared_model_mb=float(p0_model_mb),
            per_vehicle_models_mb=float(per_vehicle_model_mb * n_ev),
            per_vehicle_models_gb=float(per_vehicle_model_mb * n_ev / 1000.0),
            active_window_buffer_mb_per_ev=float(mib_per_window * 1.048576),
            active_population_buffer_gb=float(mib_per_window * 1.048576 * n_ev / 1000.0),
        )
        for pname, meta in sorted(extra.items()):
            row[f"{pname}_model_mb"] = float(meta["disk_mb"])
        rows.append(row)
    return rows


# 7. Reporting & Checkpoint Helpers


def _fmt(val, fmt=".1f", na="N/A"):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return na
    return format(val, fmt)


def format_scalability_summary_report(cfg: dict, burst_rows: list, sustained_rows: list,
                               sla_rows: list, mem_rows: list, drift_audit: dict,
                               plan_meta: dict = None) -> str:
    lines = [
        f"CORAL concurrent serving | role={cfg['role']} | optimizer_updates=0",
        f"Device: {cfg['device_name']} | coral seed={cfg['coral_seed']} | Plans={','.join(cfg.get('plans', []))} | "
        f"Prototypes={cfg['prototype_vehicles']} EVs ({cfg['prototype_windows']} windows)",
        "",
    ]

    if plan_meta:
        lines.append("=== 0. LOADED EXTERNAL ALL-GPU BASELINE METADATA ===")
        for pname, meta in sorted(plan_meta.items()):
            lines.append(
                f"  {pname:21s} | method={meta['method']:18s} | params={meta['params']:10d} | "
                f"disk={meta['disk_mb']:6.2f} MB | fixed_wide_slots={meta['fixed_wide_slots']}"
            )
        lines.append("")

    if burst_rows:
        lines.append("=== 1. SCALABILITY-A: SINGLE-INSTANT SIMULTANEOUS BURST SNAPSHOT (N EVs AT t=0) ===")
        lines.append(
            f"{'bsz':>3s} {'plan':21s} {'EVs':>5s} {'st':>3s} {'make_ms':>9s} {'veh/s':>7s} "
            f"{'qry/s':>7s} {'p50ms':>8s} {'p99ms':>8s} {'pad_x':>6s} {'util%':>6s} {'comp%':>6s} {'vramMiB':>8s} {'<=10s':>5s}"
        )
        for row in sorted(burst_rows, key=lambda r: (int(r["batch_size"]), int(r["population_vehicles"]), r["plan"])):
            if row["status"] != "OK":
                lines.append(f"{row['batch_size']:3d} {row['plan']:21s} {row['population_vehicles']:5d} {row['status']:>3s}")
                continue
            lines.append(
                f"{row['batch_size']:3d} {row['plan']:21s} {row['population_vehicles']:5d} {row['status']:>3s} "
                f"{row['makespan_mean_ms']:9.1f} {row['vehicles_per_second']:7.1f} {row['queries_per_second']:7.1f} "
                f"{row['veh_resp_p50_ms']:8.1f} {row['veh_resp_p99_ms']:8.1f} {row['padding_ratio']:6.3f} "
                f"{row['non_pad_utilization_pct']:6.1f} {100.0 * row['complete_task_rate']:6.1f} "
                f"{_fmt(row.get('cuda_peak_allocated_mib'), '.1f'):>8s} {'YES' if row['fits_10s_cycle'] else 'NO':>5s}"
            )
        lines.append("")

    if sustained_rows:
        lines.append(
            f"=== 2. SCALABILITY-B: SUSTAINED CONCURRENT POPULATION SERVING (Period P={cfg['period_seconds']:.1f}s, tau={cfg['tau_wait_ms']:.0f}ms) ==="
        )
        lines.append(
            f"{'bsz':>3s} {'plan':21s} {'EVs':>5s} {'off_rps':>7s} {'srv_rps':>7s} {'EV/10s':>7s} "
            f"{'p50ms':>8s} {'p99ms':>8s} {'busy%':>6s} {'util%':>6s} {'comp%':>6s} {'vramMiB':>8s} {'1sSLA':>5s}"
        )
        for row in sorted(sustained_rows, key=lambda r: (int(r["max_batch"]), int(r["population_vehicles"]), r["plan"])):
            if row["status"] != "OK":
                lines.append(f"{row['max_batch']:3d} {row['plan']:21s} {row['population_vehicles']:5d} {row['status']:>3s}")
                continue
            lines.append(
                f"{row['max_batch']:3d} {row['plan']:21s} {row['population_vehicles']:5d} "
                f"{row['offered_rps']:7.1f} {row['served_rps']:7.1f} {row['served_vehicles_per_period']:7.1f} "
                f"{row['p50_ms']:8.1f} {row['p99_ms']:8.1f} {100.0 * row['gpu_busy_frac']:6.1f} "
                f"{row['non_pad_utilization_pct']:6.1f} {100.0 * row['complete_task_rate']:6.1f} "
                f"{_fmt(row.get('cuda_peak_allocated_mib'), '.1f'):>8s} {'PASS' if row['sla_1000ms_pass'] else 'FAIL':>5s}"
            )
        lines.append("")

    if sla_rows:
        lines.append("=== 3. MAX SUSTAINABLE POPULATION SIZE (N_max UNDER p99 SLA & >=95% ATTAINMENT) ===")
        lines.append(
            f"{'bsz':>3s} {'plan':21s} {'SLA_p99':>8s} {'N_max(10s)':>10s} {'Equiv(60s)':>10s} "
            f"{'Equiv(5m)':>10s} {'p99@Nmax':>9s} {'peak_rps':>9s} {'comp%':>6s}"
        )
        for row in sla_rows:
            lines.append(
                f"{row['max_batch']:3d} {row['plan']:21s} {row['sla_p99_ms']:7.0f}ms "
                f"{row['max_vehicles_tested_pass']:10d} {row['equiv_vehicles_60s']:10d} "
                f"{row['equiv_vehicles_300s']:10d} {_fmt(row.get('p99_at_n_max_ms'), '.1f'):>9s} "
                f"{row['peak_served_rps']:9.1f} {100.0 * row['complete_task_rate']:6.1f}"
            )
        lines.append("")

    if mem_rows:
        lines.append("=== 4. MODEL STORAGE & ACTIVE WINDOW MEMORY LEDGER ===")
        lines.append(f"{'EVs':>7s} {'CORAL_MB':>9s} {'P0_MB':>8s} {'PerCar_GB':>10s} {'WinBuf_GB':>10s}")
        for row in mem_rows:
            lines.append(
                f"{row['population_vehicles']:7d} {row['coral_model_mb']:9.2f} {row['p0_shared_model_mb']:8.2f} "
                f"{row['per_vehicle_models_gb']:10.3f} {row['active_population_buffer_gb']:10.3f}"
            )
        lines.append("")

    if drift_audit:
        lines.append("=== 5. ANTI-THROTTLING HARDWARE DRIFT AUDIT ===")
        lines.append(
            f"anchor_baseline_ms={_fmt(drift_audit.get('baseline_anchor_ms'), '.3f')} | "
            f"anchor_max_drift_pct={_fmt(drift_audit.get('max_abs_drift_pct'), '.2f')}% | "
            f"thermal_or_power_drift_detected={drift_audit.get('thermal_or_power_drift_detected')} | "
            f"probes={len(drift_audit.get('probes', []))}"
        )
    return "\n".join(lines) + "\n"


def _write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_json_if_exists(path: Path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _parse_int_list(raw: str) -> list:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> list:
    return [x.strip() for x in raw.split(",") if x.strip()]


# 8. Main Orchestrator (Isolated Per-Plan GPU Residency)


def run(args):
    serving.configure_warning_hygiene()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    parts = set(_parse_str_list(args.parts))
    serving.require(parts <= {"burst", "sustained"}, f"Unknown parts: {parts}")
    plans = _parse_str_list(args.plans)
    for p in plans:
        serving.require(p in SCALABILITY_PLANS, f"Unknown plan: {p}; expected subset of {sorted(SCALABILITY_PLANS)}")
    batch_sizes = _parse_int_list(args.batch_sizes)
    burst_populations = _parse_int_list(args.burst_populations)
    sustained_populations = _parse_int_list(args.sustained_populations)

    need_train_series = any(SCALABILITY_PLANS[p]["source"] == "train_series" for p in plans)
    need_series_tsfm = any(SCALABILITY_PLANS[p]["source"] == "series_tsfm" for p in plans)
    coral_dir = Path(args.coral_dir).expanduser().resolve()
    evaluation_dir = Path(args.evaluation_dir).expanduser().resolve()
    serving.require(coral_dir.is_dir(), f"Missing --coral-dir: {coral_dir}")
    serving.require(evaluation_dir.is_dir(), f"Missing --evaluation-dir: {evaluation_dir}")
    for p in (evaluation_dir, coral_dir):
        serving.require(out_dir != p and out_dir not in p.parents and p not in out_dir.parents,
                   f"Output directory overlaps input directory: {p}")
    if need_train_series:
        serving.require(args.train_series_dir and Path(args.train_series_dir).expanduser().is_dir(),
                   f"Selected SERIES all-GPU plan(s) require valid --series-full-dir, got: {args.train_series_dir}")
    if need_series_tsfm:
        serving.require(args.series_tsfm_dir and Path(args.series_tsfm_dir).expanduser().is_dir(),
                   f"Selected TSFM all-GPU plan(s) require valid --series-tsfm-dir, got: {args.series_tsfm_dir}")

    spec_names = dict(serving.DEFAULT_SPECIALISTS)
    cpu_device = torch.device("cpu")


    evaluation_plan, evaluation_freeze_sha = serving.evaluation.read_seal(evaluation_dir)
    evaluation_report = serving.b.read_json(evaluation_dir / serving.evaluation.REPORT)
    serving.require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_freeze_sha,
               "EVALUATION directory does not hold a completed sealed freeze")
    request = evaluation_plan["request"]
    ctx, split, steps = serving.evaluation.open_context(dict(
        request,
        paths=dict(request["paths"], output_dir=str(out_dir)),
        options=dict(request["options"], device=args.device, threads=int(args.threads)),
    ))
    ctx_bindings = serving.evaluation.art.context_bindings(ctx)
    serving.require(split == evaluation_plan["split"] and steps == evaluation_plan["protocol"]["steps"] and ctx_bindings == evaluation_plan["context_sha256"],
               "Context differs from EVALUATION frozen protocol")
    coral_spec = serving.evaluate_coral.check_coral_validation(coral_dir, ctx, ctx_bindings)

    torch.set_num_threads(int(args.threads))
    if ctx.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    serving.require(ctx.device.type == "cuda" or args.allow_cpu, "CUDA required unless --allow-cpu is set")
    device_name = torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else platform.processor() or "CPU"

    cars = list(split[args.role])
    serving.require(cars, f"No vehicles found for role={args.role}")
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    available_fields = np.asarray(
        [ctx.scaler["fields"][name]["available"] for name in serving.n.FIELDS], dtype=bool
    )
    grid_seconds = int(ctx.settings["grid_seconds"])

    with closing(serving.sqlite3.connect(uri, uri=True)) as db, serving.threadpool_limits(limits=int(args.threads)):
        print(f"[SCALABILITY] Building prototype window pool on {len(cars)} {args.role} EVs ({args.windows_per_vehicle} win/EV)...", flush=True)
        base_requests, width_group_car_counts = serving.build_serving_workload(
            ctx, db, cars, int(args.windows_per_vehicle), int(args.selection_seed), pure_abc=False,
        )
        by_car, cars_by_group = index_prototype_pool(base_requests)

        print(f"[SCALABILITY] Warming in-memory feature buffer ({len(base_requests)} unique real windows)...", flush=True)
        pipe = serving.ServingInputPipeline(ctx, db, int(args.archive_cache_mib) * MIB, int(args.input_cache_mib) * MIB)
        t_warm = time.perf_counter()
        for b_chunk in serving.make_fifo_batches(base_requests, 32):
            pipe.prepare_batch(b_chunk, need_cpu_b_history=False, share_window_read=True)
        cache_build_s = time.perf_counter() - t_warm
        cache_used_mib = pipe.features.used / MIB
        print(f"[SCALABILITY] Feature buffer ready: {cache_used_mib:.1f} MiB in {cache_build_s:.1f}s", flush=True)

        # Build anchor batch for anti-throttling hardware drift probe
        anchor_reqs = [r for r in base_requests if ("B" in r.tasks or "C" in r.tasks)][:min(16, len(base_requests))]
        anchor_prep = pipe.prepare_batch(anchor_reqs, need_cpu_b_history=False, share_window_read=True)
        anchor_coll = serving.abc.train_support_encoder.collate_inputs(
            [anchor_prep["visible"][i] for i in range(len(anchor_reqs))]
        )


        print(f"[SCALABILITY] Loading locked CORAL (shared model seed={coral_spec['seed']}) on {device_name}...", flush=True)
        coral_bundle = serving.coral_training.load_coral_bundle(coral_spec["directory"], ctx.device)
        for m in coral_bundle.values():
            m.eval()
        baseline_anchor_ms = serving.run_anchor_probe(coral_bundle, anchor_coll, ctx.device, reps=5)
        drift_probes = [dict(
            stage="baseline", anchor_ms=baseline_anchor_ms, drift_pct=0.0,
            **serving.sample_hardware_operating_data(ctx.device),
        )]
        move_plan_models(coral_bundle, cpu_device)
        release_gpu_cache(ctx.device)

        def probe(stage_label: str):
            move_plan_models(coral_bundle, ctx.device)
            ms = serving.run_anchor_probe(coral_bundle, anchor_coll, ctx.device, reps=5)
            move_plan_models(coral_bundle, cpu_device)
            release_gpu_cache(ctx.device)
            pct = ((ms - baseline_anchor_ms) / max(baseline_anchor_ms, 1e-9)) * 100.0
            drift_probes.append(dict(
                stage=stage_label, anchor_ms=ms, drift_pct=pct,
                **serving.sample_hardware_operating_data(ctx.device),
            ))


        p0_specialists = None
        if "P0_specialists" in plans:
            print(f"[SCALABILITY] Loading P0 external specialists {spec_names}...", flush=True)
            p0_specialists = {}
            for task in ("A", "B", "C"):
                mname = spec_names[task]
                serving.require(mname in evaluation_plan["baseline_jobs"][task],
                           f"Specialist {task}/{mname} not found in sealed EVALUATION freeze")
                job = evaluation_plan["baseline_jobs"][task][mname]
                p0_specialists[task] = serving.evaluation.art.restore_baselines({mname: job}, task, ctx, steps)
                for m in p0_specialists[task][1].values():
                    m.eval()
            move_plan_models(p0_specialists, cpu_device)
            release_gpu_cache(ctx.device)


        extra_specialists = {}
        extra_meta = {}
        for plan in plans:
            pspec = SCALABILITY_PLANS[plan]
            if pspec["source"] == "train_series":
                print(f"[SCALABILITY] Loading SERIES all-GPU baseline {plan} ({pspec['method']})...", flush=True)
                extra_specialists[plan], extra_meta[plan] = load_train_series_plan_models(
                    Path(args.train_series_dir), pspec["method"], int(steps), grid_seconds, cpu_device,
                )
            elif pspec["source"] == "series_tsfm":
                print(f"[SCALABILITY] Loading TSFM all-GPU baseline {plan} ({pspec['method']})...", flush=True)
                extra_specialists[plan], extra_meta[plan] = load_series_tsfm_plan_models(
                    Path(args.series_tsfm_dir), pspec["method"], cpu_device,
                )

        cfg = dict(
            version=VERSION,
            role=args.role,
            device_name=device_name,
            evaluation_dir=str(evaluation_dir),
            evaluation_freeze_sha256=evaluation_freeze_sha,
            coral_dir=str(coral_dir),
            coral_seed=int(coral_spec["seed"]),
            train_series_dir=str(args.train_series_dir) if args.train_series_dir else None,
            series_tsfm_dir=str(args.series_tsfm_dir) if args.series_tsfm_dir else None,
            specialists=spec_names,
            prototype_vehicles=len(by_car),
            prototype_windows=len(base_requests),
            windows_per_vehicle=int(args.windows_per_vehicle),
            prototype_width_distribution={str(k): int(v) for k, v in sorted(width_group_car_counts.items())},
            parts=sorted(parts),
            plans=plans,
            batch_sizes=batch_sizes,
            burst_populations=burst_populations,
            burst_repeats=int(args.burst_repeats),
            sustained_populations=sustained_populations,
            period_seconds=float(args.period_seconds),
            tau_wait_ms=float(args.tau_wait_ms),
            sim_horizon_seconds=float(args.sim_horizon_seconds),
            min_stream_requests=int(args.min_stream_requests),
            max_stream_requests=int(args.max_stream_requests),
            threads=int(args.threads),
            selection_seed=int(args.selection_seed),
            cache_build_seconds=cache_build_s,
            input_cache_used_mib=cache_used_mib,
            optimizer_updates=0,
            target_used=(args.role == "target"),
        )

        case_cfg = {k: v for k, v in cfg.items() if k not in ("plans", "train_series_dir", "series_tsfm_dir")}
        case_cfg_sha = hashlib.sha256(json.dumps(case_cfg, sort_keys=True).encode("utf-8")).hexdigest()
        cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

        def load_ckpt(name: str):
            if not args.resume:
                return None
            payload = _load_json_if_exists(ckpt_dir / f"{name}.json")
            if payload and payload.get("case_config_sha256") == case_cfg_sha:
                return payload["data"]
            return None

        def save_ckpt(name: str, data):
            _write_json_atomic(ckpt_dir / f"{name}.json", dict(case_config_sha256=case_cfg_sha, data=data))

        burst_rows = []
        burst_group_rows = []
        sustained_rows = []
        sustained_group_rows = []

        # Outer loop over plans guarantees strict isolated GPU residency (1 model family on GPU at a time!)
        for plan in plans:
            pspec = SCALABILITY_PLANS[plan]
            active_bundle = coral_bundle if pspec["engine"] == "coral" else None
            active_spec = p0_specialists if plan == "P0_specialists" else extra_specialists.get(plan)
            fixed_slots = int(extra_meta[plan]["fixed_wide_slots"]) if plan in extra_meta else 0

            need_run = False
            if "burst" in parts:
                for bsz in batch_sizes:
                    for n_ev in burst_populations:
                        if load_ckpt(f"burst_b{bsz}_n{n_ev:04d}_{plan}") is None:
                            need_run = True
            if "sustained" in parts:
                for bsz in batch_sizes:
                    for n_ev in sustained_populations:
                        if load_ckpt(f"streaming_b{bsz}_n{n_ev:04d}_{plan}") is None:
                            need_run = True

            if need_run:
                release_gpu_cache(ctx.device)
                move_plan_models(active_bundle if active_bundle is not None else active_spec, ctx.device)

            try:
                if "burst" in parts:
                    for bsz in batch_sizes:
                        for n_ev in burst_populations:
                            key = f"burst_b{bsz}_n{n_ev:04d}_{plan}"
                            cached = load_ckpt(key)
                            if cached is not None:
                                print(f"[SCALABILITY-A] Resume cached {key}", flush=True)
                                burst_rows.append(cached["row"])
                                burst_group_rows.extend(cached["groups"])
                                continue
                            print(f"[SCALABILITY-A] Burst N={n_ev:4d} EVs | batch={bsz:2d} | {plan}...", flush=True)
                            row, grows = run_burst_snapshot_case(
                                plan, bsz, n_ev, int(args.burst_repeats), int(args.warmup_batches),
                                by_car, cars_by_group, pipe, active_bundle, active_spec,
                                ctx.device, available_fields, int(args.threads), int(args.selection_seed),
                                fixed_wide_slots=fixed_slots,
                            )
                            burst_rows.append(row)
                            burst_group_rows.extend(grows)
                            save_ckpt(key, dict(row=row, groups=grows))

                if "sustained" in parts:
                    for bsz in batch_sizes:
                        for n_ev in sustained_populations:
                            key = f"streaming_b{bsz}_n{n_ev:04d}_{plan}"
                            cached = load_ckpt(key)
                            if cached is not None:
                                print(f"[SCALABILITY-B] Resume cached {key}", flush=True)
                                sustained_rows.append(cached["row"])
                                sustained_group_rows.extend(cached["groups"])
                                continue
                            print(
                                f"[SCALABILITY-B] Sustained N={n_ev:4d} EVs (lambda={n_ev / float(args.period_seconds):5.1f} req/s) "
                                f"| max_batch={bsz:2d} | {plan}...",
                                flush=True,
                            )
                            row, grows = run_sustained_streaming_case(
                                plan, bsz, n_ev, float(args.period_seconds), float(args.tau_wait_ms),
                                float(args.sim_horizon_seconds), int(args.min_stream_requests),
                                int(args.max_stream_requests), by_car, cars_by_group,
                                pipe, active_bundle, active_spec, ctx.device, available_fields,
                                int(args.threads), int(args.selection_seed), fixed_wide_slots=fixed_slots,
                            )
                            sustained_rows.append(row)
                            sustained_group_rows.extend(grows)
                            save_ckpt(key, dict(row=row, groups=grows))
            finally:
                if need_run:
                    move_plan_models(active_bundle if active_bundle is not None else active_spec, cpu_device)
                    release_gpu_cache(ctx.device)
                    probe(f"after_{plan}")

        sla_rows = summarize_sla_capacity(sustained_rows) if sustained_rows else []
        mem_rows = build_memory_scaling_ledger(cache_used_mib, len(base_requests), extra_model_meta=extra_meta)

        max_drift = max((abs(p["drift_pct"]) for p in drift_probes), default=0.0)
        drift_audit = dict(
            baseline_anchor_ms=baseline_anchor_ms,
            max_abs_drift_pct=max_drift,
            thermal_or_power_drift_detected=(max_drift > 10.0),
            probes=drift_probes,
        )

        if burst_rows:
            serving.write_csv(out_dir / "burst_burst_snapshot.csv", burst_rows)
        if burst_group_rows:
            serving.write_csv(out_dir / "burst_burst_width_latency.csv", burst_group_rows)
        if sustained_rows:
            serving.write_csv(out_dir / "streaming_sustained_streaming.csv", sustained_rows)
        if sustained_group_rows:
            serving.write_csv(out_dir / "streaming_sustained_width_latency.csv", sustained_group_rows)
        if sla_rows:
            serving.write_csv(out_dir / "streaming_sla_capacity_summary.csv", sla_rows)
        serving.write_csv(out_dir / "scalability_memory_scaling.csv", mem_rows)
        serving.write_csv(out_dir / "scalability_hardware_drift_probes.csv", drift_probes)

        report_txt = format_scalability_summary_report(
            cfg, burst_rows, sustained_rows, sla_rows, mem_rows, drift_audit, plan_meta=extra_meta,
        )
        (out_dir / "summary_report.txt").write_text(report_txt, encoding="utf-8")

        output_hashes = {}
        for p in sorted(out_dir.glob("*.csv")) + [out_dir / "summary_report.txt"]:
            if p.is_file():
                output_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()

        run_report = dict(
            status=STATUS,
            version=VERSION,
            generated_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=cfg_sha,
            case_config_sha256=case_cfg_sha,
            config=cfg,
            external_plan_meta=extra_meta,
            drift_audit=drift_audit,
            output_sha256=output_hashes,
        )
        _write_json_atomic(out_dir / f"{PREFIX}_run_report.json", run_report)
        print("\n" + report_txt, flush=True)
        print(f"[SCALABILITY] Done. Outputs written to: {out_dir}", flush=True)


def build_parser():
    cli = argparse.ArgumentParser(description="CORAL concurrent serving and scalability")
    cli.add_argument("--coral-dir", required=True, help="Directory with locked coral target weights")
    cli.add_argument("--evaluation-dir", required=True, help="Directory with locked EVALUATION specialist baselines & evaluation_run_report.json")
    cli.add_argument("--series-full-dir", default=None, help="Directory with frozen time-series all-GPU checkpoints (e.g. train_series_serving/validation_seed17)")
    cli.add_argument("--series-tsfm-dir", default=None, help="Optional directory with frozen SERIES TSFM all-GPU checkpoints")
    cli.add_argument("--output-dir", required=True, help="Output directory for SCALABILITY CSVs, report, and checkpoints")
    cli.add_argument("--role", choices=("target", "validation"), default="target")
    cli.add_argument("--coral-seed", type=int, default=17)
    cli.add_argument("--windows-per-vehicle", type=int, default=12, help="Real prototype windows per test vehicle")
    cli.add_argument("--selection-seed", type=int, default=20261223)
    cli.add_argument("--parts", default="burst,sustained", help="Comma-separated subset of: burst,sustained")
    cli.add_argument("--plans", default=DEFAULT_PLANS, help="Comma-separated subset of SCALABILITY_PLANS")
    cli.add_argument("--batch-sizes", default="32,64", help="Batch sizes / caps to evaluate")
    cli.add_argument("--burst-populations", default=DEFAULT_BURST_POPULATIONS, help="SCALABILITY-A simultaneous EV counts")
    cli.add_argument("--burst-repeats", type=int, default=3)
    cli.add_argument("--sustained-populations", default=DEFAULT_SUSTAINED_POPULATIONS, help="SCALABILITY-B active EV counts")
    cli.add_argument("--period-seconds", type=float, default=10.0, help="Per-vehicle query period P (seconds)")
    cli.add_argument("--tau-wait-ms", type=float, default=50.0, help="Streaming micro-batch wait threshold (ms)")
    cli.add_argument("--sim-horizon-seconds", type=float, default=15.0, help="Simulated time window per SCALABILITY-B point (s)")
    cli.add_argument("--min-stream-requests", type=int, default=200)
    cli.add_argument("--max-stream-requests", type=int, default=1800)
    cli.add_argument("--warmup-batches", type=int, default=2)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--archive-cache-mib", type=int, default=2048)
    cli.add_argument("--input-cache-mib", type=int, default=4096)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--allow-cpu", action="store_true")
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    run(build_parser().parse_args())
