#!/usr/bin/env python3
"""Test scalability."""


import sys
sys.dont_write_bytecode = True

import os
import warnings

for _mod in (r"sklearn.*", r"joblib.*", r"pypots.*"):
    warnings.filterwarnings("ignore", category=UserWarning, module=_mod)
    warnings.filterwarnings("ignore", category=FutureWarning, module=_mod)
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning:sklearn.utils.parallel,ignore::UserWarning:sklearn")

import argparse
import importlib
from pathlib import Path
import unittest

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent

import coral_model as coral_net
import neural_pipeline as n
import test_physics_features as physics_fixture
import test_serving as serving_fixture
import serving_engine as serving
import scalability as scalability


class _DummySeqModel(torch.nn.Module):
    """Minimal deterministic neural specialist stand-in for A/B/C CPU unit testing."""

    def __init__(self, task):
        super().__init__()
        self.task = task

    def forward(self, collated):
        x = collated["x"]
        bsz, t_len, e_max = x.shape[0], x.shape[1], x.shape[2]
        if self.task == "A":
            return torch.zeros((bsz, t_len, e_max, n.CHANNELS), dtype=torch.float32, device=x.device)
        if self.task == "B":
            return torch.zeros((bsz, e_max, n.CHANNELS), dtype=torch.float32, device=x.device)
        return torch.zeros((bsz, e_max), dtype=torch.float32, device=x.device)


def _make_synthetic_pool():
    """Build 16 synthetic vehicles spanning all 4 width classes (B0..B3), 4 windows each."""
    scaler = serving_fixture.make_synthetic_scaler()
    ep_map = {}
    base_reqs = []
    specs = (
        [("car_b0_0", 0, 0, 1), ("car_b0_1", 0, 2, 1)]
        + [(f"car_b1_{i}", 18 + i, 4, 1) for i in range(6)]
        + [(f"car_b2_{i}", 135 + i, 8, 1) for i in range(5)]
        + [(f"car_b3_{i}", 175 + i, 12, 2) for i in range(3)]
    )
    req_id = 0
    for car_idx, (car_id, nc, np_, nm) in enumerate(specs):
        ew = nc + np_ + nm + 2
        bid = serving.width_group_id_for_width(ew)
        for w_i in range(4):
            seed = 1000 + car_idx * 17 + w_i
            ep, row = serving_fixture.make_synthetic_episode_and_row(seed=seed, n_cells=nc, n_probes=np_, n_motors=nm)
            win_id = f"{car_id}_w{w_i}"
            row["vehicle_id"] = car_id
            row["window_id"] = win_id
            ep["vehicle_id"] = car_id
            ep_map[win_id] = (ep, row)
            tasks = ("B", "C") if nc > 0 and (w_i % 2 == 0) else (("A", "B", "C") if nc > 0 else ("A", "B"))
            qtype = "".join(tasks)
            base_reqs.append(serving.ServingRequest(
                request_id=req_id,
                vehicle_id=car_id,
                window_id=win_id,
                episode_id=row["episode_id"],
                cutoff_ns=int(row["input_end_ns"]),
                cell_count=nc,
                probe_count=np_,
                motor_count=nm,
                entity_width=ew,
                width_group_id=bid,
                tasks=tasks,
                query_type=qtype,
                archive_sha256="dummy_sha",
            ))
            req_id += 1
    return base_reqs, ep_map, scaler


class TestScalability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        cls.base_reqs, cls.ep_map, cls.scaler = _make_synthetic_pool()
        cls.by_car, cls.cars_by_group = scalability.index_prototype_pool(cls.base_reqs)
        cls.pipe = serving_fixture.InMemoryPipe(cls.ep_map, cls.scaler)
        cls.available_fields = np.ones(len(n.FIELDS), dtype=bool)
        cls.device = torch.device("cpu")

        parent_decay_gating = physics_fixture.make_synthetic_decay_gating(seed=41)
        additions = coral_net.CoralAdapters(cls.scaler)
        with torch.no_grad():
            for p in additions.parameters():
                if p.ndim >= 2:
                    torch.nn.init.normal_(p, mean=0.0, std=0.02)
                else:
                    torch.nn.init.zeros_(p)
        cls.coral_bundle = coral_net.make_bundle(parent_decay_gating, additions)
        for m in cls.coral_bundle.values():
            m.eval()

        cls.specialists = {
            "A": ({}, {"rf_stub": _DummySeqModel("A")}),
            "B": ({}, {"mlp": _DummySeqModel("B")}),
            "C": ({}, {"transformer": _DummySeqModel("C")}),
        }

    def test_01_stratified_allocation_preserves_all_width_groups(self):
        group_sizes = {0: 16, 1: 57, 2: 38, 3: 13}
        for n_ev in (10, 50, 100, 124, 500, 1000, 2000):
            alloc = scalability.allocate_stratified_counts(group_sizes, n_ev)
            self.assertEqual(sum(alloc.values()), n_ev)
            self.assertTrue(all(alloc[g] >= 1 for g in group_sizes), f"Missing width class at N={n_ev}: {alloc}")
            if n_ev >= 100:
                for g, cnt in group_sizes.items():
                    ideal = n_ev * cnt / 124.0
                    self.assertLessEqual(abs(alloc[g] - ideal), 1.5)

    def test_02_nested_distinct_prototypes_below_pool_and_replication_above(self):
        reqs_10, proto_10, _ = scalability.build_burst_snapshot_requests(
            self.by_car, self.cars_by_group, n_vehicles=10, seed=20261223, repeat_idx=0,
        )
        self.assertEqual(len(reqs_10), 10)
        self.assertEqual(proto_10, 10)
        self.assertEqual(len({r.vehicle_id for r in reqs_10}), 10)

        reqs_40, proto_40, alloc_40 = scalability.build_burst_snapshot_requests(
            self.by_car, self.cars_by_group, n_vehicles=40, seed=20261223, repeat_idx=0,
        )
        self.assertEqual(len(reqs_40), 40)
        self.assertEqual(proto_40, 16)
        self.assertEqual(len({r.vehicle_id for r in reqs_40}), 40)
        self.assertEqual(sum(alloc_40.values()), 40)

    def test_03_stream_request_count_bounds(self):
        self.assertEqual(scalability.compute_stream_request_count(10, 10.0, 15.0, 200, 1800), 200)
        self.assertEqual(scalability.compute_stream_request_count(100, 10.0, 15.0, 200, 1800), 200)
        self.assertEqual(scalability.compute_stream_request_count(600, 10.0, 15.0, 200, 1800), 900)
        self.assertEqual(scalability.compute_stream_request_count(1000, 10.0, 15.0, 200, 1800), 1500)
        self.assertEqual(scalability.compute_stream_request_count(1800, 10.0, 15.0, 200, 1800), 1800)

    def test_04_burst_burst_snapshot_runs_coral_p0_and_series_plans(self):
        for plan, fixed_slots in (
            ("P0_specialists", 0),
            ("P1_coral_noshare", 0),
            ("P3_coral_fifo", 0),
            ("P4_coral_width_batch", 0),
            ("SERIES_patchtst_gpu", 264),
            ("SERIES_itransformer_gpu", 264),
        ):
            row, grows = scalability.run_burst_snapshot_case(
                plan_name=plan, batch_size=8, n_vehicles=10, repeats=2, warmup_batches=1,
                by_car=self.by_car, cars_by_group=self.cars_by_group,
                pipe=self.pipe, bundle=self.coral_bundle, specialists=self.specialists,
                device=self.device, available_fields=self.available_fields,
                threads=1, seed=20261223, fixed_wide_slots=fixed_slots,
            )
            self.assertEqual(row["status"], "OK")
            self.assertEqual(row["population_vehicles"], 10)
            self.assertGreater(row["makespan_mean_ms"], 0.0)
            self.assertGreater(row["vehicles_per_second"], 0.0)
            self.assertGreaterEqual(row["veh_resp_p99_ms"], row["veh_resp_p50_ms"])
            self.assertEqual(len(grows), 4)
            if plan in ("P3_coral_fifo", "P4_coral_width_batch"):
                self.assertGreater(row["coral_encoder_reuses"], 0)
            if plan == "P1_coral_noshare":
                self.assertEqual(row["coral_encoder_reuses"], 0)
            if fixed_slots > 0:
                # Fixed wide table (264 slots) must show higher padding than actual average width
                self.assertGreater(row["padding_ratio"], 2.0)

    def test_05_streaming_sustained_streaming_runs_all_plan_families(self):
        rows = []
        for plan, fixed_slots in (
            ("P0_specialists", 0),
            ("P3_coral_fifo", 0),
            ("P4_coral_width_batch", 0),
            ("SERIES_patchtst_gpu", 264),
            ("SERIES_itransformer_gpu", 264),
        ):
            row, grows = scalability.run_sustained_streaming_case(
                plan_name=plan, max_batch=8, n_vehicles=10, period_seconds=10.0,
                tau_wait_ms=20.0, sim_horizon_seconds=5.0, min_requests=16, max_requests=32,
                by_car=self.by_car, cars_by_group=self.cars_by_group,
                pipe=self.pipe, bundle=self.coral_bundle, specialists=self.specialists,
                device=self.device, available_fields=self.available_fields,
                threads=1, seed=20261223, fixed_wide_slots=fixed_slots,
            )
            self.assertEqual(row["status"], "OK")
            self.assertEqual(row["population_vehicles"], 10)
            self.assertAlmostEqual(row["offered_rps"], 1.0, places=6)
            self.assertGreater(row["served_rps"], 0.0)
            self.assertGreater(row["sim_duration_s"], 0.0)
            self.assertGreaterEqual(row["p99_ms"], row["p50_ms"])
            self.assertTrue(len(grows) >= 1)
            rows.append(row)

        sla_rows = scalability.summarize_sla_capacity(rows)
        self.assertEqual(len(sla_rows), 5 * len(scalability.DEFAULT_SLA_THRESHOLDS_MS))

    def test_06_model_residency_mover_and_sla_reporting(self):
        scalability.move_plan_models(self.coral_bundle, torch.device("cpu"))
        scalability.move_plan_models(self.specialists, torch.device("cpu"))

        fake_sustained = [
            dict(plan="SERIES_patchtst_gpu", max_batch=32, period_seconds=10.0, tau_wait_ms=50.0,
                 population_vehicles=100, offered_rps=10.0, served_rps=10.0, served_qps=20.1,
                 served_vehicles_per_period=100.0, throughput_attainment=1.0, p50_ms=180.0, p99_ms=420.0,
                 gpu_busy_frac=0.25, non_pad_utilization_pct=45.0, complete_task_rate=1.0,
                 cuda_peak_allocated_mib=2100.0, sla_1000ms_pass=True, status="OK"),
            dict(plan="SERIES_patchtst_gpu", max_batch=32, period_seconds=10.0, tau_wait_ms=50.0,
                 population_vehicles=1000, offered_rps=100.0, served_rps=40.0, served_qps=80.4,
                 served_vehicles_per_period=400.0, throughput_attainment=0.40, p50_ms=3200.0, p99_ms=6500.0,
                 gpu_busy_frac=0.99, non_pad_utilization_pct=45.0, complete_task_rate=1.0,
                 cuda_peak_allocated_mib=2100.0, sla_1000ms_pass=False, status="OK"),
            dict(plan="P4_coral_width_batch", max_batch=32, period_seconds=10.0, tau_wait_ms=50.0,
                 population_vehicles=1000, offered_rps=100.0, served_rps=99.5, served_qps=200.0,
                 served_vehicles_per_period=995.0, throughput_attainment=0.995, p50_ms=320.0, p99_ms=780.0,
                 gpu_busy_frac=0.84, non_pad_utilization_pct=88.0, complete_task_rate=1.0,
                 cuda_peak_allocated_mib=1293.0, sla_1000ms_pass=True, status="OK"),
        ]
        sla = scalability.summarize_sla_capacity(fake_sustained, sla_thresholds_ms=(1000.0,))
        by_plan = {r["plan"]: r for r in sla}
        self.assertEqual(by_plan["SERIES_patchtst_gpu"]["max_vehicles_tested_pass"], 100)
        self.assertEqual(by_plan["P4_coral_width_batch"]["max_vehicles_tested_pass"], 1000)

        extra_meta = {
            "SERIES_patchtst_gpu": dict(method="patchtst", params=420000, disk_mb=5.2, fixed_wide_slots=264),
        }
        mem = scalability.build_memory_scaling_ledger(1974.8, 1488, extra_model_meta=extra_meta)
        self.assertIn("SERIES_patchtst_gpu_model_mb", mem[0])

        cfg = dict(
            role="target", device_name="RTX 3070", coral_seed=17,
            plans=["P4_coral_width_batch", "SERIES_patchtst_gpu"],
            specialists=serving.DEFAULT_SPECIALISTS, prototype_vehicles=124,
            prototype_windows=1488, period_seconds=10.0, tau_wait_ms=50.0,
        )
        rep = scalability.format_scalability_summary_report(
            cfg, [], fake_sustained, sla, mem,
            dict(baseline_anchor_ms=86.0, max_abs_drift_pct=2.5, thermal_or_power_drift_detected=False, probes=[{}]),
            plan_meta=extra_meta,
        )
        self.assertIn("LOADED EXTERNAL ALL-GPU BASELINE METADATA", rep)
        self.assertIn("SERIES_patchtst_gpu", rep)
        self.assertIn("MAX SUSTAINABLE POPULATION SIZE", rep)

    def test_07_serving_evaluation_runtime_api_symbols_exist(self):

        for obj, attr in (
            (serving, "configure_warning_hygiene"),
            (serving, "require"),
            (serving, "build_serving_workload"),
            (serving, "ServingInputPipeline"),
            (serving, "make_fifo_batches"),
            (serving, "make_width_aware_batches"),
            (serving, "run_anchor_probe"),
            (serving, "sample_hardware_operating_data"),
            (serving, "write_csv"),
            (serving, "threadpool_limits"),
            (serving.b, "read_json"),
            (serving.f, "sha256"),
            (serving.evaluation, "read_seal"),
            (serving.evaluation, "open_context"),
            (serving.evaluation, "REPORT"),
            (serving.evaluation.art, "context_bindings"),
            (serving.evaluation.art, "restore_baselines"),
            (serving.evaluate_coral, "check_coral_validation"),
            (serving.coral_training, "load_coral_bundle"),
        ):
            self.assertTrue(hasattr(obj, attr), f"Missing attribute {attr} on {obj}")


def check_install():
    required = (
        "numpy", "torch", "sklearn", "joblib",
        "serving_engine", "coral_model", "evaluate_coral", "evaluation_protocol",
        "series_adapters", "series_models",
    )
    optional = ("foundation_models", "pypots", "psutil", "threadpoolctl", "matplotlib")
    ok = True
    print("=== CORAL SCALABILITY (population Scalability + All-GPU Baselines) Dependency Check ===")
    for name in required:
        try:
            importlib.import_module(name)
            print(f"  [OK]   {name}")
        except Exception as exc:
            print(f"  [FAIL] {name}: {exc}")
            ok = False
    for name in optional:
        try:
            importlib.import_module(name)
            print(f"  [OK]   {name} (optional)")
        except Exception as exc:
            print(f"  [WARN] {name} (optional): {exc}")
    if torch.cuda.is_available():
        print(f"  [CUDA] {torch.cuda.get_device_name(0)}")
    else:
        print("  [CUDA] not available (CPU mode)")
    return 0 if ok else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--check-install", action="store_true")
    known, rest = cli.parse_known_args()
    if known.check_install:
        sys.exit(check_install())
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
