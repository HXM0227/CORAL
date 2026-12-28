#!/usr/bin/env python3
"""Test serving."""


import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

from collections import Counter
import hashlib
from pathlib import Path
import unittest

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent

import b_readout
import coral_model as coral_net
import neural_pipeline as n
import preprocess as f
import test_physics_features as physics_fixture
import serving_engine as serving


def make_synthetic_episode_and_row(seed=1, n_cells=16, n_probes=4, n_motors=1):

    rng = np.random.default_rng(seed)
    t_len = 31
    grid = np.arange(t_len, dtype=np.int64) * 10_000_000_000
    raw_t = grid.copy()

    scalar_vals = np.zeros((t_len, len(f.SCALAR_NAMES)), np.float32)
    scalar_vals[:, f.SCALAR_NAMES.index("speed")] = 45.0 + rng.normal(0, 2.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_voltage")] = 380.0 + rng.normal(0, 1.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_current")] = 35.0 + rng.normal(0, 3.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("soc")] = 70.0 - np.linspace(0, 0.5, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_max")] = 31.0 + rng.normal(0, 0.2, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_min")] = 28.0 + rng.normal(0, 0.2, t_len)
    scalar_valid = np.ones((t_len, len(f.SCALAR_NAMES)), bool)
    scalar_valid[:, f.SCALAR_NAMES.index("motor_speed")] = False
    scalar_valid[:, f.SCALAR_NAMES.index("motor_torque")] = False

    motor_vals = np.zeros((t_len, n_motors * 2), np.float32)
    for m_i in range(n_motors):
        motor_vals[:, 2 * m_i] = 3600.0 + rng.normal(0, 100.0, t_len)
        motor_vals[:, 2 * m_i + 1] = 25.0 + rng.normal(0, 3.0, t_len)
    motor_valid = np.ones_like(motor_vals, bool)

    cell_vals = (3.65 + rng.normal(0, 0.02, (t_len, n_cells))).astype(np.float32) if n_cells else np.zeros((t_len, 0), np.float32)
    cell_valid = np.ones((t_len, n_cells), bool)
    probe_vals = (29.0 + rng.normal(0, 0.5, (t_len, n_probes))).astype(np.float32) if n_probes else np.zeros((t_len, 0), np.float32)
    probe_valid = np.ones((t_len, n_probes), bool)

    cat_vals = np.zeros((t_len, len(f.CATEGORY_NAMES)), np.int32)
    cat_valid = np.ones((t_len, len(f.CATEGORY_NAMES)), bool)

    ep = dict(
        vehicle_id=f"syn_car_{seed}",
        episode_id=f"syn_ep_{seed}",
        raw_time_ns=raw_t,
        grid_time_ns=grid,
        grid_seconds=10,
        carry_seconds=60,
        pack_voltage_dependency="independent",
        motor_ids=np.array([str(i + 1) for i in range(n_motors)], dtype=object),
        scalar_values=scalar_vals,
        scalar_valid=scalar_valid,
        motor_values=motor_vals,
        motor_valid=motor_valid,
        cell_values=cell_vals,
        cell_valid=cell_valid,
        probe_values=probe_vals,
        probe_valid=probe_valid,
        category_values=cat_vals,
        category_valid=cat_valid,
    )
    row = dict(
        window_id=f"syn_win_{seed}",
        vehicle_id=ep["vehicle_id"],
        episode_id=ep["episode_id"],
        input_index_start=0,
        input_index_end=t_len - 1,
        input_end_ns=int(grid[-1]),
        time_block=0,
    )
    return ep, row


def make_synthetic_scaler():
    fields = {}
    for name in n.FIELDS:
        fields[name] = dict(available=True, center=0.0, scale=1.0, resolution=0.001)
    fields["speed"] = dict(available=True, center=30.0, scale=20.0, resolution=0.1)
    fields["pack_voltage"] = dict(available=True, center=380.0, scale=20.0, resolution=0.1)
    fields["pack_current"] = dict(available=True, center=0.0, scale=50.0, resolution=0.1)
    fields["motor_speed"] = dict(available=True, center=2000.0, scale=1500.0, resolution=1.0)
    fields["motor_torque"] = dict(available=True, center=0.0, scale=40.0, resolution=0.1)
    fields["cell"] = dict(available=True, center=3.65, scale=0.1, resolution=0.001)
    fields["cell_relative"] = dict(available=True, center=0.0, scale=0.02, resolution=0.001)
    fields["cell_spread"] = dict(available=True, center=0.05, scale=0.03, resolution=0.001)
    fields["probe"] = dict(available=True, center=29.0, scale=5.0, resolution=1.0)
    fields["probe_mean"] = dict(available=True, center=29.0, scale=5.0, resolution=1.0)
    return dict(fields=fields)


class InMemoryPipe:


    def __init__(self, ep_map, scaler):
        self.ep_map = ep_map
        self.scaler = scaler
        self.counts = Counter()

    def prepare_batch(self, batch, *, need_cpu_b_history=False, share_window_read=True):
        out_m, out_v, out_bh = {}, {}, {}
        for i, req in enumerate(batch):
            ep, row = self.ep_map[req.window_id]
            if "A" in req.tasks:
                out_m[i] = serving.encode_history(ep, row, self.scaler, "masked")
            if "B" in req.tasks or "C" in req.tasks:
                out_v[i] = serving.encode_history(ep, row, self.scaler, "visible")
            if need_cpu_b_history and "B" in req.tasks:
                out_bh[i] = b_readout.protocol_base(ep, row, self.scaler)[0]
        return dict(masked=out_m, visible=out_v, b_history=out_bh)


class TestServingEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.scaler = make_synthetic_scaler()
        cls.available_fields = np.ones(len(n.FIELDS), dtype=bool)
        cls.parent_decay_gating = physics_fixture.make_synthetic_decay_gating(seed=41)
        additions = coral_net.CoralAdapters(cls.scaler)
        # Non-zero small weights so every branch & head is actively exercised
        with torch.no_grad():
            for p in additions.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.02)
        cls.coral_bundle = coral_net.make_bundle(cls.parent_decay_gating, additions)
        for m in cls.coral_bundle.values():
            m.eval()

        # Build heterogeneous 4-width_group synthetic population (B0: E=3, B1: E=24, B2: E=150, B3: E=190)
        # Keep cell counts modest in B1/B2/B3 for fast CPU test while hitting all 4 real width_group ranges.
        schemas = [
            # (seed, n_cells, n_probes, n_motors, tasks, qtype)
            (101, 0, 0, 1, ("A", "B"), "AB"),        # B0: E=3
            (102, 0, 0, 2, ("A",), "A"),             # B0: E=4
            (103, 0, 0, 1, ("B",), "B"),             # B0: E=3
            (201, 16, 4, 1, ("A", "B", "C"), "ABC"), # B1: E=23
            (202, 20, 4, 1, ("B", "C"), "BC"),       # B1: E=27
            (203, 18, 4, 2, ("A", "B", "C"), "ABC"), # B1: E=26
            (301, 120, 20, 1, ("A", "B", "C"), "ABC"), # B2: E=143
            (302, 130, 20, 1, ("B", "C"), "BC"),       # B2: E=153
            (401, 160, 24, 2, ("A", "B", "C"), "ABC"), # B3: E=188
            (402, 164, 24, 1, ("B", "C"), "BC"),       # B3: E=191
        ]
        # Interleave across width_groups
        order = [0, 8, 3, 6, 1, 9, 4, 7, 2, 5]
        cls.ep_map = {}
        cls.requests = []
        for rid, idx in enumerate(order):
            sd, nc, np_, nm, tasks, qt = schemas[idx]
            ep, row = make_synthetic_episode_and_row(sd, nc, np_, nm)
            cls.ep_map[row["window_id"]] = (ep, row)
            ew = nc + np_ + nm + 2
            cls.requests.append(serving.ServingRequest(
                request_id=rid,
                vehicle_id=ep["vehicle_id"],
                window_id=row["window_id"],
                episode_id=ep["episode_id"],
                cutoff_ns=row["input_end_ns"],
                cell_count=nc, probe_count=np_, motor_count=nm,
                entity_width=ew, width_group_id=serving.width_group_id_for_width(ew),
                tasks=tasks, query_type=qt, archive_sha256="syn",
            ))
        cls.pipe = InMemoryPipe(cls.ep_map, cls.scaler)

    def test_01_width_group_routing_and_padding_reduction(self):
        self.assertEqual(serving.width_group_id_for_width(3), 0)
        self.assertEqual(serving.width_group_id_for_width(10), 0)
        self.assertEqual(serving.width_group_id_for_width(11), 1)
        self.assertEqual(serving.width_group_id_for_width(140), 1)
        self.assertEqual(serving.width_group_id_for_width(141), 2)
        self.assertEqual(serving.width_group_id_for_width(180), 2)
        self.assertEqual(serving.width_group_id_for_width(181), 3)
        self.assertEqual(serving.width_group_id_for_width(260), 3)

        fifo = serving.make_fifo_batches(self.requests, batch_size=4)
        buck = serving.make_width_aware_batches(self.requests, batch_size=4)

        # Exact 1-to-1 request preservation
        self.assertEqual(
            sorted(r.request_id for b in fifo for r in b),
            sorted(r.request_id for b in buck for r in b),
        )
        # Padding ratio strictly lower under schema-aware batching.
        def pad_ratio(batches):
            act = sum(r.entity_width for b in batches for r in b)
            pad = sum(len(b) * max(r.entity_width for r in b) for b in batches)
            return pad / act

        r_fifo = pad_ratio(fifo)
        r_buck = pad_ratio(buck)
        self.assertGreater(r_fifo, 1.8)
        self.assertLess(r_buck, 1.15)
        self.assertLess(r_buck, r_fifo)

    def test_02_exact_equivalence_p2_and_p4_vs_p1_and_encoder_reuse(self):
        device = torch.device("cpu")
        eq_rows = serving.audit_plan_equivalence(
            self.requests, batch_size=4, pipe=self.pipe, bundle=self.coral_bundle,
            device=device, available_fields=self.available_fields,
            atol_reuse=1e-5, atol_width_group=1e-4,
        )
        self.assertEqual(len(eq_rows), 2)
        for row in eq_rows:
            self.assertTrue(row["passed"], f"Equivalence failed: {row}")
            self.assertTrue(row["coverage_exact"])
            self.assertEqual(row["c_topk_match_rate"], 1.0)
        # P2 vs P1 on mixed batch: A is bit-exact 0.0; C differs by at most ~1 ULP float32 when B-only items join batch
        p2_row = next(r for r in eq_rows if r["comparison"] == "P2_vs_P1")
        self.assertEqual(p2_row["max_abs_diff_A"], 0.0)
        self.assertLess(p2_row["max_abs_diff_B"], 1e-5)
        self.assertLess(p2_row["max_abs_diff_C"], 1e-6)
        # On a pure BC/ABC sub-batch (idx_b == idx_c), Task C shared reuse is strictly 0.0 bit-exact.
        bc_only = [r for r in self.requests if "B" in r.tasks and "C" in r.tasks][:4]
        prep_bc = self.pipe.prepare_batch(bc_only, need_cpu_b_history=False)
        r_sep = serving.execute_coral_batch(bc_only, prep_bc, self.coral_bundle, device, shared_bc=False, use_gpu_base=True)
        r_shr = serving.execute_coral_batch(bc_only, prep_bc, self.coral_bundle, device, shared_bc=True, use_gpu_base=True)
        for i in range(len(bc_only)):
            self.assertEqual(float(np.max(np.abs(r_sep[i]["B"] - r_shr[i]["B"]))), 0.0)
            self.assertEqual(float(np.max(np.abs(r_sep[i]["C"] - r_shr[i]["C"]))), 0.0)

        # Check encoder reuse counters on a mixed batch
        c_p1, c_p2 = Counter(), Counter()
        batch = self.requests[:6]
        prep = self.pipe.prepare_batch(batch, need_cpu_b_history=True)
        _ = serving.execute_coral_batch(batch, prep, self.coral_bundle, device, shared_bc=False, use_gpu_base=False, counters=c_p1)
        _ = serving.execute_coral_batch(batch, prep, self.coral_bundle, device, shared_bc=True, use_gpu_base=True, counters=c_p2)
        expected_reuses = sum(1 for r in batch if "B" in r.tasks and "C" in r.tasks)
        self.assertEqual(c_p2["coral_encoder_reuses"], expected_reuses)
        self.assertEqual(c_p1["coral_encoded_windows"] - c_p2["coral_encoded_windows"], expected_reuses)

    def test_03_sla_streaming_replay_all_modes(self):
        device = torch.device("cpu")
        r_s1, bl_s1 = serving.run_sla_streaming_replay(
            self.requests, self.pipe, self.coral_bundle, device, self.available_fields,
            mode="stream1", tau_wait_ms=0.0, max_batch=1, arrival_rate_rps=200.0, seed=17,
        )
        r_fifo, bl_fifo = serving.run_sla_streaming_replay(
            self.requests, self.pipe, self.coral_bundle, device, self.available_fields,
            mode="fifo", tau_wait_ms=25.0, max_batch=4, arrival_rate_rps=200.0, seed=17,
        )
        r_buck, bl_buck = serving.run_sla_streaming_replay(
            self.requests, self.pipe, self.coral_bundle, device, self.available_fields,
            mode="width_aware", tau_wait_ms=25.0, max_batch=4, arrival_rate_rps=200.0, seed=17,
        )
        for row, bl in ((r_s1, bl_s1), (r_fifo, bl_fifo), (r_buck, bl_buck)):
            self.assertEqual(row["requests"], len(self.requests))
            self.assertEqual(sum(b["requests"] for b in bl), len(self.requests))
            self.assertGreater(row["p50_ms"], 0.0)
            self.assertGreaterEqual(row["p99_ms"], row["p50_ms"])
        self.assertEqual(r_s1["mean_batch_size"], 1.0)
        self.assertLessEqual(r_buck["padding_ratio"], r_fifo["padding_ratio"])

    def test_04_p0_specialists_and_response_materialization(self):
        device = torch.device("cpu")

        class MockNeuralB(torch.nn.Module):
            def forward(self, batch):
                b_, _, e_, _ = batch["x"].shape
                return torch.zeros((b_, e_, n.CHANNELS), dtype=torch.float32)

        class MockNeuralC(torch.nn.Module):
            def forward(self, batch):
                b_, _, e_, _ = batch["x"].shape
                return torch.arange(e_, dtype=torch.float32)[None, :].expand(b_, e_)

        class MockNeuralA(torch.nn.Module):
            def forward(self, batch):
                b_, t_, e_, _ = batch["x"].shape
                return torch.zeros((b_, t_, e_, n.CHANNELS), dtype=torch.float32)

        specialists = {
            "A": ({}, {"mock_a": MockNeuralA()}),
            "B": ({}, {"mlp": MockNeuralB()}),
            "C": ({}, {"transformer": MockNeuralC()}),
        }
        prep = self.pipe.prepare_batch(self.requests, need_cpu_b_history=False)
        c_sp = Counter()
        out = serving.execute_specialists_batch(self.requests, prep, specialists, device, threads=1, counters=c_sp)
        resp = serving.finalize_batch_responses(self.requests, out, prep, self.available_fields)
        self.assertEqual(resp["valid_requests"], len(self.requests))
        self.assertEqual(resp["complete_requests"], len(self.requests))
        self.assertEqual(c_sp["specialist_calls"], 3)

    def test_05_anchor_probe_and_operating_data(self):
        device = torch.device("cpu")
        prep = self.pipe.prepare_batch(self.requests[:4], need_cpu_b_history=False)
        vis_items = [prep["visible"][i] for i in sorted(prep["visible"])]
        coll = serving.abc.train_support_encoder.collate_inputs(vis_items)
        ams = serving.run_anchor_probe(self.coral_bundle, coll, device, reps=2)
        self.assertGreater(ams, 0.0)
        snap = serving.sample_hardware_operating_data(device)
        self.assertIn("timestamp_utc", snap)
        with serving.ResourceMonitor(device) as mon:
            _ = torch.zeros(10)
        self.assertIn("rss_peak_mib", mon.row)

    def test_06_summary_report_clean_and_no_decay_gating(self):
        cfg = dict(
            role="target", device_name="CPU-Test", coral_seed=17,
            specialists=serving.DEFAULT_SPECIALISTS, l1_vehicles=10, l1_windows=10,
        )
        res = dict(
            width_group_summary=[dict(width_group_id=0, width_group_name="B0_sys(<=10)", vehicles=2, windows=3, pct_windows=30.0, min_E=3, p50_E=3.0, max_E=4)],
            l1_plans=[dict(
                plan="P4_schema_width_aware", batch_size=32, status="OK",
                windows_per_second=500.0, queries_per_second=1000.0,
                padding_ratio=1.06, non_pad_utilization_pct=94.3,
                batch_p50_ms=10.0, batch_p95_ms=14.0, batch_p99_ms=16.0,
                cuda_peak_allocated_mib=420.0, coral_encoder_reuses=7, prepare_frac=0.05,
            )],
            l1_width_group_lat=[],
            sla_summary=[],
            sla_width_group_lat=[],
            l2_scales=[],
            equivalence=[dict(
                comparison="P4_vs_P1", batch_size=32, checked_requests=10,
                max_abs_diff_A=0.0, max_abs_diff_B=1e-7, max_abs_diff_C=0.0,
                c_topk_exact_matches=7, c_topk_total=7, passed=True,
            )],
            inventory=[dict(
                system="CORAL", component="unified_ABC_total", models_deployed=1,
                parameter_count=200000, parameter_mib=0.8, disk_mib=1.2, restore_seconds=0.3, rf_trees=None,
            )],
            drift_audit=dict(baseline_anchor_ms=5.0, max_abs_drift_pct=1.2, thermal_or_power_drift_detected=False, probes=[{}]),
        )
        text = serving.format_summary_report(cfg, res)
        self.assertIn("P4_schema_width_aware", text)
        self.assertNotIn("decay_gating", text.lower())

    def test_07_task_a_width_group_invariance_without_t0_mask(self):
        """Regression test: B0 width_group omits t=0 mask while B1/B2 FIFO partner has t=0 mask."""
        device = torch.device("cpu")

        add_strong = coral_net.CoralAdapters(self.scaler)
        with torch.no_grad():
            for p in add_strong.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.4)
        bundle_strong = coral_net.make_bundle(self.parent_decay_gating, add_strong)
        for mod in bundle_strong.values():
            mod.eval()

        class NoT0Pipe:
            def __init__(self, base_pipe):
                self.base_pipe = base_pipe

            def prepare_batch(self, batch, *, need_cpu_b_history=False, share_window_read=True):
                prep = self.base_pipe.prepare_batch(
                    batch, need_cpu_b_history=need_cpu_b_history, share_window_read=share_window_read
                )
                for i, req in enumerate(batch):
                    if i in prep["masked"] and req.width_group_id == 0:
                        # Strip artificial mask on t=0 for B0 vehicles so B0-only width_group has positions[0] > 0.
                        entry = {k: v for k, v in prep["masked"][i].items()}
                        inp = {k: v.clone() for k, v in entry["inputs"].items()}
                        raw = inp["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
                        raw[0, :, :, 5] = 0.0
                        inp["x"] = raw.flatten(-2)
                        entry["inputs"] = inp
                        prep["masked"][i] = entry
                return prep

        eq_rows = serving.audit_plan_equivalence(
            self.requests, batch_size=4, pipe=NoT0Pipe(self.pipe), bundle=bundle_strong,
            device=device, available_fields=self.available_fields,
            atol_reuse=1e-4, atol_width_group=5e-4,
        )
        p4_row = next(r for r in eq_rows if r["comparison"] == "P4_vs_P1")
        self.assertTrue(p4_row["passed"])
        self.assertLess(p4_row["max_abs_diff_A"], 1e-4)


def check_install():
    print("Checking CORAL SERVING dependencies & local files...")
    for mod in ("numpy", "torch", "psutil", "threadpoolctl", "sklearn", "joblib"):
        try:
            m = __import__(mod)
            print(f"  [OK] {mod}: {getattr(m, '__version__', 'installed')}")
        except ImportError as exc:
            print(f"  [MISSING] {mod}: {exc}")
    for fname in ("serving_engine.py", "coral_model.py", "train_coral.py", "evaluate_coral.py", "b_readout.py"):
        p = source_path(fname)
        status = f"OK ({f.sha256(p)[:12]}...)" if p.exists() else "MISSING"
        print(f"  [FILE] {fname}: {status}")


if __name__ == "__main__":
    if "--check-install" in sys.argv:
        check_install()
        sys.exit(0)
    unittest.main(verbosity=2)
