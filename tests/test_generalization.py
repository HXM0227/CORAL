#!/usr/bin/env python3
"""Test generalization."""


import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

from pathlib import Path
import sqlite3
import unittest

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent

import coral_model as coral_net
import neural_pipeline as n
import preprocess as f
import test_physics_features as physics_fixture
import configuration_and_cold_start as generalization
import series_models


def make_synthetic_episode(seed=1, n_cells=16, n_probes=6, n_motors=2):
    rng = np.random.default_rng(seed)
    t_len = 65  # enough for 300s input (0..30) + 300s future (30..60)
    grid = np.arange(t_len, dtype=np.int64) * 10_000_000_000
    raw_t = grid.copy()

    scalar_vals = np.zeros((t_len, len(f.SCALAR_NAMES)), np.float32)
    scalar_vals[:, f.SCALAR_NAMES.index("speed")] = 48.0 + rng.normal(0, 2.5, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_voltage")] = 380.0 + rng.normal(0, 1.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_current")] = 35.0 + rng.normal(0, 4.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("soc")] = 72.0 - np.linspace(0, 1.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_max")] = 31.0 + rng.normal(0, 0.2, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_min")] = 28.0 + rng.normal(0, 0.2, t_len)
    scalar_valid = np.ones((t_len, len(f.SCALAR_NAMES)), bool)
    scalar_valid[:, f.SCALAR_NAMES.index("motor_speed")] = False
    scalar_valid[:, f.SCALAR_NAMES.index("motor_torque")] = False

    motor_vals = np.zeros((t_len, n_motors * 2), np.float32)
    for m_i in range(n_motors):
        # Distinct speeds/torques per motor so dual-motor swap is genuinely non-trivial.
        motor_vals[:, 2 * m_i] = 3200.0 + 400.0 * m_i + rng.normal(0, 80.0, t_len)
        motor_vals[:, 2 * m_i + 1] = 20.0 + 8.0 * m_i + rng.normal(0, 2.5, t_len)
    motor_valid = np.ones_like(motor_vals, bool)

    if n_cells:
        base_cell = np.linspace(3.55, 3.72, n_cells, dtype=np.float32)[None, :]
        cell_vals = (base_cell + rng.normal(0, 0.008, (t_len, n_cells))).astype(np.float32)
    else:
        cell_vals = np.zeros((t_len, 0), np.float32)
    cell_valid = np.ones((t_len, n_cells), bool)

    probe_vals = (29.0 + rng.normal(0, 0.6, (t_len, n_probes))).astype(np.float32) if n_probes else np.zeros((t_len, 0), np.float32)
    probe_valid = np.ones((t_len, n_probes), bool)

    cat_vals = np.zeros((t_len, len(f.CATEGORY_NAMES)), np.int32)
    cat_valid = np.ones((t_len, len(f.CATEGORY_NAMES)), bool)

    ep = dict(
        vehicle_id=f"syn_car_{seed}",
        episode_id=f"syn_ep_{seed}",
        raw_row=np.arange(t_len, dtype=np.int64),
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
    b_motor_str = ";".join(f"motor[{i+1}].{fld}" for i in range(n_motors) for fld in ("motor_speed", "motor_torque"))
    row = dict(
        window_id=f"syn_win_{seed}",
        vehicle_id=ep["vehicle_id"],
        episode_id=ep["episode_id"],
        input_index_start=0,
        input_index_end=30,
        input_start_ns=int(grid[0]),
        input_end_ns=int(grid[30]),
        span_start_ns=int(grid[0]),
        span_end_ns=int(grid[60]),
        time_block=seed % 4,
        A_cell="True" if n_cells else "False",
        A_system="True",
        B_cell="True" if n_cells else "False",
        B_scalar_fields="speed;pack_voltage;pack_current;soc;temp_max;temp_min",
        B_motor_fields=b_motor_str,
        C_candidate="True" if n_cells else "False",
    )
    return ep, row


def make_synthetic_scaler():
    fields = {name: dict(available=True, center=0.0, scale=1.0, resolution=0.001) for name in n.FIELDS}
    fields["speed"] = dict(available=True, center=30.0, scale=20.0, resolution=0.1)
    fields["pack_voltage"] = dict(available=True, center=380.0, scale=20.0, resolution=0.1)
    fields["pack_current"] = dict(available=True, center=0.0, scale=50.0, resolution=0.1)
    fields["motor_speed"] = dict(available=True, center=2000.0, scale=1500.0, resolution=1.0)
    fields["motor_torque"] = dict(available=True, center=0.0, scale=40.0, resolution=0.1)
    fields["cell"] = dict(available=True, center=3.65, scale=0.1, resolution=0.001)
    fields["cell_relative"] = dict(available=True, center=0.0, scale=0.02, resolution=0.001)
    fields["cell_spread"] = dict(available=True, center=0.15, scale=0.05, resolution=0.001)
    fields["probe"] = dict(available=True, center=29.0, scale=5.0, resolution=1.0)
    fields["probe_mean"] = dict(available=True, center=29.0, scale=5.0, resolution=1.0)
    return dict(fields=fields)


class TestGeneralization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        cls.scaler = make_synthetic_scaler()
        cls.settings = dict(min_observed_fraction=0.5, future_tolerance_seconds=15, min_future_fraction=0.5, min_cell_fraction=0.5)
        cls.parent_decay_gating = physics_fixture.make_synthetic_decay_gating(seed=41)
        additions = coral_net.CoralAdapters(cls.scaler)
        with torch.no_grad():
            for p in additions.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.02)
        cls.coral_bundle = coral_net.make_bundle(cls.parent_decay_gating, additions)
        for m in cls.coral_bundle.values():
            m.eval()

    def test_01_bms_permutation_coral_exact_equivariance_vs_slot_bound_model(self):
        device = torch.device("cpu")
        ep, row = make_synthetic_episode(seed=7, n_cells=16, n_probes=6, n_motors=2)

        class SlotSensitiveMockB(torch.nn.Module):
            """Simulates a fixed-slot wide-table model that binds weights to entity slot index."""
            def forward(self, batch):
                b_, _, e_, _ = batch["x"].shape
                slot_bias = torch.arange(e_, dtype=torch.float32)[None, :, None] * 0.25
                return slot_bias.expand(b_, e_, n.CHANNELS).clone()

        for task in ("A", "B", "C"):
            phase = {"A": "point30_remove", "B": "B", "C": "C"}[task]
            ex = n.make_example(ep, row, self.scaler, self.settings, phase, None)
            ex["window_id"] = row["window_id"]
            if task == "C":
                ex["ranking"] = f.ranking_target(ep, row["input_end_ns"], 300, 0.001, 15, 0.5, 0.5)

            models = dict(
                population={"coral": self.coral_bundle[task]},
                tabular={},
                neural=({"slot_bound_mock": SlotSensitiveMockB()} if task == "B" else {}),
            )
            orig_p, _ = generalization.predict_models_on_examples([ex], task, models, device, threads=1)
            orig_mac = generalization.car_macro_from_acc(generalization.score_task_examples([ex], orig_p, task, self.scaler), task, list(orig_p[0]))

            for rep in (1, 2, 3):
                pex, perm, inv = generalization.permute_example(ex, rep)
                # Verify dual-motor was swapped.
                m_idx = ex["layout"]["motor"]
                self.assertEqual(int(perm[m_idx[0]]), m_idx[1])
                self.assertEqual(int(perm[m_idx[1]]), m_idx[0])

                perm_p, _ = generalization.predict_models_on_examples([pex], task, models, device, threads=1)
                perm_mac = generalization.car_macro_from_acc(generalization.score_task_examples([pex], perm_p, task, self.scaler), task, list(perm_p[0]))


                oa = orig_p[0]["coral"]
                pa = perm_p[0]["coral"]
                unp = pa[:, inv, :] if task == "A" else (pa[inv, :] if task == "B" else pa[inv])
                max_diff = float(np.max(np.abs(unp - oa)))
                self.assertLess(max_diff, 1e-5, f"coral permutation drift on Task {task}: {max_diff}")
                self.assertAlmostEqual(orig_mac["coral"]["primary"], perm_mac["coral"]["primary"], places=5)

                if task == "B":
                    oa_s = orig_p[0]["slot_bound_mock"]
                    pa_s = perm_p[0]["slot_bound_mock"]
                    diff_s = float(np.max(np.abs(pa_s[inv, :] - oa_s)))
                    self.assertGreater(diff_s, 1.0, "Slot-bound mock should drift sharply under permutation")

    def test_02_diagnostic_only_triple_motor_zero_crash_vs_series_capacity_overflow(self):
        device = torch.device("cpu")
        # Mirror real diagnostic_only triple-motor EV 1 (567) (3 motors, 0 cells)
        ep3, row3 = make_synthetic_episode(seed=567, n_cells=0, n_probes=0, n_motors=3)

        class FixedCapacitySeriesWrapper(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.iface = series_models.Interface(cells=198, probes=60, motors=2)

            def forward(self, batch):
                vals, _, _, mapping = self.iface.pack(batch)
                return self.iface.unpack(vals[:, -1, :], mapping)

        for task in ("A", "B"):
            ex = generalization.make_diagnostic_example_unrestricted(ep3, row3, self.scaler, self.settings, task)
            self.assertIsNotNone(ex)
            models = dict(population={"coral": self.coral_bundle[task]}, tabular={}, neural={"fixed_cap_series": FixedCapacitySeriesWrapper()})
            preds, errs = generalization.predict_models_on_examples([ex], task, models, device, threads=1)

            self.assertNotIn("coral", errs)
            self.assertTrue(np.isfinite(preds[0]["coral"]).all())

            self.assertIn("fixed_cap_series", errs)
            self.assertIn("exceeds frozen capacity", errs["fixed_cap_series"][0])
            self.assertTrue(np.isnan(preds[0]["fixed_cap_series"]).all())

    def test_03_per_car_mlp_coldstart_fit_predict_and_scoring(self):
        # Build 8 support + 4 query examples for one car on Task B and Task C
        sup_b, qry_b, sup_c, qry_c = [], [], [], []
        for idx in range(12):
            ep, row = make_synthetic_episode(seed=30 + idx, n_cells=12, n_probes=4, n_motors=1)
            ex_b = n.make_example(ep, row, self.scaler, self.settings, "B", None)
            ex_b["window_id"] = row["window_id"]
            ex_c = n.make_example(ep, row, self.scaler, self.settings, "C", None)
            ex_c["window_id"] = row["window_id"]
            ex_c["ranking"] = f.ranking_target(ep, row["input_end_ns"], 300, 0.001, 15, 0.5, 0.5)
            if idx < 8:
                sup_b.append(ex_b)
                sup_c.append(ex_c)
            else:
                qry_b.append(ex_b)
                qry_c.append(ex_c)

        for task, sup, qry in (("B", sup_b, qry_b), ("C", sup_c, qry_c)):
            xy = generalization._extract_car_tabular_xy(sup, task)
            self.assertTrue(xy, f"Empty tabular XY for task {task}")
            preds, fit_s, m_bytes, ready = generalization._fit_predict_per_car_tabular(
                xy, qry, task, "per_car_MLP", seed=17, threads=1
            )
            self.assertTrue(ready)
            self.assertGreater(fit_s, 0.0)
            self.assertGreater(m_bytes, 0)
            acc = generalization.score_task_examples(qry, preds, task, self.scaler)
            mac = generalization.car_macro_from_acc(acc, task, ["per_car_MLP"])
            self.assertIn("per_car_MLP", mac)
            self.assertTrue(np.isfinite(mac["per_car_MLP"]["primary"]))

    def test_04_schema_catalog_unseen_and_midstream(self):
        import tempfile
        # Mirror exact real index.sqlite schema: episodes(episode_id, row_json) — NO `vehicle` column.
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, row_json TEXT)")
        rows = [
            ("ep_1", '{"episode_id": "ep_1", "vehicle_id": "src_1", "cell_count": "96", "probe_count": "24", "motor_count": "1"}'),
            ("ep_2", '{"episode_id": "ep_2", "vehicle_id": "tgt_seen", "cell_count": "96", "probe_count": "24", "motor_count": "1"}'),
            ("ep_3", '{"episode_id": "ep_3", "vehicle_id": "tgt_unseen", "cell_count": "126", "probe_count": "32", "motor_count": "2"}'),
            ("ep_4", '{"episode_id": "ep_4", "vehicle_id": "tgt_drift", "cell_count": "96", "probe_count": "24", "motor_count": "1"}'),
            ("ep_5", '{"episode_id": "ep_5", "vehicle_id": "tgt_drift", "cell_count": "96", "probe_count": "24", "motor_count": "2"}'),
        ]
        db.executemany("INSERT INTO episodes VALUES (?, ?)", rows)
        split = dict(source=["src_1"], validation=[], target=["tgt_seen", "tgt_unseen", "tgt_drift"])

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)

            (td / "episodes.csv").write_text(
                "episode_id,vehicle_id,cell_count,probe_count,motor_count,file,sha256\n"
                "ep_1,src_1,96,24,1,a.npz,aaa\n"
                "ep_diag,diag_3m,0,0,3,d.npz,ddd\n",
                encoding="utf-8",
            )
            (td / "windows.csv").write_text(
                "window_id,episode_id,vehicle_id,input_seconds,horizon_seconds,independent_window,span_start_ns,time_block\n"
                "w_diag_1,ep_diag,diag_3m,300,300,True,1000,0\n",
                encoding="utf-8",
            )
            seen, cat = generalization.load_population_schema_catalog(db, split, data_dir=td)
            self.assertEqual(seen, {(96, 24, 1)})
            self.assertFalse(cat["tgt_seen"]["dominant_unseen"])
            self.assertTrue(cat["tgt_unseen"]["dominant_unseen"])
            self.assertTrue(cat["tgt_drift"]["has_midstream_drift"])
            self.assertEqual(cat["diag_3m"]["max_motors"], 3)
            self.assertTrue(cat["diag_3m"]["dominant_unseen"])

            diag_map = generalization.load_diagnostic_windows(td, ["diag_3m"])
            self.assertIn("diag_3m", diag_map)
            self.assertEqual(len(diag_map["diag_3m"]), 1)
            self.assertEqual(diag_map["diag_3m"][0][0]["window_id"], "w_diag_1")
            self.assertEqual(diag_map["diag_3m"][0][1]["sha256"], "ddd")

    def test_05_summary_report_zero_decay_gating(self):
        cfg = dict(
            role="target", coral_seed=17, role_vehicles=124, diag_vehicles=346,
            reindexing_max_vehicles=0, coldstart_max_vehicles=0,
            cohort_counts=dict(reindexing_eligible_vehicles=118, reindexing_selected_vehicles=118, coldstart_eligible_vehicles=84, coldstart_selected_vehicles=84),
        )
        tables = dict(
            reindexing_summary=[dict(task="A", method="coral", vehicles=118, orig_mean=0.15, perm_mean=0.15, delta_mean=0.0, max_abs_diff=0.0)],
            reindexing_wide_slot=[dict(task="C", vehicles=78, orig_mean=0.95, perm_mean=0.52, degradation=0.43)],
            configuration_topology=[dict(task="B", cohort="unseen_schema", method="coral", vehicles=13, score=0.38, gap_vs_seen=0.005)],
            configuration_diag_serve=[dict(task="B", method="coral", attempted_vehicles=319, served_vehicles=319, vehicle_serve_rate_pct=100.0, crashed_vehicles=0, sample_error="")],
            configuration_diag_acc=[dict(task="B", slice="triple_motor_EV", method="coral", vehicles=1, score=0.41)],
            coldstart_curve=[dict(task="A", budget_label="5min(Z0)", method="coral_Z0", vehicles_evaluated=84, service_ready_pct=100.0, score=0.154, delta_vs_coral_z0=None, median_fit_s=0.0, median_model_kb=0.0)],
            coldstart_tco=[dict(population_size=100000, deployment="CORAL_unified", models_maintained=1, storage_gib=0.002, onboarding_train_hours=0.0, onboarding_wait="5 min (1 window, Z0)")],
        )
        txt = generalization.format_summary_report(cfg, tables)
        self.assertIn("CORAL_unified", txt)
        self.assertIn("reindexing=118/118 (cap=0)", txt)
        self.assertIn("coldstart=84/84 (cap=0)", txt)
        self.assertNotIn("decay_gating", txt.lower())

    def test_06_uncapped_defaults_and_full_cohort_selection(self):
        # 1. CLI defaults must have NO 32/36 vehicle cap (0 = all eligible)
        args = generalization.parser().parse_args([
            "--coral-dir", "/tmp/coral", "--evaluation-dir", "/tmp/evaluation", "--output-dir", "/tmp/out",
        ])
        self.assertEqual(args.reindexing_max_vehicles, 0)
        self.assertEqual(args.coldstart_max_vehicles, 0)


        role_cars = [f"car_{i:02d}" for i in range(45)]
        catalog = {}
        for i, c in enumerate(role_cars):
            if i < 5:
                catalog[c] = dict(max_motors=2, max_cells=96, max_probes=24)
            elif i < 38:
                catalog[c] = dict(max_motors=1, max_cells=96, max_probes=24)
            elif i < 42:
                catalog[c] = dict(max_motors=1, max_cells=0, max_probes=16)  # probe-only permutable
            else:
                catalog[c] = dict(max_motors=1, max_cells=0, max_probes=1)   # non-permutable
        all_reindexing = generalization.select_reindexing_eligible_vehicles(role_cars, catalog, max_vehicles=0)
        self.assertEqual(len(all_reindexing), 42)
        self.assertEqual(all_reindexing[:5], role_cars[:5])
        self.assertNotIn("car_42", all_reindexing)
        self.assertEqual(len(generalization.select_reindexing_eligible_vehicles(role_cars, catalog, max_vehicles=10)), 10)
        self.assertTrue(generalization.has_permutable_components({"cell_count": 0, "probe_count": 8, "motor_count": 1}))
        self.assertFalse(generalization.has_permutable_components({"cell_count": 0, "probe_count": 1, "motor_count": 1}))


        import json as _json
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, row_json TEXT)")
        db.execute("CREATE TABLE windows (window_id TEXT PRIMARY KEY, vehicle TEXT, episode TEXT, span_start INTEGER, row_json TEXT)")
        hour_ns = 3600 * 1_000_000_000
        cars_all = [f"ev_{i:02d}" for i in range(44)]
        for idx, car in enumerate(cars_all):
            ep_id = f"ep_{car}"
            db.execute("INSERT INTO episodes VALUES (?, ?)", (ep_id, _json.dumps({"episode_id": ep_id, "vehicle_id": car})))
            if idx < 40:

                for w in range(8):
                    st = w * 10 * hour_ns
                    en = st + 600_000_000_000
                    row = {"window_id": f"{car}_s{w}", "input_start_ns": st, "span_start_ns": st, "span_end_ns": en}
                    db.execute("INSERT INTO windows VALUES (?, ?, ?, ?, ?)", (row["window_id"], car, ep_id, st, _json.dumps(row)))
                for w in range(20):
                    st = (169 + w) * hour_ns
                    en = st + 600_000_000_000
                    row = {"window_id": f"{car}_q{w}", "input_start_ns": st, "span_start_ns": st, "span_end_ns": en}
                    db.execute("INSERT INTO windows VALUES (?, ?, ?, ?, ?)", (row["window_id"], car, ep_id, st, _json.dumps(row)))
            else:
                # Only 24h span -> does NOT satisfy 168h barrier
                for w in range(30):
                    st = w * 1800 * 1_000_000_000
                    en = st + 600_000_000_000
                    row = {"window_id": f"{car}_short{w}", "input_start_ns": st, "span_start_ns": st, "span_end_ns": en}
                    db.execute("INSERT INTO windows VALUES (?, ?, ?, ?, ?)", (row["window_id"], car, ep_id, st, _json.dumps(row)))

        all_coldstart = generalization.select_coldstart_long_span_vehicles(db, cars_all, max_vehicles=0, max_hours=168, min_query_windows=20)
        self.assertEqual(len(all_coldstart), 40)
        capped_coldstart = generalization.select_coldstart_long_span_vehicles(db, cars_all, max_vehicles=12, max_hours=168, min_query_windows=20)
        self.assertEqual(len(capped_coldstart), 12)


def check_install():
    print("Checking CORAL GENERALIZATION dependencies & local files...")
    for mod in ("numpy", "torch", "sklearn", "joblib", "xgboost", "pypots", "threadpoolctl"):
        try:
            m = __import__(mod)
            print(f"  [OK] {mod}: {getattr(m, '__version__', 'installed')}")
        except ImportError as exc:
            print(f"  [MISSING] {mod}: {exc}")
    for fname in ("configuration_and_cold_start.py", "coral_model.py", "train_coral.py", "evaluate_coral.py"):
        p = source_path(fname)
        status = f"OK ({f.sha256(p)[:12]}...)" if p.exists() else "MISSING"
        print(f"  [FILE] {fname}: {status}")


if __name__ == "__main__":
    if "--check-install" in sys.argv:
        check_install()
        sys.exit(0)
    unittest.main(verbosity=2)
