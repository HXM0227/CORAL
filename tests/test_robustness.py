#!/usr/bin/env python3
"""Test robustness."""


import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

import numpy as np
import torch

import statistical_baselines as b
import neural_pipeline as n
import preprocess as f
import physics_features as physics_net
import coral_model as coral_net
import perturbations as perturb
import robustness as robustness


def make_synthetic_scaler():
    fields = {}
    for name in n.FIELDS:
        fields[name] = {
            "center": float(physics_net.DEFAULT_CENTERS.get(name, 0.0)),
            "scale": float(physics_net.DEFAULT_SCALES.get(name, 1.0)),
            "available": True,
            "resolution": 0.001 if name == "cell" else 0.01,
        }
    fields["probe_mean"] = {"center": 25.0, "scale": 7.0, "available": True, "resolution": 0.1}
    return {"fields": fields}


def make_synthetic_episode(vehicle_id="syn_robustness", n_cells=16, n_probes=4, n_motors=2,
                           gear_ratio=60.0, i_aux=3.5, c_gain=3200.0, seed=17, asymmetric_motors=True):
    """Build a realistic L300+H300 episode (61 grid steps @ 10s = 600s) with true physical laws."""
    rng = np.random.default_rng(seed)
    t_raw = 70  # covers [-300s, +390s] at 10s spacing
    base_ns = 1_700_000_000_000_000_000
    raw_time_ns = base_ns + np.arange(t_raw, dtype=np.int64) * 10_000_000_000
    grid_time_ns = raw_time_ns.copy()
    raw_row = np.arange(1, t_raw + 1, dtype=np.int64)

    # First 8 steps idle (for I_aux calibration), then driving with smoothly varying speed & torque
    t_idx = np.arange(t_raw, dtype=np.float64)
    speed = np.where(t_idx < 8, 0.0, 25.0 + 18.0 * np.sin(t_idx * 0.25) + rng.normal(0, 0.3, t_raw))
    speed = np.clip(speed, 0.0, 120.0).astype(np.float32)

    m_speed = np.zeros((t_raw, n_motors), np.float32)
    m_torque = np.zeros((t_raw, n_motors), np.float32)
    for m_i in range(n_motors):
        w = speed * gear_ratio + rng.normal(0, 3.0, t_raw) * (speed > 1.0)
        tau_base = np.where(speed < 0.5, 0.0, 35.0 + 20.0 * np.cos(t_idx * 0.3) + rng.normal(0, 0.5, t_raw))
        if asymmetric_motors and n_motors >= 2 and m_i == 1:
            tau_base = tau_base * 0.45  # asymmetric rear motor torque
        m_speed[:, m_i] = w.astype(np.float32)
        m_torque[:, m_i] = tau_base.astype(np.float32)

    # Electromechanical power balance: I = I_aux + sum(tau * w / c_gain)
    pack_v = (380.0 - 0.02 * t_idx + rng.normal(0, 0.1, t_raw)).astype(np.float32)
    mech_i = np.sum(m_torque * m_speed / c_gain, axis=1) if n_motors > 0 else np.zeros(t_raw, np.float32)
    pack_i = (i_aux + mech_i + rng.normal(0, 0.15, t_raw)).astype(np.float32)
    soc = (75.0 - 0.05 * t_idx).astype(np.float32)
    temp_max = (28.0 + 0.01 * t_idx).astype(np.float32)
    temp_min = (25.0 + 0.008 * t_idx).astype(np.float32)

    scalar_vals = np.zeros((t_raw, len(f.SCALAR_NAMES)), np.float32)
    scalar_map = {
        "pack_voltage": pack_v, "pack_current": pack_i, "soc": soc, "speed": speed,
        "motor_speed": m_speed[:, 0] if n_motors > 0 else np.zeros(t_raw, np.float32),
        "motor_torque": m_torque[:, 0] if n_motors > 0 else np.zeros(t_raw, np.float32),
        "temp_max": temp_max, "temp_min": temp_min,
    }
    for j, name in enumerate(f.SCALAR_NAMES):
        scalar_vals[:, j] = scalar_map[name]
    scalar_valid = np.ones_like(scalar_vals, dtype=bool)

    for mf in f.MOTOR_FIELDS:
        scalar_valid[:, f.SCALAR_NAMES.index(mf)] = False

    motor_vals = np.zeros((t_raw, n_motors * 2), np.float32)
    for m_i in range(n_motors):
        motor_vals[:, 2 * m_i] = m_speed[:, m_i]
        motor_vals[:, 2 * m_i + 1] = m_torque[:, m_i]
    motor_valid = np.ones_like(motor_vals, dtype=bool)

    # Distinct cell baseline voltages (cell 0 and 1 lowest so Task C is non-degenerate!)
    cell_offsets = np.linspace(-0.040, +0.025, n_cells, dtype=np.float32)
    cell_vals = (3.45 + cell_offsets[None, :] - 0.0002 * t_idx[:, None] + rng.normal(0, 0.001, (t_raw, n_cells))).astype(np.float32)
    cell_valid = np.ones_like(cell_vals, dtype=bool)
    probe_vals = (26.0 + np.linspace(-1.0, 1.0, n_probes)[None, :] + 0.005 * t_idx[:, None]).astype(np.float32)
    probe_valid = np.ones_like(probe_vals, dtype=bool)
    cat_vals = np.ones((t_raw, len(f.CATEGORY_NAMES)), np.int32)
    cat_valid = np.ones_like(cat_vals, dtype=bool)

    ep = {
        "raw_time_ns": raw_time_ns,
        "raw_row": raw_row,
        "grid_time_ns": grid_time_ns,
        "grid_seconds": np.int64(10),
        "carry_seconds": np.int64(20),
        "scalar_values": scalar_vals, "scalar_valid": scalar_valid,
        "category_values": cat_vals, "category_valid": cat_valid,
        "cell_values": cell_vals, "cell_valid": cell_valid,
        "probe_values": probe_vals, "probe_valid": probe_valid,
        "motor_values": motor_vals, "motor_valid": motor_valid,
        "motor_ids": np.arange(1, n_motors + 1, dtype=np.int64),
        "pack_voltage_dependency": np.array("unknown"),
    }
    row = {
        "window_id": f"{vehicle_id}_w{seed}",
        "vehicle_id": vehicle_id,
        "episode_id": f"{vehicle_id}_ep0",
        "input_index_start": 0,
        "input_index_end": 30,
        "input_end_ns": int(grid_time_ns[30]),
        "time_block": 1,
        "A_cell": "True", "A_system": "True",
        "B_cell": "True", "B_scalar_fields": "pack_voltage;pack_current;soc;speed;temp_max;temp_min",
        "B_motor_fields": ";".join(
            f"motor[{m_id}].{mf}" for m_id in range(1, n_motors + 1) for mf in f.MOTOR_FIELDS
        ),
        "C_candidate": "True",
    }
    settings = {
        "grid_seconds": 10,
        "min_observed_fraction": 0.5,
        "future_tolerance_seconds": 15,
        "min_future_fraction": 0.5,
        "min_cell_fraction": 0.9,
    }
    return ep, row, settings


class TestRobustness(unittest.TestCase):
    def setUp(self):
        self.scaler = make_synthetic_scaler()
        self.ep2, self.row2, self.settings = make_synthetic_episode("dual_car", n_motors=2, seed=17)
        self.ep1, self.row1, _ = make_synthetic_episode("single_car", n_motors=1, seed=29)
        self.specs = {s.name: s for s in perturb.build_robustness_scenarios(include_outages=True, include_filtering=True)}

    def test_01_w0_equivalence_and_zero_leakage(self):
        # 1) B w=0 and C w=0 match standard n.make_example bit-for-bit
        ex_b0 = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["outages_B_motor_table_w000"])
        ref_b = n.make_example(self.ep2, self.row2, self.scaler, self.settings, "B")
        self.assertTrue(torch.allclose(ex_b0["inputs"]["x"], ref_b["inputs"]["x"], atol=0.0))
        self.assertTrue(torch.equal(ex_b0["targets"]["b_mask"], ref_b["targets"]["b_mask"]))

        # Verify past_base matches coral_net.gpu_protocol_base strictly
        bat = {k: v.unsqueeze(0) for k, v in ex_b0["inputs"].items()}
        gpu_base, _ = coral_net.gpu_protocol_base(bat)
        self.assertLess(float((gpu_base[0] - torch.from_numpy(ex_b0["past_base"])).abs().max().item()), 1e-5)

        # 2) Task A burst speed across W=0..300: identical cutoff target, strictly invisible erased tail
        ref_a_val, ref_a_mask = None, None
        for w in perturb.BURST_WIDTHS_A:
            ex = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs[f"outages_A_burst_speed_w{w:03d}"])
            self.assertIsNotNone(ex)
            if ref_a_val is None:
                ref_a_val, ref_a_mask = ex["targets"]["a"], ex["targets"]["a_mask"]
            else:
                self.assertTrue(torch.equal(ex["targets"]["a_mask"], ref_a_mask))
                self.assertTrue(torch.allclose(ex["targets"]["a"], ref_a_val, atol=0.0))
            veh = ex["layout"]["vehicle"]
            raw = ex["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
            vis_speed = raw[:, veh, 0, 1].bool()
            art_speed = raw[:, veh, 0, 5].bool()
            elapsed = ex["inputs"]["elapsed_seconds"]
            # Only t=-1 has artificial_mask=True; all t > -w have visible=False
            self.assertTrue(bool(art_speed[-1].item()) and not bool(art_speed[:-1].any().item()))
            if w == 300:
                self.assertFalse(bool(vis_speed.any().item()))
            else:
                erased = elapsed > -float(w)
                erased[-1] = True
                self.assertFalse(bool(vis_speed[erased].any().item()))
                self.assertTrue(bool(vis_speed[~erased].all().item()))

        # 3) Task B motor_table w=300 -> past_base on motor entities MUST be strictly 0.0 (zero leakage!)
        ex_b300 = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["outages_B_motor_table_w300"])
        for m_ent in ex_b300["layout"]["motor"]:
            self.assertEqual(float(np.abs(ex_b300["past_base"][m_ent, :2]).max()), 0.0)
        # Motor table erased -> vehicle speed still intact.
        veh = ex_b300["layout"]["vehicle"]
        self.assertGreater(float(ex_b300["inputs"]["x"][:, veh, 1].sum().item()), 0.0)

    def test_02_dual_motor_drop_and_storage_throttle(self):
        # Single-motor car MUST be skipped for dual_motor_only scenarios
        self.assertIsNone(perturb.make_perturbed_example(self.ep1, self.row1, self.scaler, self.settings, self.specs["outages_A_dual_motor_w300"]))

        # Dual-motor car: motor #1 (index 1) completely invisible across [-300, 0], motor #0 fully intact.
        ex = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["outages_A_dual_motor_w300"])
        self.assertIsNotNone(ex)
        m0, m1 = ex["layout"]["motor"][0], ex["layout"]["motor"][1]
        raw = ex["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        self.assertTrue(bool(raw[:, m0, 0, 1].bool().all().item()))
        self.assertFalse(bool(raw[:, m1, 0, 1].bool().any().item()))
        self.assertFalse(bool(raw[:, m1, 1, 1].bool().any().item()))
        # Targets exist ONLY on dropped motor #1 at t=-1
        self.assertTrue(bool(ex["targets"]["a_mask"][-1, m1, :2].all().item()))
        self.assertFalse(bool(ex["targets"]["a_mask"][:, m0, :].any().item()))

        # Storage throttling: stride 1 -> 2 -> 4 strictly reduces original cell frames and increases age.
        orig_counts, mean_ages = [], []
        for s in (1, 2, 4):
            exs = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs[f"outages_B_storage_stride_{s}x"])
            raw_s = exs["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
            c0 = exs["layout"]["cell"][0]
            orig_counts.append(int(raw_s[:, c0, 0, 2].sum().item()))
            mean_ages.append(float(raw_s[:, c0, 0, 4].mean().item()))
            # Table 1 speed stays untouched at 31 original observations
            self.assertEqual(int(raw_s[:, exs["layout"]["vehicle"], 0, 2].sum().item()), 31)
        self.assertGreater(orig_counts[0], orig_counts[1])
        self.assertGreater(orig_counts[1], orig_counts[2])
        self.assertLess(mean_ages[0], mean_ages[1])
        self.assertLess(mean_ages[1], mean_ages[2])

    def test_03_filtering_dirty_data_counterfactuals(self):
        # 1) Sentinel gate ON vs OFF (higher rate 0.15 locally to guarantee hits in tiny 31x16 window)
        s_on = perturb.ScenarioSpec(**{**self.specs["filtering_B_sentinel_gated"].__dict__, "rate": 0.15})
        s_off = perturb.ScenarioSpec(**{**self.specs["filtering_B_sentinel_ungated"].__dict__, "rate": 0.15})
        ex_on = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, s_on)
        ex_off = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, s_off)
        raw_on = ex_on["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        raw_off = ex_off["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        # Gated quarantines injected positions -> fewer visible entries & bounded max normalized value
        self.assertLess(int(raw_on[..., 1].sum().item()), int(raw_off[..., 1].sum().item()))
        self.assertLess(float(raw_on[..., 0].abs().max().item()), 50.0)
        self.assertGreater(float(raw_off[..., 0].abs().max().item()), 100.0)

        # 2) Dual-motor per_entity vs merged_avg
        ex_pe = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["filtering_B_dual_motor_per_entity"])
        ex_ma = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["filtering_B_dual_motor_merged_avg"])
        m0, m1 = ex_pe["layout"]["motor"][0], ex_pe["layout"]["motor"][1]
        r_pe = ex_pe["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        r_ma = ex_ma["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        # Asymmetric motors differ under per_entity, become identical under merged_avg.
        self.assertGreater(float((r_pe[:, m0, 1, 0] - r_pe[:, m1, 1, 0]).abs().max().item()), 0.5)
        self.assertLess(float((r_ma[:, m0, 1, 0] - r_ma[:, m1, 1, 0]).abs().max().item()), 1e-6)

        # 3) Partial cell frame gated vs ungated_zero
        ex_cg = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["filtering_C_partial_cell_gated"])
        ex_cu = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs["filtering_C_partial_cell_ungated_zero"])
        r_cg = ex_cg["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        r_cu = ex_cu["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        pack = ex_cg["layout"]["pack"]
        # Ungated zero-fill explodes cell_spread (channel 5 of PACK) compared to gated complete-frame.
        self.assertGreater(float(r_cu[:, pack, 5, 0].max().item()), float(r_cg[:, pack, 5, 0].max().item()) + 10.0)

    def test_04_stability_physics_invariants_and_icc1(self):
        centers, scales, _ = physics_net.scaler_buffers(self.scaler)
        g_by_car, i_by_car = {}, {}
        true_specs = [("car_A", 40.0, 1.5), ("car_B", 65.0, 4.5), ("car_C", 90.0, 7.5), ("car_D", 115.0, 10.5)]
        for cid, g_true, i_true in true_specs:
            g_by_car[cid], i_by_car[cid] = [], []
            for w_idx in range(6):
                ep, row, st = make_synthetic_episode(cid, n_motors=1, gear_ratio=g_true, i_aux=i_true, seed=100 + w_idx)
                ex = n.make_example(ep, row, self.scaler, st, "B")
                bat = {k: v.unsqueeze(0) for k, v in ex["inputs"].items()}
                inv = perturb.extract_physics_invariants(bat, centers, scales)[0]
                self.assertIsNotNone(inv["g_hat"])
                self.assertIsNotNone(inv["I_aux"])
                self.assertLess(abs(inv["g_hat"] - g_true) / g_true, 0.03)
                self.assertLess(abs(inv["I_aux"] - i_true), 0.5)
                g_by_car[cid].append(inv["g_hat"])
                i_by_car[cid].append(inv["I_aux"])

        icc_g = perturb.compute_icc1(g_by_car)
        icc_i = perturb.compute_icc1(i_by_car)
        self.assertGreater(icc_g["icc1"], 0.99)
        self.assertGreater(icc_i["icc1"], 0.99)
        self.assertLess(icc_g["median_within_cv"], 0.02)

    def test_05_end_to_end_scoring_aggregation_and_partial_nan(self):

        class MockPopulation(torch.nn.Module):
            def __init__(self, task, bias=0.0):
                super().__init__()
                self.task, self.bias = task, bias
            def forward(self, batch, base=None):
                B, T, E, _ = batch["x"].shape
                if self.task == "A":
                    return {"a": torch.full((B, T, E, n.CHANNELS), self.bias)}
                if self.task == "B":
                    return {"b": (base if base is not None else torch.zeros(B, E, n.CHANNELS)) + self.bias}
                raw = batch["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
                return {"c": -raw[:, -1, :, 0, 0] + self.bias}

        class MockNeural(torch.nn.Module):
            def __init__(self, task, bias=0.5):
                super().__init__()
                self.task, self.bias = task, bias
            def forward(self, batch):
                B, T, E, _ = batch["x"].shape
                if self.task == "A":
                    return torch.full((B, T, E, n.CHANNELS), self.bias)
                if self.task == "B":
                    return torch.full((B, E, n.CHANNELS), self.bias)
                return torch.zeros(B, E)

        models_by_task = {
            t: dict(population={"coral": MockPopulation(t, 0.0), "decay_gating": MockPopulation(t, 0.25)},
                    tabular={}, neural={"mlp": MockNeural(t, 0.45)})
            for t in ("A", "B", "C")
        }
        subset_specs = [
            self.specs["outages_A_burst_speed_w000"], self.specs["outages_A_burst_speed_w300"],
            self.specs["outages_B_motor_table_w000"], self.specs["outages_B_motor_table_w300"],
            self.specs["outages_C_cell_tail_w000"], self.specs["outages_C_cell_tail_w240"],
            self.specs["filtering_B_sentinel_gated"], self.specs["filtering_B_sentinel_ungated"],
            self.specs["filtering_C_partial_cell_gated"], self.specs["filtering_C_partial_cell_ungated_zero"],
        ]
        centers, scales, _ = physics_net.scaler_buffers(self.scaler)
        payloads = []
        for idx in range(6):
            ep, row, st = make_synthetic_episode(f"car_{idx}", n_motors=2, gear_ratio=50 + 10 * idx, i_aux=2 + idx, seed=50 + idx)
            scen_res = {}
            for sp in subset_specs:
                ex = perturb.make_perturbed_example(ep, row, self.scaler, st, sp)
                if ex is not None:
                    scen_res[sp.name] = robustness.score_examples_for_scenario(
                        [ex], sp, models_by_task[sp.task], self.scaler, torch.device("cpu"), 1, ["coral"], {}, 8
                    )
            ex_c = n.make_example(ep, row, self.scaler, st, "B")
            bat = {k: v.unsqueeze(0) for k, v in ex_c["inputs"].items()}
            inv_rows = []
            for rep in range(3):
                inv = perturb.extract_physics_invariants(bat, centers, scales)[0]
                inv["vehicle_id"] = f"car_{idx}"
                inv["window_id"] = f"car_{idx}_w{rep}"
                inv_rows.append(inv)
            payloads.append({"vehicle_id": f"car_{idx}", "is_dual_motor": True, "scenarios": scen_res, "physics": inv_rows})

        tables = robustness.aggregate_robustness_results(payloads, subset_specs, self.scaler, ["coral"])
        self.assertTrue(len(tables["summary"]) > 0)
        self.assertTrue(len(tables["paired"]) > 0)
        self.assertTrue(len(tables["filtering_gate"]) > 0)
        self.assertTrue(len(tables["phys_summary"]) == 4)


        w300_rows = {r["method"]: r for r in tables["summary"]
                     if r["scenario"] == "outages_A_burst_speed_w300" and r["field"] == "OVERALL"}
        self.assertEqual(w300_rows["coral"]["vehicles_scored"], 6)
        self.assertAlmostEqual(w300_rows["coral"]["valid_output_rate"], 1.0)
        self.assertNotIn("last", w300_rows)

        cfg = dict(role="target", coral_seeds=[17], vehicles_scored=6, max_windows_per_vehicle=48, dual_motor_max_windows=256)
        clip = robustness.format_summary_report(cfg, tables)
        self.assertIn("STRUCTURED OUTAGE", clip)
        self.assertIn("INPUT FILTERING", clip)
        self.assertIn("ESTIMATES WITHOUT METADATA", clip)

    def test_06_real_coral_forward_on_all_robustness_scenarios(self):

        import test_physics_features as physics_fixture
        decay_gating_bundle = physics_fixture.make_synthetic_decay_gating(seed=41)
        add = coral_net.CoralAdapters(self.scaler)
        bundle = coral_net.make_bundle(decay_gating_bundle, add)
        for m in bundle.values():
            m.eval()

        checked = 0
        with torch.no_grad():
            for sp in perturb.build_robustness_scenarios(include_outages=True, include_filtering=True):
                ex = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, sp)
                if ex is None:
                    continue
                bat = {k: v.unsqueeze(0) for k, v in ex["inputs"].items()}
                base = torch.from_numpy(ex["past_base"]).unsqueeze(0) if sp.task == "B" else None
                out = bundle[sp.task](bat, base)[sp.task.lower()]
                self.assertTrue(bool(torch.isfinite(out).all().item()), f"Nonfinite coral output on {sp.name}")
                checked += 1
        self.assertGreaterEqual(checked, 30)

    def test_07_zero_motor_and_zero_cell_edge_cases(self):
        # Verify zero crashes on 0-motor and 0-cell/0-probe vehicles (matching 15 target cars each!)
        ep_0m, row_0m, st = make_synthetic_episode("zero_motor_car", n_cells=12, n_probes=4, n_motors=0, seed=71)
        ep_0c, row_0c, _ = make_synthetic_episode("zero_cell_car", n_cells=0, n_probes=0, n_motors=1, seed=72)
        row_0c["A_cell"] = "False"
        row_0c["B_cell"] = "False"
        row_0c["C_candidate"] = "False"
        centers, scales, _ = physics_net.scaler_buffers(self.scaler)
        import test_physics_features as physics_fixture
        bundle = coral_net.make_bundle(physics_fixture.make_synthetic_decay_gating(seed=41), coral_net.CoralAdapters(self.scaler))
        for m in bundle.values():
            m.eval()

        for ep_x, row_x in ((ep_0m, row_0m), (ep_0c, row_0c)):
            ex_clean = n.make_example(ep_x, row_x, self.scaler, st, "B")
            bat = {k: v.unsqueeze(0) for k, v in ex_clean["inputs"].items()}
            inv = perturb.extract_physics_invariants(bat, centers, scales)[0]
            if ep_x is ep_0m:
                self.assertEqual(inv["n_motors"], 0)
                self.assertIsNone(inv["g_hat"])
            else:
                self.assertEqual(inv["n_cells"], 0)
                self.assertIsNotNone(inv["g_hat"])
            with torch.no_grad():
                for sp in perturb.build_robustness_scenarios(include_outages=True, include_filtering=True):
                    ex = perturb.make_perturbed_example(ep_x, row_x, self.scaler, st, sp)
                    if ex is None:
                        continue
                    b_in = {k: v.unsqueeze(0) for k, v in ex["inputs"].items()}
                    base = torch.from_numpy(ex["past_base"]).unsqueeze(0) if sp.task == "B" else None
                    out = bundle[sp.task](b_in, base)[sp.task.lower()]
                    self.assertTrue(bool(torch.isfinite(out).all().item()), f"Nonfinite on edge car/{sp.name}")

    def test_08_series_modern_forecasters_and_rankers_on_robustness(self):

        import series_models
        iface = series_models.Interface(cells=20, probes=8, motors=2)
        b_models = {m: series_models.SeriesModel(m, 31, iface, width=32).eval() for m in ("dlinear", "patchtst", "itransformer")}
        c_models = {m + "_voltage_rank": series_models.RankVoltage(b_models[m]).eval() for m in ("patchtst", "itransformer")}
        with torch.no_grad():
            for sp_name in ("outages_B_motor_table_w000", "outages_B_motor_table_w300", "outages_B_storage_stride_4x",
                            "filtering_B_sentinel_gated", "filtering_B_sentinel_ungated", "filtering_B_partial_cell_ungated_zero"):
                ex = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs[sp_name])
                bat = {k: v.unsqueeze(0) for k, v in ex["inputs"].items()}
                for m_name, model in b_models.items():
                    out = model(bat)
                    self.assertTrue(bool(torch.isfinite(out).all().item()), f"SERIES {m_name} nonfinite on {sp_name}")
            for sp_name in ("outages_C_cell_tail_w240", "outages_C_storage_stride_4x", "filtering_C_sentinel_ungated", "filtering_C_partial_cell_ungated_zero"):
                ex = perturb.make_perturbed_example(self.ep2, self.row2, self.scaler, self.settings, self.specs[sp_name])
                bat = {k: v.unsqueeze(0) for k, v in ex["inputs"].items()}
                for m_name, model in c_models.items():
                    out = model(bat)
                    self.assertTrue(bool(torch.isfinite(out).all().item()), f"SERIES {m_name} nonfinite on {sp_name}")


def check_install():
    print("=== ROBUSTNESS Environment & File Integrity Check ===")
    for pkg in ("numpy", "pandas", "torch", "sklearn", "joblib", "xgboost", "pypots"):
        try:
            mod = __import__(pkg)
            print(f"  [OK]      {pkg:10s} {getattr(mod, '__version__', 'installed')}")
        except ImportError:
            print(f"  [MISSING] {pkg:10s} (not installed in this environment)")
    print(f"  [OK]      CUDA available: {torch.cuda.is_available()}" +
          (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    for mod in (perturb, robustness, coral_net):
        p = Path(mod.__file__).resolve()
        print(f"  [SHA256]  {p.name:28s} {f.sha256(p)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-install", action="store_true", help="Print library versions & script SHA256 hashes")
    args, remaining = cli.parse_known_args()
    if args.check_install:
        check_install()
        sys.exit(0)
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
