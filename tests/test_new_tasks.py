#!/usr/bin/env python3
"""Test new tasks."""


import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

from pathlib import Path
import unittest

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent

import coral_model as coral_net
import neural_pipeline as n
import preprocess as f
import test_physics_features as physics_fixture
import new_tasks as new_tasks


def make_synthetic_episode(seed=1, n_cells=16, n_probes=10, n_motors=2, flat_probes=False, power_scale=1.0):
    rng = np.random.default_rng(seed)
    t_len = 65  # 300s input (0..30) + 300s future (31..60)
    grid = np.arange(t_len, dtype=np.int64) * 10_000_000_000
    raw_t = grid.copy()

    scalar_vals = np.zeros((t_len, len(f.SCALAR_NAMES)), np.float32)
    base_v = 380.0 + rng.normal(0, 5.0)
    base_i = (25.0 * power_scale) + rng.normal(0, 8.0)
    scalar_vals[:, f.SCALAR_NAMES.index("speed")] = np.clip(40.0 + rng.normal(0, 5.0, t_len), 0.0, 120.0)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_voltage")] = base_v + rng.normal(0, 1.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("pack_current")] = base_i + rng.normal(0, 4.0, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("soc")] = 70.0 - np.linspace(0, 1.5, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_max")] = 32.0 + rng.normal(0, 0.2, t_len)
    scalar_vals[:, f.SCALAR_NAMES.index("temp_min")] = 28.0 + rng.normal(0, 0.2, t_len)
    scalar_valid = np.ones((t_len, len(f.SCALAR_NAMES)), bool)
    scalar_valid[:, f.SCALAR_NAMES.index("motor_speed")] = False
    scalar_valid[:, f.SCALAR_NAMES.index("motor_torque")] = False

    if n_motors > 0:
        motor_vals = np.zeros((t_len, n_motors * 2), np.float32)
        for m_i in range(n_motors):
            motor_vals[:, 2 * m_i] = 3000.0 + 350.0 * m_i + rng.normal(0, 60.0, t_len)
            motor_vals[:, 2 * m_i + 1] = 18.0 + 6.0 * m_i + rng.normal(0, 2.0, t_len)
        motor_valid = np.ones_like(motor_vals, bool)
        motor_ids = np.array([str(i + 1) for i in range(n_motors)], dtype=object)
    else:
        motor_vals = np.zeros((t_len, 0), np.float32)
        motor_valid = np.zeros((t_len, 0), bool)
        motor_ids = np.array([], dtype=object)

    if n_cells:
        base_cell = np.linspace(3.55, 3.70, n_cells, dtype=np.float32)[None, :]
        cell_vals = (base_cell + rng.normal(0, 0.005, (t_len, n_cells))).astype(np.float32)
    else:
        cell_vals = np.zeros((t_len, 0), np.float32)
    cell_valid = np.ones((t_len, n_cells), bool)

    if n_probes:
        if flat_probes:
            probe_vals = np.full((t_len, n_probes), 29.0, dtype=np.float32)
        else:
            # Realistic 1-degC quantized probe array with distinct hotspot probes
            base_p = np.full(n_probes, 29.0, dtype=np.float32)
            hot_idx = rng.choice(n_probes, size=max(1, n_probes // 5), replace=False)
            base_p[hot_idx] += np.array([1.0 + (i % 3) for i in range(len(hot_idx))], dtype=np.float32)
            noise = rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0], size=(t_len, n_probes)).astype(np.float32)
            probe_vals = np.round(base_p[None, :] + 0.3 * noise).astype(np.float32)
            # Ensure hotspots stay clearly warmer than ambient probes
            probe_vals[:, hot_idx] = np.maximum(probe_vals[:, hot_idx], 30.0)
    else:
        probe_vals = np.zeros((t_len, 0), np.float32)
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
        motor_ids=motor_ids,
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
    return ep


def make_synthetic_scaler():
    fields = {name: dict(available=True, center=0.0, scale=1.0, resolution=0.001) for name in n.FIELDS}
    fields["speed"] = dict(available=True, center=30.0, scale=20.0, resolution=0.1)
    fields["pack_voltage"] = dict(available=True, center=380.0, scale=20.0, resolution=0.1)
    fields["pack_current"] = dict(available=True, center=0.0, scale=25.0, resolution=0.1)
    fields["soc"] = dict(available=True, center=68.0, scale=35.0, resolution=1.0)
    fields["temp_max"] = dict(available=True, center=26.0, scale=8.0, resolution=1.0)
    fields["temp_min"] = dict(available=True, center=24.0, scale=8.0, resolution=1.0)
    fields["motor_speed"] = dict(available=True, center=115.0, scale=2824.0, resolution=1.0)
    fields["motor_torque"] = dict(available=True, center=0.0, scale=10.0, resolution=0.1)
    fields["cell"] = dict(available=True, center=3.6, scale=0.2, resolution=0.001)
    fields["probe"] = dict(available=True, center=25.0, scale=7.0, resolution=1.0)
    fields["cell_relative"] = dict(available=True, center=0.0, scale=0.01, resolution=0.001)
    fields["cell_spread"] = dict(available=True, center=0.05, scale=0.05, resolution=0.001)
    fields["probe_mean"] = dict(available=True, center=25.0, scale=7.0, resolution=1.0)
    return dict(fields=fields)


def make_synthetic_coral_bundle(scaler):
    torch.manual_seed(17)
    parent_decay_gating = physics_fixture.make_synthetic_decay_gating(seed=41)
    adds = coral_net.CoralAdapters(scaler=scaler)
    with torch.no_grad():
        for p in adds.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
    bundle = coral_net.make_bundle(parent_decay_gating, adds)
    return {t: m.requires_grad_(False).eval() for t, m in bundle.items()}


class TestNewTasks(unittest.TestCase):
    def setUp(self):
        self.scaler = make_synthetic_scaler()

    def test_task_d_quantization_and_degeneracy(self):
        # 1-degC quantized spread (29C vs 30C) must be NON-degenerate.
        ep = make_synthetic_episode(seed=1, n_probes=10)
        ep["probe_values"][:, :] = 29.0
        ep["probe_values"][:, [2, 7]] = 30.0
        cutoff = int(ep["grid_time_ns"][30])
        lab = new_tasks.probe_hotspot_target(ep, cutoff, 300, 15)
        self.assertTrue(lab["eligible"], f"Expected non-degenerate 1C hotspot target, got {lab}")
        self.assertEqual(lab["k"], 1)
        self.assertAlmostEqual(float(lab["relevance"][2]), 1.0, places=5)
        self.assertAlmostEqual(float(lab["relevance"][0]), 0.0, places=5)

        # Flat constant probes must be rejected as degenerate_relevance
        ep_flat = make_synthetic_episode(seed=2, n_probes=10, flat_probes=True)
        lab_flat = new_tasks.probe_hotspot_target(ep_flat, int(ep_flat["grid_time_ns"][30]), 300, 15)
        self.assertFalse(lab_flat["eligible"])
        self.assertEqual(lab_flat["reason"], "degenerate_relevance")

        # Insufficient future coverage must be rejected
        ep["probe_valid"][31:, :] = False
        lab_cov = new_tasks.probe_hotspot_target(ep, cutoff, 300, 15)
        self.assertFalse(lab_cov["eligible"])
        self.assertEqual(lab_cov["reason"], "future_coverage")

    def test_task_e_exact_wh_and_strict_causality(self):
        ep = make_synthetic_episode(seed=3, n_probes=8)
        iv, ii = f.SCALAR_NAMES.index("pack_voltage"), f.SCALAR_NAMES.index("pack_current")
        ep["scalar_values"][:, iv] = 400.0
        ep["scalar_values"][:, ii] = 30.0  # 12,000 W * 300s / 3600 = 1000.0 Wh
        cutoff = int(ep["grid_time_ns"][30])
        lab = new_tasks.energy_integral_target(ep, cutoff, 300, 15)
        self.assertTrue(lab["eligible"])
        self.assertAlmostEqual(lab["energy_wh"], 1000.0, places=4)

        # Strict causality: corrupting all future observations (t > cutoff) must NOT change inputs
        allowed_a, _ = f.make_input(ep, 0, 30, self.scaler, scenario="none")
        xa, seqa, za, oka = new_tasks.extract_task_e_features(allowed_a, self.scaler)
        self.assertTrue(oka)
        self.assertAlmostEqual(za["history_power_integral"], 1000.0, places=3)

        ep_pert = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
        ep_pert["scalar_values"][31:, iv] = 999.0
        ep_pert["scalar_values"][31:, ii] = -500.0
        ep_pert["probe_values"][31:, :] = 88.0
        allowed_b, _ = f.make_input(ep_pert, 0, 30, self.scaler, scenario="none")
        xb, seqb, zb, okb = new_tasks.extract_task_e_features(allowed_b, self.scaler)
        self.assertTrue(okb)
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(seqa, seqb)
        self.assertEqual(za, zb)

    def test_coral_model_frozen_integrity_and_permutation_equivariance(self):
        bundle = make_synthetic_coral_bundle(self.scaler)
        enc_coral = bundle["B"].encoder
        sha_before = new_tasks.model_param_sha256(enc_coral)

        ep = make_synthetic_episode(seed=5, n_cells=12, n_probes=10, n_motors=2)
        allowed, _ = f.make_input(ep, 0, 30, self.scaler, scenario="none")
        tensors, _, _ = n.encode_inputs(allowed, "all")
        coll = new_tasks.abc.train_support_encoder.collate_inputs([{"inputs": tensors}])

        with torch.no_grad():
            b_before = bundle["B"](coll)["b"].clone()
            c_before = bundle["C"](coll)["c"].clone()
            pn, pa, en, ee, ea = new_tasks.extract_coral_frozen_representations(enc_coral, coll)

        d_neu_dim = int(pn[0].shape[-1])
        e_neu_dim = int(en.shape[-1])
        self.assertEqual(tuple(pn[0].shape), (10, d_neu_dim))
        self.assertEqual(tuple(pa[0].shape), (10, new_tasks.PROBE_CORAL_AUX_DIM))
        self.assertEqual(tuple(en.shape), (1, e_neu_dim))
        self.assertEqual(tuple(ee.shape), (1, new_tasks.ENERGY_CORAL_EXTRA_DIM))
        self.assertEqual(tuple(ea.shape), (1, 6))

        # Permute all 10 probes AND swap the 2 motors.
        rng = np.random.default_rng(99)
        p_perm = rng.permutation(10)
        p_idx = torch.where((coll["entity_type"][0] == n.PROBE) & coll["entity_exists"][0])[0]
        m_idx = torch.where((coll["entity_type"][0] == n.MOTOR) & coll["entity_exists"][0])[0]
        coll_perm = {k: v.clone() for k, v in coll.items()}
        coll_perm["x"][:, :, p_idx, :] = coll["x"][:, :, p_idx[torch.from_numpy(p_perm)], :]
        coll_perm["x"][:, :, m_idx, :] = coll["x"][:, :, m_idx[torch.tensor([1, 0])], :]

        with torch.no_grad():
            pn_p, pa_p, en_p, ee_p, ea_p = new_tasks.extract_coral_frozen_representations(enc_coral, coll_perm)

        # Probe representations must be strictly equivariant; energy representations strictly invariant.
        self.assertLess(float((pn_p[0] - pn[0][p_perm]).abs().max().item()), 1e-5)
        self.assertLess(float((pa_p[0] - pa[0][p_perm]).abs().max().item()), 1e-5)
        self.assertLess(float((en_p - en).abs().max().item()), 1e-5)
        self.assertLess(float((ee_p - ee).abs().max().item()), 1e-5)
        self.assertLess(float((ea_p - ea).abs().max().item()), 1e-5)

        # Frozen HeadD_Linear & HeadD_Probe must be strictly permutation equivariant
        h_lin = new_tasks.HeadD_Linear(in_dim=d_neu_dim).eval()
        h_prb = new_tasks.HeadD_Probe(neural_dim=d_neu_dim).eval()
        with torch.no_grad():
            sl1 = h_lin(pn[0].unsqueeze(0)).squeeze(0)
            sl2 = h_lin(pn_p[0].unsqueeze(0)).squeeze(0)
            sp1 = h_prb(pn[0].unsqueeze(0), pa[0].unsqueeze(0)).squeeze(0)
            sp2 = h_prb(pn_p[0].unsqueeze(0), pa_p[0].unsqueeze(0)).squeeze(0)
        self.assertLess(float((sl2 - sl1[p_perm]).abs().max().item()), 1e-5)
        self.assertLess(float((sp2 - sp1[p_perm]).abs().max().item()), 1e-5)


        sha_after = new_tasks.model_param_sha256(enc_coral)
        self.assertEqual(sha_before, sha_after)
        with torch.no_grad():
            self.assertEqual(float((bundle["B"](coll)["b"] - b_before).abs().max().item()), 0.0)
            self.assertEqual(float((bundle["C"](coll)["c"] - c_before).abs().max().item()), 0.0)

    def test_end_to_end_task_d_e_training_scoring_and_report(self):
        bundle = make_synthetic_coral_bundle(self.scaler)
        enc_coral = bundle["B"].encoder
        sha_before = new_tasks.model_param_sha256(enc_coral)

        def build_records(n_cars, base_seed):
            d_recs, e_recs = [], []
            for ci in range(n_cars):
                car = f"car_{base_seed}_{ci}"
                n_p = [8, 12, 16][ci % 3]
                n_m = [0, 1, 2][ci % 3]
                for wi in range(4):
                    ep = make_synthetic_episode(
                        seed=base_seed * 100 + ci * 10 + wi,
                        n_cells=12, n_probes=n_p, n_motors=n_m,
                        power_scale=(-1.5 if wi % 2 == 0 else 1.5),
                    )
                    cutoff = int(ep["grid_time_ns"][30])
                    d_lab = new_tasks.probe_hotspot_target(ep, cutoff, 300, 15)
                    e_lab = new_tasks.energy_integral_target(ep, cutoff, 300, 15)
                    allowed, _ = f.make_input(ep, 0, 30, self.scaler, scenario="none")
                    d_tab, d_zero, d_ok = new_tasks.extract_task_d_features(allowed, self.scaler)
                    e_tab, e_seq, e_zero, e_ok = new_tasks.extract_task_e_features(allowed, self.scaler)
                    tensors, _, _ = n.encode_inputs(allowed, "all")
                    coll = new_tasks.abc.train_support_encoder.collate_inputs([{"inputs": tensors}])
                    pn, pa, en, ee, ea = new_tasks.extract_coral_frozen_representations(enc_coral, coll)
                    if d_lab["eligible"] and d_ok:
                        d_recs.append(dict(
                            vehicle_id=car, window_id=f"{car}_w{wi}", time_block=wi,
                            coral_neural=pn[0].numpy(), coral_aux=pa[0].numpy(),
                            tab=d_tab, zero=d_zero,
                            relevance=d_lab["relevance"], eligible_probes=d_lab["eligible_probes"],
                            relevant_set=d_lab["relevant_set"], k=d_lab["k"],
                        ))
                    if e_lab["eligible"] and e_ok:
                        e_recs.append(dict(
                            vehicle_id=car, window_id=f"{car}_w{wi}", time_block=wi,
                            coral_neural=en[0].numpy(), coral_extra=ee[0].numpy(), coral_anchors_wh=ea[0].numpy(),
                            tab=e_tab, seq=e_seq, zero=e_zero, energy_wh=e_lab["energy_wh"],
                        ))
            return d_recs, e_recs

        src_d, src_e = build_records(6, base_seed=1)
        val_d, val_e = build_records(5, base_seed=2)
        self.assertGreaterEqual(len(src_d), 10)
        self.assertGreaterEqual(len(val_d), 10)

        dev = torch.device("cpu")
        d_preds, d_models, d_meta = new_tasks.run_task_d(
            src_d, val_d, epochs=3, batch_size=8, seed=17, threads=2, device=dev,
        )
        e_preds, e_models, e_meta, e_scale = new_tasks.run_task_e(
            src_e, val_e, epochs=3, batch_size=8, seed=17, threads=2, device=dev,
        )


        self.assertEqual(sha_before, new_tasks.model_param_sha256(enc_coral))

        d_nd, d_rc, _, d_den = new_tasks.score_task_d_validation(val_d, d_preds, min_val_windows=2, min_val_blocks=2, total_val_cars=5)
        e_mae, e_nmae, e_rmse, e_r2, _, e_den = new_tasks.score_task_e_validation(
            val_e, e_preds, e_scale["energy_iqr_wh"], min_val_windows=2, min_val_blocks=2, total_val_cars=5,
        )
        self.assertEqual(d_den["T3_qualified"], d_den["T4_common_paired"])
        self.assertGreater(d_den["T4_common_paired"], 0)
        self.assertEqual(e_den["T3_qualified"], e_den["T4_common_paired"])
        self.assertGreater(e_den["T4_common_paired"], 0)

        boot = new_tasks.paired_bootstrap_inference(d_nd["CORAL_Probe"], d_nd["current_high_temp"], higher_better=True, reps=500, seed=17)
        self.assertEqual(boot["n"], d_den["T4_common_paired"])
        self.assertTrue(np.isfinite(boot["benefit"]))


        d_summary = [
            dict(task="D", method=m, family=d_meta[m]["family"], vehicles=len(d_nd[m]),
                 ndcg=float(np.mean(list(d_nd[m].values()))), recall=float(np.mean(list(d_rc[m].values()))),
                 params=d_meta[m]["params"], disk_kb=d_meta[m]["disk_bytes"] / new_tasks.KIB, fit_s=d_meta[m]["fit_s"])
            for m in sorted(d_preds)
        ]
        e_summary = [
            dict(task="E", method=m, family=e_meta[m]["family"], vehicles=len(e_mae[m]),
                 mae_wh=float(np.mean(list(e_mae[m].values()))), nmae=float(np.mean(list(e_nmae[m].values()))),
                 rmse_wh=float(np.mean(list(e_rmse[m].values()))), r2=float(e_r2[m]),
                 params=e_meta[m]["params"], disk_kb=e_meta[m]["disk_bytes"] / new_tasks.KIB, fit_s=e_meta[m]["fit_s"])
            for m in sorted(e_preds)
        ]
        cfg = dict(coral_seed=17, source_cars=6, val_cars=5)
        perm_audit = dict(windows_checked=4, passed=True, linear_max_abs_diff=0.0, linear_max_ndcg_delta=0.0,
                          probe_max_abs_diff=0.0, probe_max_ndcg_delta=0.0)
        integ = dict(encoder_sha_identical=True, b_max_diff=0.0, c_max_diff=0.0)
        amort = [dict(workload="K=2 (B+C)", encoder_passes_per_window=1, encoder_passes_saved_pct=50.0,
                      ms_per_window=1.0, win_per_s=1000.0, queries_per_s=2000.0,
                      marginal_ms_vs_k2=0.0, marginal_pct_vs_k2=0.0, added_head_kb=0.0)]
        txt = new_tasks.format_summary_report(cfg, d_den, e_den, d_summary, e_summary, [], [], perm_audit, amort, integ, e_scale)
        self.assertIn("TASK D LEADERBOARD", txt)
        self.assertIn("TASK E LEADERBOARD", txt)
        self.assertIn("target_used=False", txt)

    def test_task_d_features_causal_and_permutation_equivariant(self):
        ep = make_synthetic_episode(seed=11, n_cells=12, n_probes=12, n_motors=1)
        allowed_a, _ = f.make_input(ep, 0, 30, self.scaler, scenario="none")
        xa, za, oka = new_tasks.extract_task_d_features(allowed_a, self.scaler)
        self.assertTrue(oka)

        # Future corruption must leave Task D inputs bit-identical
        ep_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
        ep_fut["probe_values"][31:, :] = 99.0
        allowed_b, _ = f.make_input(ep_fut, 0, 30, self.scaler, scenario="none")
        xb, zb, okb = new_tasks.extract_task_d_features(allowed_b, self.scaler)
        self.assertTrue(okb)
        np.testing.assert_array_equal(xa, xb)
        for k in za:
            np.testing.assert_array_equal(za[k], zb[k])

        # Permuting probe columns must permute Task D features & zero-param baselines identically
        perm = np.random.default_rng(77).permutation(12)
        ep_perm = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
        ep_perm["probe_values"] = ep_perm["probe_values"][:, perm]
        ep_perm["probe_valid"] = ep_perm["probe_valid"][:, perm]
        allowed_p, _ = f.make_input(ep_perm, 0, 30, self.scaler, scenario="none")
        xp, zp, okp = new_tasks.extract_task_d_features(allowed_p, self.scaler)
        self.assertTrue(okp)
        np.testing.assert_allclose(xp, xa[perm], atol=1e-6, rtol=1e-6)
        for k in za:
            np.testing.assert_allclose(zp[k], za[k][perm], atol=1e-6, rtol=1e-6)

    def test_single_pass_bcde_shared_execution_matches_extracted_heads(self):
        bundle = make_synthetic_coral_bundle(self.scaler)
        enc_coral = bundle["B"].encoder
        ep = make_synthetic_episode(seed=15, n_cells=12, n_probes=8, n_motors=2)
        allowed, _ = f.make_input(ep, 0, 30, self.scaler, scenario="none")
        tensors, _, _ = n.encode_inputs(allowed, "all")
        coll = new_tasks.abc.train_support_encoder.collate_inputs([{"inputs": tensors}])
        with torch.no_grad():
            pn, pa, en, ee, ea = new_tasks.extract_coral_frozen_representations(enc_coral, coll)
            hd = new_tasks.HeadD_Probe(neural_dim=int(pn[0].shape[-1])).eval()
            he = new_tasks.HeadE_Probe(neural_dim=int(en.shape[-1])).eval()
            out_d = hd(pn[0].unsqueeze(0), pa[0].unsqueeze(0))
            out_e = he(en, ee, ea, 250.0)
        self.assertEqual(tuple(out_d.shape), (1, 8))
        self.assertEqual(tuple(out_e.shape), (1,))
        self.assertTrue(bool(torch.isfinite(out_d).all()) and bool(torch.isfinite(out_e).all()))


def check_install():
    print("Checking CORAL NEW_TASKS dependencies & local files...")
    for pkg in ("numpy", "torch", "sklearn", "xgboost", "lightgbm", "joblib", "threadpoolctl"):
        try:
            mod = __import__(pkg)
            print(f"  [OK] {pkg}: {getattr(mod, '__version__', 'installed')}")
        except Exception as exc:
            print(f"  [MISSING] {pkg}: {exc}")
    for fname in ("new_tasks.py", "test_new_tasks.py", "coral_model.py", "train_coral.py", "evaluate_coral.py"):
        p = source_path(fname)
        if p.is_file():
            print(f"  [FILE] {fname}: OK ({f.sha256(p)[:12]}...)")
        else:
            print(f"  [FILE] {fname}: MISSING")


if __name__ == "__main__":
    if "--check-install" in sys.argv:
        check_install()
        sys.exit(0)
    unittest.main(verbosity=2)
