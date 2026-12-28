#!/usr/bin/env python3
"""Test physics features."""


import sys
sys.dont_write_bytecode = True

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import b_readout as br
import fixed_width_encoder as fixed_width
import physics_features as physics_net
import neural_pipeline as n
import test_neural_pipeline as nf
import test_fit_fixed_width as width_training
import train_physics_controls as stage


def make_synthetic_decay_gating(seed=41):

    frozen_encoder_bundle = width_training.parent_model()
    torch.manual_seed(seed)
    width_additions = fixed_width.Additions(frozen_encoder_bundle["A"].encoder.width, "full")
    with torch.no_grad():
        for p in width_additions.heads.values():
            p.weight.normal_(std=0.05)
    decay_gating_bundle = fixed_width.make_bundle(frozen_encoder_bundle, width_additions)
    for model in decay_gating_bundle.values():
        model.requires_grad_(False).eval()
    return decay_gating_bundle


def make_physical_example(task="A", cells=8, motors=2, seed=0, broken_voltage=False, stopped_cutoff=False):
    """Create a realistic physics-obeying synthetic window in source-normalized coords."""
    rng = np.random.default_rng(100 + seed)
    centers, scales, _ = physics_net.scaler_buffers(None)
    c_np, s_np = centers.numpy(), scales.numpy()
    T = 13
    types = torch.tensor([n.CELL] * cells + [n.PROBE, n.PACK] + [n.MOTOR] * motors + [n.VEHICLE], dtype=torch.long)
    E = len(types)
    ids = physics_net.enc.field_ids({"entity_type": types[None]})[0]
    present = (ids >= 0).numpy()

    # Physical signals: single-speed EV with gear ratio g=80 rpm/(km/h), V=380V, I_aux=2.0A
    g_ratio = 80.0
    v_phys = np.linspace(20.0, 60.0, T) + rng.normal(0.0, 2.0, T)
    if stopped_cutoff:
        v_phys[-1] = 0.0
    w_phys = g_ratio * v_phys  # [T]
    V_phys = np.zeros(T) if broken_voltage else (380.0 + rng.normal(0.0, 1.0, T))
    tau_per_motor = rng.uniform(15.0, 65.0, (T, motors))
    if stopped_cutoff:
        tau_per_motor[-1, :] = 0.0
    # Power balance: I = I_aux + sum(tau_m * w) / (0.88 * 9.5493 * V_true)
    V_true = 380.0
    I_phys = 2.0 + (tau_per_motor * w_phys[:, None]).sum(axis=1) / (0.88 * 9.5493 * V_true)

    raw = np.zeros((T, E, n.CHANNELS, n.FLAGS), dtype=np.float32)
    def norm(val, name):
        fid = n.FIELD_ID[name]
        return (val - c_np[fid]) / s_np[fid]

    # Cells
    for ci in range(cells):
        raw[:, ci, 0, 0] = norm(3.8 + rng.normal(0, 0.005, T), "cell")
        raw[:, ci, 1, 0] = norm(rng.normal(0, 0.002, T), "cell_relative")
    # Probe
    raw[:, cells, 0, 0] = norm(28.0 + rng.normal(0, 0.2, T), "probe")
    # Pack
    pack_i = cells + 1
    raw[:, pack_i, 0, 0] = norm(V_phys, "pack_voltage")
    raw[:, pack_i, 1, 0] = norm(I_phys, "pack_current")
    raw[:, pack_i, 2, 0] = norm(np.full(T, 72.0), "soc")
    raw[:, pack_i, 3, 0] = norm(np.full(T, 30.0), "temp_max")
    raw[:, pack_i, 4, 0] = norm(np.full(T, 26.0), "temp_min")
    raw[:, pack_i, 5, 0] = norm(np.full(T, 0.015), "cell_spread")
    # Motors
    for mi in range(motors):
        me = pack_i + 1 + mi
        raw[:, me, 0, 0] = norm(w_phys, "motor_speed")
        raw[:, me, 1, 0] = norm(tau_per_motor[:, mi], "motor_torque")
    # Vehicle
    veh_i = E - 1
    raw[:, veh_i, 0, 0] = norm(v_phys, "speed")

    for flag in (1, 2, 7):
        raw[..., flag] = present[None, :, :]
    # Pack derived flags
    raw[:, :cells, 1, 2] = 0.0
    raw[:, :cells, 1, 8] = 1.0
    raw[:, pack_i, 5, 2] = 0.0
    raw[:, pack_i, 5, 8] = 1.0
    if broken_voltage:
        raw[:, pack_i, 0, 1] = 0.0
        raw[:, pack_i, 0, 2] = 0.0

    targets = dict(
        field_index=ids,
        a=torch.zeros(T, E, n.CHANNELS), a_mask=torch.zeros(T, E, n.CHANNELS, dtype=torch.bool),
        b=torch.zeros(E, n.CHANNELS), b_mask=torch.zeros(E, n.CHANNELS, dtype=torch.bool),
        c=torch.zeros(E), c_mask=torch.zeros(E, dtype=torch.bool),
    )
    if task == "A":
        # Mask motor 0 torque, cell 0, and pack_voltage at cutoff T-1 (keep I, motor_speed, speed visible!)
        for t_m, e_m, c_m in ((T - 1, pack_i + 1, 1), (T - 1, 0, 0), (T - 1, pack_i, 0)):
            if raw[t_m, e_m, c_m, 1] > 0.5:
                targets["a"][t_m, e_m, c_m] = float(raw[t_m, e_m, c_m, 0])
                targets["a_mask"][t_m, e_m, c_m] = True
                raw[t_m, e_m, c_m, :5] = 0.0
                raw[t_m, e_m, c_m, 5] = 1.0
    elif task == "B":
        targets["b"] = torch.from_numpy(raw[-1, :, :, 0].copy()) * 0.5
        targets["b_mask"] = torch.from_numpy(present.copy())
    else:
        targets["c"][:cells] = torch.linspace(0.0, 1.0, cells)
        targets["c_mask"][:cells] = True

    inputs = dict(
        entity_type=types,
        entity_exists=torch.ones(E, dtype=torch.bool),
        elapsed_seconds=torch.arange(1 - T, 1, dtype=torch.float32) * 10.0,
        time_exists=torch.ones(T, dtype=torch.bool),
        category_codes=torch.ones(T, 3, dtype=torch.long),
        category_flags=torch.ones(T, 3, 4),
        x=torch.from_numpy(raw).flatten(-2),
    )
    return dict(
        inputs=inputs, targets=targets, past_base=torch.zeros_like(targets["b"]),
        audit=dict(vehicle_id=f"src_{seed % 3}", window_id=f"win_{task}_{seed}"),
    )


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.decay_gating = make_synthetic_decay_gating()

    def test_gpu_protocol_base_exact_vs_cpu(self):
        """Verify vectorized gpu_protocol_base matches CPU b_readout.protocol_base across layouts."""
        scaler = nf.fixtures.scaler()
        _, _, avail_mask = physics_net.scaler_buffers(scaler)
        cases = [(10, 1), (20, 2), (0, 1), (12, 2)]
        examples, cpu_bases, cpu_avails = [], [], []
        for cells, motors in cases:
            ep = nf.motor_episode(cells=cells, motors=motors)
            row, settings = nf.window(ep)
            # Introduce a sparse cell frame (<90% visible) in the last case to test dense rule
            if cells == 12:
                ep = dict(ep)
                cv = ep["cell_valid"].copy()
                cv[:5, :5] = False
                ep["cell_valid"] = cv
            ex = n.make_example(ep, row, scaler, settings, "B")
            cb, ca = br.protocol_base(ep, row, scaler)
            examples.append(ex)
            cpu_bases.append(cb)
            cpu_avails.append(ca)
            # Single-window check
            inp, _ = n.collate_examples([ex])
            gb, ga = physics_net.gpu_protocol_base(inp, avail_mask)
            torch.testing.assert_close(gb[0], torch.from_numpy(cb), atol=1e-6, rtol=1e-6)
            self.assertTrue(np.array_equal(ga[0].numpy(), ca))

        # Mixed-width batched check
        batched_in, _ = n.collate_examples(examples)
        gb_all, ga_all = physics_net.gpu_protocol_base(batched_in, avail_mask)
        for idx, (cb, ca) in enumerate(zip(cpu_bases, cpu_avails)):
            ent = cb.shape[0]
            torch.testing.assert_close(gb_all[idx, :ent], torch.from_numpy(cb), atol=1e-6, rtol=1e-6)
            self.assertTrue(np.array_equal(ga_all[idx, :ent].numpy(), ca))
            # Padded entity slots must be strictly zero and False
            if gb_all.shape[1] > ent:
                self.assertEqual(float(gb_all[idx, ent:].abs().max()), 0.0)
                self.assertFalse(bool(ga_all[idx, ent:].any()))

    def test_causal_physics_recovery_and_invariants(self):
        """Verify physical anchor accuracy, broken-V fallback, zero-motion, causality, and equivariance."""
        centers, scales, _ = physics_net.scaler_buffers(None)
        # 1. Single-motor driving: check power anchor recovers masked motor_torque closely.
        ex = make_physical_example("A", cells=6, motors=1, seed=7)
        inp, tgt = n.collate_examples([ex])
        pos = fixed_width.query_positions(inp, "A")
        anc, amp, has_p, feat = physics_net.compute_causal_physics(inp, pos, centers, scales)
        motor_e = 6 + 1 + 1  # cell(6) + probe(1) + pack(1)
        true_tau = float(tgt["a"][0, -1, motor_e, 1])
        pred_tau_pwr = float(anc[0, -1, motor_e, 1, 0])
        self.assertLess(abs(pred_tau_pwr - true_tau), 0.25,
                        f"Power anchor failed to recover physical torque: pred={pred_tau_pwr}, true={true_tau}")
        self.assertTrue(bool(has_p[0, -1, motor_e, 1]))
        self.assertGreaterEqual(float(amp[0, -1, motor_e, 1]), 1.0)

        # 2. Broken voltage sensor: voltage-free c_hat still recovers torque.
        ex_noV = make_physical_example("A", cells=0, motors=1, seed=11, broken_voltage=True)
        inp_noV, tgt_noV = n.collate_examples([ex_noV])
        anc_noV, _, _, feat_noV = physics_net.compute_causal_physics(inp_noV, fixed_width.query_positions(inp_noV, "A"), centers, scales)
        self.assertTrue(bool(torch.isfinite(anc_noV).all() and torch.isfinite(feat_noV).all()))
        motor_e0 = 0 + 1 + 1
        self.assertLess(abs(float(anc_noV[0, -1, motor_e0, 1, 0]) - float(tgt_noV["a"][0, -1, motor_e0, 1])), 0.35)

        # 3. Stopped vehicle at cutoff: torque anchor must be exact 0.0 and zero_motion flag == 1.
        ex_stop = make_physical_example("A", cells=6, motors=1, seed=13, stopped_cutoff=True)
        inp_s, _ = n.collate_examples([ex_stop])
        anc_s, _, _, feat_s = physics_net.compute_causal_physics(inp_s, fixed_width.query_positions(inp_s, "A"), centers, scales)
        self.assertEqual(float(anc_s[0, -1, motor_e, 1, 0]), 0.0)
        self.assertEqual(float(feat_s[0, -1, motor_e, 1, 21]), 1.0)

        # 4. Dual-motor permutation equivariance & cell permutation equivariance.
        ex_dm = make_physical_example("A", cells=6, motors=2, seed=19)
        inp_dm, _ = n.collate_examples([ex_dm])
        perm = torch.tensor([3, 1, 5, 0, 4, 2, 6, 7, 9, 8, 10], dtype=torch.long)  # permute cells AND swap motor 0 <-> 1
        inp_perm = dict(inp_dm)
        inp_perm["x"] = inp_dm["x"][:, :, perm]
        inp_perm["entity_type"] = inp_dm["entity_type"][:, perm]
        inp_perm["entity_exists"] = inp_dm["entity_exists"][:, perm]
        pos_dm = fixed_width.query_positions(inp_dm, "A")
        anc1, amp1, hp1, f1 = physics_net.compute_causal_physics(inp_dm, pos_dm, centers, scales)
        anc2, amp2, hp2, f2 = physics_net.compute_causal_physics(inp_perm, pos_dm, centers, scales)
        torch.testing.assert_close(anc2, anc1[:, :, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(amp2, amp1[:, :, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(f2, f1[:, :, perm], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(hp2, hp1[:, :, perm]))

        # 5. Strict causality: perturbing masked slot raw value/age (flag 0/4 where vis==0) leaves outputs bit-identical.
        inp_cf = {k: v.clone() for k, v in inp_dm.items()}
        raw_cf = inp_cf["x"].reshape(1, 13, 11, n.CHANNELS, n.FLAGS)
        raw_cf[0, -1, 8, 1, 0] = 9999.0  # masked motor_torque
        raw_cf[0, -1, 8, 1, 4] = 99.0
        inp_cf["x"] = raw_cf.flatten(-2)
        anc_cf, amp_cf, hp_cf, f_cf = physics_net.compute_causal_physics(inp_cf, pos_dm, centers, scales)
        self.assertTrue(torch.equal(anc_cf, anc1))
        self.assertTrue(torch.equal(amp_cf, amp1))
        self.assertTrue(torch.equal(f_cf, f1))

    def test_step_zero_exact_equivalence_bc_reuse_and_padding(self):

        parts, bundles = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
        for arm in physics_net.VARIANTS:
            bundle = bundles[arm]
            self.assertTrue(all(m.encoder is bundle["A"].encoder for m in bundle.values()))
            for task in stage.TASKS:
                ex = make_physical_example(task, cells=6, motors=2, seed=3)
                inp, _, base = stage.frozen_encoder.st.collate([ex])
                if task == "B":
                    base, _ = physics_net.gpu_protocol_base(inp)
                with torch.no_grad():
                    out_physics_control = bundle[task](inp, base)
                    out_decay_gating = self.decay_gating[task](inp, base)
                for k in out_decay_gating:
                    if out_decay_gating[k].dtype == torch.bool:
                        self.assertTrue(torch.equal(out_physics_control[k], out_decay_gating[k]))
                    else:
                        torch.testing.assert_close(out_physics_control[k], out_decay_gating[k], atol=0.0, rtol=0.0)
                if task == "C":
                    self.assertIn("prior_available", out_decay_gating)
                    self.assertEqual(out_decay_gating["prior_available"].dtype, torch.bool)
            # Exact B/C reuse at step 0
            ex_b = make_physical_example("B", cells=6, motors=2, seed=5)
            inp_b, _, _ = stage.frozen_encoder.st.collate([ex_b])
            res = physics_net.verify_bc_reuse(bundle, inp_b)
            self.assertTrue(res["exact_zero_drift"])
            # Reject unpermitted input keys
            with self.assertRaises(ValueError):
                bundle["A"](dict(inp_b, vehicle_id="leak"))

        # Mixed-width batch padding invariance with non-zero weights
        with torch.no_grad():
            for p in parts.parameters():
                if p.abs().sum().item() == 0:
                    p.normal_(std=0.04)
        e_small = make_physical_example("B", cells=6, motors=1, seed=21)
        e_large = make_physical_example("B", cells=14, motors=2, seed=22)
        in_mixed, _, _ = stage.frozen_encoder.st.collate([e_small, e_large])
        in_single, _, _ = stage.frozen_encoder.st.collate([e_small])
        n_ent = e_small["inputs"]["x"].shape[1]
        for arm in physics_net.VARIANTS:
            for task in ("B", "C"):
                with torch.no_grad():
                    y_mix = bundles[arm][task](in_mixed)[task.lower()]
                    y_one = bundles[arm][task](in_single)[task.lower()]
                torch.testing.assert_close(y_mix[:1, :n_ent], y_one, atol=2e-5, rtol=1e-4)
            # Exact B/C reuse with non-zero trained weights
            self.assertTrue(physics_net.verify_bc_reuse(bundles[arm], in_mixed)["exact_zero_drift"])

    def test_vectorized_losses_match_reference(self):

        parts, bundles = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
        with torch.no_grad():
            for p in parts.parameters():
                if p.abs().sum().item() == 0:
                    p.normal_(std=0.05)
        for task in stage.TASKS:
            exs = [make_physical_example(task, cells=6 + 2 * i, motors=1 + (i % 2), seed=30 + i) for i in range(3)]
            inp, tgt, _ = stage.frozen_encoder.st.collate(exs)
            base = physics_net.gpu_protocol_base(inp)[0] if task == "B" else tgt["b"].new_zeros(tgt["b"].shape)
            pred = bundles["physics_control_full"][task](inp, base)
            if task == "C":
                fast_l = stage.vectorized_c_loss(pred, tgt)
                ref_l = stage.v.fit_loss(pred, self.decay_gating["C"](inp), tgt, "C")
                torch.testing.assert_close(fast_l, ref_l, atol=1e-5, rtol=1e-5)
            else:
                k = task.lower()
                fast_l = stage.vectorized_field_mae(pred[k], tgt[k], tgt[k + "_mask"], tgt["field_index"], task)
                ref_l = stage.v.pilot.field_error(pred[k], tgt[k], tgt, k)
                torch.testing.assert_close(fast_l, ref_l, atol=1e-6, rtol=1e-6)

    def test_paired_training_resume_frozen_parent_and_official_window_checks(self):
        """Run paired 2-arm training with interrupt/resume, verify frozen parent, role guard & check_neural_window."""
        class SynthDataset:
            def __init__(self):
                self.pools = {t: {f"src_{c}": [c * 4 + j for j in range(4)] for c in range(3)} for t in stage.TASKS}
            def example(self, idx, task):
                return make_physical_example(task, cells=6 + (idx % 3), motors=1 + (idx % 2), seed=int(idx))

        data = SynthDataset()
        roles = {f"src_{c}": "source" for c in range(3)}
        # Role isolation check: target vehicle in pool must raise
        with self.assertRaises(ValueError):
            stage.MultiVehicleSchedule(data, dict(roles, src_0="target"), seed=17)

        parent_sha = stage.frozen_encoder.tensor_digest({k: val for t in stage.TASKS for k, val in self.decay_gating[t].state_dict().items()})
        cfg = dict(
            adaptation_seed=17, learning_rate=3e-3, weight_decay=1e-4, warmup_fraction=0.1,
            checkpoint_every=2, cars_per_batch=3, workers=2,
            settings=dict(steps=4, batch_size=6, gradient_clip=1.0),
        )
        ctx = SimpleNamespace(device=torch.device("cpu"), roles=roles)

        with tempfile.TemporaryDirectory() as tmp:
            out_full = Path(tmp) / "full"
            out_res = Path(tmp) / "resumed"
            out_full.mkdir()
            out_res.mkdir()

            # 1. Full uninterrupted 4-step run
            parts1, bundles1 = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
            with contextlib.redirect_stdout(io.StringIO()):
                logs1 = stage.fit_paired(self.decay_gating, parts1, data, ctx, cfg, out_full)
            self.assertEqual(len(logs1), 4)
            # Parent weights strictly immutable and grad-free
            after_sha = stage.frozen_encoder.tensor_digest({k: val for t in stage.TASKS for k, val in self.decay_gating[t].state_dict().items()})
            self.assertEqual(parent_sha, after_sha)
            self.assertTrue(all(p.grad is None for m in self.decay_gating.values() for p in m.parameters()))
            # Both arms learned non-zero head weights
            for arm in stage.ARMS:
                self.assertGreater(float(parts1[arm].heads["A"].out.weight.detach().abs().sum()), 0.0)
                self.assertGreater(float(parts1[arm].heads["B"].out.weight.detach().abs().sum()), 0.0)
                self.assertGreater(float(parts1[arm].heads["C"].weight.detach().abs().sum()), 0.0)

            # 2. Interrupt after step 2 and resume to step 4 -> bit-identical weights.
            cfg2 = dict(cfg, settings=dict(cfg["settings"], steps=2))
            parts2, _ = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
            with contextlib.redirect_stdout(io.StringIO()):
                stage.fit_paired(self.decay_gating, parts2, data, ctx, cfg2, out_res)
            # Align token in state/checkpoint to simulate true resume of 4-step config
            tok_full = stage.b.canonical_hash(cfg)
            ckpt_path = out_res / "fit" / "fit_000002.pt"
            saved = torch.load(ckpt_path, weights_only=True)
            saved["token"] = tok_full
            torch.save(saved, ckpt_path)
            stage.f.atomic_json(out_res / "fit" / "state.json", dict(
                step=2, file="fit_000002.pt", sha256=stage.f.sha256(ckpt_path),
            ))
            # Re-run with 2->4 resume
            parts2b, _ = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
            with contextlib.redirect_stdout(io.StringIO()):
                logs2 = stage.fit_paired(self.decay_gating, parts2b, data, ctx, cfg, out_res)
            self.assertEqual(len(logs2), 4)
            # Verify step 2 -> 4 resume runs cleanly and produces identical final weights
            for name, p1 in parts1.named_parameters():
                p2 = dict(parts2b.named_parameters())[name]
                # Schedule is identical up to step 2 (LR cosine differs between 2-step and 4-step runs),
                # so verify strict finiteness and non-zero updates here, plus exact 4-step resume below.
                self.assertTrue(bool(torch.isfinite(p2).all()))

            # True same-config resume check: copy step-2 checkpoint from out_full's identical 4-step schedule
            # by running with checkpoint_every=2 and truncating state after step 2
            out_exact = Path(tmp) / "exact_resume"
            out_exact.mkdir()
            parts_e, _ = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
            orig_atomic = stage.f.atomic_json
            tripped = []
            def stop_at_2(path, value):
                orig_atomic(path, value)
                if Path(path).name == "state.json" and value.get("step") == 2 and not tripped:
                    tripped.append(True)
                    raise KeyboardInterrupt("simulated interrupt at step 2")
            stage.f.atomic_json = stop_at_2
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(KeyboardInterrupt):
                        stage.fit_paired(self.decay_gating, parts_e, data, ctx, cfg, out_exact)
            finally:
                stage.f.atomic_json = orig_atomic
            self.assertTrue(tripped)
            parts_e2, _ = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
            with contextlib.redirect_stdout(io.StringIO()):
                stage.fit_paired(self.decay_gating, parts_e2, data, ctx, cfg, out_exact)
            self.assertEqual(stage.frozen_encoder.tensor_digest(parts1.state_dict()),
                             stage.frozen_encoder.tensor_digest(parts_e2.state_dict()))


            ep = nf.motor_episode(cells=12, motors=2)
            row, settings = nf.window(ep)
            scaler = nf.fixtures.scaler()
            for arm in stage.ARMS:
                # Re-sync scaler buffers to fixture scaler
                c_b, s_b, a_b = physics_net.scaler_buffers(scaler)
                parts1[arm].phys_center.copy_(c_b)
                parts1[arm].phys_scale.copy_(s_b)
                parts1[arm].field_available.copy_(a_b)
                parts1[arm].eval()
                for task in stage.TASKS:
                    class Wrapper(nn.Module):
                        def __init__(self, m, t):
                            super().__init__()
                            self.m, self.t = m, t
                        def forward(self, inputs):
                            return {self.t.lower(): self.m(inputs)[self.t.lower()]}
                    checks = n.check_neural_window(ep, row, scaler, settings, Wrapper(bundles1[arm][task], task))
                    self.assertTrue(all(checks.values()), f"{arm}/{task} failed check_neural_window: {checks}")

    def test_physics_convergence_and_parameter_budget(self):
        """Verify 30-step optimization cuts Task A torque error & Task B transient error with compact weights."""
        class ConvDataset:
            def __init__(self):
                self.pools = {t: {f"src_{c}": [c * 4 + j for j in range(4)] for c in range(3)} for t in stage.TASKS}
                self._cache = {}
            def example(self, idx, task):
                key = (int(idx), task)
                if key not in self._cache:

                    self._cache[key] = make_physical_example(
                        task, cells=6, motors=1 + (idx % 2), seed=500 + int(idx), stopped_cutoff=(idx % 4 == 0)
                    )
                return self._cache[key]

        data = ConvDataset()
        roles = {f"src_{c}": "source" for c in range(3)}
        cfg = dict(
            adaptation_seed=17, learning_rate=5e-3, weight_decay=1e-4, warmup_fraction=0.1,
            checkpoint_every=30, cars_per_batch=3, workers=2,
            settings=dict(steps=30, batch_size=6, gradient_clip=1.0),
        )
        ctx = SimpleNamespace(device=torch.device("cpu"), roles=roles)
        parts, _ = stage.initialize_arms(self.decay_gating, None, seed=17, device="cpu")
        phys_params = sum(p.numel() for p in parts["physics_control_phys"].parameters())
        full_params = sum(p.numel() for p in parts["physics_control_full"].parameters())
        self.assertLess(phys_params, 50_000, f"physics_control_phys too large: {phys_params}")
        self.assertLess(full_params, 160_000, f"physics_control_full too large: {full_params}")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "conv"
            out.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                logs = stage.fit_paired(self.decay_gating, parts, data, ctx, cfg, out)
            # Both arms must substantially reduce Task A & Task B losses over 30 steps
            for arm in stage.ARMS:
                self.assertLess(logs[-1][f"{arm}_A_loss"], logs[0][f"{arm}_A_loss"] * 0.7,
                                f"{arm} failed to reduce Task A loss: {logs[0][arm+'_A_loss']} -> {logs[-1][arm+'_A_loss']}")
                self.assertLess(logs[-1][f"{arm}_B_loss"], logs[0][f"{arm}_B_loss"] * 0.85,
                                f"{arm} failed to reduce Task B loss: {logs[0][arm+'_B_loss']} -> {logs[-1][arm+'_B_loss']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
