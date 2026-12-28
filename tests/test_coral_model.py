#!/usr/bin/env python3
"""Test coral model."""
import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import physics_features as physics_net
import coral_model as coral_net
import neural_pipeline as n
import preprocess as f
import test_physics_features as physics_fixture
import train_physics_controls as physics_training
import train_coral as coral_stage


class TestCoral(unittest.TestCase):
    def test_01_b_view_causality_and_anchors(self):
        first_example = physics_fixture.make_physical_example(task="A", cells=6, motors=2, seed=1)
        ex2 = physics_fixture.make_physical_example(task="A", cells=6, motors=2, seed=1)
        # Perturb future steps t=8..12 strictly after query pos=7
        raw2 = ex2["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS)).clone()
        raw2[8:, :, :, 0] += 75.0
        ex2["inputs"]["x"] = raw2.flatten(-2)

        in1, _, _ = physics_training.frozen_encoder.st.collate([first_example])
        in2, _, _ = physics_training.frozen_encoder.st.collate([ex2])
        centers, scales, _ = coral_net.scaler_buffers(None)
        pos = torch.tensor([7], dtype=torch.long)

        _, _, _, a_p1 = physics_net.compute_causal_physics(in1, pos, centers, scales)
        _, _, _, a_p2 = physics_net.compute_causal_physics(in2, pos, centers, scales)
        b_anc1, b_reg1, b_amp1 = coral_net.compute_causal_b_view(in1, pos, centers, scales, a_p1)
        b_anc2, b_reg2, b_amp2 = coral_net.compute_causal_b_view(in2, pos, centers, scales, a_p2)

        self.assertTrue(torch.isfinite(b_anc1).all() and torch.isfinite(b_reg1).all() and torch.isfinite(b_amp1).all())
        self.assertEqual(float((b_anc1 - b_anc2).abs().max()), 0.0, "Future t>7 leaked into b_anchors!")
        self.assertEqual(float((b_reg1 - b_reg2).abs().max()), 0.0, "Future t>7 leaked into b_regime!")
        self.assertEqual(float((b_amp1 - b_amp2).abs().max()), 0.0, "Future t>7 leaked into b_amp_scale!")

        # Check temp_max anchor 1 (last) vs anchor 0 (hist_mean) on a warming battery trajectory
        ex_warm = physics_fixture.make_physical_example(task="B", cells=4, motors=1, seed=2)
        rw = ex_warm["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS)).clone()
        T = rw.shape[0]
        pack_i = 5
        # Make temp_max ramp steadily from 0.0 to 1.2 normalized
        ramp = torch.linspace(0.0, 1.2, T)
        rw[:, pack_i, 3, 0] = ramp
        rw[:, pack_i, 3, 1] = 1.0
        rw[:, pack_i, 3, 2] = 1.0
        rw[:, pack_i, 3, 7] = 1.0
        ex_warm["inputs"]["x"] = rw.flatten(-2)
        in_w, _, _ = physics_training.frozen_encoder.st.collate([ex_warm])
        pos_end = torch.tensor([T - 1], dtype=torch.long)
        _, _, _, a_pw = physics_net.compute_causal_physics(in_w, pos_end, centers, scales)
        b_anc_w, _, _ = coral_net.compute_causal_b_view(in_w, pos_end, centers, scales, a_pw)
        temp_anc = b_anc_w[0, 0, pack_i, 3]
        # anc_0=hm (~0.6), anc_1=last (1.2), anc_5=thermal_extrap (> 1.2)
        self.assertAlmostEqual(float(temp_anc[0]), 0.6, places=4)
        self.assertAlmostEqual(float(temp_anc[1]), 1.2, places=4)
        self.assertGreater(float(temp_anc[5]), float(temp_anc[1]))

    def test_02_regime_descriptors_charging_and_stop_streak(self):
        ex = physics_fixture.make_physical_example(task="B", cells=4, motors=1, seed=3, stopped_cutoff=True)
        rw = ex["inputs"]["x"].unflatten(-1, (n.CHANNELS, n.FLAGS)).clone()
        T = rw.shape[0]
        centers, scales, _ = coral_net.scaler_buffers(None)
        pack_i = 5
        veh_i = 7
        # Make last 4 timestamps stopped & fast charging (-40 A)
        normalized_zero_speed = (0.0 - float(centers[coral_net.SPEED_ID])) / float(scales[coral_net.SPEED_ID])
        norm_I_chg = (-40.0 - float(centers[coral_net.PACK_CURRENT_ID])) / float(scales[coral_net.PACK_CURRENT_ID])
        rw[-4:, veh_i, 0, 0] = normalized_zero_speed
        rw[-4:, pack_i, 1, 0] = norm_I_chg
        ex["inputs"]["x"] = rw.flatten(-2)
        ex["inputs"]["category_codes"][-4:, 1] = 2  # GB/T parked-charging code
        ex["inputs"]["category_flags"][-4:, 1, 0] = 1.0

        inp, _, _ = physics_training.frozen_encoder.st.collate([ex])
        pos = torch.tensor([T - 1], dtype=torch.long)
        _, _, _, ap = physics_net.compute_causal_physics(inp, pos, centers, scales)
        _, b_reg, _ = coral_net.compute_causal_b_view(inp, pos, centers, scales, ap)
        feat = b_reg[0, 0, pack_i, 1]
        self.assertEqual(float(feat[0]), 1.0, "is_charging_now should be 1.0")
        self.assertGreater(float(feat[1]), 0.2, "charging_frac_300 should be > 0")
        self.assertGreater(float(feat[2]), 0.0, "stop_streak_norm should be > 0")
        self.assertGreater(float(feat[7]), 0.0, "joule_heat_norm should be > 0")

    def test_03_permutation_equivariance(self):
        ex = physics_fixture.make_physical_example(task="B", cells=6, motors=2, seed=5)
        inp, _, _ = physics_training.frozen_encoder.st.collate([ex])
        # Permute cells (0..5 reversed) and motors (8,9 swapped)
        perm = torch.tensor([5, 4, 3, 2, 1, 0, 6, 7, 9, 8, 10], dtype=torch.long)
        inp_p = dict(inp)
        inp_p["x"] = inp["x"][:, :, perm]
        inp_p["entity_type"] = inp["entity_type"][:, perm]
        inp_p["entity_exists"] = inp["entity_exists"][:, perm]

        parent = physics_fixture.make_synthetic_decay_gating(seed=41)
        torch.manual_seed(17)
        add = coral_net.CoralAdapters()
        with torch.no_grad():
            for p in add.heads["B"].parameters():
                p.normal_(std=0.03)
        bundle = coral_net.make_bundle(parent, add)
        with torch.no_grad():
            out1 = bundle["B"](inp)["b"][:, perm]
            out2 = bundle["B"](inp_p)["b"]
        self.assertLess(float((out1 - out2).abs().max()), 1e-5, "coral Task B not permutation-equivariant!")

    def test_04_step0_equivalence_and_param_budget(self):
        parent = physics_fixture.make_synthetic_decay_gating(seed=41)
        torch.manual_seed(17)
        add = coral_net.CoralAdapters()
        bundle = coral_net.make_bundle(parent, add)

        # Verify HeadC has strictly 0 parameters
        self.assertEqual(sum(p.numel() for p in add.heads["C"].parameters()), 0)
        total_params = sum(p.numel() for p in add.parameters())
        enc_params = sum(p.numel() for p in add.branch.parameters())
        head_params = sum(p.numel() for p in add.heads.parameters())
        print(f"  [INFO] coral_forecast params: total={total_params} (enc={enc_params}, heads={head_params})", flush=True)
        self.assertLess(total_params, 40000, "coral should remain ultra-lightweight (<40K params)")

        for task in ("A", "B", "C"):
            ex = physics_fixture.make_physical_example(task=task, cells=6, motors=2, seed=7)
            inp, _, _ = physics_training.frozen_encoder.st.collate([ex])
            base = coral_net.gpu_protocol_base(inp, add.field_available)[0] if task == "B" else None
            with torch.no_grad():
                exp = parent[task](inp, base) if task == "B" else parent[task](inp)
                act = bundle[task](inp, base=base) if task == "B" else bundle[task](inp)
            for k in exp:
                if act[k].dtype == torch.bool:
                    self.assertTrue(torch.equal(act[k], exp[k]))
                else:
                    self.assertEqual(float((act[k] - exp[k]).abs().max()), 0.0, f"Step-0 drift on {task}/{k}")

    def test_05_training_gradients_frozen_c_and_bc_reuse(self):
        parent = physics_fixture.make_synthetic_decay_gating(seed=41)
        torch.manual_seed(17)
        add = coral_net.CoralAdapters()
        bundle = coral_net.make_bundle(parent, add)
        opt = torch.optim.AdamW([p for p in add.parameters() if p.requires_grad], lr=1e-2)

        ex_a = physics_fixture.make_physical_example(task="A", cells=6, motors=2, seed=11)
        ex_b = physics_fixture.make_physical_example(task="B", cells=6, motors=2, seed=12)
        ex_c = physics_fixture.make_physical_example(task="C", cells=6, motors=2, seed=13)
        in_a, tgt_a, _ = physics_training.frozen_encoder.st.collate([ex_a])
        in_b, tgt_b, _ = physics_training.frozen_encoder.st.collate([ex_b])
        in_c, _, _ = physics_training.frozen_encoder.st.collate([ex_c])

        with torch.no_grad():
            c_before = parent["C"](in_c)["c"].clone()
            b_before = parent["B"](in_b, coral_net.gpu_protocol_base(in_b, add.field_available)[0])["b"].clone()

        for _ in range(3):
            opt.zero_grad()
            out_a = bundle["A"](in_a)
            loss_a = physics_training.vectorized_field_mae(out_a["a"], tgt_a["a"], tgt_a["a_mask"], tgt_a["field_index"], "A")
            out_b = bundle["B"](in_b)
            loss_b = physics_training.vectorized_field_mae(out_b["b"], tgt_b["b"], tgt_b["b_mask"], tgt_b["field_index"], "B")
            loss = (loss_a + 1.5 * loss_b) / 2.5
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            opt.step()

        with torch.no_grad():
            c_after = bundle["C"](in_c)["c"]
            b_after = bundle["B"](in_b)["b"]

            self.assertEqual(float((c_after - c_before).abs().max()), 0.0, "Frozen Task C drifted!")
            # Task B must genuinely move (including slow temp_max!)
            self.assertGreater(float((b_after - b_before).abs().max()), 1e-4, "Task B did not update!")
            # Exact B/C shared encoder reuse check
            reuse = coral_net.verify_bc_reuse(bundle, in_b)
            self.assertTrue(reuse["exact_zero_drift"])
            self.assertEqual(reuse["b_max_diff"], 0.0)
            self.assertEqual(reuse["c_max_diff"], 0.0)

    def test_06_export_checkpoint_integrity(self):
        parent = physics_fixture.make_synthetic_decay_gating(seed=41)
        add = coral_net.CoralAdapters()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = dict(seed17_dir="dummy", decay_gating_exports={}, adaptation_seed=17)
            exp = coral_stage.export_coral(add, out, cfg, "tok123")
            self.assertGreater(exp["new_weights_kb"], 50.0)
            self.assertLess(exp["new_weights_kb"], 200.0)
            self.assertTrue((out / coral_stage.ARM / "coral_model.pt").is_file())
            self.assertTrue((out / coral_stage.ARM / "heads_coral.pt").is_file())
            self.assertTrue((out / coral_stage.ARM / "scaler_buffers.pt").is_file())


def check_install():
    for mod in (coral_net, coral_stage):
        path = Path(mod.__file__).resolve()
        print(f"{path.name}: {f.sha256(path)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check-install", action="store_true")
    args, rest = cli.parse_known_args()
    if args.check_install:
        check_install()
        sys.exit(0)
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
