#!/usr/bin/env python3
"""Test support encoder."""
import sys
sys.dont_write_bytecode = True

import copy
import unittest
from unittest.mock import patch

import torch

import support_encoder as enc
import shared_tasks as st
import neural_pipeline as n
import test_neural_pipeline as fixture


class SharedEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.settings = dict(seed=17, width=64, layers=1, heads=4, tau_seconds=30., prior_strength=.8)
        self.ep = fixture.motor_episode(cells=4, motors=2)
        self.row, self.window_settings = fixture.window(self.ep)
        self.scaler = fixture.fixtures.scaler()

    def inputs(self, phase="B", ep=None):
        ep = self.ep if ep is None else ep
        row, settings = fixture.window(ep)
        return n.collate_examples([n.make_example(ep, row, self.scaler, settings, phase)])[0]

    def model(self, variant="support_fusion"):
        return enc.new_model(variant, self.settings, "cpu").eval()

    @staticmethod
    def payload(model):
        return dict(architecture=model.variant, width=model.width, layers=len(model.temporal), heads=model.heads,
                    encoder_state=st.encoder_state(model), encoder_digest=st.encoder_digest(model))

    def test_matched_initial_tensors_capacity_and_real_D64(self):
        left, right = self.model(), self.model("support_permuted")
        self.assertEqual(left.width, 64)
        self.assertEqual(set(left.state_dict()), set(right.state_dict()))
        self.assertEqual(sum(p.numel() for p in left.parameters()), sum(p.numel() for p in right.parameters()))
        for key, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[key], atol=0, rtol=0)
        for width in (0, 16, 32):
            with self.assertRaises(ValueError):
                enc.SupportEncoder("support_fusion", width=width)
        with self.assertRaises(ValueError):
            enc.new_model("support_fusion", dict(seed=17, width=64, layers=1, heads=4), "cpu")

    def test_outputs_all_tasks_gradients_and_no_input_mutation(self):
        for variant in enc.VARIANTS:
            model, inputs = self.model(variant), self.inputs()
            saved = {k: v.clone() for k, v in inputs.items()}
            out = model(inputs)
            B, T, E = inputs["x"].shape[:3]
            self.assertEqual(out["encoded"].shape, (B, (T + 5) // 6, E, 64))
            self.assertEqual(out["a"].shape, (B, T, E, 7))
            self.assertEqual(out["b"].shape, (B, E, 7))
            self.assertEqual(out["c"].shape, (B, E))
            self.assertTrue(all(bool(torch.isfinite(v).all()) for v in out.values()))
            sum(v.square().mean() for v in out.values()).backward()
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.temporal.parameters()))
            if variant != "relation_bias":
                self.assertGreater(float(model.spatial.directions.grad.abs().sum()), 0.)
                self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.spatial.keys.parameters()))
                self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.spatial.contents.parameters()))
            for k in inputs:
                torch.testing.assert_close(inputs[k], saved[k], atol=0, rtol=0)

    def test_equivalent_small_solve_zero_support_and_orthogonal_component(self):
        torch.manual_seed(9)
        h = torch.randn(2, 4, 64, dtype=torch.float64)
        u = torch.nn.functional.normalize(torch.randn(13, 64, dtype=torch.float64), dim=-1)
        S, mu = torch.rand(2, 4, 13, dtype=torch.float64), torch.randn(2, 4, 13, dtype=torch.float64)
        S[..., ::3] = 0
        small, dense = enc.fuse(h, S, mu, u, .7), enc.fuse(h, S, mu, u, .7, low_rank=False)
        torch.testing.assert_close(small, dense, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(enc.fuse(h, S * 0, mu, u, .7), h, atol=0, rtol=0)
        two = enc.fuse(torch.tensor([2., 5.], dtype=torch.float64), torch.tensor([100.]), torch.tensor([0.]), torch.tensor([[1., 0.]]), 1.)
        torch.testing.assert_close(two, torch.tensor([2. / 101, 5.], dtype=torch.float64), atol=1e-13, rtol=1e-13)

    def test_support_permutation_preserves_empty_groups_total_and_changes_allocation(self):
        support = torch.tensor([[0., 1., 3., 0., 7.], [0., 0., 2., 0., 0.], [1., 1., 1., 0., 0.]])
        priority = torch.tensor([2, 0, 4, 1, 3])
        changed = enc.permute_support(support, priority)
        self.assertTrue(torch.equal(changed > 0, support > 0))
        torch.testing.assert_close(changed.sum(-1), support.sum(-1), atol=0, rtol=0)
        self.assertFalse(torch.equal(changed[0], support[0]))
        self.assertTrue(torch.equal(changed[1:], support[1:]))

    def test_carry_support_uses_max_and_excludes_derived_artificial_unavailable(self):
        x = self.inputs()
        x = {k: (v[:, -6:].clone() if k in ("x", "category_codes", "category_flags", "elapsed_seconds", "time_exists") else v.clone()) for k, v in x.items()}
        raw = x["x"].reshape(1, 6, -1, 7, 9)
        raw.zero_(); x["category_flags"].zero_(); x["category_codes"].zero_()
        x["elapsed_seconds"] = torch.arange(-50., 1., 10.)[None]
        raw[0, :, 0, 0, 0] = 4.
        raw[0, :, 0, 0, 1] = 1; raw[0, :, 0, 0, 3] = 1; raw[0, :, 0, 0, 7] = 1
        raw[0, :, 0, 0, 4] = torch.arange(0., 51., 10.) / 300.
        obs = enc.observations(enc.sanitize(x), 0, 30.)
        expected = torch.exp(torch.tensor(-50. / 30, dtype=torch.float64))
        torch.testing.assert_close(obs[0]["q"][0, 0], expected, rtol=1e-7, atol=1e-8)
        self.assertEqual(obs[0]["features"].shape[-1], 60)
        self.assertEqual(obs[-1]["features"].shape[-1], 1590)
        for flag in (5, 6, 8):
            bad = {k: v.clone() for k, v in x.items()}
            bad["x"].reshape(1, 6, -1, 7, 9)[0, :, 0, 0, flag] = 1
            changed = enc.observations(enc.sanitize(bad), 0, 30.)
            self.assertEqual(float(changed[0]["q"].sum()), 0.)
        bad = {k: v.clone() for k, v in x.items()}
        bad["x"].reshape(1, 6, -1, 7, 9)[0, :, 0, 0, 4] = float("nan")
        self.assertEqual(float(enc.observations(enc.sanitize(bad), 0, 30.)[0]["q"].sum()), 0.)

    def test_invisible_values_categories_ages_and_padding_nan_do_not_leak(self):
        inputs = self.inputs("point30_remove")
        changed = {k: v.clone() for k, v in inputs.items()}
        raw = changed["x"].reshape(*changed["x"].shape[:3], 7, 9)
        hidden = ~raw[..., 1].bool() | ~raw[..., 7].bool()
        raw[..., 0][hidden] = float("nan"); raw[..., 4][hidden] = float("nan")
        invisible = ~changed["category_flags"][..., 0].bool()
        changed["category_codes"][invisible] = 99999
        changed["category_flags"][..., 3][invisible] = float("nan")
        for variant in enc.VARIANTS:
            model = self.model(variant)
            n.assert_outputs_equal(model(inputs), model(changed), "invisible NaN")
            padded = {k: v.clone() for k, v in inputs.items()}
            padded["entity_exists"][0, 0] = False
            reference = {k: v.clone() for k, v in padded.items()}
            reference["x"][:, :, 0] = 0
            padded["x"][:, :, 0] = float("nan")
            n.assert_outputs_equal(model(reference), model(padded), "nonexistent entity")
            self.assertEqual(float(model(padded)["encoded"][:, :, 0].detach().abs().sum()), 0.)
            missing_time = {k: v.clone() for k, v in inputs.items()}
            missing_time["time_exists"][:, 0] = False
            clean_time = {k: v.clone() for k, v in missing_time.items()}
            clean_time["x"][:, 0] = 0
            clean_time["category_flags"][:, 0] = 0
            clean_time["category_codes"][:, 0] = 0
            clean_time["elapsed_seconds"][:, 0] = 0
            missing_time["x"][:, 0] = float("nan")
            missing_time["category_flags"][:, 0] = float("nan")
            missing_time["category_codes"][:, 0] = 99999
            missing_time["elapsed_seconds"][:, 0] = float("nan")
            n.assert_outputs_equal(model(clean_time), model(missing_time), "nonexistent time")

    def test_same_type_entity_permutation_and_dynamic_motor_counts(self):
        inputs = self.inputs()
        order = torch.arange(inputs["x"].shape[2]); order[:4] = order[:4].flip(0)
        changed = {k: v.clone() for k, v in inputs.items()}
        changed["x"] = changed["x"][:, :, order]
        for k in ("entity_type", "entity_exists"):
            changed[k] = changed[k][:, order]
        for variant in enc.VARIANTS:
            model = self.model(variant)
            n.assert_outputs_equal(model(inputs), model(changed), "entity permutation", permutation=order)
            for cells, motors in ((0, 1), (2, 3), (30, 2)):
                dynamic = self.inputs(ep=fixture.motor_episode(cells=cells, motors=motors))
                self.assertTrue(bool(torch.isfinite(model(dynamic)["encoded"]).all()))

    def test_later_patch_cannot_change_earlier_patch_representation(self):
        inputs = self.inputs()
        changed = {k: v.clone() for k, v in inputs.items()}
        changed["x"][:, -6:, :, 0] += 100.
        for variant in enc.VARIANTS:
            model = self.model(variant)
            torch.testing.assert_close(model(inputs)["encoded"][:, :-1], model(changed)["encoded"][:, :-1], atol=0, rtol=0)

    def test_raw_future_and_hidden_counterfactuals_on_all_arms(self):
        for variant in enc.VARIANTS:
            result = n.check_neural_window(self.ep, self.row, self.scaler, self.window_settings, self.model(variant))
            self.assertTrue(result)
            self.assertTrue(all(result.values()))

    def test_direct_reference_self_bias_is_effective_and_trainable(self):
        model, inputs = self.model("relation_bias"), self.inputs()
        before = model(inputs)["encoded"]
        with torch.no_grad():
            model.relation_bias[:, 0] = 3.
        after = model(inputs)["encoded"]
        self.assertGreater(float((after - before).detach().abs().max()), 1e-5)
        after.square().sum().backward()
        self.assertIsNotNone(model.relation_bias.grad)
        self.assertGreater(float(model.relation_bias.grad.abs().sum()), 0.)

    def test_direction_projection_zero_norm_fallback_and_nonfinite_failure(self):
        model = self.model(); p = model.spatial.directions
        optimizer = enc.ProjectedAdamW(model.parameters(), lr=.1)
        p.grad = torch.randn_like(p); optimizer.step()
        model.validate_state(); before = p.detach().clone()
        def erase(unused, *args, **kwargs):
            p.zero_()
        with patch.object(torch.optim.AdamW, "step", new=erase):
            optimizer.step()
        torch.testing.assert_close(p, before, atol=0, rtol=0)
        def corrupt(unused, *args, **kwargs):
            p.fill_(float("nan"))
        with patch.object(torch.optim.AdamW, "step", new=corrupt):
            with self.assertRaisesRegex(ValueError, "Nonfinite direction"):
                optimizer.step()

    def test_projected_optimizer_state_replay_matches_uninterrupted(self):
        model = self.model(); p = model.spatial.directions
        optimizer = enc.ProjectedAdamW(model.parameters(), lr=.01)
        p.grad = torch.randn_like(p); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        saved, opt_state = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        restored = self.model(); restored.load_state_dict(saved)
        resumed = enc.ProjectedAdamW(restored.parameters(), lr=.01); resumed.load_state_dict(opt_state)
        grad = torch.randn_like(p); p.grad = grad.clone(); restored.spatial.directions.grad = grad.clone()
        optimizer.step(); resumed.step()
        torch.testing.assert_close(p, restored.spatial.directions, atol=0, rtol=0)

    def test_strict_pure_export_preserves_calibration_and_rejects_corruption(self):
        for variant in enc.VARIANTS:
            model, inputs = self.model(variant), self.inputs()
            payload = self.payload(model)
            self.assertTrue({"tau_seconds", "prior_strength", "permutation_seed"}.issubset(payload["encoder_state"]))
            restored = enc.load_encoder_payload(payload)
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))
            # Frozen MultiheadAttention may use a different inference kernel;
            # state/digest are exact, FP32 output equality allows roundoff.
            torch.testing.assert_close(model(inputs)["encoded"], restored(inputs)["encoded"], atol=3e-6, rtol=1e-4)
            torch.testing.assert_close(model(inputs)["system"], restored(inputs)["system"], atol=3e-6, rtol=1e-4)
            for alteration in ("head", "dtype", "digest", "nonfinite"):
                bad = copy.deepcopy(payload)
                if alteration == "head": bad["encoder_state"]["restore.bias"] = model.restore.bias.detach().clone()
                elif alteration == "dtype": bad["encoder_state"]["point.weight"] = bad["encoder_state"]["point.weight"].double()
                elif alteration == "digest": bad["encoder_digest"] = "wrong"
                else: bad["encoder_state"]["tau_seconds"].fill_(float("nan"))
                with self.assertRaises(ValueError): enc.load_encoder_payload(bad)
            head = st.FrozenTaskReadout(restored, "A")
            before = st.encoder_digest(restored)
            head(inputs)["a"].square().sum().backward()
            self.assertTrue(all(p.grad is None for p in restored.parameters()))
            self.assertEqual(before, st.encoder_digest(restored))

    def test_input_whitelist_and_solver_failures(self):
        with self.assertRaises(ValueError): self.model()(dict(self.inputs(), targets=torch.tensor(3)))
        h, s, m, u = torch.zeros(64), torch.ones(1), torch.zeros(1), torch.ones(1, 64)
        for strength, support in ((0., s), (1., -s), (float("nan"), s)):
            with self.assertRaises(ValueError): enc.fuse(h, support, m, u, strength)

    def test_same_patch_peer_can_read_changed_raw_field_directly(self):
        inputs = self.inputs()
        changed = {k: v.clone() for k, v in inputs.items()}
        changed["x"][:, -6:, 0, 0] += 50.
        for variant in enc.VARIANTS:
            model = self.model(variant)
            with torch.no_grad():
                delta = model(changed)["encoded"][:, -1, 1] - model(inputs)["encoded"][:, -1, 1]
            self.assertGreater(float(delta.abs().max()), 1e-6)

    def test_solve_gradients_match_finite_difference(self):
        torch.manual_seed(17)
        h = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        mean = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
        directions = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        support = torch.tensor([[1., .4], [0., .8]], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda hh, mm, uu: enc.fuse(hh, support, mm, uu, .6), (h, mean, directions)))


if __name__ == "__main__":
    unittest.main()
