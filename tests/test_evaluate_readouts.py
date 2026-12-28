#!/usr/bin/env python3
"""Test evaluate readouts."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import evaluate_readouts as stage
import test_a_budget as budget
import test_neural_pipeline as fixture
import test_train_component_hierarchy as campaign

n, frozen_encoder = stage.n, stage.frozen_encoder


def grid(types, length):
    entities = len(types)
    raw = torch.zeros(1, length, entities, n.CHANNELS, n.FLAGS)
    raw[..., 5] = raw[..., 7] = 1.
    return dict(entity_type=torch.tensor([types]), entity_exists=torch.ones(1, entities, dtype=torch.bool),
                x=raw.flatten(-2), time_exists=torch.ones(1, length, dtype=torch.bool))


class CorrectionTests(unittest.TestCase):
    def test_c_boundary_ties_are_not_broken_by_cell_index(self):
        scores = torch.tensor([4., 4., 2., 1.], dtype=torch.float64)
        p, gap = stage.boundary_membership(scores, 1)
        torch.testing.assert_close(p, torch.tensor([.5, .5, 0., 0.], dtype=p.dtype))
        self.assertEqual(gap, 0.)
        p2, gap = stage.boundary_membership(scores[[3, 1, 2, 0]], 2)
        torch.testing.assert_close(p2, torch.tensor([0., 1., 0., 1.], dtype=p2.dtype))
        self.assertEqual(gap, 2.)
        self.assertIsNone(stage.boundary_membership(scores, len(scores))[1])

    def test_partial_patches_query_mask_and_motor_identity(self):
        inputs = grid([n.MOTOR, n.MOTOR, n.PACK], 13)
        head = stage.FieldCorrection(1)
        with torch.no_grad():
            head.weight[n.FIELD_ID["motor_torque"]] = 1.
        latent = torch.tensor([[[[2.], [2.], [0.]], [[4.], [3.], [0.]], [[5.], [1.], [0.]]]])
        prediction = head(latent, inputs, "B", "change")
        expected = torch.tanh(torch.tanh(torch.tensor([5. - 26./7., 1. - 20./7.])))
        torch.testing.assert_close(prediction[0, :2, 1], expected)
        perm = [1, 0, 2]
        swapped = dict(inputs, x=inputs["x"][:, :, perm], entity_type=inputs["entity_type"][:, perm],
                       entity_exists=inputs["entity_exists"][:, perm])
        torch.testing.assert_close(head(latent[:, :, perm], swapped, "B", "change"), prediction[:, perm])
        inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))[:, 2, 0, 1, 5] = 0
        a = head(latent, inputs, "A", "change")
        self.assertEqual(a[0, 2, 0, 1].item(), 0.)
        changed = latent.clone()
        changed[:, 2] += 20
        torch.testing.assert_close(head(changed, inputs, "A", "change")[:, :7], a[:, :7])
        self.assertTrue((a[:, :1] == 0).all())
        short = grid([n.MOTOR, n.MOTOR, n.PACK], 2)
        self.assertTrue((head(latent[:, :1], short, "B", "change") == 0).all())
        inputs["time_exists"][:, :7] = False
        self.assertTrue((head(latent, inputs, "B", "change") == 0).all())
        inputs["entity_exists"][:, 1] = False
        self.assertTrue((head(latent, inputs, "B", "state")[:, 1] == 0).all())

    def test_positive_control_same_final_state_opposite_histories(self):
        one = grid([n.MOTOR], 12)
        inputs = {key: value.expand(2, *value.shape[1:]) for key, value in one.items()}
        latent = torch.tensor([[[[-1.]], [[0.]]], [[[1.]], [[0.]]]])
        truth = torch.tensor([.4, -.4])
        errors = {}
        for arm in stage.ARMS:
            head = stage.FieldCorrection(1)
            opt = torch.optim.SGD(head.parameters(), lr=.15)
            for _ in range(30):
                error = (head(latent, inputs, "B", arm)[:, 0, 1] - truth).square().mean()
                opt.zero_grad()
                error.backward()
                opt.step()
            errors[arm] = float(error.detach())
        self.assertAlmostEqual(errors["state"], .16, places=6)
        self.assertLess(errors["change"], .001)


def quietly(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(campaign.ComponentHierarchyCampaignTests.doClassCleanups)
        campaign.ComponentHierarchyCampaignTests.setUpClass()
        cls.root = campaign.ComponentHierarchyCampaignTests.root
        quietly(budget.run, SimpleNamespace(hierarchy_dir=cls.root/"hierarchy", output_dir=cls.root/"long",
                                            pretrain_steps=4, device="cpu", resume=True))
        quietly(frozen_encoder.m.run, SimpleNamespace(parent_dir=cls.root/"long", output_dir=cls.root/"A",
                                           device="cpu", resume=True, audit_only=False))
        quietly(frozen_encoder.bc.run, SimpleNamespace(parent_dir=cls.root/"A", output_dir=cls.root/"BC", resume=True))
        quietly(frozen_encoder.run, frozen_encoder.parser().parse_args(["--parent-dir", str(cls.root/"BC"), "--output-dir",
                                                 str(cls.root/"frozen_encoder"), "--steps", "3", "--hidden", "16", "--resume"]))
        cls.before = {p: stage.f.sha256(p) for p in cls.root.rglob("*") if p.is_file()}
        original = stage.control.d.Archives.verify
        def guard(archives, episode):
            if episode["vehicle_id"] == "1 (3)":
                raise AssertionError("Target episode was accessed")
            return original(archives, episode)
        with patch.object(stage.control.d.Archives, "verify", guard):
            cls.report = quietly(stage.run, cls.args("fit"))

    @classmethod
    def args(cls, name):
        return stage.parser().parse_args([
            "--frozen-encoder-dir", str(cls.root/"frozen_encoder"), "--output-dir", str(cls.root/name),
            "--scaler-file", str(cls.root/"scaler/source_scaler.json"),
            "--input-validation-file", str(cls.root/"validation/input_validation.json"),
            "--steps", "3", "--checkpoint-every", "1", "--resume"])

    def test_frozen_abc_and_comparisons(self):
        self.assertEqual(self.report["new_encoder_updates"], 0)
        self.assertEqual(self.report["new_C_head_updates"], 0)
        self.assertEqual(self.report["head_updates_per_task_per_arm"], 3)
        self.assertEqual(self.report["config"]["pilot"]["source_vehicles"], ["1 (1)"])
        self.assertEqual(self.report["config"]["pilot"]["validation_vehicles"], ["1 (2)"])
        comparisons = {(row["task"], row["comparison"], row["metric"]): row for row in self.report["comparisons"]}
        self.assertEqual(len(comparisons), 12)
        for metric in ("ndcg", "recall"):
            self.assertEqual(comparisons["C", "frozen_C_vs_frozen_encoder", metric]["benefit"], 0.)
        for task, extra in (("A", "change_vs_preprocessing"), ("B", "change_vs_history")):
            for label in ("change_vs_frozen_encoder", "state_vs_frozen_encoder", "change_vs_state", extra):
                row = comparisons[task, label, "normalized_mae"]
                self.assertAlmostEqual(row["benefit"], row["right_macro"] - row["left_macro"])
        for path, sha in self.before.items():
            self.assertEqual(stage.f.sha256(path), sha, str(path))
        coverage = stage.r.read_csv(self.root/"fit/fit/source_coverage.csv")
        settings = self.report["config"]["settings"]
        for task in stage.TASKS:
            selected = [row for row in coverage if row["task"] == task]
            self.assertEqual(sum(int(row["presentations_per_arm"]) for row in selected),
                             settings["steps"] * settings["batch_size"] * settings["accumulation"])
            self.assertTrue(all(0 < int(row["unique_windows_presented"]) <= int(row["source_window_pool"])
                                for row in selected))
        boundary = stage.r.read_csv(self.root/"fit/C_source_boundary.csv")
        self.assertTrue(0 < len(boundary) <= 4)
        self.assertEqual({row["vehicle_id"] for row in boundary}, {"1 (1)"})
        old = frozen_encoder.load_bundle(self.root/"frozen_encoder")
        for arm in stage.ARMS:
            bundle = stage.load_bundle(self.root/"fit", arm=arm)
            self.assertTrue(all(m.encoder is bundle["C"].encoder for m in bundle.values()))
            self.assertEqual(frozen_encoder.tensor_digest(bundle["C"].state_dict()), frozen_encoder.tensor_digest(old["C"].state_dict()))
            for task in stage.TASKS:
                self.assertEqual(frozen_encoder.tensor_digest(bundle[task].original.state_dict()), frozen_encoder.tensor_digest(old[task].state_dict()))
                self.assertFalse(any(p.requires_grad for p in bundle[task].parameters()))
                self.assertGreater(bundle[task].correction.weight.abs().max().item(), 0.)

    def test_hidden_values_and_future_do_not_change_outputs(self):
        bundle = stage.load_bundle(self.root/"fit")
        ep = fixture.motor_episode(cells=20)
        row, settings = fixture.window(ep)
        future = ep["raw_time_ns"] > int(row["input_end_ns"])
        changed = {k: v.copy() for k, v in ep.items()}
        changed["motor_values"][future] += 50
        for task in stage.TASKS:
            phase = stage.control.d.TASK_PHASE[task]
            outputs = []
            for source in (ep, changed):
                ex = n.make_example(source, row, fixture.fixtures.scaler(), settings, phase)
                inputs, targets = n.collate_examples([ex])
                history = torch.zeros_like(targets["b"])
                if task == "B":
                    history[0] = torch.from_numpy(stage.bc.hybrid.br.protocol_base(source, row, fixture.fixtures.scaler())[0])
                with torch.no_grad():
                    outputs.append(bundle[task](inputs, history)[task.lower()])
                    raw = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
                    raw[..., 0].masked_fill_(~raw[..., 1].bool(), 98765.)
                    torch.testing.assert_close(bundle[task](inputs, history)[task.lower()], outputs[-1], atol=0, rtol=0)
            torch.testing.assert_close(*outputs, atol=0, rtol=0)

    def test_training_resume_and_completed_reuse(self):
        args = self.args("interrupted")
        atomic = stage.f.atomic_json
        def interrupt(path, value):
            atomic(path, value)
            if Path(path).name == "state.json" and value.get("step") == 1:
                raise KeyboardInterrupt()
        with patch.object(stage.f, "atomic_json", interrupt), self.assertRaises(KeyboardInterrupt):
            quietly(stage.run, args)
        result = quietly(stage.run, args)
        self.assertEqual(result["comparisons"], self.report["comparisons"])
        for arm in stage.ARMS:
            a, b = stage.load_bundle(args.output_dir, arm=arm), stage.load_bundle(self.root/"fit", arm=arm)
            for task in stage.TASKS:
                torch.testing.assert_close(a[task].correction.weight, b[task].correction.weight, atol=0, rtol=0)
        with patch.object(torch.optim, "AdamW", side_effect=AssertionError("Unexpected training")):
            self.assertEqual(quietly(stage.run, args), result)

    def test_reject_changed_inputs_or_output_overlap(self):
        args = self.args("fit")
        args.steps += 1
        with self.assertRaises(ValueError):
            quietly(stage.run, args)
        args = self.args("frozen_encoder")
        with self.assertRaises(ValueError):
            quietly(stage.run, args)
        args = self.args("wrong_parent")
        args.frozen_encoder_dir = self.root/"BC"
        with self.assertRaises((FileNotFoundError, ValueError)):
            quietly(stage.run, args)
        self.assertFalse(args.output_dir.exists())

    def test_modified_fitted_checkpoint_is_rejected(self):
        checkpoint = self.root/"fit/fit"/self.report["checkpoint"]["checkpoint"]
        contents = checkpoint.read_bytes()
        try:
            checkpoint.write_bytes(contents + b"changed")
            with self.assertRaises(ValueError):
                stage.load_bundle(self.root/"fit")
            with self.assertRaises(ValueError):
                quietly(stage.run, self.args("fit"))
        finally:
            checkpoint.write_bytes(contents)


if __name__ == "__main__":
    unittest.main(verbosity=2)
