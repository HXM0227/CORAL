#!/usr/bin/env python3
"""Test run structure controls."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_structure_controls as stage
import test_run_temporal_controls as fixture


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class StructureControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(fixture.ABCControlTests.doClassCleanups)
        original = stage.seeds.pretrain.run
        def two_steps(args):
            args.steps = 2
            return original(args)
        # All synthetic upstream heads and both original pretraining models use
        # the same two-step setting. This is never a real performance claim.
        with patch.object(stage.seeds.pretrain, "run", new=two_steps):
            fixture.ABCControlTests.setUpClass()
        cls.root = fixture.ABCControlTests.root
        cls.originals = {p: stage.f.sha256(p) for p in cls.root.rglob("*") if p.is_file()}
        cls.calls, cls.seen = [], set()
        ab, c = stage.seeds.hybrid.evaluate, stage.bounded_stage.previous.old_c.evaluate
        verify = stage.d.Archives.verify
        def ab_final(model, task, phase, *args):
            if model.encoder.neural.architecture != "flat" or phase != "final":
                raise AssertionError("Only new flat final evaluation")
            cls.calls.append((task, phase))
            return ab(model, task, phase, *args)
        def c_final(model, task, phase, *args):
            if model.encoder.neural.architecture != "flat" or phase != "final":
                raise AssertionError("Only new flat C final evaluation")
            cls.calls.append((task, phase))
            return c(model, task, phase, *args)
        def guard(archives, episode):
            cls.seen.add(episode["vehicle_id"])
            if episode["vehicle_id"] == "1 (3)":
                raise AssertionError("Target archive forbidden")
            return verify(archives, episode)
        with patch.object(stage.seeds.pretrain, "train_job", side_effect=AssertionError("No pretraining")), \
             patch.object(stage.bounded_stage, "calibrate", side_effect=AssertionError("No recalibration")), \
             patch.object(stage.seeds.hybrid, "evaluate", new=ab_final), \
             patch.object(stage.bounded_stage.previous.old_c, "evaluate", new=c_final), \
             patch.object(stage.d.Archives, "verify", new=guard):
            cls.report = quiet(stage.run, cls.args("structure_complete"))

    @classmethod
    def args(cls, name):
        return stage.parser().parse_args([
            "--data-dir", str(cls.root / "prepared"), "--scaler-file", str(cls.root / "scaler/source_scaler.json"),
            "--input-validation-file", str(cls.root / "validation/input_validation.json"), "--baseline-dir", str(cls.root / "baselines"),
            "--supervised-dir", str(cls.root / "supervised"), "--pretrain-dir", str(cls.root / "pretrain"),
            "--c-seed-controls-dir", str(cls.root / "complete"), "--temporal-control-dir", str(cls.root / "ABC_control"),
            "--ridge-shared-dir", str(cls.root / "hybrid"), "--seed-controls-dir", str(cls.root / "AB"),
            "--bounded-dir", str(cls.root / "bounded"), "--output-dir", str(cls.root / name), "--device", "cpu", "--resume",
            "--expected-pretrain-config", stage.b.canonical_hash(stage.b.read_json(cls.root / "pretrain/pretrain_config.json")),
            "--expected-flat-sha", stage.f.sha256(cls.root / "pretrain/flat/encoder.pt"),
            "--expected-temporal-config", stage.b.canonical_hash(stage.b.read_json(cls.root / "ABC_control/temporal_control_config.json"))])

    def test_only_six_flat_heads_originals_unchanged_and_no_target(self):
        self.assertEqual(self.report["new_flat_head_updates"], 12)
        for key in ("new_pretrain_updates", "new_H_updates", "new_S_updates"):
            self.assertEqual(self.report[key], 0)
        self.assertCountEqual(self.calls, [(t, "final") for t in ("A", "B", "C")]*2)
        self.assertNotIn("1 (3)", self.seen)
        self.assertEqual(len(self.report["jobs"]), 12)
        for path, digest in self.originals.items():
            self.assertEqual(stage.f.sha256(path), digest, str(path))
        budgets = stage.r.read_csv(self.root / "structure_complete/matched_source_budgets.csv")
        for task in ("A", "B", "C"):
            rows = [x for x in budgets if x["task"] == task]
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({x["source_sequence_budget_sha256"] for x in rows}), 1)

    def test_four_portable_ABC_bundles_have_exact_H_weights_and_flat_branches(self):
        out = self.root / "structure_complete"
        for backbone in ("H", "F"):
            for arm in ("P", "R"):
                bundle = stage.results.load_bundle(out, backbone, arm)
                self.assertTrue(all(m.encoder is bundle.encoder for m in bundle.readouts.values()))
                self.assertEqual(bundle.encoder.neural.architecture, {"H": "hierarchical", "F": "flat"}[backbone])
                if backbone == "H":
                    for task in ("A", "B", "C"):
                        self.assertEqual((out / backbone / arm / "heads" / task / "head.pt").read_bytes(),
                                         (self.root / "complete/seed_17" / arm / "heads" / task / "head.pt").read_bytes())
        usage = stage.r.read_csv(out / "source_dependence.csv")
        self.assertEqual(len(usage), 12)
        for arm in ("P", "R"):
            rows = [r for r in usage if r["arm"] == arm and r["task"] == "C" and r["phase"] == "final"]
            self.assertEqual(len(rows), 1)
            self.assertGreater(float(rows[0]["temporal_weight_norm"]), 0.)

    def test_comparisons_include_direct_interaction_and_correct_vehicle_units(self):
        out = self.root / "structure_complete"
        summary = stage.r.read_csv(out / "vehicle_interval_summary.csv")
        labels = {r["comparison"] for r in summary}
        self.assertIn("H_P_vs_F_P", labels)
        self.assertIn("H_R_vs_F_R", labels)
        self.assertIn("pretraining_increment_H_minus_F", labels)
        for row in summary:
            self.assertEqual(row["training_seed"], "17")
            self.assertEqual(row["vehicles_scored"], "1")
            self.assertEqual(row["bootstrap_replicates"], "20000")
        paired = stage.r.read_csv(out / "comparison_per_vehicle.csv")
        idx = {(r["comparison"], r["task"], r["scope"], r["vehicle_id"], r["metric"]): r for r in paired}
        for row in stage.r.read_csv(out / "pretraining_increment_per_vehicle.csv"):
            k = tuple(row[c] for c in ("task", "scope", "vehicle_id", "metric"))
            self.assertAlmostEqual(float(row["P_benefit"]), float(idx[("H_P_vs_H_R",)+k]["P_benefit"])-float(idx[("F_P_vs_F_R",)+k]["P_benefit"]), places=15)

    def test_completed_resume_has_no_optimizer_sampling_or_forward(self):
        with patch.object(torch.optim, "AdamW", side_effect=AssertionError("No optimizer")), \
             patch.object(stage.control.MatchedSourceData, "sample", side_effect=AssertionError("No source sampling")), \
             patch.object(stage.seeds.hybrid, "evaluate", side_effect=AssertionError("No AB forward")), \
             patch.object(stage.bounded_stage.previous.old_c, "evaluate", side_effect=AssertionError("No C forward")):
            repeated = quiet(stage.run, self.args("structure_complete"))
        self.assertEqual(repeated["files"], self.report["files"])

    def test_interrupted_training_resumes_to_identical_six_head_tensors(self):
        original = stage.f.atomic_json
        interrupted = []
        def stop(path, data):
            original(path, data)
            if Path(path).name == "state.json" and Path(path).parent.name == "statistics_neural_A" and data.get("completed_steps") == 1 and not interrupted:
                interrupted.append(str(path))
                raise KeyboardInterrupt()
        with patch.object(stage.f, "atomic_json", new=stop):
            with self.assertRaises(KeyboardInterrupt):
                quiet(stage.run, self.args("structure_interrupted"))
        self.assertTrue(interrupted)
        quiet(stage.run, self.args("structure_interrupted"))
        for arm in ("P", "R"):
            expected = stage.results.load_bundle(self.root / "structure_complete", "F", arm)
            actual = stage.results.load_bundle(self.root / "structure_interrupted", "F", arm)
            for task in ("A", "B", "C"):
                for k, value in expected.readouts[task].head.state_dict().items():
                    torch.testing.assert_close(value, actual.readouts[task].head.state_dict()[k], atol=0, rtol=0)

    def test_bad_identity_overlap_and_corrupt_completed_bundle_stop(self):
        args = self.args("wrong")
        args.expected_flat_sha = "0"*64
        with self.assertRaisesRegex(ValueError, "registered old flat"):
            quiet(stage.run, args)
        self.assertFalse((self.root / "wrong").exists())
        with self.assertRaisesRegex(ValueError, "overlaps"):
            quiet(stage.run, self.args("pretrain"))
        clone = self.root / "corrupt_structure"
        shutil.copytree(self.root / "structure_complete", clone)
        with (clone / "F/P/heads/C/head.pt").open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA"):
            stage.results.load_bundle(clone, "F", "P")

    def test_validation_interruption_reuses_committed_vehicle_records(self):
        original = stage.f.atomic_json
        interrupted = []
        def stop(path, data):
            original(path, data)
            if Path(path).parent.name == "final" and str(path).endswith(".state.json") and not interrupted:
                interrupted.append(str(path))
                raise KeyboardInterrupt()
        with patch.object(stage.f, "atomic_json", new=stop):
            with self.assertRaises(KeyboardInterrupt):
                quiet(stage.run, self.args("validation_interrupted"))
        record = Path(interrupted[0]).with_name(Path(interrupted[0]).name.replace(".state.json", ".json"))
        old_bytes = record.read_bytes()
        quiet(stage.run, self.args("validation_interrupted"))
        self.assertEqual(record.read_bytes(), old_bytes)
        for arm in ("P", "R"):
            expected = stage.results.load_bundle(self.root / "structure_complete", "F", arm)
            actual = stage.results.load_bundle(self.root / "validation_interrupted", "F", arm)
            for task in ("A", "B", "C"):
                for key, value in expected.readouts[task].head.state_dict().items():
                    torch.testing.assert_close(value, actual.readouts[task].head.state_dict()[key], atol=0, rtol=0)


class IntervalReportingTests(unittest.TestCase):
    def test_vehicle_interval_uses_paired_effects_and_interaction_has_own_direction(self):
        rows = [dict(comparison="H_P_vs_F_P", task="A", scope="shared_statistical", metric="normalized_mae",
                     P=.2, R=.3, P_minus_R=-.1, P_benefit=.1),
                dict(comparison="H_P_vs_F_P", task="A", scope="shared_statistical", metric="normalized_mae",
                     P=.5, R=.2, P_minus_R=.3, P_benefit=-.3)]
        value = stage.results.intervals(rows)[0]
        self.assertEqual(value["vehicles_scored"], 2)
        self.assertAlmostEqual(value["benefit"], -.1)
        self.assertAlmostEqual(value["vehicle_interval_lower"], -.3)
        self.assertAlmostEqual(value["vehicle_interval_upper"], .1)
        self.assertEqual(value["benefit_direction"], "right_minus_left")
        interaction = [dict(rows[0], comparison="pretraining_increment_H_minus_F", P=.1, R=.03, P_minus_R=.07, P_benefit=.07)]
        value = stage.results.intervals(interaction)[0]
        self.assertEqual(value["macro_scope"], "pretraining_benefit")
        self.assertEqual(value["benefit_direction"], "left_minus_right")
        self.assertAlmostEqual(value["benefit"], .07)


if __name__ == "__main__":
    unittest.main()
