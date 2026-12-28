#!/usr/bin/env python3
"""Test run pretrain budgets."""
import sys
sys.dont_write_bytecode = True
import contextlib
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import run_pretrain_budgets as stage
import test_run_temporal_controls as fixture
import test_run_structure_controls as arguments


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class BudgetTests(unittest.TestCase):
    @classmethod
    def args(cls, name, stop=4):
        arguments.StructureControlsTests.root = cls.root
        args = arguments.StructureControlsTests.args(name)
        args.pilot_vehicles, args.pilot_windows, args.stop_after = 1, 1, stop
        args.pilot_min_windows, args.pilot_min_blocks = 1, 1
        return args

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(fixture.ABCControlTests.doClassCleanups)
        original = stage.pretrain.run
        def small(args):
            args.steps = 2
            return original(args)
        with patch.object(stage.pretrain, "run", new=small):
            fixture.ABCControlTests.setUpClass()
        cls.root = fixture.ABCControlTests.root
        cls.originals = {p: stage.f.sha256(p) for p in cls.root.rglob("*") if p.is_file()}
        cls.seen = set()
        verify = stage.base.d.Archives.verify
        def guard(archives, episode):
            cls.seen.add(episode["vehicle_id"])
            if episode["vehicle_id"] == "1 (3)":
                raise AssertionError("Target archive forbidden")
            return verify(archives, episode)
        with patch.object(stage.base.d.Archives, "verify", new=guard):
            cls.first = quiet(stage.run, cls.args("budget"))
            train_job = stage.pretrain.train_job
            cls.appended_steps = []
            def track(*args):
                cls.appended_steps.append(args[5]["steps"])
                return train_job(*args)
            with patch.object(stage.pretrain, "train_job", new=track):
                cls.report = quiet(stage.run, cls.args("budget", 16))

    def test_budgets_and_old_artifacts_immutable(self):
        self.assertEqual(self.first["new_pretrain_updates"], 8)
        self.assertEqual(self.first["new_head_updates"], 6)
        self.assertEqual(self.report["new_pretrain_updates"], 40)
        self.assertEqual(self.report["new_head_updates"], 12)
        self.assertEqual(self.appended_steps, [32])
        self.assertNotIn("1 (3)", self.seen)
        for path, sha in self.originals.items():
            self.assertEqual(stage.f.sha256(path), sha, str(path))
        plan = stage.b.read_json(self.root / "budget/pilot_selection.json")
        for cars in plan["tasks"].values():
            self.assertEqual(len(cars), 1)
            self.assertTrue(all(len(rows) <= 1 for rows in cars.values()))
        archives = stage.rt.preflight(self.args("unused")).archives
        for entry in self.report["jobs"]:
            folder = Path(entry["root"]) / (entry["job"]["architecture"]+"_"+entry["job"]["task"])
            report = stage.transfer.verify_validation(folder, entry["job"]["evaluations"]["final"], archives)
            self.assertTrue(report["pilot_only"])
            self.assertFalse(report["strict_original_task_denominator_match"])

    def test_direct_differences_and_real_C_branch(self):
        out = self.root / "budget"
        paired = stage.r.read_csv(out / "comparison_per_vehicle.csv")
        index = {(r["factor"], r["task"], r["scope"], r["vehicle_id"], r["metric"]): float(r["P_benefit"]) for r in paired}
        for row in stage.r.read_csv(out / "budget_increment_per_vehicle.csv"):
            k = tuple(row[c] for c in ("task", "scope", "vehicle_id", "metric"))
            self.assertAlmostEqual(float(row["P_benefit"]), index[(row["factor"],)+k]-index[("1",)+k])
        usage = stage.r.read_csv(out / "source_dependence.csv")
        self.assertEqual(len(usage), 6)
        for row in usage:
            if row["task"] == "C":
                self.assertGreater(float(row["weight_norm"]), 0)
                self.assertGreater(float(row["maximum_latent_zero_output_change"]), 0)
        for label in ("P1", "R", "P4", "P16"):
            manifest = stage.b.read_json(out / label / "abc_manifest.json")
            self.assertTrue(manifest["ABC_same_encoder"])
            self.assertTrue(manifest["source_normalization_identical"])

    def test_completed_resume_no_training_or_evaluation(self):
        with patch.object(torch.optim, "AdamW", side_effect=AssertionError("No optimizer")), \
             patch.object(stage.validation, "evaluator", side_effect=AssertionError("No evaluation")):
            report = quiet(stage.run, self.args("budget", 16))
        self.assertEqual(report["files"], self.report["files"])

    def test_pretraining_interrupt_resumes_identical_weights(self):
        atomic = stage.f.atomic_json
        hit = []
        def interrupt(path, value):
            atomic(path, value)
            if Path(path).name == "state.json" and Path(path).parent.name == "hierarchical" and value.get("completed_steps") == 1 and not hit:
                hit.append(1)
                raise KeyboardInterrupt()
        with patch.object(stage.f, "atomic_json", new=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                quiet(stage.run, self.args("interrupted"))
        self.assertTrue(hit)
        quiet(stage.run, self.args("interrupted"))
        for relative in ("pretrain/hierarchical/encoder.pt", "statistics_neural_A/head_000002.pt", "bounded_pretrained_C/head_000002.pt"):
            a = torch.load(self.root / "budget/P4" / relative, map_location="cpu", weights_only=True)
            z = torch.load(self.root / "interrupted/P4" / relative, map_location="cpu", weights_only=True)
            key = "encoder_state" if "encoder_state" in a else "head"
            stage.base.reuse.equal_state(a[key], z[key], "Resumed tensors differ")

    def test_head_and_validation_interruption_reuse(self):
        atomic = stage.f.atomic_json
        for name, mode in (("head_interrupted", "head"), ("validation_interrupted", "validation")):
            hit = []
            def interrupt(path, value):
                atomic(path, value)
                path = Path(path)
                wanted = (path.name == "state.json" and path.parent.name == "statistics_neural_A" and value.get("completed_steps") == 1) if mode == "head" else (path.name.endswith(".state.json") and path.parent.name == "final" and "P4" in path.parts)
                if wanted and not hit:
                    hit.append(path)
                    raise KeyboardInterrupt()
            with patch.object(stage.f, "atomic_json", new=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    quiet(stage.run, self.args(name))
            self.assertTrue(hit)
            original_record = hit[0].read_bytes()
            quiet(stage.run, self.args(name))
            if mode == "validation":
                self.assertEqual(hit[0].read_bytes(), original_record)
            a = torch.load(self.root / "budget/P4/statistics_neural_A/head_000002.pt", map_location="cpu", weights_only=True)
            z = torch.load(self.root / name / "P4/statistics_neural_A/head_000002.pt", map_location="cpu", weights_only=True)
            stage.base.reuse.equal_state(a["head"], z["head"], "Resumed head differs")

    def test_changed_selection_and_corrupt_completed_artifact_fail(self):
        args = self.args("budget", 16)
        args.pilot_windows = 2
        with self.assertRaisesRegex(ValueError, "changed"):
            quiet(stage.run, args)
        path = self.root / "budget/P4/abc_manifest.json"
        raw = path.read_bytes()
        try:
            path.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError, "SHA"):
                quiet(stage.run, self.args("budget", 16))
        finally:
            path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
