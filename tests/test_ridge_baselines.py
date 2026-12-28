#!/usr/bin/env python3
"""Test ridge baselines."""
import sys
sys.dont_write_bytecode = True

import contextlib
import hashlib
import io
import shutil
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import training_data as d
import neural_pipeline as n
import train_tasks as train
import ridge_baselines as r
import test_neural_pipeline as fixture


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.ep = fixture.motor_episode(cells=20)
        self.row, self.settings = fixture.window(self.ep); self.scaler = fixture.fixtures.scaler()

    def example(self, task="B", ep=None):
        return n.make_example(self.ep if ep is None else ep, self.row, self.scaler, self.settings, d.TASK_PHASE[task])

    def test_future_and_hidden_raw_values_cannot_change_features_or_predictions(self):
        for task in r.TASKS:
            example = self.example(task); changed = {k: v.copy() for k, v in self.ep.items()}
            future = self.ep["raw_time_ns"] > int(self.row["input_end_ns"])
            for group in f.groups_for(self.ep): changed[group+"_values"][future] += 123456
            other = self.example(task, changed)
            np.testing.assert_array_equal(r.features(example["inputs"])[0], r.features(other["inputs"])[0])
            np.testing.assert_array_equal(r.predict(example, task, {}), r.predict(other, task, {}))
        seed = int(hashlib.sha256(self.row["window_id"].encode()).hexdigest()[:8], 16)
        allowed, _ = f.make_input(self.ep, 0, 30, self.scaler, scenario="point", seed=seed, fraction=.3, pack_voltage_policy="remove")
        aligned = f.align_episode(self.ep, self.ep["grid_time_ns"][:31]); changed = {k: v.copy() for k, v in self.ep.items()}
        for group in f.groups_for(self.ep):
            if group == "category": continue
            for column in range(aligned[group]["raw_index"].shape[1]):
                indices = np.unique(aligned[group]["raw_index"][:, column][allowed[group+"_artificial_mask"][:, column]])
                changed[group+"_values"][indices[indices >= 0], column] += 999
        original, other = self.example("A"), self.example("A", changed)
        np.testing.assert_array_equal(r.predict(original, "A", {}), r.predict(other, "A", {}))
        self.assertFalse(torch.equal(original["targets"]["a"], other["targets"]["a"]))

    def test_invisible_values_age_and_category_codes_are_ignored(self):
        example = self.example("A"); inputs = {k: v.clone() for k, v in example["inputs"].items()}
        array = inputs["x"].reshape(31, -1, n.CHANNELS, n.FLAGS); invisible = ~array[..., 1].bool()
        array[..., 0][invisible] = float("nan"); array[..., 4][invisible] = float("nan")
        inputs["category_flags"][:, 0, 0] = 0; inputs["category_codes"][:, 0] = 0
        clean = {k: v.clone() for k, v in inputs.items()}
        inputs["category_codes"][:, 0] = 250; inputs["category_flags"][:, 0, 3] = 999
        np.testing.assert_array_equal(r.features(inputs)[0], r.features(clean)[0])

        original = {k: v.clone() for k, v in example["inputs"].items()}
        original["category_flags"][:, 0, 0] = 0; original["category_codes"][:, 0] = 0
        np.testing.assert_array_equal(r.features(inputs)[0], r.features(original)[0])

    def test_same_type_entity_permutation_preserves_features_and_shared_models(self):
        example = self.example(); size = example["inputs"]["x"].shape[1]; order = np.arange(size)
        for group in ("cell", "probe", "motor"):
            positions = example["layout"][group]; order[positions] = order[positions][::-1]
        altered = {k: v.clone() for k, v in example["inputs"].items()}
        altered["x"] = altered["x"][:, order]
        for key in ("entity_exists", "entity_type"): altered[key] = altered[key][order]
        np.testing.assert_allclose(r.features(altered)[0], r.features(example["inputs"])[0][order], atol=1e-12)
        ids = r.input_fields(example["inputs"])
        self.assertEqual(int((ids == n.FIELD_ID["motor_speed"]).sum()), 2)
        dimension = r.features(altered)[0].shape[-1]
        models = {"B__motor_speed": {"mean": [0.]*dimension, "scale": [1.]*dimension, "coef": [0.]*dimension, "intercept": 7.}}
        np.testing.assert_allclose(r.predict(dict(example, inputs=altered), "B", models), r.predict(example, "B", models)[order])
        legacy = self.example(ep=fixture.fixtures.episode(81, 20))
        self.assertEqual(int((r.input_fields(legacy["inputs"]) == n.FIELD_ID["motor_speed"]).sum()), 1)

    def test_async_A_summary_targets_before_cutoff_use_their_own_prefix(self):
        ep = {k: v.copy() for k, v in self.ep.items()}; column = f.SCALAR_NAMES.index("pack_voltage")
        ep["scalar_valid"][30, column] = False
        example = self.example("A", ep); mask = example["targets"]["a_mask"].numpy()
        queries = np.flatnonzero(mask.any(axis=(1, 2))); self.assertIn(29, queries)
        changed = {k: v.clone() for k, v in example["inputs"].items()}
        changed["x"][30] += 1234; changed["category_codes"][30] = 99
        np.testing.assert_array_equal(r.features(example["inputs"], 29)[0], r.features(changed, 29)[0])
        np.testing.assert_array_equal(r.predict(example, "A", {})[29], r.predict(dict(example, inputs=changed), "A", {})[29])
        self.assertTrue(np.isfinite(r.predict(example, "A", {})).all())

    def test_prediction_does_not_read_target_values_or_mask(self):
        example = self.example("A"); targets = {key: value.clone() for key, value in example["targets"].items()}
        targets["a"][:] = float("nan"); targets["a_mask"][:] = False; targets["field_index"][:] = -1
        np.testing.assert_array_equal(r.predict(example, "A", {}), r.predict(dict(example, targets=targets), "A", {}))

    def test_feature_whitelist_rejects_identity_or_labels(self):
        for extra in ("vehicle_id", "targets", "raw_time_ns"):
            with self.assertRaisesRegex(ValueError, "allowed inputs"): r.features(dict(self.example()["inputs"], **{extra: "secret"}))

    def test_nonfinite_or_nonmonotonic_time_is_rejected(self):
        for value in (float("nan"), 100.):
            inputs = {k: v.clone() for k, v in self.example()["inputs"].items()}; inputs["elapsed_seconds"][5] = value
            with self.assertRaisesRegex(ValueError, "history grid"): r.features(inputs)

    def test_window_targets_and_vehicles_have_equal_weight(self):
        examples, records = [], []
        for count, target in ((1, 9.), (4, 1.)):
            mask = torch.zeros(count, n.CHANNELS, dtype=torch.bool); mask[:, 0] = True
            examples.append({"inputs": {"count": count}, "targets": {"b": torch.full((count, n.CHANNELS), target), "b_mask": mask,
                "a_mask": torch.zeros(1, dtype=torch.bool), "c_mask": torch.zeros(1, dtype=torch.bool)}})
            records.append({"cache_file": "test.npz", "tasks": ["B"], "real_targets": {"B": count}, "window": {"vehicle_id": "source", "index": len(examples)-1}})
        def make(_, row, *args): return examples[row["index"]]
        def vectors(inputs, query=-1): return np.ones((inputs["count"], n.CHANNELS, 1)), np.zeros((inputs["count"], n.CHANNELS))
        def ids(inputs):
            result = np.full((inputs["count"], n.CHANNELS), -1); result[:, 0] = n.FIELD_ID["cell"]; return result
        with patch.object(f, "open_episode", return_value={}), patch.object(n, "make_example", side_effect=make), patch.object(r, "features", side_effect=vectors), patch.object(r, "input_fields", side_effect=ids):
            stats, counts = r.source_statistics(records, Path("/tmp").resolve(), {}, {}, {})
        self.assertEqual(counts["B__cell"], {"windows": 2, "elements": 5})
        self.assertAlmostEqual(r.fit_ridge(*stats["B__cell"], .001)["intercept"], 5.)
        total = {}; budgets = defaultdict(lambda: {"vehicles": 0, "windows": 0, "elements": 0})
        r.merge_statistics(total, budgets, stats, counts)

        second = {"B__cell": (np.ones((2, 2)), np.full(2, 15.))}
        r.merge_statistics(total, budgets, second, {"B__cell": {"windows": 1, "elements": 1}})
        self.assertAlmostEqual(r.fit_ridge(*total["B__cell"], .001)["intercept"], 10.)
        self.assertEqual(budgets["B__cell"], {"vehicles": 2, "windows": 3, "elements": 6})

    def test_fit_matches_weighted_standardized_ridge_and_unpenalized_intercept(self):
        x = np.array([[1.], [2.], [9.], [15.]])
        y = np.array([2., 4., 18., 30.]); weights = np.array([.25, .25, .1, .4])
        matrix = np.column_stack((x, np.ones(len(x))))
        model = r.fit_ridge(matrix.T@(matrix*weights[:, None]), matrix.T@(y*weights), .001)
        mu = (weights*x[:, 0]).sum(); scale = np.sqrt((weights*(x[:, 0]-mu)**2).sum())
        self.assertAlmostEqual(model["mean"][0], mu); self.assertAlmostEqual(model["scale"][0], scale)
        self.assertAlmostEqual(model["intercept"], float(weights@y))
        self.assertAlmostEqual(model["coef"][0], 2*scale/1.001)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.SourceProbeTests.setUpClass(); cls.root = fixture.SourceProbeTests.root
        args = train.parser().parse_args(["--data-dir", str(cls.root/"prepared"), "--scaler-file", str(cls.root/"scaler/source_scaler.json"),
            "--input-validation-file", str(cls.root/"validation/input_validation.json"), "--baseline-dir", str(cls.root/"baselines"),
            "--output-dir", str(cls.root/"supervised"), "--device", "cpu", "--steps", "2", "--validate-every", "2", "--checkpoint-every", "1",
            "--source-windows-per-vehicle", "8", "--batch-size", "1", "--accumulation", "1", "--width", "16", "--layers", "1", "--cpu-threads", "1", "--resume"])
        with contextlib.redirect_stdout(io.StringIO()): train.run(args)

    @classmethod
    def tearDownClass(cls): fixture.SourceProbeTests.tearDownClass()

    def args(self, name):
        return r.parser().parse_args(["--data-dir", str(self.root/"prepared"), "--scaler-file", str(self.root/"scaler/source_scaler.json"),
            "--input-validation-file", str(self.root/"validation/input_validation.json"), "--baseline-dir", str(self.root/"baselines"),
            "--supervised-dir", str(self.root/"supervised"), "--output-dir", str(self.root/name), "--resume"])

    def quiet(self, args):
        with contextlib.redirect_stdout(io.StringIO()): return r.run(args)

    def test_complete_same_denominator_and_no_target_archive_access(self):
        args = self.args("complete_ridge"); seen = set(); verify = d.Archives.verify
        def guard(archives, episode):
            seen.add(episode["vehicle_id"]); self.assertNotEqual(episode["vehicle_id"], "1 (3)")
            return verify(archives, episode)
        with patch.object(d.Archives, "verify", new=guard): report = self.quiet(args)
        self.assertEqual(seen, {"1 (1)", "1 (2)"}); self.assertFalse(report["target_used"])
        self.assertFalse(report["source_scaler_refitted"]); self.assertTrue(report["strict_SUPERVISED_fixed_final_denominator_match"])
        self.assertEqual(report["registered_validation_vehicles"], 1)
        coverage = r.read_csv(args.output_dir/"ridge_coverage.csv")
        self.assertEqual({row["vehicle_id"] for row in coverage}, {"1 (2)"})
        self.assertTrue(any(int(row["common_windows"]) >= 40 for row in coverage))
        self.assertTrue(any(int(row["common_windows"]) == 0 for row in coverage))
        self.assertEqual({row["method"] for row in r.read_csv(args.output_dir/"ridge_per_vehicle.csv")}, set(b.REGRESSION_METHODS)|{"ridge"})
        with patch.object(r, "source_statistics", side_effect=AssertionError("resume must reuse training statistics")), patch.object(r, "fit_ridge", side_effect=AssertionError("resume must not refit")), patch.object(r, "predict", side_effect=AssertionError("resume must not revalidate")):
            repeated = self.quiet(args)
        self.assertEqual(report["files"], repeated["files"])

    def test_committed_source_and_models_resume_after_validation_interruption(self):
        args = self.args("interrupted_ridge")
        with patch.object(r, "predict", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): self.quiet(args)
        self.assertEqual(b.read_json(args.output_dir/"ridge_run_report.json")["status"], "failed_or_interrupted")
        with patch.object(r, "source_statistics", side_effect=AssertionError("committed training vehicles cannot be refitted")), patch.object(r, "fit_ridge", side_effect=AssertionError("committed models cannot be refitted")):
            report = self.quiet(args)
        self.assertEqual(report["status"], "complete_ridge_development")
        self.assertFalse((args.output_dir/"ridge_failure.json").exists())

    def test_configuration_change_and_foreign_directory_are_refused(self):
        args = self.args("changed_config"); self.quiet(args); args.alpha = .1
        with self.assertRaisesRegex(ValueError, "cannot resume"): self.quiet(args)
        args = self.args("foreign_ridge"); args.output_dir.mkdir(); (args.output_dir/"keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "nonempty"): self.quiet(args)
        self.assertEqual((args.output_dir/"keep.txt").read_text(), "keep")

    def test_modified_source_statistics_models_and_validation_checkpoints_stop(self):
        for name, glob, pattern in (("stats_tamper", "source_statistics/*.npz", "training statistics"), ("models_tamper", "ridge_models.json", "ridge parameters"), ("validation_tamper", "validation/*.json", "validation checkpoint")):
            args = self.args(name); self.quiet(args)
            file = next(path for path in args.output_dir.glob(glob) if not path.name.endswith(".state.json"))
            with file.open("ab") as handle: handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, pattern): self.quiet(args)
            self.assertEqual(b.read_json(args.output_dir/"ridge_status.json")["status"], "failed_or_interrupted")

    def test_SUPERVISED_cache_and_completed_state_tampering_are_refused(self):
        for name, glob, pattern in (("cache_tamper", "source_cache/*/*.npz", "cache digest"), ("state_tamper", "flat_A/state.json", "completed task checkpoint"), ("root_table_tamper", "validation_per_vehicle.csv", "summary digest")):
            copy = self.root/(name+"_supervised"); shutil.copytree(self.root/"supervised", copy)
            args = self.args(name); args.supervised_dir = copy; file = next(copy.glob(glob))
            if file.suffix == ".json":
                state = b.read_json(file); state["config_sha256"] = "bad"; f.dump_json(file, state)
            else:
                with file.open("ab") as handle: handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, pattern): self.quiet(args)

    def test_reference_denominator_change_is_not_silently_compared(self):
        args = self.args("denominator_changed")
        original = r.read_csv
        def changed(path):
            rows = original(path)
            if path == (args.supervised_dir/"validation_coverage.csv").resolve(): rows[0]["common_elements"] = str(int(rows[0]["common_elements"])+1)
            return rows
        with patch.object(r, "read_csv", side_effect=changed), self.assertRaisesRegex(ValueError, "denominators differ"): self.quiet(args)

    def test_completed_root_artifacts_and_report_tampering_remain_refused(self):
        names = ("ridge_summary.csv", "ridge_per_vehicle.csv", "ridge_coverage.csv", "ridge_neural_paired.csv", "supervised_neural_reference.csv", "ridge_run_report.json")
        for number, name in enumerate(names):
            args = self.args("completed_tamper_"+str(number)); self.quiet(args); file = args.output_dir/name
            with file.open("ab") as handle: handle.write(b"changed")
            for repeat in range(2):
                with self.assertRaisesRegex(ValueError, "completed ridge"): self.quiet(args)
            self.assertTrue((args.output_dir/"completion_state.json").is_file())
            self.assertEqual(b.read_json(args.output_dir/"ridge_status.json")["status"], "failed_or_interrupted")

    def test_missing_completed_checkpoints_or_marker_are_never_rebuilt(self):
        for number, glob in enumerate(("source_statistics/*.json", "ridge_model_state.json", "validation/*.state.json", "completion_state.json")):
            args = self.args("completed_missing_"+str(number)); self.quiet(args)
            next(args.output_dir.glob(glob)).unlink()
            with patch.object(r, "source_statistics", side_effect=AssertionError("cannot rebuild missing completed data")), patch.object(r, "fit_ridge", side_effect=AssertionError("cannot rebuild a missing completed model")), patch.object(r, "predict", side_effect=AssertionError("cannot rebuild missing validation")):
                for repeat in range(2):
                    with self.assertRaisesRegex(ValueError, "completed ridge.*missing|completed ridge.*marker"): self.quiet(args)
            self.assertEqual(b.read_json(args.output_dir/"ridge_run_report.json")["status"], "complete_ridge_development")
        args = self.args("completed_marker_and_report_missing"); self.quiet(args)
        (args.output_dir/"completion_state.json").unlink(); (args.output_dir/"ridge_run_report.json").unlink()
        for repeat in range(2):
            with self.assertRaisesRegex(ValueError, "completed ridge.*marker"): self.quiet(args)
        self.assertTrue(b.read_json(args.output_dir/"ridge_status.json")["completion_expected"])
        for number, broken in enumerate(("ridge_run_report.json", "ridge_status.json")):
            args = self.args("completed_marker_corrupt_anchor_"+str(number)); self.quiet(args)
            (args.output_dir/"completion_state.json").unlink()
            with (args.output_dir/broken).open("ab") as handle: handle.write(b"changed")
            for repeat in range(2):
                with self.assertRaisesRegex(ValueError, "marker|cannot rebuild"): self.quiet(args)
            self.assertTrue(b.read_json(args.output_dir/"ridge_status.json")["completion_expected"])


if __name__ == "__main__": unittest.main()
