#!/usr/bin/env python3
"""Test statistical baselines."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import itertools
import math
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import preprocess as f
import statistical_baselines as b
import validate_inputs as v
import test_validate_inputs as fixtures


class FormulaTests(unittest.TestCase):
    def test_causal_history_and_linear_extrapolation(self):
        values = np.array([[1.], [3.], [999.]])
        visible = np.ones_like(values, bool)
        p = b.history_predict(values, visible, visible, np.zeros_like(values), np.array([-20., -10., 0.]), [-30., -10., 10.])
        self.assertTrue(np.isnan(p["last"][0, 0]))
        self.assertEqual(p["last"][1, 0], 3.)
        self.assertEqual(p["history_mean"][1, 0], 2.)
        self.assertEqual(p["linear_trend"][1, 0], 3.)
        p = b.history_predict(values[:2], visible[:2], visible[:2], np.zeros((2, 1)), np.array([-20., -10.]), [10.])
        self.assertAlmostEqual(p["linear_trend"][0, 0], 7.)

    def test_carried_does_not_duplicate_mean_and_boundary_carry_last(self):
        values = np.array([[8., 5.], [2., 5.], [2., 5.], [4., 5.]])
        visible = np.ones_like(values, bool)
        original = np.array([[False, False], [True, False], [False, False], [True, False]])
        age = np.array([[10., 10.], [0., 20.], [10., 30.], [0., 40.]])
        p = b.history_predict(values, visible, original, age, np.array([-30., -20., -10., 0.]), [-30., 300.])
        self.assertEqual(p["last"][0, 0], 8.)
        self.assertEqual(p["last"][1, 1], 5.)
        self.assertEqual(p["history_mean"][1, 0], 3.)
        self.assertTrue(np.isnan(p["history_mean"][1, 1]))

    def test_invisible_placeholder_has_no_effect(self):
        values = np.array([[2., 99.], [3., -123.]])
        visible = np.array([[True, False], [True, False]])
        p = b.history_predict(values, visible, visible, np.zeros_like(values), np.array([-10., 0.]), [300.])
        values[:, 1] = [-999999., 1000000.]
        q = b.history_predict(values, visible, visible, np.zeros_like(values), np.array([-10., 0.]), [300.])
        for method in p: np.testing.assert_equal(p[method], q[method])
        self.assertEqual(p["source_median"][0, 1], 0.)

    def test_tie_metrics_equal_exact_permutation_expectation(self):
        scores = np.array([3., 2., 2., 2., 1.])
        relevance = np.array([.5, 1., .1, .9, 0.])
        eligible = np.ones(5, bool)
        R = relevance >= .9
        ndcg, recall = b.tie_aware_ranking(scores, relevance, eligible, R, 2)
        discount = 1./np.log2(np.array([2., 3.]))
        ideal = np.dot(np.sort(relevance)[::-1][:2], discount)
        enumerated = [(np.dot(relevance[[0, p[0]]], discount)/ideal, R[[0, p[0]]].sum()/R.sum())
                      for p in itertools.permutations([1, 2, 3])]
        np.testing.assert_allclose([ndcg, recall], np.mean(enumerated, axis=0))
        perm = np.array([4, 2, 0, 3, 1])
        np.testing.assert_allclose(b.tie_aware_ranking(scores[perm], relevance[perm], eligible[perm], R[perm], 2), [ndcg, recall])

    def test_common_denominator_excludes_missing_predictions(self):
        counter = b.new_counter()
        b.record_regression(counter, {"last": np.array([1., np.nan, 9.]), "history_mean": np.array([2., 3., 9.])},
                            np.zeros(3), np.array([True, True, False]), 2., 5)
        self.assertEqual(counter["label_elements"], 2)
        self.assertEqual(counter["common_elements"], 1)
        self.assertEqual(counter["method_elements"]["history_mean"], 2)
        self.assertEqual(counter["sum_abs"]["last"], 2.)
        self.assertEqual(counter["sum_abs"]["history_mean"], 4.)

    def test_ranking_predictors_follow_entity_permutation(self):
        values = np.array([[1., 0., -1.], [2., 0., -2.]])
        inputs = {"elapsed_seconds": np.array([-10., 0.]), "cell_values": values,
                  "cell_relative": values.copy(), "cell_visible": np.ones_like(values, bool),
                  "cell_original": np.ones_like(values, bool), "cell_age_seconds": np.zeros_like(values)}
        scores = b.ranking_scores(inputs)
        permutation = [2, 0, 1]
        permuted = {key: value[:, permutation] if value.ndim == 2 else value for key, value in inputs.items()}
        shuffled = b.ranking_scores(permuted)
        for method in scores: np.testing.assert_equal(shuffled[method], scores[method][permutation])

    def test_windows_with_different_target_counts_have_equal_weight(self):
        c = b.new_counter()
        for width, error in ((1, 1.), (100, 3.)):
            b.record_regression(c, {m: np.full(width, error) for m in b.REGRESSION_METHODS},
                                np.zeros(width), np.ones(width, bool), 1., width)
        _, metrics = b.finalize_counters({("B", "H300", "cell"): c}, "a", "source", {"fields": {"cell": {"scale": 1.}}})
        self.assertTrue(all(row["mae"] == 2. for row in metrics))
        self.assertTrue(all(row["rmse"] == math.sqrt(5.) for row in metrics))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, motors=False):
        data, scaler = fixtures.StreamingTests.prepare_and_fit(self, motors)
        with contextlib.redirect_stdout(io.StringIO()): v.validate(data, scaler, self.root / "validation")
        return data, scaler, self.root / "validation" / "input_validation.json"

    def test_csv_end_to_end_and_idempotent_resume(self):
        data, scaler, validation = self.fixture()
        out = self.root / "qualification"
        with contextlib.redirect_stdout(io.StringIO()): result = b.run_baselines(data, scaler, validation, out, True)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["vehicles"], 3)
        self.assertGreater(result["independent_windows"], 0)
        self.assertGreater(result["C_status_counts"].get("ok", 0), 0)
        with (out / "task_qualification.csv").open(encoding="utf-8-sig") as handle:
            coverage = list(f.csv.DictReader(handle))
        self.assertTrue(any(r["task"] == "A" for r in coverage))
        self.assertTrue(any(r["task"] == "B" for r in coverage))
        self.assertTrue(any(r["task"] == "C" for r in coverage))
        self.assertTrue(all(r["label_qualified"] == "False" for r in coverage))
        c_metrics = [row for p in (out / "checkpoints").glob("*/vehicle_result.json")
                     for row in b.read_json(p)["metrics"] if row["task"] == "C" and row["ndcg"] is not None]
        self.assertTrue(c_metrics)
        self.assertTrue(all(abs(row["ndcg"]-1.) < 1e-7 for row in c_metrics))
        saved = {p.parent.name: p.read_bytes() for p in (out / "checkpoints").glob("*/vehicle_result.json")}
        with patch.object(b, "evaluate_vehicle", side_effect=AssertionError("completed vehicle cannot be recomputed")), contextlib.redirect_stdout(io.StringIO()):
            repeated = b.run_baselines(data, scaler, validation, out, True)
        self.assertEqual(repeated["independent_windows"], result["independent_windows"])
        self.assertEqual(saved, {p.parent.name: p.read_bytes() for p in (out / "checkpoints").glob("*/vehicle_result.json")})
        with self.assertRaisesRegex(ValueError, "nonempty"): b.run_baselines(data, scaler, validation, out)

    def test_three_sheet_two_motor_layout(self):
        data, scaler, validation = self.fixture(True)
        out = self.root / "qualification"
        with contextlib.redirect_stdout(io.StringIO()): result = b.run_baselines(data, scaler, validation, out)
        self.assertEqual(result["status"], "complete")
        records = [row for p in (out / "checkpoints").glob("*/vehicle_result.json") for row in b.read_json(p)["coverage"]]
        self.assertTrue(any(r["task"] == "B" and r["field"] == "motor_speed" and r["label_elements"] >= 2 for r in records))

    def test_interruption_keeps_only_committed_vehicles_then_resumes(self):
        data, scaler, validation = self.fixture()
        out = self.root / "qualification"
        original, count = b.evaluate_vehicle, 0
        def interrupted(*args):
            nonlocal count
            count += 1
            if count == 2: raise KeyboardInterrupt()
            return original(*args)
        with patch.object(b, "evaluate_vehicle", side_effect=interrupted), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt): b.run_baselines(data, scaler, validation, out, True)
        self.assertEqual(len(list((out / "checkpoints").iterdir())), 1)
        self.assertEqual(b.read_json(out / "baseline_status.json")["status"], "failed_or_interrupted")
        with patch.object(b, "evaluate_vehicle", wraps=original) as compute, contextlib.redirect_stdout(io.StringIO()):
            b.run_baselines(data, scaler, validation, out, True)
        self.assertEqual(compute.call_count, 2)
        self.assertFalse((out / "baseline_failure.json").exists())

    def test_changed_manifest_and_changed_checkpoint_are_rejected(self):
        data, scaler, validation = self.fixture()
        out = self.root / "qualification"
        with contextlib.redirect_stdout(io.StringIO()): b.run_baselines(data, scaler, validation, out, True)
        window = data / "windows.csv"
        before = window.read_bytes(); window.write_bytes(before+b"\n")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "windows.csv"):
            b.run_baselines(data, scaler, validation, out, True)
        self.assertEqual(b.read_json(out / "baseline_run_report.json")["status"], "failed_or_interrupted")
        window.write_bytes(before)
        checkpoint = next((out / "checkpoints").glob("*/window_audit.csv"))
        with checkpoint.open("ab") as handle: handle.write(b"\n")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "checkpoint artifact"):
            b.run_baselines(data, scaler, validation, out, True)

    def test_bounded_raw_span_matches_full_episode_labels_inputs_and_scores(self):
        data, scaler_file, _ = self.fixture()
        scaler = b.read_json(scaler_file)
        run = b.read_json(data / "run_manifest.json")
        with (data / "windows.csv").open(encoding="utf-8-sig") as handle:
            rows = [r for r in f.csv.DictReader(handle) if f.truth(r["independent_window"])]
        with (data / "episodes.csv").open(encoding="utf-8-sig") as handle:
            lookup = {r["episode_id"]: r for r in f.csv.DictReader(handle)}
        for row in rows:
            episode = lookup[row["episode_id"]]
            ep = f.slice_episode(f.open_episode(data / episode["file"]), b.SimpleNamespace(**episode))
            bounded, local_row = b.bounded_window_episode(ep, row)
            full_c, bounded_c = defaultdict(b.new_counter), defaultdict(b.new_counter)
            full = b.evaluate_window(ep, row, scaler, run["settings"], full_c)
            small = b.evaluate_window(bounded, local_row, scaler, run["settings"], bounded_c)
            self.assertEqual(full, small)
            self.assertEqual(b.finalize_counters(full_c, row["vehicle_id"], "source", scaler),
                             b.finalize_counters(bounded_c, row["vehicle_id"], "source", scaler))

    def test_vehicle_macro_does_not_weight_cars_by_cell_count(self):
        roles, checkpoints = {"a": "target", "b": "target"}, []
        scaler = {"fields": {"cell": {"scale": 1., "resolution": .001}}}
        for vehicle, width, error in (("a", 1, 1.), ("b", 100, 3.)):
            counters = defaultdict(b.new_counter)
            for i in range(40):
                b.record_regression(counters[("B", "H300", "cell")], {m: np.full(width, error) for m in b.REGRESSION_METHODS}, np.zeros(width), np.ones(width, bool), 1., i%3)
            coverage, metrics = b.finalize_counters(counters, vehicle, "target", scaler)
            checkpoint = self.root / vehicle; checkpoint.mkdir(); checkpoints.append(checkpoint)
            f.dump_json(checkpoint / "vehicle_result.json", {"windows": 40, "C_status_counts": {}, "coverage": coverage, "metrics": metrics})
        out = self.root / "summary"; out.mkdir()
        b.summarize(out, checkpoints, roles, {"fields": {}}, scaler, {}, {"selection": "test", "vehicle_windows": {"a": 40, "b": 40}})
        with (out / "baseline_summary.csv").open(encoding="utf-8-sig") as handle:
            rows = list(f.csv.DictReader(handle))
        self.assertTrue(all(float(row["mae_vehicle_macro"]) == 2. for row in rows))
        self.assertTrue(all(int(row["vehicles_scored"]) == 2 for row in rows))


if __name__ == "__main__": unittest.main()
