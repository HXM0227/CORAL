#!/usr/bin/env python3
"""Test validate inputs."""
import sys
sys.dont_write_bytecode = True

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import preprocess as f
import validate_inputs as v
from test_preprocess import csv_population_args, three_sheet_rows, write_three_sheet_workbook


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def window_fixture(self):
        rows = [{"vehicle_id": vehicle, "window_id": f"{vehicle}_{i}", "episode_id": f"{vehicle}_ep",
                 "input_index_start": 0, "input_index_end": 30, "input_end_ns": i,
                 "horizon_seconds": 300}
                for vehicle, count in (("1 (228)", 5), ("1 (2)", 2), ("diagnostic", 4)) for i in range(count)]
        path = self.root / "windows.csv"
        f.write_csv(path, rows, list(rows[0]))
        inventory = {vehicle: {"windows": count} for vehicle, count in (("1 (228)", 5), ("1 (2)", 2), ("diagnostic", 4))}
        return rows, inventory, f.sha256(path)

    def test_stream_selection_matches_pandas_and_excludes_diagnostic(self):
        rows, inventory, digest = self.window_fixture()
        with contextlib.redirect_stdout(io.StringIO()):
            selected = v.select_windows(self.root, inventory, {"1 (228)", "1 (2)"}, 3, digest)
        expected = []
        for _, group in pd.DataFrame(rows).loc[lambda x: x.vehicle_id != "diagnostic"].groupby("vehicle_id"):
            positions = np.unique(np.linspace(0, len(group)-1, min(3, len(group)), dtype=int))
            expected.extend(group.iloc[positions].window_id.tolist())
        self.assertEqual({w.window_id for w in selected}, set(expected))
        self.assertEqual(len(selected), 5)
        self.assertTrue(all(w.vehicle_id != "diagnostic" for w in selected))

    def test_changed_window_manifest_rejected(self):
        _, inventory, _ = self.window_fixture()
        with self.assertRaisesRegex(ValueError, "frozen run"):
            v.select_windows(self.root, inventory, {"1 (228)"}, 3, "0"*64)

    def test_missing_rows_rejected_even_with_matching_hash(self):
        _, inventory, digest = self.window_fixture(); inventory["diagnostic"]["windows"] += 1
        with self.assertRaisesRegex(ValueError, "per-vehicle count"):
            v.select_windows(self.root, inventory, {"1 (228)"}, 3, digest)

    def prepare_and_fit(self, multiple_motors=False):
        if multiple_motors:
            inp = self.root / "input"; inp.mkdir()
            for index, vehicle in enumerate(("a", "b", "c")):
                tables = three_sheet_rows()
                for row in tables["Vehicle"]: row["SOC"] += index
                motors = []
                for row in tables["Motor"]:
                    motors.append(row)
                    second = dict(row); second["motor_index"] = 2
                    second["motor_rpm"] += 20
                    motors.append(second)
                tables["Motor"] = motors
                write_three_sheet_workbook(inp / (vehicle + ".xlsx"), tables)
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(self.root / "output"),
                                         "--input-format", "xlsx", "--excel-layout", "vehicle-sheets", "--resume"])
        else:
            args = csv_population_args(self.root)
        with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
        split = self.root / "split.json"
        f.dump_json(split, {"scope": "development", "source": ["a"], "validation": ["b"], "target": ["c"]})
        fit = f.parser().parse_args(["fit", "--data-dir", str(args.output_dir), "--split-file", str(split),
                                   "--output-dir", str(self.root / "scaler")])
        with contextlib.redirect_stdout(io.StringIO()): f.fit(fit)
        return args.output_dir, self.root / "scaler" / "source_scaler.json"

    def test_end_to_end_without_read_csv_and_existing_result_protection(self):
        data, scaler = self.prepare_and_fit()
        output = self.root / "validation"
        with patch.object(f.pd, "read_csv", side_effect=AssertionError("validation must stream CSV inputs")), contextlib.redirect_stdout(io.StringIO()):
            result = v.validate(data, scaler, output)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["vehicles_checked"], 3)
        self.assertEqual(result["windows_checked"], 9)
        self.assertEqual(result["split_vehicle_counts"], {"source": 1, "validation": 1, "target": 1})
        self.assertTrue(all(r["future_counterfactual"] and r["placeholder_counterfactual"] for r in result["checks"]))
        self.assertFalse(result["neural_pipeline_checked"])
        saved = (output / "input_validation.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "nonempty"): v.validate(data, scaler, output)
        self.assertEqual(saved, (output / "input_validation.json").read_bytes())

    def test_counterfactual_failure_recorded_with_nonpassing_result(self):
        data, scaler = self.prepare_and_fit(); output = self.root / "failed_validation"
        with patch.object(f, "check_window_counterfactuals", side_effect=ValueError("hidden value leakage")), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "input validation failed"): v.validate(data, scaler, output)
        result = json.loads((output / "input_validation.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["checks"]), 9)
        self.assertTrue(all(r["error"] == "hidden value leakage" for r in result["checks"]))

    def test_three_sheet_multimotor_end_to_end(self):
        data, scaler = self.prepare_and_fit(multiple_motors=True)
        with contextlib.redirect_stdout(io.StringIO()): result = v.validate(data, scaler, self.root / "motor_validation")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["vehicles_checked"], 3)
        self.assertTrue(all(r["motor_permutation"] for r in result["checks"]))

    def test_episode_hash_failure_is_preserved_in_report(self):
        data, scaler = self.prepare_and_fit(); output = self.root / "failed_manifest"
        with (data / "episodes.csv").open("ab") as h: h.write(b"\n")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "input validation failed"): v.validate(data, scaler, output)
        result = json.loads((output / "input_validation.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(result["status"], "failed")
        self.assertIn("episodes.csv", result["global_error"])
        self.assertEqual(result["windows_checked"], 0)


if __name__ == "__main__": unittest.main()
