#!/usr/bin/env python3
"""Test preprocess."""


import sys
sys.dont_write_bytecode = True

import copy
import contextlib
import io
import json
import re
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import preprocess as f


def episode(n=121, cells=4, grid=10):
    times = np.arange(n, dtype=np.int64)*grid*1_000_000_000
    ep = {"raw_time_ns": times, "raw_row": np.arange(1, n+1), "grid_time_ns": times.copy(),
          "grid_seconds": np.array(grid), "carry_seconds": np.array(20), "pack_voltage_dependency": np.array("unknown")}
    for g, width in [("scalar", len(f.SCALAR_NAMES)), ("category", 3), ("cell", cells), ("probe", 2)]:
        a = np.tile(np.arange(width, dtype=np.float32), (n, 1))
        if g == "cell": a = 3.2 + a*.01
        if g == "probe": a += 30
        if g == "scalar": a += 10
        ep[f"{g}_values"] = a
        ep[f"{g}_valid"] = np.ones(a.shape, bool)
        ep[f"{g}_quality"] = np.zeros(a.shape, np.uint8)
    return ep


def scaler():
    return {"fields": {k: {"available": True, "center": 0., "scale": 1., "resolution": .001}
                       for k in f.SCALAR_NAMES + ["cell", "probe", "cell_relative", "cell_spread", "probe_mean"]}}


def settings():
    return f.parser().parse_args(["prepare", "--input-dir", "unused", "--output-dir", "unused"])


def operating_data_rows(n=81):
    rows = []
    for i in range(n):
        rows.append({"timestamp": str(pd.Timestamp("2023-11-01") + pd.Timedelta(seconds=i*10)),
                     "total_voltage": 320+i*.01, "total_current": i%5, "SOC": 50-i*.01, "vehicle_speed": 0,
                     "vehicle_status": 1, "charging_status": 3, "operating_mode": 1,
                     "motor_speed": 10+i, "motor_torque": 2+i*.01,
                     "maximum_temperature": 30, "minimum_temperature": 29,
                     "cell_volt_string": ",".join(str(3.2+j*.01+i*.001) for j in range(4)),
                     "temp_string": "29,30", "highest_alarm_level": 2})
    return rows


def write_test_workbook(path, rows, sheet_name="Vehicle", header_row=1, epoch=None):

    workbook = f.excel_reader().Workbook()
    if epoch is not None: workbook.epoch = epoch
    sheet = workbook.active
    sheet.title = sheet_name
    columns = list(next(row for row in rows if row is not None))
    for _ in range(header_row - 1): sheet.append(["test note"])
    sheet.append(columns)
    for row in rows: sheet.append([] if row is None else [row.get(name) for name in columns])
    workbook.save(path)
    workbook.close()


def three_sheet_rows(n=81):
    result = {sheet: [] for sheet in f.VEHICLE_SHEETS}
    for row in operating_data_rows(n):
        result["Vehicle"].append({k: v for k, v in row.items() if k not in {"motor_speed", "motor_torque", "cell_volt_string", "temp_string"}})
        result["Motor"].append({"timestamp": row["timestamp"], "motor_index": 1,
                                      "motor_rpm": row["motor_speed"], "motor_torque_nm": row["motor_torque"]})
        result["Energy storage"].append({"timestamp": row["timestamp"], "storage_index": 1,
            "temperature_probe_count": 2, "probe_temperatures": row["temp_string"],
            "cell_count": 4, "first_cell_index": 1, "frame_cell_count": 4,
            "cell_voltages": row["cell_volt_string"]})
    return result


def multi_motor_rows(n=81):
    tables = three_sheet_rows(n)
    records = []
    for row in tables["Motor"]:
        second = dict(row, motor_index=2)
        second["motor_rpm"] += 100
        second["motor_torque_nm"] += 5
        records.extend([row, second])
    tables["Motor"] = records
    return tables


def write_three_sheet_workbook(path, tables, duplicate_nonmodel_header=False):
    workbook = f.excel_reader().Workbook()
    for i, (name, records) in enumerate(tables.items()):
        sheet = workbook.active if i == 0 else workbook.create_sheet()
        sheet.title = name
        columns = list(records[0])
        extra = ["fuel_consumption_rate", "fuel_consumption_rate"] if duplicate_nonmodel_header and name == "Vehicle" else []
        sheet.append(columns + extra)
        for row in records: sheet.append([row[k] for k in columns] + ([1, 2] if extra else []))
    workbook.save(path); workbook.close()


def prepare_three_sheet(root, tables, duplicate_nonmodel_header=False, protocol=None, metadata=None):
    inp, out = root / "input", root / "output"
    inp.mkdir(parents=True)
    write_three_sheet_workbook(inp / "1 (1).xlsx", tables, duplicate_nonmodel_header)
    argv = ["prepare", "--input-dir", str(inp), "--output-dir", str(out),
            "--input-format", "xlsx", "--excel-layout", "vehicle-sheets"]
    if protocol is not None:
        path = root / "protocol.json"
        f.dump_json(path, protocol)
        argv.extend(["--protocol-file", str(path)])
    if metadata is not None:
        path = root / "metadata.csv"
        row = f.metadata_for("1 (1)", {"1 (1)": metadata}, "population")
        f.write_csv(path, [row], f.META_FIELDS)
        argv.extend(["--metadata-file", str(path)])
    args = f.parser().parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
    return out


def csv_population_args(root, names=("a", "b", "c")):
    inp = root / "input"; inp.mkdir()
    for i, name in enumerate(names):
        rows = operating_data_rows(n=81)
        for row in rows: row["SOC"] += i
        pd.DataFrame(rows).to_csv(inp / (name + ".csv"), index=False, encoding="utf-8-sig")
    return f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(root / "output"),
                                  "--input-format", "csv", "--resume"])


class Boundaries(unittest.TestCase):
    def assertInputsEqual(self, a, b):
        self.assertEqual(set(a), set(b))
        for key in a: np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_backward_alignment_never_reads_future(self):
        times = np.array([5, 15, 45], np.int64)*10**9
        vals = np.array([[1.], [2.], [99.]], np.float32)
        grid = np.array([10, 20, 30, 40], np.int64)*10**9
        a = f.causal_align(times, vals, np.ones_like(vals, bool), grid, 10, 20)
        np.testing.assert_array_equal(a["values"][:, 0], [1, 2, 2, np.nan])
        np.testing.assert_array_equal(a["original"][:, 0], [True, True, False, False])
        np.testing.assert_array_equal(a["carried"][:, 0], [False, False, True, False])

    def test_sparse_grid_is_separate_and_carry_does_not_inflate_density(self):
        times = np.array([0, 30, 60], np.int64)*10**9
        values = np.ones((3, 1), np.float32)
        ten = f.causal_align(times, values, np.ones_like(values, bool), np.arange(0, 61, 10, dtype=np.int64)*10**9, 10, 20)
        thirty = f.causal_align(times, values, np.ones_like(values, bool), times, 30, 20)
        self.assertEqual(int(ten["original"].sum()), 3)
        self.assertEqual(int(ten["visible"].sum()), 7)
        self.assertTrue(thirty["original"].all())

    def test_future_values_and_validity_do_not_change_past_input(self):
        ep = episode()
        altered = copy.deepcopy(ep)
        for g in f.GROUPS:
            altered[f"{g}_values"][31:] = 90000
            altered[f"{g}_valid"][31:] = False
        a, _ = f.make_input(ep, 0, 30, scaler())
        b, _ = f.make_input(altered, 0, 30, scaler())
        self.assertInputsEqual(a, b)

    def test_hidden_cell_changes_do_not_change_features(self):
        ep = episode()
        a, labels = f.make_input(ep, 0, 30, scaler(), "cell", seed=17)
        altered = copy.deepcopy(ep)
        rows, cols = np.where(labels["cell"]["target_mask"])
        indices = labels["cell"]["raw_index"][rows, cols]
        altered["cell_values"][indices, cols] += 100
        b, _ = f.make_input(altered, 0, 30, scaler(), "cell", seed=17)
        self.assertInputsEqual(a, b)

    def test_hidden_probe_closes_temperature_summaries(self):
        ep = episode()
        a, labels = f.make_input(ep, 0, 30, scaler(), "subsystem", subsystem="Pack")
        altered = copy.deepcopy(ep)
        altered["probe_values"][:31] += 100
        for name in ("temp_max", "temp_min"):
            altered["scalar_values"][:31, f.SCALAR_NAMES.index(name)] += 200
        altered["cell_values"][:31] -= 1
        b, _ = f.make_input(altered, 0, 30, scaler(), "subsystem", subsystem="Pack")
        self.assertInputsEqual(a, b)

    def test_invisible_placeholder_is_not_read(self):
        ep = episode()
        ep["cell_valid"][:, 1] = False
        a, _ = f.make_input(ep, 0, 30, scaler())
        ep["cell_values"][:, 1] = 1e8
        b, _ = f.make_input(ep, 0, 30, scaler())
        self.assertInputsEqual(a, b)

    def test_carried_values_are_not_artificial_supervision(self):
        ep = episode()
        ep["cell_valid"][30] = False
        _, labels = f.make_input(ep, 0, 30, scaler(), "tail")
        self.assertFalse(labels["cell"]["target_mask"][-1].any())

    def test_missing_whole_subsystem_keeps_shape(self):
        ep = episode(cells=0)
        inputs, labels = f.make_input(ep, 0, 30, scaler(), "subsystem", subsystem="Cell")
        self.assertEqual(inputs["cell_values"].shape, (31, 0))
        self.assertFalse(labels["cell"]["target_mask"].any())

    def test_cell_permutation_equivariance(self):
        ep = episode()
        permutation = [2, 0, 3, 1]
        altered = copy.deepcopy(ep)
        for suffix in ("values", "valid", "quality"): altered[f"cell_{suffix}"] = ep[f"cell_{suffix}"][:, permutation]
        a, _ = f.make_input(ep, 0, 30, scaler())
        b, _ = f.make_input(altered, 0, 30, scaler())
        np.testing.assert_array_equal(a["cell_relative"][:, permutation], b["cell_relative"])
        np.testing.assert_array_equal(a["cell_spread"], b["cell_spread"])

    def test_future_matching_is_unique_and_strict(self):
        t = np.array([0, 14, 44], np.int64)*10**9
        found = f.future_match(t, np.ones(3, bool), np.array([10, 20, 30], np.int64)*10**9, 0, 15)
        self.assertEqual(len(set(found[found>=0])), int((found>=0).sum()))
        self.assertNotIn(0, found)

    def test_match_skips_invalid_nearest_row(self):
        times = np.array([10, 20, 25], np.int64)*10**9
        found = f.future_match(times, np.array([True, False, True]), np.array([20], np.int64)*10**9, 0, 15)
        self.assertEqual(int(found[0]), 2)

    def test_prediction_targets_are_real_and_future(self):
        ep = episode()
        y = f.prediction_target(ep, 300*10**9, 60)
        self.assertTrue(y["cell"]["valid"].all())
        np.testing.assert_array_equal(y["cell"]["actual_horizon_seconds"], 60)
        ep["cell_valid"][35:38] = False
        y = f.prediction_target(ep, 300*10**9, 60)
        self.assertFalse(y["cell"]["valid"].any())

    def test_ranking_target_real_observations_and_relevance(self):
        ep = episode(cells=10)
        y = f.ranking_target(ep, 300*10**9, 300, .001)
        self.assertTrue(y["eligible"])
        self.assertEqual(y["k"], 1)
        self.assertEqual(len(set(y["raw_rows"])), len(y["raw_rows"]))
        self.assertTrue(np.all(y["raw_times_ns"] > 300*10**9))
        self.assertEqual(y["relevance"][0], 1)

    def test_ranking_rejects_constant_relevance(self):
        ep = episode()
        ep["cell_values"][:] = 3.2
        y = f.ranking_target(ep, 300*10**9, 300, .001)
        self.assertFalse(y["eligible"])
        self.assertEqual(y["reason"], "degenerate_relevance")

    def test_ranking_refuses_missing_source_resolution(self):
        with self.assertRaises(ValueError): f.ranking_target(episode(), 300*10**9, 300, None)

    def test_support_full_span_cannot_touch_query(self):
        f.assert_support_before_query([(0, 100)], 101)
        with self.assertRaises(ValueError): f.assert_support_before_query([(0, 101)], 101)

    def test_special_codes_preserved_but_not_legal(self):
        a = np.array([0., 3.3, 65.534, 65534], np.float32)
        valid, quality = f.quality(a, f.default_protocol()["fields"]["cell"])
        np.testing.assert_array_equal(valid, [True, True, False, False])
        self.assertEqual(a[-1], 65534)
        self.assertTrue(quality[-1] & f.SPECIAL)

    def test_array_parser_does_not_silently_truncate(self):
        a = f.parse_array("3.1,bad,3.3")
        self.assertEqual(len(a), 3)
        self.assertTrue(np.isnan(a[1]))
        _, flags = f.parse_array_with_flags("3.1,bad,,3.3")
        self.assertEqual(flags[1], f.PARSE)
        self.assertEqual(flags[2], f.MISSING)

    def test_robust_shared_scale_and_constant_fallback(self):
        s = f.robust_stats([np.array([1., 2., 3., 4.])])
        self.assertEqual(s["center"], 2.5)
        self.assertEqual(s["iqr"], 1.5)
        self.assertGreater(s["scale"], 0)
        c = f.robust_stats([np.full(10, 3.2)])
        self.assertTrue(c["constant"])
        self.assertGreater(c["scale"], 0)
        self.assertFalse(c["available"])

        json.dumps(f.stats_from_values(np.array([3.1, 3.2, 3.3], np.float32)), allow_nan=False)

    def test_direct_pack_voltage_mask_closes_its_cell_sources(self):
        ep = episode()
        ep["pack_voltage_dependency"] = np.array("direct")
        available = len(f.SCALAR_NAMES)+4+2
        seed = next(s for s in range(100) if 0 in np.random.default_rng(s).choice(available, 2, replace=False))
        inputs, labels = f.make_input(ep, 0, 30, scaler(), "point", fraction=.1, seed=seed)
        self.assertTrue(labels["scalar"]["target_mask"][-1, 0])
        self.assertFalse(inputs["cell_visible"][-1].any())

    def test_unknown_target_field_is_not_fake_zero_observation(self):
        s = scaler()
        s["fields"]["cell"]["available"] = False
        a, _ = f.make_input(episode(), 0, 30, s)
        self.assertFalse(a["cell_visible"].any())
        self.assertTrue(a["cell_exists"].all())

    def test_independent_window_spans_do_not_overlap(self):
        ep = episode(n=1001)
        meta = {"exclude_from_tasks": False}
        windows = list(f.make_windows(ep, f.align_episode(ep), "e", "v", meta, settings()))
        previous = -1
        for w in windows:
            if w["independent_window"]:
                self.assertGreater(w["span_start_ns"], previous)
                previous = w["span_end_ns"]
        self.assertGreater(len(windows), 0)

    def test_split_vehicle_and_pack_alias_overlap_rejected(self):
        meta = {str(i): {"pack_group": "same" if i<3 else "other"} for i in [1, 2, 3]}
        inv = {str(i): {"sha256": str(i)} for i in [1, 2, 3]}
        split = {"scope": "development", "source": ["1"], "validation": ["2"], "target": ["3"]}
        with self.assertRaises(ValueError): f.verified_split(split, meta, inv, f.default_protocol())
        split["target"] = ["1"]
        with self.assertRaises(ValueError): f.verified_split(split, meta, inv, f.default_protocol())

    def test_output_cannot_pollute_code_directory(self):
        with self.assertRaises(ValueError): f.safe_output(Path(f.__file__).parent / "test_outputs")

    def test_actual_csv_pipeline_audits_and_splits(self):
        with tempfile.TemporaryDirectory(prefix="coral_test_") as tmp:
            root = Path(tmp)
            inp, out = root / "input", root / "output"
            inp.mkdir()
            rows = []
            for second in [0, 10, 20, 200, 210, 220]:
                rows.append({"timestamp": f"2023-11-01 00:{second//60:02d}:{second%60:02d}",
                             "total_voltage": 320, "total_current": 1, "SOC": 50, "vehicle_speed": 0,
                             "vehicle_status": 1, "charging_status": 3, "operating_mode": 1,
                             "motor_speed": 10, "motor_torque": 2, "maximum_temperature": 30, "minimum_temperature": 29,
                             "cell_volt_string": "3.2,3.21,3.22,3.23", "temp_string": "29,30",
                             "highest_alarm_level": 2})
            rows.insert(2, dict(rows[1]))
            conflict = dict(rows[2]); conflict["SOC"] = 51
            rows.insert(3, conflict)
            rows[-1]["cell_volt_string"] = "3.2,3.21"
            pd.DataFrame(rows).to_csv(inp / "vehicle.csv", index=False)
            f.write_csv(root / "metadata.csv", [{"vehicle_id": "vehicle", "cell_count": 4, "probe_count": 2}], ["vehicle_id", "cell_count", "probe_count"])
            original_hash = f.sha256(inp / "vehicle.csv")
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(out), "--metadata-file", str(root / "metadata.csv")])
            with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            inventory = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(inventory["identical_duplicates_removed"], 1)
            self.assertEqual(inventory["timestamp_conflict_rows"], 2)
            self.assertEqual(inventory["array_mismatch_rows"], 1)
            self.assertEqual(inventory["archives"], 1)
            self.assertEqual(f.sha256(inp / "vehicle.csv"), original_hash)
            episodes = pd.read_csv(out / "episodes.csv")
            self.assertGreaterEqual(len(episodes), 3)
            self.assertFalse(json.loads((out / "run_manifest.json").read_text(encoding="utf-8-sig"))["normalizer_fitted"])

    def test_xlsx_and_csv_produce_same_windows_and_source_scales(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            rows = operating_data_rows()
            csv_input, excel_input = root / "csv_input", root / "excel_input"
            csv_input.mkdir(); excel_input.mkdir()
            pd.DataFrame(rows).to_csv(csv_input / "1 (1).csv", index=False)
            excel_rows = copy.deepcopy(rows)
            for i in range(0, len(excel_rows), 2):
                excel_rows[i]["timestamp"] = pd.Timestamp(excel_rows[i]["timestamp"]).to_pydatetime()
            excel_rows.insert(10, None)
            path = excel_input / "1 (1).xlsx"
            write_test_workbook(path, excel_rows)
            digest = f.sha256(path)
            (excel_input / "~$1 (1).xlsx").write_bytes(b"not a vehicle workbook")
            outputs = []
            for input_dir, extension in [(csv_input, "csv"), (excel_input, "xlsx")]:
                out = root / (extension + "_output")
                args = f.parser().parse_args(["prepare", "--input-dir", str(input_dir),
                                             "--output-dir", str(out), "--input-format", extension])
                with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
                outputs.append(out)
            a, b = outputs
            pd.testing.assert_frame_equal(pd.read_csv(a / "windows.csv"), pd.read_csv(b / "windows.csv"))
            self.assertGreater(len(pd.read_csv(b / "windows.csv")), 0)
            csv_ep = f.open_episode(next((a / "episodes").rglob("*.npz")))
            excel_ep = f.open_episode(next((b / "episodes").rglob("*.npz")))
            for key in csv_ep:
                if key != "raw_row" and "source_" not in key:
                    np.testing.assert_array_equal(csv_ep[key], excel_ep[key], err_msg=key)
            self.assertEqual(f.source_reference(csv_ep, "scalar", 0, 0), ("", 1))
            self.assertEqual(f.source_reference(excel_ep, "scalar", 0, 0), ("Vehicle", 2))
            np.testing.assert_array_equal(excel_ep["raw_row"], np.r_[np.arange(2, 12), np.arange(13, 84)])
            self.assertEqual(f.sha256(path), digest)
            inventory = json.loads((b / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(inventory["vehicle_id"], "1 (1)")
            self.assertEqual(inventory["input_format"], "xlsx")
            self.assertEqual(inventory["sheet_name"], "Vehicle")
            self.assertEqual(inventory["blank_rows_ignored"], 1)
            self.assertEqual(inventory["raw_row_convention"], "worksheet_row_1_based")
            manifest = json.loads((b / "run_manifest.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(manifest["ignored_excel_lock_files"], ["~$1 (1).xlsx"])
            self.assertFalse(manifest["normalizer_fitted"])
            with contextlib.redirect_stdout(io.StringIO()):
                csv_scale = f.fit_scaler(a, ["1 (1)"], f.default_protocol(), a)
                excel_scale = f.fit_scaler(b, ["1 (1)"], f.default_protocol(), b)
            self.assertEqual(csv_scale, excel_scale)

    def test_xlsx_discovery_is_case_insensitive_and_ignores_lock_files(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            (root / "1 (1).XLSX").touch()
            (root / "~$1 (1).xlsx").touch()
            (root / "other.csv").touch()
            files, ignored = f.discover_vehicle_files(root, "xlsx")
            self.assertEqual([p.name for p in files], ["1 (1).XLSX"])
            self.assertEqual(ignored, ["~$1 (1).xlsx"])

    def test_same_vehicle_csv_and_xlsx_copies_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            inp = root / "input"; inp.mkdir()
            (inp / "1 (1).csv").touch(); (inp / "1 (1).xlsx").touch()
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(root / "out")])
            with self.assertRaisesRegex(ValueError, "duplicate vehicle file"): f.prepare(args)
            self.assertFalse((root / "out").exists())

    def test_xlsx_selects_data_sheet_instead_of_first_cover_sheet(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            path = Path(tmp) / "vehicle.xlsx"
            workbook = f.excel_reader().Workbook()
            workbook.active.title = "description"; workbook.active.append(["Vehicle notes"])
            sheet = workbook.create_sheet("Observations")
            sheet.append(["timestamp", "SOC"]); sheet.append([datetime(2023, 11, 1), 50])
            workbook.save(path); workbook.close()
            df, rows, source = f.read_vehicle_table(path, f.default_protocol(), settings())
            self.assertEqual(source["sheet_name"], "Observations")
            self.assertEqual(int(df.SOC.iloc[0]), 50)
            self.assertEqual(rows.tolist(), [2])

    def test_xlsx_multiple_data_sheets_require_explicit_selection(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            path = Path(tmp) / "vehicle.xlsx"
            workbook = f.excel_reader().Workbook()
            for i, name in enumerate(["first half", "second half"]):
                sheet = workbook.active if i == 0 else workbook.create_sheet()
                sheet.title = name
                sheet.append(["timestamp", "SOC"]); sheet.append([datetime(2023, 11, 1), 50+i])
            workbook.save(path); workbook.close()
            args = settings()
            with self.assertRaisesRegex(ValueError, "--sheet-name"): f.read_vehicle_table(path, f.default_protocol(), args)
            args.sheet_name = "second half"
            df, _, source = f.read_vehicle_table(path, f.default_protocol(), args)
            self.assertEqual(source["sheet_name"], "second half")
            self.assertEqual(int(df.SOC.iloc[0]), 51)

    def test_xlsx_header_offset_keeps_actual_worksheet_rows(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            path = Path(tmp) / "vehicle.xlsx"
            write_test_workbook(path, operating_data_rows(2), header_row=3)
            args = settings(); args.excel_header_row = 3
            df, rows, source = f.read_vehicle_table(path, f.default_protocol(), args)
            self.assertEqual(len(df), 2)
            self.assertEqual(rows.tolist(), [4, 5])
            self.assertEqual(source["header_row"], 3)

    def test_xlsx_duplicate_headers_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            path = Path(tmp) / "vehicle.xlsx"
            workbook = f.excel_reader().Workbook()
            workbook.active.append(["timestamp", "SOC", "SOC"])
            workbook.active.append([datetime(2023, 11, 1), 50, 90])
            workbook.save(path); workbook.close()
            with self.assertRaisesRegex(ValueError, "duplicate.*column"): f.read_vehicle_table(path, f.default_protocol(), settings())

    def test_xlsx_numeric_time_needs_explicit_encoding_and_respects_epoch(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            for epoch in [datetime(1899, 12, 30), datetime(1904, 1, 1)]:
                with self.subTest(epoch=epoch):
                    path = Path(tmp) / "vehicle.xlsx"
                    expected = datetime(2023, 11, 1, 0, 0, 10)
                    serial = (expected - epoch).total_seconds() / 86400
                    write_test_workbook(path, [{"timestamp": serial, "SOC": 50}], epoch=epoch)
                    args = settings()
                    df, rows, source = f.read_vehicle_table(path, f.default_protocol(), args)
                    with self.assertRaisesRegex(ValueError, "--excel-time-encoding serial"):
                        f.source_timestamps(df["timestamp"], source, rows, args)
                    args.excel_time_encoding = "serial"
                    parsed = f.source_timestamps(df["timestamp"], source, rows, args)
                    self.assertEqual(parsed.iloc[0], pd.Timestamp(expected))

    def test_xlsx_formulas_are_not_silently_used_as_observations(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            path = Path(tmp) / "vehicle.xlsx"
            write_test_workbook(path, [{"timestamp": datetime(2023, 11, 1), "SOC": "=1+2"}])
            digest = f.sha256(path)
            with self.assertRaisesRegex(ValueError, "B2.*formula"): f.read_vehicle_table(path, f.default_protocol(), settings())
            self.assertEqual(f.sha256(path), digest)

    def test_xlsx_bad_declared_dimensions_do_not_truncate_data(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            original, path = root / "original.xlsx", root / "vehicle.xlsx"
            write_test_workbook(original, operating_data_rows(3))
            with zipfile.ZipFile(original) as source, zipfile.ZipFile(path, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == "xl/worksheets/sheet1.xml":
                        data = re.sub(rb'<dimension ref="[^"]+"', b'<dimension ref="A1:A1"', data)
                    target.writestr(name, data)
            df, rows, _ = f.read_vehicle_table(path, f.default_protocol(), settings())
            self.assertEqual(len(df), 3)
            self.assertIn("cell_volt_string", df)
            self.assertEqual(rows.tolist(), [2, 3, 4])

    def test_xlsx_multiple_vehicle_identities_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            inp = root / "input"; inp.mkdir()
            rows = operating_data_rows(2)
            rows[0]["VIN"], rows[1]["VIN"] = "vehicle_a", "vehicle_b"
            write_test_workbook(inp / "vehicle.xlsx", rows)
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(root / "out")])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "multiple vehicle identities"):
                f.prepare(args)

    def test_xlsx_invalid_timestamp_audit_uses_physical_row(self):
        with tempfile.TemporaryDirectory(prefix="coral_excel_test_") as tmp:
            root = Path(tmp)
            inp = root / "input"; inp.mkdir()
            rows = operating_data_rows(3)
            rows[1]["timestamp"] = "bad-time"
            write_test_workbook(inp / "vehicle.xlsx", [rows[0], None, rows[1], rows[2]])
            out = root / "out"
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(out)])
            with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            events = pd.read_csv(out / "quality_events.csv")
            self.assertEqual(events.loc[events.reason == "invalid_timestamp", "raw_row"].tolist(), [4])
            archive = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertEqual(archive["raw_row"].tolist(), [2, 5])

    def test_three_sheets_restore_fields_and_preserve_source_rows(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            out = prepare_three_sheet(Path(tmp), three_sheet_rows(), duplicate_nonmodel_header=True)
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(info["input_rows"], 243)
            self.assertEqual(info["merged_event_rows"], 81)
            self.assertEqual(info["absent_columns"], [])
            self.assertEqual(info["sheet_inventory"][0]["duplicate_nonmodel_headers"], ["fuel_consumption_rate"])
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertEqual(ep["cell_values"].shape, (81, 4))
            self.assertEqual(ep["motor_ids"].tolist(), ["1"])
            self.assertEqual(f.source_reference(ep, "motor", 0, 0), ("Motor", 2))
            self.assertEqual(f.source_reference(ep, "cell", 0, 0), ("Energy storage", 2))
            y = f.prediction_target(ep, int(ep["raw_time_ns"][0]), 20, 0)
            self.assertEqual(y["motor"]["source_sheet"][0], "Motor")
            self.assertEqual(y["cell"]["source_row"][0], 4)
            with contextlib.redirect_stdout(io.StringIO()): actual = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            expected = f.robust_stats([np.concatenate([f.parse_array(r["cell_volt_string"]) for r in operating_data_rows()])])
            self.assertEqual(actual["fields"]["cell"]["count"], 324)
            self.assertEqual(actual["fields"]["cell"]["center"], expected["center"])
            self.assertEqual(actual["fields"]["cell"]["iqr"], expected["iqr"])

    def test_three_sheet_asynchronous_events_do_not_copy_observations(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            tables = three_sheet_rows(4)
            tables["Energy storage"] = tables["Energy storage"][::2]
            motor = tables["Motor"][::2]
            for row in motor: row["timestamp"] = str(pd.Timestamp(row["timestamp"]) + pd.Timedelta(seconds=5))
            tables["Motor"] = motor
            out = prepare_three_sheet(Path(tmp), tables)
            records = pd.read_csv(out / "episodes.csv")
            self.assertEqual(int(records.raw_rows.sum()), 6)
            archives = [f.open_episode(out / file) for file in records.file.unique()]
            self.assertEqual(sum(int(ep["cell_valid"].sum()) for ep in archives), 8)
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["cell"]["count"], 8)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 2)
            episode_row = next(records.loc[records.motor_count == 1].itertuples())
            ep = f.open_episode(out / episode_row.file)
            aligned = f.align_episode(f.slice_episode(ep, episode_row))
            self.assertTrue(aligned["cell"]["carried"][-1].all())
            self.assertFalse(aligned["cell"]["original"][-1].any())

    def test_three_sheet_future_change_at_raw_workbook_does_not_change_past_input(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            root = Path(tmp)
            tables = three_sheet_rows(4)
            altered = copy.deepcopy(tables)
            for row in altered["Energy storage"][2:]:
                row["cell_voltages"] = "9,8,7,6"
                row["probe_temperatures"] = "100,200"
            a = prepare_three_sheet(root / "a", tables)
            b = prepare_three_sheet(root / "b", altered)
            ep_a = f.open_episode(next((a / "episodes").rglob("*.npz")))
            ep_b = f.open_episode(next((b / "episodes").rglob("*.npz")))
            ep_a = f.slice_episode(ep_a, next(pd.read_csv(a / "episodes.csv").itertuples()))
            ep_b = f.slice_episode(ep_b, next(pd.read_csv(b / "episodes.csv").itertuples()))
            x, _ = f.make_input(ep_a, 0, 1, scaler())
            y, _ = f.make_input(ep_b, 0, 1, scaler())
            self.assertInputsEqual(x, y)

    def test_three_sheet_conflict_masks_only_its_source_fields(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            tables = three_sheet_rows(3)
            conflict = dict(tables["Motor"][1]); conflict["motor_rpm"] = 999
            tables["Motor"].append(conflict)
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["motor_valid"][1, 0])
            self.assertTrue(ep["scalar_valid"][1, f.SCALAR_NAMES.index("soc")])
            self.assertTrue(ep["cell_valid"][1].all())
            events = pd.read_csv(out / "quality_events.csv")
            conflicted = events.loc[events.reason == "timestamp_conflict"]
            self.assertEqual(set(conflicted.source_sheet), {"Motor"})
            self.assertEqual(set(conflicted.source_row), {3, 5})

    def test_three_sheet_duplicate_does_not_double_source_count(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            tables = three_sheet_rows(3)
            tables["Energy storage"].append(dict(tables["Energy storage"][0]))
            out = prepare_three_sheet(Path(tmp), tables)
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["cell"]["count"], 12)
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(info["identical_duplicates_removed"], 1)

    def test_three_sheet_second_pack_excludes_storage_from_current_time(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            tables = three_sheet_rows(3)
            tables["Energy storage"][1]["storage_index"] = 2
            out = prepare_three_sheet(Path(tmp), tables)
            rows = list(pd.read_csv(out / "episodes.csv").itertuples())
            self.assertEqual([(r.cell_count, r.probe_count, r.raw_rows) for r in rows], [(4, 2, 1), (0, 0, 2)])
            for row in rows:
                ep = f.slice_episode(f.open_episode(out / row.file), row)
                self.assertTrue(ep["motor_valid"].all())
                self.assertTrue(ep["scalar_valid"][:, f.SCALAR_NAMES.index("soc")].all())
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["cell"]["count"], 4)
            self.assertEqual(stats["fields"]["probe"]["count"], 2)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 3)
            audit = pd.read_csv(out / "audit/1 (1)_source_rows.csv", dtype={"component_id": str})
            excluded = audit.loc[audit.reason.str.contains("multiple_storage", na=False)]
            self.assertEqual(set(excluded.source_row), {3, 4})
            self.assertEqual(set(excluded.component_id.astype(str)), {"1", "2"})

    def test_three_storage_subsystems_keep_system_windows_without_array_supervision(self):
        with tempfile.TemporaryDirectory(prefix="coral_storage_test_") as tmp:
            tables = multi_motor_rows(n=121)
            storage = []
            for row in tables["Energy storage"]:
                for component in (1, 2, 3):
                    item = dict(row, storage_index=component)
                    item.update(cell_count=component*2, frame_cell_count=component*2,
                                cell_voltages=",".join([str(1000*component)]*(component*2)),
                                temperature_probe_count=component,
                                probe_temperatures=",".join([str(1000*component)]*component))
                    storage.append(item)
            tables["Energy storage"] = storage
            out = prepare_three_sheet(Path(tmp), tables)
            episodes = pd.read_csv(out / "episodes.csv")
            self.assertEqual(len(episodes), 1)
            row = next(episodes.itertuples())
            ep = f.slice_episode(f.open_episode(out / row.file), row)
            self.assertEqual(ep["cell_values"].shape, (121, 0))
            self.assertEqual(ep["probe_values"].shape, (121, 0))
            self.assertTrue(ep["motor_valid"].all())
            self.assertTrue(ep["category_valid"].all())
            windows = pd.read_csv(out / "windows.csv")
            self.assertGreater(len(windows), 0)
            self.assertTrue(windows.A_system.all())
            self.assertFalse(windows[["A_cell", "B_cell", "C_candidate"]].to_numpy().any())
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            for field in ("cell", "probe", "cell_relative", "cell_spread", "probe_mean"):
                self.assertEqual(stats["fields"][field]["count"], 0)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 242)
            self.assertEqual(stats["fields"]["soc"]["count"], 121)
            target = f.prediction_target(ep, int(ep["raw_time_ns"][0]), 20, 0)
            self.assertFalse(target["cell"]["valid"].any())
            self.assertFalse(target["probe"]["valid"].any())
            self.assertTrue(target["motor"]["valid"].all())
            self.assertTrue(f.check_window_counterfactuals(ep, 0, 30, scaler())["motor_permutation"])
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            sheet = next(s for s in info["sheet_inventory"] if s["sheet_name"] == "Energy storage")
            self.assertEqual(sheet["component_ids"], ["1", "2", "3"])
            self.assertEqual(sheet["storage_screening"]["multiple_storage_excluded_timepoints"], 121)
            audit = pd.read_csv(out / "audit/1 (1)_source_rows.csv")
            excluded = audit.loc[audit.reason.str.contains("multiple_storage", na=False)]
            self.assertEqual(len(excluded), 363)
            self.assertEqual(set(excluded.source_row), set(range(2, 365)))

    def test_future_storage_identity_does_not_change_prefix_input(self):
        with tempfile.TemporaryDirectory(prefix="coral_storage_test_") as tmp:
            root = Path(tmp)
            original = three_sheet_rows(n=81)
            altered = copy.deepcopy(original)
            for row in altered["Energy storage"][60:]:
                row.update(storage_index=2, cell_voltages="900,800,700,600")
            a = prepare_three_sheet(root / "a", original)
            b = prepare_three_sheet(root / "b", altered)
            eps = []
            for out in (a, b):
                row = next(pd.read_csv(out / "episodes.csv").itertuples())
                eps.append(f.slice_episode(f.open_episode(out / row.file), row))
            x, _ = f.make_input(eps[0], 0, 30, scaler())
            y, _ = f.make_input(eps[1], 0, 30, scaler())
            self.assertInputsEqual(x, y)
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(b, ["1 (1)"], f.default_protocol(), b)
            self.assertEqual(stats["fields"]["cell"]["count"], 60*4)
            self.assertEqual(stats["fields"]["probe"]["count"], 60*2)

    def test_multiple_storage_is_not_reenabled_by_physical_metadata(self):
        with tempfile.TemporaryDirectory(prefix="coral_storage_test_") as tmp:
            tables = three_sheet_rows(n=81)
            tables["Energy storage"] = [dict(row, storage_index=component)
                for row in tables["Energy storage"] for component in (1, 2)]
            out = prepare_three_sheet(Path(tmp), tables, metadata={"cell_count": 4, "probe_count": 2})
            rows = list(pd.read_csv(out / "episodes.csv").itertuples())
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0].cell_count, rows[0].probe_count, rows[0].raw_rows), (0, 0, 81))
            windows = pd.read_csv(out / "windows.csv")
            self.assertGreater(len(windows), 0)
            self.assertTrue(windows.A_system.all())

    def test_same_time_storage_subsystem_order_does_not_select_first_pack(self):
        with tempfile.TemporaryDirectory(prefix="coral_storage_test_") as tmp:
            root = Path(tmp)
            tables = three_sheet_rows(n=3)
            tables["Energy storage"] = [dict(row, storage_index=component)
                for row in tables["Energy storage"] for component in (1, 2, 3)]
            reversed_tables = copy.deepcopy(tables)
            reversed_tables["Energy storage"].reverse()
            inputs = []
            for name, data in (("a", tables), ("b", reversed_tables)):
                out = prepare_three_sheet(root / name, data)
                row = next(pd.read_csv(out / "episodes.csv").itertuples())
                ep = f.slice_episode(f.open_episode(out / row.file), row)
                self.assertEqual(ep["cell_values"].shape[1], 0)
                self.assertEqual(ep["probe_values"].shape[1], 0)
                inputs.append(f.make_input(ep, 0, 1, scaler())[0])
            self.assertInputsEqual(*inputs)

    def test_three_sheet_declared_count_does_not_infer_shape_from_bad_array(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            tables = three_sheet_rows(2)
            tables["Energy storage"][0]["cell_voltages"] = "3.2,3.3"
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertEqual(ep["cell_values"].shape[1], 4)
            self.assertFalse(ep["cell_valid"][0].any())
            self.assertTrue((ep["cell_quality"][0] & f.LENGTH).all())

    def test_three_sheet_source_row_file_modification_is_detected(self):
        with tempfile.TemporaryDirectory(prefix="coral_three_test_") as tmp:
            out = prepare_three_sheet(Path(tmp), three_sheet_rows(2))
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            (out / info["source_reference_file"]).write_text("modified", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance file modified"): f.verify_data(out)

    def test_multi_motor_simultaneous_rows_preserve_entities_labels_and_scale(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows()
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertEqual(ep["motor_ids"].tolist(), ["1", "2"])
            self.assertEqual(ep["motor_values"].shape, (81, 4))
            np.testing.assert_allclose(ep["motor_values"][0], [10, 2, 110, 7])
            self.assertTrue(ep["motor_valid"].all())
            self.assertEqual(f.source_reference(ep, "motor", 0, 0), ("Motor", 2))
            self.assertEqual(f.source_reference(ep, "motor", 0, 2), ("Motor", 3))
            self.assertFalse(ep["scalar_valid"][:, [f.SCALAR_NAMES.index(n) for n in f.MOTOR_FIELDS]].any())
            y = f.prediction_target(ep, int(ep["raw_time_ns"][0]), 20, 0)["motor"]
            self.assertEqual(y["component_id"].tolist(), ["1", "1", "2", "2"])
            self.assertEqual(y["source_row"].tolist(), [6, 6, 7, 7])
            np.testing.assert_allclose(y["values"], [12, 2.02, 112, 7.02])
            windows = pd.read_csv(out / "windows.csv").fillna("")
            self.assertTrue(windows.B_motor_fields.map(lambda x: len(x.split(";")) == 4).all())
            self.assertFalse(windows.B_scalar_fields.str.contains("motor").any())
            with contextlib.redirect_stdout(io.StringIO()): actual = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            speeds = np.asarray([r["motor_rpm"] for r in tables["Motor"]], np.float32)
            expected = f.robust_stats([speeds])
            self.assertEqual(actual["fields"]["motor_speed"]["count"], 162)
            self.assertEqual(actual["fields"]["motor_speed"]["center"], expected["center"])
            self.assertEqual(actual["fields"]["motor_speed"]["iqr"], expected["iqr"])
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(info["timestamp_conflict_rows"], 0)
            self.assertEqual(info["input_rows"], 324)

    def test_multi_motor_conflict_is_local_to_time_and_id(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows(3)
            conflict = dict(tables["Motor"][2]); conflict["motor_rpm"] = 999
            tables["Motor"].append(conflict)
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["motor_valid"][1, :2].any())
            self.assertTrue(ep["motor_valid"][1, 2:].all())
            self.assertTrue(ep["cell_valid"][1].all())
            self.assertTrue(ep["scalar_valid"][1, f.SCALAR_NAMES.index("soc")])
            events = pd.read_csv(out / "quality_events.csv", dtype={"component_id": str})
            affected = events.loc[events.reason == "timestamp_conflict"]
            self.assertEqual(set(affected.component_id), {"1"})
            self.assertEqual(set(affected.source_row), {4, 8})

    def test_multi_motor_identical_values_are_distinct_but_duplicate_rows_are_removed(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows(3)
            records = tables["Motor"]
            for i in range(0, len(records), 2):
                records[i+1].update({k: records[i][k] for k in ("motor_rpm", "motor_torque_nm")})
            records.append(dict(records[0]))
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertTrue(ep["motor_valid"].all())
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 6)
            info = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))[0]
            self.assertEqual(info["identical_duplicates_removed"], 1)

    def test_multi_motor_asynchronous_alignment_and_source_counts(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows(4)
            for row in tables["Motor"]:
                if row["motor_index"] == 2:
                    row["timestamp"] = str(pd.Timestamp(row["timestamp"])+pd.Timedelta(seconds=5))
            out = prepare_three_sheet(Path(tmp), tables)
            episodes = pd.read_csv(out / "episodes.csv")
            row = next(episodes.loc[episodes.motor_count == 2].itertuples())
            ep = f.slice_episode(f.open_episode(out / row.file), row)
            aligned = f.align_episode(ep)
            np.testing.assert_allclose(aligned["motor"]["values"][0], [11, 2.01, 110, 7])
            np.testing.assert_allclose(aligned["motor"]["age_seconds"][0], [0, 0, 5, 5])
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 8)
            self.assertEqual(stats["fields"]["motor_torque"]["count"], 8)

    def test_motor_first_appearance_in_future_does_not_change_past_input(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            root = Path(tmp)
            tables = three_sheet_rows()
            changed = copy.deepcopy(tables)
            for record in multi_motor_rows()["Motor"][81:]:
                if record["motor_index"] == 2: changed["Motor"].append(record)
            a = prepare_three_sheet(root / "a", tables)
            b = prepare_three_sheet(root / "b", changed)
            def first_episode(data):
                row = next(pd.read_csv(data / "episodes.csv").itertuples())
                return f.slice_episode(f.open_episode(data / row.file), row)
            ea, eb = first_episode(a), first_episode(b)
            self.assertEqual(eb["motor_ids"].tolist(), ["1"])
            x, _ = f.make_input(ea, 0, 30, scaler())
            y, _ = f.make_input(eb, 0, 30, scaler())
            self.assertInputsEqual(x, y)
            self.assertNotIn("motor_ids", x)

    def test_multi_motor_hidden_future_placeholder_and_permutation_checks(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            out = prepare_three_sheet(Path(tmp), multi_motor_rows())
            row = next(pd.read_csv(out / "episodes.csv").itertuples())
            ep = f.slice_episode(f.open_episode(out / row.file), row)
            result = f.check_window_counterfactuals(ep, 0, 30, scaler())
            self.assertTrue(result["motor_permutation"])
            x, y = f.make_input(ep, 0, 30, scaler(), "subsystem", subsystem="Motor")
            self.assertFalse(x["motor_visible"].any())
            self.assertTrue((x["motor_values"] == 0).all())
            self.assertEqual(int(y["motor"]["target_mask"].sum()), 124)

    def test_motor_identity_normalization_and_invalid_records_are_excluded(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows(2)
            tables["Motor"][1]["motor_index"] = "2.0"
            out = prepare_three_sheet(Path(tmp) / "normalized", tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertEqual(ep["motor_ids"].tolist(), ["1", "2"])
            for i, value in enumerate([None, 0, -1, 1.5, "unknown", 65534, 65535]):
                with self.subTest(value=value):
                    invalid = multi_motor_rows(2)
                    invalid["Motor"][0]["motor_index"] = value
                    out = prepare_three_sheet(Path(tmp) / str(i), invalid)
                    first = next(pd.read_csv(out / "episodes.csv").itertuples())
                    ep = f.slice_episode(f.open_episode(out / first.file), first)
                    self.assertEqual(ep["motor_ids"].tolist(), ["2"])
                    self.assertTrue(ep["motor_valid"].all())
                    self.assertTrue((ep["raw_motor_source_row"] == 3).all())
                    self.assertTrue(ep["cell_valid"].all())
                    self.assertTrue(ep["scalar_valid"][:, f.SCALAR_NAMES.index("soc")].all())
                    with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
                    self.assertEqual(stats["fields"]["motor_speed"]["count"], 3)
                    audit = pd.read_csv(out / "audit/1 (1)_source_rows.csv")
                    rejected = audit.loc[audit.reason == "invalid_motor_identity_excluded"]
                    self.assertEqual(rejected.source_row.tolist(), [2])

    def test_all_motor_ids_invalid_keep_other_fields_and_raw_time_union(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = three_sheet_rows(n=3)
            for row in tables["Motor"]:
                row["motor_index"] = None
                row["timestamp"] = str(pd.Timestamp(row["timestamp"]) + pd.Timedelta(seconds=5))
            out = prepare_three_sheet(Path(tmp), tables)
            row = next(pd.read_csv(out / "episodes.csv").itertuples())
            ep = f.slice_episode(f.open_episode(out / row.file), row)
            self.assertEqual(ep["motor_values"].shape, (6, 0))
            self.assertEqual(int(ep["cell_valid"].sum()), 12)
            self.assertEqual(int(ep["scalar_valid"][:, f.SCALAR_NAMES.index("soc")].sum()), 3)
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 0)
            self.assertEqual(stats["fields"]["cell"]["count"], 12)

    def test_vehicle_error_continues_and_partial_rows_never_enter_results(self):
        with tempfile.TemporaryDirectory(prefix="coral_continue_test_") as tmp:
            args = csv_population_args(Path(tmp))
            original = f.process_vehicle
            def partial_failure(path, vehicle, meta, protocol, parsed, out, *writers):
                if vehicle == "b":
                    writers[0].writerow({"episode_id": "uncommitted", "vehicle_id": vehicle})
                    writers[1].writerow({"window_id": "uncommitted", "vehicle_id": vehicle})
                    folder = out / "episodes" / vehicle; folder.mkdir()
                    (folder / "uncommitted.npz").write_bytes(b"partial")
                    raise ValueError("cannot reliably parse vehicle")
                return original(path, vehicle, meta, protocol, parsed, out, *writers)
            with patch.object(f, "process_vehicle", side_effect=partial_failure), contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            out = args.output_dir
            inventory = json.loads((out / "source_inventory.json").read_text(encoding="utf-8-sig"))
            self.assertEqual([r["vehicle_id"] for r in inventory], ["a", "c"])
            for file in ("episodes.csv", "windows.csv"):
                rows = pd.read_csv(out / file)
                self.assertEqual(set(rows.vehicle_id), {"a", "c"})
            self.assertEqual(pd.read_csv(out / "skipped_vehicles.csv").vehicle_id.tolist(), ["b"])
            self.assertFalse((out / "episodes/b").exists())
            self.assertFalse(any((out / ".work").iterdir()))
            run = json.loads((out / "run_manifest.json").read_text(encoding="utf-8-sig"))
            self.assertEqual((run["vehicle_count"], run["discovered_vehicle_count"], run["skipped_vehicle_count"]), (2, 3, 1))
            self.assertEqual(json.loads((out / "prepare_status.json").read_text(encoding="utf-8-sig"))["status"], "complete_with_skips")
            with patch.object(f, "process_vehicle", side_effect=AssertionError("checkpoint must not be reparsed")), contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            self.assertEqual(len(pd.read_csv(out / "skipped_vehicles.csv")), 1)

    def test_corrupt_workbook_is_skipped_and_next_vehicle_finishes(self):
        with tempfile.TemporaryDirectory(prefix="coral_continue_test_") as tmp:
            root = Path(tmp); inp = root / "input"; inp.mkdir()
            (inp / "a.xlsx").write_bytes(b"not a workbook")
            write_three_sheet_workbook(inp / "b.xlsx", three_sheet_rows(n=3))
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(root / "output"),
                                         "--input-format", "xlsx", "--excel-layout", "vehicle-sheets", "--resume"])
            with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            self.assertEqual(pd.read_csv(args.output_dir / "skipped_vehicles.csv").vehicle_id.tolist(), ["a"])
            inventory = json.loads((args.output_dir / "source_inventory.json").read_text(encoding="utf-8-sig"))
            self.assertEqual([r["vehicle_id"] for r in inventory], ["b"])

    def test_resume_after_interrupt_preserves_completed_vehicle_and_user_split(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            args = csv_population_args(Path(tmp)); original = f.process_vehicle
            def interrupt(path, vehicle, *rest):
                if vehicle == "b": raise KeyboardInterrupt()
                return original(path, vehicle, *rest)
            with patch.object(f, "process_vehicle", side_effect=interrupt), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt): f.prepare(args)
            out = args.output_dir
            archive = next((out / "episodes/a").glob("*.npz"))
            digest, modified = f.sha256(archive), archive.stat().st_mtime_ns
            with self.assertRaisesRegex(ValueError, "incomplete"): f.verify_data(out)
            called = []
            def tracking(path, vehicle, *rest):
                called.append(vehicle)
                return original(path, vehicle, *rest)
            with patch.object(f, "process_vehicle", side_effect=tracking), contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            self.assertEqual(called, ["b", "c"])
            self.assertEqual((f.sha256(archive), archive.stat().st_mtime_ns), (digest, modified))
            self.assertFalse((out / "FAILED.json").exists())
            split = {"scope": "development", "source": ["a"], "validation": ["b"], "target": ["c"]}
            f.dump_json(out / "split_template.json", split)
            first_rows = (out / "episodes.csv").read_bytes()
            with patch.object(f, "process_vehicle", side_effect=AssertionError("no need to reparse")), contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            self.assertEqual((out / "episodes.csv").read_bytes(), first_rows)
            self.assertEqual(json.loads((out / "split_template.json").read_text(encoding="utf-8-sig")), split)
            self.assertFalse(pd.read_csv(out / "episodes.csv").episode_id.duplicated().any())

    def test_resume_rejects_changed_arguments_raw_file_and_archive(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            for mode in ("arguments", "raw", "archive"):
                with self.subTest(mode=mode):
                    root = Path(tmp) / mode; root.mkdir()
                    args = csv_population_args(root, names=("a",))
                    with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
                    if mode == "arguments": args.carry_seconds += 10
                    elif mode == "raw":
                        raw = args.input_dir / "a.csv"; raw.write_bytes(raw.read_bytes() + b"\n")
                    else: next((args.output_dir / "episodes/a").glob("*.npz")).write_bytes(b"tampered")
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError): f.prepare(args)

    def test_resume_does_not_adopt_legacy_output_without_checkpoints(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            args = csv_population_args(Path(tmp), names=("a",)); args.output_dir.mkdir()
            legacy = args.output_dir / "episodes.csv"; legacy.write_text("legacy", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no per-vehicle checkpoints"): f.prepare(args)
            self.assertEqual(legacy.read_text(encoding="utf-8"), "legacy")

    def test_all_failed_vehicles_remain_audited_and_cannot_be_used(self):
        with tempfile.TemporaryDirectory(prefix="coral_continue_test_") as tmp:
            args = csv_population_args(Path(tmp), names=("a",))
            with patch.object(f, "process_vehicle", side_effect=ValueError("ineligible field")), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "no vehicles processed"): f.prepare(args)
            self.assertEqual(pd.read_csv(args.output_dir / "skipped_vehicles.csv").vehicle_id.tolist(), ["a"])
            self.assertTrue((args.output_dir / "FAILED.json").exists())
            with self.assertRaisesRegex(ValueError, "incomplete"): f.require_completed_prepare(args.output_dir)

    def test_resource_errors_preserve_checkpoint_instead_of_skipping_vehicle(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            for i, error in enumerate((OSError(28, "disk full"), MemoryError("memory full"))):
                root = Path(tmp) / str(i); root.mkdir()
                args = csv_population_args(root); original = f.process_vehicle
                def fatal(path, vehicle, *rest):
                    if vehicle == "b": raise error
                    return original(path, vehicle, *rest)
                with patch.object(f, "process_vehicle", side_effect=fatal), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(type(error)): f.prepare(args)
                self.assertTrue((args.output_dir / "checkpoints/a/status.json").exists())
                self.assertFalse((args.output_dir / "checkpoints/b/status.json").exists())
                self.assertEqual(len(pd.read_csv(args.output_dir / "skipped_vehicles.csv")), 0)
                with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
                self.assertEqual(json.loads((args.output_dir / "run_manifest.json").read_text(encoding="utf-8-sig"))["vehicle_count"], 3)

    def test_same_output_directory_has_only_one_prepare_writer(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            args = csv_population_args(Path(tmp), names=("a",)); args.output_dir.mkdir()
            with f.prepare_lock(args.output_dir):
                with self.assertRaisesRegex(ValueError, "preprocessing already running"): f.prepare(args)
            self.assertFalse((args.output_dir / "prepare_config.json").exists())

    def test_interrupt_during_checkpoint_commit_retries_only_uncommitted_vehicle(self):
        with tempfile.TemporaryDirectory(prefix="coral_resume_test_") as tmp:
            args = csv_population_args(Path(tmp))
            original_replace = f.os.replace
            def interrupt_commit(source, destination):
                if Path(destination).resolve() == args.output_dir.resolve() / "checkpoints/b": raise KeyboardInterrupt()
                return original_replace(source, destination)
            with patch.object(f.os, "replace", side_effect=interrupt_commit), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt): f.prepare(args)
            out = args.output_dir
            self.assertTrue((out / "episodes/b").exists())
            self.assertFalse((out / "checkpoints/b/status.json").exists())
            called = []; original = f.process_vehicle
            def tracking(path, vehicle, *rest):
                called.append(vehicle)
                return original(path, vehicle, *rest)
            with patch.object(f, "process_vehicle", side_effect=tracking), contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            self.assertEqual(called, ["b", "c"])
            self.assertTrue(any((out / ".interrupted").iterdir()))
            rows = pd.read_csv(out / "episodes.csv")
            self.assertEqual(set(rows.vehicle_id), {"a", "b", "c"})
            self.assertFalse(rows.episode_id.duplicated().any())
            self.assertEqual(f.verify_data(out)["status"], "passed")

    def test_motor_quality_flags_do_not_cross_entities(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            tables = multi_motor_rows(3)
            tables["Motor"][0]["motor_rpm"] = 65535
            tables["Motor"][2]["motor_torque_nm"] = "bad"
            tables["Motor"][4]["motor_rpm"] = None
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertTrue(ep["motor_quality"][0, 0] & f.SPECIAL)
            self.assertTrue(ep["motor_quality"][1, 1] & f.PARSE)
            self.assertTrue(ep["motor_quality"][2, 0] & f.MISSING)
            self.assertTrue(ep["motor_valid"][:, 2:].all())

    def test_motor_source_scaler_respects_registered_time_budget(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            out = prepare_three_sheet(Path(tmp), multi_motor_rows(4))
            row = next(pd.read_csv(out / "episodes.csv").itertuples())
            ep = f.open_episode(out / row.file)
            spans = {row.file: [(int(ep["raw_time_ns"][1]), int(ep["raw_time_ns"][2]))]}
            parts = list(f.source_field_parts(out, [row.file], "motor_speed", spans))
            np.testing.assert_allclose(parts[0], [11, 111, 12, 112])

    def test_motor_protocol_column_and_owner_are_explicit(self):
        with tempfile.TemporaryDirectory(prefix="coral_motors_test_") as tmp:
            root = Path(tmp)
            protocol = f.default_protocol()
            protocol["fields"]["motor_speed"]["column"] = "missing_column"
            with self.assertRaisesRegex(ValueError, "motor field specification"):
                prepare_three_sheet(root / "wrong", multi_motor_rows(2), protocol=protocol)
            tables = multi_motor_rows(2)
            for record in tables["Vehicle"]: record["motor_speed"] = 999
            with self.assertRaisesRegex(ValueError, "specify sheet in the protocol"):
                prepare_three_sheet(root / "ambiguous", tables)
            protocol = f.default_protocol()
            protocol["fields"]["motor_speed"].update(sheet="Motor", scale=2., offset=1.)
            out = prepare_three_sheet(root / "explicit", tables, protocol=protocol)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            np.testing.assert_allclose(ep["motor_values"][0, [0, 2]], [21, 221])

    def test_noncomplete_cell_frame_is_excluded_without_dropping_vehicle(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = multi_motor_rows(3)
            row = tables["Energy storage"][0]
            row.update(first_cell_index=2, frame_cell_count=2, cell_voltages="3.3,3.4")
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["cell_valid"][0].any())
            self.assertTrue(ep["cell_valid"][1:].all())
            self.assertTrue(ep["probe_valid"].all())
            self.assertTrue(ep["motor_valid"].all())
            self.assertTrue(ep["scalar_valid"][:, f.SCALAR_NAMES.index("soc")].all())
            events = pd.read_csv(out / "quality_events.csv")
            rejected = events.loc[events.reason == "noncomplete_cell_frame_excluded"]
            self.assertEqual(rejected.source_row.tolist(), [2])
            details = json.loads(rejected.iloc[0].detail)
            self.assertEqual(details["frame_count"], "2")
            self.assertEqual(details["cell_array_length"], 2)

    def test_all_cell_frames_rejected_still_supports_system_tasks(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = multi_motor_rows()
            for row in tables["Energy storage"]:
                row.update(frame_cell_count=2, cell_voltages="3.2,3.3")
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["cell_valid"].any())
            self.assertTrue(ep["probe_valid"].all())
            windows = pd.read_csv(out / "windows.csv")
            self.assertGreater(len(windows), 0)
            self.assertTrue(windows.A_system.map(f.truth).all())
            for task in ("A_cell", "B_cell", "C_candidate"): self.assertFalse(windows[task].map(f.truth).any())
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["cell"]["count"], 0)
            self.assertEqual(stats["fields"]["motor_speed"]["count"], 162)
            prediction = f.prediction_target(ep, int(ep["raw_time_ns"][0]), 20, 0)
            self.assertFalse(prediction["cell"]["valid"].any())
            self.assertTrue(prediction["motor"]["valid"].all())

    def test_invalid_cell_declarations_do_not_infer_from_payload_or_future(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            for i, value in enumerate([None, "bad", -1, 1.5, 65535]):
                with self.subTest(value=value):
                    tables = three_sheet_rows(3)
                    tables["Energy storage"][0]["cell_count"] = value
                    out = prepare_three_sheet(Path(tmp) / str(i), tables)
                    first = next(pd.read_csv(out / "episodes.csv").itertuples())
                    ep = f.slice_episode(f.open_episode(out / first.file), first)
                    self.assertEqual(ep["cell_values"].shape[1], 0)
                    self.assertTrue(ep["probe_valid"].all())
                    self.assertTrue(ep["scalar_valid"][:, f.SCALAR_NAMES.index("soc")].all())
                    self.assertEqual(first.cell_count, 0)

    def test_bad_probe_count_and_array_only_exclude_probe_field(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            for case in ("count", "length"):
                tables = three_sheet_rows(3)
                row = tables["Energy storage"][0]
                if case == "count": row["temperature_probe_count"] = "bad"
                else: row["probe_temperatures"] = "29"
                out = prepare_three_sheet(Path(tmp) / case, tables)
                first = next(pd.read_csv(out / "episodes.csv").itertuples())
                ep = f.slice_episode(f.open_episode(out / first.file), first)
                self.assertFalse(ep["probe_valid"][0].any())
                self.assertTrue(ep["cell_valid"][0].all())

    def test_same_time_partial_rows_are_not_auto_assembled_or_double_counted(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = three_sheet_rows(3)
            pieces = []
            for original in tables["Energy storage"]:
                voltage = original["cell_voltages"].split(",")
                for start in (1, 3):
                    row = dict(original)
                    row.update(first_cell_index=start, frame_cell_count=2,
                               cell_voltages=",".join(voltage[start-1:start+1]))
                    pieces.append(row)
            tables["Energy storage"] = pieces
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["cell_valid"].any())
            self.assertTrue(ep["probe_valid"].all())
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            self.assertEqual(stats["fields"]["cell"]["count"], 0)
            self.assertEqual(stats["fields"]["probe"]["count"], 6)

    def test_same_time_valid_complete_frame_retains_its_actual_source_row(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = three_sheet_rows(3)
            complete = dict(tables["Energy storage"][0])
            tables["Energy storage"][0].update(frame_cell_count=2, cell_voltages="3.2,3.3")
            tables["Energy storage"].append(complete)
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertTrue(ep["cell_valid"].all())
            self.assertEqual(f.source_reference(ep, "cell", 0, 0), ("Energy storage", 5))
            self.assertEqual(f.source_reference(ep, "probe", 0, 0), ("Energy storage", 2))

    def test_storage_conflict_only_masks_affected_array(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = three_sheet_rows(3)
            other = dict(tables["Energy storage"][0])
            other["cell_voltages"] = "9,8,7,6"
            tables["Energy storage"].append(other)
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertFalse(ep["cell_valid"][0].any())
            self.assertTrue(ep["probe_valid"].all())
            self.assertTrue(ep["motor_valid"].all())
            self.assertTrue((ep["cell_quality"][0] & f.CONFLICT).all())

    def test_screened_frames_do_not_enter_source_scale_and_counterfactuals_pass(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = multi_motor_rows()
            tables["Energy storage"][30].update(first_cell_index=2, cell_voltages="900,800,700,600")
            out = prepare_three_sheet(Path(tmp), tables)
            row = next(pd.read_csv(out / "episodes.csv").itertuples())
            ep = f.slice_episode(f.open_episode(out / row.file), row)
            self.assertTrue(f.check_window_counterfactuals(ep, 0, 30, scaler())["motor_permutation"])
            with contextlib.redirect_stdout(io.StringIO()): stats = f.fit_scaler(out, ["1 (1)"], f.default_protocol(), out)
            expected_values = np.concatenate([f.parse_array(row["cell_voltages"]) for i, row in enumerate(tables["Energy storage"]) if i != 30])
            expected = f.robust_stats([expected_values])
            self.assertEqual(stats["fields"]["cell"]["count"], 320)
            self.assertEqual(stats["fields"]["cell"]["center"], expected["center"])

    def test_vehicle_id_option_checks_only_requested_file(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            root = Path(tmp)
            inp = root / "input"; inp.mkdir()
            for name in ("1 (125)", "1 (1)"): write_three_sheet_workbook(inp / (name+".xlsx"), three_sheet_rows(3))
            args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(root / "output"),
                                         "--input-format", "xlsx", "--excel-layout", "vehicle-sheets", "--vehicle-id", "1 (125)"])
            with contextlib.redirect_stdout(io.StringIO()): f.prepare(args)
            inventory = json.loads((root / "output/source_inventory.json").read_text(encoding="utf-8-sig"))
            self.assertEqual([r["vehicle_id"] for r in inventory], ["1 (125)"])

    def test_storage_identity_normalization_and_bad_identity_record_exclusion(self):
        with tempfile.TemporaryDirectory(prefix="coral_screen_test_") as tmp:
            tables = three_sheet_rows(3)
            tables["Energy storage"][1]["storage_index"] = "1.0"
            tables["Energy storage"][2]["storage_index"] = -1
            out = prepare_three_sheet(Path(tmp), tables)
            ep = f.open_episode(next((out / "episodes").rglob("*.npz")))
            self.assertTrue(ep["cell_valid"][:2].all())
            self.assertFalse(ep["cell_valid"][2].any())
            self.assertFalse(ep["probe_valid"][2].any())
            self.assertTrue(ep["motor_valid"].all())

    def test_source_statistics_ignore_target_extremes(self):
        with tempfile.TemporaryDirectory(prefix="coral_scaler_test_") as tmp:
            data = Path(tmp)
            rows = []
            for v in ["source", "target"]:
                ep = episode(n=3)
                if v == "target": ep["cell_values"][:] = 1e9
                filename = f"{v}.npz"
                np.savez_compressed(data / filename, **ep)
                rows.append({"vehicle_id": v, "file": filename})
            pd.DataFrame(rows).to_csv(data / "episodes.csv", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                a = f.fit_scaler(data, ["source"], f.default_protocol(), data)
            np.testing.assert_allclose(a["fields"]["cell"]["center"], 3.215, atol=1e-6)
            ep = episode(n=3); ep["cell_values"][:] = -1e9
            np.savez_compressed(data / "target.npz", **ep)
            with contextlib.redirect_stdout(io.StringIO()):
                b = f.fit_scaler(data, ["source"], f.default_protocol(), data)
            self.assertEqual(a, b)
            self.assertFalse(any(data.glob("coral_source_stats_*")))

    def test_registered_source_budget_excludes_unused_history(self):
        with tempfile.TemporaryDirectory(prefix="coral_budget_test_") as tmp:
            data = Path(tmp)
            ep = episode(n=10)
            ep["scalar_values"][5:, 0] = 10000
            np.savez_compressed(data / "source.npz", **ep)
            allowed = {"source.npz": [(0, 40*10**9)]}
            parts = list(f.source_field_parts(data, ["source.npz"], "pack_voltage", allowed))
            self.assertEqual(sum(len(p) for p in parts), 5)
            self.assertEqual(f.robust_stats(parts)["center"], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
