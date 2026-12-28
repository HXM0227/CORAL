#!/usr/bin/env python3
"""Test summarize windows."""
import sys
sys.dont_write_bytecode = True

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import summarize_windows as f


def window(vehicle="1 (228)", history=300, block=1):
    return {"vehicle_id": vehicle, "input_seconds": str(history), "horizon_seconds": "60",
        "independent_window": "True", "time_block": str(block), "A_cell": "True",
        "A_system": "True", "B_cell": "True", "C_candidate": "True",
        "B_scalar_fields": "soc;speed", "B_motor_fields": "motor[1].motor_speed"}


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.windows, self.inventory, self.output = (self.root / p for p in ("windows.csv", "inventory.json", "summary"))

    def write(self, rows):
        with self.windows.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=f.REQUIRED)
            writer.writeheader(); writer.writerows(rows)
        records = {}
        for row in rows:
            record = records.setdefault(row["vehicle_id"], {"vehicle_id": row["vehicle_id"], "windows": 0,
                "task_candidate_windows": {task: 0 for task in f.TASKS}})
            record["windows"] += 1
            for task in f.TASKS:
                active = bool(row[task + "_fields"]) if task in {"B_scalar", "B_motor"} else row[task] == "True"
                record["task_candidate_windows"][task] += int(active)
        self.inventory.write_text(json.dumps(list(records.values())), encoding="utf-8")

    def run_summary(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return f.summarize(self.windows, self.inventory, self.output)

    def test_setting_boundaries_true_independence_and_zero_window_vehicle(self):
        rows = [window(block=i % 3) for i in range(40)] + [window(history=900, block=i % 3) for i in range(20)]
        carried = window(history=900); carried["independent_window"] = "False"; rows.append(carried)
        self.write(rows)
        inventory = json.loads(self.inventory.read_text())
        inventory.append({"vehicle_id": "Example EV (2)", "windows": 0, "task_candidate_windows": {task: 0 for task in f.TASKS}})
        self.inventory.write_text(json.dumps(inventory, ensure_ascii=False), encoding="utf-8")
        report = self.run_summary()
        self.assertEqual(report["windows_read"], 61)
        self.assertEqual(report["vehicles_without_windows"], ["Example EV (2)"])
        self.assertEqual(report["input_files"]["windows_sha256"], hashlib.sha256(self.windows.read_bytes()).hexdigest())
        with (self.output / "window_coverage_by_setting.csv").open(encoding="utf-8-sig", newline="") as h:
            summary = [r for r in csv.DictReader(h) if r["task"] == "A_cell"]
        self.assertEqual([r["vehicle_id"] for r in summary], ["1 (228)", "1 (228)"])
        self.assertEqual([r["independent_windows"] for r in summary], ["40", "20"])
        self.assertEqual([r["meets_development_coverage"] for r in summary], ["True", "False"])

    def test_inventory_mismatch_does_not_commit(self):
        self.write([window()])
        records = json.loads(self.inventory.read_text()); records[0]["windows"] = 2
        self.inventory.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "window count mismatch"): self.run_summary()
        self.assertFalse(self.output.exists())

    def test_noncontiguous_vehicle_does_not_commit(self):
        self.write([window(), window(vehicle="1 (2)"), window()])
        with self.assertRaisesRegex(ValueError, "window count mismatch|repeated"): self.run_summary()
        self.assertFalse(self.output.exists())

    def test_empty_and_truncated_files_do_not_commit(self):
        self.write([window()])
        self.windows.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty file"): self.run_summary()
        self.write([window()])
        with self.windows.open("a", encoding="utf-8") as h: h.write("1 (228),300\n")
        with self.assertRaisesRegex(ValueError, "incorrect field count"): self.run_summary()
        self.assertFalse(self.output.exists())

    def test_existing_result_not_overwritten(self):
        self.write([window()]); self.output.mkdir()
        original = self.output / "existing.json"; original.write_text("keep")
        with self.assertRaisesRegex(ValueError, "nonempty"): self.run_summary()
        self.assertEqual(original.read_text(), "keep")


if __name__ == "__main__": unittest.main()
