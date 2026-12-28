#!/usr/bin/env python3
"""Summarize windows."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

TASKS = ("A_cell", "A_system", "B_cell", "B_scalar", "B_motor", "C_candidate")
REQUIRED = ("vehicle_id", "input_seconds", "horizon_seconds", "independent_window",
            "time_block", "A_cell", "A_system", "B_cell", "C_candidate",
            "B_scalar_fields", "B_motor_fields")
FIELDS = ("vehicle_id", "input_seconds", "horizon_seconds", "task", "candidate_windows",
          "independent_windows", "independent_time_blocks", "meets_development_coverage")


def boolean(value: str) -> bool:
    if value.lower() in {"true", "1"}: return True
    if value.lower() in {"false", "0"}: return False
    raise ValueError(f"invalid boolean {value!r}")


def summarize(windows_file: Path, inventory_file: Path, output_dir: Path) -> dict:
    windows_file, inventory_file, output_dir = (
        p.expanduser().resolve() for p in (windows_file, inventory_file, output_dir))
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("nonempty output directory. Choose a new directory")
    if windows_file.stat().st_size == 0: raise ValueError("windows.csv is an empty file")
    inventory_bytes = inventory_file.read_bytes()
    records = json.loads(inventory_bytes.decode("utf-8-sig"))
    inventory = {r["vehicle_id"]: r for r in records}
    if not records or len(inventory) != len(records): raise ValueError("empty vehicle manifest or duplicate IDs")
    before = windows_file.stat()
    digest = hashlib.sha256()
    completed, settings, totals = set(), {}, Counter()
    current, vehicle_rows, vehicle_counts, width_groups = None, 0, Counter(), {}
    rows_read, bytes_read = 0, 0
    started = time.monotonic()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    def decoded_lines(handle):
        nonlocal bytes_read
        for index, raw in enumerate(handle):
            digest.update(raw)
            bytes_read += len(raw)
            yield raw.decode("utf-8-sig" if index == 0 else "utf-8")

    with tempfile.TemporaryDirectory(prefix=".window_summary_", dir=output_dir.parent) as temp:
        stage = Path(temp)
        with (stage / "window_coverage_by_setting.csv").open("w", encoding="utf-8-sig", newline="") as result:
            writer = csv.DictWriter(result, fieldnames=FIELDS)
            writer.writeheader()

            def finish_vehicle():
                if current is None: return
                expected = inventory[current]
                if vehicle_rows != int(expected["windows"]):
                    raise ValueError(f"{current} window count mismatch. CSV={vehicle_rows}, manifest={expected['windows']}")
                for task in TASKS:
                    if vehicle_counts[task] != int(expected["task_candidate_windows"].get(task, 0)):
                        raise ValueError(f"{current} for {task} candidate count differs from vehicle manifest")
                for (history, horizon), tasks in sorted(width_groups.items()):
                    for task in TASKS:
                        count, independent, blocks = tasks[task]
                        meets = independent >= 40 and len(blocks) >= 3
                        writer.writerow({"vehicle_id": current, "input_seconds": history,
                            "horizon_seconds": horizon, "task": task, "candidate_windows": count,
                            "independent_windows": independent, "independent_time_blocks": len(blocks),
                            "meets_development_coverage": meets})
                        aggregate = settings.setdefault((history, horizon, task), Counter())
                        aggregate.update(candidate_windows=count, independent_windows=independent,
                            vehicles_with_candidates=int(count > 0),
                            vehicles_meeting_development_coverage=int(meets))
                completed.add(current)

            with windows_file.open("rb") as source:
                reader = csv.DictReader(decoded_lines(source), strict=True)
                if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                    raise ValueError("missing or duplicate CSV header")
                if set(REQUIRED) - set(reader.fieldnames):
                    raise ValueError(f"CSV missing fields {sorted(set(REQUIRED)-set(reader.fieldnames))}")
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError(f"CSV row {reader.line_num} incorrect field count")
                    vehicle = row["vehicle_id"]
                    if vehicle not in inventory: raise ValueError(f"unknown vehicle in window {vehicle!r}")
                    if vehicle != current:
                        finish_vehicle()
                        if vehicle in completed: raise ValueError(f"vehicle {vehicle} repeated in noncontiguous CSV rows")
                        current, vehicle_rows, vehicle_counts, width_groups = vehicle, 0, Counter(), {}
                    history, horizon, block = (int(row[k]) for k in ("input_seconds", "horizon_seconds", "time_block"))
                    if history <= 0 or horizon <= 0: raise ValueError("input and forecast spans must be positive")
                    independent = boolean(row["independent_window"])
                    active = {task: boolean(row[task]) for task in ("A_cell", "A_system", "B_cell", "C_candidate")}
                    active.update(B_scalar=bool(row["B_scalar_fields"]), B_motor=bool(row["B_motor_fields"]))
                    tasks = width_groups.setdefault((history, horizon), {task: [0, 0, set()] for task in TASKS})
                    for task, available in active.items():
                        if not available: continue
                        tasks[task][0] += 1
                        if independent:
                            tasks[task][1] += 1
                            tasks[task][2].add(block)
                        vehicle_counts[task] += 1
                        totals[task] += 1
                    vehicle_rows += 1
                    rows_read += 1
                    if rows_read % 250_000 == 0:
                        print(f"Read {rows_read:,} windows. Current vehicle {current} elapsed {time.monotonic()-started:.0f} seconds", flush=True)
            finish_vehicle()
        missing = sorted(set(inventory) - completed)
        if any(int(inventory[v]["windows"]) != 0 or
               any(int(n) != 0 for n in inventory[v]["task_candidate_windows"].values()) for v in missing):
            raise ValueError("CSV missing registered vehicles with windows")
        after = windows_file.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or bytes_read != before.st_size:
            raise ValueError("windows.csv changed during aggregation")
        report = {"status": "passed_summary_consistency", "windows_read": rows_read,
            "inventory_vehicles": len(inventory), "vehicles_with_windows": len(completed),
            "vehicles_without_windows": missing, "task_candidate_windows": {task: totals[task] for task in TASKS},
            "input_files": {"windows_file": str(windows_file), "windows_bytes": bytes_read,
                "windows_sha256": digest.hexdigest(), "inventory_file": str(inventory_file),
                "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest()},
            "settings": [{"input_seconds": history, "horizon_seconds": horizon, "task": task, **dict(counts)}
                for (history, horizon, task), counts in sorted(settings.items())],
            "coverage_rule": {"minimum_independent_windows": 40, "minimum_hour_blocks": 3,
                "applied_separately_to_each_input_horizon_and_task": True},
            "scope": "development_candidate_coverage_only",
            "notes": ["Counts use existing independent_window flags. Verify preprocessing separately.",
                "Keep independent counts separate for different horizons.",
                "Ranking candidates require verified resolution, nondegenerate labels and stable indices.",
                "Forecast coverage requires at least one field with a target.",
                "Verify configuration and pack identity separately."]}
        (stage / "window_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        output_dir.mkdir(exist_ok=True)
        for file in stage.iterdir(): shutil.move(str(file), str(output_dir / file.name))
    print(f"Completed {rows_read:,} windows, {len(completed)} vehicles with windows.\nSummary directory  {output_dir}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-file", type=Path, required=True)
    parser.add_argument("--inventory-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        summarize(args.windows_file, args.inventory_file, args.output_dir)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Aggregation failed. {exc}\n")


if __name__ == "__main__": main()
