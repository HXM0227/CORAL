#!/usr/bin/env python3
"""Validate inputs."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import preprocess as f


def hashed_csv(path, digest):
    with path.open("rb") as source:
        def lines():
            for index, raw in enumerate(source):
                digest.update(raw)
                yield raw.decode("utf-8-sig" if index == 0 else "utf-8")
        reader = csv.DictReader(lines(), strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"missing or duplicate manifest header {path.name}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} row {reader.line_num}incorrect field count")
            yield row


def select_windows(data, inventory, vehicles, per_vehicle, expected_hash):
    positions = {v: set(np.linspace(0, int(inventory[v]["windows"])-1,
                 min(per_vehicle, int(inventory[v]["windows"])), dtype=int).tolist())
                 for v in vehicles if int(inventory[v]["windows"]) > 0}
    counts, samples, digest = Counter(), [], hashlib.sha256()
    for total, row in enumerate(hashed_csv(data / "windows.csv", digest), 1):
        vehicle = row["vehicle_id"]
        if vehicle not in inventory: raise ValueError(f"unknown vehicle in window {vehicle}")
        index = counts[vehicle]
        if index in positions.get(vehicle, ()):
            for key in ("input_index_start", "input_index_end", "input_end_ns", "horizon_seconds"):
                row[key] = int(row[key])
            samples.append(SimpleNamespace(**row))
        counts[vehicle] += 1
        if total % 250_000 == 0: print(f"Window manifest read {total:,} rows", flush=True)
    if digest.hexdigest() != expected_hash: raise ValueError("windows.csv differs from frozen run")
    if any(counts[v] != int(r["windows"]) for v, r in inventory.items()):
        raise ValueError("per-vehicle count differs from successful vehicle list")
    if len({w.window_id for w in samples}) != len(samples): raise ValueError("duplicate sampled window ID")
    return sorted(samples, key=lambda w: (w.vehicle_id, w.input_end_ns, w.window_id))


def select_episodes(data, samples, expected_hash):
    wanted = {w.episode_id for w in samples}
    lookup, digest = {}, hashlib.sha256()
    for row in hashed_csv(data / "episodes.csv", digest):
        if row["episode_id"] not in wanted: continue
        if row["episode_id"] in lookup: raise ValueError("duplicate sampled episode ID")
        for key in ("raw_offset_start", "raw_offset_end"): row[key] = int(row[key])
        lookup[row["episode_id"]] = SimpleNamespace(**row)
    if digest.hexdigest() != expected_hash: raise ValueError("episodes.csv differs from frozen run")
    if wanted - set(lookup): raise ValueError("sampled window references unknown episode")
    for window in samples:
        if lookup[window.episode_id].vehicle_id != window.vehicle_id:
            raise ValueError("window and episode vehicle IDs differ")
    return lookup


def check_labels(ep, window, scaler, settings):
    cutoff = window.input_end_ns
    if int(ep["grid_time_ns"][window.input_index_end]) != cutoff:
        raise ValueError("window input index differs from cutoff")
    prediction = f.prediction_target(ep, cutoff, window.horizon_seconds, settings["future_tolerance_seconds"])
    time_by_row = dict(zip(ep["raw_row"].tolist(), ep["raw_time_ns"].tolist()))
    groups = tuple(g for g in f.groups_for(ep) if g != "category")
    for group in groups:
        target = prediction[group]
        for row in target["raw_row"][target["valid"]]:
            if time_by_row[int(row)] <= cutoff: raise ValueError("forecast label must be a future observation")
    result = {"B_real_future_targets": sum(int(prediction[g]["valid"].sum()) for g in groups)}
    resolution = scaler["fields"]["cell"]["resolution"]
    if resolution is None:
        result["C_status"] = "source_resolution_unavailable"
        return result
    ranking = f.ranking_target(ep, cutoff, window.horizon_seconds, resolution,
                              settings["future_tolerance_seconds"], settings["min_future_fraction"],
                              settings["min_cell_fraction"])
    if "raw_rows" in ranking:
        if len(np.unique(ranking["raw_rows"])) != len(ranking["raw_rows"]):
            raise ValueError("ranking labels reuse raw observations")
        if np.any(ranking["raw_times_ns"] <= cutoff): raise ValueError("ranking labels include past observations")
    result["C_status"] = ranking["reason"]
    return result


def validate(data_dir, scaler_file, output_dir, windows_per_vehicle=3):
    if windows_per_vehicle <= 0: raise ValueError("windows per vehicle must be positive")
    data = data_dir.expanduser().resolve()
    f.require_completed_prepare(data)
    if not (data / "prepare_status.json").is_file(): raise ValueError("missing preprocessing completion state")
    run = json.loads((data / "run_manifest.json").read_text(encoding="utf-8-sig"))
    scaler = json.loads(scaler_file.read_text(encoding="utf-8-sig"))
    if run["version"] != f.VERSION or scaler["version"] != f.VERSION:
        raise ValueError("preprocessing, dataset and scaler mismatch")
    if f.sha256(Path(f.__file__)) != run["script_sha256"]:
        raise ValueError("preprocessing code differs from the dataset producer")
    for filename, key in (("protocol_used.json", "protocol_sha256"), ("metadata_used.csv", "metadata_sha256")):
        if f.sha256(data / filename) != run[key] or scaler[key] != run[key]:
            raise ValueError(f"{filename} differs from data or scaler version")
    inventory = f.checked_inventory(data, run)
    protocol = json.loads((data / "protocol_used.json").read_text(encoding="utf-8-sig"))
    f.verified_split(scaler["split"], f.load_metadata(data / "metadata_used.csv"), inventory, protocol)
    if set(scaler["source_vehicles"]) != set(scaler["split"]["source"]) or set(scaler["source_sha256"]) != set(scaler["source_vehicles"]):
        raise ValueError("scaler training vehicles differ from frozen split")
    for vehicle, digest in scaler["source_sha256"].items():
        if inventory[vehicle]["sha256"] != digest: raise ValueError("scaler source mismatch")
    vehicle_roles = {v: role for role in ("source", "validation", "target") for v in scaler["split"][role]}
    out = f.safe_output(output_dir, data)
    checks, global_error = [], None
    try:
        samples = select_windows(data, inventory, set(vehicle_roles), windows_per_vehicle, run["window_manifest_sha256"])
        if not samples: raise ValueError("no eligible windows for validation")
        lookup = select_episodes(data, samples, run["episode_manifest_sha256"])
        by_file = defaultdict(list)
        for window in samples: by_file[lookup[window.episode_id].file].append(window)
        for filename, selected in by_file.items():
            archive_path = (data / filename).resolve()
            if data not in archive_path.parents: raise ValueError("archive outside preprocessing directory")
            digests = {lookup[w.episode_id].sha256 for w in selected}
            if len(digests) != 1 or f.sha256(archive_path) not in digests:
                raise ValueError("archive version mismatch")
            archive = f.open_episode(archive_path)
            for window in selected:
                print(f"Checking {window.vehicle_id} / {window.window_id}", flush=True)
                record = {"vehicle_id": window.vehicle_id, "role": vehicle_roles[window.vehicle_id],
                          "window_id": window.window_id}
                ep = None
                try:
                    ep = f.slice_episode(archive, lookup[window.episode_id])
                    record.update(f.check_window_counterfactuals(ep, window.input_index_start, window.input_index_end, scaler))
                    record.update(check_labels(ep, window, scaler, run["settings"]))
                    record["status"] = "passed"
                except ValueError as exc:
                    record.update(status="failed", error=str(exc))
                checks.append(record)
            ep = None
            del archive
    except (OSError, ValueError, KeyError, IndexError, csv.Error, MemoryError) as exc:
        global_error = f"{type(exc).__name__}: {exc}"
    errors = [r for r in checks if r["status"] == "failed"]
    report = {"status": "passed" if checks and not errors and not global_error else "failed",
        "windows_checked": len(checks), "vehicles_checked": len({r["vehicle_id"] for r in checks}),
        "split_vehicle_counts": dict(Counter(vehicle_roles.values())),
        "split_vehicles_without_windows": sorted(v for v in vehicle_roles if not int(inventory[v]["windows"])),
        "C_status_counts": dict(Counter(r["C_status"] for r in checks if "C_status" in r)),
        "global_error": global_error, "checks": checks,
        "scope": "sampled_frozen_preprocessing_inputs_and_real_labels",
        "sampling": "first_middle_last_indices_per_frozen_split_vehicle_without_model_scores",
        "windows_per_vehicle": windows_per_vehicle, "manifest_reader": "streaming_csv",
        "script_sha256": f.sha256(Path(__file__)), "preprocessor_sha256": f.sha256(Path(f.__file__)),
        "preprocessor_sha256_at_prepare": run["script_sha256"], "scaler_sha256": f.sha256(scaler_file),
        "raw_source_reparse_counterfactual_checked": False, "neural_pipeline_checked": False,
        "note": "Ranking eligibility requires sufficient coverage and nondegenerate labels."}
    f.dump_json(out / "input_validation.json", report)
    if report["status"] != "passed": raise ValueError(f"input validation failed. See {out / 'input_validation.json'}")
    print(f"Input checks passed. {len(checks)} windows, {report['vehicles_checked']} vehicles.\nReport  {out / 'input_validation.json'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--scaler-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--windows-per-vehicle", type=int, default=3)
    args = parser.parse_args()
    try:
        validate(args.data_dir, args.scaler_file, args.output_dir, args.windows_per_vehicle)
    except (OSError, ValueError, KeyError, IndexError, csv.Error) as exc:
        parser.exit(1, f"Validation failed. {exc}\n")


if __name__ == "__main__": main()
