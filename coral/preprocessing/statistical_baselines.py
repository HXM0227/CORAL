#!/usr/bin/env python3
"""Statistical baselines."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import preprocess as f
from validate_inputs import hashed_csv
import validate_inputs as stream

VERSION = "CORAL-QUALIFICATION-initial-baselines"
REGRESSION_METHODS = ("source_median", "last", "history_mean", "linear_trend")
RANK_METHODS = ("current_low_voltage", "history_relative_bias", "predicted_voltage_trend")
TRACKS = ("point30_keep", "point30_remove", "tail60_keep", "tail60_remove")
MIN_WINDOWS, MIN_BLOCKS = 40, 3


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def check_inputs(data, scaler_file, validation_file):
    f.require_completed_prepare(data)
    if not (data / "prepare_status.json").is_file():
        raise ValueError("missing batch completion state")
    run, scaler, validation = (read_json(p) for p in
                              (data / "run_manifest.json", scaler_file, validation_file))
    if run["version"] != f.VERSION or scaler["version"] != f.VERSION:
        raise ValueError("data, scaler and preprocessing versions differ")
    if f.sha256(Path(f.__file__)) != run["script_sha256"]:
        raise ValueError("use the same preprocessing code that generated the dataset")
    if validation["status"] != "passed" or validation.get("global_error"):
        raise ValueError("input validation failed after scaling")
    if validation["scaler_sha256"] != f.sha256(scaler_file) or validation["preprocessor_sha256"] != run["script_sha256"]:
        raise ValueError("input validation and preprocessing configuration differ")
    for filename, key in (("protocol_used.json", "protocol_sha256"), ("metadata_used.csv", "metadata_sha256")):
        if f.sha256(data / filename) != run[key] or scaler[key] != run[key]:
            raise ValueError(f"{filename} differs from frozen version")
    if scaler.get("target_statistics_used") is not False or scaler.get("fit_pool") != "source_original_valid_observations_only":
        raise ValueError("fit scales on observed training values only")
    inventory = f.checked_inventory(data, run)
    protocol = read_json(data / "protocol_used.json")
    f.verified_split(scaler["split"], f.load_metadata(data / "metadata_used.csv"), inventory, protocol)
    if scaler["split"]["scope"] != "development":
        raise ValueError("this run is for development only")
    if set(scaler["source_vehicles"]) != set(scaler["split"]["source"]) or set(scaler["source_sha256"]) != set(scaler["source_vehicles"]):
        raise ValueError("scaler vehicles differ from registered split")
    if any(inventory[v]["sha256"] != h for v, h in scaler["source_sha256"].items()):
        raise ValueError("scaler source files differ")
    if scaler["fields"]["cell"].get("resolution") is None or scaler["fields"]["cell"]["resolution"] <= 0:
        raise ValueError("ranking requires fitted cell voltage resolution")
    roles = {v: role for role in ("source", "validation", "target") for v in scaler["split"][role]}
    return run, scaler, inventory, protocol, roles


def build_index(data, out, inventory, roles, run):

    state_path, database = out / "index_state.json", out / "index.sqlite"
    if state_path.exists():
        state = read_json(state_path)
        if f.sha256(database) != state["sha256"]:
            raise ValueError("disk index changed")
        for filename, key in (("windows.csv", "window_manifest_sha256"), ("episodes.csv", "episode_manifest_sha256")):
            if f.sha256(data / filename) != run[key]:
                raise ValueError(f"{filename} changed, cannot resume")
        return state
    partial = out / "index.partial.sqlite"
    if partial.exists(): partial.unlink()
    connection = sqlite3.connect(partial)
    try:
        connection.executescript("""
            CREATE TABLE windows (window_id TEXT PRIMARY KEY, vehicle TEXT, episode TEXT,
                                  span_start INTEGER, span_end INTEGER, row_json TEXT);
            CREATE INDEX by_vehicle ON windows(vehicle, episode, span_start);
            CREATE INDEX by_episode ON windows(episode);
            CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, row_json TEXT);
        """)
        counts, selected, digest = Counter(), Counter(), hashlib.sha256()
        for total, row in enumerate(hashed_csv(data / "windows.csv", digest), 1):
            vehicle = row["vehicle_id"]
            if vehicle not in inventory: raise ValueError("manifest contains unknown vehicle")
            counts[vehicle] += 1
            if vehicle in roles and int(row["input_seconds"]) == 300 and int(row["horizon_seconds"]) == 300 and f.truth(row["independent_window"]):
                if f.truth(row["excluded_vehicle"]): raise ValueError("registered vehicles include excluded windows")
                connection.execute("INSERT INTO windows VALUES (?,?,?,?,?,?)", (row["window_id"], vehicle,
                    row["episode_id"], int(row["span_start_ns"]), int(row["span_end_ns"]), json.dumps(row, ensure_ascii=False)))
                selected[vehicle] += 1
            if total % 250_000 == 0:
                connection.commit()
                print(f"Window index read {total:,} rows", flush=True)
        if digest.hexdigest() != run["window_manifest_sha256"]:
            raise ValueError("windows.csv digest mismatch")
        if any(counts[v] != int(r["windows"]) for v, r in inventory.items()):
            raise ValueError("per-vehicle count differs from successful vehicle list")

        previous_vehicle, previous_end = None, None
        for vehicle, start, end in connection.execute("SELECT vehicle,span_start,span_end FROM windows ORDER BY vehicle,span_start"):
            if end < start or (vehicle == previous_vehicle and start <= previous_end):
                raise ValueError(f"{vehicle} independent windows overlap or are reversed")
            previous_vehicle, previous_end = vehicle, end
        digest = hashlib.sha256()
        for number, row in enumerate(hashed_csv(data / "episodes.csv", digest), 1):
            if connection.execute("SELECT 1 FROM windows WHERE episode=? LIMIT 1", (row["episode_id"],)).fetchone():
                connection.execute("INSERT INTO episodes VALUES (?,?)", (row["episode_id"], json.dumps(row, ensure_ascii=False)))
            if number % 250_000 == 0:
                connection.commit()
                print(f"Episode index read {number:,} rows", flush=True)
        if digest.hexdigest() != run["episode_manifest_sha256"]:
            raise ValueError("episodes.csv digest mismatch")
        if connection.execute("SELECT 1 FROM windows w LEFT JOIN episodes e ON w.episode=e.episode_id WHERE e.episode_id IS NULL LIMIT 1").fetchone():
            raise ValueError("window references unknown episode")
        connection.commit()
    finally:
        connection.close()
    os.replace(partial, database)
    state = {"sha256": f.sha256(database), "windows": sum(selected.values()), "vehicle_windows": dict(selected),
             "selection": "all_frozen_pool_L300_H300_full_span_independent_windows"}
    f.atomic_json(state_path, state)
    return state


def history_predict(values, visible, original, age, times, query_times, methods=REGRESSION_METHODS):

    query_times = np.atleast_1d(query_times).astype(float)
    result = {m: np.full((len(query_times), values.shape[1]), np.nan) for m in methods}
    result["source_median"][:] = 0.
    for j in range(values.shape[1]):
        observed = original[:, j] & visible[:, j]
        indices = np.flatnonzero(observed)
        t = times[indices].astype(float) - age[indices, j]
        y = values[indices, j].astype(float)
        if len(t) and (not np.isfinite(y).all() or np.any(np.diff(t) <= 0)):
            raise ValueError("duplicate or nonfinite observations")

        last_t, last_y = t, y
        if visible[0, j] and not original[0, j]:
            last_t = np.r_[times[0]-age[0, j], t]
            last_y = np.r_[values[0, j], y]
        last_n = np.searchsorted(last_t, query_times, side="right")
        available = last_n > 0
        result["last"][available, j] = last_y[last_n[available]-1]
        n = np.searchsorted(t, query_times, side="right")
        available = n > 0
        if not available.any(): continue
        position, count = n[available]-1, n[available]
        sy = np.cumsum(y)[position]
        mean = sy/count
        result["history_mean"][available, j] = mean
        if "linear_trend" in result:
            sx = np.cumsum(t)[position]
            sxx = np.cumsum(t*t)[position]
            sxy = np.cumsum(t*y)[position]
            denominator = sxx-sx*sx/count
            slope = np.divide(sxy-sx*sy/count, denominator, out=np.zeros(len(count)), where=count > 1)
            if np.any(denominator[count > 1] <= 0): raise ValueError("degenerate observation times")
            result["linear_trend"][available, j] = mean+slope*(query_times[available]-sx/count)
    return result


def group_predictions(inputs, group, query_times, methods=REGRESSION_METHODS):
    return history_predict(inputs[f"{group}_values"], inputs[f"{group}_visible"],
        inputs[f"{group}_original"], inputs[f"{group}_age_seconds"], inputs["elapsed_seconds"], query_times, methods)


def derived_predictions(inputs, field, query_times):
    cells = inputs["cell_visible"]
    dense = cells.mean(axis=1) >= .9 if cells.shape[1] else np.zeros(len(cells), bool)
    if field == "cell_relative":
        values, visible = inputs[field], cells & dense[:, None]
        original = inputs["cell_original"] & visible
        age = inputs["cell_age_seconds"]
    else:
        values = inputs[field][:, None]
        visible = (inputs["cell_spread_visible"] & dense)[:, None]

        original = (dense & (inputs["cell_original"].mean(axis=1) >= .9))[:, None] if cells.shape[1] else visible.copy()
        age = np.zeros(values.shape)
    return history_predict(values, visible, original, age, inputs["elapsed_seconds"], query_times)


def ranking_scores(inputs):

    p = group_predictions(inputs, "cell", [300.])
    bias = derived_predictions(inputs, "cell_relative", [0.])
    return {"current_low_voltage": -p["last"][0],
            "history_relative_bias": -bias["history_mean"][0],
            "predicted_voltage_trend": -p["linear_trend"][0]}


def tie_aware_ranking(scores, relevance, eligible, relevant_set, k):

    s, r, R = scores[eligible], relevance[eligible].astype(float), relevant_set[eligible]
    if not np.isfinite(s).all() or not 0 < k <= len(s): raise ValueError("invalid ranking predictions or k")
    order = np.argsort(-s, kind="stable")
    s, r, R = s[order], r[order], R[order]
    discount = 1./np.log2(np.arange(2, k+2))
    dcg, hits, start = 0., 0., 0
    while start < len(s) and start < k:
        end = start+1
        while end < len(s) and s[end] == s[start]: end += 1
        occupied = min(end, k)-start
        dcg += r[start:end].mean()*discount[start:min(end, k)].sum()
        hits += R[start:end].mean()*occupied
        start = end
    ideal = np.dot(np.sort(r)[::-1][:k], discount)
    if ideal <= 0 or not R.any(): raise ValueError("degenerate ranking labels")
    return float(dcg/ideal), float(hits/R.sum())


def new_counter():
    return {"candidate": 0, "labels": 0, "label_blocks": set(), "common": 0, "common_blocks": set(),
            "label_elements": 0, "common_elements": 0, "method_elements": Counter(),
            "method_windows": Counter(), "sum_abs": Counter(), "sum_sq": Counter(),
            "sum_ndcg": Counter(), "sum_recall": Counter()}


def record_regression(counter, predictions, truth, mask, scale, block):
    counter["candidate"] += 1
    mask = np.asarray(mask, bool) & np.isfinite(truth)
    if not mask.any(): return
    counter["labels"] += 1
    counter["label_blocks"].add(block)
    counter["label_elements"] += int(mask.sum())
    common = mask.copy()
    for method, predicted in predictions.items():
        available = mask & np.isfinite(predicted)
        counter["method_elements"][method] += int(available.sum())
        counter["method_windows"][method] += int(available.any())
        common &= np.isfinite(predicted)
    if not common.any(): return
    counter["common"] += 1
    counter["common_blocks"].add(block)
    counter["common_elements"] += int(common.sum())
    for method, predicted in predictions.items():
        error = (predicted[common]-truth[common]).astype(float)*scale
        counter["sum_abs"][method] += float(np.abs(error).mean())
        counter["sum_sq"][method] += float(np.square(error).mean())


def field_specs(ep, scaler):
    specs = [("scalar", name, [j]) for j, name in enumerate(f.SCALAR_NAMES)]
    if "motor_values" in ep:
        specs += [("motor", name, list(range(j, ep["motor_values"].shape[1], 2))) for j, name in enumerate(f.MOTOR_FIELDS)]
    specs += [(g, g, list(range(ep[f"{g}_values"].shape[1]))) for g in ("cell", "probe")]
    return [s for s in specs if s[2] and scaler["fields"][s[1]]["available"]]


def candidate_columns(row, ep, group, field, columns, task, originals, minimum):
    if task == "A":
        flag = row["A_cell"] if group == "cell" else row["A_system"]
        if not f.truth(flag): return []
        if group == "cell": return columns

        return [j for j in columns if originals[:, j].mean() >= minimum]
    if group == "cell": return columns if f.truth(row["B_cell"]) else []
    if group == "scalar": return columns if field in row["B_scalar_fields"].split(";") else []
    if group == "motor":
        names = set(row["B_motor_fields"].split(";"))
        return [j for j in columns if f"motor[{ep['motor_ids'][j//2]}].{field}" in names]
    return []


def evaluate_window(ep, row, scaler, settings, counters):
    start, end, cutoff, block = (int(row[k]) for k in ("input_index_start", "input_index_end", "input_end_ns", "time_block"))
    if int(ep["grid_time_ns"][end]) != cutoff: raise ValueError("input index differs from cutoff")
    seed = int(hashlib.sha256(row["window_id"].encode("utf-8")).hexdigest()[:8], 16)
    specs = field_specs(ep, scaler)
    audit = {"window_id": row["window_id"], "episode_id": row["episode_id"], "time_block": block}
    for track in TRACKS:
        scenario, policy = track.split("_")
        inputs, labels = f.make_input(ep, start, end, scaler, scenario="point" if scenario == "point30" else "tail",
                                      seed=seed, fraction=.3, block_seconds=60, pack_voltage_policy=policy)
        predictions = {}
        count = 0
        for group, field, columns in specs:
            original = inputs[f"{group}_original"] | labels[group]["target_mask"]
            columns = candidate_columns(row, ep, group, field, columns, "A", original, settings["min_observed_fraction"])
            if not columns: continue
            if group not in predictions:
                predictions[group] = group_predictions(inputs, group, inputs["elapsed_seconds"], REGRESSION_METHODS[:-1])
            stats = scaler["fields"][field]
            truth = (labels[group]["values"][:, columns].astype(float)-stats["center"])/stats["scale"]
            mask = labels[group]["target_mask"][:, columns]
            p = {m: a[:, columns] for m, a in predictions[group].items() if m != "linear_trend"}
            record_regression(counters[("A", track, field)], p, truth, mask, stats["scale"], block)
            count += int(mask.sum())
        audit[f"A_{track}_real_targets"] = count
    inputs, _ = f.make_input(ep, start, end, scaler)
    future = f.prediction_target(ep, cutoff, 300, settings["future_tolerance_seconds"])
    b_count, predictions = 0, {}
    for group, field, columns in specs:
        columns = candidate_columns(row, ep, group, field, columns, "B", inputs[f"{group}_original"], settings["min_observed_fraction"])
        if not columns: continue
        if group not in predictions: predictions[group] = group_predictions(inputs, group, [300.])
        stats = scaler["fields"][field]
        target = future[group]
        truth = (target["values"][columns].astype(float)-stats["center"])/stats["scale"]
        mask = target["valid"][columns]
        p = {m: a[0, columns] for m, a in predictions[group].items()}
        record_regression(counters[("B", "H300", field)], p, truth, mask, stats["scale"], block)
        b_count += int(mask.sum())
    if f.truth(row["B_cell"]):
        for field in ("cell_relative", "cell_spread"):
            stats = scaler["fields"][field]
            if not stats["available"]: continue
            target = future[field]
            truth = np.atleast_1d(target["values"] if field == "cell_relative" else (np.nan if target is None else target)).astype(float)
            mask = target["valid"] if field == "cell_relative" else np.isfinite(truth)
            truth = (truth-stats["center"])/stats["scale"]
            p = {m: a[0] for m, a in derived_predictions(inputs, field, [300.]).items()}
            record_regression(counters[("B", "H300", field)], p, truth, mask, stats["scale"], block)
            b_count += int(np.asarray(mask).sum())
    audit["B_real_targets"] = b_count
    audit["C_status"], audit["C_common_prediction"] = "not_candidate", False
    if f.truth(row["C_candidate"]):
        counter = counters[("C", "H300", "low_voltage_ranking")]
        counter["candidate"] += 1
        ranking = f.ranking_target(ep, cutoff, 300, scaler["fields"]["cell"]["resolution"],
                                   settings["future_tolerance_seconds"], settings["min_future_fraction"], settings["min_cell_fraction"])
        audit["C_status"] = ranking["reason"]
        if ranking["eligible"]:
            counter["labels"] += 1
            counter["label_blocks"].add(block)

            scores = ranking_scores(inputs)
            ready = {m: bool(len(s) and np.isfinite(s).all()) for m, s in scores.items()}
            for method, ok in ready.items(): counter["method_windows"][method] += int(ok)
            if all(ready.values()):
                counter["common"] += 1
                counter["common_blocks"].add(block)
                audit["C_common_prediction"] = True
                for method, score in scores.items():
                    ndcg, recall = tie_aware_ranking(score, ranking["relevance"], ranking["eligible_cells"], ranking["relevant_set"], ranking["k"])
                    counter["sum_ndcg"][method] += ndcg
                    counter["sum_recall"][method] += recall
    return audit


def bounded_window_episode(ep, row):

    start, end = int(row["input_index_start"]), int(row["input_index_end"])
    grid = ep["grid_time_ns"][start:end+1]
    if len(grid) != end-start+1 or int(grid[-1]) != int(row["input_end_ns"]):
        raise ValueError("invalid window grid index")
    times = ep["raw_time_ns"]
    lo = int(np.searchsorted(times, int(row["span_start_ns"]), side="left"))
    hi = int(np.searchsorted(times, int(row["span_end_ns"]), side="right"))
    if hi <= lo: raise ValueError("no raw rows for window")
    bounded = {k: a[lo:hi] if f.row_array(k) else a for k, a in ep.items()}
    bounded["grid_time_ns"] = grid
    local_row = dict(row, input_index_start=0, input_index_end=len(grid)-1)
    return bounded, local_row


def finalize_counters(counters, vehicle, role, scaler):
    coverage, metrics = [], []
    for (task, track, field), c in sorted(counters.items()):
        label_ok = c["labels"] >= MIN_WINDOWS and len(c["label_blocks"]) >= MIN_BLOCKS
        common_ok = c["common"] >= MIN_WINDOWS and len(c["common_blocks"]) >= MIN_BLOCKS
        base = {"vehicle_id": vehicle, "role": role, "task": task, "track": track, "field": field}
        coverage.append(dict(base, candidate_windows=c["candidate"], label_windows=c["labels"],
            label_time_blocks=len(c["label_blocks"]), common_windows=c["common"], common_time_blocks=len(c["common_blocks"]),
            label_elements=c["label_elements"], common_elements=c["common_elements"],
            label_qualified=label_ok, common_qualified=common_ok,
            method_windows=dict(c["method_windows"]), method_elements=dict(c["method_elements"])))
        methods = RANK_METHODS if task == "C" else tuple(m for m in REGRESSION_METHODS if task == "B" or m != "linear_trend")
        for method in methods:
            row = dict(base, method=method, label_qualified=label_ok, common_qualified=common_ok,
                       common_windows=c["common"], common_elements=c["common_elements"],
                       mae=None, rmse=None, normalized_mae=None, ndcg=None, recall=None)
            if task == "C" and c["common"]:
                row.update(ndcg=c["sum_ndcg"][method]/c["common"], recall=c["sum_recall"][method]/c["common"])
            elif task != "C" and c["common_elements"]:
                row.update(mae=c["sum_abs"][method]/c["common"],
                           rmse=math.sqrt(c["sum_sq"][method]/c["common"]))
                row["normalized_mae"] = row["mae"]/scaler["fields"][field]["scale"]
            metrics.append(row)
    return coverage, metrics


def evaluate_vehicle(connection, data, staging, vehicle, role, scaler, settings):
    counters = defaultdict(new_counter)

    for track in TRACKS:
        for field in (*f.SCALAR_NAMES, "cell", "probe"):
            if scaler["fields"][field]["available"]: counters[("A", track, field)]
    for field in (*f.SCALAR_NAMES, "cell", "cell_relative", "cell_spread"):
        if scaler["fields"][field]["available"]: counters[("B", "H300", field)]
    counters[("C", "H300", "low_voltage_ranking")]
    c_status, files, windows = Counter(), {}, 0
    archive, ep, current_file, current_episode = None, None, None, None
    audit_path = staging / "window_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = None
        for row_json, ep_json in connection.execute("SELECT w.row_json,e.row_json FROM windows w JOIN episodes e ON w.episode=e.episode_id WHERE w.vehicle=? ORDER BY w.episode,w.span_start", (vehicle,)):
            row, episode = json.loads(row_json), json.loads(ep_json)
            if episode["vehicle_id"] != vehicle: raise ValueError("window and episode vehicles differ")
            if episode["file"] != current_file:
                path = (data / episode["file"]).resolve()
                if data not in path.parents: raise ValueError("archive outside data directory")
                digest = f.sha256(path)
                if digest != episode["sha256"]: raise ValueError("vehicle archive changed")
                files[episode["file"]] = digest
                ep, archive = None, None
                archive = f.open_episode(path)
                current_file, current_episode = episode["file"], None
            if files[episode["file"]] != episode["sha256"]: raise ValueError("conflicting episode archive digests")
            if row["episode_id"] != current_episode:
                ep = f.slice_episode(archive, SimpleNamespace(**episode))
                current_episode = row["episode_id"]
            bounded, local_row = bounded_window_episode(ep, row)
            audit = evaluate_window(bounded, local_row, scaler, settings, counters)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(audit)); writer.writeheader()
            writer.writerow(audit)
            c_status[audit["C_status"]] += 1
            windows += 1
            if windows % 100 == 0: print(f"{vehicle} completed {windows:,} independent windows", flush=True)
        if writer is None: output.write("window_id\n")
    coverage, metrics = finalize_counters(counters, vehicle, role, scaler)
    result = {"vehicle_id": vehicle, "role": role, "windows": windows, "C_status_counts": dict(c_status),
              "archive_sha256": files, "coverage": coverage, "metrics": metrics}
    f.dump_json(staging / "vehicle_result.json", result)
    return result


def summarize(out, checkpoints, roles, protocol, scaler, config, index):
    pooled, qualifications, c_status = defaultdict(list), defaultdict(Counter), Counter()
    total_windows = 0
    coverage_fields = ["vehicle_id", "role", "task", "track", "field", "candidate_windows", "label_windows", "label_time_blocks", "common_windows", "common_time_blocks", "label_elements", "common_elements", "label_qualified", "common_qualified", "method_windows", "method_elements"]
    metric_fields = ["vehicle_id", "role", "task", "track", "field", "method", "label_qualified", "common_qualified", "common_windows", "common_elements", "mae", "rmse", "normalized_mae", "ndcg", "recall"]
    paths = [out / "task_qualification.csv", out / "baseline_vehicle_metrics.csv"]
    with paths[0].open("w", newline="", encoding="utf-8-sig") as ch, paths[1].open("w", newline="", encoding="utf-8-sig") as mh:
        cw, mw = csv.DictWriter(ch, fieldnames=coverage_fields), csv.DictWriter(mh, fieldnames=metric_fields)
        cw.writeheader(); mw.writeheader()
        for checkpoint in checkpoints:
            result = read_json(checkpoint / "vehicle_result.json")
            total_windows += result["windows"]
            c_status.update(result["C_status_counts"])
            for row in result["coverage"]:
                key = (row["role"], row["task"], row["track"], row["field"])
                qualifications[key]["candidate_vehicles"] += int(row["candidate_windows"] > 0)
                qualifications[key]["label_qualified_vehicles"] += int(row["label_qualified"])
                qualifications[key]["common_qualified_vehicles"] += int(row["label_qualified"] and row["common_qualified"])
                serial = dict(row)
                for name in ("method_windows", "method_elements"): serial[name] = json.dumps(row[name], sort_keys=True)
                cw.writerow(serial)
            for row in result["metrics"]:
                mw.writerow(row)
                if row["label_qualified"] and row["common_qualified"]:
                    pooled[(row["role"], row["task"], row["track"], row["field"], row["method"])].append(row)
    summaries = []
    for (role, task, track, field), counts in sorted(qualifications.items()):
        methods = RANK_METHODS if task == "C" else tuple(m for m in REGRESSION_METHODS if task == "B" or m != "linear_trend")
        for method in methods:
            rows = pooled[(role, task, track, field, method)]
            summary = dict(role=role, task=task, track=track, field=field, method=method,
                           frozen_pool_vehicles=sum(r == role for r in roles.values()), vehicles_scored=len(rows), **counts)
            for metric in ("mae", "rmse", "normalized_mae", "ndcg", "recall"):
                vals = [r[metric] for r in rows if r[metric] is not None]
                worst = sorted(vals, reverse=metric not in ("ndcg", "recall"))[:max(1, math.ceil(len(vals)*.1))]
                summary[metric+"_vehicle_macro"] = float(np.mean(vals)) if vals else None
                summary[metric+"_vehicle_median"] = float(np.median(vals)) if vals else None
                summary[metric+"_worst10pct_vehicle_mean"] = float(np.mean(worst)) if worst else None
            summaries.append(summary)
    if summaries: f.write_csv(out / "baseline_summary.csv", summaries, list(summaries[0]))
    else: f.write_csv(out / "baseline_summary.csv", [], ["role", "task", "track", "field", "method", "vehicles_scored"])
    report = {"status": "complete", "version": VERSION, "scope": "development_QUALIFICATION_initial_statistical_baselines",
        "vehicles": len(roles), "split_vehicle_counts": dict(Counter(roles.values())), "independent_windows": total_windows,
        "selection": index["selection"], "C_status_counts": dict(c_status), "qualification_min_windows": MIN_WINDOWS,
        "qualification_min_hour_blocks": MIN_BLOCKS, "qualification_by_role_task_track_field": [dict(role=k[0], task=k[1], track=k[2], field=k[3], **v) for k, v in sorted(qualifications.items())],
        "frozen_vehicles_without_independent_windows": sorted(set(roles)-set(index["vehicle_windows"])),
        "config": config, "config_sha256": canonical_hash(config), "source_statistics_refitted": False,
        "score_denominator": "shared_real_target_and_finite_prediction_intersection_across_methods_then_equal_window_mean_within_vehicle_then_equal_vehicle_macro_per_field",
        "native_method_coverage_reported": True, "ranking_ties": "expected_DCG_and_expected_Recall_over_equal_score_permutations",
        "C_future_eligibility_is_evaluation_mask_only": True, "C_requires_predictions_for_all_input_cells_before_label_mask": True,
        "A_mask_seed": "sha256(window_id)_first_32bits_same_for_keep_remove", "A_tracks": list(TRACKS),
        "B_fields": "registered_scalar_and_motor_fields;cell,cell_relative,cell_spread_when_B_cell",
        "history_mean_and_trend": "visible_original_records_only_no_carried_duplication;trend_single_record_uses_constant",
        "last": "last_permitted_observation_including_input_boundary_carry;A_each_target_uses_only_observations_at_or_before_target_time",
        "unit_status": {k: {"unit_candidate": v["unit_candidate"], "unit_verified": v["unit_verified"]} for k, v in protocol["fields"].items()},
        "source_cell_resolution": scaler["fields"]["cell"]["resolution"], "neural_model_trained": False,
        "confirmatory_result": False, "all_protocol_baselines_complete": False,
        "note": "Baseline processing completed. Refer to the eligibility table for task coverage."}
    f.atomic_json(out / "baseline_run_report.json", report)
    return report


def run_baselines(data_dir, scaler_file, validation_file, output_dir, resume=False):
    data = data_dir.expanduser().resolve()
    scaler_file, validation_file = scaler_file.expanduser().resolve(), validation_file.expanduser().resolve()
    run, scaler, inventory, protocol, roles = check_inputs(data, scaler_file, validation_file)
    config = {"version": VERSION, "data_dir": str(data), "run_manifest_sha256": f.sha256(data / "run_manifest.json"),
              "scaler_sha256": f.sha256(scaler_file), "validation_sha256": f.sha256(validation_file),
              "script_sha256": f.sha256(Path(__file__)), "stream_reader_sha256": f.sha256(Path(stream.__file__)),
              "python": platform.python_version(), "numpy": np.__version__, "pandas": f.pd.__version__,
              "sqlite": sqlite3.sqlite_version, "L": 300, "H": 300, "A_tracks": list(TRACKS),
              "min_windows": MIN_WINDOWS, "min_hour_blocks": MIN_BLOCKS}
    out = f.safe_output(output_dir, data, allow_existing=resume)
    with f.prepare_lock(out):
        config_path = out / "baseline_config.json"
        if config_path.exists():
            if read_json(config_path) != config: raise ValueError("configuration, code or inputs changed, cannot resume")
        else:
            if any(p.name != ".prepare.lock" for p in out.iterdir()): raise ValueError("nonempty directory belongs to another run, cannot resume")
            f.atomic_json(config_path, config)
        try:
            f.atomic_json(out / "baseline_status.json", {"status": "running", "completed_vehicles": 0})
            index = build_index(data, out, inventory, roles, run)
            connection = sqlite3.connect((out / "index.sqlite").as_uri()+"?mode=ro", uri=True)
            checkpoints = []
            try:
                for i, vehicle in enumerate(sorted(roles), 1):
                    key = hashlib.sha256(vehicle.encode("utf-8")).hexdigest()
                    checkpoint = out / "checkpoints" / key
                    checkpoint.parent.mkdir(exist_ok=True)
                    if checkpoint.exists():
                        state = read_json(checkpoint / "status.json")
                        if state["vehicle_id"] != vehicle or state["status"] != "complete" or state["config_sha256"] != canonical_hash(config):
                            raise ValueError("checkpoint identity or configuration mismatch")
                        for filename, digest in state["files"].items():
                            if f.sha256(checkpoint / filename) != digest: raise ValueError("vehicle checkpoint artifact changed")
                        result = read_json(checkpoint / "vehicle_result.json")
                        if result["windows"] != index["vehicle_windows"].get(vehicle, 0): raise ValueError("checkpoint and index window counts differ")
                        for filename, digest in result["archive_sha256"].items():
                            if f.sha256(data / filename) != digest: raise ValueError("completed vehicle archive changed, cannot resume")
                        print(f"Reusing {i}/{len(roles)}. {vehicle}", flush=True)
                    else:
                        staging = out / (".vehicle_"+key)
                        if staging.exists(): shutil.rmtree(staging)
                        staging.mkdir()
                        print(f"Processing {i}/{len(roles)}. {vehicle}", flush=True)
                        evaluate_vehicle(connection, data, staging, vehicle, roles[vehicle], scaler, run["settings"])
                        f.dump_json(staging / "status.json", {"status": "complete", "vehicle_id": vehicle,
                            "config_sha256": canonical_hash(config), "files": {name: f.sha256(staging / name) for name in ("vehicle_result.json", "window_audit.csv")}})
                        os.replace(staging, checkpoint)
                    checkpoints.append(checkpoint)
                    f.atomic_json(out / "baseline_status.json", {"status": "running", "completed_vehicles": i, "total_vehicles": len(roles)})
            finally:
                connection.close()
            report = summarize(out, checkpoints, roles, protocol, scaler, config, index)
            f.atomic_json(out / "baseline_status.json", {"status": "complete", "completed_vehicles": len(roles)})
            failure = out / "baseline_failure.json"
            if failure.exists(): failure.unlink()
        except (OSError, ValueError, KeyError, IndexError, csv.Error, sqlite3.Error, MemoryError, KeyboardInterrupt) as exc:
            f.atomic_json(out / "baseline_status.json", {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}"})
            f.atomic_json(out / "baseline_failure.json", {"error": f"{type(exc).__name__}: {exc}", "completed_checkpoints_preserved": True})
            f.atomic_json(out / "baseline_run_report.json", {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}", "scope": "development_QUALIFICATION_initial_statistical_baselines"})
            raise
    print(f"Baseline run complete. {len(roles)} vehicles, {report['independent_windows']:,} independent windows.\nOutput  {out}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--scaler-file", type=Path, required=True)
    parser.add_argument("--input-validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_baselines(args.data_dir, args.scaler_file, args.input_validation_file, args.output_dir, args.resume)
    except (OSError, ValueError, KeyError, IndexError, csv.Error, sqlite3.Error, MemoryError) as exc:
        parser.exit(1, f"Baseline run stopped. Checkpoints retained. {type(exc).__name__}: {exc}\n")


if __name__ == "__main__": main()
