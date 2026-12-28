#!/usr/bin/env python3
"""Coral supervised metrics."""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
from collections import defaultdict

import numpy as np

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n

VERSION = "CORAL-SUPERVISED-metrics"


def slot(group, column, layout):
    if group in ("cell", "probe"): return layout[group][column], 0
    if group == "motor": return layout["motor"][column//2], column % 2
    field = f.SCALAR_NAMES[column]
    if field in f.MOTOR_FIELDS: return layout["motor"][0], f.MOTOR_FIELDS.index(field)
    if field == "speed": return layout["vehicle"], 0
    return layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(field)


def statistical_predictions(ep, row, scaler, task, example):
    seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
    inputs, _ = f.make_input(ep, int(row["input_index_start"]), int(row["input_index_end"]), scaler,
        scenario="point" if task == "A" else "none", seed=seed, fraction=.3, pack_voltage_policy="remove" if task == "A" else "keep")
    if task == "C": return b.ranking_scores(inputs)
    methods = b.REGRESSION_METHODS[:-1] if task == "A" else b.REGRESSION_METHODS
    target_key = "a" if task == "A" else "b"
    predictions = {method: np.full(tuple(example["targets"][target_key].shape), np.nan) for method in methods}
    query = inputs["elapsed_seconds"] if task == "A" else [300.]
    for group in ("scalar", "cell", "probe") + (("motor",) if "motor_values" in ep else ()):
        values = b.group_predictions(inputs, group, query, methods)
        for column in range(ep[group+"_values"].shape[1]):
            if group == "scalar" and "motor_values" in ep and f.SCALAR_NAMES[column] in f.MOTOR_FIELDS: continue
            entity, channel = slot(group, column, example["layout"])
            for method in methods:
                if task == "A": predictions[method][:, entity, channel] = values[method][:, column]
                else: predictions[method][entity, channel] = values[method][0, column]
    if task == "B":
        for field in ("cell_relative", "cell_spread"):
            values = b.derived_predictions(inputs, field, [300.])
            for method in methods:
                if field == "cell_relative": predictions[method][example["layout"]["cell"], 1] = values[method][0]
                else: predictions[method][example["layout"]["pack"], 5] = values[method][0, 0]
    return predictions


def add_regression(counters, example, prediction, baseline, fields, scaler, block):
    task = "a" if example["audit"]["phase"] == "point30_remove" else "b"
    target = example["targets"][task].numpy(); mask = example["targets"][task+"_mask"].numpy()
    ids = example["targets"]["field_index"].numpy()
    if task == "a": ids = np.broadcast_to(ids, target.shape)
    for field in sorted(fields):
        selected = mask & (ids == n.FIELD_ID[field])
        scale = scaler["fields"][field]["scale"]
        b.record_regression(counters[(field, "all_real")], {"neural": prediction}, target, selected, scale, block)
        b.record_regression(counters[(field, "shared_statistical")], {"neural": prediction, **baseline}, target, selected, scale, block)


def add_ranking(counters, example, prediction, baseline, ranking, block):
    labels = example["targets"]["c_mask"].numpy()[example["layout"]["cell"]]
    score = np.asarray(prediction)[example["layout"]["cell"]]
    for scope, methods in (("all_real", {"neural": score}), ("shared_statistical", {"neural": score, **baseline})):
        counter = counters[("low_voltage_ranking", scope)]; counter["candidate"] += 1
        if not labels.any(): continue
        if ranking is None or not ranking["eligible"] or not np.array_equal(labels, ranking["eligible_cells"]):
            raise ValueError("ranking label and mask mismatch")
        counter["labels"] += 1; counter["label_blocks"].add(block); counter["label_elements"] += int(labels.sum())
        ready = {method: bool(len(scores) and np.isfinite(scores).all()) for method, scores in methods.items()}
        for method, ok in ready.items():
            counter["method_windows"][method] += int(ok)
            counter["method_elements"][method] += int(labels.sum()) if ok else 0
        if not all(ready.values()): continue
        counter["common"] += 1; counter["common_blocks"].add(block); counter["common_elements"] += int(labels.sum())
        for method, scores in methods.items():
            ndcg, recall = b.tie_aware_ranking(scores, ranking["relevance"], labels, ranking["relevant_set"], ranking["k"])
            counter["sum_ndcg"][method] += ndcg; counter["sum_recall"][method] += recall


def finalize(counters, vehicle, task, registered, scaler):
    track = "point30_remove" if task == "A" else "H300"
    fields = sorted(field for (t, tr, field) in registered.get(vehicle, {}) if t == task and tr == track)
    coverage, metrics = [], []
    methods = b.RANK_METHODS if task == "C" else b.REGRESSION_METHODS[:-1] if task == "A" else b.REGRESSION_METHODS
    for field in fields:
        original_ok = registered[vehicle][(task, track, field)]
        for scope in ("all_real", "shared_statistical"):
            c = counters[(field, scope)]
            common_ok = c["common"] >= b.MIN_WINDOWS and len(c["common_blocks"]) >= b.MIN_BLOCKS
            base = {"vehicle_id": vehicle, "role": "validation", "task": task, "track": track, "field": field,
                    "scope": scope, "original_label_qualified": original_ok, "common_qualified": original_ok and common_ok,
                    "candidate_windows": c["candidate"], "label_windows": c["labels"], "label_time_blocks": len(c["label_blocks"]),
                    "common_windows": c["common"], "common_time_blocks": len(c["common_blocks"]),
                    "label_elements": c["label_elements"], "common_elements": c["common_elements"]}
            coverage.append(dict(base, method_windows=dict(c["method_windows"]), method_elements=dict(c["method_elements"])))
            for method in (("neural",) if scope == "all_real" else ("neural",)+methods):
                row = dict(base, method=method, mae=None, rmse=None, normalized_mae=None, ndcg=None, recall=None)
                if c["common"]:
                    if task == "C": row.update(ndcg=c["sum_ndcg"][method]/c["common"], recall=c["sum_recall"][method]/c["common"])
                    else:
                        row.update(mae=c["sum_abs"][method]/c["common"], rmse=math.sqrt(c["sum_sq"][method]/c["common"]))
                        row["normalized_mae"] = row["mae"]/scaler["fields"][field]["scale"]
                metrics.append(row)
    return coverage, metrics


def summarize(metrics):
    grouped, overall = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in metrics:
        if not row["common_qualified"]: continue
        grouped[(row["task"], row["scope"], row["field"], row["method"])].append(row)
        overall[(row["task"], row["scope"], row["method"])][row["vehicle_id"]].append(row)
    result = []
    for (task, scope, field, method), rows in sorted(grouped.items()):
        record = {"task": task, "scope": scope, "field": field, "method": method, "vehicles_scored": len(rows),
                  "common_windows": sum(row["common_windows"] for row in rows), "common_elements": sum(row["common_elements"] for row in rows)}
        for key in ("mae", "rmse", "normalized_mae", "ndcg", "recall"):
            values = [row[key] for row in rows if row[key] is not None]
            record[key+"_vehicle_macro"] = float(np.mean(values)) if values else None
        result.append(record)
    for (task, scope, method), vehicles in sorted(overall.items()):
        record = {"task": task, "scope": scope, "field": "__variable_type_then_vehicle_macro__", "method": method,
                  "vehicles_scored": len(vehicles), "common_windows": None, "common_elements": None,
                  "mae_vehicle_macro": None, "rmse_vehicle_macro": None}
        for key in ("normalized_mae", "ndcg", "recall"):
            values = [float(np.mean([row[key] for row in rows if row[key] is not None])) for rows in vehicles.values() if any(row[key] is not None for row in rows)]
            record[key+"_vehicle_macro"] = float(np.mean(values)) if values else None
        result.append(record)
    return result


def selection_score(summary, task):
    row = next((row for row in summary if row["scope"] == "all_real" and row["method"] == "neural" and row["field"] == "__variable_type_then_vehicle_macro__"), None)
    value = None if row is None else row["ndcg_vehicle_macro" if task == "C" else "normalized_mae_vehicle_macro"]
    if value is None or not math.isfinite(value): raise ValueError("no validation metric meets 40 windows across three blocks")
    return float(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--describe", action="store_true", required=True); parser.parse_args()
    print(json.dumps({"version": VERSION, "primary": "real_target_window_mean_then_variable_type_mean_then_vehicle_macro",
        "comparison": "same_window_same_mask_finite_prediction_intersection", "ranking": "expected_tie_DCG_and_Recall", "qualification": "original_field_qualification_and_40_common_windows_in_3_hour_blocks"}, ensure_ascii=False, indent=2))
