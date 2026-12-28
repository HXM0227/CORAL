#!/usr/bin/env python3
"""Structure results."""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import c_seed_results as inherited
import check_flat_reuse as reuse

control, r, b, rt, train = inherited.control, inherited.r, inherited.b, inherited.rt, inherited.train
require = rt.require
VERSION, PREFIX, STATUS = "CORAL-structure-controls", "structure_controls", "complete_seed17_structure_controls"
COMPARISONS = (("H_P_vs_F_P", "H_P", "F_P"), ("H_R_vs_F_R", "H_R", "F_R"),
               ("H_P_vs_H_R", "H_P", "H_R"), ("F_P_vs_F_R", "F_P", "F_R"),
               ("H_P_vs_S", "H_P", "S"), ("F_P_vs_S", "F_P", "S"),
               ("H_R_vs_S", "H_R", "S"), ("F_R_vs_S", "F_R", "S"))


def choose(rows, method="neural", scope=None):
    return [dict(row, architecture="paired_structure", stage="final", method="neural") for row in rows
            if row["method"] == method and (scope is None or row["scope"] == scope)]


def intervals(vehicles):
    grouped = defaultdict(list)
    for row in vehicles:
        grouped[tuple(row[k] for k in ("comparison", "task", "scope", "metric"))].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        delta = np.array([float(row["P_benefit"]) for row in rows])
        require(np.isfinite(delta).all(), "Nonfinite vehicle-paired benefit")
        rng = np.random.default_rng(20261029)
        sampled = np.concatenate([delta[rng.integers(0, len(delta), (500, len(delta)))].mean(1) for _ in range(40)])
        lower, upper = np.quantile(sampled, [.025, .975])
        interaction = key[0] == "pretraining_increment_H_minus_F"
        result.append(dict(zip(("comparison", "task", "scope", "metric"), key), training_seed=17,
            vehicles_scored=len(rows), left_macro=float(np.mean([row["P"] for row in rows])),
            right_macro=float(np.mean([row["R"] for row in rows])),
            difference=float(np.mean([row["P_minus_R"] for row in rows])), benefit=float(delta.mean()),
            macro_scope="pretraining_benefit" if interaction else "task_metric",
            benefit_direction="right_minus_left" if key[-1] == "normalized_mae" and not interaction else "left_minus_right",
            better_vehicles=int((delta > 0).sum()), worse_vehicles=int((delta < 0).sum()), tied_vehicles=int((delta == 0).sum()),
            vehicle_interval_lower=float(lower), vehicle_interval_upper=float(upper), bootstrap_replicates=20000,
            bootstrap_seed=20261029, interval_scope="pointwise_vehicle_only_conditional_on_seed17_development"))
    return result


def aggregate(out, runs, controls):
    tables = {}
    raw = {name: [] for name in ("per_vehicle", "summary", "coverage")}
    for entry in runs:
        task, label = entry["job"]["task"], entry["backbone"]+"_"+entry["arm"]
        data = inherited.final_tables(entry)
        require((label, task) not in tables, "Duplicate structure job")
        tables[(label, task)] = data
        for name, rows in data.items():
            raw[name].extend(dict(row, backbone=entry["backbone"], arm=entry["arm"], training_seed=17, reused=entry["reused"]) for row in rows)
    require(set(tables) == {(label, t) for label in ("H_P", "H_R", "F_P", "F_R") for t in ("A", "B", "C")}, "Incomplete structure grid")
    control_tables = {name: r.read_csv(controls / ("results_"+name+".csv")) for name in raw}
    fields, vehicles, macros = [], [], []
    for task in ("A", "B", "C"):
        tables[("S", task)] = {name: [row for row in rows if row["training_seed"] == "17" and row["arm"] == "S" and row["task"] == task]
                              for name, rows in control_tables.items()}
        for label in ("H_P", "H_R", "F_P", "F_R", "S"):
            control.same_coverage(tables[("H_P", task)]["coverage"], tables[(label, task)]["coverage"],
                                  ("task", "scope", "field", "vehicle_id"))
        strong = {name: r.read_csv(controls / (task+"_strong_reference_"+name+".csv")) for name in ("per_vehicle", "summary")}
        method = {"A": "ridge", "B": "history_mean", "C": "history_relative_bias"}[task]
        comparisons = list(COMPARISONS) + [(label+"_vs_strong", label, "strong") for label in ("H_P", "H_R", "F_P", "F_R")]
        for comparison, left, right in comparisons:
            p, q = tables[(left, task)], strong if right == "strong" else tables[(right, task)]
            scope = "shared_statistical" if right == "strong" else None
            values = control.paired_tables(choose(p["per_vehicle"], scope=scope), choose(q["per_vehicle"], method if right == "strong" else "neural", scope),
                choose(p["summary"], scope=scope), choose(q["summary"], method if right == "strong" else "neural", scope))
            for dst, src in zip((fields, vehicles, macros), values):
                dst.extend(dict(row, comparison=comparison, training_seed=17) for row in src)
    # Direct difference in pretraining increments. No inference by comparing
    # which of two separate intervals happens to cross zero.
    index = {(x["comparison"], x["task"], x["scope"], x["vehicle_id"], x["metric"]): x for x in vehicles}
    interaction = []
    for row in vehicles:
        if row["comparison"] != "H_P_vs_H_R":
            continue
        other = index[("F_P_vs_F_R", row["task"], row["scope"], row["vehicle_id"], row["metric"])]
        h, f = row["P_benefit"], other["P_benefit"]
        interaction.append(dict(row, comparison="pretraining_increment_H_minus_F", P=h, R=f, P_minus_R=h-f, P_benefit=h-f,
                                metric_direction="pretraining_benefit_difference_higher_favors_H"))
    summary = intervals(vehicles + interaction)
    for name, rows in raw.items():
        train.atomic_csv(out / ("results_"+name+".csv"), rows)
    for name, rows in (("comparison_fields.csv", fields), ("comparison_per_vehicle.csv", vehicles),
                       ("comparison_summary.csv", macros), ("pretraining_increment_per_vehicle.csv", interaction),
                       ("vehicle_interval_summary.csv", summary)):
        train.atomic_csv(out / name, rows)
    return summary


def load_bundle(out, backbone, arm, device="cpu"):
    require(backbone in ("H", "F") and arm in ("P", "R"), "Unknown structure arm")
    out = Path(out).resolve()
    config = b.read_json(out / (PREFIX+"_config.json"))
    report = rt.read_completed(out, PREFIX, b.canonical_hash(config), STATUS, repair_status=False)
    require(report is not None, "Structure run incomplete")
    control.check_code(config)
    folder = out / backbone / arm
    manifest = b.read_json(folder / "abc_manifest.json")
    require(manifest["parent_config_sha256"] == report["config_sha256"] and manifest["backbone"] == backbone
            and manifest["arm"] == arm and manifest["pair_budget"] == report["source_pair_budget"], "Structure manifest differs")
    info = manifest["encoder"]
    rt.check_files(folder, {info["file"]: info["sha256"]})
    payload = torch.load(folder / info["file"], map_location="cpu", weights_only=True)
    require(payload["base_payload"]["architecture"] == {"H": "hierarchical", "F": "flat"}[backbone], "Backbone mislabeled")
    encoder = reuse.enc.load_encoder_payload(payload, device)
    require(reuse.enc.encoder_digest(encoder) == info["digest"], "Encoder digest differs")
    readouts, prior = {}, None
    for task in ("A", "B", "C"):
        head = manifest["heads"][task]
        rt.check_files(folder, {head["file"]: head["sha256"]})
        saved = torch.load(folder / head["file"], map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["architecture"] == head["architecture"] and saved["config_sha256"] == head["config_sha256"]
                and saved["encoder_sha256"] == info["sha256"] and saved["encoder_digest"] == info["digest"]
                and saved["completed_steps"] == config["settings"]["steps"], "Portable head binding differs")
        buffers = {k: v for k, v in saved["head"].items() if k.startswith("prior.")}
        if prior is None:
            prior = buffers
        else:
            reuse.equal_state(prior, buffers, "ABC normalization differs")
        models = reuse.ranker.models_from_head(saved["head"])
        model = (reuse.bounded.FrozenBoundedCRanker(encoder, models, manifest["pair_budget"]) if task == "C" else
                 reuse.enc.FrozenHybridReadout(encoder, task, models, True))
        if task == "C":
            require(float(saved["head"]["pair_budget"]) == manifest["pair_budget"], "C scale differs")
        model.head.load_state_dict(saved["head"], strict=True)
        require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()), "Nonfinite head")
        readouts[task] = model
    return reuse.ranker.RetainedABC(encoder, readouts["A"], readouts["B"], readouts["C"]).to(device).requires_grad_(False).eval()
