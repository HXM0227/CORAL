#!/usr/bin/env python3
"""Typed results."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import run_structure_controls as base


def aggregate(out, runs):
    tables = {}
    raw = {name: [] for name in ("per_vehicle", "summary", "coverage")}
    for entry in runs:
        task, label = entry["job"]["task"], entry["label"]
        base.require((label, task) not in tables, "Duplicate typed job")
        data = base.results.inherited.final_tables(entry)
        tables[(label, task)] = data
        for name, rows in data.items():
            raw[name].extend(dict(row, label=label, training_seed=17, pilot_only=True) for row in rows)
    labels = sorted({label for label, task in tables})
    base.require(set(tables) == {(label, t) for label in labels for t in ("A", "B", "C")}, "Incomplete typed task grid")
    comparisons = [("H1_P_vs_H0_P", "H1_P", "H0_P"), ("H1_R_vs_H0_R", "H1_R", "H0_R"),
                   ("H1_P_vs_H1_R", "H1_P", "H1_R"), ("H0_P_vs_H0_R", "H0_P", "H0_R")]
    if "F1_P" in labels:
        comparisons += [("H1_P_vs_F1_P", "H1_P", "F1_P"), ("H1_R_vs_F1_R", "H1_R", "F1_R"),
                        ("F1_P_vs_F1_R", "F1_P", "F1_R")]
    fields, vehicles = [], []
    for task in ("A", "B", "C"):
        for label in labels:
            base.control.same_coverage(tables[(label, task)]["coverage"], tables[("H0_P", task)]["coverage"], ("task", "scope", "field", "vehicle_id"))
        for name, left, right in comparisons:
            p, q = tables[(left, task)], tables[(right, task)]
            paired = base.control.paired_tables(base.results.choose(p["per_vehicle"]), base.results.choose(q["per_vehicle"]),
                                                base.results.choose(p["summary"]), base.results.choose(q["summary"]))
            fields.extend(dict(row, comparison=name) for row in paired[0])
            vehicles.extend(dict(row, comparison=name) for row in paired[1])
    # Certified zero predictions are the retained strong priors: source Ridge


    for task in ("A", "B", "C"):
        entry = next(e for e in runs if e["label"] == "H0_P" and e["job"]["task"] == task)
        folder = Path(entry["root"]) / (entry["job"]["architecture"]+"_"+task) / "validation/zero"
        zero = {name: base.r.read_csv(folder / ("validation_"+name+".csv")) for name in ("per_vehicle","summary")}
        for label in labels:
            current = tables[(label,task)]
            values = base.control.paired_tables(base.results.choose(current["per_vehicle"],scope="shared_statistical"),
                base.results.choose(zero["per_vehicle"],scope="shared_statistical"),
                base.results.choose(current["summary"],scope="shared_statistical"),base.results.choose(zero["summary"],scope="shared_statistical"))
            fields.extend(dict(row,comparison=label+"_vs_strong") for row in values[0])
            vehicles.extend(dict(row,comparison=label+"_vs_strong") for row in values[1])
    summary = base.results.intervals(vehicles)
    for row in summary:
        row.update(pilot_only=True, interval_scope="pointwise_vehicle_only_conditional_seed17_fixed_pilot")
    for name, rows in raw.items():
        base.train.atomic_csv(out / ("results_"+name+".csv"), rows)
    for name, rows in (("comparison_fields.csv", fields), ("comparison_per_vehicle.csv", vehicles), ("comparison_summary.csv", summary)):
        base.train.atomic_csv(out / name, rows)
    return summary
