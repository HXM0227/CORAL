#!/usr/bin/env python3
"""Component hierarchy results."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import run_structure_controls as base

# Left minus right, each isolating one change unless stated otherwise.
COMPARISONS = (
    ("H2res_P_vs_H1_P", "H2res_P", "H1_P"),        # both changes against the typed model
    ("H2abs_P_vs_H1_P", "H2abs_P", "H1_P"),        # grouping, absolute recovery targets
    ("H2res_P_vs_H1res_P", "H2res_P", "H1res_P"),  # grouping, residual recovery targets
    ("H1res_P_vs_H1_P", "H1res_P", "H1_P"),        # residual targets, typed attention
    ("H2res_P_vs_H2abs_P", "H2res_P", "H2abs_P"),  # residual targets, grouped attention
    ("H1res_P_vs_H1_R", "H1res_P", "H1_R"),        # pretraining gain per arm
    ("H2abs_P_vs_H2_R", "H2abs_P", "H2_R"),
    ("H2res_P_vs_H2_R", "H2res_P", "H2_R"),
    ("H1_P_vs_H1_R", "H1_P", "H1_R"),
    ("H2_R_vs_H1_R", "H2_R", "H1_R"),              # grouping without pretraining
    ("H1_R_vs_H0_R", "H1_R", "H0_R"),
    ("H2res_P_vs_H0_P", "H2res_P", "H0_P"),
)
LABELS = ("H0_P", "H0_R", "H1_P", "H1_R", "H1res_P", "H2abs_P", "H2res_P", "H2_R")


def aggregate(out, runs):
    tables, raw = {}, {name: [] for name in ("per_vehicle", "summary", "coverage")}
    for entry in runs:
        task, label = entry["job"]["task"], entry["label"]
        base.require((label, task) not in tables, "Duplicate hierarchy hierarchy job")
        data = base.results.inherited.final_tables(entry)
        tables[(label, task)] = data
        for name, rows in data.items():
            raw[name].extend(dict(row, label=label, training_seed=17, pilot_only=True) for row in rows)
    base.require(set(tables) == {(label, task) for label in LABELS for task in ("A", "B", "C")}, "Incomplete hierarchy hierarchy task grid")
    fields, vehicles = [], []
    for task in ("A", "B", "C"):
        for label in LABELS:
            base.control.same_coverage(tables[(label, task)]["coverage"], tables[("H0_P", task)]["coverage"], ("task", "scope", "field", "vehicle_id"))
        for name, left, right in COMPARISONS:
            p, q = tables[(left, task)], tables[(right, task)]
            paired = base.control.paired_tables(base.results.choose(p["per_vehicle"]), base.results.choose(q["per_vehicle"]),
                                                base.results.choose(p["summary"]), base.results.choose(q["summary"]))
            fields.extend(dict(row, comparison=name) for row in paired[0])
            vehicles.extend(dict(row, comparison=name) for row in paired[1])
        # The certified zero predictions of H0_P are the retained strong priors:

        entry = next(e for e in runs if e["label"] == "H0_P" and e["job"]["task"] == task)
        folder = Path(entry["root"]) / (entry["job"]["architecture"] + "_" + task) / "validation/zero"
        zero = {name: base.r.read_csv(folder / ("validation_" + name + ".csv")) for name in ("per_vehicle", "summary")}
        for label in LABELS:
            current = tables[(label, task)]
            values = base.control.paired_tables(
                base.results.choose(current["per_vehicle"], scope="shared_statistical"),
                base.results.choose(zero["per_vehicle"], scope="shared_statistical"),
                base.results.choose(current["summary"], scope="shared_statistical"),
                base.results.choose(zero["summary"], scope="shared_statistical"))
            fields.extend(dict(row, comparison=label + "_vs_strong") for row in values[0])
            vehicles.extend(dict(row, comparison=label + "_vs_strong") for row in values[1])
    summary = base.results.intervals(vehicles)
    for row in summary:
        row.update(pilot_only=True, interval_scope="pointwise_vehicle_only_conditional_seed17_fixed_pilot")
    for name, rows in raw.items():
        base.train.atomic_csv(out / ("results_" + name + ".csv"), rows)
    for name, rows in (("comparison_fields.csv", fields), ("comparison_per_vehicle.csv", vehicles), ("comparison_summary.csv", summary)):
        base.train.atomic_csv(out / name, rows)
    return summary
