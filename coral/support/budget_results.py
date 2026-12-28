#!/usr/bin/env python3
"""Budget results."""
import sys
sys.dont_write_bytecode = True
from collections import defaultdict
import numpy as np
import run_structure_controls as base

r, b, train, require = base.r, base.b, base.train, base.require


def aggregate(out, runs):
    tables, raw = {}, {key: [] for key in ("per_vehicle", "summary", "coverage")}
    for entry in runs:
        label, task = entry["label"], entry["job"]["task"]
        require((label, task) not in tables, "Duplicate budget job")
        data = base.results.inherited.final_tables(entry)
        tables[(label, task)] = data
        for key, rows in data.items():
            raw[key].extend(dict(row, label=label, training_seed=17, pilot_only=True) for row in rows)
    labels = sorted({key[0] for key in tables if key[0] != "R"}, key=lambda s: int(s[1:]))
    require(set(tables) == {(label, t) for label in labels + ["R"] for t in ("A", "B", "C")}, "Incomplete budget task grid")
    fields, vehicles = [], []
    for task in ("A", "B", "C"):
        reference = tables[("R", task)]
        for label in labels:
            current = tables[(label, task)]
            base.control.same_coverage(current["coverage"], reference["coverage"], ("task", "scope", "field", "vehicle_id"))
            paired = base.control.paired_tables(base.results.choose(current["per_vehicle"]), base.results.choose(reference["per_vehicle"]),
                                                base.results.choose(current["summary"]), base.results.choose(reference["summary"]))
            fields.extend(dict(row, comparison=label+"_vs_R", factor=int(label[1:])) for row in paired[0])
            vehicles.extend(dict(row, comparison=label+"_vs_R", factor=int(label[1:])) for row in paired[1])
    index = {(x["factor"], x["task"], x["scope"], x["vehicle_id"], x["metric"]): x for x in vehicles}
    changes = []
    for row in vehicles:
        if row["factor"] == 1:
            continue
        original = index[(1, row["task"], row["scope"], row["vehicle_id"], row["metric"])]
        changes.append(dict(row, comparison=f'gain_{row["factor"]}x_minus_1x', P=row["P_benefit"], R=original["P_benefit"],
                            P_minus_R=row["P_benefit"]-original["P_benefit"], P_benefit=row["P_benefit"]-original["P_benefit"]))
    groups = defaultdict(list)
    for row in vehicles + changes:
        groups[(row["comparison"], row["factor"], row["task"], row["scope"], row["metric"])].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        delta = np.asarray([x["P_benefit"] for x in rows], dtype=float)
        require(np.isfinite(delta).all(), "Nonfinite paired effects")
        rng = np.random.default_rng(20261029)
        draws = np.concatenate([delta[rng.integers(0, len(delta), (500, len(delta)))].mean(1) for _ in range(40)])
        low, high = np.quantile(draws, [.025, .975])
        summary.append(dict(zip(("comparison", "factor", "task", "scope", "metric"), key),
                            vehicles_scored=len(rows), left_macro=float(np.mean([x["P"] for x in rows])),
                            right_macro=float(np.mean([x["R"] for x in rows])), benefit=float(delta.mean()),
                            vehicle_interval_lower=float(low), vehicle_interval_upper=float(high),
                            bootstrap_replicates=20000, training_seed=17, pilot_only=True,
                            interval_scope="pointwise_vehicle_only_conditional_seed17_fixed_pilot"))
    for key, rows in raw.items():
        train.atomic_csv(out / ("results_"+key+".csv"), rows)
    for name, rows in (("comparison_fields.csv", fields), ("comparison_per_vehicle.csv", vehicles),
                       ("budget_increment_per_vehicle.csv", changes), ("budget_curve.csv", summary)):
        train.atomic_csv(out / name, rows)
    return summary
