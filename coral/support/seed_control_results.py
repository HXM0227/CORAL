#!/usr/bin/env python3
"""Seed control results."""


import sys
sys.dont_write_bytecode = True

import math
from collections import defaultdict

import numpy as np

import random_frozen_control as control

r, f, train = control.r, control.f, control.train
require = control.require
OVERALL = control.OVERALL


def task_tables(root, job):
    folder = root / (job["architecture"] + "_" + job["task"])
    validation = r.inside(folder, job["evaluations"]["final"]["path"]).parent
    return tuple(r.read_csv(validation / name) for name in
                 ("validation_per_vehicle.csv", "validation_summary.csv", "validation_coverage.csv"))


def normalize(rows, method=None, scope=None):
    return [dict(row, architecture="matched_hybrid", stage="final", method="neural")
            if method is not None else dict(row, architecture="matched_hybrid", stage="final")
            for row in rows if (method is None or row["method"] == method)
            and (scope is None or row["scope"] == scope)]


def summarize_runs(out, runs, statistics, ridge_dir, seeds, bootstrap_seed=20261028):
    """Keep raw complete coverage, per-seed differences and vehicle-level means."""
    raw, summaries, coverage, paired_fields, paired_vehicles, paired_summary = [], [], [], [], [], []
    seed_index = defaultdict(dict)
    for entry in runs:
        metrics, summary, covers = task_tables(entry["root"], entry["job"])
        prefix = dict(training_seed=entry["seed"], arm=entry["arm"], reused=entry["reused"],
                      source_root=str(entry["root"]))
        raw.extend(dict(row, **prefix) for row in metrics)
        summaries.extend(dict(row, **prefix) for row in summary)
        coverage.extend(dict(row, **prefix) for row in covers)
        seed_index[(entry["seed"], entry["job"]["task"])][entry["arm"]] = (metrics, summary, covers)
    baseline = {}
    shared_reference = ([], [], [])
    for entry in statistics:
        tables = task_tables(entry["root"], entry["job"])
        baseline[entry["job"]["task"]] = tables
        for destination, rows in zip(shared_reference, tables):
            destination.extend(dict(row, source_root=str(entry["root"]), shared_reference_not_seed_repeats=True) for row in rows)
    for name, rows in zip(("statistics_reference_per_vehicle.csv", "statistics_reference_summary.csv", "statistics_reference_coverage.csv"), shared_reference):
        train.atomic_csv(out / name, rows)
    ridge_metrics = r.read_csv(ridge_dir / "ridge_per_vehicle.csv")
    ridge_summary = r.read_csv(ridge_dir / "ridge_summary.csv")
    for (seed, task), arms in sorted(seed_index.items()):
        require(set(arms) == {"P", "R"}, "Missing a P/R task/seed result")
        p_metrics, p_summary, p_cover = arms["P"]
        r_metrics, r_summary, r_cover = arms["R"]
        control.same_coverage(p_cover, r_cover, ("task", "scope", "field", "vehicle_id"))
        s_metrics, s_summary, s_cover = baseline[task]
        control.same_coverage(p_cover, s_cover, ("task", "scope", "field", "vehicle_id"))
        if task == "A":
            strong_metrics = [row for row in ridge_metrics if row["task"] == "A"]
            strong_summary = [row for row in ridge_summary if row["task"] == "A"]
            strong_method = "ridge"
        else:
            strong_metrics, strong_summary, strong_method = p_metrics, p_summary, "history_mean"
        comparisons = [
            ("P_vs_R", normalize(p_metrics), normalize(r_metrics), normalize(p_summary), normalize(r_summary)),
            ("P_vs_statistics", normalize(p_metrics), normalize(s_metrics), normalize(p_summary), normalize(s_summary)),
            ("P_vs_strong", normalize(p_metrics, "neural", "shared_statistical"), normalize(strong_metrics, strong_method, "shared_statistical"),
             normalize(p_summary, "neural", "shared_statistical"), normalize(strong_summary, strong_method, "shared_statistical")),
        ]
        for comparison, left, right, left_summary, right_summary in comparisons:
            fields, vehicles, summary = control.paired_tables(left, right, left_summary, right_summary)
            prefix = dict(training_seed=seed, comparison=comparison)
            paired_fields.extend(dict(row, **prefix) for row in fields)
            paired_vehicles.extend(dict(row, **prefix) for row in vehicles)
            paired_summary.extend(dict(row, **prefix) for row in summary)
    require(set(seed_index) == {(seed, task) for seed in seeds for task in ("A", "B")}, "Seed/task inventory changed")
    for name, rows in (("results_per_vehicle.csv", raw), ("results_summary.csv", summaries), ("results_coverage.csv", coverage),
                       ("comparison_fields.csv", paired_fields), ("comparison_per_vehicle.csv", paired_vehicles),
                       ("comparison_per_seed.csv", paired_summary)):
        train.atomic_csv(out / name, rows)

    grouped = defaultdict(list)
    for row in paired_vehicles:
        grouped[tuple(row[key] for key in ("comparison", "task", "scope", "vehicle_id", "metric"))].append(row)
    vehicle_means = []
    for identity, rows in sorted(grouped.items()):
        require(len(rows) == len(seeds) and {row["training_seed"] for row in rows} == set(seeds), "Unequal training-seed coverage")
        p, ref = (float(np.mean([row[key] for row in rows])) for key in ("P", "R"))
        vehicle_means.append(dict(zip(("comparison", "task", "scope", "vehicle_id", "metric"), identity),
            training_seeds=len(seeds), P_seed_mean=p, reference_seed_mean=ref, candidate_benefit=ref-p,
            seed_benefit_std=float(np.std([row["P_benefit"] for row in rows], ddof=1))))
    train.atomic_csv(out / "comparison_seed_mean_per_vehicle.csv", vehicle_means)
    grouped = defaultdict(list)
    for row in vehicle_means:
        grouped[tuple(row[key] for key in ("comparison", "task", "scope", "metric"))].append(row)
    final = []
    for identity, rows in sorted(grouped.items()):
        delta = np.asarray([row["candidate_benefit"] for row in rows], dtype=np.float64)
        rng = np.random.default_rng(bootstrap_seed)
        sampled = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(axis=1)
        lower, upper = np.quantile(sampled, [.025, .975])
        per_seed = [row for row in paired_summary if row["field"] == OVERALL
                    and tuple(row[key] for key in ("comparison", "task", "scope", "metric")) == identity]
        require(len(per_seed) == len(seeds), "Missing seed macro")
        seed_values = [row["R_macro"] - row["P_macro"] for row in per_seed]
        benefit = float(delta.mean())
        require(math.isclose(benefit, float(np.mean(seed_values)), rel_tol=1e-10, abs_tol=1e-12), "Vehicle/seed mean arithmetic differs")
        final.append(dict(zip(("comparison", "task", "scope", "metric"), identity), training_seeds=len(seeds), vehicles_scored=len(rows),
            P_macro=float(np.mean([row["P_seed_mean"] for row in rows])), reference_macro=float(np.mean([row["reference_seed_mean"] for row in rows])),
            candidate_benefit=benefit, seed_macro_benefit_std=float(np.std(seed_values, ddof=1)),
            minimum_seed_benefit=min(seed_values), maximum_seed_benefit=max(seed_values),
            positive_seeds=sum(value > 0 for value in seed_values), negative_seeds=sum(value < 0 for value in seed_values),
            better_vehicles=sum(delta > 0), worse_vehicles=sum(delta < 0), tied_vehicles=sum(delta == 0),
            vehicle_bootstrap_percentile_lower=float(lower), vehicle_bootstrap_percentile_upper=float(upper),
            bootstrap_replicates=2000, interval_scope="pointwise_vehicle_only_conditional_on_fixed_seeds_exploratory"))
    train.atomic_csv(out / "multiseed_comparison.csv", final)
    return final
