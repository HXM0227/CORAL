#!/usr/bin/env python3
"""Evaluate CORAL on the common test population."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
import time

import numpy as np
import torch

import coral_model as coral_net
import train_coral as coral_training
import evaluation_protocol as evaluation


abc, b, d, f, r, rt, require = evaluation.abc, evaluation.b, evaluation.d, evaluation.f, evaluation.art.r, evaluation.abc.rt, evaluation.require
PREFIX = "evaluate_coral"
STATUS = "complete_evaluate_coral"
VERSION = "CORAL-target"
SCOPE = "internal_development_holdout_supplement"
METHOD = "coral"
TASKS = ("A", "B", "C")
EVALUATION_ANCHORS = (
    "denominators_per_vehicle_field.csv",
    "denominators_per_vehicle.csv",
    "per_vehicle_fields.csv",
    "table3_target.csv",
)
DENOMINATOR_COLS = (
    "candidate_windows", "label_qualified", "label_windows", "label_elements",
    "paired_windows", "paired_elements", "paired_qualified",
)

REPLAY_METRIC_ATOL = 2e-3

COMPARISONS_BY_TASK = {
    "A": ("decay_gating", "decay_gating_seed17", "xgboost", "lightgbm", "random_forest", "catboost", "svr", "transformer", "history_mean", "last"),
    "B": ("decay_gating", "decay_gating_seed17", "mlp", "gru", "lstm", "transformer", "svr", "random_forest", "history_mean", "last"),
    "C": ("decay_gating", "decay_gating_seed17", "transformer", "gru", "lstm", "lightgbm", "xgboost", "history_relative_bias"),
}
FIELD_BREAKDOWN_REFS = {
    "A": ("decay_gating", "decay_gating_seed17", "xgboost", "lightgbm", "random_forest"),
    "B": ("decay_gating", "decay_gating_seed17", "mlp", "gru", "history_mean", "last"),
}


def archived_denominators(path, keys):

    rows = [row for row in r.read_csv(path) if row["method"] == "decay_gating"]
    by_key = {tuple(row[k] for k in keys): row for row in rows}
    require(rows and len(by_key) == len(rows), f"Missing or duplicate EVALUATION denominator rows: {path}")
    return by_key


def check_denominators(rows, archived, keys, names, *, by_field):

    relevant = [row for row in rows if row["method"] in names]
    expected = {(key, method) for key in archived for method in names}
    actual = {(tuple(row[k] for k in keys), row["method"]) for row in relevant}
    require(len(actual) == len(relevant) and actual == expected,
            "coral target vehicle/field grid differs from archived EVALUATION denominators")
    cols = (*DENOMINATOR_COLS, "label_time_blocks", "paired_time_blocks") if by_field else DENOMINATOR_COLS
    for row in relevant:
        key = tuple(row[k] for k in keys)
        old = archived[key]
        for col in cols:
            ref = f.truth(old[col]) if col.endswith("_qualified") else int(old[col])
            require(row[col] == ref, f"EVALUATION denominator differs for {key}/{row['method']}: {col} ({row[col]} != {ref})")
        units = ("windows", "elements", "time_blocks") if by_field else ("windows", "elements")
        for unit in units:
            require(row["paired_" + unit] == row["label_" + unit],
                    f"coral common support does not cover all EVALUATION labels: {key}/{row['method']}/{unit}")
    return relevant


def check_coral_validation(coral_dir, ctx, expected_ctx_bindings):

    root = Path(coral_dir).expanduser().resolve()
    report = coral_training.control.completed_input(root, coral_training.PREFIX, coral_training.STATUS)
    cfg = report["config"]
    coral_training.control.check_code(cfg)
    evaluation.art.development_only(report, expected_ctx_bindings)
    require(
        cfg.get("encoder_version") == coral_net.VERSION
        and cfg.get("parent_encoder_version") == coral_net.PARENT_VERSION
        and cfg.get("evaluation_scope") == abc.SCOPE
        and cfg.get("full_development_validation") is True
        and report.get("full_development_validation") is True,
        f"Unexpected coral validation metadata: {root}",
    )
    exports = report["exports"]
    for name, key in (("coral_model.pt", "encoder_sha256"),
                      ("heads_coral.pt", "heads_sha256"),
                      ("scaler_buffers.pt", "scaler_buffers_sha256")):
        rel = f"{coral_training.ARM}/{name}"
        require(report["files"].get(rel) == exports[key], f"coral export manifest mismatch: {rel}")
    require("scored_fields.csv" in report["files"], f"Missing scored_fields.csv in coral validation dir: {root}")
    seed = int(cfg["adaptation_seed"])
    steps = int(cfg["settings"]["steps"])
    return dict(
        directory=str(root),
        seed=seed,
        steps=steps,
        batch_size=int(cfg["settings"]["batch_size"]),
        b_loss_weight=float(cfg.get("b_loss_weight", coral_training.B_LOSS_WEIGHT)),
        head_c_frozen=bool(cfg.get("head_c_frozen", True)),
        config_sha256=report["config_sha256"],
        report_sha256=f.sha256(root / (coral_training.PREFIX + "_run_report.json")),
        scored_fields_sha256=report["files"]["scored_fields.csv"],
        decay_gating_exports=cfg["decay_gating_exports"],
        exports=exports,
    )


def verify_coral_validation_replay(ctx, split, coral_spec, bundle, batch_size, threads):
    """Verify exact 0.0 B/C encoder reuse and 1-car validation denominator replay before touching target."""
    root = Path(coral_spec["directory"])
    archived = {}
    for row in r.read_csv(root / "scored_fields.csv"):
        if row.get("arm") == coral_training.ARM and row["scope"] == abc.SCOPE and row["method"] == "neural":
            archived[row["vehicle_id"], row["task"], row["field"]] = row
    require(archived, f"No archived coral validation rows in {root / 'scored_fields.csv'}")

    qualification = evaluation.registered_records(ctx.baseline_dir / "task_qualification.csv", split, "validation")
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    replay_rows = []
    bc_reuse = None
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for task in TASKS:
            eligible = []
            for car in split["validation"]:
                rows = [row for (v_id, t_id, _), row in archived.items()
                        if v_id == car and t_id == task and f.truth(row["common_qualified"])]
                if rows:
                    wins = sum(int(row["common_windows"]) for row in rows)
                    eligible.append((len(rows), wins, car))
            require(eligible, f"No qualified validation replay vehicle for coral/{task}")
            # Pick full-field vehicle with smallest window count for fast, complete replay check
            _, _, car = min(eligible, key=lambda item: (-item[0], item[1], item[2]))

            # Verify exact 0.0 B/C shared encoder reuse on a real C-qualified validation window
            if task == "C" and bc_reuse is None:
                for w_row, info in d.window_rows(connection, car):
                    if d.candidate(w_row, "C"):
                        ep, local = ctx.archives.bounded(w_row, info)
                        ex = abc.n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE["C"], ctx.qualified[car])
                        batch_in = abc.n.to_device(abc.train_support_encoder.collate_inputs([ex]), ctx.device)
                        bc_reuse = coral_net.verify_bc_reuse(bundle, batch_in)
                        break
                require(bc_reuse is not None and bc_reuse["exact_zero_drift"], "Failed coral B/C reuse verification")

            result = evaluation.scoring.score_vehicle(
                ctx, connection, car, task, {METHOD: bundle[task]}, {}, {},
                dict(threads=threads, batch_size=batch_size), qualification[car, task], role="validation",
            )
            selected = [row for row in result["field_coverage"] if row["method"] == METHOD and row["label_qualified"]]
            actual = {row["field"]: row for row in result["scores"] if row["method"] == METHOD}
            checked, largest = 0, 0.0
            for row in selected:
                fld = row["field"]
                exp = archived[car, task, fld]
                for cur_k, old_k in (("label_windows", "label_windows"), ("label_elements", "label_elements"),
                                     ("label_time_blocks", "label_time_blocks"), ("paired_windows", "common_windows"),
                                     ("paired_elements", "common_elements"), ("paired_time_blocks", "common_time_blocks")):
                    require(row[cur_k] == int(exp[old_k]),
                            f"coral validation replay denominator differs: {car}/{task}/{fld}/{cur_k}")
                require(row["paired_qualified"] == f.truth(exp["common_qualified"]),
                        f"coral validation replay qualification differs: {car}/{task}/{fld}")
                if not row["paired_qualified"]:
                    continue
                checked += 1
                metrics = ("ndcg", "recall") if task == "C" else ("normalized_mae",)
                for metric in metrics:
                    err = abs(float(actual[fld][metric]) - float(exp[metric]))
                    require(err <= REPLAY_METRIC_ATOL,
                            f"coral validation replay metric drift > {REPLAY_METRIC_ATOL}: {car}/{task}/{fld}/{metric} ({err:.6g})")
                    largest = max(largest, err)
            require(checked > 0, f"Zero checked validation replay fields for {car}/{task}")
            replay_rows.append(dict(
                seed=coral_spec["seed"], vehicle_id=car, task=task, checked_fields=checked,
                max_abs_metric_error=largest, batch_size=batch_size,
            ))
            print(f"[coral replay validation] seed={coral_spec['seed']} {car} {task} fields={checked} max_err={largest:.2e}", flush=True)
    return bc_reuse, replay_rows


def aggregate_coral_seeds(seed_field_rows, seed_names):

    if len(seed_names) == 1:
        only = seed_names[0]
        return [dict(row, method=METHOD) for row in seed_field_rows if row["method"] == only]
    grouped = defaultdict(dict)
    for row in seed_field_rows:
        if row["method"] in seed_names:
            key = (row["vehicle_id"], row["role"], row["task"], row["track"], row["scope"], row["field"])
            grouped[key][row["method"]] = row
    aggregated = []
    for key, by_seed in sorted(grouped.items()):
        require(set(by_seed) == set(seed_names), f"Incomplete coral seed rows for {key}")
        first = by_seed[seed_names[0]]
        for s_name in seed_names[1:]:
            other = by_seed[s_name]
            for col in ("common_windows", "common_elements", "common_qualified"):
                require(other[col] == first[col], f"Seed denominator mismatch for {key}/{col}")
        out = dict(first, method=METHOD)
        for metric in evaluation.scoring.METRICS:
            vals = [by_seed[s][metric] for s in seed_names]
            out[metric] = float(np.mean(vals)) if all(v is not None for v in vals) else None
        aggregated.append(out)
    return aggregated


def load_archived_target_rows(evaluation_dir, extra_dirs=()):

    # Map (task, method, vehicle_id, field) -> row dict
    index = defaultdict(dict)
    present_methods = defaultdict(set)
    sources = [("evaluation", Path(evaluation_dir) / "per_vehicle_fields.csv")]
    for tag, d_path in extra_dirs:
        if d_path is None:
            continue
        root = Path(d_path).expanduser().resolve()
        for cand in ("per_vehicle_fields_target.csv", "per_vehicle_fields.csv"):
            if (root / cand).is_file():
                sources.append((tag, root / cand))
                break

    for _, csv_path in sources:
        for row in r.read_csv(csv_path):
            if row["scope"] != abc.SCOPE or not f.truth(row["common_qualified"]):
                continue
            task, method, car, field = row["task"], row["method"], row["vehicle_id"], row["field"]
            present_methods[task].add(method)
            index[task, method][car, field] = {
                m: (float(row[m]) if row.get(m, "") not in ("", None) else None)
                for m in evaluation.scoring.METRICS
            }
    return index, present_methods


def compute_paired_tables(coral_rows, seed_rows, seed_names, vehicle_coverage, evaluation_index, evaluation_methods,
                          plan, primary_refs, target_cars):


    coral_summary_all = abc.m.summarize(coral_rows)
    coral_macro = {(row["task"], row["method"]): row for row in coral_summary_all if row["field"] == abc.OVERALL}

    seed_summary_rows = []
    seed_macro = {}
    if len(seed_names) > 1:
        for row in abc.m.summarize(seed_rows):
            if row["field"] == abc.OVERALL:
                seed_macro[row["task"], row["method"]] = row


    first_cov_name = seed_names[0]
    cov_counts = defaultdict(Counter)
    for row in vehicle_coverage:
        if row["method"] != first_cov_name:
            continue
        grp = cov_counts[row["task"]]
        grp["pool_vehicles"] += 1
        grp["candidate_vehicles"] += int(row["candidate_windows"] > 0)
        for stage in ("label", "output", "paired"):
            val = row[stage + "_qualified"]
            grp[stage + "_qualified_vehicles"] += int(val if isinstance(val, bool) else f.truth(val))
        for col in ("candidate_windows", "label_windows", "label_elements",
                    "output_windows", "output_elements", "paired_windows", "paired_elements"):
            grp[col] += int(row[col])

    audited = plan["development_audit"]
    main_table = []
    for task in TASKS:
        metric = evaluation.art.PRIMARY_METRIC[task]
        s_row = coral_macro[task, METHOD]
        seed_std = None
        if len(seed_names) > 1:
            s_vals = [float(seed_macro[task, s_name][metric + "_vehicle_macro"]) for s_name in seed_names]
            seed_std = float(np.std(s_vals, ddof=1))
            for s_name in seed_names:
                sm = seed_macro[task, s_name]
                seed_summary_rows.append(dict(
                    task=task, method=s_name, comparison_scope="all_methods_common",
                    primary_metric=metric, score=sm.get(metric + "_vehicle_macro"),
                    recall=sm.get("recall_vehicle_macro"), vehicles_scored=sm.get("vehicles_scored", 0),
                    scope=SCOPE,
                ))
        main_table.append(dict(
            task=task, method=METHOD, comparison_scope="all_methods_common", primary_metric=metric,
            score=s_row.get(metric + "_vehicle_macro"), recall=s_row.get("recall_vehicle_macro"),
            vehicles_scored=s_row.get("vehicles_scored", 0), seeds_scored=len(seed_names),
            seed_std=seed_std, paired_windows=cov_counts[task]["paired_windows"],
            paired_elements=cov_counts[task]["paired_elements"],
            scope=SCOPE, cohort_context=audited["cohort_context"],
            qualification_historical_review_status=audited["qualification_historical_review"]["status"],
            later_selection_use=audited["later_selection_use"],
        ))


    coral_by_task = defaultdict(dict)
    coral_win_by_task = defaultdict(dict)
    for row in coral_rows:
        if row["common_qualified"]:
            coral_by_task[row["task"]][row["vehicle_id"], row["field"]] = row
            coral_win_by_task[row["task"]][row["vehicle_id"], row["field"]] = int(row["common_windows"])


    paired_primary_rows = []
    paired_all_rows = []
    paired_per_vehicle_rows = []
    paired_field_rows = []

    def pair_one(task, metric, ref_name, record_vehicle=False):
        coral_map = coral_by_task[task]
        ref_map = evaluation_index.get((task, ref_name), {})
        if not ref_map:
            return None
        lower_better = task in ("A", "B")
        car_pairs = []
        for car in target_cars:
            flds = sorted(fld for (c, fld) in coral_map if c == car and (car, fld) in ref_map
                          and coral_map[car, fld][metric] is not None and ref_map[car, fld][metric] is not None)
            if not flds:
                continue
            left = float(np.mean([coral_map[car, fld][metric] for fld in flds]))
            right = float(np.mean([ref_map[car, fld][metric] for fld in flds]))
            delta = (right - left) if lower_better else (left - right)
            car_pairs.append(dict(
                task=task, metric=metric, reference=ref_name, vehicle_id=car,
                coral=left, baseline=right, coral_benefit=delta,
                fields_scored=len(flds), common_field_windows=sum(coral_win_by_task[task][car, fld] for fld in flds),
            ))
        if not car_pairs:
            return None
        if record_vehicle:
            paired_per_vehicle_rows.extend(car_pairs)
        stats = evaluation.scoring.paired_statistics(np.array([row["coral_benefit"] for row in car_pairs]))
        return dict(
            task=task, metric=metric, method=METHOD, reference=ref_name,
            vehicles=len(car_pairs),
            coral_mean=float(np.mean([row["coral"] for row in car_pairs])),
            reference_mean=float(np.mean([row["baseline"] for row in car_pairs])),
            bootstrap_replicates=evaluation.scoring.BOOTSTRAP_REPLICATES,
            **stats,
        )


    primary_vs_ref = []
    primary_vs_decay_gating = []
    for task in TASKS:
        metric = evaluation.art.PRIMARY_METRIC[task]
        p_ref = primary_refs[task]
        row_ref = pair_one(task, metric, p_ref, record_vehicle=True)
        require(row_ref is not None, f"Missing EVALUATION primary reference {p_ref} for {task}")
        primary_vs_ref.append(dict(row_ref, family="vs_evaluation_primary_reference"))

        row_decay_gating = pair_one(task, metric, "decay_gating", record_vehicle=True)
        require(row_decay_gating is not None, f"Missing EVALUATION decay_gating scores for {task}")
        primary_vs_decay_gating.append(dict(row_decay_gating, family="vs_decay_gating_parent"))


        comp_list = list(COMPARISONS_BY_TASK[task])
        for m_name in sorted(evaluation_methods[task]):
            if m_name not in comp_list and not m_name.startswith("decay_gating_seed"):
                comp_list.append(m_name)
        metrics_to_score = (metric, "recall") if task == "C" else (metric,)
        for m_col in metrics_to_score:
            for ref_name in comp_list:
                # Avoid duplicate per-vehicle recording for primary refs already recorded
                rec = (m_col == metric and ref_name in ("decay_gating_seed17", "xgboost", "lightgbm", "random_forest", "mlp", "transformer")
                       and ref_name not in (p_ref, "decay_gating"))
                res = pair_one(task, m_col, ref_name, record_vehicle=rec)
                if res is not None:
                    paired_all_rows.append(res)

    evaluation.scoring.apply_holm(primary_vs_ref)
    evaluation.scoring.apply_holm(primary_vs_decay_gating)
    paired_primary_rows.extend(primary_vs_ref)
    paired_primary_rows.extend(primary_vs_decay_gating)

    # 3. Per-field target breakdown for Task A & B
    for task in ("A", "B"):
        metric = "normalized_mae"
        coral_map = coral_by_task[task]
        all_fields = sorted({fld for (_, fld) in coral_map})
        for ref_name in FIELD_BREAKDOWN_REFS[task]:
            ref_map = evaluation_index.get((task, ref_name), {})
            if not ref_map:
                continue
            for fld in all_fields:
                pairs = []
                for car in target_cars:
                    if (car, fld) in coral_map and (car, fld) in ref_map:
                        lv = coral_map[car, fld][metric]
                        rv = ref_map[car, fld][metric]
                        if lv is not None and rv is not None:
                            pairs.append((lv, rv, rv - lv))
                if not pairs:
                    continue
                arr = np.array(pairs)
                stats = evaluation.scoring.paired_statistics(arr[:, 2])
                paired_field_rows.append(dict(
                    task=task, field=fld, method=METHOD, reference=ref_name,
                    vehicles=len(pairs),
                    coral_mean=float(arr[:, 0].mean()),
                    reference_mean=float(arr[:, 1].mean()),
                    rel_change_pct=float((arr[:, 0].mean() - arr[:, 1].mean()) / max(arr[:, 1].mean(), 1e-12) * 100.0),
                    **stats,
                ))

    return dict(
        table_evaluate_coral=main_table,
        seed_scores_evaluate_coral=seed_summary_rows,
        paired_coral_primary=paired_primary_rows,
        paired_coral_all=paired_all_rows,
        paired_coral_per_vehicle=paired_per_vehicle_rows,
        paired_coral_fields=paired_field_rows,
    )


def format_summary(cfg, main_table, paired_primary, paired_all, paired_fields, evaluation_table3_rows):

    lines = [
        f"CORAL Locked Target Holdout Evaluation | scope={SCOPE} | optimizer_updates=0",
        f"Seeds: {cfg['coral_seeds']} | Steps: {cfg['coral_steps']} | Params: {cfg['coral_params']} | Target vehicles: {cfg['target_vehicles']}",
        f"EVALUATION freeze SHA256: {cfg['evaluation_freeze_sha256']}",
        "",
        "=== 1. LOCKED TARGET SUMMARY (coral) ===",
        "task metric vehicles score recall seed_std paired_windows",
    ]
    for row in main_table:
        rec = f"{row['recall']:.6f}" if row["recall"] is not None else "-"
        sd = f"{row['seed_std']:.6f}" if row["seed_std"] is not None else "-"
        lines.append(
            f"{row['task']} {row['primary_metric']} {row['vehicles_scored']} "
            f"{row['score']:.6f} {rec} {sd} {row['paired_windows']}"
        )

    lines.extend([
        "",
        "=== 2. PAIRED TARGET INFERENCE (20,000-rep bootstrap; positive benefit = coral better) ===",
        "family task metric reference n coral ref benefit ci95_lo ci95_hi wins losses ties p_sign p_holm",
    ])
    for row in paired_primary:
        lines.append(
            f"{row['family']} {row['task']} {row['metric']} {row['reference']} {row['vehicles']} "
            f"{row['coral_mean']:.6f} {row['reference_mean']:.6f} {row['benefit']:+.6f} "
            f"[{row['ci95_lower']:+.6f},{row['ci95_upper']:+.6f}] "
            f"{row['wins']}W/{row['losses']}L/{row['ties']}T p={row['p_sign']:.3e} p_holm={row['p_holm']:.3e}"
        )

    lines.extend([
        "",
        "=== 3. KEY COMPETITOR COMPARISONS ON TARGET (A/B/C) ===",
        "task metric reference n coral ref benefit ci95_lo ci95_hi wins losses",
    ])
    key_refs = {
        ("A", "normalized_mae"): ("decay_gating", "decay_gating_seed17", "xgboost", "lightgbm", "random_forest", "catboost", "transformer"),
        ("B", "normalized_mae"): ("decay_gating", "decay_gating_seed17", "mlp", "gru", "lstm", "transformer", "history_mean", "last"),
        ("C", "ndcg"): ("decay_gating", "decay_gating_seed17", "transformer", "gru", "lstm", "lightgbm", "history_relative_bias"),
        ("C", "recall"): ("decay_gating", "decay_gating_seed17", "transformer", "gru", "lstm", "lightgbm", "history_relative_bias"),
    }
    for row in paired_all:
        if row["reference"] in key_refs.get((row["task"], row["metric"]), ()):
            lines.append(
                f"{row['task']} {row['metric']} {row['reference']} {row['vehicles']} "
                f"{row['coral_mean']:.6f} {row['reference_mean']:.6f} {row['benefit']:+.6f} "
                f"[{row['ci95_lower']:+.6f},{row['ci95_upper']:+.6f}] {row['wins']}W/{row['losses']}L"
            )

    lines.extend([
        "",
        "=== 4. FULL FIELD BREAKDOWN ON TARGET (coral vs decay_gating & Strongest External Specialists) ===",
        "task reference field n coral ref benefit rel_pct wins losses",
    ])
    show_field_refs = {("A", "decay_gating"), ("A", "xgboost"), ("A", "random_forest"), ("B", "decay_gating"), ("B", "mlp")}
    for row in paired_fields:
        if (row["task"], row["reference"]) in show_field_refs:
            lines.append(
                f"{row['task']} {row['reference']} {row['field']} {row['vehicles']} "
                f"{row['coral_mean']:.5f} {row['reference_mean']:.5f} {row['benefit']:+.5f} "
                f"({row['rel_change_pct']:+.2f}%) {row['wins']}W/{row['losses']}L"
            )

    if evaluation_table3_rows:
        lines.extend(["", "=== 5. FULL TARGET LEADERBOARD (coral + Archived EVALUATION Table 3) ==="])
        for task in TASKS:
            lower_better = task in ("A", "B")
            coral_row = next(r_ for r_ in main_table if r_["task"] == task)
            entries = [(METHOD, float(coral_row["score"]), coral_row["recall"])]
            for xr in evaluation_table3_rows:
                if xr["task"] == task and xr["score"] not in ("", None):
                    rec = float(xr["recall"]) if xr.get("recall", "") not in ("", None) else None
                    entries.append((xr["method"], float(xr["score"]), rec))
            entries.sort(key=lambda item: item[1] if lower_better else -item[1])
            lines.append(f"-- Task {task} ({'lower better' if lower_better else 'higher better'}) --")
            for rank, (m_name, score, rec) in enumerate(entries[:10], 1):
                rec_s = f" | recall={rec:.6f}" if rec is not None else ""
                mark = "  <-- CORAL" if m_name == METHOD else ""
                lines.append(f"  #{rank:2d} {m_name:24s} {score:.6f}{rec_s}{mark}")
    return "\n".join(lines) + "\n"


def run(args):
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    coral_dirs = [p.expanduser().resolve() for p in args.coral_dir]
    require(len(coral_dirs) == len(set(coral_dirs)), "Duplicate --coral-dir passed")


    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    evaluation_report_path = evaluation_dir / evaluation.REPORT
    evaluation_report = b.read_json(evaluation_report_path)
    require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_digest,
            "EVALUATION directory does not hold a completed, sealed target evaluation")
    rt.check_files(evaluation_dir, {name: evaluation_report["files"][name] for name in EVALUATION_ANCHORS})

    protected = [evaluation_dir, *coral_dirs]
    for p in protected:
        require(out_dir != p and out_dir not in p.parents and p not in out_dir.parents,
                f"Output directory overlaps an archived input directory: {p}")


    request = plan["request"]
    ctx, split, steps = evaluation.open_context(dict(request, paths=dict(request["paths"], output_dir=str(out_dir))))
    ctx_bindings = evaluation.art.context_bindings(ctx)
    require(split == plan["split"] and steps == plan["protocol"]["steps"]
            and ctx_bindings == plan["context_sha256"]
            and evaluation.runtime(ctx, plan["baseline_jobs"]) == plan["runtime"],
            "EVALUATION data, split or runtime differs from the frozen protocol")


    for name, digest in plan["files"].items():
        path = Path(name)
        if path.suffix == ".py" or path == ctx.baseline_dir / "task_qualification.csv":
            require(path.is_file() and f.sha256(path) == digest, f"EVALUATION frozen dependency changed: {path}")


    coral_specs = [check_coral_validation(d_path, ctx, ctx_bindings) for d_path in coral_dirs]
    coral_specs.sort(key=lambda item: item["seed"])
    seeds = [spec["seed"] for spec in coral_specs]
    require(len(seeds) == len(set(seeds)), f"Duplicate coral adaptation seeds: {seeds}")
    require(len({spec["steps"] for spec in coral_specs}) == 1, "All coral seeds must share the same training step budget")
    seed_names = [METHOD] if len(coral_specs) == 1 else [f"{METHOD}_seed{s}" for s in seeds]

    options = dict(request["options"], batch_size=args.eval_batch_size)
    config = dict(
        version=VERSION,
        method=METHOD,
        scope=SCOPE,
        evaluation_dir=str(evaluation_dir),
        evaluation_freeze_sha256=evaluation_digest,
        evaluation_report_sha256=f.sha256(evaluation_report_path),
        evaluation_anchors={name: evaluation_report["files"][name] for name in EVALUATION_ANCHORS},
        coral_runs=coral_specs,
        coral_seeds=seeds,
        coral_steps=coral_specs[0]["steps"],
        coral_params=coral_specs[0]["exports"]["total_new_params"],
        target_vehicles=len(split["target"]),
        scoring_options=options,
        code_sha256={
            Path(mod.__file__).name: f.sha256(Path(mod.__file__))
            for mod in (sys.modules[__name__], coral_net, coral_training, evaluation, evaluation.scoring, evaluation.art)
        },
        optimizer_updates=0,
        target_used=True,
    )
    digest = b.canonical_hash(config)

    with rt.run_directory(ctx, args, config, PREFIX) as out:
        done = rt.read_completed(out, PREFIX, digest, STATUS)
        if done is not None:
            print((out / "evaluate_coral_summary.txt").read_text(encoding="utf-8"), end="", flush=True)
            return done

        try:
            print(
                f"[coral TARGET] method={METHOD} | seeds={seeds} | steps={config['coral_steps']} | "
                f"device={ctx.device} | eval_batch={options['batch_size']} | target_cars={len(split['target'])}",
                flush=True,
            )

            bundles = {}
            bc_reuses = {}
            replay_rows = []
            for s_name, spec in zip(seed_names, coral_specs):
                bundle = coral_training.load_coral_bundle(spec["directory"], ctx.device)
                bc_r, rep_r = verify_coral_validation_replay(
                    ctx, split, spec, bundle, options["batch_size"], options["threads"]
                )
                bundles[s_name] = bundle
                bc_reuses[s_name] = bc_r
                replay_rows.extend(rep_r)

            f.atomic_json(out / "bc_reuse_check.json", bc_reuses)
            abc.train.atomic_csv(out / "validation_replay.csv", replay_rows)


            registration = evaluation.registered_records(ctx.baseline_dir / "task_qualification.csv", split, "target")
            field_keys, vehicle_keys = ("vehicle_id", "task", "field"), ("vehicle_id", "task")
            old_fields = archived_denominators(evaluation_dir / EVALUATION_ANCHORS[0], field_keys)
            old_vehicles = archived_denominators(evaluation_dir / EVALUATION_ANCHORS[1], vehicle_keys)

            raw_scores, field_coverage, vehicle_coverage = [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            t0 = time.perf_counter()
            from threadpoolctl import threadpool_limits
            with closing(sqlite3.connect(uri, uri=True)) as connection, threadpool_limits(limits=options["threads"]):
                for task in TASKS:
                    ckpt_dir = out / "checkpoints" / task
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    task_models = {s_name: bundles[s_name][task] for s_name in seed_names}
                    for i, car in enumerate(split["target"], 1):
                        result = evaluation.vehicle_result(
                            ckpt_dir, digest, ctx, car, task,
                            lambda: evaluation.scoring.score_vehicle(
                                ctx, connection, car, task, task_models, {}, {}, options, registration[car, task],
                            ),
                        )
                        raw_scores.extend(row for row in result["scores"] if row["method"] in task_models)
                        field_coverage.extend(row for row in result["field_coverage"] if row["method"] in task_models)
                        vehicle_coverage.extend(row for row in result["vehicle_coverage"] if row["method"] in task_models)
                        if i == 1 or i % 15 == 0 or i == len(split["target"]):
                            elapsed = time.perf_counter() - t0
                            print(f"[coral TARGET {task}] {i:3d}/{len(split['target'])} {car} ({elapsed:.1f}s)", flush=True)


            field_coverage = check_denominators(field_coverage, old_fields, field_keys, seed_names, by_field=True)
            vehicle_coverage = check_denominators(vehicle_coverage, old_vehicles, vehicle_keys, seed_names, by_field=False)

            coral_rows = aggregate_coral_seeds(raw_scores, seed_names)
            extra_dirs = []
            if args.evaluate_series_dir is not None:
                extra_dirs.append(("train_series", args.evaluate_series_dir))
            if args.series_tsfm_target_dir is not None:
                extra_dirs.append(("series_tsfm", args.series_tsfm_target_dir))
            evaluation_index, evaluation_methods = load_archived_target_rows(evaluation_dir, extra_dirs)
            evaluation_table3 = list(r.read_csv(evaluation_dir / EVALUATION_ANCHORS[3]))

            tables = compute_paired_tables(
                coral_rows, raw_scores, seed_names, vehicle_coverage, evaluation_index, evaluation_methods,
                plan, plan["primary_references"], split["target"],
            )


            to_write = [
                ("table_evaluate_coral.csv", tables["table_evaluate_coral"]),
                ("paired_coral_primary.csv", tables["paired_coral_primary"]),
                ("paired_coral_all.csv", tables["paired_coral_all"]),
                ("paired_coral_per_vehicle.csv", tables["paired_coral_per_vehicle"]),
                ("paired_coral_fields.csv", tables["paired_coral_fields"]),
                ("per_vehicle_fields_target.csv", coral_rows),
                ("denominators_per_vehicle_field_target.csv", field_coverage),
                ("denominators_per_vehicle_target.csv", vehicle_coverage),
            ]
            if tables["seed_scores_evaluate_coral"]:
                to_write.append(("seed_scores_evaluate_coral.csv", tables["seed_scores_evaluate_coral"]))
                to_write.append(("per_vehicle_fields_seeds_target.csv", raw_scores))
            for filename, rows in to_write:
                abc.train.atomic_csv(out / filename, rows)

            summary_text = format_summary(
                config, tables["table_evaluate_coral"], tables["paired_coral_primary"],
                tables["paired_coral_all"], tables["paired_coral_fields"], evaluation_table3,
            )
            (out / "evaluate_coral_summary.txt").write_text(summary_text, encoding="utf-8")

            report = dict(
                status=STATUS,
                version=VERSION,
                method=METHOD,
                scope=SCOPE,
                config=config,
                config_sha256=digest,
                evaluation_freeze_sha256=evaluation_digest,
                bc_reuse=bc_reuses,
                validation_replay=replay_rows,
                target_summary=tables["table_evaluate_coral"],
                paired_primary=tables["paired_coral_primary"],
                optimizer_updates=0,
                target_used=True,
                completed_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            rt.write_completed(out, PREFIX, report)
            print("\n" + summary_text, flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--coral-dir", type=Path, required=True, action="append",
                     help="Completed coral validation directory (repeat for multi-seed e.g. seed17/29/43)")
    cli.add_argument("--evaluation-dir", type=Path, required=True,
                     help="Completed, sealed EVALUATION target directory (containing freeze.json & evaluation_run_report.json)")
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="New output directory for locked coral target evaluation")
    cli.add_argument("--series-full-target-dir", type=Path, default=None,
                     help="Optional completed time-series target directory for direct pairing")
    cli.add_argument("--series-tsfm-target-dir", type=Path, default=None,
                     help="Optional completed SERIES TSFM target directory for direct pairing")
    cli.add_argument("--eval-batch-size", type=abc.positive, default=32,
                     help="Inference batch size matching frozen coral validation (default 32)")
    cli.add_argument("--resume", action="store_true",
                     help="Verify and resume committed per-vehicle target checkpoints")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
