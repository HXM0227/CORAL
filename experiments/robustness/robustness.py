#!/usr/bin/env python3
"""Measure robustness to outages, corrupted frames and reduced sampling rates."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import sampling_keys as sampling
import json
import math
from pathlib import Path
import sqlite3
import time
import warnings

import numpy as np
import torch

import coral_model as coral_net
import train_coral as coral_training
import evaluate_coral
import perturbations as perturb
import evaluation_protocol as evaluation


abc, b, d, f, r, rt, require = evaluation.abc, evaluation.b, evaluation.d, evaluation.f, evaluation.art.r, evaluation.abc.rt, evaluation.require
PREFIX = "robustness"
STATUS = "complete_robustness"
VERSION = "CORAL-robustness"

DEFAULT_A_BASELINES = ("random_forest", "xgboost", "transformer", "saits", "timesnet")
DEFAULT_B_BASELINES = ("mlp", "transformer", "patchtst", "itransformer", "dlinear")
DEFAULT_C_BASELINES = ("transformer", "patchtst_voltage_rank", "itransformer_voltage_rank")
PRIMARY_REFS_BY_TASK = {
    "A": ("coral_no_phys", "random_forest", "xgboost"),
    "B": ("coral_no_phys", "mlp", "itransformer"),
    "C": ("coral_no_phys", "transformer", "history_relative_bias"),
}


def parse_csv_list(raw):
    if not raw or raw.strip().lower() in ("none", "off", ""):
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def select_stratified_windows(rows_with_info, car, task, cap):
    """Select up to `cap` windows deterministically via round-robin across time blocks.

    When `cap <= 0` or `len(rows) <= cap`, retains all candidate windows.
    """
    cands = [(row, info) for row, info in rows_with_info if d.candidate(row, task)]
    if cap <= 0 or len(cands) <= cap:
        return cands
    by_block = defaultdict(list)
    for row, info in cands:
        key = hashlib.sha256(f"{sampling.OUTAGE}{car}:{task}:{row['window_id']}".encode("utf-8")).hexdigest()
        by_block[int(row["time_block"])].append((key, row, info))
    for blk in by_block:
        by_block[blk].sort(key=lambda item: item[0])
    blocks = sorted(by_block)
    chosen = []
    pos = {blk: 0 for blk in blocks}
    while len(chosen) < cap:
        progressed = False
        for blk in blocks:
            if pos[blk] < len(by_block[blk]):
                _, row, info = by_block[blk][pos[blk]]
                pos[blk] += 1
                chosen.append((row, info))
                progressed = True
                if len(chosen) >= cap:
                    break
        if not progressed:
            break
    return chosen


@torch.inference_mode()
def predict_batch_robustness(examples, task, population_models, tabular, neural, device, threads,
                     method_batches=None, default_batch=32):


    n_ex = len(examples)
    rows = [{} for _ in range(n_ex)]
    if not n_ex:
        return rows
    method_batches = method_batches or {}
    groups = defaultdict(lambda: ({}, {}, {}))
    for models, slot in ((population_models, 0), (tabular, 1), (neural, 2)):
        for name, model in models.items():
            bsz = int(method_batches.get(name, default_batch))
            groups[max(1, bsz)][slot][name] = model

    key = task.lower()
    for bsz, (fm_grp, tab_grp, neu_grp) in groups.items():
        for offset in range(0, n_ex, bsz):
            chunk = examples[offset:offset + bsz]
            inputs = [ex["inputs"] for ex in chunk]
            if tab_grp:
                tab_preds = evaluation.scoring.predict_tabular(inputs, task, tab_grp, threads)
                for i, pred_map in enumerate(tab_preds, offset):
                    rows[i].update(pred_map)
            if fm_grp or neu_grp:
                batch = abc.n.to_device(abc.train_support_encoder.collate_inputs(chunk), device)
                base = batch["x"].new_zeros((*batch["entity_exists"].shape, abc.n.CHANNELS))
                if task == "B" and fm_grp:
                    for i, ex in enumerate(chunk):
                        past = ex["past_base"]
                        base[i, :len(past)] = torch.from_numpy(past).to(device)
                expected_shape = (len(chunk), *abc.models.output_shape({"x": batch["x"][0]}, task))
                for name, model in {**neu_grp, **fm_grp}.items():
                    try:
                        out = model(batch, base) if name in fm_grp else None
                        val = out[key] if out is not None else model(batch)
                        require(val.shape == expected_shape, f"Wrong output shape: {task}/{name}")
                        arr = val.detach().float().cpu().numpy()
                    except Exception:
                        arr = np.full(expected_shape, np.nan, dtype=np.float32)
                    for i, sample in enumerate(inputs):
                        entities = sample["x"].shape[1]
                        rows[offset + i][name] = arr[i, :, :entities] if task == "A" else arr[i, :entities]
    return rows


def score_examples_for_scenario(examples, spec, models_for_task, scaler, device, threads,
                                coral_seed_names, method_batches, eval_batch_size):
    """Score one scenario on one vehicle's perturbed examples; return compact per-field stats dict."""
    task = spec.task
    population_models = models_for_task["population"]
    tabular = models_for_task["tabular"]
    neural = models_for_task["neural"]
    stat_names = list(evaluation.art.statistical_methods(task))
    ml_raw_names = [*population_models.keys(), *tabular.keys(), *neural.keys()]
    all_raw_names = [*ml_raw_names, *stat_names]
    multi_seed_coral = len(coral_seed_names) > 1
    agg_coral_name = "coral" if multi_seed_coral else None
    publish_names = [*([agg_coral_name] if multi_seed_coral else []), *all_raw_names]

    preds = predict_batch_robustness(
        examples, task, population_models, tabular, neural, device, threads,
        method_batches=method_batches, default_batch=eval_batch_size,
    )

    label_key = task.lower()
    # Per-field accumulator (JSON-serializable scalars only!)
    acc = {}

    def ensure_field(fld):
        if fld not in acc:
            acc[fld] = {
                "label_windows": 0, "label_elements": 0,
                "ml_common_windows": 0, "ml_common_elements": 0,
                "valid_windows": {m: 0 for m in publish_names},
                "valid_elements": {m: 0 for m in publish_names},
                "ml_common_valid": {m: 0 for m in publish_names},
                # Sums on ML-common denominator (for paired ML comparisons)
                "sum_abs": {m: 0.0 for m in publish_names},
                "sum_sq": {m: 0.0 for m in publish_names},
                "sum_ndcg": {m: 0.0 for m in publish_names},
                "sum_recall": {m: 0.0 for m in publish_names},
                # Standalone sums on each method's own valid outputs (important for stat refs at W=300!)
                "own_windows": {m: 0 for m in publish_names},
                "own_sum_abs": {m: 0.0 for m in publish_names},
                "own_sum_ndcg": {m: 0.0 for m in publish_names},
                "own_sum_recall": {m: 0.0 for m in publish_names},
            }
        return acc[fld]

    for ex, pred_map in zip(examples, preds):
        labels = ex["targets"][label_key + "_mask"].numpy()
        if not labels.any():
            continue
        truth = ex["targets"][label_key].numpy()
        field_indices = ex["targets"]["field_index"].numpy()
        stats = ex["statistical"]
        outputs = {name: (pred_map[name] if name in pred_map else stats[name]) for name in all_raw_names}
        if multi_seed_coral:

            seed_arrs = [np.asarray(outputs[s], dtype=np.float64) for s in coral_seed_names]
            outputs["coral"] = np.mean(seed_arrs, axis=0).astype(np.float32)

        if task == "C":
            cells = ex["layout"]["cell"]
            fld_labels = labels[cells]
            elems = int(fld_labels.sum())
            if elems == 0:
                continue
            ranking = ex["ranking"]
            slot = ensure_field("low_voltage_ranking")
            slot["label_windows"] += 1
            slot["label_elements"] += elems
            fld_outs = {
                name: (np.asarray(outputs[name])[cells] if (name in pred_map or name == "coral") else np.asarray(outputs[name]))
                for name in publish_names
            }
            ready = {
                name: bool(len(val) == len(fld_labels) and np.isfinite(val[fld_labels]).all())
                for name, val in fld_outs.items()
            }
            for name in publish_names:
                if ready[name]:
                    slot["valid_windows"][name] += 1
                    slot["valid_elements"][name] += elems
                    ndcg, rec = b.tie_aware_ranking(
                        fld_outs[name], ranking["relevance"], fld_labels, ranking["relevant_set"], ranking["k"]
                    )
                    slot["own_windows"][name] += 1
                    slot["own_sum_ndcg"][name] += ndcg
                    slot["own_sum_recall"][name] += rec
            ml_ok = all(ready[m] for m in ml_raw_names)
            if ml_ok:
                slot["ml_common_windows"] += 1
                slot["ml_common_elements"] += elems
                for name in publish_names:
                    if ready[name]:
                        ndcg, rec = b.tie_aware_ranking(
                            fld_outs[name], ranking["relevance"], fld_labels, ranking["relevant_set"], ranking["k"]
                        )
                        slot["ml_common_valid"][name] += 1
                        slot["sum_ndcg"][name] += ndcg
                        slot["sum_recall"][name] += rec
        else:
            active_fids = np.unique(field_indices[labels.any(axis=0) if task == "A" else labels])
            for fid in active_fids:
                if fid < 0:
                    continue
                fld = abc.n.FIELDS[int(fid)]
                if spec.target_fields and fld not in spec.target_fields:
                    continue
                f_mask = labels & (field_indices == int(fid))
                elems = int(f_mask.sum())
                if elems == 0:
                    continue
                scale = float(scaler["fields"][fld]["scale"])
                slot = ensure_field(fld)
                slot["label_windows"] += 1
                slot["label_elements"] += elems
                y_true = truth[f_mask].astype(np.float64) * scale
                valid_masks = {}
                for name in publish_names:
                    pred_v = np.asarray(outputs[name])[f_mask].astype(np.float64) * scale
                    fin = np.isfinite(pred_v)
                    cnt = int(fin.sum())
                    valid_masks[name] = (cnt == elems, pred_v, fin)
                    if cnt == elems:
                        slot["valid_windows"][name] += 1
                        slot["valid_elements"][name] += elems
                        err = pred_v - y_true
                        slot["own_windows"][name] += 1
                        slot["own_sum_abs"][name] += float(np.abs(err).mean())
                    elif cnt > 0:
                        slot["valid_elements"][name] += cnt
                ml_ok = all(valid_masks[m][0] for m in ml_raw_names)
                if ml_ok:
                    slot["ml_common_windows"] += 1
                    slot["ml_common_elements"] += elems
                    for name in publish_names:
                        ok, pred_v, _ = valid_masks[name]
                        if ok:
                            err = pred_v - y_true
                            slot["ml_common_valid"][name] += 1
                            slot["sum_abs"][name] += float(np.abs(err).mean())
                            slot["sum_sq"][name] += float((err * err).mean())
    return acc


def process_vehicle(car, ctx, connection, scenarios, models_by_task, coral_seed_names,
                    phys_center, phys_scale, options, run_stability):

    all_rows = list(d.window_rows(connection, car))
    if not all_rows:
        return {"vehicle_id": car, "is_dual_motor": False, "scenarios": {}, "physics": []}

    # Inspect motor count from first available episode (zero extra disk cost: cached immediately!)
    first_ep, _ = ctx.archives.bounded(all_rows[0][0], all_rows[0][1])
    is_dual = ("motor_values" in first_ep) and (len(first_ep["motor_ids"]) >= 2)
    cap = options["dual_motor_max_windows"] if is_dual else options["max_windows_per_vehicle"]

    # Deterministic stratified candidate selection per task
    tasks_needed = sorted({spec.task for spec in scenarios if (not spec.dual_motor_only or is_dual)})
    if run_stability and "B" not in tasks_needed:
        tasks_needed.append("B")

    selected_by_task = {
        task: select_stratified_windows(all_rows, car, task, cap) for task in tasks_needed
    }

    # Materialize every unique selected bounded window episode ONCE in hot RAM
    hot = {}
    for task, pairs in selected_by_task.items():
        for row, info in pairs:
            wid = row["window_id"]
            if wid not in hot:
                hot[wid] = ctx.archives.bounded(row, info)


    qual_car = ctx.qualified.get(car, {})
    scenario_results = {}
    for spec in scenarios:
        if spec.dual_motor_only and not is_dual:
            continue
        pairs = selected_by_task.get(spec.task, [])
        if not pairs:
            continue
        examples = []
        for row, _ in pairs:
            ep, local = hot[row["window_id"]]
            ex = perturb.make_perturbed_example(ep, local, ctx.scaler, ctx.settings, spec, qual_car)
            if ex is not None:
                examples.append(ex)
        if not examples:
            continue
        scenario_results[spec.name] = score_examples_for_scenario(
            examples, spec, models_by_task[spec.task], ctx.scaler, ctx.device,
            options["threads"], coral_seed_names, options["method_batches"], options["eval_batch_size"],
        )


    physics_rows = []
    if run_stability:
        clean_pairs = selected_by_task.get("B") or selected_by_task.get("A") or []
        clean_examples = []
        clean_wids = []
        for row, _ in clean_pairs:
            ep, local = hot[row["window_id"]]
            ex = abc.n.make_example(ep, local, ctx.scaler, ctx.settings, "B", qual_car)
            clean_examples.append(ex)
            clean_wids.append(row["window_id"])
        bsz = options["eval_batch_size"]
        for offset in range(0, len(clean_examples), bsz):
            chunk = clean_examples[offset:offset + bsz]
            batch = abc.n.to_device(abc.train_support_encoder.collate_inputs(chunk), ctx.device)
            inv_list = perturb.extract_physics_invariants(batch, phys_center, phys_scale)
            for wid, inv in zip(clean_wids[offset:offset + bsz], inv_list):
                inv["vehicle_id"] = car
                inv["window_id"] = wid
                physics_rows.append(inv)

    hot.clear()
    return {
        "vehicle_id": car,
        "is_dual_motor": is_dual,
        "selected_counts": {k: len(v) for k, v in selected_by_task.items()},
        "scenarios": scenario_results,
        "physics": physics_rows,
    }


def aggregate_robustness_results(car_payloads, scenarios, scaler, coral_seed_names):
    """Aggregate per-vehicle checkpoint payloads into publication CSV tables & paired CIs."""
    spec_by_name = {s.name: s for s in scenarios}
    coral_key = "coral"
    # Collect per-vehicle-field scores and coverage per scenario
    # scores_by_scen[scen_name][method][car][field] = dict(metric_val, mae, ndcg, recall, valid_rate, ...)
    per_vehicle_rows = []
    scen_method_car_fields = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    scen_method_cov = defaultdict(lambda: defaultdict(lambda: Counter()))

    for payload in car_payloads:
        car = payload["vehicle_id"]
        for scen_name, field_map in payload["scenarios"].items():
            spec = spec_by_name[scen_name]
            task = spec.task
            for fld, slot in field_map.items():
                lab_w = int(slot["label_windows"])
                lab_e = int(slot["label_elements"])
                com_w = int(slot["ml_common_windows"])
                com_e = int(slot["ml_common_elements"])
                scale = 1.0 if task == "C" else float(scaler["fields"][fld]["scale"])
                for method in slot["valid_windows"]:
                    if len(coral_seed_names) > 1 and method in coral_seed_names:
                        continue
                    vw = int(slot["valid_windows"][method])
                    ve = int(slot["valid_elements"][method])
                    ow = int(slot["own_windows"][method])
                    cov = scen_method_cov[scen_name, fld][method]
                    cov["label_windows"] += lab_w
                    cov["label_elements"] += lab_e
                    cov["ml_common_windows"] += com_w
                    cov["ml_common_elements"] += com_e
                    cov["valid_windows"] += vw
                    cov["valid_elements"] += ve


                    cm_ok = int(slot.get("ml_common_valid", {}).get(method, 0))
                    if task == "C":
                        if com_w > 0 and cm_ok == com_w:
                            ndcg = slot["sum_ndcg"][method] / com_w
                            rec = slot["sum_recall"][method] / com_w
                            used_w = com_w
                        elif ow > 0:
                            ndcg = slot["own_sum_ndcg"][method] / ow
                            rec = slot["own_sum_recall"][method] / ow
                            used_w = ow
                        else:
                            ndcg, rec, used_w = None, None, 0
                        rec_d = dict(primary=ndcg, secondary=rec, mae=None, nmae=None,
                                     ndcg=ndcg, recall=rec, used_windows=used_w,
                                     valid_rate=(ve / lab_e if lab_e > 0 else 0.0))
                    else:
                        if com_w > 0 and cm_ok == com_w:
                            mae = slot["sum_abs"][method] / com_w
                            nmae = mae / scale
                            used_w = com_w
                        elif ow > 0:
                            mae = slot["own_sum_abs"][method] / ow
                            nmae = mae / scale
                            used_w = ow
                        else:
                            mae, nmae, used_w = None, None, 0
                        rec_d = dict(primary=nmae, secondary=mae, mae=mae, nmae=nmae,
                                     ndcg=None, recall=None, used_windows=used_w,
                                     valid_rate=(ve / lab_e if lab_e > 0 else 0.0))
                    if rec_d["primary"] is not None:
                        scen_method_car_fields[scen_name][method][car][fld] = rec_d
                        per_vehicle_rows.append(dict(
                            part=spec.part, group=spec.group, scenario=scen_name, param=spec.param,
                            task=task, field=fld, method=method, vehicle_id=car,
                            label_windows=lab_w, ml_common_windows=com_w, valid_windows=vw,
                            valid_output_rate=rec_d["valid_rate"],
                            normalized_mae=rec_d["nmae"], mae_phys=rec_d["mae"],
                            ndcg=rec_d["ndcg"], recall=rec_d["recall"],
                        ))

    # 1. Scenario summary table (per-field + OVERALL macro across vehicles!)
    summary_rows = []
    for spec in scenarios:
        sn = spec.name
        if sn not in scen_method_car_fields:
            continue
        task = spec.task
        methods = sorted(scen_method_car_fields[sn].keys(),
                         key=lambda m: (0 if m == coral_key else 1 if m == "coral_no_phys" else 2, m))
        all_fields = sorted({fld for m in methods for cmap in scen_method_car_fields[sn][m].values() for fld in cmap})
        # Compute OVERALL (vehicle macro of field means) and each individual field
        field_scopes = ["OVERALL"] + (all_fields if len(all_fields) > 1 or task != "C" else [])
        for fscope in field_scopes:
            for method in methods:
                car_vals, car_sec, car_vrate = [], [], []
                tot_com_w = 0
                for car, fmap in sorted(scen_method_car_fields[sn][method].items()):
                    if fscope == "OVERALL":
                        vals = [d_["primary"] for d_ in fmap.values() if d_["primary"] is not None]
                        secs = [d_["secondary"] for d_ in fmap.values() if d_["secondary"] is not None]
                        vr = [d_["valid_rate"] for d_ in fmap.values()]
                    else:
                        if fscope not in fmap:
                            continue
                        vals = [fmap[fscope]["primary"]]
                        secs = [fmap[fscope]["secondary"]] if fmap[fscope]["secondary"] is not None else []
                        vr = [fmap[fscope]["valid_rate"]]
                    if vals:
                        car_vals.append(float(np.mean(vals)))
                        if secs:
                            car_sec.append(float(np.mean(secs)))
                        car_vrate.append(float(np.mean(vr)))
                if fscope == "OVERALL":
                    tot_lab_e = sum(scen_method_cov[sn, fld][method]["label_elements"] for fld in all_fields)
                    tot_val_e = sum(scen_method_cov[sn, fld][method]["valid_elements"] for fld in all_fields)
                    tot_com_w = max((scen_method_cov[sn, fld][method]["ml_common_windows"] for fld in all_fields), default=0)
                else:
                    c = scen_method_cov[sn, fscope][method]
                    tot_lab_e, tot_val_e, tot_com_w = c["label_elements"], c["valid_elements"], c["ml_common_windows"]
                summary_rows.append(dict(
                    part=spec.part, group=spec.group, scenario=sn, param=spec.param,
                    task=task, field=fscope, method=method,
                    primary_metric=("ndcg" if task == "C" else "normalized_mae"),
                    vehicles_scored=len(car_vals),
                    score=(float(np.mean(car_vals)) if car_vals else None),
                    secondary_metric=("recall" if task == "C" else "mae_phys"),
                    secondary_score=(float(np.mean(car_sec)) if car_sec else None),
                    valid_output_rate=(tot_val_e / tot_lab_e if tot_lab_e > 0 else 0.0),
                    ml_common_windows=tot_com_w,
                ))


    paired_rows = []
    for spec in scenarios:
        sn = spec.name
        if sn not in scen_method_car_fields or coral_key not in scen_method_car_fields[sn]:
            continue
        task = spec.task
        lower_better = task in ("A", "B")
        coral_cars = scen_method_car_fields[sn][coral_key]
        group_rows = []
        for ref in sorted(scen_method_car_fields[sn].keys()):
            if ref == coral_key:
                continue
            ref_cars = scen_method_car_fields[sn][ref]
            deltas, lefts, rights = [], [], []
            for car in sorted(set(coral_cars) & set(ref_cars)):
                common_f = sorted(set(coral_cars[car]) & set(ref_cars[car]))
                if not common_f:
                    continue
                l_val = float(np.mean([coral_cars[car][fld]["primary"] for fld in common_f]))
                r_val = float(np.mean([ref_cars[car][fld]["primary"] for fld in common_f]))
                deltas.append((r_val - l_val) if lower_better else (l_val - r_val))
                lefts.append(l_val)
                rights.append(r_val)
            if not deltas:
                continue
            stats = evaluation.scoring.paired_statistics(np.asarray(deltas, dtype=np.float64))
            l_mean, r_mean = float(np.mean(lefts)), float(np.mean(rights))
            rel_pct = (100.0 * stats["benefit"] / r_mean) if (r_mean and abs(r_mean) > 1e-12) else None
            row = dict(
                part=spec.part, group=spec.group, scenario=sn, param=spec.param,
                task=task, metric=("ndcg" if task == "C" else "normalized_mae"),
                reference=ref, vehicles=len(deltas),
                coral_mean=l_mean, reference_mean=r_mean, rel_gain_pct=rel_pct,
                p_holm=None, **stats,
            )
            group_rows.append(row)
        # Apply Holm across references within each scenario
        if group_rows:
            evaluation.scoring.apply_holm(group_rows)
            paired_rows.extend(group_rows)


    filtering_gate_rows = []
    filtering_groups = defaultdict(dict)
    for spec in scenarios:
        if spec.part == "FILTERING":
            filtering_groups[spec.group][spec.gate_on] = spec
    for grp, pair in sorted(filtering_groups.items()):
        if True not in pair or False not in pair:
            continue
        spec_on, spec_off = pair[True], pair[False]
        task = spec_on.task
        lower_better = task in ("A", "B")
        if spec_on.name not in scen_method_car_fields or spec_off.name not in scen_method_car_fields:
            continue
        common_methods = sorted(
            set(scen_method_car_fields[spec_on.name]) & set(scen_method_car_fields[spec_off.name]),
            key=lambda m: (0 if m == coral_key else 1 if m == "coral_no_phys" else 2, m),
        )
        for method in common_methods:
            on_cars = scen_method_car_fields[spec_on.name][method]
            off_cars = scen_method_car_fields[spec_off.name][method]
            deltas, on_vals, off_vals = [], [], []
            for car in sorted(set(on_cars) & set(off_cars)):
                cf = sorted(set(on_cars[car]) & set(off_cars[car]))
                if not cf:
                    continue
                v_on = float(np.mean([on_cars[car][fld]["primary"] for fld in cf]))
                v_off = float(np.mean([off_cars[car][fld]["primary"] for fld in cf]))
                # Positive damage = Gate OFF is worse than Gate ON
                dmg = (v_off - v_on) if lower_better else (v_on - v_off)
                deltas.append(dmg)
                on_vals.append(v_on)
                off_vals.append(v_off)
            if not deltas:
                continue
            st = evaluation.scoring.paired_statistics(np.asarray(deltas, dtype=np.float64))
            m_on, m_off = float(np.mean(on_vals)), float(np.mean(off_vals))
            ratio = (m_off / m_on) if (lower_better and m_on > 1e-12) else None
            filtering_gate_rows.append(dict(
                group=grp, task=task, metric=("ndcg" if task == "C" else "normalized_mae"),
                method=method, vehicles=len(deltas),
                gate_on_param=spec_on.param, gate_off_param=spec_off.param,
                gate_on_mean=m_on, gate_off_mean=m_off,
                gate_off_damage=st["benefit"], damage_ci95_lo=st["ci95_lower"], damage_ci95_hi=st["ci95_upper"],
                error_multiplier=ratio,
                worse_vehicles=st["wins"], better_vehicles=st["losses"], ties=st["ties"],
                p_sign=st["p_sign"],
            ))


    phys_windows = [row for p in car_payloads for row in p.get("physics", [])]
    phys_summary = []
    phys_per_vehicle = []
    if phys_windows:
        by_car = defaultdict(list)
        for row in phys_windows:
            by_car[row["vehicle_id"]].append(row)
        for inv_name, unit in (("g_hat", "rpm/(km/h)"), ("c_hat", "N*m*rpm/A"), ("k_hat", "N*m/A"), ("I_aux", "A")):
            vals_by_car = {
                car: [r_[inv_name] for r_ in rows if r_[inv_name] is not None and math.isfinite(r_[inv_name])]
                for car, rows in by_car.items()
            }
            icc = perturb.compute_icc1(vals_by_car, min_windows_per_vehicle=3)
            phys_summary.append(dict(invariant=inv_name, unit=unit, **icc))
        for car, rows in sorted(by_car.items()):
            rec = dict(
                vehicle_id=car,
                windows=len(rows),
                n_cells=int(np.median([r_["n_cells"] for r_ in rows])),
                n_probes=int(np.median([r_["n_probes"] for r_ in rows])),
                n_motors=int(np.median([r_["n_motors"] for r_ in rows])),
            )
            for inv_name in ("g_hat", "c_hat", "k_hat", "I_aux"):
                vs = [r_[inv_name] for r_ in rows if r_[inv_name] is not None and math.isfinite(r_[inv_name])]
                rec[inv_name + "_n"] = len(vs)
                rec[inv_name + "_median"] = float(np.median(vs)) if vs else None
                rec[inv_name + "_iqr"] = float(np.percentile(vs, 75) - np.percentile(vs, 25)) if len(vs) >= 2 else None
                rec[inv_name + "_std"] = float(np.std(vs, ddof=1)) if len(vs) >= 2 else None
            phys_per_vehicle.append(rec)

    return dict(
        summary=summary_rows,
        paired=paired_rows,
        filtering_gate=filtering_gate_rows,
        per_vehicle=per_vehicle_rows,
        phys_summary=phys_summary,
        phys_per_vehicle=phys_per_vehicle,
        phys_windows=phys_windows,
    )


def format_summary_report(cfg, tables):

    lines = [
        f"CORAL robustness and parameter stability | role={cfg['role']} | optimizer_updates=0",
        f"coral seeds={cfg['coral_seeds']} | vehicles={cfg['vehicles_scored']} | max_win/car={cfg['max_windows_per_vehicle']} | dual_cap={cfg['dual_motor_max_windows']}",
        "",
        "=== 1. STRUCTURED OUTAGE & THROTTLING CURVES (OVERALL vehicle macro) ===",
    ]

    outages_by_grp = defaultdict(lambda: defaultdict(dict))
    outages_meta = {}
    for row in tables["summary"]:
        if row["part"] == "OUTAGES" and row["field"] == "OVERALL":
            outages_by_grp[row["group"]][row["param"]][row["method"]] = row
            outages_meta[row["group"]] = (row["task"], row["primary_metric"])

    for grp in sorted(outages_by_grp):
        task, metric = outages_meta[grp]
        params = list(outages_by_grp[grp].keys())
        # Pick compact key columns for readable table
        all_m = []
        for p in params:
            for m in outages_by_grp[grp][p]:
                if m not in all_m:
                    all_m.append(m)
        key_order = ("coral", "coral_no_phys", "random_forest", "xgboost", "mlp", "transformer",
                     "saits", "timesnet", "patchtst", "itransformer", "dlinear",
                     "patchtst_voltage_rank", "itransformer_voltage_rank",
                     "history_mean", "last", "history_relative_bias")
        show_m = [m for m in key_order if m in all_m]
        lines.append(f"\n-- {grp} (Task {task}, {metric}) --")
        header = f"{'param':8s} {'n':>3s} " + " ".join(f"{m[:12]:>12s}" for m in show_m)
        lines.append(header)
        for p in params:
            n_car = outages_by_grp[grp][p].get("coral", next(iter(outages_by_grp[grp][p].values())))["vehicles_scored"]
            cells = []
            for m in show_m:
                r_ = outages_by_grp[grp][p].get(m)
                if r_ is None or r_["score"] is None:
                    cells.append(f"{'N/A':>12s}")
                else:
                    vr = r_["valid_output_rate"]
                    s = f"{r_['score']:.4f}" if vr >= 0.99 else f"{r_['score']:.4f}({int(round(vr*100))}%)"
                    cells.append(f"{s:>12s}")
            lines.append(f"{p:8s} {n_car:3d} " + " ".join(cells))


    lines.extend(["", "=== 2. ROBUSTNESS-A PAIRED GAINS OF coral AT SEVERE OUTAGES (20,000-rep bootstrap) ==="])
    lines.append("scenario task ref n coral ref_mean benefit rel% wins/losses p_holm")
    severe_tags = ("w120", "w240", "w300", "stride_4x")
    for row in tables["paired"]:
        if row["part"] != "OUTAGES":
            continue
        if not any(tag in row["scenario"] for tag in severe_tags):
            continue
        if row["reference"] not in PRIMARY_REFS_BY_TASK[row["task"]] and row["reference"] not in ("saits", "timesnet", "patchtst"):
            continue
        rp = f"{row['rel_gain_pct']:+.1f}%" if row["rel_gain_pct"] is not None else "-"
        ph = f"{row['p_holm']:.2e}" if row["p_holm"] is not None else "-"
        lines.append(
            f"{row['scenario']:28s} {row['task']} {row['reference']:14s} {row['vehicles']:3d} "
            f"{row['coral_mean']:.4f} {row['reference_mean']:.4f} {row['benefit']:+.4f} {rp:>7s} "
            f"{row['wins']}W/{row['losses']}L {ph}"
        )


    if tables["filtering_gate"]:
        lines.extend(["", "=== 3. INPUT FILTERING (ENABLED VS DISABLED) ==="])
        lines.append("group task method n gate_ON gate_OFF damage mult worse/better p_sign")
        for row in tables["filtering_gate"]:
            mult = f"{row['error_multiplier']:.2f}x" if row["error_multiplier"] is not None else "-"
            lines.append(
                f"{row['group']:22s} {row['task']} {row['method']:16s} {row['vehicles']:3d} "
                f"{row['gate_on_mean']:.4f} {row['gate_off_mean']:.4f} {row['gate_off_damage']:+.4f} "
                f"{mult:>7s} {row['worse_vehicles']}W/{row['better_vehicles']}B {row['p_sign']:.2e}"
            )


    if tables["phys_summary"]:
        lines.extend(["", "=== 4. ESTIMATES WITHOUT METADATA ==="])
        lines.append("invariant unit vehicles windows ICC1 within_std between_std med_within_CV between_med between_IQR")
        for row in tables["phys_summary"]:
            def fmt(v, fstr=".4f"):
                return f"{v:{fstr}}" if v is not None else "N/A"
            lines.append(
                f"{row['invariant']:9s} {row['unit']:12s} {row['vehicles']:4d} {row['total_windows']:6d} "
                f"{fmt(row['icc1']):>7s} {fmt(row['within_std'], '.3f'):>10s} {fmt(row['between_std'], '.3f'):>11s} "
                f"{fmt(row['median_within_cv']):>13s} {fmt(row['between_median'], '.3f'):>11s} {fmt(row['between_iqr'], '.3f'):>11s}"
            )
    return "\n".join(lines) + "\n"


def load_robustness_models(plan, ctx, steps, coral_specs, args):

    coral_seed_names = ["coral"] if len(coral_specs) == 1 else [f"coral_seed{s['seed']}" for s in coral_specs]
    coral_bundles = {}
    for name, spec in zip(coral_seed_names, coral_specs):
        coral_bundles[name] = coral_training.load_coral_bundle(spec["directory"], ctx.device)
    first_bundle = coral_bundles[coral_seed_names[0]]
    first_coral = first_bundle["A"].encoder.additions
    phys_center = first_coral.phys_center.detach().clone().to(ctx.device)
    phys_scale = first_coral.phys_scale.detach().clone().to(ctx.device)

    requested = {
        "A": parse_csv_list(args.a_baselines),
        "B": parse_csv_list(args.b_baselines),
        "C": parse_csv_list(args.c_baselines),
    }
    models_by_task = {}
    method_batches = {}
    loaded_manifest = {}
    for task in ("A", "B", "C"):
        population = {name: coral_bundles[name][task] for name in coral_seed_names}
        if args.include_no_phys:
            # Reuse the already-loaded frozen parent backbone directly in RAM (zero extra disk/VRAM)
            population["coral_no_phys"] = first_bundle[task].parent
        avail_jobs = plan["baseline_jobs"].get(task, {})
        sub_jobs = {}
        missing = []
        for m_name in requested[task]:
            if m_name in avail_jobs:
                sub_jobs[m_name] = avail_jobs[m_name]
                method_batches[m_name] = int(avail_jobs[m_name].get("batch_size", args.eval_batch_size))
            else:
                missing.append(m_name)
        if missing:
            print(f"[ROBUSTNESS note] Task {task} baselines not present in EVALUATION freeze (skipped): {missing}", flush=True)
        tabular, neural = evaluation.art.restore_baselines(sub_jobs, task, ctx, steps) if sub_jobs else ({}, {})
        models_by_task[task] = dict(population=population, tabular=tabular, neural=neural)
        loaded_manifest[task] = dict(population=sorted(population), tabular=sorted(tabular), neural=sorted(neural))
    return models_by_task, coral_seed_names, phys_center, phys_scale, method_batches, loaded_manifest


def run(args):
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    coral_dirs = [p.expanduser().resolve() for p in args.coral_dir]
    require(len(coral_dirs) == len(set(coral_dirs)), "Duplicate --coral-dir passed")

    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    evaluation_report = b.read_json(evaluation_dir / evaluation.REPORT)
    require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_digest,
            "EVALUATION directory does not hold a completed sealed freeze")

    for p in (evaluation_dir, *coral_dirs):
        require(out_dir != p and out_dir not in p.parents and p not in out_dir.parents,
                f"Output directory overlaps input directory: {p}")

    request = plan["request"]
    ctx, split, steps = evaluation.open_context(dict(
        request,
        paths=dict(request["paths"], output_dir=str(out_dir)),
        options=dict(request["options"], device=args.device, threads=args.threads),
    ))
    ctx_bindings = evaluation.art.context_bindings(ctx)
    require(split == plan["split"] and steps == plan["protocol"]["steps"] and ctx_bindings == plan["context_sha256"],
            "Context differs from EVALUATION frozen protocol")

    coral_specs = [evaluate_coral.check_coral_validation(p, ctx, ctx_bindings) for p in coral_dirs]
    coral_specs.sort(key=lambda item: item["seed"])
    coral_seeds = [s["seed"] for s in coral_specs]
    require(len(coral_seeds) == len(set(coral_seeds)), f"Duplicate coral seeds: {coral_seeds}")

    parts = {item.strip().lower() for item in args.parts.split(",") if item.strip()}
    require(parts <= {"outages", "filtering", "stability"} and bool(parts), f"Invalid --parts: {args.parts}")
    scenarios = perturb.build_robustness_scenarios(include_outages=("outages" in parts), include_filtering=("filtering" in parts))

    cars = list(split[args.role])
    if args.max_vehicles > 0:
        cars = cars[:args.max_vehicles]
    require(cars, f"No vehicles for role={args.role}")

    config = dict(
        version=VERSION,
        role=args.role,
        parts=sorted(parts),
        evaluation_dir=str(evaluation_dir),
        evaluation_freeze_sha256=evaluation_digest,
        coral_runs=coral_specs,
        coral_seeds=coral_seeds,
        include_no_phys=bool(args.include_no_phys),
        a_baselines=list(parse_csv_list(args.a_baselines)),
        b_baselines=list(parse_csv_list(args.b_baselines)),
        c_baselines=list(parse_csv_list(args.c_baselines)),
        max_windows_per_vehicle=int(args.max_windows_per_vehicle),
        dual_motor_max_windows=int(args.dual_motor_max_windows),
        eval_batch_size=int(args.eval_batch_size),
        threads=int(args.threads),
        vehicles_scored=len(cars),
        vehicles_sha256=b.canonical_hash(cars),
        scenarios=[s.name for s in scenarios],
        code_sha256={
            Path(mod.__file__).name: f.sha256(Path(mod.__file__))
            for mod in (sys.modules[__name__], perturb, coral_net, coral_training, evaluate_coral)
        },
        optimizer_updates=0,
        target_used=(args.role == "target"),
    )
    digest = b.canonical_hash(config)

    with rt.run_directory(ctx, args, config, PREFIX) as out:
        done = rt.read_completed(out, PREFIX, digest, STATUS)
        if done is not None:
            print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
            return done

        try:
            models_by_task, coral_seed_names, phys_center, phys_scale, method_batches, loaded = load_robustness_models(
                plan, ctx, steps, coral_specs, args
            )
            print(
                f"[ROBUSTNESS] role={args.role} | cars={len(cars)} | scenarios={len(scenarios)} | "
                f"parts={sorted(parts)} | device={ctx.device} | cap={args.max_windows_per_vehicle} (dual={args.dual_motor_max_windows})",
                flush=True,
            )
            print(f"[ROBUSTNESS] loaded models: {json.dumps(loaded)}", flush=True)

            ckpt_dir = out / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            options = dict(
                max_windows_per_vehicle=int(args.max_windows_per_vehicle),
                dual_motor_max_windows=int(args.dual_motor_max_windows),
                eval_batch_size=int(args.eval_batch_size),
                threads=int(args.threads),
                method_batches=method_batches,
            )

            payloads = []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            t0 = time.perf_counter()
            from threadpoolctl import threadpool_limits
            with closing(sqlite3.connect(uri, uri=True)) as connection, threadpool_limits(limits=options["threads"]):
                for idx, car in enumerate(cars, 1):
                    slug = hashlib.sha256(car.encode("utf-8")).hexdigest()[:24]
                    cpath = ckpt_dir / f"{slug}.json"
                    if cpath.is_file():
                        saved = b.read_json(cpath)
                        require(saved.get("config_sha256") == digest and saved.get("vehicle_id") == car,
                                f"ROBUSTNESS checkpoint mismatch for {car}; use a clean --output-dir")
                        payload = saved["payload"]
                        tag = "cached"
                    else:
                        payload = process_vehicle(
                            car, ctx, connection, scenarios, models_by_task, coral_seed_names,
                            phys_center, phys_scale, options, run_stability=("stability" in parts),
                        )
                        f.atomic_json(cpath, {"config_sha256": digest, "vehicle_id": car, "payload": payload})
                        tag = "scored"
                    payloads.append(payload)
                    if idx == 1 or idx % 10 == 0 or idx == len(cars):
                        elapsed = time.perf_counter() - t0
                        eta = elapsed * (len(cars) - idx) / idx if idx > 0 else 0.0
                        print(f"[ROBUSTNESS] {idx:3d}/{len(cars)} {car} ({tag}, dual={payload['is_dual_motor']}, "
                              f"elapsed={elapsed/60:.1f}m, eta={eta/60:.1f}m)", flush=True)

            tables = aggregate_robustness_results(payloads, scenarios, ctx.scaler, coral_seed_names)
            for fname, rows in (
                ("robustness_scenario_summary.csv", tables["summary"]),
                ("robustness_paired_contrasts.csv", tables["paired"]),
                ("filtering_gate_impact.csv", tables["filtering_gate"]),
                ("robustness_per_vehicle_scores.csv", tables["per_vehicle"]),
                ("stability_physics_summary.csv", tables["phys_summary"]),
                ("stability_physics_per_vehicle.csv", tables["phys_per_vehicle"]),
                ("stability_physics_windows.csv", tables["phys_windows"]),
            ):
                if rows:
                    abc.train.atomic_csv(out / fname, rows)

            clip = format_summary_report(config, tables)
            (out / "summary_report.txt").write_text(clip, encoding="utf-8")

            report = dict(
                status=STATUS,
                version=VERSION,
                config=config,
                config_sha256=digest,
                loaded_models=loaded,
                dual_motor_vehicles=sum(1 for p in payloads if p["is_dual_motor"]),
                stability_physics_summary=tables["phys_summary"],
                elapsed_seconds=round(time.perf_counter() - t0, 2),
                optimizer_updates=0,
                target_used=(args.role == "target"),
                completed_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            rt.write_completed(out, PREFIX, report)
            print("\n" + clip, flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--coral-dir", type=Path, required=True, action="append",
                     help="Completed coral validation directory (repeat for multi-seed)")
    cli.add_argument("--evaluation-dir", type=Path, required=True,
                     help="Completed, sealed EVALUATION target directory (freeze.json & evaluation_run_report.json)")
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="New output directory for ROBUSTNESS results")
    cli.add_argument("--role", choices=("target", "validation"), default="target",
                     help="Evaluation vehicle pool (default: target)")
    cli.add_argument("--parts", default="outages,filtering,stability",
                     help="Comma-separated ROBUSTNESS sub-experiments to run (default: outages,filtering,stability)")
    cli.add_argument("--include-no-phys", action=argparse.BooleanOptionalAction, default=False,
                     help="Optionally include CORAL w/o Physics View ablation line (default: False)")
    cli.add_argument("--a-baselines", default=",".join(DEFAULT_A_BASELINES),
                     help="Comma-separated frozen Task A baselines from EVALUATION")
    cli.add_argument("--b-baselines", default=",".join(DEFAULT_B_BASELINES),
                     help="Comma-separated frozen Task B baselines from EVALUATION")
    cli.add_argument("--c-baselines", default=",".join(DEFAULT_C_BASELINES),
                     help="Comma-separated frozen Task C baselines from EVALUATION")
    cli.add_argument("--max-windows-per-vehicle", type=int, default=48,
                     help="Stratified candidate window cap per (vehicle, task); 0 = all (default: 48)")
    cli.add_argument("--dual-motor-max-windows", type=int, default=256,
                     help="Higher window cap for dual-motor vehicles to boost precision (default: 256)")
    cli.add_argument("--max-vehicles", type=int, default=0,
                     help="Optional vehicle cap for quick pilot/smoke runs; 0 = all vehicles (default: 0)")
    cli.add_argument("--eval-batch-size", type=abc.positive, default=32,
                     help="Inference batch size for CORAL & legacy baselines (default: 32)")
    cli.add_argument("--threads", type=abc.positive, default=4,
                     help="CPU threads for tabular models (default: 4)")
    cli.add_argument("--device", default="cuda",
                     help="Inference device (cuda or cpu, default: cuda)")
    cli.add_argument("--resume", action="store_true",
                     help="Verify and resume committed per-vehicle checkpoints")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
