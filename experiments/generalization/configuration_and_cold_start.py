#!/usr/bin/env python3
"""Evaluate component reindexing, configuration changes and cold starts."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import sampling_keys as sampling
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import warnings

import numpy as np
import torch
from torch import nn

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
except ImportError:  # pragma: no cover
    RandomForestRegressor = None
    Ridge = None

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    def threadpool_limits(limits=None):
        return nullcontext()

import b_readout
import coral_model as coral_net
import train_coral as coral_training
import evaluate_coral
import evaluation_protocol as evaluation


abc, b, d, f, r, rt, require = evaluation.abc, evaluation.b, evaluation.d, evaluation.f, evaluation.art.r, evaluation.abc.rt, evaluation.require
n = abc.n
PREFIX = "generalization"
STATUS = "complete_configuration_and_cold_start"
VERSION = "CORAL-configuration_and_cold_start"
MIB = 1024 ** 2

DEFAULT_A_BASELINES = ("random_forest", "xgboost", "transformer", "saits", "timesnet")
DEFAULT_B_BASELINES = ("mlp", "transformer", "patchtst", "itransformer", "dlinear")
DEFAULT_C_BASELINES = ("transformer", "patchtst_voltage_rank", "itransformer_voltage_rank")
COLDSTART_HOURS = (6, 24, 72, 168)


def parse_csv_list(raw):
    if not raw or raw.strip().lower() in ("none", "off", ""):
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def parse_int_list(raw):
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def select_stratified_windows(rows_with_info, car, task, cap, salt=sampling.GENERALIZATION):
    cands = [(row, info) for row, info in rows_with_info if (task is None or d.candidate(row, task))]
    if cap <= 0 or len(cands) <= cap:
        return cands
    by_block = defaultdict(list)
    for row, info in cands:
        key = hashlib.sha256(f"{salt}:{car}:{task}:{row['window_id']}".encode("utf-8")).hexdigest()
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


def _non_identity_perm(size: int, rng) -> np.ndarray:
    if size <= 1:
        return np.arange(size, dtype=np.int64)
    if size == 2:
        return np.array([1, 0], dtype=np.int64)
    p = rng.permutation(size).astype(np.int64)
    if np.array_equal(p, np.arange(size)):
        p[0], p[1] = p[1], p[0]
    return p


def has_permutable_components(info: dict) -> bool:
    """Return True if an episode has at least one permutable entity group (cells, probes, or motors >= 2)."""
    return (
        int(info.get("cell_count") or 0) >= 2
        or int(info.get("probe_count") or 0) >= 2
        or int(info.get("motor_count") or 0) >= 2
    )


def select_reindexing_eligible_vehicles(role_cars, schema_catalog, max_vehicles: int = 0):
    """Select all vehicles with at least one permutable component group (motors, cells, or probes >= 2).

    Ordering prioritizes dual/multi-motor vehicles, then cell-bearing vehicles, then probe-only
    vehicles. When `max_vehicles <= 0` (default), returns ALL eligible vehicles with no cap.
    """
    dual_first = [c for c in role_cars if schema_catalog.get(c, {}).get("max_motors", 0) >= 2]
    seen = set(dual_first)
    cell_rest = [c for c in role_cars if c not in seen and schema_catalog.get(c, {}).get("max_cells", 0) >= 2]
    seen.update(cell_rest)
    probe_rest = [c for c in role_cars if c not in seen and schema_catalog.get(c, {}).get("max_probes", 0) >= 2]
    eligible = dual_first + cell_rest + probe_rest
    if max_vehicles > 0:
        return eligible[:max_vehicles]
    return eligible


def build_entity_permutation(layout: dict, n_entities: int, seed_str: str):
    """Build deterministic non-identity physical permutation over cells, probes, and multi-motors.

    Returns (perm_full [E], inv_perm_full [E], cell_sub_perm [N_cell]).
    Pack and vehicle entities stay fixed; cells, probes, and >=2 motors are permuted within type.
    """
    seed = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    perm = np.arange(n_entities, dtype=np.int64)

    cells = list(layout.get("cell", []))
    cell_sub = _non_identity_perm(len(cells), rng)
    if len(cells) >= 2:
        c_arr = np.asarray(cells, dtype=np.int64)
        perm[c_arr] = c_arr[cell_sub]

    probes = list(layout.get("probe", []))
    if len(probes) >= 2:
        p_arr = np.asarray(probes, dtype=np.int64)
        perm[p_arr] = p_arr[_non_identity_perm(len(probes), rng)]

    motors = list(layout.get("motor", []))
    if len(motors) >= 2:
        m_arr = np.asarray(motors, dtype=np.int64)
        perm[m_arr] = m_arr[_non_identity_perm(len(motors), rng)]

    inv = np.empty_like(perm)
    inv[perm] = np.arange(n_entities, dtype=np.int64)
    return perm, inv, cell_sub


def permute_example(example: dict, rep_idx: int, salt=sampling.PERMUTATION):
    """Apply physical BMS permutation pi to inputs AND co-permute targets/ranking identically."""
    inputs = example["inputs"]
    n_entities = int(inputs["x"].shape[1])
    wid = str(example.get("window_id", "win"))
    perm, inv, cell_sub = build_entity_permutation(example["layout"], n_entities, f"{salt}:{rep_idx}:{wid}")
    perm_t = torch.from_numpy(perm)

    new_inputs = {}
    for k, val in inputs.items():
        if k == "x":
            new_inputs[k] = val[:, perm_t, :].clone()
        elif k in ("entity_type", "entity_exists"):
            new_inputs[k] = val[perm_t].clone()
        else:
            new_inputs[k] = val.clone() if isinstance(val, torch.Tensor) else val

    new_targets = {}
    for k, val in example["targets"].items():
        if k in ("a", "a_mask"):
            new_targets[k] = val[:, perm_t, :].clone()
        elif k in ("b", "b_mask", "field_index"):
            new_targets[k] = val[perm_t, :].clone()
        elif k in ("c", "c_mask"):
            new_targets[k] = val[perm_t].clone()
        else:
            new_targets[k] = val.clone() if isinstance(val, torch.Tensor) else val

    new_ex = dict(
        example,
        inputs=new_inputs,
        targets=new_targets,
        fields=example["fields"][perm].copy() if "fields" in example else None,
    )
    if "past_base" in example and example["past_base"] is not None:
        new_ex["past_base"] = example["past_base"][perm].copy()
    if example.get("ranking") is not None and len(cell_sub) > 0:
        rk = example["ranking"]
        new_ex["ranking"] = dict(
            rk,
            relevance=np.asarray(rk["relevance"])[cell_sub].copy(),
            relevant_set=np.asarray(rk["relevant_set"])[cell_sub].copy(),
        )
    return new_ex, perm, inv


@torch.inference_mode()
def predict_models_on_examples(examples, task, models_for_task, device, threads, eval_batch_size=32):

    n_ex = len(examples)
    preds = [{} for _ in range(n_ex)]
    errors = defaultdict(list)
    if not n_ex:
        return preds, dict(errors)

    population = models_for_task["population"]
    tabular = models_for_task["tabular"]
    neural = models_for_task["neural"]
    key = task.lower()

    for offset in range(0, n_ex, eval_batch_size):
        chunk = examples[offset:offset + eval_batch_size]
        inputs_list = [ex["inputs"] for ex in chunk]

        if tabular:
            for t_name, t_mod in tabular.items():
                try:
                    t_rows = evaluation.scoring.predict_tabular(inputs_list, task, {t_name: t_mod}, threads)
                    for i, rmap in enumerate(t_rows, offset):
                        preds[i][t_name] = rmap[t_name]
                except Exception as exc:
                    errors[t_name].append(str(exc)[:160])
                    for i, sample in enumerate(inputs_list, offset):
                        preds[i][t_name] = np.full(abc.models.output_shape(sample, task), np.nan, dtype=np.float32)

        if population or neural:
            batch = n.to_device(abc.train_support_encoder.collate_inputs(chunk), device)
            exp_shape = (len(chunk), *abc.models.output_shape({"x": batch["x"][0]}, task))
            for m_name, model in {**population, **neural}.items():
                try:
                    if m_name in population:

                        out = model(batch, None)
                        val = out[key]
                    else:
                        val = model(batch)
                    require(val.shape == exp_shape, f"Wrong output shape {task}/{m_name}: {val.shape}")
                    arr = val.detach().float().cpu().numpy()
                except Exception as exc:
                    errors[m_name].append(str(exc)[:160])
                    arr = np.full(exp_shape, np.nan, dtype=np.float32)
                for i, sample in enumerate(inputs_list):
                    ne = sample["x"].shape[1]
                    preds[offset + i][m_name] = arr[i, :, :ne] if task == "A" else arr[i, :ne]
    return preds, dict(errors)


def score_task_examples(examples, preds, task, scaler):
    """Score per-field nMAE (A/B) or NDCG/Recall (C) on one vehicle's examples."""
    label_key = task.lower()
    methods = sorted({m for pm in preds for m in pm})
    acc = {}

    def slot_for(fld):
        if fld not in acc:
            acc[fld] = dict(
                label_windows=0, label_elements=0,
                valid_windows={m: 0 for m in methods},
                valid_elements={m: 0 for m in methods},
                sum_abs={m: 0.0 for m in methods},
                sum_ndcg={m: 0.0 for m in methods},
                sum_recall={m: 0.0 for m in methods},
            )
        return acc[fld]

    for ex, pm in zip(examples, preds):
        labels = ex["targets"][label_key + "_mask"].numpy()
        if not labels.any():
            continue
        truth = ex["targets"][label_key].numpy()
        fidx = ex["targets"]["field_index"].numpy()

        if task == "C":
            cells = ex["layout"]["cell"]
            flab = labels[cells]
            elems = int(flab.sum())
            if elems == 0 or ex.get("ranking") is None:
                continue
            rk = ex["ranking"]
            st = slot_for("low_voltage_ranking")
            st["label_windows"] += 1
            st["label_elements"] += elems
            for m in methods:
                arr = np.asarray(pm[m])[cells]
                if len(arr) == len(flab) and np.isfinite(arr[flab]).all():
                    ndcg, rec = b.tie_aware_ranking(arr, rk["relevance"], flab, rk["relevant_set"], rk["k"])
                    st["valid_windows"][m] += 1
                    st["valid_elements"][m] += elems
                    st["sum_ndcg"][m] += ndcg
                    st["sum_recall"][m] += rec
        else:
            active_fids = np.unique(fidx[labels.any(axis=0) if task == "A" else labels])
            for fid in active_fids:
                if fid < 0:
                    continue
                fld = n.FIELDS[int(fid)]
                fmask = labels & (fidx == int(fid))
                elems = int(fmask.sum())
                if elems == 0:
                    continue
                st = slot_for(fld)
                st["label_windows"] += 1
                st["label_elements"] += elems
                y_true = truth[fmask].astype(np.float64)
                for m in methods:
                    p_arr = np.asarray(pm[m])[fmask].astype(np.float64)
                    fin = np.isfinite(p_arr)
                    if fin.all():
                        st["valid_windows"][m] += 1
                        st["valid_elements"][m] += elems
                        st["sum_abs"][m] += float(np.abs(p_arr - y_true).mean())
                    elif fin.any():
                        st["valid_elements"][m] += int(fin.sum())
    return acc


def car_macro_from_acc(acc, task, methods):
    """Compute vehicle-level equal-field macro primary metric + valid coverage rate."""
    out = {}
    for m in methods:
        vals, recs = [], []
        tot_le, tot_ve = 0, 0
        for fld, st in acc.items():
            tot_le += st["label_elements"]
            tot_ve += st["valid_elements"].get(m, 0)
            vw = st["valid_windows"].get(m, 0)
            if vw > 0:
                if task == "C":
                    vals.append(st["sum_ndcg"][m] / vw)
                    recs.append(st["sum_recall"][m] / vw)
                else:
                    vals.append(st["sum_abs"][m] / vw)
        if vals:
            out[m] = dict(
                primary=float(np.mean(vals)),
                secondary=(float(np.mean(recs)) if recs else None),
                fields=len(vals),
                valid_rate=(tot_ve / tot_le) if tot_le > 0 else 0.0,
            )
    return out


def load_population_schema_catalog(db, split, data_dir=None):
    """Inspect episodes in index.sqlite (and preprocess episodes.csv if available) to derive exact
    `source (374)` observed schemas and classify every vehicle in target/validation/diagnostic_only."""
    car_schemas = defaultdict(Counter)
    for (raw_json,) in db.execute("SELECT row_json FROM episodes").fetchall():
        info = json.loads(raw_json)
        car = str(info.get("vehicle_id", ""))
        if not car:
            continue
        schema = (
            int(info.get("cell_count") or 0),
            int(info.get("probe_count") or 0),
            int(info.get("motor_count") or 0),
        )
        car_schemas[car][schema] += 1

    # Derive exact training-pool observed schemas strictly from index.sqlite source episodes
    source_cars = set(split["source"])
    seen_schemas = set()
    for car in source_cars:
        seen_schemas.update(car_schemas.get(car, {}).keys())

    # index.sqlite only indexes source/validation/target; read preprocess episodes.csv to discover
    # all isolated `diagnostic_only` vehicles (including 3-motor EV, mini-packs, unseen schemas).
    if data_dir is not None:
        ep_csv = Path(data_dir) / "episodes.csv"
        if ep_csv.is_file():
            with ep_csv.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    car = str(row.get("vehicle_id", ""))
                    if not car or car in car_schemas:
                        continue
                    schema = (
                        int(row.get("cell_count") or 0),
                        int(row.get("probe_count") or 0),
                        int(row.get("motor_count") or 0),
                    )
                    car_schemas[car][schema] += 1

    catalog = {}
    for car, counts in car_schemas.items():
        dominant = counts.most_common(1)[0][0] if counts else (0, 0, 0)
        distinct = sorted(counts.keys())
        catalog[car] = dict(
            dominant_schema=dominant,
            distinct_schemas=distinct,
            has_midstream_drift=(len(distinct) > 1),
            dominant_unseen=(dominant not in seen_schemas),
            any_unseen=any(s not in seen_schemas for s in distinct),
            max_motors=max((s[2] for s in distinct), default=0),
            max_cells=max((s[0] for s in distinct), default=0),
            max_probes=max((s[1] for s in distinct), default=0),
        )
    return seen_schemas, catalog


def load_diagnostic_windows(data_dir, diag_cars):
    """Stream preprocess episodes.csv & windows.csv once to retrieve L300/H300 windows for
    isolated `diagnostic_only` vehicles (which are intentionally excluded from index.sqlite)."""
    diag_set = set(diag_cars)
    if not diag_set or data_dir is None:
        return {}
    root = Path(data_dir)
    ep_csv, win_csv = root / "episodes.csv", root / "windows.csv"
    if not (ep_csv.is_file() and win_csv.is_file()):
        return {}

    ep_by_id = {}
    with ep_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("vehicle_id") in diag_set:
                ep_by_id[row["episode_id"]] = row

    indep = defaultdict(list)
    fallback = defaultdict(list)
    with win_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            car = row.get("vehicle_id")
            if car not in diag_set:
                continue
            eid = row.get("episode_id")
            info = ep_by_id.get(eid)
            if info is None:
                continue
            if int(row.get("input_seconds") or 0) != 300 or int(row.get("horizon_seconds") or 0) != 300:
                continue
            if f.truth(row.get("independent_window", False)):
                indep[car].append((row, info))
            elif len(fallback[car]) < 64:
                fallback[car].append((row, info))

    out = {}
    for car in diag_set:
        rows = indep.get(car) or fallback.get(car) or []
        if rows:
            rows.sort(key=lambda pair: (pair[0]["episode_id"], int(pair[0]["span_start_ns"])))
            out[car] = rows
    return out


def make_diagnostic_example_unrestricted(ep, row, scaler, settings, task):


    start, end = int(row["input_index_start"]), int(row["input_index_end"])
    cutoff = int(row["input_end_ns"])
    if not (0 <= start <= end < len(ep["grid_time_ns"])) or int(ep["grid_time_ns"][end]) != cutoff:
        return None
    seed = int(hashlib.sha256(row["window_id"].encode("utf-8")).hexdigest()[:8], 16)
    scenario = "point" if task == "A" else "none"
    try:
        allowed, hidden = f.make_input(
            ep, start, end, scaler, scenario=scenario, seed=seed,
            fraction=0.3, block_seconds=60, pack_voltage_policy="remove" if task == "A" else "keep",
        )
        inputs, layout, field_ids = n.encode_inputs(allowed, "all")
    except Exception:
        return None
    t_len, ne = inputs["x"].shape[:2]
    a = np.zeros((t_len, ne, n.CHANNELS), np.float32)
    am = np.zeros((t_len, ne, n.CHANNELS), bool)
    y = np.zeros((ne, n.CHANNELS), np.float32)
    ym = np.zeros((ne, n.CHANNELS), bool)
    c = np.zeros(ne, np.float32)
    cm = np.zeros(ne, bool)

    def pos_for(g, col):
        if g == "cell":
            return layout["cell"][col], 0
        if g == "probe":
            return layout["probe"][col], 0
        if g == "motor":
            return layout["motor"][col // 2], col % 2
        nm = f.SCALAR_NAMES[col]
        if nm in f.MOTOR_FIELDS:
            return layout["motor"][0], f.MOTOR_FIELDS.index(nm)
        if nm == "speed":
            return layout["vehicle"], 0
        return layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(nm)

    min_obs = float(settings["min_observed_fraction"])
    if task == "A":
        for g, fld, cols in b.field_specs(ep, scaler):
            stats = scaler["fields"][fld]
            if not stats.get("available", True) or not (stats.get("scale", 0) > 0):
                continue
            orig = allowed[f"{g}_original"] | hidden[g]["target_mask"]
            for j in cols:
                if orig[:, j].mean() < min_obs:
                    continue
                ent, ch = pos_for(g, j)
                tm = hidden[g]["target_mask"][:, j]
                if tm.any():
                    vals = hidden[g]["values"][:, j]
                    ok_m = tm & np.isfinite(vals)
                    if ok_m.any():
                        a[:, ent, ch] = np.where(ok_m, (vals - stats["center"]) / stats["scale"], 0.0)
                        am[:, ent, ch] = ok_m
    elif task == "B":
        future = f.prediction_target(ep, cutoff, 300, settings["future_tolerance_seconds"])
        for g, fld, cols in b.field_specs(ep, scaler):
            stats = scaler["fields"][fld]
            if not stats.get("available", True) or not (stats.get("scale", 0) > 0):
                continue
            orig = allowed[f"{g}_original"]
            tgt = future[g]
            for j in cols:
                if orig[:, j].mean() < min_obs:
                    continue
                if tgt["valid"][j] and np.isfinite(tgt["values"][j]):
                    ent, ch = pos_for(g, j)
                    y[ent, ch] = (float(tgt["values"][j]) - stats["center"]) / stats["scale"]
                    ym[ent, ch] = True
        # Derived cell_relative & cell_spread if dense cells present
        rel_s = scaler["fields"]["cell_relative"]
        if layout["cell"] and rel_s.get("available", True) and (rel_s.get("scale", 0) > 0) and future["cell"]["valid"].any():
            cell_v = future["cell"]["values"]
            c_ok = future["cell"]["valid"] & np.isfinite(cell_v)
            if c_ok.mean() >= 0.9:
                med = float(np.median(cell_v[c_ok]))
                for j, ent in enumerate(layout["cell"]):
                    if c_ok[j]:
                        y[ent, 1] = ((float(cell_v[j]) - med) - rel_s["center"]) / rel_s["scale"]
                        ym[ent, 1] = True

    return dict(
        window_id=row["window_id"],
        inputs=inputs,
        layout=layout,
        fields=field_ids,
        targets=dict(
            a=torch.from_numpy(a), a_mask=torch.from_numpy(am),
            b=torch.from_numpy(y), b_mask=torch.from_numpy(ym),
            c=torch.from_numpy(c), c_mask=torch.from_numpy(cm),
            field_index=torch.from_numpy(field_ids),
        ),
        ranking=None,
    )


class CompactPerCarMLP(nn.Module):
    """Lightweight per-vehicle MLP regressor fitted strictly on one car's causal support."""

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _serialized_size_bytes(obj, is_torch=False) -> int:
    buf = io.BytesIO()
    if is_torch:
        torch.save(obj.state_dict(), buf)
    elif joblib is not None:
        joblib.dump(obj, buf, compress=0)
    else:
        return 0
    return buf.tell()


def _extract_car_tabular_xy(examples, task):

    by_fld_x, by_fld_y, by_fld_m = defaultdict(list), defaultdict(list), defaultdict(list)
    label_key = task.lower()
    for ex in examples:
        rows = abc.models.tabular_rows(ex["inputs"], task)
        if not rows:
            continue
        truth = ex["targets"][label_key].numpy()
        mask = ex["targets"][label_key + "_mask"].numpy()
        if task == "C":
            if abc.models.RANK_FIELD not in rows or ex.get("ranking") is None:
                continue
            x_mat, mean_off, pos = rows[abc.models.RANK_FIELD]
            cells = ex["layout"]["cell"]
            flab = mask[cells]
            if not flab.any():
                continue
            # Regression target for per-car ranker: future negative cell_relative / relevance score
            rel = np.asarray(ex["ranking"]["relevance"], dtype=np.float32)
            valid = flab & np.isfinite(rel)
            if valid.any():
                by_fld_x[abc.models.RANK_FIELD].append(x_mat[valid])
                by_fld_y[abc.models.RANK_FIELD].append(rel[valid])
                by_fld_m[abc.models.RANK_FIELD].append(mean_off[valid])
        else:
            flat_t = truth.ravel()
            flat_m = mask.ravel()
            for fld, (x_mat, mean_off, pos) in rows.items():
                valid = flat_m[pos] & np.isfinite(flat_t[pos]) & np.isfinite(mean_off)
                if valid.any():
                    by_fld_x[fld].append(x_mat[valid])
                    by_fld_y[fld].append(flat_t[pos][valid] - mean_off[valid])
                    by_fld_m[fld].append(mean_off[valid])
    out = {}
    for fld in by_fld_x:
        out[fld] = (
            np.concatenate(by_fld_x[fld], axis=0).astype(np.float32),
            np.concatenate(by_fld_y[fld], axis=0).astype(np.float32),
        )
    return out


def _fit_predict_per_car_tabular(sup_xy, qry_examples, task, method: str, seed: int, threads: int):
    """Fit one per-vehicle custom model (per_car_RF / per_car_XGB / per_car_MLP) on support and predict query."""
    t0 = time.perf_counter()
    models = {}
    total_bytes = 0
    for fld, (x_tr, y_tr) in sup_xy.items():
        if len(y_tr) < 4:
            continue
        # Subsample huge cell matrices gently to keep per-car training realistic & fast (max 12k rows/field)
        if len(y_tr) > 12000:
            rng = np.random.default_rng(seed + len(y_tr))
            idx = rng.choice(len(y_tr), 12000, replace=False)
            x_fit, y_fit = x_tr[idx], y_tr[idx]
        else:
            x_fit, y_fit = x_tr, y_tr
        x_fit = np.nan_to_num(x_fit, nan=0.0, posinf=0.0, neginf=0.0)

        if method == "per_car_RF":
            if RandomForestRegressor is None:
                continue
            mod = RandomForestRegressor(n_estimators=60, max_depth=12, min_samples_leaf=2, random_state=seed, n_jobs=threads)
            mod.fit(x_fit, y_fit)
            models[fld] = ("sklearn", mod)
            total_bytes += _serialized_size_bytes(mod, is_torch=False)
        elif method == "per_car_XGB":
            if xgb is None:
                continue
            mod = xgb.XGBRegressor(
                n_estimators=80, max_depth=5, learning_rate=0.08, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=threads, verbosity=0,
            )
            mod.fit(x_fit, y_fit)
            models[fld] = ("sklearn", mod)
            total_bytes += _serialized_size_bytes(mod, is_torch=False)
        elif method == "per_car_MLP":
            torch.manual_seed(seed)
            mu = x_fit.mean(axis=0, keepdims=True)
            sd = np.where(x_fit.std(axis=0, keepdims=True) > 1e-6, x_fit.std(axis=0, keepdims=True), 1.0)
            xn = torch.from_numpy(((x_fit - mu) / sd).astype(np.float32))
            yn = torch.from_numpy(y_fit.astype(np.float32))
            net = CompactPerCarMLP(x_fit.shape[1], hidden=32)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
            bsz = min(256, len(yn))
            net.train()
            for _ in range(35):
                perm = torch.randperm(len(yn))
                for off in range(0, len(yn), bsz):
                    bi = perm[off:off + bsz]
                    opt.zero_grad()
                    loss = torch.nn.functional.l1_loss(net(xn[bi]), yn[bi])
                    loss.backward()
                    opt.step()
            net.eval()
            models[fld] = ("mlp", (net, mu.astype(np.float32), sd.astype(np.float32)))
            total_bytes += _serialized_size_bytes(net, is_torch=True) + mu.nbytes + sd.nbytes
    fit_s = time.perf_counter() - t0

    # Predict on query examples
    preds = []
    for ex in qry_examples:
        shape = abc.models.output_shape(ex["inputs"], task)
        out = np.full(shape, np.nan, dtype=np.float32)
        rows = abc.models.tabular_rows(ex["inputs"], task)
        flat = out.ravel()
        for fld, (x_q, mean_off, pos) in rows.items():
            if fld not in models:
                continue
            xq = np.nan_to_num(x_q, nan=0.0, posinf=0.0, neginf=0.0)
            kind, obj = models[fld]
            if kind == "sklearn":
                p = obj.predict(xq).astype(np.float32)
            else:
                net, mu, sd = obj
                with torch.no_grad():
                    p = net(torch.from_numpy((xq - mu) / sd)).numpy().astype(np.float32)
            flat[pos] = p if task == "C" else (p + mean_off.astype(np.float32))
        preds.append({method: out})
    return preds, fit_s, total_bytes, bool(models)


def run_wide_slot_bms_reindexing_test(sup_examples, qry_examples, task, scaler, seed=17):


    if Ridge is None or not sup_examples or not qry_examples:
        return None
    nc = len(sup_examples[0]["layout"]["cell"])
    if nc < 8:
        return None
    # Verify consistent cell count across support & query
    if any(len(ex["layout"]["cell"]) != nc for ex in (*sup_examples, *qry_examples)):
        return None

    def extract_wide_cell_vec(ex):
        # Mean visible normalized cell voltage per fixed slot 0..nc-1 (classic wide-table row!)
        cells = ex["layout"]["cell"]
        raw = ex["inputs"]["x"][:, cells, :].numpy().reshape(ex["inputs"]["x"].shape[0], nc, n.CHANNELS, n.FLAGS)
        vis = raw[:, :, 0, 1].astype(bool) & raw[:, :, 0, 7].astype(bool)
        val = np.where(vis, raw[:, :, 0, 0], 0.0)
        cnt = np.maximum(vis.sum(axis=0), 1)
        return (val.sum(axis=0) / cnt).astype(np.float32)

    x_tr, y_tr = [], []
    for ex in sup_examples:
        cells = ex["layout"]["cell"]
        if task == "B":
            bm = ex["targets"]["b_mask"].numpy()[cells, 0]
            if bm.all():
                x_tr.append(extract_wide_cell_vec(ex))
                y_tr.append(ex["targets"]["b"].numpy()[cells, 0])
        elif task == "C" and ex.get("ranking") is not None:
            cm = ex["targets"]["c_mask"].numpy()[cells]
            if cm.all():
                x_tr.append(extract_wide_cell_vec(ex))
                y_tr.append(np.asarray(ex["ranking"]["relevance"], dtype=np.float32))
    if len(x_tr) < 6:
        return None

    x_tr_arr = np.stack(x_tr, axis=0)
    y_tr_arr = np.stack(y_tr, axis=0)
    mod = Ridge(alpha=1.0)
    mod.fit(x_tr_arr, y_tr_arr)

    def eval_list(ex_list):
        scores = []
        for ex in ex_list:
            cells = ex["layout"]["cell"]
            pred_c = mod.predict(extract_wide_cell_vec(ex)[None, :])[0]
            if task == "B":
                bm = ex["targets"]["b_mask"].numpy()[cells, 0]
                if bm.any():
                    yt = ex["targets"]["b"].numpy()[cells, 0]
                    scores.append(float(np.abs(pred_c[bm] - yt[bm]).mean()))
            elif task == "C" and ex.get("ranking") is not None:
                cm = ex["targets"]["c_mask"].numpy()[cells]
                if cm.any():
                    rk = ex["ranking"]
                    ndcg, _ = b.tie_aware_ranking(pred_c, rk["relevance"], cm, rk["relevant_set"], rk["k"])
                    scores.append(ndcg)
        return float(np.mean(scores)) if scores else None

    orig_score = eval_list(qry_examples)
    perm_scores = []
    for rep in range(1, 4):
        p_exs = [permute_example(ex, rep, salt=sampling.WIDE)[0] for ex in qry_examples]
        ps = eval_list(p_exs)
        if ps is not None:
            perm_scores.append(ps)
    if orig_score is None or not perm_scores:
        return None
    return dict(
        task=task, n_cells=nc, support_windows=len(x_tr), query_windows=len(qry_examples),
        orig_score=orig_score, permuted_score=float(np.mean(perm_scores)),
    )


def select_coldstart_long_span_vehicles(db, cars, max_vehicles=0, max_hours=168, min_query_windows=20):
    """Select ALL vehicles spanning >= max_hours support (>=8 windows) + >= min_query_windows holdout.

    When `max_vehicles <= 0` (default), returns every vehicle satisfying the strict temporal barrier.
    """
    horizon_ns = int(max_hours * 3600 * 1_000_000_000)
    eligible = []
    for car in sorted(cars):
        rows = list(d.window_rows(db, car))
        if len(rows) < min_query_windows + 8:
            continue
        rows.sort(key=lambda pair: int(pair[0]["span_start_ns"]))
        t0 = int(rows[0][0]["input_start_ns"])
        barrier = t0 + horizon_ns
        sup_168 = [p for p in rows if int(p[0]["span_end_ns"]) <= barrier]
        qry = [p for p in rows if int(p[0]["span_start_ns"]) > barrier]
        if len(sup_168) >= 8 and len(qry) >= min_query_windows:
            eligible.append((car, t0, barrier, len(sup_168), len(qry)))
    if max_vehicles > 0 and len(eligible) > max_vehicles:
        # Deterministic evenly spaced subsample across sorted cars (smoke-test cap only)
        idx = np.linspace(0, len(eligible) - 1, max_vehicles, dtype=int)
        eligible = [eligible[i] for i in idx]
    return eligible


def load_hierarchy_models(plan, ctx, steps, coral_spec, args):

    coral_bundle = coral_training.load_coral_bundle(coral_spec["directory"], ctx.device)
    requested = {
        "A": parse_csv_list(args.a_baselines),
        "B": parse_csv_list(args.b_baselines),
        "C": parse_csv_list(args.c_baselines),
    }
    models_by_task = {}
    for task in ("A", "B", "C"):
        population = {"coral": coral_bundle[task]}
        avail_jobs = plan["baseline_jobs"].get(task, {})
        sub_jobs = {m: avail_jobs[m] for m in requested[task] if m in avail_jobs}
        missing = [m for m in requested[task] if m not in avail_jobs]
        if missing:
            print(f"[GENERALIZATION note] Task {task} external baselines not in EVALUATION freeze (skipped): {missing}", flush=True)
        tabular, neural = evaluation.art.restore_baselines(sub_jobs, task, ctx, steps) if sub_jobs else ({}, {})
        models_by_task[task] = dict(population=population, tabular=tabular, neural=neural)
    return models_by_task, coral_bundle


def compute_population_tco_ledger(coldstart_per_car_rows, coral_bundle, coral_dir, plan):
    """Compute grounded population TCO table for 1,000 / 10,000 / 100,000 EVs."""

    coral_params = {id(p): p for m in coral_bundle.values() for p in m.parameters()}
    coral_bufs = {id(b_): b_ for m in coral_bundle.values() for b_ in m.buffers()}
    coral_mem_mib = (sum(p.numel() * p.element_size() for p in coral_params.values())
                   + sum(b_.numel() * b_.element_size() for b_ in coral_bufs.values())) / MIB
    coral_inc_params = sum(p.numel() for p in coral_bundle["A"].encoder.additions.parameters())
    coral_disk_mib = sum(p.stat().st_size for p in Path(coral_dir).rglob("*.pt") if p.is_file()) / MIB

    # Exact population-Wide 3 External Specialists (RF + MLP + Transformer) disk size
    spec_disk_bytes = 0
    for task, mname in (("A", "random_forest"), ("B", "mlp"), ("C", "transformer")):
        job = plan["baseline_jobs"].get(task, {}).get(mname, {})
        if job.get("kind") == "tabular" and isinstance(job.get("weights"), dict):
            spec_disk_bytes += sum(Path(p).stat().st_size for p in job["weights"].values() if Path(p).is_file())
        elif job.get("checkpoint"):
            cp = Path(job["checkpoint"])
            if cp.is_file():
                spec_disk_bytes += cp.stat().st_size
    spec_disk_mib = spec_disk_bytes / MIB

    # Empirical per-vehicle custom model size & fit time at 168h (7d)
    r168 = [r_ for r_ in coldstart_per_car_rows if r_.get("budget_hours") == 168]
    per_car_bytes_by_m = defaultdict(list)
    per_car_fit_s_by_m = defaultdict(list)
    for r_ in r168:
        if r_.get("model_bytes"):
            per_car_bytes_by_m[(r_["task"], r_["method"])].append(r_["model_bytes"])
        if r_.get("fit_seconds"):
            per_car_fit_s_by_m[(r_["task"], r_["method"])].append(r_["fit_seconds"])

    # Sum 1 per-car RF(A) + 1 per-car MLP/RF(B) + 1 per-car XGB/RF(C) per vehicle
    per_car_3mod_mib = (
        (float(np.median(per_car_bytes_by_m.get(("A", "per_car_RF"), [0])))
         + float(np.median(per_car_bytes_by_m.get(("B", "per_car_RF"), per_car_bytes_by_m.get(("B", "per_car_MLP"), [0]))))
         + float(np.median(per_car_bytes_by_m.get(("C", "per_car_XGB"), per_car_bytes_by_m.get(("C", "per_car_RF"), [0])))))
        / MIB
    )
    per_car_3mod_fit_s = (
        float(np.median(per_car_fit_s_by_m.get(("A", "per_car_RF"), [0.0])))
        + float(np.median(per_car_fit_s_by_m.get(("B", "per_car_RF"), per_car_fit_s_by_m.get(("B", "per_car_MLP"), [0.0]))))
        + float(np.median(per_car_fit_s_by_m.get(("C", "per_car_XGB"), per_car_fit_s_by_m.get(("C", "per_car_RF"), [0.0]))))
    )

    ledger = []
    for population_n in (1_000, 10_000, 100_000):
        ledger.append(dict(
            population_size=population_n,
            deployment="CORAL_unified",
            onboarding_wait="5 min (1 window, Z0)",
            models_maintained=1,
            storage_gib=round(max(coral_mem_mib, coral_disk_mib) / 1024.0, 5),
            storage_mib=round(max(coral_mem_mib, coral_disk_mib), 2),
            onboarding_train_hours=0.0,
            unseen_schema_action="Zero-shot serve (O(1))",
        ))
        ledger.append(dict(
            population_size=population_n,
            deployment="PopulationWide_3_Specialists(RF+MLP+Trans)",
            onboarding_wait="0 (if schema seen)",
            models_maintained=3,
            storage_gib=round(spec_disk_mib / 1024.0, 4),
            storage_mib=round(spec_disk_mib, 2),
            onboarding_train_hours=0.0,
            unseen_schema_action="Capacity/slot retrain if overflow",
        ))
        ledger.append(dict(
            population_size=population_n,
            deployment="PerCar_Custom_3Models(168h)",
            onboarding_wait="24h - 168h (needs labels)",
            models_maintained=3 * population_n,
            storage_gib=round((per_car_3mod_mib * population_n) / 1024.0, 2),
            storage_mib=round(per_car_3mod_mib * population_n, 1),
            onboarding_train_hours=round((per_car_3mod_fit_s * population_n) / 3600.0, 1),
            unseen_schema_action="Must recollect & retrain per car",
        ))
    meta = dict(
        coral_mem_mib=coral_mem_mib, coral_disk_mib=coral_disk_mib, coral_inc_params=coral_inc_params,
        spec_disk_mib=spec_disk_mib, per_car_3mod_mib=per_car_3mod_mib, per_car_3mod_fit_s=per_car_3mod_fit_s,
    )
    return ledger, meta


def format_summary_report(cfg, tables):
    lines = [
        f"CORAL configuration and cold-start evaluation | role={cfg['role']}",
        f"coral seed={cfg['coral_seed']} | comparison=coral_vs_external_only | vehicles={cfg['role_vehicles']} | diag_pool={cfg['diag_vehicles']}",
    ]
    cc = cfg.get("cohort_counts")
    if cc:
        lines.append(
            f"cohorts: reindexing={cc.get('reindexing_selected_vehicles', 0)}/{cc.get('reindexing_eligible_vehicles', 0)} "
            f"(cap={cfg.get('reindexing_max_vehicles', 0)}) | "
            f"coldstart={cc.get('coldstart_selected_vehicles', 0)}/{cc.get('coldstart_eligible_vehicles', 0)} "
            f"(cap={cfg.get('coldstart_max_vehicles', 0)})"
        )

    if tables["reindexing_summary"]:
        lines.extend([
            "",
            "=== 1. REINDEXING BMS ENTITY RE-INDEXING / PERMUTATION INVARIANCE (R=3: cells + probes + dual-motor swap) ===",
            "task method                    n   orig_score   perm_score   delta(perm-orig)  max_abs_diff",
        ])
        for row in tables["reindexing_summary"]:
            lines.append(
                f"{row['task']:4s} {row['method']:25s} {row['vehicles']:3d} "
                f"{row['orig_mean']:12.6f} {row['perm_mean']:12.6f} {row['delta_mean']:+17.6f} {row['max_abs_diff']:13.3e}"
            )
    if tables["reindexing_wide_slot"]:
        lines.extend([
            "",
            "-- REINDEXING Single-Car Wide-Table Slot Model Performance under BMS Cell Re-Indexing --",
            "task n_cars  orig_score   perm_score   degradation",
        ])
        for row in tables["reindexing_wide_slot"]:
            lines.append(
                f"{row['task']:4s} {row['vehicles']:6d} {row['orig_mean']:12.4f} {row['perm_mean']:12.4f} {row['degradation']:+13.4f}"
            )

    if tables["configuration_topology"]:
        lines.extend([
            "",
            "=== 2. CONFIGURATION ZERO-SHOT UNSEEN TOPOLOGY & MID-STREAM DRIFT STRATIFICATION ===",
            "task group            method                    n    score     gap_vs_seen",
        ])
        for row in tables["configuration_topology"]:
            gap = f"{row['gap_vs_seen']:+11.4f}" if row["gap_vs_seen"] is not None else "          -"
            lines.append(
                f"{row['task']:4s} {row['cohort']:16s} {row['method']:25s} {row['vehicles']:3d} "
                f"{row['score']:8.4f} {gap}"
            )

    if tables["configuration_diag_serve"]:
        lines.extend([
            "",
            "=== 3. DIAGNOSTICS ISOLATED `diagnostic_only` COVERAGE (346 EVs; protocol exclusions != hardware faults) ===",
            "task method                    attempted_cars  served_cars  serve_rate%  crash_cars  sample_error",
        ])
        for row in tables["configuration_diag_serve"]:
            lines.append(
                f"{row['task']:4s} {row['method']:25s} {row['attempted_vehicles']:14d} {row['served_vehicles']:12d} "
                f"{row['vehicle_serve_rate_pct']:11.1f}% {row['crashed_vehicles']:11d}  {row['sample_error'][:55]}"
            )
    if tables["configuration_diag_acc"]:
        lines.extend([
            "",
            "-- `diagnostic_only` Scorable Accuracy (A/B nMAE across all / unseen / 3-motor / mini-pack) --",
            "task slice                method                    n    nMAE",
        ])
        for row in tables["configuration_diag_acc"]:
            lines.append(
                f"{row['task']:4s} {row['slice']:20s} {row['method']:25s} {row['vehicles']:3d} {row['score']:8.4f}"
            )

    if tables["coldstart_curve"]:
        lines.extend([
            "",
            "=== 4. COLD START MINUTE-5 ZERO-SHOT CORAL (Z0) vs PER-CAR CUSTOM MODELS (6h -> 7d, STRICT TIME BARRIER) ===",
            "task budget_h method               n_eval  ready%     score   vs_coral_Z0  med_fit_s  med_KB",
        ])
        for row in tables["coldstart_curve"]:
            diff = f"{row['delta_vs_coral_z0']:+10.4f}" if row["delta_vs_coral_z0"] is not None else "         -"
            fs = f"{row['median_fit_s']:9.2f}" if row["median_fit_s"] is not None else "        -"
            kb = f"{row['median_model_kb']:7.1f}" if row["median_model_kb"] is not None else "      -"
            lines.append(
                f"{row['task']:4s} {row['budget_label']:8s} {row['method']:20s} {row['vehicles_evaluated']:6d} "
                f"{row['service_ready_pct']:6.1f}% {row['score']:9.4f} {diff} {fs} {kb}"
            )

    if tables["coldstart_tco"]:
        lines.extend([
            "",
            "=== 5. GROUNDED POPULATION TCO LEDGER (1,000 -> 10,000 -> 100,000 EVs) ===",
            "population_N  deployment                            models     storage_GiB  train_hours  onboarding_wait",
        ])
        for row in tables["coldstart_tco"]:
            lines.append(
                f"{row['population_size']:7d}  {row['deployment']:37s} {row['models_maintained']:9d} "
                f"{row['storage_gib']:12.4f} {row['onboarding_train_hours']:12.1f}  {row['onboarding_wait']}"
            )
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


# 6. Main Runner with Atomic Per-Stage / Per-Vehicle Checkpoints (--resume)


def run(args):
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    coral_dir = args.coral_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()

    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    evaluation_report = b.read_json(evaluation_dir / evaluation.REPORT)
    require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_digest,
            "EVALUATION directory does not hold a completed sealed freeze")
    for p in (evaluation_dir, coral_dir):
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
    coral_spec = evaluate_coral.check_coral_validation(coral_dir, ctx, ctx_bindings)

    parts = {item.strip().lower() for item in args.parts.split(",") if item.strip()}
    require(parts <= {"reindexing", "configuration", "coldstart"} and bool(parts), f"Invalid --parts: {args.parts}")
    coldstart_hours = parse_int_list(args.coldstart_hours)

    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        seen_schemas, schema_catalog = load_population_schema_catalog(db, split, data_dir=ctx.data_dir)

    role_cars = list(split[args.role])
    if args.max_vehicles > 0:
        # For smoke tests, prioritize unseen-schema, midstream-drift, and dual-motor cars so every cohort is exercised.
        role_cars.sort(key=lambda c: (
            0 if schema_catalog.get(c, {}).get("max_motors", 0) >= 2 else
            1 if schema_catalog.get(c, {}).get("dominant_unseen", False) else
            2 if schema_catalog.get(c, {}).get("has_midstream_drift", False) else 3,
            c,
        ))
        role_cars = role_cars[:args.max_vehicles]


    diag_cars = []
    if "configuration" in parts:
        assigned_cars = set(split["source"]) | set(split["validation"]) | set(split["target"])
        diag_set = {c for c in schema_catalog if c not in assigned_cars}
        role_candidates = [
            args.vehicle_roles_file,
            plan["request"].get("vehicle_roles_file"),
            plan["request"].get("paths", {}).get("vehicle_roles_file"),
            ctx.data_dir / "vehicle_roles.csv",
        ]
        for rc in role_candidates:
            if rc is not None and Path(rc).is_file():
                for row_r in r.read_csv(Path(rc)):
                    if row_r.get("role") == "diagnostic_only":
                        diag_set.add(row_r["vehicle_id"])
                break
        diag_cars = sorted(
            diag_set,
            key=lambda c: (
                0 if schema_catalog.get(c, {}).get("max_motors", 0) >= 3 else
                1 if (0 < schema_catalog.get(c, {}).get("max_cells", 0) < 85) else
                2 if schema_catalog.get(c, {}).get("dominant_unseen", False) else 3,
                c,
            ),
        )
        if args.max_diag_vehicles > 0:
            diag_cars = diag_cars[:args.max_diag_vehicles]

    config = dict(
        version=VERSION,
        role=args.role,
        parts=sorted(parts),
        evaluation_dir=str(evaluation_dir),
        evaluation_freeze_sha256=evaluation_digest,
        coral_dir=str(coral_dir),
        coral_seed=int(coral_spec["seed"]),
        comparison_scope="coral_vs_external_only",
        a_baselines=list(parse_csv_list(args.a_baselines)),
        b_baselines=list(parse_csv_list(args.b_baselines)),
        c_baselines=list(parse_csv_list(args.c_baselines)),
        role_vehicles=len(role_cars),
        diag_vehicles=len(diag_cars),
        reindexing_reps=int(args.reindexing_reps),
        reindexing_max_vehicles=int(args.reindexing_max_vehicles),
        reindexing_windows_per_vehicle=int(args.reindexing_windows_per_vehicle),
        configuration_windows_per_vehicle=int(args.configuration_windows_per_vehicle),
        diag_windows_per_vehicle=int(args.diag_windows_per_vehicle),
        coldstart_max_vehicles=int(args.coldstart_max_vehicles),
        coldstart_hours=list(coldstart_hours),
        coldstart_max_query_windows=int(args.coldstart_max_query_windows),
        eval_batch_size=int(args.eval_batch_size),
        threads=int(args.threads),
        code_sha256={
            Path(mod.__file__).name: f.sha256(Path(mod.__file__))
            for mod in (sys.modules[__name__], coral_net, coral_training, evaluate_coral)
        },
        target_used=(args.role == "target"),
    )
    digest = b.canonical_hash(config)

    with rt.run_directory(ctx, args, config, PREFIX) as out:
        done = rt.read_completed(out, PREFIX, digest, STATUS)
        if done is not None:
            print(f"[GENERALIZATION] Already completed in {out}.\n" + (out / "summary_report.txt").read_text(encoding="utf-8"))
            return

        ckpt_dir = out / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        for sub in ("reindexing", "configuration_role", "configuration_diag", "coldstart"):
            (ckpt_dir / sub).mkdir(exist_ok=True)

        def load_ckpt(sub, name):
            p = ckpt_dir / sub / f"{name}.json"
            if p.exists():
                obj = b.read_json(p)
                if obj.get("config_sha256") == digest:
                    return obj["payload"]
            return None

        def save_ckpt(sub, name, payload):
            f.atomic_json(ckpt_dir / sub / f"{name}.json", dict(config_sha256=digest, payload=payload))

        print(f"[GENERALIZATION] Loading locked CORAL (seed={coral_spec['seed']}) & external baselines...", flush=True)
        models_by_task, coral_bundle = load_hierarchy_models(plan, ctx, steps, coral_spec, args)

        reindexing_car_payloads = []
        configuration_role_payloads = []
        configuration_diag_payloads = []
        coldstart_car_payloads = []
        cohort_counts = dict(
            role_vehicles=len(role_cars),
            diag_vehicles=len(diag_cars),
            reindexing_eligible_vehicles=0,
            reindexing_selected_vehicles=0,
            coldstart_eligible_vehicles=0,
            coldstart_selected_vehicles=0,
        )

        with closing(sqlite3.connect(uri, uri=True)) as db, threadpool_limits(limits=int(args.threads)):


            if "reindexing" in parts:
                reindexing_all_eligible = select_reindexing_eligible_vehicles(role_cars, schema_catalog, max_vehicles=0)
                reindexing_cars = select_reindexing_eligible_vehicles(role_cars, schema_catalog, max_vehicles=int(args.reindexing_max_vehicles))
                cohort_counts["reindexing_eligible_vehicles"] = len(reindexing_all_eligible)
                cohort_counts["reindexing_selected_vehicles"] = len(reindexing_cars)
                print(
                    f"[REINDEXING] Running BMS permutation invariance (R={args.reindexing_reps}) on "
                    f"{len(reindexing_cars)}/{len(reindexing_all_eligible)} eligible cars (cap={args.reindexing_max_vehicles})...",
                    flush=True,
                )
                for idx, car in enumerate(reindexing_cars, 1):
                    slug = hashlib.sha256(car.encode()).hexdigest()[:12]
                    cached = load_ckpt("reindexing", slug)
                    if cached is not None:
                        reindexing_car_payloads.append(cached)
                        continue
                    all_rows = [pair for pair in d.window_rows(db, car) if has_permutable_components(pair[1])]
                    qual_car = ctx.qualified.get(car, {})
                    car_rec = dict(vehicle_id=car, tasks={})
                    for task in ("A", "B", "C"):
                        sel = select_stratified_windows(all_rows, car, task, int(args.reindexing_windows_per_vehicle), salt=sampling.REINDEX)
                        if not sel:
                            continue
                        orig_exs = []
                        for row, info in sel:
                            ep, local = ctx.archives.bounded(row, info)
                            ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], qual_car)
                            ex["window_id"] = row["window_id"]
                            if task == "C":
                                ex["ranking"] = f.ranking_target(
                                    ep, int(row["input_end_ns"]), 300,
                                    ctx.scaler["fields"]["cell"]["resolution"],
                                    ctx.settings["future_tolerance_seconds"],
                                    ctx.settings["min_future_fraction"],
                                    ctx.settings["min_cell_fraction"],
                                )
                            orig_exs.append(ex)
                        if not orig_exs:
                            continue
                        orig_preds, _ = predict_models_on_examples(
                            orig_exs, task, models_by_task[task], ctx.device, int(args.threads), int(args.eval_batch_size)
                        )
                        methods = sorted({m for pm in orig_preds for m in pm})
                        orig_acc = score_task_examples(orig_exs, orig_preds, task, ctx.scaler)
                        orig_macro = car_macro_from_acc(orig_acc, task, methods)

                        perm_macros = defaultdict(list)
                        max_diffs = defaultdict(float)
                        for rep in range(1, int(args.reindexing_reps) + 1):
                            p_exs, invs = [], []
                            for ex in orig_exs:
                                pex, _, inv = permute_example(ex, rep)
                                p_exs.append(pex)
                                invs.append(inv)
                            p_preds, _ = predict_models_on_examples(
                                p_exs, task, models_by_task[task], ctx.device, int(args.threads), int(args.eval_batch_size)
                            )
                            p_acc = score_task_examples(p_exs, p_preds, task, ctx.scaler)
                            p_macro = car_macro_from_acc(p_acc, task, methods)
                            for m, info_m in p_macro.items():
                                perm_macros[m].append(info_m["primary"])
                            # Elementwise equivariance error: compare unpermuted pred vs orig pred.
                            for o_pm, p_pm, inv in zip(orig_preds, p_preds, invs):
                                for m in methods:
                                    oa = np.asarray(o_pm[m], dtype=np.float64)
                                    pa = np.asarray(p_pm[m], dtype=np.float64)
                                    unp = pa[:, inv, :] if task == "A" else (pa[inv, :] if task == "B" else pa[inv])
                                    fin = np.isfinite(oa) & np.isfinite(unp)
                                    if fin.any():
                                        d_val = float(np.max(np.abs(unp[fin] - oa[fin])))
                                        if d_val > max_diffs[m]:
                                            max_diffs[m] = d_val
                        car_rec["tasks"][task] = {
                            m: dict(
                                orig=orig_macro[m]["primary"],
                                perm=float(np.mean(perm_macros[m])),
                                max_abs_diff=float(max_diffs[m]),
                            )
                            for m in methods if m in orig_macro and perm_macros[m]
                        }
                    save_ckpt("reindexing", slug, car_rec)
                    reindexing_car_payloads.append(car_rec)
                    if idx % 10 == 0 or idx == len(reindexing_cars):
                        print(f"[REINDEXING] {idx}/{len(reindexing_cars)} cars done", flush=True)


            if "configuration" in parts:
                print(f"[CONFIGURATION] Scoring {len(role_cars)} {args.role} cars for Seen / Unseen / MidStream stratification...", flush=True)
                for idx, car in enumerate(role_cars, 1):
                    slug = hashlib.sha256(car.encode()).hexdigest()[:12]
                    cached = load_ckpt("configuration_role", slug)
                    if cached is not None:
                        configuration_role_payloads.append(cached)
                        continue
                    all_rows = list(d.window_rows(db, car))
                    qual_car = ctx.qualified.get(car, {})
                    meta_c = schema_catalog.get(car, {})
                    rec = dict(
                        vehicle_id=car,
                        dominant_unseen=bool(meta_c.get("dominant_unseen", False)),
                        has_midstream_drift=bool(meta_c.get("has_midstream_drift", False)),
                        dominant_schema=list(meta_c.get("dominant_schema", (0, 0, 0))),
                        tasks={},
                    )
                    for task in ("A", "B", "C"):
                        sel = select_stratified_windows(all_rows, car, task, int(args.configuration_windows_per_vehicle), salt=sampling.CONFIG)
                        if not sel:
                            continue
                        exs = []
                        for row, info in sel:
                            ep, local = ctx.archives.bounded(row, info)
                            ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], qual_car)
                            ex["window_id"] = row["window_id"]
                            if task == "C":
                                ex["ranking"] = f.ranking_target(
                                    ep, int(row["input_end_ns"]), 300,
                                    ctx.scaler["fields"]["cell"]["resolution"],
                                    ctx.settings["future_tolerance_seconds"],
                                    ctx.settings["min_future_fraction"],
                                    ctx.settings["min_cell_fraction"],
                                )
                            exs.append(ex)
                        preds, _ = predict_models_on_examples(
                            exs, task, models_by_task[task], ctx.device, int(args.threads), int(args.eval_batch_size)
                        )
                        methods = sorted({m for pm in preds for m in pm})
                        acc = score_task_examples(exs, preds, task, ctx.scaler)
                        rec["tasks"][task] = car_macro_from_acc(acc, task, methods)
                    save_ckpt("configuration_role", slug, rec)
                    configuration_role_payloads.append(rec)
                    if idx % 20 == 0 or idx == len(role_cars):
                        print(f"[CONFIGURATION] {idx}/{len(role_cars)} cars done", flush=True)

                # Part 2B: Isolated `diagnostic_only` Long-Tail Rescue (346 EVs)
                print(f"[DIAGNOSTICS] Indexing preprocess windows for {len(diag_cars)} isolated `diagnostic_only` cars...", flush=True)
                diag_window_map = load_diagnostic_windows(ctx.data_dir, diag_cars)
                print(f"[DIAGNOSTICS] Found L300/H300 windows for {len(diag_window_map)}/{len(diag_cars)} `diagnostic_only` cars; checking coverage...", flush=True)
                for idx, car in enumerate(diag_cars, 1):
                    slug = hashlib.sha256(car.encode()).hexdigest()[:12]
                    cached = load_ckpt("configuration_diag", slug)
                    if cached is not None:
                        configuration_diag_payloads.append(cached)
                        continue
                    all_rows = diag_window_map.get(car) or list(d.window_rows(db, car))
                    meta_c = schema_catalog.get(car, {})
                    rec = dict(
                        vehicle_id=car,
                        window_count=len(all_rows),
                        dominant_unseen=bool(meta_c.get("dominant_unseen", False)),
                        max_motors=int(meta_c.get("max_motors", 0)),
                        max_cells=int(meta_c.get("max_cells", 0)),
                        tasks={},
                    )
                    if all_rows:
                        sel = select_stratified_windows(all_rows, car, None, int(args.diag_windows_per_vehicle), salt=sampling.DIAGNOSTIC)
                        for task in ("A", "B"):
                            exs = []
                            for row, info in sel:
                                ep, local = ctx.archives.bounded(row, info)
                                ex = make_diagnostic_example_unrestricted(ep, local, ctx.scaler, ctx.settings, task)
                                if ex is not None:
                                    exs.append(ex)
                            if not exs:
                                continue
                            preds, errs = predict_models_on_examples(
                                exs, task, models_by_task[task], ctx.device, int(args.threads), int(args.eval_batch_size)
                            )
                            methods = sorted({m for pm in preds for m in pm})
                            served = {}
                            for m in methods:
                                ok_wins = sum(1 for pm in preds if np.isfinite(np.asarray(pm[m])).any())
                                served[m] = dict(
                                    served_windows=ok_wins,
                                    total_windows=len(exs),
                                    crashed=(m in errs and ok_wins == 0),
                                    sample_error=(errs[m][0] if m in errs else ""),
                                )
                            acc = score_task_examples(exs, preds, task, ctx.scaler)
                            rec["tasks"][task] = dict(
                                served=served,
                                macro=car_macro_from_acc(acc, task, methods),
                            )
                    save_ckpt("configuration_diag", slug, rec)
                    configuration_diag_payloads.append(rec)
                    if idx % 40 == 0 or idx == len(diag_cars):
                        print(f"[DIAGNOSTICS] {idx}/{len(diag_cars)} diagnostic_only cars done", flush=True)


            if "coldstart" in parts:
                max_h = max(coldstart_hours)
                coldstart_all_eligible = select_coldstart_long_span_vehicles(
                    db, role_cars, max_vehicles=0, max_hours=max_h,
                    min_query_windows=int(args.coldstart_min_query_windows),
                )
                if int(args.coldstart_max_vehicles) > 0 and len(coldstart_all_eligible) > int(args.coldstart_max_vehicles):
                    idx_sel = np.linspace(0, len(coldstart_all_eligible) - 1, int(args.coldstart_max_vehicles), dtype=int)
                    coldstart_cohort = [coldstart_all_eligible[i] for i in idx_sel]
                else:
                    coldstart_cohort = coldstart_all_eligible
                cohort_counts["coldstart_eligible_vehicles"] = len(coldstart_all_eligible)
                cohort_counts["coldstart_selected_vehicles"] = len(coldstart_cohort)
                print(
                    f"[COLD START] Running Minute-5 Z0 vs Per-Car {coldstart_hours}h on "
                    f"{len(coldstart_cohort)}/{len(coldstart_all_eligible)} long-span cars (cap={args.coldstart_max_vehicles})...",
                    flush=True,
                )
                for idx, (car, t0_ns, barrier_ns, _, _) in enumerate(coldstart_cohort, 1):
                    slug = hashlib.sha256(car.encode()).hexdigest()[:12]
                    cached = load_ckpt("coldstart", slug)
                    if cached is not None:
                        coldstart_car_payloads.append(cached)
                        continue
                    all_rows = sorted(d.window_rows(db, car), key=lambda p: int(p[0]["span_start_ns"]))
                    qual_car = ctx.qualified.get(car, {})
                    car_rec = dict(vehicle_id=car, t0_ns=t0_ns, barrier_ns=barrier_ns, entries=[], wide_slot=[])

                    # Strict time-barrier partition
                    sup_all = [p for p in all_rows if int(p[0]["span_end_ns"]) <= barrier_ns]
                    qry_all = [p for p in all_rows if int(p[0]["span_start_ns"]) > barrier_ns]
                    if sup_all and qry_all:
                        require(max(int(p[0]["span_end_ns"]) for p in sup_all) < min(int(p[0]["span_start_ns"]) for p in qry_all),
                                f"Temporal barrier overlap on {car}!")

                    for task in ("A", "B", "C"):
                        qry_t = [p for p in qry_all if d.candidate(p[0], task)]
                        sup_t = [p for p in sup_all if d.candidate(p[0], task)]
                        if len(qry_t) < 6 or not sup_t:
                            continue

                        if len(qry_t) > int(args.coldstart_max_query_windows):
                            q_idx = np.linspace(0, len(qry_t) - 1, int(args.coldstart_max_query_windows), dtype=int)
                            qry_t = [qry_t[i] for i in q_idx]

                        def build_exs(pair_list):
                            out_e = []
                            for row, info in pair_list:
                                ep, local = ctx.archives.bounded(row, info)
                                ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], qual_car)
                                ex["window_id"] = row["window_id"]
                                ex["span_end_ns"] = int(row["span_end_ns"])
                                if task == "C":
                                    ex["ranking"] = f.ranking_target(
                                        ep, int(row["input_end_ns"]), 300,
                                        ctx.scaler["fields"]["cell"]["resolution"],
                                        ctx.settings["future_tolerance_seconds"],
                                        ctx.settings["min_future_fraction"],
                                        ctx.settings["min_cell_fraction"],
                                    )
                                out_e.append(ex)
                            return out_e

                        qry_exs = build_exs(qry_t)

                        coral_only = dict(population={"coral": models_by_task[task]["population"]["coral"]}, tabular={}, neural={})
                        coral_preds, _ = predict_models_on_examples(
                            qry_exs, task, coral_only, ctx.device, int(args.threads), int(args.eval_batch_size)
                        )
                        coral_macro = car_macro_from_acc(score_task_examples(qry_exs, coral_preds, task, ctx.scaler), task, ["coral"])
                        if "coral" not in coral_macro:
                            continue
                        car_rec["entries"].append(dict(
                            vehicle_id=car, task=task, budget_hours=0, budget_label="5min(Z0)",
                            method="coral_Z0", support_windows=0, query_windows=len(qry_exs),
                            service_ready=True, score=coral_macro["coral"]["primary"],
                            fit_seconds=0.0, model_bytes=0,
                        ))


                        max_sup_cap = 180
                        if len(sup_t) > max_sup_cap:

                            cut_24 = t0_ns + 24 * 3600 * 1_000_000_000
                            early = [p for p in sup_t if int(p[0]["span_end_ns"]) <= cut_24]
                            later = [p for p in sup_t if int(p[0]["span_end_ns"]) > cut_24]
                            rem = max(32, max_sup_cap - len(early))
                            if len(later) > rem:
                                l_idx = np.linspace(0, len(later) - 1, rem, dtype=int)
                                later = [later[i] for i in l_idx]
                            sup_t_use = early + later
                        else:
                            sup_t_use = sup_t
                        sup_exs_all = build_exs(sup_t_use)


                        if task in ("B", "C") and "reindexing" in parts:
                            ws = run_wide_slot_bms_reindexing_test(sup_exs_all, qry_exs, task, ctx.scaler)
                            if ws is not None:
                                ws["vehicle_id"] = car
                                car_rec["wide_slot"].append(ws)

                        # Fit per-car custom external models at each causal time budget H in {6, 24, 72, 168}h
                        car_methods = ("per_car_RF", "per_car_XGB") if task == "A" else (
                            ("per_car_RF", "per_car_XGB", "per_car_MLP") if task == "B" else ("per_car_RF", "per_car_XGB")
                        )
                        for h_bud in coldstart_hours:
                            cut_ns = t0_ns + int(h_bud * 3600 * 1_000_000_000)
                            sup_h = [ex for ex in sup_exs_all if ex["span_end_ns"] <= cut_ns]
                            sup_xy = _extract_car_tabular_xy(sup_h, task) if len(sup_h) >= 2 else {}
                            for m_name in car_methods:
                                if not sup_xy:
                                    car_rec["entries"].append(dict(
                                        vehicle_id=car, task=task, budget_hours=h_bud, budget_label=f"{h_bud}h",
                                        method=m_name, support_windows=len(sup_h), query_windows=len(qry_exs),
                                        service_ready=False, score=None, fit_seconds=0.0, model_bytes=0,
                                    ))
                                    continue
                                p_list, fit_s, m_bytes, ready = _fit_predict_per_car_tabular(
                                    sup_xy, qry_exs, task, m_name, seed=17 + h_bud, threads=int(args.threads)
                                )
                                mac = car_macro_from_acc(score_task_examples(qry_exs, p_list, task, ctx.scaler), task, [m_name])
                                ok = ready and (m_name in mac)
                                car_rec["entries"].append(dict(
                                    vehicle_id=car, task=task, budget_hours=h_bud, budget_label=f"{h_bud}h",
                                    method=m_name, support_windows=len(sup_h), query_windows=len(qry_exs),
                                    service_ready=ok, score=(mac[m_name]["primary"] if ok else None),
                                    fit_seconds=fit_s, model_bytes=m_bytes,
                                ))
                    save_ckpt("coldstart", slug, car_rec)
                    coldstart_car_payloads.append(car_rec)
                    if idx % 5 == 0 or idx == len(coldstart_cohort):
                        print(f"[COLD START] {idx}/{len(coldstart_cohort)} cars done", flush=True)


        reindexing_summary = []
        reindexing_per_vehicle = []
        reindexing_by_tm = defaultdict(list)
        for rec in reindexing_car_payloads:
            for task, mmap in rec["tasks"].items():
                for m, vals in mmap.items():
                    reindexing_by_tm[(task, m)].append(vals)
                    reindexing_per_vehicle.append(dict(
                        vehicle_id=rec["vehicle_id"],
                        task=task,
                        method=m,
                        orig_score=float(vals["orig"]),
                        perm_score=float(vals["perm"]),
                        delta=float(vals["perm"]) - float(vals["orig"]),
                        max_abs_diff=float(vals["max_abs_diff"]),
                    ))
        for (task, m), items in sorted(reindexing_by_tm.items(), key=lambda kv: (kv[0][0], 0 if kv[0][1] == "coral" else 1, kv[0][1])):
            orig_m = float(np.mean([it["orig"] for it in items]))
            perm_m = float(np.mean([it["perm"] for it in items]))
            reindexing_summary.append(dict(
                task=task, method=m, vehicles=len(items),
                orig_mean=orig_m, perm_mean=perm_m,
                delta_mean=perm_m - orig_m,
                max_abs_diff=float(max(it["max_abs_diff"] for it in items)),
            ))


        reindexing_wide_rows = [ws for rec in coldstart_car_payloads for ws in rec.get("wide_slot", [])]
        reindexing_wide_slot = []
        for task in ("B", "C"):
            sub = [r_ for r_ in reindexing_wide_rows if r_["task"] == task]
            if sub:
                om = float(np.mean([r_["orig_score"] for r_ in sub]))
                pm = float(np.mean([r_["permuted_score"] for r_ in sub]))
                # Positive degradation = worse after permutation
                deg = (pm - om) if task == "B" else (om - pm)
                reindexing_wide_slot.append(dict(
                    task=task, vehicles=len(sub), orig_mean=om, perm_mean=pm, degradation=deg,
                ))


        configuration_topology = []
        for task in ("A", "B", "C"):
            methods = sorted({m for rec in configuration_role_payloads for m in rec["tasks"].get(task, {})},
                             key=lambda m: (0 if m == "coral" else 1, m))
            seen_means = {}
            for cohort_name, pred_fn in (
                ("seen_schema", lambda rec: not rec["dominant_unseen"]),
                ("unseen_schema", lambda rec: rec["dominant_unseen"]),
                ("midstream_drift", lambda rec: rec["has_midstream_drift"]),
                ("all_role", lambda rec: True),
            ):
                for m in methods:
                    vals = [
                        rec["tasks"][task][m]["primary"]
                        for rec in configuration_role_payloads
                        if pred_fn(rec) and m in rec["tasks"].get(task, {})
                    ]
                    if not vals:
                        continue
                    sc = float(np.mean(vals))
                    if cohort_name == "seen_schema":
                        seen_means[m] = sc
                    gap = (sc - seen_means[m]) if (cohort_name in ("unseen_schema", "midstream_drift") and m in seen_means) else None
                    configuration_topology.append(dict(
                        task=task, cohort=cohort_name, method=m, vehicles=len(vals),
                        score=sc, gap_vs_seen=gap,
                    ))


        configuration_diag_serve, configuration_diag_acc = [], []
        for task in ("A", "B"):
            diag_with_t = [rec for rec in configuration_diag_payloads if task in rec["tasks"]]
            if not diag_with_t:
                continue
            methods = sorted({m for rec in diag_with_t for m in rec["tasks"][task]["served"]},
                             key=lambda m: (0 if m == "coral" else 1, m))
            for m in methods:
                att = len(diag_with_t)
                srv = sum(1 for rec in diag_with_t if rec["tasks"][task]["served"].get(m, {}).get("served_windows", 0) > 0)
                crsh = sum(1 for rec in diag_with_t if rec["tasks"][task]["served"].get(m, {}).get("crashed", False))
                errs = [rec["tasks"][task]["served"].get(m, {}).get("sample_error", "") for rec in diag_with_t]
                sample_err = next((e for e in errs if e), "")
                configuration_diag_serve.append(dict(
                    task=task, method=m, attempted_vehicles=att, served_vehicles=srv,
                    vehicle_serve_rate_pct=100.0 * srv / att if att else 0.0,
                    crashed_vehicles=crsh, sample_error=sample_err,
                ))
            for sl_name, pred_fn in (
                ("all_diag_scorable", lambda r_: True),
                ("unseen_schema_diag", lambda r_: r_["dominant_unseen"]),
                ("triple_motor_EV", lambda r_: r_["max_motors"] >= 3),
                ("mini_pack(<85_cell)", lambda r_: 0 < r_["max_cells"] < 85),
                ("zero_cell_sys_only", lambda r_: r_["max_cells"] == 0),
            ):
                for m in ("coral", "random_forest", "mlp", "saits", "patchtst"):
                    vals = [
                        rec["tasks"][task]["macro"][m]["primary"]
                        for rec in diag_with_t
                        if pred_fn(rec) and m in rec["tasks"][task]["macro"]
                    ]
                    if vals:
                        configuration_diag_acc.append(dict(
                            task=task, slice=sl_name, method=m, vehicles=len(vals), score=float(np.mean(vals)),
                        ))


        coldstart_all_entries = [e for rec in coldstart_car_payloads for e in rec.get("entries", [])]
        coldstart_curve = []
        coral_z0_by_car = {
            (e["task"], e["vehicle_id"]): e["score"]
            for e in coldstart_all_entries if e["method"] == "coral_Z0" and e["score"] is not None
        }
        grouped_c = defaultdict(list)
        for e in coldstart_all_entries:
            grouped_c[(e["task"], e["budget_hours"], e["budget_label"], e["method"])].append(e)
        for (task, bh, bl, m), items in sorted(grouped_c.items(), key=lambda kv: (kv[0][0], kv[0][1], 0 if kv[0][3] == "coral_Z0" else 1, kv[0][3])):
            tot = len(items)
            ready_items = [it for it in items if it["service_ready"] and it["score"] is not None]
            if not ready_items:
                continue
            sc = float(np.mean([it["score"] for it in ready_items]))

            z0_vals = [coral_z0_by_car[(task, it["vehicle_id"])] for it in ready_items if (task, it["vehicle_id"]) in coral_z0_by_car]

            if m == "coral_Z0" or not z0_vals:
                delta_z0 = None
            else:
                z0_m = float(np.mean(z0_vals))
                delta_z0 = (sc - z0_m) if task in ("A", "B") else (z0_m - sc)
            fits = [it["fit_seconds"] for it in ready_items if it["fit_seconds"] is not None]
            b_sz = [it["model_bytes"] / 1024.0 for it in ready_items if it["model_bytes"] is not None]
            coldstart_curve.append(dict(
                task=task, budget_hours=bh, budget_label=bl, method=m,
                vehicles_total=tot, vehicles_evaluated=len(ready_items),
                service_ready_pct=100.0 * len(ready_items) / tot if tot else 0.0,
                score=sc, delta_vs_coral_z0=delta_z0,
                median_fit_s=(float(np.median(fits)) if fits else None),
                median_model_kb=(float(np.median(b_sz)) if b_sz else None),
            ))

        coldstart_tco, tco_meta = compute_population_tco_ledger(coldstart_all_entries, coral_bundle, coral_spec["directory"], plan) if coldstart_all_entries else ([], {})

        tables = dict(
            reindexing_summary=reindexing_summary,
            reindexing_wide_slot=reindexing_wide_slot,
            configuration_topology=configuration_topology,
            configuration_diag_serve=configuration_diag_serve,
            configuration_diag_acc=configuration_diag_acc,
            coldstart_curve=coldstart_curve,
            coldstart_tco=coldstart_tco,
        )


        write_csv(out / "reindexing_permutation_summary.csv", reindexing_summary)
        write_csv(out / "reindexing_permutation_per_vehicle.csv", reindexing_per_vehicle)
        write_csv(out / "reindexing_wide_slot_collapse.csv", reindexing_wide_slot)
        write_csv(out / "reindexing_wide_slot_per_vehicle.csv", reindexing_wide_rows)
        write_csv(out / "configuration_topology_stratification.csv", configuration_topology)
        write_csv(out / "configuration_diagnostic_serve_rate.csv", configuration_diag_serve)
        write_csv(out / "configuration_diagnostic_accuracy.csv", configuration_diag_acc)
        write_csv(out / "coldstart_coldstart_curve.csv", coldstart_curve)
        write_csv(out / "coldstart_coldstart_per_vehicle.csv", coldstart_all_entries)
        write_csv(out / "coldstart_population_tco_ledger.csv", coldstart_tco)

        clip = format_summary_report(dict(config, cohort_counts=cohort_counts), tables)
        (out / "summary_report.txt").write_text(clip, encoding="utf-8")

        report = dict(
            status=STATUS,
            version=VERSION,
            config_sha256=digest,
            config=config,
            cohort_counts=cohort_counts,
            tco_meta=tco_meta,
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        rt.write_completed(out, PREFIX, report)
        print("\n" + clip, flush=True)


def parser():
    p = argparse.ArgumentParser(description="CORAL GENERALIZATION: BMS Permutation, Unseen Topologies + 346-EV Rescue & Cold-Start/TCO")
    p.add_argument("--coral-dir", type=Path, required=True, help="Completed CORAL validation directory")
    p.add_argument("--evaluation-dir", type=Path, required=True, help="Completed sealed EVALUATION freeze directory")
    p.add_argument("--output-dir", type=Path, required=True, help="New versioned output directory")
    p.add_argument("--role", choices=("target", "validation"), default="target", help="Primary evaluation role (default: target)")
    p.add_argument("--parts", default="reindexing,configuration,coldstart", help="Comma-separated GENERALIZATION sub-experiments: reindexing,configuration,coldstart")
    p.add_argument("--a-baselines", default=",".join(DEFAULT_A_BASELINES))
    p.add_argument("--b-baselines", default=",".join(DEFAULT_B_BASELINES))
    p.add_argument("--c-baselines", default=",".join(DEFAULT_C_BASELINES))
    p.add_argument("--max-vehicles", type=int, default=0, help="Cap role vehicles for smoke testing (0 = all)")
    p.add_argument("--max-diag-vehicles", type=int, default=0, help="Cap diagnostic_only vehicles for smoke testing (0 = all 346)")
    p.add_argument("--vehicle-roles-file", type=Path, default=None, help="Optional vehicle_roles CSV (auto-read from EVALUATION freeze if omitted)")
    p.add_argument("--reindexing-reps", type=int, default=3, help="Number of BMS entity permutations R (default: 3)")
    p.add_argument("--reindexing-max-vehicles", type=int, default=0, help="Cap vehicles for REINDEXING permutation audit (0 = all eligible vehicles with >=2 cells/probes/motors)")
    p.add_argument("--reindexing-windows-per-vehicle", type=int, default=16, help="Windows/vehicle for REINDEXING")
    p.add_argument("--configuration-windows-per-vehicle", type=int, default=48, help="Windows/vehicle for CONFIGURATION role topology stratification")
    p.add_argument("--diag-windows-per-vehicle", type=int, default=12, help="Windows/vehicle for DIAGNOSTICS 346 diagnostic_only rescue")
    p.add_argument("--coldstart-max-vehicles", type=int, default=0, help="Cap long-span vehicles for COLD START Minute-5 vs 6h..168h cold-start (0 = all vehicles meeting temporal barrier)")
    p.add_argument("--coldstart-hours", default="6,24,72,168", help="Comma-separated causal support hour budgets")
    p.add_argument("--coldstart-min-query-windows", type=int, default=20, help="Min post-barrier query windows per COLD START vehicle")
    p.add_argument("--coldstart-max-query-windows", type=int, default=48, help="Max post-barrier query windows per COLD START vehicle")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true", help="Resume from atomic per-vehicle checkpoints")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
