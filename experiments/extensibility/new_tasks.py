#!/usr/bin/env python3
"""Evaluate probe ranking and energy prediction with a frozen encoder."""


import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import sampling_keys as sampling
import io
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    def threadpool_limits(limits=None):
        return nullcontext()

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
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

CODE_DIR = Path(__file__).resolve().parent

import coral_model as coral_net
import train_coral as coral_training
import evaluate_coral
import evaluation_protocol as evaluation


abc, b, d, f, r, rt, require = evaluation.abc, evaluation.b, evaluation.d, evaluation.f, evaluation.art.r, evaluation.abc.rt, evaluation.require
n = abc.n

PREFIX = "new_tasks"
STATUS = "complete_new_tasks"
VERSION = "CORAL-NEW_TASKS"
SCOPE = "validation_extensibility_development_only"
KIB = 1024.0
MIB = 1024.0 ** 2

# Feature dimensions (explicitly tracked for reproducibility & audits)
PROBE_CORAL_NEURAL_DIM = 48 + 32 + 64
PROBE_CORAL_LINEAR_DIM = 2 * PROBE_CORAL_NEURAL_DIM    # [e_p, e_p - mean_P(e_p)] = 288
PROBE_CORAL_AUX_DIM = 6 + 12                         # pack-centered b_anchors(6) + b_regime(12) = 18
PROBE_TABULAR_DIM = 24                             # 24 rich per-probe + pack causal features

ENERGY_CORAL_LINEAR_DIM = (5 * 48 + 48 + 2 * 48) + (64 + 64 + 64)  # 384 state + 192 latent = 576
ENERGY_CORAL_EXTRA_DIM = coral_net.TOTAL_PHYS_DIM + 6 + 6 + 6          # phys_all(36) + b_anc_V(6) + b_anc_I(6) + E_anc(6) = 54
ENERGY_TABULAR_DIM = 38                            # 38 rich multi-table causal features
ENERGY_SEQ_DIM = 14                                # 31-step multi-table sequence for Transformer

TASK_D_ZERO_PARAM = ("history_relative_hotness", "current_high_temp", "predicted_temp_trend")
TASK_E_ZERO_PARAM = ("history_power_integral", "recent60_power_integral", "last_power_integral")

SCALAR_IDX = {name: i for i, name in enumerate(f.SCALAR_NAMES)}


def configure_warning_hygiene():
    warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn.*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"lightgbm.*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"xgboost.*")


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_param_sha256(module: nn.Module) -> str:
    """Compute exact deterministic SHA-256 over all parameters and buffers of a PyTorch module."""
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def module_param_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def serialized_torch_bytes(obj) -> int:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return int(buf.tell())


def serialized_sklearn_bytes(obj) -> int:
    buf = io.BytesIO()
    if joblib is not None:
        joblib.dump(obj, buf, compress=0)
    else:
        import pickle
        pickle.dump(obj, buf)
    return int(buf.tell())


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for row in rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return f.sha256(path)


# 1. Strictly Causal Task D & Task E Target Construction (Zero Leakage)


def probe_hotspot_target(
    ep: dict,
    cutoff: int,
    horizon_seconds: int = 300,
    tolerance_seconds: int = 15,
    min_future_fraction: float = 0.7,
    min_probe_fraction: float = 0.9,
    min_probes: int = 4,
) -> dict:
    """Task D: Future 5-min Thermal-Hotspot Probe Ranking target (H300).

    Symmetric to Task C (`preprocess.ranking_target`), adapted cleanly to discrete
    1-degC quantized temperature probes:
      - Evaluates genuine future probe arrays strictly after `cutoff` on the 10s horizon grid.
      - At each matched timestamp `i` with >=90% valid probes, marks probe `p` as a hotspot hit
        iff `temp[i, p] >= percentile(temp[i, valid], 90) - 1e-6` (exact top-10% discrete band,
        preserving discrimination even when pack thermal spread is 1 degC).
      - Continuous relevance r_p in [0, 1] = hit fraction over valid future timepoints.
      - Non-degenerate iff >= min_probes eligible probes, r is non-constant, and 0 < |R| < |eligible|.
    """
    a, valid = ep["probe_values"], ep["probe_valid"]
    nprobe = int(a.shape[1]) if a.ndim == 2 else 0
    if nprobe < min_probes:
        return {"eligible": False, "reason": "insufficient_probes"}
    step = int(ep["grid_seconds"])
    if horizon_seconds <= 0 or horizon_seconds % step:
        raise ValueError("Horizon must be a positive multiple of grid_seconds")
    targets = np.arange(
        cutoff + step * 1_000_000_000,
        cutoff + (horizon_seconds + step) * 1_000_000_000,
        step * 1_000_000_000,
        dtype=np.int64,
    )
    index = f.future_match(ep["raw_time_ns"], valid.mean(axis=1) >= min_probe_fraction, targets, cutoff, tolerance_seconds)
    index = index[index >= 0]
    future_frac = len(index) / len(targets)
    if future_frac < min_future_fraction:
        return {"eligible": False, "reason": "future_coverage", "future_fraction": float(future_frac)}

    hits = np.zeros(nprobe, dtype=np.float64)
    denom = np.zeros(nprobe, dtype=np.float64)
    for idx in index:
        mask = valid[idx] & np.isfinite(a[idx])
        if mask.sum() < min_probes:
            continue
        vals_t = a[idx, mask]
        thresh = float(np.percentile(vals_t, 90))
        hits += mask & (a[idx] >= thresh - 1e-6)
        denom += mask

    min_obs = math.ceil(len(index) * min_future_fraction)
    eligible_probes = denom >= min_obs
    if int(eligible_probes.sum()) < min_probes:
        return {"eligible": False, "reason": "insufficient_eligible_probes"}

    rel = np.divide(hits, denom, out=np.zeros(nprobe, dtype=np.float64), where=denom > 0)
    vals = rel[eligible_probes]
    k = max(1, math.ceil(0.10 * len(vals)))
    if np.allclose(vals, vals[0], rtol=0.0, atol=1e-12) or not np.any(vals > 0):
        return {"eligible": False, "reason": "degenerate_relevance", "future_fraction": float(future_frac)}
    r_thresh = float(np.percentile(vals, 90))
    relevant_set = eligible_probes & (rel > 0) & (rel >= r_thresh - 1e-12)
    n_rel = int(relevant_set.sum())
    if n_rel <= 0 or n_rel >= int(eligible_probes.sum()):
        return {"eligible": False, "reason": "degenerate_relevant_set", "future_fraction": float(future_frac)}

    return {
        "eligible": True,
        "reason": "ok",
        "relevance": rel.astype(np.float32),
        "eligible_probes": eligible_probes.astype(bool),
        "relevant_set": relevant_set.astype(bool),
        "k": int(k),
        "future_fraction": float(future_frac),
        "observed_timepoints": int(len(index)),
    }


def energy_integral_target(
    ep: dict,
    cutoff: int,
    horizon_seconds: int = 300,
    tolerance_seconds: int = 15,
    min_future_fraction: float = 0.7,
) -> dict:
    """Task E: Future 5-min Net Energy Consumption / Throughput Integral (H300, Wh).

    Computes strictly causal net pack energy over (cutoff, cutoff + horizon_seconds]:
      E_Wh = mean_{matched valid 10s steps}(V_pack(t) * I_pack(t)) * (horizon_seconds / 3600.0).
    Requires simultaneous genuine (non-carried) pack_voltage and pack_current observations
    at >= 70% of future 10s targets. Positive = net discharge (propulsion); negative = net charge.
    """
    sv = ep["scalar_values"]
    sm = ep["scalar_valid"]
    iv, ii = SCALAR_IDX["pack_voltage"], SCALAR_IDX["pack_current"]
    both_valid = sm[:, iv] & sm[:, ii] & np.isfinite(sv[:, iv]) & np.isfinite(sv[:, ii])
    step = int(ep["grid_seconds"])
    if horizon_seconds <= 0 or horizon_seconds % step:
        raise ValueError("Horizon must be a positive multiple of grid_seconds")
    targets = np.arange(
        cutoff + step * 1_000_000_000,
        cutoff + (horizon_seconds + step) * 1_000_000_000,
        step * 1_000_000_000,
        dtype=np.int64,
    )
    index = f.future_match(ep["raw_time_ns"], both_valid, targets, cutoff, tolerance_seconds)
    index = index[index >= 0]
    future_frac = len(index) / len(targets)
    if future_frac < min_future_fraction:
        return {"eligible": False, "reason": "future_coverage", "future_fraction": float(future_frac)}

    power_w = sv[index, iv].astype(np.float64) * sv[index, ii].astype(np.float64)
    if not np.isfinite(power_w).all():
        return {"eligible": False, "reason": "nonfinite_power"}
    energy_wh = float(power_w.mean() * (horizon_seconds / 3600.0))
    return {
        "eligible": True,
        "reason": "ok",
        "energy_wh": energy_wh,
        "mean_power_kw": float(power_w.mean() / 1000.0),
        "future_fraction": float(future_frac),
        "observed_timepoints": int(len(index)),
    }


# 2. Causal Baseline Feature Extraction (Strictly t <= cutoff, Zero Leakage)


def _safe_mean(vals, mask, default=0.0):
    cnt = int(mask.sum())
    return float(vals[mask].mean()) if cnt > 0 else float(default)


def _safe_std(vals, mask, default=0.0):
    cnt = int(mask.sum())
    return float(vals[mask].std()) if cnt >= 2 else float(default)


def _safe_quantiles(vals, mask, default=0.0):
    cnt = int(mask.sum())
    if cnt <= 0:
        return float(default), float(default), float(default)
    v = vals[mask]
    q25, q50, q75 = np.percentile(v, [25.0, 50.0, 75.0])
    return float(q25), float(q50), float(q75)


def _last_visible(vals, mask, default=0.0):
    idx = np.where(mask)[0]
    return float(vals[idx[-1]]) if len(idx) else float(default)


def _extract_physical_scalar_series(allowed: dict, scaler: dict):
    """Unscale strictly permitted causal input tensors back to physical units."""
    out = {}
    sv = allowed["scalar_values"]
    vis = allowed["scalar_visible"]
    orig = allowed["scalar_original"] & vis
    for name in ("pack_voltage", "pack_current", "soc", "speed", "temp_max", "temp_min"):
        j = SCALAR_IDX[name]
        st = scaler["fields"][name]
        c, s = float(st["center"]), float(st["scale"])
        phys = sv[:, j].astype(np.float64) * s + c
        out[name] = (phys, vis[:, j].astype(bool), orig[:, j].astype(bool))
    return out


def extract_task_d_features(allowed: dict, scaler: dict):
    """Extract 24 rich per-probe causal features & 3 zero-param baselines strictly from t <= cutoff.

    Returns (X_tab [P, 24], zero_param_preds dict[str, np.ndarray(P)], ok_bool).
    Zero dependence on probe slot index (strictly permutation-equivariant).
    """
    pv = allowed["probe_values"]
    pvis = allowed["probe_visible"].astype(bool)
    porig = (allowed["probe_original"] & pvis).astype(bool)
    page = allowed["probe_age_seconds"].astype(np.float64) / 300.0
    elapsed = allowed["elapsed_seconds"].astype(np.float64)  # [-300, 0]
    T, P = pv.shape
    if P == 0:
        return None, None, False

    st_p = scaler["fields"]["probe"]
    p_center, p_scale = float(st_p["center"]), float(st_p["scale"])
    # Normalized probe values + physical degC values
    p_norm = np.where(pvis, pv.astype(np.float64), np.nan)
    p_phys = np.where(pvis, p_norm * p_scale + p_center, np.nan)
    if not pvis.any():
        return None, None, False

    # Pack-level per-step median & max across visible probes
    step_any = pvis.any(axis=1)
    step_med = np.zeros(T, dtype=np.float64)
    step_max = np.zeros(T, dtype=np.float64)
    step_spread = np.zeros(T, dtype=np.float64)
    step_p90 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        if step_any[t]:
            vt = p_phys[t, pvis[t]]
            step_med[t] = float(np.median(vt))
            step_max[t] = float(np.max(vt))
            step_spread[t] = float(np.max(vt) - np.min(vt))
            step_p90[t] = float(np.percentile(vt, 90.0))

    recent_mask = elapsed >= -65.0
    early_mask = elapsed < -65.0

    # Pack electrical/thermal context strictly from permitted causal inputs
    sc = _extract_physical_scalar_series(allowed, scaler)
    I_phys, I_vis, I_orig = sc["pack_current"]
    V_speed, V_vis, _ = sc["speed"]
    soc_p, soc_vis, _ = sc["soc"]
    I_mean = _safe_mean(I_phys, I_orig, _safe_mean(I_phys, I_vis, 0.0))
    I_rms_sq = _safe_mean(I_phys ** 2, I_orig, _safe_mean(I_phys ** 2, I_vis, 0.0))
    joule_norm = float(math.asinh(I_rms_sq / 2500.0))
    speed_mean = _safe_mean(V_speed, V_vis, 0.0) / 32.0
    soc_last = (_last_visible(soc_p, soc_vis, 68.0) - 68.0) / 35.0

    cat_vis = allowed["category_visible"][:, 1].astype(bool)
    cat_val = allowed["category_values"][:, 1]
    stopped = V_vis & (V_speed < 0.5)
    is_chg_t = (cat_vis & ((cat_val == 1) | (cat_val == 2))) | (I_vis & (I_phys < -5.0) & stopped)
    is_chg_now = float(is_chg_t[-1])
    chg_frac = float(is_chg_t.mean())

    pack_spread_last = float(step_spread[np.where(step_any)[0][-1]]) if step_any.any() else 0.0
    pack_med_last = float(step_med[np.where(step_any)[0][-1]]) if step_any.any() else p_center
    pack_med_mean = float(step_med[step_any].mean()) if step_any.any() else p_center
    log_p = float(math.log1p(P))

    X = np.zeros((P, PROBE_TABULAR_DIM), dtype=np.float32)
    z_hist_rel = np.zeros(P, dtype=np.float64)
    z_last = np.zeros(P, dtype=np.float64)
    z_trend = np.zeros(P, dtype=np.float64)

    last_phys_arr = np.zeros(P, dtype=np.float64)
    mean_phys_arr = np.zeros(P, dtype=np.float64)
    rec60_phys_arr = np.zeros(P, dtype=np.float64)

    for p in range(P):
        vis_p = pvis[:, p]
        orig_p = porig[:, p]
        m_use = orig_p if orig_p.any() else vis_p
        vals_p = p_phys[:, p]
        if m_use.any():
            lp = _last_visible(vals_p, vis_p, pack_med_last)
            mp = _safe_mean(vals_p, m_use, lp)
            _, medp, _ = _safe_quantiles(vals_p, m_use, lp)
            r60 = _safe_mean(vals_p, m_use & recent_mask, lp)
            e240 = _safe_mean(vals_p, m_use & early_mask, mp)
            stdp = _safe_std(vals_p, m_use, 0.0)
            obs_fr = float(orig_p.mean())
            age_last = float(page[np.where(vis_p)[0][-1], p]) if vis_p.any() else 1.0
            rel_series = vals_p[m_use] - step_med[m_use]
            rel_mean = float(rel_series.mean())
            hit_all = float((vals_p[m_use] >= step_p90[m_use] - 1e-6).mean())
            m60 = m_use & recent_mask
            hit_60 = float((vals_p[m60] >= step_p90[m60] - 1e-6).mean()) if m60.any() else hit_all
            # Linear slope over observed timestamps (degC / 300s)
            if int(m_use.sum()) >= 2:
                tt = elapsed[m_use] / 300.0
                yy = vals_p[m_use]
                denom_t = float(np.sum((tt - tt.mean()) ** 2))
                slope = float(np.sum((tt - tt.mean()) * (yy - yy.mean())) / denom_t) if denom_t > 1e-8 else 0.0
            else:
                slope = 0.0
            slope = float(np.clip(slope, -10.0, 10.0))
        else:
            lp = mp = medp = r60 = e240 = pack_med_last
            stdp = obs_fr = hit_all = hit_60 = slope = 0.0
            age_last = 1.0
            rel_mean = 0.0

        last_phys_arr[p] = lp
        mean_phys_arr[p] = mp
        rec60_phys_arr[p] = r60

        z_hist_rel[p] = rel_mean
        z_last[p] = lp
        z_trend[p] = lp + 0.5 * slope  # linear extrapolation to T+150s (horizon midpoint)

        X[p, 0] = (lp - p_center) / p_scale
        X[p, 1] = (mp - p_center) / p_scale
        X[p, 2] = (medp - p_center) / p_scale
        X[p, 3] = (r60 - p_center) / p_scale
        X[p, 4] = (e240 - p_center) / p_scale
        X[p, 5] = (r60 - e240) / max(p_scale, 1.0)
        X[p, 6] = stdp / max(p_scale, 1.0)
        X[p, 7] = obs_fr
        X[p, 8] = age_last
        X[p, 9] = lp - pack_med_last
        X[p, 10] = rel_mean
        X[p, 11] = r60 - pack_med_last
        X[p, 12] = lp - (float(step_max[np.where(step_any)[0][-1]]) if step_any.any() else lp)
        X[p, 14] = hit_all
        X[p, 15] = hit_60
        X[p, 16] = pack_spread_last
        X[p, 17] = (pack_med_mean - p_center) / p_scale
        X[p, 18] = I_mean / 13.8
        X[p, 19] = joule_norm
        X[p, 20] = speed_mean
        X[p, 21] = soc_last
        X[p, 22] = is_chg_now
        X[p, 23] = chg_frac + 0.01 * log_p

    # Exact tie-aware percentile rank of last_phys_arr among pack probes (permutation-equivariant!)
    less = (last_phys_arr[None, :] < last_phys_arr[:, None]).sum(axis=1)
    eq = (last_phys_arr[None, :] == last_phys_arr[:, None]).sum(axis=1)
    X[:, 13] = ((less + 0.5 * (eq - 1.0)) / max(P - 1, 1)).astype(np.float32)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    zero_preds = {
        "history_relative_hotness": np.nan_to_num(z_hist_rel, nan=0.0).astype(np.float64),
        "current_high_temp": np.nan_to_num(z_last, nan=0.0).astype(np.float64),
        "predicted_temp_trend": np.nan_to_num(z_trend, nan=0.0).astype(np.float64),
    }
    return X, zero_preds, True


def extract_task_e_features(allowed: dict, scaler: dict):


    elapsed = allowed["elapsed_seconds"].astype(np.float64)
    T = len(elapsed)
    sc = _extract_physical_scalar_series(allowed, scaler)
    V_p, V_vis, V_orig = sc["pack_voltage"]
    I_p, I_vis, I_orig = sc["pack_current"]
    soc_p, soc_vis, soc_orig = sc["soc"]
    spd_p, spd_vis, spd_orig = sc["speed"]
    tmax_p, tmax_vis, _ = sc["temp_max"]
    tmin_p, tmin_vis, _ = sc["temp_min"]

    P_vis = V_vis & I_vis
    P_orig = V_orig & I_orig
    if not P_vis.any():
        return None, None, None, False

    P_use = P_orig if P_orig.any() else P_vis
    # Instantaneous power scaled directly into 5-min equivalent energy Wh (= P_W / 12.0)
    E_step = np.where(P_vis, (V_p * I_p) / 12.0, 0.0)
    recent_m = elapsed >= -65.0
    early_m = elapsed < -65.0

    E_hist = _safe_mean(E_step, P_use, 0.0)
    E_last = _last_visible(E_step, P_vis, E_hist)
    E_rec60 = _safe_mean(E_step, P_use & recent_m, E_last)
    E_early = _safe_mean(E_step, P_use & early_m, E_hist)
    E_q25, E_med, E_q75 = _safe_quantiles(E_step, P_use, E_hist)
    E_iqr = max(0.0, E_q75 - E_q25)
    E_std = _safe_std(E_step, P_use, 0.0)
    E_abs = _safe_mean(np.abs(E_step), P_use, 0.0)
    P_pos_frac = float((E_step[P_use] > 10.0).mean())
    P_neg_frac = float((E_step[P_use] < -10.0).mean())
    P_obs_frac = float(P_orig.mean())

    # Motor summaries (permutation-invariant mean across existing motors)
    if "motor_values" in allowed and allowed["motor_values"].shape[1] >= 2:
        mv = allowed["motor_values"]
        mvis = allowed["motor_visible"].astype(bool)
        nm = mv.shape[1] // 2
        st_w, st_tau = scaler["fields"]["motor_speed"], scaler["fields"]["motor_torque"]
        mw = mv[:, 0::2].astype(np.float64) * float(st_w["scale"]) + float(st_w["center"])
        mtau = mv[:, 1::2].astype(np.float64) * float(st_tau["scale"]) + float(st_tau["center"])
        mw_vis = mvis[:, 0::2]
        mtau_vis = mvis[:, 1::2]
        w_t = np.where(mw_vis.any(axis=1), np.sum(np.where(mw_vis, mw, 0.0), axis=1) / np.maximum(mw_vis.sum(axis=1), 1), 0.0)
        tau_t = np.where(mtau_vis.any(axis=1), np.sum(np.where(mtau_vis, mtau, 0.0), axis=1) / np.maximum(mtau_vis.sum(axis=1), 1), 0.0)
        mpow_valid = mw_vis & mtau_vis
        # Mechanical shaft power summed over active motors: sum(w * tau) * 2pi/60 -> W -> /12 = Wh equiv
        mpow_t = np.sum(np.where(mpow_valid, mw * mtau * (2.0 * math.pi / 60.0) / 12.0, 0.0), axis=1)
        m_any_w = mw_vis.any(axis=1)
        m_any_tau = mtau_vis.any(axis=1)
        m_any_p = mpow_valid.any(axis=1)
        motor_count = float(nm)
    else:
        w_t = np.zeros(T, dtype=np.float64)
        tau_t = np.zeros(T, dtype=np.float64)
        mpow_t = np.zeros(T, dtype=np.float64)
        m_any_w = np.zeros(T, dtype=bool)
        m_any_tau = np.zeros(T, dtype=bool)
        m_any_p = np.zeros(T, dtype=bool)
        motor_count = 0.0

    # Operating regime & stop-streak
    cat_vis = allowed["category_visible"]
    cat_val = allowed["category_values"]
    chg_vis = cat_vis[:, 1].astype(bool)
    chg_val = cat_val[:, 1]
    stopped_t = (spd_vis & (spd_p < 0.5)) | (~spd_vis & m_any_w & (np.abs(w_t) < 15.0))
    is_chg_t = (chg_vis & ((chg_val == 1) | (chg_val == 2))) | (I_vis & (I_p < -5.0) & stopped_t)
    is_chg_now = float(is_chg_t[-1])
    chg_frac = float(is_chg_t.mean())
    frac_zero_60 = float(stopped_t[recent_m].mean()) if recent_m.any() else 0.0
    frac_zero_300 = float(stopped_t.mean())
    moving_idx = np.where(~stopped_t)[0]
    if stopped_t[-1]:
        stop_streak = float(elapsed[-1] - (elapsed[moving_idx[-1]] if len(moving_idx) else elapsed[0])) / 300.0
    else:
        stop_streak = 0.0
    veh_state_code = float(cat_val[-1, 0]) if cat_vis[-1, 0] else -1.0

    I_rms_sq = _safe_mean(I_p ** 2, I_orig if I_orig.any() else I_vis, 0.0)
    soc_last = _last_visible(soc_p, soc_vis, 68.0)
    soc_first = float(soc_p[np.where(soc_vis)[0][0]]) if soc_vis.any() else soc_last
    tmax_last = _last_visible(tmax_p, tmax_vis, 26.0)
    tmin_last = _last_visible(tmin_p, tmin_vis, 24.0)

    X_tab = np.array([
        E_hist, E_rec60, E_early, E_last, E_med, E_q25, E_q75, E_iqr,
        E_rec60 - E_early, E_std, E_abs, P_pos_frac, P_neg_frac, P_obs_frac,
        _last_visible(V_p, V_vis, 373.3), _safe_mean(V_p, V_vis, 373.3),
        _last_visible(I_p, I_vis, 0.0), _safe_mean(I_p, I_vis, 0.0),
        _safe_mean(I_p, I_vis & recent_m, 0.0), _safe_std(I_p, I_vis, 0.0),
        math.asinh(I_rms_sq / 2500.0),
        soc_last, soc_last - soc_first,
        _last_visible(spd_p, spd_vis, 0.0), _safe_mean(spd_p, spd_vis, 0.0),
        _safe_mean(spd_p, spd_vis & recent_m, 0.0), _safe_std(spd_p, spd_vis, 0.0),
        frac_zero_60, frac_zero_300, stop_streak,
        tmax_last, tmin_last, tmax_last - tmin_last,
        _safe_mean(w_t, m_any_w, 0.0), _safe_mean(tau_t, m_any_tau, 0.0),
        _safe_mean(mpow_t, m_any_p, 0.0), motor_count,
        is_chg_now + 2.0 * chg_frac + 0.01 * max(veh_state_code, 0.0),
    ], dtype=np.float32)
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0)

    # Fixed 31-step multi-table sequence for external temporal Transformer (padded/trimmed to 31)
    seq = np.zeros((31, ENERGY_SEQ_DIM), dtype=np.float32)
    t_take = min(T, 31)
    sl = slice(T - t_take, T)
    dst = slice(31 - t_take, 31)
    seq[dst, 0] = np.where(V_vis[sl], (V_p[sl] - 373.3) / 43.2, 0.0)
    seq[dst, 1] = np.where(I_vis[sl], (I_p[sl] - 0.8) / 13.8, 0.0)
    seq[dst, 2] = np.where(P_vis[sl], np.arcsinh(E_step[sl] / 250.0), 0.0)
    seq[dst, 3] = np.where(soc_vis[sl], (soc_p[sl] - 68.0) / 35.0, 0.0)
    seq[dst, 4] = np.where(spd_vis[sl], spd_p[sl] / 32.0, 0.0)
    seq[dst, 5] = np.where(tmax_vis[sl], (tmax_p[sl] - 26.0) / 8.0, 0.0)
    seq[dst, 6] = np.where(tmin_vis[sl], (tmin_p[sl] - 24.0) / 8.0, 0.0)
    seq[dst, 7] = np.where(m_any_w[sl], (w_t[sl] - 115.0) / 2824.0, 0.0)
    seq[dst, 8] = np.where(m_any_tau[sl], tau_t[sl] / 10.0, 0.0)
    seq[dst, 9] = np.where(m_any_p[sl], np.arcsinh(mpow_t[sl] / 250.0), 0.0)
    seq[dst, 10] = is_chg_t[sl].astype(np.float32)
    seq[dst, 11] = P_vis[sl].astype(np.float32)
    seq[dst, 12] = spd_vis[sl].astype(np.float32)
    seq[dst, 13] = (elapsed[sl] / 300.0).astype(np.float32)
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)

    zero_preds = {
        "history_power_integral": float(E_hist),
        "recent60_power_integral": float(E_rec60),
        "last_power_integral": float(E_last),
    }
    return X_tab, seq, zero_preds, True


@torch.no_grad()
def extract_coral_frozen_representations(enc_coral, batch_inputs):


    dev = batch_inputs["x"].device
    T = batch_inputs["x"].shape[1]
    pos = torch.tensor([T - 1], device=dev)
    latent, decay_gating_state, history, state = enc_coral(batch_inputs, pos)

    B, _, E, C, _ = state.shape
    lat_dim = int(latent.shape[-1])
    probe_neu_dim = 2 * (48 + 32 + lat_dim)
    energy_neu_dim = (5 * 48 + 48 + 2 * 48) + 3 * lat_dim
    types = batch_inputs["entity_type"]       # [B, E]
    exists = batch_inputs["entity_exists"]    # [B, E]
    last_latent = latent[:, -1, :, :]         # [B, E, lat_dim]

    c_buf = enc_coral.additions.phys_center.to(dev)
    s_buf = enc_coral.additions.phys_scale.to(dev)
    v_c, v_s = c_buf[coral_net.PACK_VOLTAGE_ID], s_buf[coral_net.PACK_VOLTAGE_ID]
    i_c, i_s = c_buf[coral_net.PACK_CURRENT_ID], s_buf[coral_net.PACK_CURRENT_ID]

    probe_neural_list = []
    probe_aux_list = []
    energy_neural = torch.zeros((B, energy_neu_dim), device=dev, dtype=torch.float32)
    energy_extra = torch.zeros((B, ENERGY_CORAL_EXTRA_DIM), device=dev, dtype=torch.float32)
    energy_anchors_wh = torch.zeros((B, 6), device=dev, dtype=torch.float32)

    for bi in range(B):
        ex_b = exists[bi]
        ty_b = types[bi]


        p_idx = torch.where((ty_b == n.PROBE) & ex_b)[0]
        if p_idx.numel() > 0:
            e_p = torch.cat((
                state[bi, 0, p_idx, 0, :].float(),       # [P, 48]
                decay_gating_state[bi, 0, p_idx, 0, :].float(),   # [P, 32]
                last_latent[bi, p_idx, :].float(),       # [P, lat_dim]
            ), dim=-1)
            e_rel = e_p - e_p.mean(dim=0, keepdim=True)
            probe_neural_list.append(torch.cat((e_p, e_rel), dim=-1))

            b_anc = history.b_anchors[bi, 0, p_idx, 0, :].float()  # [P, 6]
            b_anc_rel = b_anc - b_anc.mean(dim=0, keepdim=True)
            b_reg = history.b_regime[bi, 0, p_idx, 0, :].float()   # [P, 12]
            probe_aux_list.append(torch.cat((b_anc_rel, b_reg), dim=-1))
        else:
            probe_neural_list.append(torch.zeros((0, probe_neu_dim), device=dev, dtype=torch.float32))
            probe_aux_list.append(torch.zeros((0, PROBE_CORAL_AUX_DIM), device=dev, dtype=torch.float32))


        pk_idx = torch.where((ty_b == n.PACK) & ex_b)[0]
        vh_idx = torch.where((ty_b == n.VEHICLE) & ex_b)[0]
        mt_idx = torch.where((ty_b == n.MOTOR) & ex_b)[0]

        if pk_idx.numel() > 0:
            pk = pk_idx[0]
            s_pack = state[bi, 0, pk, :5, :].float().reshape(-1)       # 240
            l_pack = last_latent[bi, pk, :].float()                    # lat_dim
            phys_I = history.phys_all[bi, 0, pk, 1, :].float()         # 28
            anc_V = history.b_anchors[bi, 0, pk, 0, :].float()         # 6 (normalized)
            anc_I = history.b_anchors[bi, 0, pk, 1, :].float()         # 6 (normalized)
            V_phys_anc = anc_V * v_s + v_c
            I_phys_anc = anc_I * i_s + i_c
            e_anc_wh = torch.nan_to_num((V_phys_anc * I_phys_anc) / 12.0, nan=0.0).clamp(-20000.0, 20000.0)
        else:
            s_pack = torch.zeros(240, device=dev)
            l_pack = torch.zeros(lat_dim, device=dev)
            phys_I = torch.zeros(coral_net.TOTAL_PHYS_DIM, device=dev)
            anc_V = torch.zeros(6, device=dev)
            anc_I = torch.zeros(6, device=dev)
            e_anc_wh = torch.zeros(6, device=dev)

        if vh_idx.numel() > 0:
            vh = vh_idx[0]
            s_veh = state[bi, 0, vh, 0, :].float()                     # 48
            l_veh = last_latent[bi, vh, :].float()                     # lat_dim
        else:
            s_veh = torch.zeros(48, device=dev)
            l_veh = torch.zeros(lat_dim, device=dev)

        if mt_idx.numel() > 0:
            s_mot = state[bi, 0, mt_idx, :2, :].float().mean(dim=0).reshape(-1)  # 96
            l_mot = last_latent[bi, mt_idx, :].float().mean(dim=0)               # lat_dim
        else:
            s_mot = torch.zeros(96, device=dev)
            l_mot = torch.zeros(lat_dim, device=dev)

        energy_neural[bi] = torch.cat((s_pack, s_veh, s_mot, l_pack, l_veh, l_mot), dim=0)
        energy_extra[bi] = torch.cat((phys_I, anc_V, anc_I, torch.asinh(e_anc_wh / 250.0)), dim=0)
        energy_anchors_wh[bi] = e_anc_wh

    return probe_neural_list, probe_aux_list, energy_neural, energy_extra, energy_anchors_wh


# 4. Lightweight Frozen-Probe Heads & External Neural Baselines


def _masked_center(raw: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    if valid_mask is None:
        return raw - raw.mean(dim=-1, keepdim=True)
    m = valid_mask.to(raw.dtype)
    mean = (raw * m).sum(dim=-1, keepdim=True) / m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.where(valid_mask, raw - mean, torch.zeros_like(raw))


class HeadD_Linear(nn.Module):


    def __init__(self, in_dim=PROBE_CORAL_LINEAR_DIM):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, x, valid_mask=None):
        raw = self.proj(x).squeeze(-1)
        return _masked_center(raw, valid_mask)


class HeadD_Probe(nn.Module):
    """Lightweight frozen-encoder zero-init bounded residual ranking head (~10K params, ~42 KB; 0 encoder updates)."""

    def __init__(self, neural_dim=PROBE_CORAL_LINEAR_DIM, aux_dim=PROBE_CORAL_AUX_DIM, hidden=32):
        super().__init__()
        self.norm_n = nn.LayerNorm(neural_dim)
        self.norm_a = nn.LayerNorm(aux_dim)
        self.net = nn.Sequential(
            nn.Linear(neural_dim + aux_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )
        # Learnable anchor skip initialized cleanly on hm_rel (b_anchors_rel[0]) + zero-init bounded neural residual
        self.anchor_w = nn.Linear(6, 1, bias=False)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.anchor_w.weight.zero_()
            self.anchor_w.weight[0, 0] = 2.0

    def forward(self, x_neural, x_aux, valid_mask=None):
        h = torch.cat((self.norm_n(x_neural), self.norm_a(x_aux)), dim=-1)
        base = self.anchor_w(x_aux[..., :6]).squeeze(-1)
        resid = torch.tanh(self.net(h).squeeze(-1))
        raw = base + resid
        return _masked_center(raw, valid_mask)


class HeadE_Probe(nn.Module):
    """Lightweight frozen-encoder zero-init 6-anchor mixture + bounded residual head for Task E (~22K params)."""

    def __init__(self, neural_dim=ENERGY_CORAL_LINEAR_DIM, extra_dim=ENERGY_CORAL_EXTRA_DIM, hidden=32):
        super().__init__()
        self.norm = nn.LayerNorm(neural_dim + extra_dim)
        self.fc1 = nn.Linear(neural_dim + extra_dim, hidden)
        self.drop = nn.Dropout(0.15)
        self.out = nn.Linear(hidden, 6 + 2)  # 6 anchor logits + shrinkage gate + bounded residual

        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor([3.0, -2.0, -0.5, 0.5, -2.0, -0.5, 0.0, 0.0], dtype=torch.float32))

    def forward(self, x_neural, x_extra, anchors_wh, energy_scale_wh: float):
        h = self.drop(F.gelu(self.fc1(self.norm(torch.cat((x_neural, x_extra), dim=-1)))))
        params = self.out(h)
        w = params[:, :6].softmax(dim=-1)
        y_anc = (w * anchors_wh).sum(dim=-1)
        shrink = 0.5 + 1.0 * torch.sigmoid(params[:, 6])  # in (0.5, 1.5), starts at 1.0
        delta = 0.5 * torch.tanh(params[:, 7]) * float(energy_scale_wh)
        return shrink * y_anc + delta


class ExternalProbeMLP(nn.Module):
    """From-scratch external per-probe MLP baseline for Task D."""

    def __init__(self, in_dim=PROBE_TABULAR_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, valid_mask=None):
        raw = self.net(x).squeeze(-1)
        return _masked_center(raw, valid_mask)


class ExternalProbeTransformer(nn.Module):
    """From-scratch permutation-equivariant entity-set Transformer ranker for Task D (Task C #1 arch)."""

    def __init__(self, in_dim=PROBE_TABULAR_DIM, width=64, heads=4, layers=2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=2 * width,
            dropout=0.10, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, 1)

    def forward(self, x, pad_mask=None):
        h = self.in_proj(x)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        raw = self.out(h).squeeze(-1)
        if pad_mask is not None:
            valid = (~pad_mask).float()
            mean = (raw * valid).sum(dim=-1, keepdim=True) / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return torch.where(~pad_mask, raw - mean, torch.zeros_like(raw))
        return raw - raw.mean(dim=-1, keepdim=True)


class ExternalEnergyMLP(nn.Module):
    """From-scratch external multi-table MLP regressor for Task E (Task B #1 arch)."""

    def __init__(self, in_dim=ENERGY_TABULAR_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ExternalEnergyTransformer(nn.Module):
    """From-scratch temporal Transformer regressor over 31-step multi-table series for Task E."""

    def __init__(self, in_dim=ENERGY_SEQ_DIM, width=64, heads=4, layers=2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 31, width) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=2 * width,
            dropout=0.10, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, seq):
        h = self.in_proj(seq) + self.pos_emb
        h = self.encoder(h)
        pooled = torch.cat((h[:, -1, :], h.mean(dim=1)), dim=-1)
        return self.head(pooled).squeeze(-1)


def pairwise_ranking_loss_batch(scores: torch.Tensor, rel: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Differentiable relevance-weighted pairwise logistic ranking loss over padded probe batches [B, P]."""
    diff = rel[:, :, None] - rel[:, None, :]              # [B, P, P]
    pair_mask = valid[:, :, None] & valid[:, None, :]
    w = diff.clamp_min(0.0) * pair_mask.to(scores.dtype)
    margin = scores[:, :, None] - scores[:, None, :]
    num = (w * F.softplus(-margin)).sum(dim=(1, 2))
    den = w.sum(dim=(1, 2))
    has_pairs = den > 1e-8
    if not has_pairs.any():
        return scores.sum() * 0.0
    loss_pair = (num[has_pairs] / den[has_pairs]).mean()
    reg = 1e-4 * (scores[valid].square().mean() if valid.any() else scores.sum() * 0.0)
    return loss_pair + reg


# 5. Deterministic Window Selection & Feature/Label Extraction (Source + Val)


def _stratified_window_order(rows, car, seed, tag):
    by_block = defaultdict(list)
    for row, info in rows:
        key = hashlib.sha256(f"{sampling.TRANSFER}{tag}:{seed}:{car}:{row['window_id']}".encode("utf-8")).hexdigest()
        by_block[int(row["time_block"])].append((key, row, info))
    for blk in by_block:
        by_block[blk].sort(key=lambda item: item[0])
    blocks = sorted(by_block)
    pos = {blk: 0 for blk in blocks}
    ordered = []
    while True:
        progressed = False
        for blk in blocks:
            if pos[blk] < len(by_block[blk]):
                _, row, info = by_block[blk][pos[blk]]
                pos[blk] += 1
                ordered.append((row, info))
                progressed = True
        if not progressed:
            break
    return ordered


def _scan_role_records(ctx, db, cars, enc_coral, *, max_per_task: int, selection_seed: int, role_tag: str, batch_size: int):


    selected_windows = []  # list of dicts containing raw inputs + task D/E labels + baseline features
    car_stats = []

    for ci, car in enumerate(sorted(cars)):
        rows = list(d.window_rows(db, car))
        if not rows:
            car_stats.append(dict(vehicle_id=car, role=role_tag, scanned=0, d_wins=0, e_wins=0))
            continue

        ordered = _stratified_window_order(rows, car, selection_seed, role_tag)
        d_count, e_count, scanned = 0, 0, 0

        first_ep, _ = ctx.archives.bounded(ordered[0][0], ordered[0][1])
        car_has_probes = int(first_ep["probe_values"].shape[1]) >= 4 if first_ep["probe_values"].ndim == 2 else False
        d_target = max_per_task if (max_per_task > 0 and car_has_probes) else (10**9 if car_has_probes else 0)
        e_target = max_per_task if max_per_task > 0 else 10**9

        for row, info in ordered:
            if d_count >= d_target and e_count >= e_target:
                break
            scanned += 1
            ep, local = ctx.archives.bounded(row, info)
            start, end = int(local["input_index_start"]), int(local["input_index_end"])
            cutoff = int(local["input_end_ns"])
            require(int(ep["grid_time_ns"][end]) == cutoff, f"Cutoff mismatch for {car}/{row['window_id']}")

            need_d = d_count < d_target
            need_e = e_count < e_target
            d_lab = probe_hotspot_target(ep, cutoff, 300, int(ctx.settings["future_tolerance_seconds"])) if need_d else {"eligible": False}
            e_lab = energy_integral_target(ep, cutoff, 300, int(ctx.settings["future_tolerance_seconds"])) if need_e else {"eligible": False}

            if not d_lab["eligible"] and not e_lab["eligible"]:
                continue

            allowed, _ = f.make_input(ep, start, end, ctx.scaler, scenario="none")
            d_tab, d_zero, d_ok = (extract_task_d_features(allowed, ctx.scaler) if d_lab["eligible"] else (None, None, False))
            e_tab, e_seq, e_zero, e_ok = (extract_task_e_features(allowed, ctx.scaler) if e_lab["eligible"] else (None, None, None, False))
            if not d_ok and not e_ok:
                continue

            tensors, _, _ = n.encode_inputs(allowed, "all")
            rec = dict(
                vehicle_id=car,
                window_id=row["window_id"],
                episode_id=row["episode_id"],
                time_block=int(row["time_block"]),
                cutoff_ns=cutoff,
                inputs=tensors,
                has_d=bool(d_ok),
                has_e=bool(e_ok),
                d_lab=d_lab if d_ok else None,
                d_tab=d_tab if d_ok else None,
                d_zero=d_zero if d_ok else None,
                e_lab=e_lab if e_ok else None,
                e_tab=e_tab if e_ok else None,
                e_seq=e_seq if e_ok else None,
                e_zero=e_zero if e_ok else None,
            )
            selected_windows.append(rec)
            if d_ok:
                d_count += 1
            if e_ok:
                e_count += 1

        car_stats.append(dict(vehicle_id=car, role=role_tag, scanned=scanned, d_wins=d_count, e_wins=e_count))
        if (ci + 1) % 50 == 0 or (ci + 1) == len(cars):
            print(f"[NEW_TASKS:{role_tag}] Scanned {ci+1}/{len(cars)} cars | windows={len(selected_windows)} "
                  f"(D={sum(r['has_d'] for r in selected_windows)}, E={sum(r['has_e'] for r in selected_windows)})", flush=True)


    order = sorted(range(len(selected_windows)), key=lambda idx: int(selected_windows[idx]["inputs"]["entity_exists"].shape[0]))
    dev = next(enc_coral.parameters()).device
    d_records = []
    e_records = []

    for start_i in range(0, len(order), batch_size):
        chunk_idx = order[start_i:start_i + batch_size]
        batch_examples = [{"inputs": selected_windows[idx]["inputs"]} for idx in chunk_idx]
        coll = abc.train_support_encoder.collate_inputs(batch_examples)
        coll_dev = n.to_device(coll, dev)
        p_neural_list, p_aux_list, e_neural, e_extra, e_anc_wh = extract_coral_frozen_representations(enc_coral, coll_dev)
        e_neural_np = e_neural.cpu().numpy()
        e_extra_np = e_extra.cpu().numpy()
        e_anc_np = e_anc_wh.cpu().numpy()

        for local_i, orig_i in enumerate(chunk_idx):
            rec = selected_windows[orig_i]
            if rec["has_d"]:
                pn = p_neural_list[local_i].cpu().numpy()
                pa = p_aux_list[local_i].cpu().numpy()
                n_p = int(rec["d_tab"].shape[0])
                require(pn.shape[0] == n_p, f"Probe count mismatch: encoder={pn.shape[0]} vs tab={n_p}")
                d_records.append(dict(
                    vehicle_id=rec["vehicle_id"],
                    window_id=rec["window_id"],
                    time_block=rec["time_block"],
                    coral_neural=pn.astype(np.float32),
                    coral_aux=pa.astype(np.float32),
                    tab=rec["d_tab"].astype(np.float32),
                    zero=rec["d_zero"],
                    relevance=rec["d_lab"]["relevance"],
                    eligible_probes=rec["d_lab"]["eligible_probes"],
                    relevant_set=rec["d_lab"]["relevant_set"],
                    k=int(rec["d_lab"]["k"]),
                ))
            if rec["has_e"]:
                e_records.append(dict(
                    vehicle_id=rec["vehicle_id"],
                    window_id=rec["window_id"],
                    time_block=rec["time_block"],
                    coral_neural=e_neural_np[local_i].astype(np.float32),
                    coral_extra=e_extra_np[local_i].astype(np.float32),
                    coral_anchors_wh=e_anc_np[local_i].astype(np.float32),
                    tab=rec["e_tab"].astype(np.float32),
                    seq=rec["e_seq"].astype(np.float32),
                    zero=rec["e_zero"],
                    energy_wh=float(rec["e_lab"]["energy_wh"]),
                ))
            # Free raw input tensors immediately to keep peak RAM tiny
            rec["inputs"] = None

    return d_records, e_records, car_stats


# 6. Training & Evaluation: Task D (Thermal-Hotspot Probe Ranking)


def _collate_probe_batch(records, indices, mode, tab_mean=None, tab_std=None, neural_mean=None, neural_std=None):
    max_p = max(int(records[i]["tab"].shape[0]) for i in indices)
    B = len(indices)
    rel = np.zeros((B, max_p), dtype=np.float32)
    valid = np.zeros((B, max_p), dtype=bool)

    if mode == "coral_linear":
        n_dim = int(records[indices[0]]["coral_neural"].shape[-1])
        x_n = np.zeros((B, max_p, n_dim), dtype=np.float32)
        for bi, idx in enumerate(indices):
            rec = records[idx]
            P = rec["tab"].shape[0]
            xn = rec["coral_neural"]
            if neural_mean is not None:
                xn = (xn - neural_mean) / neural_std
            x_n[bi, :P] = xn
            rel[bi, :P] = rec["relevance"]
            valid[bi, :P] = rec["eligible_probes"]
        return torch.from_numpy(x_n), None, torch.from_numpy(rel), torch.from_numpy(valid)

    if mode == "coral_probe":
        n_dim = int(records[indices[0]]["coral_neural"].shape[-1])
        x_n = np.zeros((B, max_p, n_dim), dtype=np.float32)
        x_a = np.zeros((B, max_p, PROBE_CORAL_AUX_DIM), dtype=np.float32)
        for bi, idx in enumerate(indices):
            rec = records[idx]
            P = rec["tab"].shape[0]
            xn = rec["coral_neural"]
            if neural_mean is not None:
                xn = (xn - neural_mean) / neural_std
            x_n[bi, :P] = xn
            x_a[bi, :P] = rec["coral_aux"]
            rel[bi, :P] = rec["relevance"]
            valid[bi, :P] = rec["eligible_probes"]
        return torch.from_numpy(x_n), torch.from_numpy(x_a), torch.from_numpy(rel), torch.from_numpy(valid)

    # External tabular neural (MLP / Transformer)
    x_t = np.zeros((B, max_p, PROBE_TABULAR_DIM), dtype=np.float32)
    for bi, idx in enumerate(indices):
        rec = records[idx]
        P = rec["tab"].shape[0]
        xt = rec["tab"]
        if tab_mean is not None:
            xt = (xt - tab_mean) / tab_std
        x_t[bi, :P] = xt
        rel[bi, :P] = rec["relevance"]
        valid[bi, :P] = rec["eligible_probes"]
    return torch.from_numpy(x_t), None, torch.from_numpy(rel), torch.from_numpy(valid)


def _train_neural_ranker(model, records, mode, *, epochs, batch_size, lr, seed, device,
                         weight_decay=1e-4, tab_mean=None, tab_std=None, neural_mean=None, neural_std=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    n_rec = len(records)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_rec)
        for start in range(0, n_rec, batch_size):
            batch_ids = perm[start:start + batch_size].tolist()
            series, x2, rel, valid = _collate_probe_batch(
                records, batch_ids, mode,
                tab_mean=tab_mean, tab_std=tab_std, neural_mean=neural_mean, neural_std=neural_std,
            )
            series, rel, valid = series.to(device), rel.to(device), valid.to(device)
            opt.zero_grad(set_to_none=True)
            if mode == "coral_probe":
                scores = model(series, x2.to(device), valid_mask=valid)
            elif mode == "transformer":
                scores = model(series, pad_mask=~valid)
            else:
                scores = model(series, valid_mask=valid)
            loss = pairwise_ranking_loss_batch(scores, rel, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def _predict_neural_ranker(model, records, mode, *, batch_size, device,
                           tab_mean=None, tab_std=None, neural_mean=None, neural_std=None):
    preds = []
    model.eval()
    for start in range(0, len(records), batch_size):
        ids = list(range(start, min(start + batch_size, len(records))))
        series, x2, _, valid = _collate_probe_batch(
            records, ids, mode,
            tab_mean=tab_mean, tab_std=tab_std, neural_mean=neural_mean, neural_std=neural_std,
        )
        series, valid = series.to(device), valid.to(device)
        if mode == "coral_probe":
            sc = model(series, x2.to(device), valid_mask=valid).cpu().numpy()
        elif mode == "transformer":
            sc = model(series, pad_mask=~valid).cpu().numpy()
        else:
            sc = model(series, valid_mask=valid).cpu().numpy()
        for bi, idx in enumerate(ids):
            P = records[idx]["tab"].shape[0]
            preds.append(sc[bi, :P].astype(np.float64))
    return preds


def _flatten_probe_records(records):
    xs, ys, groups = [], [], []
    for rec in records:
        el = rec["eligible_probes"]
        xs.append(rec["tab"][el])
        ys.append(rec["relevance"][el])
        groups.append(int(el.sum()))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.asarray(groups, dtype=np.int64)


def run_task_d(src_d, val_d, *, epochs, batch_size, seed, threads, device):
    """Fit all Task D models strictly on source and score on validation (scale 3 = scale 4)."""
    require(len(src_d) > 0 and len(val_d) > 0, "Empty Task D records")
    # Source-only feature standardizers (zero validation leakage)
    all_src_tab = np.concatenate([rec["tab"] for rec in src_d], axis=0)
    tab_mean = all_src_tab.mean(axis=0).astype(np.float32)
    tab_std = np.maximum(all_src_tab.std(axis=0), 1e-4).astype(np.float32)
    all_src_neu = np.concatenate([rec["coral_neural"] for rec in src_d], axis=0)
    neu_mean = all_src_neu.mean(axis=0).astype(np.float32)
    neu_std = np.maximum(all_src_neu.std(axis=0), 1e-4).astype(np.float32)

    models = {}
    val_preds = {}
    meta = {}

    # 1. Zero-parameter physical baselines
    for name in TASK_D_ZERO_PARAM:
        val_preds[name] = [rec["zero"][name] for rec in val_d]
        meta[name] = dict(family="zero_param", params=0, disk_bytes=0, fit_s=0.0)


    d_neu_dim = int(src_d[0]["coral_neural"].shape[-1])
    t0 = time.perf_counter()
    m_lin = _train_neural_ranker(
        HeadD_Linear(in_dim=d_neu_dim), src_d, "coral_linear", epochs=epochs, batch_size=batch_size, lr=3e-3,
        seed=seed, device=device, neural_mean=neu_mean, neural_std=neu_std,
    )
    fit_s = time.perf_counter() - t0
    val_preds["CORAL_Linear"] = _predict_neural_ranker(
        m_lin, val_d, "coral_linear", batch_size=batch_size, device=device, neural_mean=neu_mean, neural_std=neu_std,
    )
    models["CORAL_Linear"] = (m_lin, neu_mean, neu_std)
    meta["CORAL_Linear"] = dict(
        family="coral_frozen_probe", params=module_param_count(m_lin),
        disk_bytes=serialized_torch_bytes(m_lin.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskD] CORAL_Linear fit={fit_s:.1f}s params={meta['CORAL_Linear']['params']}", flush=True)


    t0 = time.perf_counter()
    m_prb = _train_neural_ranker(
        HeadD_Probe(neural_dim=d_neu_dim), src_d, "coral_probe", epochs=epochs, batch_size=batch_size, lr=2e-3,
        weight_decay=3e-3, seed=seed, device=device, neural_mean=neu_mean, neural_std=neu_std,
    )
    fit_s = time.perf_counter() - t0
    val_preds["CORAL_Probe"] = _predict_neural_ranker(
        m_prb, val_d, "coral_probe", batch_size=batch_size, device=device, neural_mean=neu_mean, neural_std=neu_std,
    )
    models["CORAL_Probe"] = (m_prb, neu_mean, neu_std)
    meta["CORAL_Probe"] = dict(
        family="coral_frozen_probe", params=module_param_count(m_prb),
        disk_bytes=serialized_torch_bytes(m_prb.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskD] CORAL_Probe fit={fit_s:.1f}s params={meta['CORAL_Probe']['params']}", flush=True)

    # 4. External Neural Baselines: MLP & Entity-Set Transformer (from scratch on source)
    t0 = time.perf_counter()
    m_mlp = _train_neural_ranker(
        ExternalProbeMLP(), src_d, "mlp", epochs=epochs, batch_size=batch_size, lr=2e-3,
        seed=seed, device=device, tab_mean=tab_mean, tab_std=tab_std,
    )
    fit_s = time.perf_counter() - t0
    val_preds["mlp"] = _predict_neural_ranker(
        m_mlp, val_d, "mlp", batch_size=batch_size, device=device, tab_mean=tab_mean, tab_std=tab_std,
    )
    models["mlp"] = (m_mlp, tab_mean, tab_std)
    meta["mlp"] = dict(
        family="external_neural", params=module_param_count(m_mlp),
        disk_bytes=serialized_torch_bytes(m_mlp.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskD] external/mlp fit={fit_s:.1f}s params={meta['mlp']['params']}", flush=True)

    t0 = time.perf_counter()
    m_tr = _train_neural_ranker(
        ExternalProbeTransformer(), src_d, "transformer", epochs=epochs, batch_size=batch_size, lr=1e-3,
        seed=seed, device=device, tab_mean=tab_mean, tab_std=tab_std,
    )
    fit_s = time.perf_counter() - t0
    val_preds["transformer"] = _predict_neural_ranker(
        m_tr, val_d, "transformer", batch_size=batch_size, device=device, tab_mean=tab_mean, tab_std=tab_std,
    )
    models["transformer"] = (m_tr, tab_mean, tab_std)
    meta["transformer"] = dict(
        family="external_neural", params=module_param_count(m_tr),
        disk_bytes=serialized_torch_bytes(m_tr.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskD] external/transformer fit={fit_s:.1f}s params={meta['transformer']['params']}", flush=True)

    # 5. External Tree Baselines: LightGBM, XGBoost, RandomForest
    x_src, y_src, g_src = _flatten_probe_records(src_d)
    x_val_list = [rec["tab"] for rec in val_d]
    x_val_all = np.concatenate(x_val_list, axis=0)
    val_lens = [int(a.shape[0]) for a in x_val_list]
    val_splits = np.cumsum(val_lens)[:-1]

    with threadpool_limits(limits=threads):
        if lgb is not None:
            t0 = time.perf_counter()
            grades = np.clip(np.round(y_src * 30.0), 0, 30).astype(np.int32)
            label_gain = [i / 30.0 for i in range(31)]
            m_lgb = lgb.LGBMRanker(
                objective="lambdarank", label_gain=label_gain, lambdarank_truncation_level=10,
                n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                random_state=seed, n_jobs=threads, deterministic=True, force_col_wise=True, verbosity=-1,
            )
            m_lgb.fit(x_src, grades, group=g_src)
            fit_s = time.perf_counter() - t0
            p_all = m_lgb.predict(x_val_all).astype(np.float64)
            val_preds["lightgbm"] = [arr for arr in np.split(p_all, val_splits)]
            models["lightgbm"] = m_lgb
            meta["lightgbm"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_lgb), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskD] external/lightgbm fit={fit_s:.1f}s disk={meta['lightgbm']['disk_bytes']/KIB:.1f}KB", flush=True)

        if xgb is not None:
            t0 = time.perf_counter()
            m_xgb = xgb.XGBRanker(
                objective="rank:ndcg", ndcg_exp_gain=False,
                lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=20,
                n_estimators=200, learning_rate=0.05, max_depth=6, tree_method="hist",
                n_jobs=threads, random_state=seed,
            )
            m_xgb.fit(x_src, y_src, group=g_src, verbose=False)
            fit_s = time.perf_counter() - t0
            p_all = m_xgb.predict(x_val_all).astype(np.float64)
            val_preds["xgboost"] = [arr for arr in np.split(p_all, val_splits)]
            models["xgboost"] = m_xgb
            meta["xgboost"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_xgb), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskD] external/xgboost fit={fit_s:.1f}s disk={meta['xgboost']['disk_bytes']/KIB:.1f}KB", flush=True)

        if RandomForestRegressor is not None:
            t0 = time.perf_counter()
            m_rf = RandomForestRegressor(
                n_estimators=100, max_depth=16, max_leaf_nodes=1024, min_samples_leaf=5,
                max_features=0.5, max_samples=min(65536, len(y_src)), n_jobs=threads, random_state=seed,
            )
            m_rf.fit(x_src, y_src)
            fit_s = time.perf_counter() - t0
            p_all = m_rf.predict(x_val_all).astype(np.float64)
            val_preds["random_forest"] = [arr for arr in np.split(p_all, val_splits)]
            models["random_forest"] = m_rf
            meta["random_forest"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_rf), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskD] external/random_forest fit={fit_s:.1f}s disk={meta['random_forest']['disk_bytes']/MIB:.2f}MB", flush=True)

    return val_preds, models, meta


# 7. Training & Evaluation: Task E (Future 5-min Net Energy Integral, Wh)


def _fit_closed_form_ridge(X, y, alpha=10.0):
    """Exact closed-form Ridge regression (works even without scikit-learn for local CPU tests)."""
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    xm = X64.mean(axis=0)
    ym = float(y64.mean())
    Xc = X64 - xm
    yc = y64 - ym
    d_in = Xc.shape[1]
    A = Xc.T @ Xc + float(alpha) * np.eye(d_in, dtype=np.float64)
    w = np.linalg.solve(A, Xc.T @ yc)
    bias = ym - float(xm @ w)
    return w.astype(np.float32), float(bias)


def _fit_closed_form_ridge_cv(X, y, vehicle_ids, alphas=(10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0)):
    """Source-only vehicle-grouped K-fold CV to choose Ridge alpha by out-of-fold MAE (zero val leakage)."""
    cars = sorted(set(vehicle_ids))
    if len(cars) < 2:
        w, bias = _fit_closed_form_ridge(X, y, alpha=float(alphas[len(alphas) // 2]))
        return w, bias, float(alphas[len(alphas) // 2])
    n_folds = min(5, len(cars))
    car_fold = {c: i % n_folds for i, c in enumerate(cars)}
    fold_arr = np.array([car_fold[v] for v in vehicle_ids], dtype=np.int32)
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    d_in = X64.shape[1]
    eye = np.eye(d_in, dtype=np.float64)
    # Precompute per-fold centered Gram & RHS so all alphas evaluate in milliseconds
    fold_cache = []
    for k in range(n_folds):
        tr = fold_arr != k
        va = ~tr
        if not np.any(tr) or not np.any(va):
            continue
        xm = X64[tr].mean(axis=0)
        ym = float(y64[tr].mean())
        Xc = X64[tr] - xm
        yc = y64[tr] - ym
        fold_cache.append((Xc.T @ Xc, Xc.T @ yc, xm, ym, X64[va], y64[va]))
    best_alpha, best_mae = float(alphas[0]), float("inf")
    for alpha in alphas:
        errs = []
        for xtx, xty, xm, ym, Xv, yv in fold_cache:
            w_k = np.linalg.solve(xtx + float(alpha) * eye, xty)
            pred_k = (Xv - xm) @ w_k + ym
            errs.append(np.abs(pred_k - yv))
        mae = float(np.mean(np.concatenate(errs))) if errs else float("inf")
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(alpha)
    w, bias = _fit_closed_form_ridge(X, y, alpha=best_alpha)
    return w, bias, best_alpha


def _train_neural_energy(model, x_tensors, y_wh, energy_scale_wh, *, epochs, batch_size, lr, seed, device, kind,
                         weight_decay=1e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    n_rec = len(y_wh)
    y_t = torch.from_numpy(y_wh.astype(np.float32))
    scale = max(float(energy_scale_wh), 1.0)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_rec)
        for start in range(0, n_rec, batch_size):
            idx = perm[start:start + batch_size]
            yb = y_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            if kind == "coral_probe":
                xn = x_tensors[0][idx].to(device)
                xe = x_tensors[1][idx].to(device)
                ea = x_tensors[2][idx].to(device)
                pred = model(xn, xe, ea, scale)
            else:
                xb = x_tensors[0][idx].to(device)
                pred = model(xb) * scale
            loss = F.l1_loss(pred / scale, yb / scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def _predict_neural_energy(model, x_tensors, energy_scale_wh, *, batch_size, device, kind):
    model.eval()
    n_rec = len(x_tensors[0])
    scale = max(float(energy_scale_wh), 1.0)
    out = np.zeros(n_rec, dtype=np.float64)
    for start in range(0, n_rec, batch_size):
        end = min(start + batch_size, n_rec)
        if kind == "coral_probe":
            pred = model(
                x_tensors[0][start:end].to(device),
                x_tensors[1][start:end].to(device),
                x_tensors[2][start:end].to(device),
                scale,
            )
        else:
            pred = model(x_tensors[0][start:end].to(device)) * scale
        out[start:end] = pred.cpu().numpy()
    return out


def run_task_e(src_e, val_e, *, epochs, batch_size, seed, threads, device):
    """Fit all Task E models strictly on source and score on validation (scale 3 = scale 4)."""
    require(len(src_e) > 0 and len(val_e) > 0, "Empty Task E records")
    y_src = np.array([rec["energy_wh"] for rec in src_e], dtype=np.float64)
    q25, q50, q75 = np.percentile(y_src, [25.0, 50.0, 75.0])
    energy_iqr_wh = float(q75 - q25)
    if energy_iqr_wh < 1e-3:
        energy_iqr_wh = float(max(np.std(y_src), 1.0))

    # Build source & validation matrices
    src_neu = np.stack([rec["coral_neural"] for rec in src_e], axis=0)
    val_neu = np.stack([rec["coral_neural"] for rec in val_e], axis=0)
    neu_mean = src_neu.mean(axis=0).astype(np.float32)
    neu_std = np.maximum(src_neu.std(axis=0), 1e-4).astype(np.float32)
    src_neu_s = (src_neu - neu_mean) / neu_std
    val_neu_s = (val_neu - neu_mean) / neu_std

    src_ext = np.stack([rec["coral_extra"] for rec in src_e], axis=0)
    val_ext = np.stack([rec["coral_extra"] for rec in val_e], axis=0)
    ext_mean = src_ext.mean(axis=0).astype(np.float32)
    ext_std = np.maximum(src_ext.std(axis=0), 1e-4).astype(np.float32)
    src_ext_s = (src_ext - ext_mean) / ext_std
    val_ext_s = (val_ext - ext_mean) / ext_std

    src_anc = np.stack([rec["coral_anchors_wh"] for rec in src_e], axis=0)
    val_anc = np.stack([rec["coral_anchors_wh"] for rec in val_e], axis=0)

    src_tab = np.stack([rec["tab"] for rec in src_e], axis=0)
    val_tab = np.stack([rec["tab"] for rec in val_e], axis=0)
    tab_mean = src_tab.mean(axis=0).astype(np.float32)
    tab_std = np.maximum(src_tab.std(axis=0), 1e-4).astype(np.float32)
    src_tab_s = (src_tab - tab_mean) / tab_std
    val_tab_s = (val_tab - tab_mean) / tab_std

    src_seq = np.stack([rec["seq"] for rec in src_e], axis=0)
    val_seq = np.stack([rec["seq"] for rec in val_e], axis=0)

    models = {}
    val_preds = {}
    meta = {}

    # 1. Zero-parameter physical baselines
    for name in TASK_E_ZERO_PARAM:
        val_preds[name] = np.array([rec["zero"][name] for rec in val_e], dtype=np.float64)
        meta[name] = dict(family="zero_param", params=0, disk_bytes=0, fit_s=0.0)


    src_cars_e = [rec["vehicle_id"] for rec in src_e]
    t0 = time.perf_counter()
    w_fl, b_fl, alpha_fl = _fit_closed_form_ridge_cv(
        src_neu_s, y_src, src_cars_e, alphas=(10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0),
    )
    fit_s = time.perf_counter() - t0
    val_preds["CORAL_Linear"] = (val_neu_s @ w_fl + b_fl).astype(np.float64)
    models["CORAL_Linear"] = (w_fl, b_fl, neu_mean, neu_std)
    meta["CORAL_Linear"] = dict(
        family="coral_frozen_probe", params=int(len(w_fl) + 1),
        disk_bytes=serialized_torch_bytes({"w": torch.from_numpy(w_fl), "b": torch.tensor(b_fl)}), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskE] CORAL_Linear fit={fit_s:.2f}s params={meta['CORAL_Linear']['params']} alpha={alpha_fl:g}", flush=True)


    e_neu_dim = int(src_neu_s.shape[-1])
    t0 = time.perf_counter()
    m_prb = _train_neural_energy(
        HeadE_Probe(neural_dim=e_neu_dim),
        (torch.from_numpy(src_neu_s), torch.from_numpy(src_ext_s), torch.from_numpy(src_anc)),
        y_src, energy_iqr_wh, epochs=epochs, batch_size=batch_size, lr=1e-3,
        weight_decay=1e-2, seed=seed, device=device, kind="coral_probe",
    )
    fit_s = time.perf_counter() - t0
    val_preds["CORAL_Probe"] = _predict_neural_energy(
        m_prb,
        (torch.from_numpy(val_neu_s), torch.from_numpy(val_ext_s), torch.from_numpy(val_anc)),
        energy_iqr_wh, batch_size=batch_size, device=device, kind="coral_probe",
    )
    models["CORAL_Probe"] = (m_prb, neu_mean, neu_std, ext_mean, ext_std, energy_iqr_wh)
    meta["CORAL_Probe"] = dict(
        family="coral_frozen_probe", params=module_param_count(m_prb),
        disk_bytes=serialized_torch_bytes(m_prb.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskE] CORAL_Probe fit={fit_s:.1f}s params={meta['CORAL_Probe']['params']}", flush=True)

    # 4. External Linear Baseline: Ridge on raw 38-d causal features (matched source-only vehicle CV alpha)
    t0 = time.perf_counter()
    w_rg, b_rg, alpha_rg = _fit_closed_form_ridge_cv(
        src_tab_s, y_src, src_cars_e, alphas=(0.1, 1.0, 10.0, 50.0, 200.0, 1000.0),
    )
    fit_s = time.perf_counter() - t0
    val_preds["ridge"] = (val_tab_s @ w_rg + b_rg).astype(np.float64)
    models["ridge"] = (w_rg, b_rg, tab_mean, tab_std)
    meta["ridge"] = dict(
        family="external_linear", params=int(len(w_rg) + 1),
        disk_bytes=serialized_torch_bytes({"w": torch.from_numpy(w_rg), "b": torch.tensor(b_rg)}), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskE] external/ridge fit={fit_s:.2f}s params={meta['ridge']['params']} alpha={alpha_rg:g}", flush=True)

    # 5. External Neural Baselines: MLP & Temporal Transformer
    t0 = time.perf_counter()
    m_mlp = _train_neural_energy(
        ExternalEnergyMLP(), (torch.from_numpy(src_tab_s),),
        y_src, energy_iqr_wh, epochs=epochs, batch_size=batch_size, lr=2e-3,
        seed=seed, device=device, kind="mlp",
    )
    fit_s = time.perf_counter() - t0
    val_preds["mlp"] = _predict_neural_energy(
        m_mlp, (torch.from_numpy(val_tab_s),), energy_iqr_wh, batch_size=batch_size, device=device, kind="mlp",
    )
    models["mlp"] = (m_mlp, tab_mean, tab_std, energy_iqr_wh)
    meta["mlp"] = dict(
        family="external_neural", params=module_param_count(m_mlp),
        disk_bytes=serialized_torch_bytes(m_mlp.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskE] external/mlp fit={fit_s:.1f}s params={meta['mlp']['params']}", flush=True)

    t0 = time.perf_counter()
    m_tr = _train_neural_energy(
        ExternalEnergyTransformer(), (torch.from_numpy(src_seq),),
        y_src, energy_iqr_wh, epochs=epochs, batch_size=batch_size, lr=1e-3,
        seed=seed, device=device, kind="transformer",
    )
    fit_s = time.perf_counter() - t0
    val_preds["transformer"] = _predict_neural_energy(
        m_tr, (torch.from_numpy(val_seq),), energy_iqr_wh, batch_size=batch_size, device=device, kind="transformer",
    )
    models["transformer"] = (m_tr, energy_iqr_wh)
    meta["transformer"] = dict(
        family="external_neural", params=module_param_count(m_tr),
        disk_bytes=serialized_torch_bytes(m_tr.state_dict()), fit_s=fit_s,
    )
    print(f"[NEW_TASKS:TaskE] external/transformer fit={fit_s:.1f}s params={meta['transformer']['params']}", flush=True)

    # 6. External Tree Baselines: XGBoost (L1), LightGBM (L1), RandomForest
    with threadpool_limits(limits=threads):
        if xgb is not None:
            t0 = time.perf_counter()
            m_xgb = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=200, learning_rate=0.05,
                max_depth=6, tree_method="hist", n_jobs=threads, random_state=seed,
            )
            m_xgb.fit(src_tab, y_src, verbose=False)
            fit_s = time.perf_counter() - t0
            val_preds["xgboost"] = m_xgb.predict(val_tab).astype(np.float64)
            models["xgboost"] = m_xgb
            meta["xgboost"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_xgb), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskE] external/xgboost fit={fit_s:.1f}s disk={meta['xgboost']['disk_bytes']/KIB:.1f}KB", flush=True)

        if lgb is not None:
            t0 = time.perf_counter()
            m_lgb = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=200, learning_rate=0.05, num_leaves=31,
                min_child_samples=20, random_state=seed, n_jobs=threads, deterministic=True,
                force_col_wise=True, verbosity=-1,
            )
            m_lgb.fit(src_tab, y_src)
            fit_s = time.perf_counter() - t0
            val_preds["lightgbm"] = m_lgb.predict(val_tab).astype(np.float64)
            models["lightgbm"] = m_lgb
            meta["lightgbm"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_lgb), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskE] external/lightgbm fit={fit_s:.1f}s disk={meta['lightgbm']['disk_bytes']/KIB:.1f}KB", flush=True)

        if RandomForestRegressor is not None:
            t0 = time.perf_counter()
            m_rf = RandomForestRegressor(
                n_estimators=100, max_depth=16, max_leaf_nodes=1024, min_samples_leaf=5,
                max_features=0.5, max_samples=min(65536, len(y_src)), n_jobs=threads, random_state=seed,
            )
            m_rf.fit(src_tab, y_src)
            fit_s = time.perf_counter() - t0
            val_preds["random_forest"] = m_rf.predict(val_tab).astype(np.float64)
            models["random_forest"] = m_rf
            meta["random_forest"] = dict(
                family="external_tree", params=0,
                disk_bytes=serialized_sklearn_bytes(m_rf), fit_s=fit_s,
            )
            print(f"[NEW_TASKS:TaskE] external/random_forest fit={fit_s:.1f}s disk={meta['random_forest']['disk_bytes']/MIB:.2f}MB", flush=True)

    scale_info = dict(energy_median_wh=float(q50), energy_iqr_wh=float(energy_iqr_wh), source_windows=int(len(src_e)))
    return val_preds, models, meta, scale_info


# 8. Four-scale Evaluation, Paired Vehicle Bootstrap (20,000 reps) & Holm Tests


def _exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n_tot = wins + losses
    if n_tot <= 0:
        return 1.0
    k = min(wins, losses)
    # Exact binomial tail probability using log-gamma (handles any n cleanly)
    log2_n = n_tot * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n_tot + 1) - math.lgamma(i + 1) - math.lgamma(n_tot - i + 1)
        tail += math.exp(log_c - log2_n)
    return float(min(1.0, 2.0 * tail))


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_bootstrap_inference(v_left: dict, v_right: dict, *, higher_better: bool, reps: int = 20000, seed: int = 17):
    """Paired vehicle-level bootstrap CI + exact sign test (positive benefit = left better)."""
    cars = sorted(set(v_left) & set(v_right))
    n_cars = len(cars)
    if n_cars == 0:
        return dict(n=0, left=float("nan"), right=float("nan"), benefit=float("nan"),
                    ci95_lo=float("nan"), ci95_hi=float("nan"), wins=0, losses=0, ties=0, p_sign=1.0)
    a = np.array([v_left[c] for c in cars], dtype=np.float64)
    b_arr = np.array([v_right[c] for c in cars], dtype=np.float64)
    diff = (a - b_arr) if higher_better else (b_arr - a)
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = n_cars - wins - losses
    rng = np.random.default_rng(seed)
    # Chunked bootstrap to stay tiny in RAM even at 20,000 reps
    means = np.empty(reps, dtype=np.float64)
    chunk = 2000
    for start in range(0, reps, chunk):
        sz = min(chunk, reps - start)
        idx = rng.integers(0, n_cars, size=(sz, n_cars))
        means[start:start + sz] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(
        n=n_cars, left=float(a.mean()), right=float(b_arr.mean()),
        benefit=float(diff.mean()), ci95_lo=float(lo), ci95_hi=float(hi),
        wins=wins, losses=losses, ties=ties, p_sign=_exact_two_sided_sign_p(wins, losses),
    )


def score_task_d_validation(val_d, val_preds, *, min_val_windows: int, min_val_blocks: int, total_val_cars: int):
    """Score all Task D models on strictly common-paired validation vehicles."""
    methods = sorted(val_preds.keys())
    by_car = defaultdict(list)
    for i, rec in enumerate(val_d):
        by_car[rec["vehicle_id"]].append(i)

    # scale 3 qualification
    qualified_cars = []
    for car, idxs in sorted(by_car.items()):
        blocks = {val_d[i]["time_block"] for i in idxs}
        if len(idxs) >= min_val_windows and len(blocks) >= min_val_blocks:
            qualified_cars.append(car)

    per_car_ndcg = {m: {} for m in methods}
    per_car_recall = {m: {} for m in methods}
    per_car_rows = []
    total_paired_wins = 0
    total_paired_probes = 0

    for car in qualified_cars:
        idxs = by_car[car]
        # Verify all methods produce finite scores on every window (scale 3 = scale 4)
        valid_idxs = [
            i for i in idxs
            if all(np.isfinite(val_preds[m][i][val_d[i]["eligible_probes"]]).all() for m in methods)
        ]
        if len(valid_idxs) < min_val_windows:
            continue
        total_paired_wins += len(valid_idxs)
        total_paired_probes += sum(int(val_d[i]["eligible_probes"].sum()) for i in valid_idxs)

        for m in methods:
            ndcgs, recs = [], []
            for i in valid_idxs:
                rec = val_d[i]
                nd, rc = b.tie_aware_ranking(
                    val_preds[m][i], rec["relevance"], rec["eligible_probes"], rec["relevant_set"], rec["k"]
                )
                ndcgs.append(nd)
                recs.append(rc)
            per_car_ndcg[m][car] = float(np.mean(ndcgs))
            per_car_recall[m][car] = float(np.mean(recs))
            per_car_rows.append(dict(
                task="D", vehicle_id=car, method=m, windows=len(valid_idxs),
                ndcg=per_car_ndcg[m][car], recall=per_car_recall[m][car],
            ))

    denom = dict(
        task="D", T1_registered=int(total_val_cars), T2_candidate=int(len(by_car)),
        T3_qualified=int(len(qualified_cars)),
        T4_common_paired=int(len(per_car_ndcg[methods[0]])) if methods else 0,
        paired_windows=int(total_paired_wins), paired_elements=int(total_paired_probes),
    )
    return per_car_ndcg, per_car_recall, per_car_rows, denom


def score_task_e_validation(val_e, val_preds, energy_iqr_wh, *, min_val_windows: int, min_val_blocks: int, total_val_cars: int):
    """Score all Task E models on strictly common-paired validation vehicles."""
    methods = sorted(val_preds.keys())
    by_car = defaultdict(list)
    for i, rec in enumerate(val_e):
        by_car[rec["vehicle_id"]].append(i)

    qualified_cars = []
    for car, idxs in sorted(by_car.items()):
        blocks = {val_e[i]["time_block"] for i in idxs}
        if len(idxs) >= min_val_windows and len(blocks) >= min_val_blocks:
            qualified_cars.append(car)

    per_car_mae = {m: {} for m in methods}
    per_car_nmae = {m: {} for m in methods}
    per_car_rmse = {m: {} for m in methods}
    pooled_y = []
    pooled_p = {m: [] for m in methods}
    per_car_rows = []
    total_paired_wins = 0

    for car in qualified_cars:
        idxs = by_car[car]
        valid_idxs = [i for i in idxs if all(np.isfinite(val_preds[m][i]) for m in methods)]
        if len(valid_idxs) < min_val_windows:
            continue
        total_paired_wins += len(valid_idxs)
        y_car = np.array([val_e[i]["energy_wh"] for i in valid_idxs], dtype=np.float64)
        pooled_y.append(y_car)
        for m in methods:
            p_car = np.array([val_preds[m][i] for i in valid_idxs], dtype=np.float64)
            pooled_p[m].append(p_car)
            err = p_car - y_car
            mae = float(np.abs(err).mean())
            rmse = float(np.sqrt(np.mean(err ** 2)))
            nmae = mae / float(energy_iqr_wh)
            per_car_mae[m][car] = mae
            per_car_nmae[m][car] = nmae
            per_car_rmse[m][car] = rmse
            per_car_rows.append(dict(
                task="E", vehicle_id=car, method=m, windows=len(valid_idxs),
                mae_wh=mae, nmae=nmae, rmse_wh=rmse,
            ))

    pooled_r2 = {}
    if pooled_y:
        yt = np.concatenate(pooled_y)
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        for m in methods:
            yp = np.concatenate(pooled_p[m])
            ss_res = float(np.sum((yp - yt) ** 2))
            pooled_r2[m] = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    else:
        for m in methods:
            pooled_r2[m] = float("nan")

    denom = dict(
        task="E", T1_registered=int(total_val_cars), T2_candidate=int(len(by_car)),
        T3_qualified=int(len(qualified_cars)),
        T4_common_paired=int(len(per_car_mae[methods[0]])) if methods else 0,
        paired_windows=int(total_paired_wins), paired_elements=int(total_paired_wins),
    )
    return per_car_mae, per_car_nmae, per_car_rmse, pooled_r2, per_car_rows, denom


# 9. Audits: BMS Probe Permutation Invariance & Multi-Query Serving Amortization


@torch.no_grad()
def audit_probe_permutation_invariance(ctx, db, val_cars, enc_coral, d_models, *, max_windows=24, seed=17):

    dev = next(enc_coral.parameters()).device
    m_lin, neu_mean, neu_std = d_models["CORAL_Linear"]
    m_prb, _, _ = d_models["CORAL_Probe"]
    nm_t = torch.from_numpy(neu_mean).to(dev)
    ns_t = torch.from_numpy(neu_std).to(dev)

    rng = np.random.default_rng(seed + 404)
    checked = 0
    max_diff_lin, max_diff_prb = 0.0, 0.0
    ndcg_diffs_lin, ndcg_diffs_prb = [], []

    for car in sorted(val_cars):
        if checked >= max_windows:
            break
        for row, info in d.window_rows(db, car):
            ep, local = ctx.archives.bounded(row, info)
            if ep["probe_values"].ndim != 2 or ep["probe_values"].shape[1] < 4:
                break
            cutoff = int(local["input_end_ns"])
            lab = probe_hotspot_target(ep, cutoff, 300, int(ctx.settings["future_tolerance_seconds"]))
            if not lab["eligible"]:
                continue
            start, end = int(local["input_index_start"]), int(local["input_index_end"])
            allowed, _ = f.make_input(ep, start, end, ctx.scaler, scenario="none")
            tensors, _, _ = n.encode_inputs(allowed, "all")
            coll = n.to_device(abc.train_support_encoder.collate_inputs([{"inputs": tensors}]), dev)
            pn, pa, _, _, _ = extract_coral_frozen_representations(enc_coral, coll)
            x_n = (pn[0] - nm_t) / ns_t
            s_lin_orig = m_lin(x_n.unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float64)
            s_prb_orig = m_prb(x_n.unsqueeze(0), pa[0].unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float64)

            # Permute probe columns in the raw input tensor (entities with type == PROBE)
            p_idx = torch.where((coll["entity_type"][0] == n.PROBE) & coll["entity_exists"][0])[0]
            P = int(p_idx.numel())
            perm = rng.permutation(P)
            perm_t = torch.from_numpy(perm).to(dev)
            coll_perm = {k: v.clone() for k, v in coll.items()}
            coll_perm["x"][:, :, p_idx, :] = coll["x"][:, :, p_idx[perm_t], :]
            coll_perm["entity_exists"][:, p_idx] = coll["entity_exists"][:, p_idx[perm_t]]

            pn_p, pa_p, _, _, _ = extract_coral_frozen_representations(enc_coral, coll_perm)
            x_np = (pn_p[0] - nm_t) / ns_t
            s_lin_perm = m_lin(x_np.unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float64)
            s_prb_perm = m_prb(x_np.unsqueeze(0), pa_p[0].unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float64)

            max_diff_lin = max(max_diff_lin, float(np.max(np.abs(s_lin_perm - s_lin_orig[perm]))))
            max_diff_prb = max(max_diff_prb, float(np.max(np.abs(s_prb_perm - s_prb_orig[perm]))))

            nd_o_l, _ = b.tie_aware_ranking(s_lin_orig, lab["relevance"], lab["eligible_probes"], lab["relevant_set"], lab["k"])
            nd_p_l, _ = b.tie_aware_ranking(s_lin_perm, lab["relevance"][perm], lab["eligible_probes"][perm], lab["relevant_set"][perm], lab["k"])
            nd_o_p, _ = b.tie_aware_ranking(s_prb_orig, lab["relevance"], lab["eligible_probes"], lab["relevant_set"], lab["k"])
            nd_p_p, _ = b.tie_aware_ranking(s_prb_perm, lab["relevance"][perm], lab["eligible_probes"][perm], lab["relevant_set"][perm], lab["k"])
            ndcg_diffs_lin.append(abs(nd_p_l - nd_o_l))
            ndcg_diffs_prb.append(abs(nd_p_p - nd_o_p))
            checked += 1
            break  # 1 window per car for broad multi-topology check

    return dict(
        windows_checked=int(checked),
        linear_max_abs_diff=float(max_diff_lin),
        linear_max_ndcg_delta=float(max(ndcg_diffs_lin) if ndcg_diffs_lin else 0.0),
        probe_max_abs_diff=float(max_diff_prb),
        probe_max_ndcg_delta=float(max(ndcg_diffs_prb) if ndcg_diffs_prb else 0.0),
        passed=bool(max_diff_lin < 1e-4 and max_diff_prb < 1e-4),
    )


@torch.no_grad()
def benchmark_multiquery_amortization(ctx, db, val_cars, coral_bundle, d_models, e_models, d_meta, e_meta,
                                      *, max_windows=256, batch_size=32, repeats=3):


    dev = next(coral_bundle["B"].parameters()).device
    enc_coral = coral_bundle["B"].encoder
    head_d, d_nm, d_ns = d_models["CORAL_Probe"]
    head_e, e_nm, e_ns, e_em, e_es, e_scale = e_models["CORAL_Probe"]
    d_nm_t, d_ns_t = torch.from_numpy(d_nm).to(dev), torch.from_numpy(d_ns).to(dev)
    e_nm_t, e_ns_t = torch.from_numpy(e_nm).to(dev), torch.from_numpy(e_ns).to(dev)
    e_em_t, e_es_t = torch.from_numpy(e_em).to(dev), torch.from_numpy(e_es).to(dev)
    frozen_encoder_parent_b = coral_bundle["B"].parent.parent
    frozen_encoder_parent_c = coral_bundle["C"].parent.parent
    c_offset = frozen_encoder_parent_c.head.offset


    examples = []
    for car in sorted(val_cars):
        if len(examples) >= max_windows:
            break
        per_car = 0
        for row, info in d.window_rows(db, car):
            if per_car >= 4 or len(examples) >= max_windows:
                break
            if not (d.candidate(row, "B") and d.candidate(row, "C")):
                continue
            ep, local = ctx.archives.bounded(row, info)
            if ep["probe_values"].ndim != 2 or ep["probe_values"].shape[1] < 4:
                break
            start, end = int(local["input_index_start"]), int(local["input_index_end"])
            allowed, _ = f.make_input(ep, start, end, ctx.scaler, scenario="none")
            tensors, _, _ = n.encode_inputs(allowed, "all")
            examples.append({"inputs": tensors})
            per_car += 1

    if not examples:
        return []

    # Sort by entity width to mirror P4 width_aware serving
    examples.sort(key=lambda ex: int(ex["inputs"]["entity_exists"].shape[0]))
    batches = []
    for start in range(0, len(examples), batch_size):
        coll = abc.train_support_encoder.collate_inputs(examples[start:start + batch_size])
        batches.append(n.to_device(coll, dev))

    def run_plan(run_d: bool, run_e: bool):
        sync_device(dev)
        t0 = time.perf_counter()
        for batch in batches:
            T = batch["x"].shape[1]
            pos = torch.tensor([T - 1], device=dev)

            latent, decay_gating_s, hist, state = enc_coral(batch, pos)
            base_b, _ = coral_net.gpu_protocol_base(batch, enc_coral.additions.field_available)
            # Task B head
            frozen_encoder_b = coral_net.fixed_width.parent_output(frozen_encoder_parent_b, batch, base_b, latent)
            decay_gating_b = coral_bundle["B"].parent.head(decay_gating_s, batch, pos, frozen_encoder_b, None)
            _ = coral_bundle["B"].head(state, hist, batch, pos, decay_gating_b)
            # Task C head
            frozen_encoder_c = coral_net.fixed_width.parent_output(frozen_encoder_parent_c, batch, None, latent)
            decay_gating_c = coral_bundle["C"].parent.head(decay_gating_s, batch, pos, frozen_encoder_c, c_offset)
            _ = coral_bundle["C"].head(state, hist, batch, pos, decay_gating_c, c_offset)
            if run_d or run_e:

                B_sz = state.shape[0]
                lat_dim = int(latent.shape[-1])
                d_neu_dim = 2 * (48 + 32 + lat_dim)
                e_neu_dim = (5 * 48 + 48 + 2 * 48) + 3 * lat_dim
                types = batch["entity_type"]
                exists = batch["entity_exists"]
                last_lat = latent[:, -1, :, :]
                if run_d:
                    is_p = (types == n.PROBE) & exists
                    max_p = int(is_p.sum(dim=1).max().item())
                    if max_p > 0:
                        xn_b = state.new_zeros((B_sz, max_p, d_neu_dim))
                        xa_b = state.new_zeros((B_sz, max_p, PROBE_CORAL_AUX_DIM))
                        vm_b = torch.zeros((B_sz, max_p), device=dev, dtype=torch.bool)
                        for bi in range(B_sz):
                            p_i = torch.where(is_p[bi])[0]
                            P = p_i.numel()
                            if P > 0:
                                ep_v = torch.cat((state[bi, 0, p_i, 0], decay_gating_s[bi, 0, p_i, 0], last_lat[bi, p_i]), dim=-1)
                                ep_r = ep_v - ep_v.mean(dim=0, keepdim=True)
                                xn_b[bi, :P] = (torch.cat((ep_v, ep_r), dim=-1) - d_nm_t) / d_ns_t
                                ba = hist.b_anchors[bi, 0, p_i, 0]
                                xa_b[bi, :P] = torch.cat((ba - ba.mean(dim=0, keepdim=True), hist.b_regime[bi, 0, p_i, 0]), dim=-1)
                                vm_b[bi, :P] = True
                        _ = head_d(xn_b, xa_b, valid_mask=vm_b)
                if run_e:
                    c_buf = enc_coral.additions.phys_center.to(dev)
                    s_buf = enc_coral.additions.phys_scale.to(dev)
                    v_c, v_s = c_buf[coral_net.PACK_VOLTAGE_ID], s_buf[coral_net.PACK_VOLTAGE_ID]
                    i_c, i_s = c_buf[coral_net.PACK_CURRENT_ID], s_buf[coral_net.PACK_CURRENT_ID]
                    en_b = state.new_zeros((B_sz, e_neu_dim))
                    ee_b = state.new_zeros((B_sz, ENERGY_CORAL_EXTRA_DIM))
                    ea_b = state.new_zeros((B_sz, 6))
                    for bi in range(B_sz):
                        pk = torch.where((types[bi] == n.PACK) & exists[bi])[0]
                        vh = torch.where((types[bi] == n.VEHICLE) & exists[bi])[0]
                        mt = torch.where((types[bi] == n.MOTOR) & exists[bi])[0]
                        sp = state[bi, 0, pk[0], :5].reshape(-1) if pk.numel() else state.new_zeros(240)
                        lp = last_lat[bi, pk[0]] if pk.numel() else state.new_zeros(lat_dim)
                        sv = state[bi, 0, vh[0], 0] if vh.numel() else state.new_zeros(48)
                        lv = last_lat[bi, vh[0]] if vh.numel() else state.new_zeros(lat_dim)
                        sm = state[bi, 0, mt, :2].mean(dim=0).reshape(-1) if mt.numel() else state.new_zeros(96)
                        lm = last_lat[bi, mt].mean(dim=0) if mt.numel() else state.new_zeros(lat_dim)
                        en_b[bi] = torch.cat((sp, sv, sm, lp, lv, lm), dim=0)
                        if pk.numel():
                            av = hist.b_anchors[bi, 0, pk[0], 0]
                            ai = hist.b_anchors[bi, 0, pk[0], 1]
                            ew = torch.nan_to_num(((av * v_s + v_c) * (ai * i_s + i_c)) / 12.0, nan=0.0).clamp(-20000.0, 20000.0)
                            ea_b[bi] = ew
                            ee_b[bi] = torch.cat((hist.phys_all[bi, 0, pk[0], 1], av, ai, torch.asinh(ew / 250.0)), dim=0)
                    _ = head_e((en_b - e_nm_t) / e_ns_t, (ee_b - e_em_t) / e_es_t, ea_b, e_scale)
        sync_device(dev)
        return time.perf_counter() - t0

    # Warmup
    run_plan(True, True)
    n_wins = len(examples)
    coral_base_bytes = serialized_torch_bytes({
        "branch": coral_bundle["B"].encoder.branch.state_dict(),
        "parent": coral_bundle["B"].encoder.parent.state_dict(),
        "head_b": coral_bundle["B"].head.state_dict(),
    })
    d_head_bytes = int(d_meta["CORAL_Probe"]["disk_bytes"])
    e_head_bytes = int(e_meta["CORAL_Probe"]["disk_bytes"])

    # Explicit GPU clock warmup + alternating interleaved rounds to eliminate P-state ramp bias
    for _ in range(3):
        run_plan(True, True)
    plans = [
        (2, "K=2 (B+C)", False, False, 0),
        (3, "K=3 (B+C+D)", True, False, d_head_bytes),
        (4, "K=4 (B+C+D+E)", True, True, d_head_bytes + e_head_bytes),
    ]
    plan_times = {2: [], 3: [], 4: []}
    for rep in range(max(repeats, 3)):
        seq = plans if (rep % 2 == 0) else list(reversed(plans))
        for k_tasks, _, run_d, run_e, _ in seq:
            plan_times[k_tasks].append(run_plan(run_d, run_e))

    rows = []
    base_ms = None
    for k_tasks, label, run_d, run_e, extra_bytes in plans:
        times = plan_times[k_tasks]
        med_s = float(np.median(times))
        ms_per_win = (med_s / n_wins) * 1000.0
        if base_ms is None:
            base_ms = ms_per_win
        rows.append(dict(
            k_tasks=k_tasks, workload=label, windows=n_wins, batch_size=batch_size,
            encoder_passes_per_window=1,
            encoder_passes_saved_pct=round(100.0 * (1.0 - 1.0 / k_tasks), 2),
            ms_per_window=round(ms_per_win, 4),
            win_per_s=round(n_wins / med_s, 2),
            queries_per_s=round((n_wins * k_tasks) / med_s, 2),
            marginal_ms_vs_k2=round(ms_per_win - base_ms, 4),
            marginal_pct_vs_k2=round(100.0 * (ms_per_win - base_ms) / max(base_ms, 1e-6), 2),
            added_head_kb=round(extra_bytes / KIB, 2),
            total_serving_mb=round((coral_base_bytes + extra_bytes) / MIB, 3),
        ))
    return rows


# 10. Formatting & Orchestration


def format_summary_report(cfg, d_denom, e_denom, d_summary, e_summary, d_paired, e_paired,
                            perm_audit, amort_rows, integrity_audit, e_scale_info):
    lines = [
        f"CORAL generalization to new tasks | role=validation | target_used=False",
        f"coral seed={cfg['coral_seed']} | encoder_optimizer_updates=0 | encoder_sha_identical={integrity_audit['encoder_sha_identical']} | "
        f"bc_drift=({integrity_audit['b_max_diff']:.1e}, {integrity_audit['c_max_diff']:.1e})",
        f"Source cars={cfg['source_cars']} | Validation cars={cfg['val_cars']} | "
        f"Task E source energy IQR={e_scale_info['energy_iqr_wh']:.2f} Wh (median={e_scale_info['energy_median_wh']:.2f} Wh)",
        "",
        "=== 1. FOUR-SCALE VALIDATION DENOMINATORS (scale 3 == scale 4, Zero Survivor Attrition) ===",
        f"Task D (Hotspot Probe Ranking): T1={d_denom['T1_registered']} -> T2={d_denom['T2_candidate']} -> "
        f"T3={d_denom['T3_qualified']} -> T4={d_denom['T4_common_paired']} | paired_wins={d_denom['paired_windows']} | probes={d_denom['paired_elements']}",
        f"Task E (5-min Net Energy Wh):   T1={e_denom['T1_registered']} -> T2={e_denom['T2_candidate']} -> "
        f"T3={e_denom['T3_qualified']} -> T4={e_denom['T4_common_paired']} | paired_wins={e_denom['paired_windows']}",
        "",
        "=== 2. TASK D LEADERBOARD: FUTURE 5-MIN THERMAL-HOTSPOT PROBE RANKING (H300, NDCG@k higher better) ===",
        f"{'rank':>4s} {'method':26s} {'family':21s} {'NDCG@k':>9s} {'Recall@k':>9s} {'params':>8s} {'disk_KB':>9s} {'fit_s':>7s}",
    ]
    for rank, row in enumerate(d_summary, 1):
        tag = "  <-- FROZEN coral" if row["method"].startswith("CORAL") else ""
        lines.append(
            f"#{rank:3d} {row['method']:26s} {row['family']:21s} {row['ndcg']:9.5f} {row['recall']:9.5f} "
            f"{row['params']:8d} {row['disk_kb']:9.1f} {row['fit_s']:7.1f}{tag}"
        )

    lines += [
        "",
        "=== 3. TASK D PAIRED INFERENCE (CORAL_Probe vs All Baselines, 20,000-rep vehicle bootstrap) ===",
        f"{'reference':26s} {'n':>4s} {'probe':>8s} {'ref':>8s} {'benefit':>9s} {'ci95_lo':>9s} {'ci95_hi':>9s} {'W/L/T':>11s} {'p_holm':>10s}",
    ]
    for row in d_paired:
        if row["left_method"] == "CORAL_Probe":
            wlt = f"{row['wins']}W/{row['losses']}L/{row['ties']}T"
            lines.append(
                f"{row['reference']:26s} {row['n']:4d} {row['left']:8.5f} {row['right']:8.5f} "
                f"{row['benefit']:+9.5f} {row['ci95_lo']:+9.5f} {row['ci95_hi']:+9.5f} {wlt:>11s} {row['p_holm']:10.2e}"
            )

    lines += [
        "",
        "=== 4. TASK E LEADERBOARD: FUTURE 5-MIN NET ENERGY INTEGRAL (H300, Wh, MAE/nMAE lower better) ===",
        f"{'rank':>4s} {'method':26s} {'family':21s} {'MAE_Wh':>9s} {'nMAE':>8s} {'RMSE_Wh':>9s} {'R2':>7s} {'params':>8s} {'disk_KB':>9s}",
    ]
    for rank, row in enumerate(e_summary, 1):
        tag = "  <-- FROZEN coral" if row["method"].startswith("CORAL") else ""
        lines.append(
            f"#{rank:3d} {row['method']:26s} {row['family']:21s} {row['mae_wh']:9.2f} {row['nmae']:8.4f} "
            f"{row['rmse_wh']:9.2f} {row['r2']:7.4f} {row['params']:8d} {row['disk_kb']:9.1f}{tag}"
        )

    lines += [
        "",
        "=== 5. TASK E PAIRED INFERENCE (CORAL_Probe vs All Baselines, positive benefit = lower MAE_Wh) ===",
        f"{'reference':26s} {'n':>4s} {'probe':>8s} {'ref':>8s} {'gain_Wh':>9s} {'rel%':>7s} {'ci95_lo':>9s} {'ci95_hi':>9s} {'W/L/T':>11s} {'p_holm':>10s}",
    ]
    for row in e_paired:
        if row["left_method"] == "CORAL_Probe":
            wlt = f"{row['wins']}W/{row['losses']}L/{row['ties']}T"
            lines.append(
                f"{row['reference']:26s} {row['n']:4d} {row['left']:8.2f} {row['right']:8.2f} "
                f"{row['benefit']:+9.2f} {row['rel_pct']:+6.1f}% {row['ci95_lo']:+9.2f} {row['ci95_hi']:+9.2f} {wlt:>11s} {row['p_holm']:10.2e}"
            )

    lines += [
        "",
        "=== 6. TASK D BMS PROBE PERMUTATION INVARIANCE AUDIT (Frozen coral) ===",
        f"windows={perm_audit['windows_checked']} | passed={perm_audit['passed']} | "
        f"Linear(max_diff={perm_audit['linear_max_abs_diff']:.2e}, ndcg_delta={perm_audit['linear_max_ndcg_delta']:.6f}) | "
        f"Probe(max_diff={perm_audit['probe_max_abs_diff']:.2e}, ndcg_delta={perm_audit['probe_max_ndcg_delta']:.6f})",
        "",
        "=== 7. MULTI-QUERY SERVING AMORTIZATION (1 Shared Unmasked coral Pass: K=2 -> 3 -> 4 Queries) ===",
        f"{'workload':16s} {'enc_pass':>8s} {'saved%':>7s} {'ms/win':>8s} {'win/s':>8s} {'qry/s':>8s} {'marg_ms':>8s} {'marg%':>7s} {'+head_KB':>9s}",
    ]
    for row in amort_rows:
        lines.append(
            f"{row['workload']:16s} {row['encoder_passes_per_window']:8d} {row['encoder_passes_saved_pct']:6.1f}% "
            f"{row['ms_per_window']:8.3f} {row['win_per_s']:8.1f} {row['queries_per_s']:8.1f} "
            f"{row['marginal_ms_vs_k2']:+8.3f} {row['marginal_pct_vs_k2']:+6.1f}% {row['added_head_kb']:9.1f}"
        )
    return "\n".join(lines) + "\n"


def run(args):
    configure_warning_hygiene()
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    coral_dir = args.coral_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()


    for protected in (CODE_DIR, coral_dir, evaluation_dir):
        require(out_dir != protected and out_dir not in protected.parents and protected not in out_dir.parents,
                f"Output directory overlaps protected path: {protected}")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise ValueError(f"Output directory is non-empty (pass --resume or pick a new version dir): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)


    plan, evaluation_digest = evaluation.read_seal(evaluation_dir)
    evaluation_report = b.read_json(evaluation_dir / evaluation.REPORT)
    require(evaluation_report["status"] == "complete_evaluation_target" and evaluation_report["freeze_sha256"] == evaluation_digest,
            "EVALUATION directory does not hold a completed sealed freeze")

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

    torch.set_num_threads(int(args.threads))
    torch.set_num_interop_threads(1)
    if ctx.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # STRICT VALIDATION-ONLY ISOLATION: never touch split["target"].
    source_cars = list(split["source"])
    val_cars = list(split["validation"])
    target_set = set(split["target"])
    if args.max_source_vehicles > 0:
        source_cars = source_cars[:args.max_source_vehicles]
    if args.max_val_vehicles > 0:
        val_cars = val_cars[:args.max_val_vehicles]
    require(source_cars and val_cars, "Empty source or validation vehicle pool")
    require(set(source_cars).isdisjoint(target_set) and set(val_cars).isdisjoint(target_set),
            "CRITICAL: target vehicle leaked into NEW_TASKS pool!")

    device_name = torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else platform.processor() or "CPU"
    print(f"[NEW_TASKS] Loading FROZEN CORAL (seed={coral_spec['seed']}) on {device_name} | target_used=False", flush=True)
    coral_bundle = coral_training.load_coral_bundle(coral_spec["directory"], ctx.device)
    for task_m in coral_bundle.values():
        task_m.requires_grad_(False).eval()
    enc_coral = coral_bundle["B"].encoder
    enc_sha_before = model_param_sha256(enc_coral)
    head_b_sha_before = model_param_sha256(coral_bundle["B"].head)
    head_c_sha_before = model_param_sha256(coral_bundle["C"].head)

    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"


    bc_sample_inputs = None
    bc_out_before = None
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for car in val_cars:
            for row, info in d.window_rows(db, car):
                if d.candidate(row, "C"):
                    ep, local = ctx.archives.bounded(row, info)
                    ex = abc.n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE["C"], ctx.qualified[car])
                    bc_sample_inputs = n.to_device(abc.train_support_encoder.collate_inputs([ex]), ctx.device)
                    bc_reuse = coral_net.verify_bc_reuse(coral_bundle, bc_sample_inputs)
                    require(bc_reuse["exact_zero_drift"], "coral B/C reuse check failed")
                    with torch.no_grad():
                        bc_out_before = (
                            coral_bundle["B"](bc_sample_inputs)["b"].detach().cpu(),
                            coral_bundle["C"](bc_sample_inputs)["c"].detach().cpu(),
                        )
                    break
            if bc_sample_inputs is not None:
                break


        stage1_sig = hashlib.sha256(json.dumps(dict(
            enc_sha=enc_sha_before, source_cars=source_cars, val_cars=val_cars,
            sw=int(args.source_windows_per_vehicle), vw=int(args.val_windows_per_vehicle),
            seed=int(args.seed), version=VERSION,
        ), sort_keys=True).encode("utf-8")).hexdigest()
        stage1_cache = ckpt_dir / "new_tasks_stage1_cache.pt"
        loaded_cache = False
        if args.resume and stage1_cache.is_file():
            payload = torch.load(stage1_cache, map_location="cpu", weights_only=False)
            if payload.get("signature") == stage1_sig:
                src_d, src_e, src_stats = payload["src_d"], payload["src_e"], payload["src_stats"]
                val_d, val_e, val_stats = payload["val_d"], payload["val_e"], payload["val_stats"]
                loaded_cache = True
                print(f"[NEW_TASKS] Resumed Stage 1 cache ({stage1_cache.name}) | "
                      f"TaskD(src={len(src_d)}, val={len(val_d)}) | TaskE(src={len(src_e)}, val={len(val_e)})", flush=True)
        if not loaded_cache:
            print(f"[NEW_TASKS] Stage 1: Extracting frozen coral reps & Task D/E causal targets "
                  f"(source={len(source_cars)} cars x {args.source_windows_per_vehicle}, "
                  f"val={len(val_cars)} cars x {args.val_windows_per_vehicle})...", flush=True)
            t_s1 = time.perf_counter()
            src_d, src_e, src_stats = _scan_role_records(
                ctx, db, source_cars, enc_coral,
                max_per_task=int(args.source_windows_per_vehicle),
                selection_seed=int(args.seed), role_tag="source", batch_size=int(args.batch_size),
            )
            val_d, val_e, val_stats = _scan_role_records(
                ctx, db, val_cars, enc_coral,
                max_per_task=int(args.val_windows_per_vehicle),
                selection_seed=int(args.seed) + 1000, role_tag="validation", batch_size=int(args.batch_size),
            )
            print(f"[NEW_TASKS] Stage 1 done in {time.perf_counter()-t_s1:.1f}s | "
                  f"TaskD(src={len(src_d)}, val={len(val_d)}) | TaskE(src={len(src_e)}, val={len(val_e)})", flush=True)
            tmp_cache = stage1_cache.with_name(stage1_cache.name + ".tmp")
            torch.save(dict(
                signature=stage1_sig, src_d=src_d, src_e=src_e, src_stats=src_stats,
                val_d=val_d, val_e=val_e, val_stats=val_stats,
            ), tmp_cache)
            os.replace(tmp_cache, stage1_cache)

        # Stage 2: Task D training (source) & evaluation (validation)
        print("[NEW_TASKS] Stage 2: Training & evaluating Task D (Hotspot Probe Ranking)...", flush=True)
        d_preds, d_models, d_meta = run_task_d(
            src_d, val_d, epochs=int(args.epochs), batch_size=int(args.batch_size),
            seed=int(args.seed), threads=int(args.threads), device=ctx.device,
        )

        # Stage 3: Task E training (source) & evaluation (validation)
        print("[NEW_TASKS] Stage 3: Training & evaluating Task E (Future 5-min Net Energy Integral)...", flush=True)
        e_preds, e_models, e_meta, e_scale_info = run_task_e(
            src_e, val_e, epochs=int(args.epochs), batch_size=int(args.batch_size),
            seed=int(args.seed), threads=int(args.threads), device=ctx.device,
        )

        # Stage 4: BMS Probe Permutation Invariance Audit & Multi-Query Serving Amortization
        print("[NEW_TASKS] Stage 4: Auditing BMS probe permutation invariance & multi-query serving amortization...", flush=True)
        perm_audit = audit_probe_permutation_invariance(
            ctx, db, val_cars, enc_coral, d_models, max_windows=min(32, len(val_cars)), seed=int(args.seed),
        )
        amort_rows = benchmark_multiquery_amortization(
            ctx, db, val_cars, coral_bundle, d_models, e_models, d_meta, e_meta,
            max_windows=int(args.amort_windows), batch_size=int(args.batch_size), repeats=int(args.amort_repeats),
        )


    enc_sha_after = model_param_sha256(enc_coral)
    head_b_sha_after = model_param_sha256(coral_bundle["B"].head)
    head_c_sha_after = model_param_sha256(coral_bundle["C"].head)
    require(enc_sha_after == enc_sha_before, "CRITICAL: Frozen CoralSharedEncoder parameters changed!")
    require(head_b_sha_after == head_b_sha_before and head_c_sha_after == head_c_sha_before,
            "CRITICAL: Frozen coral B/C heads changed!")
    b_diff, c_diff = 0.0, 0.0
    if bc_sample_inputs is not None and bc_out_before is not None:
        with torch.no_grad():
            b_after = coral_bundle["B"](bc_sample_inputs)["b"].detach().cpu()
            c_after = coral_bundle["C"](bc_sample_inputs)["c"].detach().cpu()
        b_diff = float((b_after - bc_out_before[0]).abs().max().item())
        c_diff = float((c_after - bc_out_before[1]).abs().max().item())
        require(b_diff == 0.0 and c_diff == 0.0, f"coral B/C output drift detected: B={b_diff}, C={c_diff}")

    integrity_audit = dict(
        encoder_optimizer_updates=0,
        encoder_sha256_before=enc_sha_before,
        encoder_sha256_after=enc_sha_after,
        encoder_sha_identical=True,
        b_max_diff=b_diff,
        c_max_diff=c_diff,
        target_used=False,
    )

    # Stage 5: Four-scale Scoring + 20,000-rep Paired Vehicle Bootstrap + Holm Correction
    min_val_w = int(args.min_val_windows)
    min_val_b = int(args.min_val_blocks)
    if args.val_windows_per_vehicle > 0 and args.val_windows_per_vehicle < min_val_w:
        min_val_w = max(1, min(min_val_w, args.val_windows_per_vehicle // 2))
        min_val_b = 1

    d_car_ndcg, d_car_rec, d_car_rows, d_denom = score_task_d_validation(
        val_d, d_preds, min_val_windows=min_val_w, min_val_blocks=min_val_b, total_val_cars=len(val_cars),
    )
    e_car_mae, e_car_nmae, e_car_rmse, e_pooled_r2, e_car_rows, e_denom = score_task_e_validation(
        val_e, e_preds, e_scale_info["energy_iqr_wh"],
        min_val_windows=min_val_w, min_val_blocks=min_val_b, total_val_cars=len(val_cars),
    )

    # Summary tables
    d_summary = []
    for m in sorted(d_preds):
        vals_nd = list(d_car_ndcg[m].values())
        vals_rc = list(d_car_rec[m].values())
        d_summary.append(dict(
            task="D", method=m, family=d_meta[m]["family"], vehicles=len(vals_nd),
            ndcg=float(np.mean(vals_nd)) if vals_nd else float("nan"),
            recall=float(np.mean(vals_rc)) if vals_rc else float("nan"),
            params=int(d_meta[m]["params"]),
            disk_kb=round(d_meta[m]["disk_bytes"] / KIB, 2),
            fit_s=round(d_meta[m]["fit_s"], 2),
        ))
    d_summary.sort(key=lambda row: -row["ndcg"] if math.isfinite(row["ndcg"]) else 1e9)

    e_summary = []
    for m in sorted(e_preds):
        vals_mae = list(e_car_mae[m].values())
        vals_nmae = list(e_car_nmae[m].values())
        vals_rmse = list(e_car_rmse[m].values())
        e_summary.append(dict(
            task="E", method=m, family=e_meta[m]["family"], vehicles=len(vals_mae),
            mae_wh=float(np.mean(vals_mae)) if vals_mae else float("nan"),
            nmae=float(np.mean(vals_nmae)) if vals_nmae else float("nan"),
            rmse_wh=float(np.mean(vals_rmse)) if vals_rmse else float("nan"),
            r2=float(e_pooled_r2[m]),
            params=int(e_meta[m]["params"]),
            disk_kb=round(e_meta[m]["disk_bytes"] / KIB, 2),
            fit_s=round(e_meta[m]["fit_s"], 2),
        ))
    e_summary.sort(key=lambda row: row["mae_wh"] if math.isfinite(row["mae_wh"]) else 1e9)


    def build_paired(car_scores, higher_better, task_name):
        all_rows = []
        for left_m in ("CORAL_Probe", "CORAL_Linear"):
            if left_m not in car_scores:
                continue
            sub = []
            for ref_m in sorted(car_scores):
                if ref_m == left_m:
                    continue
                res = paired_bootstrap_inference(
                    car_scores[left_m], car_scores[ref_m],
                    higher_better=higher_better, reps=int(args.bootstrap_reps), seed=int(args.seed),
                )
                rel_pct = (100.0 * res["benefit"] / max(abs(res["right"]), 1e-9)) if math.isfinite(res["benefit"]) else 0.0
                sub.append(dict(task=task_name, left_method=left_m, reference=ref_m, rel_pct=rel_pct, **res))
            p_holm = _holm_adjust([row["p_sign"] for row in sub])
            for row, ph in zip(sub, p_holm):
                row["p_holm"] = ph
            all_rows.extend(sub)
        return all_rows

    d_paired = build_paired(d_car_ndcg, higher_better=True, task_name="D")
    e_paired = build_paired(e_car_mae, higher_better=False, task_name="E")


    torch.save(d_models["CORAL_Probe"][0].state_dict(), ckpt_dir / "head_d_probe.pt")
    torch.save(d_models["CORAL_Linear"][0].state_dict(), ckpt_dir / "head_d_linear.pt")
    torch.save(e_models["CORAL_Probe"][0].state_dict(), ckpt_dir / "head_e_probe.pt")


    atomic_csv(out_dir / "new_tasks_denominators.csv", [d_denom, e_denom])
    atomic_csv(out_dir / "new_tasks_task_d_summary.csv", d_summary)
    atomic_csv(out_dir / "new_tasks_task_d_paired.csv", d_paired)
    atomic_csv(out_dir / "new_tasks_task_d_per_vehicle.csv", d_car_rows)
    atomic_csv(out_dir / "new_tasks_task_e_summary.csv", e_summary)
    atomic_csv(out_dir / "new_tasks_task_e_paired.csv", e_paired)
    atomic_csv(out_dir / "new_tasks_task_e_per_vehicle.csv", e_car_rows)
    atomic_csv(out_dir / "new_tasks_multiquery_amortization.csv", amort_rows)
    atomic_csv(out_dir / "new_tasks_window_scan_audit.csv", src_stats + val_stats)

    cfg = dict(
        version=VERSION, scope=SCOPE, role="validation", target_used=False,
        coral_dir=str(coral_dir), coral_seed=int(coral_spec["seed"]), evaluation_dir=str(evaluation_dir),
        source_cars=len(source_cars), val_cars=len(val_cars),
        source_windows_per_vehicle=int(args.source_windows_per_vehicle),
        val_windows_per_vehicle=int(args.val_windows_per_vehicle),
        epochs=int(args.epochs), batch_size=int(args.batch_size),
        seed=int(args.seed), threads=int(args.threads), device=str(ctx.device), device_name=device_name,
        bootstrap_reps=int(args.bootstrap_reps),
    )
    clip_text = format_summary_report(
        cfg, d_denom, e_denom, d_summary, e_summary, d_paired, e_paired,
        perm_audit, amort_rows, integrity_audit, e_scale_info,
    )
    (out_dir / "summary_report.txt").write_text(clip_text, encoding="utf-8")

    # Sealed run report with file hashes
    file_hashes = {}
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.name != f"{PREFIX}_run_report.json":
            file_hashes[p.name] = sha256_file(p)
    run_report = dict(
        status=STATUS,
        created_utc=datetime.now(timezone.utc).isoformat(),
        config=cfg,
        integrity_audit=integrity_audit,
        permutation_audit=perm_audit,
        task_e_source_scale=e_scale_info,
        denominators=dict(D=d_denom, E=e_denom),
        files=file_hashes,
    )
    atomic_json(out_dir / f"{PREFIX}_run_report.json", run_report)
    print("\n" + clip_text, flush=True)


def build_parser():
    p = argparse.ArgumentParser(description="CORAL NEW_TASKS: Frozen-Encoder Task Extensibility (Task D + E, Validation Only)")
    p.add_argument("--coral-dir", type=Path, required=True, help="Completed CORAL validation directory (strictly read-only)")
    p.add_argument("--evaluation-dir", type=Path, required=True, help="Sealed EVALUATION directory (strictly read-only for split/protocol bindings)")
    p.add_argument("--output-dir", type=Path, required=True, help="New output directory for NEW_TASKS results")
    p.add_argument("--source-windows-per-vehicle", type=int, default=24, help="Max qualified windows per source vehicle per task (0=all)")
    p.add_argument("--val-windows-per-vehicle", type=int, default=64, help="Max qualified windows per validation vehicle per task (0=all)")
    p.add_argument("--min-val-windows", type=int, default=20, help="scale-3 min qualified windows per validation vehicle")
    p.add_argument("--min-val-blocks", type=int, default=3, help="scale-3 min distinct time blocks per validation vehicle")
    p.add_argument("--max-source-vehicles", type=int, default=0, help="Cap source vehicles for smoke testing (0=all 374)")
    p.add_argument("--max-val-vehicles", type=int, default=0, help="Cap validation vehicles for smoke testing (0=all 125)")
    p.add_argument("--epochs", type=int, default=25, help="Training epochs for lightweight frozen probes & neural baselines")
    p.add_argument("--batch-size", type=int, default=32, help="Mini-batch size for encoder extraction, training, and serving benchmark")
    p.add_argument("--amort-windows", type=int, default=256, help="Validation windows for multi-query serving amortization timing")
    p.add_argument("--amort-repeats", type=int, default=3, help="Timed repeats for multi-query serving amortization")
    p.add_argument("--bootstrap-reps", type=int, default=20000, help="Vehicle-level paired bootstrap replicates")
    p.add_argument("--seed", type=int, default=17, help="Deterministic random seed")
    p.add_argument("--threads", type=int, default=4, help="CPU thread limit")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--resume", action="store_true", help="Allow writing into an existing NEW_TASKS output directory")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
