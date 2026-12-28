#!/usr/bin/env python3
"""Compute physical estimates and causal features from observed operating data."""


import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

import fixed_width_encoder as fixed_width

frozen_encoder, pilot, n, enc, require = fixed_width.frozen_encoder, fixed_width.pilot, fixed_width.n, fixed_width.enc, fixed_width.require
VERSION, PARENT_VERSION = "physics_control", "decay_gating"
VARIANTS = ("physics_control_phys", "physics_control_full")
WIDTH = 48
HEADS = 2
N_TREES = 16
TREE_DEPTH = 4
N_LEAVES = 1 << TREE_DEPTH
NUM_ANCHORS = 4
PHYS_DIM = 24
CATEGORY_DIM = 21  # 3 categories x (code 1..4, code>4, visible, age)

TRANSIENT_FIELDS = ("motor_torque", "speed", "motor_speed", "pack_current")
TRANSIENT_IDS = tuple(n.FIELD_ID[name] for name in TRANSIENT_FIELDS)
MOTOR_TORQUE_ID = n.FIELD_ID["motor_torque"]
MOTOR_SPEED_ID = n.FIELD_ID["motor_speed"]
SPEED_ID = n.FIELD_ID["speed"]
PACK_CURRENT_ID = n.FIELD_ID["pack_current"]
PACK_VOLTAGE_ID = n.FIELD_ID["pack_voltage"]
CELL_ID = n.FIELD_ID["cell"]
CELL_REL_ID = n.FIELD_ID["cell_relative"]
CELL_SPREAD_ID = n.FIELD_ID["cell_spread"]

DEFAULT_CENTERS = {
    "pack_voltage": 373.3, "pack_current": 0.8, "soc": 68.0, "speed": 0.0,
    "motor_speed": 115.0, "motor_torque": 0.0, "temp_max": 26.0, "temp_min": 24.0,
    "cell": 3.402, "probe": 25.0, "cell_relative": 0.0, "cell_spread": 0.013,
}
DEFAULT_SCALES = {
    "pack_voltage": 43.2, "pack_current": 13.8, "soc": 35.0, "speed": 32.0,
    "motor_speed": 2824.0, "motor_torque": 10.0, "temp_max": 8.0, "temp_min": 8.0,
    "cell": 0.536, "probe": 7.0, "cell_relative": 0.002, "cell_spread": 0.018,
}


def scaler_buffers(scaler=None):
    """Extract immutable source-only centers, scales and availability flags aligned to n.FIELDS."""
    centers = torch.zeros(len(n.FIELDS), dtype=torch.float32)
    scales = torch.ones(len(n.FIELDS), dtype=torch.float32)
    avail = torch.ones(len(n.FIELDS), dtype=torch.bool)
    fields = scaler["fields"] if (scaler is not None and "fields" in scaler) else (scaler or {})
    for idx, name in enumerate(n.FIELDS):
        spec = fields.get(name)
        if spec is not None and spec.get("available", True) and spec.get("scale", 0) > 0:
            centers[idx] = float(spec["center"])
            scales[idx] = float(spec["scale"])
            avail[idx] = True
        elif spec is not None and not spec.get("available", True):
            centers[idx] = DEFAULT_CENTERS.get(name, 0.0)
            scales[idx] = DEFAULT_SCALES.get(name, 1.0)
            avail[idx] = False
        else:
            centers[idx] = DEFAULT_CENTERS.get(name, 0.0)
            scales[idx] = DEFAULT_SCALES.get(name, 1.0)
            avail[idx] = True
    return centers, scales, avail


@torch.no_grad()
def gpu_protocol_base(inputs, field_available=None):
    """Exact GPU-vectorized PyTorch equivalent of b_readout.protocol_base for Task B.

    Uses strictly permitted inputs["x"] on the current device (no CPU make_input replay).
    Returns (base_f32 [B, E, C], available_bool [B, E, C]).
    """
    require(set(inputs) == n.INPUT_KEYS, "gpu_protocol_base accepts permitted inputs only")
    x = inputs["x"]
    B, T, E, _ = x.shape
    raw = x.reshape(B, T, E, n.CHANNELS, n.FLAGS)
    exists = inputs["entity_exists"]
    types = inputs["entity_type"]
    ids = enc.field_ids(inputs)

    vis = raw[..., 1].bool() & raw[..., 7].bool() & exists[:, None, :, None]
    orig = vis & raw[..., 2].bool()
    vals = torch.where(vis, raw[..., 0], 0.0).double()


    is_cell = (types == n.CELL) & exists
    is_pack = (types == n.PACK) & exists
    n_cells = is_cell.sum(dim=1, keepdim=True)  # [B, 1]
    has_cells = n_cells > 0
    cell_vis = raw[:, :, :, 0, 1].bool() & is_cell[:, None, :]
    cell_orig = cell_vis & raw[:, :, :, 0, 2].bool()
    denom_c = n_cells.clamp_min(1).double()
    dense = has_cells & ((cell_vis.sum(dim=2).double() / denom_c) >= 0.9)       # [B, T]
    orig_dense = has_cells & ((cell_orig.sum(dim=2).double() / denom_c) >= 0.9)  # [B, T]

    obs = orig.clone()
    # cell_relative: channel 1 of CELL entities
    rel_obs = cell_orig & dense[:, :, None]
    obs[:, :, :, 1] = torch.where(is_cell[:, None, :], rel_obs, obs[:, :, :, 1])
    # cell_spread: channel 5 of PACK entity
    spread_vis = raw[:, :, :, 5, 1].bool() & dense[:, :, None]
    spread_orig = spread_vis & torch.where(has_cells[:, :, None], orig_dense[:, :, None], True)
    obs[:, :, :, 5] = torch.where(is_pack[:, None, :], spread_orig, obs[:, :, :, 5])

    # Only registered n.FIELDS slots are populated; probe_mean (ids == -1) stays 0.
    valid_slot = (ids >= 0) & exists[..., None]
    if field_available is not None:
        fa = field_available.to(device=x.device, dtype=torch.bool)
        valid_slot = valid_slot & fa[ids.clamp_min(0)]
    obs = obs & valid_slot[:, None, :, :]

    count = obs.sum(dim=1)
    available = count > 0
    mean = torch.where(available, (vals * obs).sum(dim=1) / count.clamp_min(1).double(), 0.0)
    base = mean.float()
    base = torch.where(available & valid_slot, base, 0.0)
    return base, available & valid_slot


def _encode_category_sequence(inputs):
    """Encode category_codes and category_flags at all timesteps -> [B, T, 21]."""
    flags = inputs["category_flags"]
    seen = flags[..., 0].bool()
    codes = torch.where(seen, inputs["category_codes"], 0)
    arange = torch.arange(1, 5, device=flags.device)
    parts = torch.cat((
        (codes[..., None] == arange).to(flags.dtype),
        (codes > 4).to(flags.dtype)[..., None],
        seen.to(flags.dtype)[..., None],
        torch.where(seen, flags[..., 3], 0.0)[..., None],
    ), dim=-1)
    return parts.flatten(-2)


def _masked_median_iqr(values, mask, dim=-1):
    """Vectorized masked median, IQR and count along dim (tiny T <= 31)."""
    count = mask.sum(dim=dim)
    big = torch.finfo(values.dtype).max * 0.25
    filled = torch.where(mask, values, values.new_full((), big))
    sorted_v, _ = torch.sort(filled, dim=dim)
    c_safe = count.clamp_min(1)
    idx_lo = ((c_safe - 1) // 2).unsqueeze(dim)
    idx_hi = (c_safe // 2).unsqueeze(dim)
    med = 0.5 * (sorted_v.gather(dim, idx_lo).squeeze(dim) + sorted_v.gather(dim, idx_hi).squeeze(dim))
    idx_q25 = (c_safe // 4).unsqueeze(dim)
    idx_q75 = ((3 * c_safe) // 4).unsqueeze(dim)
    iqr = (sorted_v.gather(dim, idx_q75).squeeze(dim) - sorted_v.gather(dim, idx_q25).squeeze(dim)).clamp_min(0.0)
    has = count > 0
    med = torch.where(has, med, torch.zeros_like(med))
    iqr = torch.where(count >= 2, iqr, torch.zeros_like(iqr))
    return med, iqr, count


def _last_before(values, vis, ages, times_s, q_idx, strict_before=True):
    """Find most recent visible observation before (or at) each query index q_idx.

    values, vis, ages: [B, T, ...]; times_s: [B, T]; q_idx: [Q] -> [B, Q, ...]
    """
    B, T = values.shape[:2]
    Q = q_idx.shape[0]
    t_grid = torch.arange(T, device=values.device)
    if strict_before:
        allowed = t_grid[None, :] < q_idx[:, None]   # [Q, T]
    else:
        allowed = t_grid[None, :] <= q_idx[:, None]  # [Q, T]
    extra_dims = values.ndim - 2
    shape_a = (1, Q, T) + (1,) * extra_dims
    vis_q = vis[:, None] & allowed.reshape(shape_a)  # [B, Q, T, ...]
    t_ord = t_grid.reshape((1, 1, T) + (1,) * extra_dims)
    last_pos = torch.where(vis_q, t_ord, -1).amax(dim=2)  # [B, Q, ...]
    found = last_pos >= 0
    gather_idx = last_pos.clamp_min(0).unsqueeze(2)
    val_exp = values[:, None].expand(B, Q, *values.shape[1:])
    age_exp = ages[:, None].expand(B, Q, *ages.shape[1:])
    last_val = torch.where(found, val_exp.gather(2, gather_idx).squeeze(2), 0.0)
    last_age = torch.where(found, age_exp.gather(2, gather_idx).squeeze(2), 0.0)
    t_exp = times_s[:, None, :].expand(B, Q, T)
    for _ in range(extra_dims):
        t_exp = t_exp.unsqueeze(-1)
    t_exp = t_exp.expand_as(val_exp)
    last_t = torch.where(found, t_exp.gather(2, gather_idx).squeeze(2) - last_age, 0.0)
    return last_val, last_t, found


@torch.no_grad()
def compute_causal_physics(inputs, positions, phys_center, phys_scale):
    """GPU-vectorized causal within-window self-calibrated cross-sheet physics views.

    Strictly causal (uses only visible entries at t <= positions[q]), zero vehicle IDs,
    exact permutation equivariance across cells and dual/multi-motors, task-independent.

    Returns:
      anchors:   [B, Q, E, C, 4]  scale-preserving candidate anchors in normalized coords
      amp_scale: [B, Q, E, C]     uncompressed causal amplitude proxy in [1.0, 80.0]
      has_phys:  [B, Q, E, C]     bool mask of physically-coupled transient slots
      phys_feat: [B, Q, E, C, 24] stabilized causal physics & discrepancy diagnostics
    """
    clean = frozen_encoder.m.SystemReadout.permitted_channels(inputs)
    B, T, E, C, _ = clean.shape
    Q = positions.shape[0]
    dev, dtype = clean.device, torch.float32
    exists = inputs["entity_exists"]
    types = inputs["entity_type"]
    ids = enc.field_ids(inputs)
    times_s = inputs["elapsed_seconds"].float()  # [B, T], in [-300, 0]

    vis = clean[..., 1].bool()
    orig = vis & clean[..., 2].bool()
    val_n = clean[..., 0].float()
    age_s = clean[..., 4].float() * 300.0

    c_buf = phys_center.to(device=dev, dtype=dtype)
    s_buf = phys_scale.to(device=dev, dtype=dtype)
    val_p = torch.where(vis & (ids[:, None] >= 0), val_n * s_buf[ids.clamp_min(0)][:, None] + c_buf[ids.clamp_min(0)][:, None], 0.0)

    is_veh = (types == n.VEHICLE) & exists
    is_pack = (types == n.PACK) & exists
    is_motor = (types == n.MOTOR) & exists
    is_cell = (types == n.CELL) & exists
    n_motors = is_motor.sum(dim=1).clamp_min(1).float()  # [B]

    # Single-entity subsystem trajectories [B, T]
    def single(mask_e, ch):
        m = mask_e[:, None, :]
        v_p = torch.where(m, val_p[:, :, :, ch], 0.0).sum(dim=2)
        v_n = torch.where(m, val_n[:, :, :, ch], 0.0).sum(dim=2)
        v_vis = (vis[:, :, :, ch] & m).any(dim=2)
        v_orig = (orig[:, :, :, ch] & m).any(dim=2)
        v_age = torch.where(m & vis[:, :, :, ch], age_s[:, :, :, ch], 0.0).sum(dim=2)
        return v_p, v_n, v_vis, v_orig, v_age

    v_p, v_n, v_vis, v_orig, v_age = single(is_veh, 0)
    V_p, _, V_vis, V_orig, V_age = single(is_pack, 0)
    I_p, I_n, I_vis, I_orig, I_age = single(is_pack, 1)

    # Cell-sum pack voltage proxy (strictly from visible cells!)
    n_cells = is_cell.sum(dim=1).float()  # [B]
    cell_vis_m = vis[:, :, :, 0] & is_cell[:, None, :]
    cell_cnt = cell_vis_m.sum(dim=2).float()  # [B, T]
    cell_sum_V = torch.where(cell_vis_m, val_p[:, :, :, 0], 0.0).sum(dim=2)
    cell_V_ok = (n_cells[:, None] >= 2.0) & (cell_cnt >= (0.5 * n_cells[:, None]).clamp_min(1.0))
    cell_V_est = torch.where(cell_V_ok, (cell_sum_V / cell_cnt.clamp_min(1.0)) * n_cells[:, None], 0.0)

    # Per-motor trajectories [B, T, E] (zeroed outside motor entities -> permutation-equivariant!)
    m_mask = is_motor[:, None, :]
    w_p = torch.where(m_mask, val_p[:, :, :, 0], 0.0)
    w_n = torch.where(m_mask, val_n[:, :, :, 0], 0.0)
    w_vis = vis[:, :, :, 0] & m_mask
    w_orig = orig[:, :, :, 0] & m_mask
    w_age = torch.where(w_vis, age_s[:, :, :, 0], 0.0)

    tau_p = torch.where(m_mask, val_p[:, :, :, 1], 0.0)
    tau_n = torch.where(m_mask, val_n[:, :, :, 1], 0.0)
    tau_vis = vis[:, :, :, 1] & m_mask
    tau_orig = orig[:, :, :, 1] & m_mask
    tau_age = torch.where(tau_vis, age_s[:, :, :, 1], 0.0)

    # Causal prefix mask [Q, T] for t <= positions[q]
    t_grid = torch.arange(T, device=dev)
    causal_qt = t_grid[None, :] <= positions[:, None]  # [Q, T]


    # Guard against charging currents by requiring |I| < 15 A during idle.
    any_motor_moving = (w_vis & (w_p.abs() > 30.0)).any(dim=2)  # [B, T]
    idle_t = I_vis & (I_p.abs() < 15.0) & ((v_vis & (v_p < 0.5)) | (~any_motor_moving & w_vis.any(dim=2)))
    idle_qt = idle_t[:, None, :] & causal_qt[None, :, :]  # [B, Q, T]
    I_aux_med, _, I_aux_cnt = _masked_median_iqr(I_p[:, None, :].expand(B, Q, T), idle_qt, dim=-1)
    I_aux = torch.where(I_aux_cnt >= 2, I_aux_med.clamp(-15.0, 15.0), torch.zeros_like(I_aux_med))  # [B, Q]


    V_q = V_p.index_select(1, positions)
    V_vis_q = V_vis.index_select(1, positions) & (V_q > 50.0)
    V_last, _, V_has_last = _last_before(V_p, V_vis & (V_p > 50.0), V_age, times_s, positions, strict_before=True)
    cV_q = cell_V_est.index_select(1, positions)
    cV_ok_q = cell_V_ok.index_select(1, positions) & (cV_q > 50.0)
    V_eff = torch.where(V_vis_q, V_q, torch.where(V_has_last, V_last, torch.where(cV_ok_q, cV_q, c_buf[PACK_VOLTAGE_ID])))


    v_p_e = v_p[:, :, None]      # [B, T, 1]
    v_vis_e = v_vis[:, :, None]
    v_orig_e = v_orig[:, :, None]
    v_age_e = v_age[:, :, None]
    g_pair_o = w_orig & v_orig_e & (v_p_e > 3.0) & (w_p.abs() > 10.0) & ((w_age - v_age_e).abs() <= 15.0)
    g_pair_v = w_vis & v_vis_e & (v_p_e > 3.0) & (w_p.abs() > 10.0) & ((w_age - v_age_e).abs() <= 20.0)
    g_ratio_raw = (w_p / v_p_e.clamp_min(3.0)).clamp(-500.0, 500.0)  # [B, T, E]
    # Expand to [B, Q, E, T]
    g_ratio_q = g_ratio_raw.permute(0, 2, 1)[:, None].expand(B, Q, E, T)
    g_mo = g_pair_o.permute(0, 2, 1)[:, None] & causal_qt[None, :, None, :]
    g_mv = g_pair_v.permute(0, 2, 1)[:, None] & causal_qt[None, :, None, :]
    g_use = torch.where(g_mo.sum(-1, keepdim=True) >= 2, g_mo, g_mv)
    g_hat, g_iqr, g_cnt = _masked_median_iqr(g_ratio_q, g_use, dim=-1)  # [B, Q, E]
    has_g = (g_cnt >= 2) & (g_hat.abs() > 1.0) & is_motor[:, None, :]
    g_rel = torch.where(has_g, 1.0 / (1.0 + g_iqr / (g_hat.abs() + 1.0)), torch.zeros_like(g_hat))


    v_q = v_p.index_select(1, positions)          # [B, Q]
    v_vis_q = v_vis.index_select(1, positions)    # [B, Q]
    v_age_q = v_age.index_select(1, positions)    # [B, Q]
    I_q = I_p.index_select(1, positions)          # [B, Q]
    I_vis_q = I_vis.index_select(1, positions)    # [B, Q]
    I_age_q = I_age.index_select(1, positions)    # [B, Q]
    dI_q = torch.where(I_vis_q, I_q - I_aux, torch.zeros_like(I_q))  # [B, Q]

    w_q = w_p.index_select(1, positions)          # [B, Q, E]
    w_vis_q = w_vis.index_select(1, positions)    # [B, Q, E]
    w_age_q = w_age.index_select(1, positions)    # [B, Q, E]
    tau_q = tau_p.index_select(1, positions)      # [B, Q, E]
    tau_vis_q = tau_vis.index_select(1, positions)

    w_last_p, w_last_t, w_has_last = _last_before(w_p, w_vis, w_age, times_s, positions, strict_before=True)
    v_last_p, v_last_t, v_has_last = _last_before(v_p, v_vis, v_age, times_s, positions, strict_before=True)
    I_last_p, _, I_has_last = _last_before(I_p, I_vis, I_age, times_s, positions, strict_before=True)
    tau_last_p, _, tau_has_last = _last_before(tau_p, tau_vis, tau_age, times_s, positions, strict_before=True)

    # Kinematic speed & motor_speed anchors (explicit zero-motion handling even if has_g is False)
    veh_stopped = v_vis_q & (v_q < 0.3)
    w_kin_ok = (has_g & v_vis_q[:, :, None]) | (veh_stopped[:, :, None] & is_motor[:, None, :])
    w_kin_p = torch.where(
        veh_stopped[:, :, None],
        torch.zeros_like(w_q),
        torch.where(has_g & v_vis_q[:, :, None], (g_hat * v_q[:, :, None]).clamp(-25000.0, 25000.0), w_last_p),
    )
    w_eff = torch.where(w_vis_q, w_q, torch.where(w_kin_ok, w_kin_p, w_last_p))  # [B, Q, E]
    w_eff_age = torch.where(w_vis_q, w_age_q, torch.where(w_kin_ok, v_age_q[:, :, None], 20.0))

    # Vehicle speed kinematic anchor from motors (reliability-weighted, permutation-invariant!)
    v_from_m = (w_q / torch.where(has_g, g_hat, torch.ones_like(g_hat))).clamp(0.0, 250.0)
    v_m_w = torch.where(has_g & w_vis_q, g_rel.clamp_min(0.05), torch.zeros_like(g_rel))
    v_m_wsum = v_m_w.sum(dim=2)  # [B, Q]
    any_m_vis_q = w_vis_q.any(dim=2)
    all_vis_m_stopped = any_m_vis_q & (~(w_vis_q & (w_q.abs() >= 10.0)).any(dim=2))
    v_kin_ok = (v_m_wsum > 0) | all_vis_m_stopped
    v_kin_p = torch.where(
        all_vis_m_stopped,
        torch.zeros_like(v_last_p),
        torch.where(v_m_wsum > 0, (v_from_m * v_m_w).sum(dim=2) / v_m_wsum.clamp_min(1e-6), v_last_p),
    )


    t_q_s = times_s.index_select(1, positions)  # [B, Q]
    dt_v = (t_q_s - v_age_q - v_last_t).clamp_min(1.0)
    dv_dt = torch.where(v_vis_q & v_has_last, (v_q - v_last_p) / dt_v, torch.zeros_like(v_q)).clamp(-50.0, 50.0)
    dt_w = (t_q_s[:, :, None] - w_eff_age - w_last_t).clamp_min(1.0)
    dw_dt = torch.where((w_vis_q | w_kin_ok) & w_has_last, (w_eff - w_last_p) / dt_w, torch.zeros_like(w_eff)).clamp(-5000.0, 5000.0)
    v_extrap_p = (v_last_p + dv_dt * (t_q_s - v_last_t).clamp(0.0, 60.0)).clamp(0.0, 250.0)


    dI_hist = I_p[:, None, None, :] - I_aux[:, :, None, None]  # [B, Q, 1, T]
    tau_bt = tau_p.permute(0, 2, 1)[:, None].expand(B, Q, E, T)
    w_bt = w_p.permute(0, 2, 1)[:, None].expand(B, Q, E, T)
    I_orig_q = I_orig[:, None, None, :]
    I_vis_h = I_vis[:, None, None, :]
    I_age_h = I_age[:, None, None, :]
    tau_orig_q = tau_orig.permute(0, 2, 1)[:, None]
    tau_vis_h = tau_vis.permute(0, 2, 1)[:, None]
    w_orig_q = w_orig.permute(0, 2, 1)[:, None]
    w_vis_h = w_vis.permute(0, 2, 1)[:, None]
    age_sync_o = ((tau_age.permute(0, 2, 1)[:, None] - I_age_h).abs() <= 15.0) & ((w_age.permute(0, 2, 1)[:, None] - I_age_h).abs() <= 15.0)

    c_mo = tau_orig_q & w_orig_q & I_orig_q & age_sync_o & (w_bt.abs() > 80.0) & (dI_hist.abs() > 3.0) & (tau_bt.abs() > 1.0) & causal_qt[None, :, None, :]
    c_mv = tau_vis_h & w_vis_h & I_vis_h & (w_bt.abs() > 80.0) & (dI_hist.abs() > 3.0) & (tau_bt.abs() > 1.0) & causal_qt[None, :, None, :]
    c_use = torch.where(c_mo.sum(-1, keepdim=True) >= 2, c_mo, c_mv)
    dI_safe = torch.where(dI_hist.abs() > 3.0, dI_hist, torch.ones_like(dI_hist))
    c_samples = ((tau_bt * w_bt) / dI_safe).clamp(-15000.0, 15000.0)
    c_med, c_iqr, c_cnt = _masked_median_iqr(c_samples, c_use, dim=-1)  # [B, Q, E]
    has_c = (c_cnt >= 2) & (c_med.abs() >= 200.0) & is_motor[:, None, :]
    c_fallback = (0.88 * 9.5493 * V_eff / n_motors[:, None])[:, :, None].expand(B, Q, E)
    c_hat = torch.where(has_c, c_med, c_fallback)
    c_rel = torch.where(has_c, 1.0 / (1.0 + c_iqr / (c_med.abs() + 100.0)), torch.full_like(c_med, 0.25))


    k_lo = tau_vis_h & I_vis_h & (dI_hist.abs() > 3.0) & (w_bt.abs() <= 500.0) & causal_qt[None, :, None, :]
    k_all = tau_vis_h & I_vis_h & (dI_hist.abs() > 3.0) & causal_qt[None, :, None, :]
    k_use = torch.where(k_lo.sum(-1, keepdim=True) >= 2, k_lo, k_all)
    k_samples = (tau_bt / dI_safe).clamp(-50.0, 50.0)
    k_hat, _, k_cnt = _masked_median_iqr(k_samples, k_use, dim=-1)
    has_k = (k_cnt >= 2) & is_motor[:, None, :]


    w_sign = torch.where(w_eff >= 0.0, torch.ones_like(w_eff), -torch.ones_like(w_eff))
    dI_qe = dI_q[:, :, None]
    I_vis_qe = I_vis_q[:, :, None]
    moving_m = w_eff.abs() >= 5.0
    tau_pwr_p = torch.where(I_vis_qe & moving_m,
                            (c_hat * dI_qe) / (w_sign * torch.sqrt(w_eff * w_eff + 200.0 * 200.0)),
                            torch.zeros_like(w_eff))
    tau_pwr_tight_p = torch.where(I_vis_qe & moving_m,
                                  (c_hat * dI_qe) / (w_sign * torch.sqrt(w_eff * w_eff + 60.0 * 60.0)),
                                  torch.zeros_like(w_eff))
    tau_stall_p = torch.where(I_vis_qe & has_k, k_hat * dI_qe, torch.zeros_like(w_eff))


    tau_vis_m = tau_vis_q & is_motor[:, None, :]
    tau_sum_all = torch.where(tau_vis_m, tau_q, 0.0).sum(dim=2, keepdim=True)
    tau_cnt_all = tau_vis_m.sum(dim=2, keepdim=True)
    sib_tau_cnt = tau_cnt_all - tau_vis_m.long()
    has_sib_tau = (sib_tau_cnt > 0) & is_motor[:, None, :]
    tau_sib_p = torch.where(has_sib_tau, (tau_sum_all - torch.where(tau_vis_m, tau_q, 0.0)) / sib_tau_cnt.clamp_min(1).float(), tau_last_p)

    w_vis_m = w_vis_q & is_motor[:, None, :]
    w_sum_all = torch.where(w_vis_m, w_q, 0.0).sum(dim=2, keepdim=True)
    w_cnt_all = w_vis_m.sum(dim=2, keepdim=True)
    sib_w_cnt = w_cnt_all - w_vis_m.long()
    has_sib_w = (sib_w_cnt > 0) & is_motor[:, None, :]
    w_sib_p = torch.where(has_sib_w, (w_sum_all - torch.where(w_vis_m, w_q, 0.0)) / sib_w_cnt.clamp_min(1).float(), w_last_p)


    m_pwr_ok = tau_vis_m & (w_vis_q | w_kin_ok) & (c_hat.abs() >= 200.0)
    m_pwr_cnt = m_pwr_ok.sum(dim=2).float()  # [B, Q]
    I_mech_sum = torch.where(m_pwr_ok, (tau_q * w_eff) / torch.where(m_pwr_ok, c_hat, torch.ones_like(c_hat)), 0.0).sum(dim=2)
    I_phys_ok = m_pwr_cnt > 0
    # Scale up symmetrically if 1 of 2 motors is visible
    I_phys_p = torch.where(I_phys_ok, I_aux + I_mech_sum * (n_motors[:, None] / m_pwr_cnt.clamp_min(1.0)), I_last_p).clamp(-1000.0, 1000.0)


    def to_norm(phys, fid, clip=150.0):
        return ((phys - c_buf[fid]) / s_buf[fid]).clamp(-clip, clip)

    anchors = torch.zeros((B, Q, E, C, NUM_ANCHORS), device=dev, dtype=dtype)
    has_phys = torch.zeros((B, Q, E, C), device=dev, dtype=torch.bool)

    # Motor torque: entity=MOTOR, channel=1
    m_e = is_motor[:, None, :]
    anchors[:, :, :, 1, 0] = torch.where(m_e, to_norm(tau_pwr_p, MOTOR_TORQUE_ID), anchors[:, :, :, 1, 0])
    anchors[:, :, :, 1, 1] = torch.where(m_e, to_norm(tau_pwr_tight_p, MOTOR_TORQUE_ID), anchors[:, :, :, 1, 1])
    anchors[:, :, :, 1, 2] = torch.where(m_e, to_norm(tau_stall_p, MOTOR_TORQUE_ID), anchors[:, :, :, 1, 2])
    anchors[:, :, :, 1, 3] = torch.where(m_e, to_norm(tau_sib_p, MOTOR_TORQUE_ID), anchors[:, :, :, 1, 3])
    has_phys[:, :, :, 1] = has_phys[:, :, :, 1] | m_e

    # Motor speed: entity=MOTOR, channel=0
    anchors[:, :, :, 0, 0] = torch.where(m_e, to_norm(w_kin_p, MOTOR_SPEED_ID), anchors[:, :, :, 0, 0])
    anchors[:, :, :, 0, 1] = torch.where(m_e, to_norm(w_last_p, MOTOR_SPEED_ID), anchors[:, :, :, 0, 1])
    anchors[:, :, :, 0, 2] = torch.where(m_e, to_norm(w_sib_p, MOTOR_SPEED_ID), anchors[:, :, :, 0, 2])
    anchors[:, :, :, 0, 3] = torch.where(m_e, to_norm(w_eff, MOTOR_SPEED_ID), anchors[:, :, :, 0, 3])
    has_phys[:, :, :, 0] = has_phys[:, :, :, 0] | m_e

    # Vehicle speed: entity=VEHICLE, channel=0
    v_e = is_veh[:, None, :]
    anchors[:, :, :, 0, 0] = torch.where(v_e, to_norm(v_kin_p, SPEED_ID)[:, :, None], anchors[:, :, :, 0, 0])
    anchors[:, :, :, 0, 1] = torch.where(v_e, to_norm(v_last_p, SPEED_ID)[:, :, None], anchors[:, :, :, 0, 1])
    anchors[:, :, :, 0, 2] = torch.where(v_e, to_norm(v_extrap_p, SPEED_ID)[:, :, None], anchors[:, :, :, 0, 2])
    anchors[:, :, :, 0, 3] = torch.where(v_e, torch.zeros_like(v_kin_p)[:, :, None], anchors[:, :, :, 0, 3])
    has_phys[:, :, :, 0] = has_phys[:, :, :, 0] | v_e

    # Pack current: entity=PACK, channel=1
    p_e = is_pack[:, None, :]
    anchors[:, :, :, 1, 0] = torch.where(p_e, to_norm(I_phys_p, PACK_CURRENT_ID)[:, :, None], anchors[:, :, :, 1, 0])
    anchors[:, :, :, 1, 1] = torch.where(p_e, to_norm(I_last_p, PACK_CURRENT_ID)[:, :, None], anchors[:, :, :, 1, 1])
    anchors[:, :, :, 1, 2] = torch.where(p_e, to_norm(I_aux, PACK_CURRENT_ID)[:, :, None], anchors[:, :, :, 1, 2])
    anchors[:, :, :, 1, 3] = torch.where(p_e, torch.zeros_like(I_phys_p)[:, :, None], anchors[:, :, :, 1, 3])
    has_phys[:, :, :, 1] = has_phys[:, :, :, 1] | p_e


    # Strictly causal std over t <= t_q + max(|anchors|), bounded to [1.0, 80.0].
    vis_all_qt = vis[:, None, :, :, :] & causal_qt[None, :, :, None, None]  # [B, Q, T, E, C]
    cnt_all = vis_all_qt.sum(dim=2).clamp_min(1).float()
    val_all = val_n[:, None, :, :, :]
    mu_all = (val_all * vis_all_qt).sum(dim=2) / cnt_all
    var_all = ((val_all - mu_all[:, :, None]).square() * vis_all_qt).sum(dim=2) / cnt_all
    hist_std = var_all.clamp_min(0.0).sqrt()  # [B, Q, E, C]
    anchor_mag = anchors.abs().amax(dim=-1)   # [B, Q, E, C]
    raw_amp = torch.maximum(hist_std, anchor_mag * 0.5)
    amp_scale = torch.where(has_phys, (1.0 + raw_amp).clamp(1.0, 80.0), torch.ones_like(raw_amp))


    # Broadcast subsystem/motor diagnostics cleanly to [B, Q, E, C]
    bcast_bq = lambda t: t[:, :, None, None].expand(B, Q, E, C)
    bcast_bqe = lambda t: t[:, :, :, None].expand(B, Q, E, C)

    # Use motor-specific diagnostics for motor entities, vehicle/pack averages for pack/vehicle
    g_rel_mean = torch.where(is_motor[:, None, :], g_rel, 0.0).sum(dim=2) / n_motors[:, None]
    c_rel_mean = torch.where(is_motor[:, None, :], c_rel, 0.0).sum(dim=2) / n_motors[:, None]
    w_eff_abs_max = torch.where(is_motor[:, None, :], w_eff.abs(), 0.0).amax(dim=2)
    age_diff_m = (I_age_q[:, :, None] - w_eff_age).abs()
    age_diff_mean = torch.where(is_motor[:, None, :], age_diff_m, 0.0).sum(dim=2) / n_motors[:, None]

    g_rel_slot = torch.where(m_e[..., None], bcast_bqe(g_rel), bcast_bq(g_rel_mean))
    c_rel_slot = torch.where(m_e[..., None], bcast_bqe(c_rel), bcast_bq(c_rel_mean))
    has_g_slot = torch.where(m_e[..., None], bcast_bqe(has_g.float()), bcast_bq(v_kin_ok.float()))
    has_c_slot = torch.where(m_e[..., None], bcast_bqe(has_c.float()), bcast_bq(I_phys_ok.float()))
    has_k_slot = torch.where(m_e[..., None], bcast_bqe(has_k.float()), torch.zeros((B, Q, E, C), device=dev, dtype=dtype))
    has_sib_slot = torch.where(m_e[..., None], bcast_bqe((has_sib_tau | has_sib_w).float()), torch.zeros((B, Q, E, C), device=dev, dtype=dtype))
    w_abs_slot = torch.where(m_e[..., None], bcast_bqe(w_eff.abs()), bcast_bq(w_eff_abs_max))
    age_gap_slot = torch.where(m_e[..., None], bcast_bqe(age_diff_m), bcast_bq(age_diff_mean))
    dw_slot = torch.where(m_e[..., None], bcast_bqe(dw_dt), torch.zeros((B, Q, E, C), device=dev, dtype=dtype))

    zero_motion = ((w_abs_slot < 15.0) | (bcast_bq(v_vis_q) & (bcast_bq(v_q) < 0.5))).float()
    anchor_asinh = torch.asinh(anchors)                                    # 4
    anchor_diff = torch.asinh(anchors - mu_all[..., None])                 # 4
    feats = torch.cat((
        anchor_asinh,                                                      # 0..3
        anchor_diff,                                                       # 4..7
        bcast_bq(I_vis_q.float())[..., None],                              # 8
        torch.where(m_e[..., None], bcast_bqe(w_vis_q.float()), bcast_bq(w_vis_q.any(dim=2).float()))[..., None],  # 9
        bcast_bq(v_vis_q.float())[..., None],                              # 10
        bcast_bq(V_vis_q.float())[..., None],                              # 11
        has_sib_slot[..., None],                                           # 12
        has_g_slot[..., None],                                             # 13
        g_rel_slot[..., None],                                             # 14
        has_c_slot[..., None],                                             # 15
        c_rel_slot[..., None],                                             # 16
        has_k_slot[..., None],                                             # 17
        (age_gap_slot / 30.0).clamp(0.0, 2.0)[..., None],                  # 18
        torch.asinh(bcast_bq(dv_dt) / 5.0)[..., None],                     # 19
        torch.asinh(dw_slot / 500.0)[..., None],                           # 20
        zero_motion[..., None],                                            # 21
        torch.asinh(w_abs_slot / 100.0)[..., None],                        # 22
        torch.asinh(bcast_bq(dI_q) / 10.0)[..., None],                     # 23
    ), dim=-1)
    require(feats.shape[-1] == PHYS_DIM and bool(torch.isfinite(feats).all())
            and bool(torch.isfinite(anchors).all()) and bool(torch.isfinite(amp_scale).all()),
            "Nonfinite causal physics features")
    return anchors, amp_scale, has_phys, feats


@dataclass
class PhysicsHistory:
    decay_gating_state: torch.Tensor      # [B, Q, E, C, 32]
    observations: torch.Tensor   # [B, T, E, 63]
    context: torch.Tensor        # [B, T, 71 + 21] (includes category sequence!)
    statistics: torch.Tensor     # [B, Q, E, C, 167]
    anchors: torch.Tensor        # [B, Q, E, C, 4]
    amp_scale: torch.Tensor      # [B, Q, E, C]
    has_phys: torch.Tensor       # [B, Q, E, C]
    phys_feat: torch.Tensor      # [B, Q, E, C, 24]
    elapsed: torch.Tensor        # [B, T]
    positions: torch.Tensor      # [Q]
    fields: torch.Tensor         # [B, E, C]
    entity_type: torch.Tensor    # [B, E]
    exists: torch.Tensor         # [B, E]


@torch.no_grad()
def prepare_physics_control_history(decay_gating_encoder, inputs, positions, phys_center, phys_scale):

    require(set(inputs) == n.INPUT_KEYS, "physics_control expects only the registered CORAL inputs")
    latent, width_history = fixed_width.prepare_history(decay_gating_encoder.parent, inputs, positions)
    decay_gating_state = decay_gating_encoder.branch(width_history)
    anchors, amp_scale, has_phys, phys_feat = compute_causal_physics(inputs, positions, phys_center, phys_scale)
    cat_seq = _encode_category_sequence(inputs)  # [B, T, 21]
    context_cat = torch.cat((width_history.context, cat_seq), dim=-1)
    history = PhysicsHistory(
        decay_gating_state=decay_gating_state, observations=width_history.observations, context=context_cat,
        statistics=width_history.statistics, anchors=anchors, amp_scale=amp_scale,
        has_phys=has_phys, phys_feat=phys_feat, elapsed=width_history.elapsed,
        positions=positions, fields=width_history.fields, entity_type=inputs["entity_type"], exists=width_history.exists,
    )
    return latent, decay_gating_state, history


class EntityTypedLocal(nn.Module):
    """Entity-type-specific local statistical encoder (eliminates cell/pack/motor channel aliasing)."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(5, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(5, out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, local_stats, entity_type):
        # local_stats: [N, F], entity_type: [N] in 0..4
        w = self.weight[entity_type]
        b = self.bias[entity_type]
        return torch.bmm(local_stats.unsqueeze(1), w).squeeze(1) + b


class ObliviousSplitBlock(nn.Module):
    """Fixed-width GPU-dense differentiable oblivious decision ensemble (16 trees x depth 4).

    Zero dynamic routing, zero scatter-gather batching: executes as dense matmul + einsum.
    """

    def __init__(self, in_dim, out_dim, n_trees=N_TREES, depth=TREE_DEPTH):
        super().__init__()
        self.n_trees, self.depth, self.n_leaves = n_trees, depth, 1 << depth
        self.split_proj = nn.Linear(in_dim, n_trees * depth)
        self.log_temp = nn.Parameter(torch.zeros(n_trees, depth))
        self.leaf_values = nn.Parameter(torch.empty(n_trees, self.n_leaves, out_dim))
        nn.init.normal_(self.leaf_values, std=0.02)

    def forward(self, x):
        # x: [N, in_dim] -> [N, out_dim]
        temp = 0.15 + F.softplus(self.log_temp)  # smooth temperature >= 0.15
        logits = self.split_proj(x).unflatten(-1, (self.n_trees, self.depth)) / temp
        p = torch.sigmoid(logits)  # [N, T, D]
        # Dense outer product across depth D=4 -> [N, T, 16]
        weights = torch.stack((1.0 - p[..., 0], p[..., 0]), dim=-1)  # [N, T, 2]
        for d in range(1, self.depth):
            branch = torch.stack((1.0 - p[..., d], p[..., d]), dim=-1)  # [N, T, 2]
            weights = (weights.unsqueeze(-1) * branch.unsqueeze(-2)).flatten(-2)
        return torch.einsum("ntl,tld->nd", weights, self.leaf_values) / math.sqrt(self.n_trees)


class PhysicsBranch(nn.Module):


    def __init__(self, variant="physics_control_full"):
        super().__init__()
        require(variant in VARIANTS, f"Unknown physics_control variant: {variant}")
        self.variant = variant
        self.decay_gating_proj = nn.Linear(fixed_width.WIDTH, WIDTH)
        self.phys_proj = nn.Linear(PHYS_DIM, WIDTH)
        self.field_emb = nn.Embedding(len(n.FIELDS), WIDTH)
        if variant == "physics_control_phys":
            self.stat_proj = nn.Linear(enc.FEATURE_WIDTH, WIDTH)
            self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        else:
            self.local_typed = EntityTypedLocal(fixed_width.LOCAL_FEATURES, WIDTH)
            self.ctx_proj = nn.Linear(enc.FEATURE_WIDTH - fixed_width.LOCAL_FEATURES, WIDTH)
            # Category-aware causal temporal attention
            self.obs_proj = nn.Linear(n.CHANNELS * n.FLAGS, WIDTH)
            self.tctx_proj = nn.Linear(10 * n.CHANNELS + 1 + CATEGORY_DIM, WIDTH, bias=False)
            self.t_query = nn.Linear(WIDTH, WIDTH, bias=False)
            self.t_key = nn.Linear(WIDTH, WIDTH, bias=False)
            self.t_value = nn.Linear(WIDTH, WIDTH)
            self.log_decay = nn.Parameter(torch.zeros(HEADS))
            self.splits = ObliviousSplitBlock(WIDTH + PHYS_DIM, WIDTH, N_TREES, TREE_DEPTH)
            self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def _pool_category_history(self, history):
        tokens = F.gelu(self.obs_proj(history.observations) + self.tctx_proj(history.context)[:, :, None])
        values = self.t_value(tokens).unflatten(-1, (HEADS, WIDTH // HEADS))
        elapsed, positions = history.elapsed, history.positions
        age = elapsed[:, positions, None] - elapsed[:, None, :]
        past = age >= 0
        anchor_e = self.decay_gating_proj(history.decay_gating_state.mean(dim=-2))  # [B, Q, E, WIDTH]
        q_tok = self.t_query(anchor_e + tokens.index_select(1, positions)).unflatten(-1, (HEADS, WIDTH // HEADS))
        k_tok = self.t_key(tokens).unflatten(-1, (HEADS, WIDTH // HEADS))
        logits = torch.einsum("bqehd,btehd->bqeht", q_tok, k_tok) / math.sqrt(WIDTH // HEADS)
        logits = logits - age[:, :, None, None, :] * F.softplus(self.log_decay)[None, None, None, :, None]
        weights = logits.masked_fill(~past[:, :, None, None, :], -torch.inf).softmax(-1)
        return torch.einsum("bqeht,btehd->bqehd", weights, values).flatten(-2)  # [B, Q, E, WIDTH]

    def forward(self, history):
        B, Q, E, C = history.statistics.shape[:4]
        valid = history.exists[:, None, :, None] & (history.fields[:, None, :, :] >= 0)  # [B, Q, E, C]
        out = history.decay_gating_state.new_zeros((B, Q, E, C, WIDTH))
        b_i, q_i, e_i, c_i = torch.where(valid)
        if not b_i.numel():
            return out

        f_ids = history.fields[b_i, e_i, c_i]
        decay_gating_s = self.decay_gating_proj(history.decay_gating_state[b_i, q_i, e_i, c_i])
        phys_raw = history.phys_feat[b_i, q_i, e_i, c_i]
        phys_s = self.phys_proj(phys_raw)
        f_s = self.field_emb(f_ids)
        stats_s = history.statistics[b_i, q_i, e_i, c_i]

        if self.variant == "physics_control_phys":
            base = decay_gating_s + self.stat_proj(stats_s) + phys_s + f_s
            active_out = self.norm(base + self.mlp(base))
        else:
            e_types = history.entity_type[b_i, e_i].clamp(0, 4)
            loc_s = self.local_typed(stats_s[:, :fixed_width.LOCAL_FEATURES], e_types)
            ctx_s = self.ctx_proj(stats_s[:, fixed_width.LOCAL_FEATURES:])
            temporal = self._pool_category_history(history)[b_i, q_i, e_i]
            base = decay_gating_s + loc_s + ctx_s + phys_s + temporal + f_s
            tree_s = self.splits(torch.cat((base, phys_raw), dim=-1))
            active_out = self.norm(base + tree_s + self.mlp(base + tree_s))

        out[b_i, q_i, e_i, c_i] = active_out
        return out


class PhysicsRecoveryHead(nn.Module):


    def __init__(self):
        super().__init__()
        self.field_emb = nn.Embedding(len(n.FIELDS), 16)
        in_dim = WIDTH + 16 + NUM_ANCHORS + 2
        self.hidden = nn.Linear(in_dim, 32)
        self.out = nn.Linear(32, NUM_ANCHORS + 3)  # 4 anchor logits, raw_beta, raw_zero, raw_delta
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, history, inputs, positions, original):
        flags = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        request = flags[:, positions, ..., 5].bool() & flags[:, positions, ..., 7].bool() & history.exists[:, None, :, None]
        valid = request & (history.fields[:, None, :, :] >= 0)
        b_i, q_i, e_i, c_i = torch.where(valid)
        if not b_i.numel():
            return {"a": original["a"]}

        t_i = positions[q_i]
        old_val = original["a"][b_i, t_i, e_i, c_i]
        old_f32 = old_val.float()
        f_ids = history.fields[b_i, e_i, c_i]
        anc = history.anchors[b_i, q_i, e_i, c_i]              # [N, 4]
        amp = history.amp_scale[b_i, q_i, e_i, c_i]            # [N]
        has_p = history.has_phys[b_i, q_i, e_i, c_i].float()   # [N]

        feat = torch.cat((
            state[b_i, q_i, e_i, c_i],
            self.field_emb(f_ids),
            torch.asinh(anc - old_f32[:, None]),
            torch.asinh(old_f32)[:, None],
            has_p[:, None],
        ), dim=-1)
        params = self.out(F.gelu(self.hidden(feat)))
        anc_w = params[:, :NUM_ANCHORS].softmax(dim=-1)
        y_phys = (anc_w * anc).sum(dim=-1)
        beta = torch.tanh(params[:, NUM_ANCHORS]) * has_p
        # Multiplicative zero-gate active only on transient zero-inflated fields
        g_active = torch.where(
            has_p > 0.5,
            torch.clamp(1.0 + 1.05 * torch.tanh(params[:, NUM_ANCHORS + 1]), 0.0, 1.5),
            torch.ones_like(has_p),
        )
        delta_nl = 0.25 * amp * params[:, NUM_ANCHORS + 2]
        # Exact step-0 check: beta=0, g_active=1, delta_nl=0 -> pred == old_val identically.
        pred_f64 = g_active.double() * (old_val.double() + beta.double() * (y_phys.double() - old_val.double()) + delta_nl.double())
        delta_total = pred_f64 - old_val.double()

        # Scatter delta cleanly into a cloned buffer preserving original dtype & exact untouched slots
        result = original["a"].clone()
        result[b_i, t_i, e_i, c_i] = old_val + delta_total.to(old_val.dtype)
        return {"a": result}


class PhysicsForecastHead(nn.Module):


    def __init__(self):
        super().__init__()
        self.field_emb = nn.Embedding(len(n.FIELDS), 16)
        in_dim = WIDTH + 16 + 2
        self.hidden = nn.Linear(in_dim, 32)
        self.out = nn.Linear(32, 2)  # raw_shrink, raw_delta
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, history, inputs, positions, original):
        valid = history.exists[..., None] & (history.fields >= 0)
        b_i, e_i, c_i = torch.where(valid)
        if not b_i.numel():
            return {"b": original["b"]}

        old_val = original["b"][b_i, e_i, c_i]
        f_ids = history.fields[b_i, e_i, c_i]
        is_tr = history.has_phys[b_i, 0, e_i, c_i].float()
        amp = history.amp_scale[b_i, 0, e_i, c_i].clamp(1.0, 20.0)

        feat = torch.cat((
            state[b_i, 0, e_i, c_i],
            self.field_emb(f_ids),
            torch.asinh(old_val.float())[:, None],
            is_tr[:, None],
        ), dim=-1)
        params = self.out(F.gelu(self.hidden(feat)))
        g_shrink = torch.where(
            is_tr > 0.5,
            torch.clamp(1.0 + 1.05 * torch.tanh(params[:, 0]), 0.0, 1.5),
            torch.ones_like(is_tr),
        )
        delta_nl = 0.25 * amp * params[:, 1]
        pred = g_shrink * old_val + delta_nl.to(old_val.dtype)

        result = original["b"].clone()
        result[b_i, e_i, c_i] = pred
        return {"b": result}


class PhysicsRankingHead(nn.Module):


    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2 * WIDTH))

    def forward(self, state, history, inputs, positions, original, probability_offset):
        cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
        local = state[:, 0, :, :2].flatten(-2)
        raw = F.linear(local, self.weight[None]).squeeze(-1).double()
        delta = raw - (raw * cells).sum(-1, keepdim=True) / cells.sum(-1, keepdim=True).clamp_min(1)
        score = torch.where(cells, original["c"] + delta, 0.0)
        return dict(original, c=score, c_probability=(score + probability_offset).sigmoid().float() * cells)


class PhysicsAdapters(nn.Module):


    def __init__(self, variant="physics_control_full", scaler=None):
        super().__init__()
        self.variant = variant
        centers, scales, avail = scaler_buffers(scaler)
        self.register_buffer("phys_center", centers)
        self.register_buffer("phys_scale", scales)
        self.register_buffer("field_available", avail)
        self.branch = PhysicsBranch(variant)
        self.heads = nn.ModuleDict({"A": PhysicsRecoveryHead(), "B": PhysicsForecastHead(), "C": PhysicsRankingHead()})


class PhysicsSharedEncoder(nn.Module):


    def __init__(self, parent_decay_gating_encoder, additions):
        super().__init__()
        self.parent = parent_decay_gating_encoder
        self.additions = additions
        self.branch = additions.branch

    def forward(self, inputs, positions):
        latent, decay_gating_state, history = prepare_physics_control_history(
            self.parent, inputs, positions, self.additions.phys_center, self.additions.phys_scale
        )
        return latent, decay_gating_state, history, self.branch(history)


class PhysicsTaskModel(nn.Module):
    """End-to-end task wrapper preserving n.INPUT_KEYS contract and optional GPU protocol_base."""

    def __init__(self, parent_decay_gating_task, physics_features, head_physics_control):
        super().__init__()
        self.task = parent_decay_gating_task.task
        self.parent = parent_decay_gating_task
        self.encoder = physics_features
        self.head = head_physics_control

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def _decay_gating_output(self, inputs, base, latent, decay_gating_state, positions):
        if self.task == "B" and base is None:
            base, _ = gpu_protocol_base(inputs, self.encoder.additions.field_available)
        frozen_encoder_old = fixed_width.parent_output(self.parent.parent, inputs, base, latent)
        offset = self.parent.parent.head.offset if self.task == "C" else None
        return self.parent.head(decay_gating_state, inputs, positions, frozen_encoder_old, offset), offset

    def forward(self, inputs, base=None):
        positions = fixed_width.query_positions(inputs, self.task)
        latent, decay_gating_state, history, state = self.encoder(inputs, positions)
        old_decay_gating, offset = self._decay_gating_output(inputs, base, latent, decay_gating_state, positions)
        if self.task == "C":
            return self.head(state, history, inputs, positions, old_decay_gating, offset)
        return self.head(state, history, inputs, positions, old_decay_gating)


def make_bundle(parent_decay_gating_bundle, additions):
    parent_enc = parent_decay_gating_bundle["A"].encoder
    require(all(m.encoder is parent_enc for m in parent_decay_gating_bundle.values()),
            "decay_gating tasks must share one authenticated encoder")
    for model in parent_decay_gating_bundle.values():
        model.requires_grad_(False).eval()
    encoder = PhysicsSharedEncoder(parent_enc, additions)
    return {task: PhysicsTaskModel(parent_decay_gating_bundle[task], encoder, additions.heads[task]) for task in frozen_encoder.TASKS}


def verify_bc_reuse(bundle, inputs):

    pos_b = fixed_width.query_positions(inputs, "B")
    pos_c = fixed_width.query_positions(inputs, "C")
    require(torch.equal(pos_b, pos_c), "B and C query positions must match")
    with torch.no_grad():
        latent, decay_gating_state, history, state = bundle["B"].encoder(inputs, pos_b)
        base, _ = gpu_protocol_base(inputs, bundle["B"].encoder.additions.field_available)
        old_b, _ = bundle["B"]._decay_gating_output(inputs, base, latent, decay_gating_state, pos_b)
        old_c, off_c = bundle["C"]._decay_gating_output(inputs, None, latent, decay_gating_state, pos_c)
        shared_b = bundle["B"].head(state, history, inputs, pos_b, old_b)["b"]
        shared_c = bundle["C"].head(state, history, inputs, pos_c, old_c, off_c)["c"]
        indep_b = bundle["B"](inputs, base)["b"]
        indep_c = bundle["C"](inputs)["c"]
    diff_b = float((shared_b - indep_b).abs().max().item())
    diff_c = float((shared_c - indep_c).abs().max().item())
    require(diff_b == 0.0 and diff_c == 0.0, f"B/C reuse drift detected: B={diff_b}, C={diff_c}")
    return dict(b_max_diff=diff_b, c_max_diff=diff_c, exact_zero_drift=True)
