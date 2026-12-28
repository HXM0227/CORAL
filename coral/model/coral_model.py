#!/usr/bin/env python3
"""Shared component encoder and prediction heads for recovery, forecasting and ranking."""


import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

import physics_features as physics_net
import neural_pipeline as n
from shared_runtime import require


VERSION = "coral"
PARENT_VERSION = "decay_gating"
VARIANT = "coral_forecast"

WIDTH = physics_net.WIDTH                # 48 (lightweight physics branch)
NUM_B_ANCHORS = 6
REGIME_DIM = 12
TOTAL_PHYS_DIM = physics_net.PHYS_DIM + REGIME_DIM  # 16 + 12 = 28


fixed_width = physics_net.fixed_width
enc = physics_net.enc
scaler_buffers = physics_net.scaler_buffers
gpu_protocol_base = physics_net.gpu_protocol_base
PhysicsRecoveryHead = physics_net.PhysicsRecoveryHead

# Field IDs
PACK_VOLTAGE_ID = physics_net.PACK_VOLTAGE_ID
PACK_CURRENT_ID = physics_net.PACK_CURRENT_ID
SOC_ID = n.FIELD_ID["soc"]
TEMP_MAX_ID = n.FIELD_ID["temp_max"]
TEMP_MIN_ID = n.FIELD_ID["temp_min"]
MOTOR_SPEED_ID = physics_net.MOTOR_SPEED_ID
MOTOR_TORQUE_ID = physics_net.MOTOR_TORQUE_ID
SPEED_ID = physics_net.SPEED_ID
CELL_ID = n.FIELD_ID["cell"]
PROBE_ID = n.FIELD_ID["probe"]
CELL_REL_ID = n.FIELD_ID["cell_relative"]
CELL_SPREAD_ID = n.FIELD_ID["cell_spread"]


def _masked_quantiles_gpu(vals, mask):
    """Exact causal masked (q25, q50, q75, count) along the last dimension using GPU sort.

    vals, mask: [..., T]. Returns q25, q50, q75, count of shape [...].
    """
    cnt = mask.sum(dim=-1)
    safe = torch.where(mask, vals, torch.full_like(vals, float("inf")))
    sorted_v, _ = torch.sort(safe, dim=-1)
    T = vals.shape[-1]
    cnt_m1 = (cnt - 1).clamp_min(0)

    def pick(frac):
        pos = cnt_m1.float() * frac
        lo = pos.floor().long().clamp(0, T - 1)
        hi = pos.ceil().long().clamp(0, T - 1)
        w = (pos - lo.float()).to(vals.dtype)
        v_lo = sorted_v.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
        v_hi = sorted_v.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
        out = v_lo + w * (v_hi - v_lo)
        return torch.where(cnt > 0, out, torch.zeros_like(out))

    return pick(0.25), pick(0.50), pick(0.75), cnt


@torch.no_grad()
def compute_causal_b_view(inputs, positions, phys_center, phys_scale, a_phys_feat):
    """GPU-vectorized causal Task B forecast anchors (6) and regime/distribution features (12).

    Strictly causal: every anchor and feature at query positions[q] uses ONLY t <= positions[q].
    Zero entity-ID dependence (permutation-equivariant across cells, probes, and motors).
    """
    raw = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
    B, T, E, C, _ = raw.shape
    Q = len(positions)
    dev = raw.device
    dtype = raw.dtype

    exists = inputs["entity_exists"]                           # [B, E]
    types = inputs["entity_type"]                              # [B, E]
    fields = enc.field_ids(inputs)                             # [B, E, C]
    valid_ec = exists[:, :, None] & (fields >= 0)              # [B, E, C]
    f_safe = fields.clamp_min(0)
    c_buf = phys_center.to(device=dev, dtype=dtype)
    s_buf = phys_scale.to(device=dev, dtype=dtype).clamp_min(1e-6)

    val_n = raw[..., 0]                                        # [B, T, E, C]
    vis = raw[..., 1].bool() & raw[..., 7].bool() & valid_ec[:, None, :, :]
    orig = raw[..., 2].bool() & vis
    deriv = raw[..., 8].bool() & vis
    obs = orig | deriv                                         # Legal non-carried observations
    age_s = torch.where(vis, raw[..., 4] * 300.0, 0.0)
    times_s = inputs["elapsed_seconds"]                        # [B, T] in [-300, 0]

    # Physical values for vehicle-level regime detection
    f_c = c_buf[f_safe]                                        # [B, E, C]
    f_s = s_buf[f_safe]                                        # [B, E, C]
    val_p = val_n * f_s[:, None] + f_c[:, None]                # [B, T, E, C]

    is_veh = (types == n.VEHICLE) & exists
    is_pack = (types == n.PACK) & exists
    is_motor = (types == n.MOTOR) & exists

    # Single-entity vehicle speed & pack current [B, T]
    v_m = is_veh[:, None, :]
    v_p = torch.where(v_m, val_p[:, :, :, 0], 0.0).sum(dim=2)
    v_vis = (vis[:, :, :, 0] & v_m).any(dim=2)

    p_m = is_pack[:, None, :]
    I_p = torch.where(p_m, val_p[:, :, :, 1], 0.0).sum(dim=2)
    I_vis = (vis[:, :, :, 1] & p_m).any(dim=2)
    I_obs = (obs[:, :, :, 1] & p_m).any(dim=2)

    m_m = is_motor[:, None, :]
    w_p = torch.where(m_m, val_p[:, :, :, 0], 0.0)
    w_vis = vis[:, :, :, 0] & m_m
    any_m_moving = (w_vis & (w_p.abs() >= 15.0)).any(dim=2)    # [B, T]
    any_m_vis = w_vis.any(dim=2)

    # Category charge_state: codes[..., 1] (0=missing, 1..4=raw 0..3; GB/T charge_state 1=parked-charge, 2=drive-charge)

    # Also combine physical signature (I_p < -5 A while stationary) so charging detection is 100% robust.
    cat_flags = inputs["category_flags"]                       # [B, T, 3, 4]
    cat_codes = inputs["category_codes"]                       # [B, T, 3]
    chg_vis = cat_flags[:, :, 1, 0].bool()
    chg_code = torch.where(chg_vis, cat_codes[:, :, 1], 0)
    veh_stopped_t = (v_vis & (v_p < 0.5)) | (~v_vis & any_m_vis & ~any_m_moving)
    chg_phys_t = I_vis & (I_p < -5.0) & veh_stopped_t
    chg_code_t = chg_vis & ((chg_code == 2) | (chg_code == 3))
    is_chg_t = chg_code_t | chg_phys_t                         # [B, T]

    # Causal prefix time masks [B, Q, T]
    t_idx = torch.arange(T, device=dev)
    causal_qt = t_idx[None, :] <= positions[:, None]           # [Q, T]
    t_q = times_s.index_select(1, positions)                   # [B, Q]
    dt_bqt = t_q[:, :, None] - times_s[:, None, :]             # [B, Q, T] >= 0 for t <= pos[q]
    win300_bqt = causal_qt[None, :, :]                         # [B, Q, T]
    win60_bqt = win300_bqt & (dt_bqt <= 65.0)                  # Last ~60s
    early_bqt = win300_bqt & (dt_bqt > 65.0)                   # Earlier [t_q-300, t_q-65)


    # 1. is_charging_now & charging_frac_300
    is_chg_now = is_chg_t.index_select(1, positions).to(dtype) # [B, Q]
    chg_frac_300 = (is_chg_t[:, None, :] & win300_bqt).float().sum(-1) / win300_bqt.float().sum(-1).clamp_min(1.0)

    # 2. Continuous stop streak ending at pos[q] (strictly causal)
    # Find latest strictly-moving timestamp t_move <= pos[q]
    moving_t = ~veh_stopped_t
    move_idx = torch.where(moving_t[:, None, :] & win300_bqt, t_idx[None, None, :], -1).max(dim=-1).values  # [B, Q]
    first_t = times_s[:, 0:1]                                  # [B, 1]
    last_move_s = torch.where(
        move_idx >= 0,
        times_s.gather(1, move_idx.clamp_min(0)),
        first_t.expand(B, Q),
    )
    stop_streak_s = torch.where(
        veh_stopped_t.index_select(1, positions),
        (t_q - last_move_s).clamp(0.0, 300.0),
        torch.zeros_like(t_q),
    )
    stop_streak_norm = (stop_streak_s / 300.0).to(dtype)       # [B, Q]

    # 3. Zero/stopped fractions over last 60s and full 300s
    frac_zero_60 = (veh_stopped_t[:, None, :] & win60_bqt).float().sum(-1) / win60_bqt.float().sum(-1).clamp_min(1.0)
    frac_zero_300 = (veh_stopped_t[:, None, :] & win300_bqt).float().sum(-1) / win300_bqt.float().sum(-1).clamp_min(1.0)

    # 4. Speed trend ratio (accelerating vs decelerating) & CV (highway cruise vs urban stop-and-go)
    v_exp = v_p[:, None, :].expand(B, Q, T)
    v_m60 = v_vis[:, None, :] & win60_bqt
    v_mearly = v_vis[:, None, :] & early_bqt
    v_m300 = v_vis[:, None, :] & win300_bqt
    _, v_med60, _, v_c60 = _masked_quantiles_gpu(v_exp, v_m60)
    _, v_med_e, _, v_ce = _masked_quantiles_gpu(v_exp, v_mearly)
    v_q25, v_med300, v_q75, v_c300 = _masked_quantiles_gpu(v_exp, v_m300)
    speed_trend_ratio = torch.where(
        (v_c60 > 0) & (v_ce > 0),
        torch.tanh((v_med60 - v_med_e) / 20.0),
        torch.zeros_like(v_med60),
    )
    speed_cv = torch.where(
        v_c300 >= 2,
        torch.tanh((v_q75 - v_q25).clamp_min(0.0) / (v_med300.abs() + 5.0)),
        torch.zeros_like(v_med300),
    )

    # 5. Joule heating rate I_rms^2 over 300s (drives battery temp_max/temp_min rise!)
    I_m300 = I_obs[:, None, :] & win300_bqt
    I_sq_mean = torch.where(I_m300, I_p[:, None, :].square(), 0.0).sum(-1) / I_m300.float().sum(-1).clamp_min(1.0)
    joule_heat_norm = torch.asinh(I_sq_mean / 2500.0)          # [B, Q]


    idle_I_t = I_vis & (I_p.abs() < 15.0) & veh_stopped_t
    _, I_aux_med, _, I_aux_cnt = _masked_quantiles_gpu(I_p[:, None, :].expand(B, Q, T), idle_I_t[:, None, :] & win300_bqt)
    I_aux_p = torch.where(I_aux_cnt >= 2, I_aux_med.clamp(-15.0, 15.0), torch.zeros_like(I_aux_med))  # [B, Q]


    # Layout [B, E, C, T] for fast parallel GPU sort & reductions
    val_ect = val_n.permute(0, 2, 3, 1)                        # [B, E, C, T]
    obs_ect = obs.permute(0, 2, 3, 1)                          # [B, E, C, T]
    vis_ect = vis.permute(0, 2, 3, 1)                          # [B, E, C, T]
    age_ect = age_s.permute(0, 2, 3, 1)                        # [B, E, C, T]

    # Pre-allocate outputs [B, Q, E, C, ...]
    b_anchors = raw.new_zeros((B, Q, E, C, NUM_B_ANCHORS))
    b_regime = raw.new_zeros((B, Q, E, C, REGIME_DIM))
    b_iqr_scale = raw.new_ones((B, Q, E, C))

    veh_feat_bq = torch.stack((
        is_chg_now, chg_frac_300, stop_streak_norm, frac_zero_60,
        frac_zero_300, speed_trend_ratio, speed_cv, joule_heat_norm,
    ), dim=-1)                                                 # [B, Q, 8]

    # Field group masks [B, E, C]
    is_torque = (fields == MOTOR_TORQUE_ID) & valid_ec
    is_curr = (fields == PACK_CURRENT_ID) & valid_ec
    is_mspeed = (fields == MOTOR_SPEED_ID) & valid_ec
    is_speed = (fields == SPEED_ID) & valid_ec
    is_crel = (fields == CELL_REL_ID) & valid_ec
    is_cspr = (fields == CELL_SPREAD_ID) & valid_ec
    is_temp = ((fields == TEMP_MAX_ID) | (fields == TEMP_MIN_ID)) & valid_ec
    is_soc = (fields == SOC_ID) & valid_ec
    is_volt = ((fields == PACK_VOLTAGE_ID) | (fields == CELL_ID)) & valid_ec
    is_zero_inflated = is_torque | is_curr | is_mspeed | is_speed

    # Physical-zero standardized value for zero-inflated & cell_relative channels [B, E, C]
    zero_std = (0.0 - f_c) / f_s

    # Loop over Q (for Task B, Q=1 -> single vectorized pass! For Task A, Q <= ~4 queried steps!)
    for qi in range(Q):
        p_idx = int(positions[qi].item())
        m300 = obs_ect[:, :, :, :p_idx + 1]                    # [B, E, C, p+1]
        history_values = val_ect[:, :, :, :p_idx + 1]
        vis300 = vis_ect[:, :, :, :p_idx + 1]
        t_sub = times_s[:, :p_idx + 1]                         # [B, p+1]
        dt_sub = times_s[:, p_idx:p_idx + 1] - t_sub           # [B, p+1]

        # 1. Legal causal history mean
        cnt300 = m300.sum(dim=-1)
        hm = torch.where(m300, history_values, 0.0).sum(dim=-1) / cnt300.clamp_min(1).to(dtype)

        # 2. Latest visible value at or before p_idx (allows carried cutoff value, matching protocol)
        t_len = p_idx + 1
        t_arange = torch.arange(t_len, device=dev)[None, None, None, :]
        last_pos = torch.where(vis300, t_arange, -1).max(dim=-1).values
        has_last = last_pos >= 0
        last_v = history_values.gather(-1, last_pos.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        last_v = torch.where(has_last, last_v, hm)

        # 3. Full-history causal quantiles (q25, q50, q75) -> exact L1 median & IQR
        q25, q50, q75, _ = _masked_quantiles_gpu(history_values, m300)
        q25 = torch.where(cnt300 > 0, q25, last_v)
        q50 = torch.where(cnt300 > 0, q50, last_v)
        q75 = torch.where(cnt300 > 0, q75, last_v)
        iqr = (q75 - q25).clamp_min(0.0)

        # 4. Recent-60s causal median & early-240s causal median
        m60 = m300 & (dt_sub <= 65.0)[:, None, None, :]
        _, med60, _, c60 = _masked_quantiles_gpu(history_values, m60)
        med60 = torch.where(c60 > 0, med60, last_v)

        m_early = m300 & (dt_sub > 65.0)[:, None, None, :]
        _, med_e, _, ce = _masked_quantiles_gpu(history_values, m_early)
        has_trend = (c60 > 0) & (ce > 0)
        # Approximate center-to-center time span between recent60 (~-30s) and early240 (~-180s) = 150s
        delta_recent = torch.where(has_trend, med60 - med_e, torch.zeros_like(med60))

        # 5. Anchor 4: physical zero / idle for zero-inflated & cell_relative, else q25 / recent-120s
        I_aux_std = (I_aux_p[:, qi:qi + 1, None] - f_c) / f_s
        anc_zero = torch.where(
            is_curr, I_aux_std,
            torch.where(is_torque | is_mspeed | is_speed | is_crel, zero_std,
                        torch.where(is_cspr, q25, med60)),
        )

        # 6. Anchor 5: domain physics extrapolation at H = +300s
        # - temp_max/temp_min: damped thermal inertia from last_v (clamped to +-0.4 normalized = +-3.2 C)
        temp_extrap = last_v + (0.65 * delta_recent).clamp(-0.4, 0.4)
        # - soc: damped Coulomb/linear extrapolation from last_v (delta_recent over ~150s -> *1.5 over 300s, clamped +-0.45)
        soc_extrap = last_v + (1.40 * delta_recent).clamp(-0.45, 0.45)
        # - pack_voltage / cell: damped voltage trend from med60 (clamped +-0.3)
        volt_extrap = med60 + (0.40 * delta_recent).clamp(-0.3, 0.3)
        # - zero-inflated driving fields: L1 shrinkage midpoint between q50 and physical zero
        drive_extrap = 0.5 * q50 + 0.5 * anc_zero
        # - cell_relative / cell_spread: mild mean-reversion toward idle/q25
        cell_extrap = 0.85 * q50 + 0.15 * anc_zero

        anc_extrap = torch.where(
            is_temp, temp_extrap,
            torch.where(
                is_soc, soc_extrap,
                torch.where(
                    is_volt, volt_extrap,
                    torch.where(is_zero_inflated, drive_extrap,
                                torch.where(is_crel | is_cspr, cell_extrap, last_v)),
                ),
            ),
        )

        # Assemble 6 anchors [B, E, C, 6]
        b_anchors[:, qi] = torch.stack((hm, last_v, med60, q50, anc_zero, anc_extrap), dim=-1)
        b_anchors[:, qi] = torch.where(valid_ec[..., None], b_anchors[:, qi], 0.0)

        # Assemble 12 regime & distribution features [B, E, C, 12]
        vf = veh_feat_bq[:, qi, None, None, :].expand(B, E, C, 8)
        dist_f = torch.stack((
            torch.asinh(q50 - hm),
            torch.asinh(med60 - q50),
            torch.asinh(last_v - hm),
            torch.asinh(iqr),
        ), dim=-1)
        b_regime[:, qi] = torch.where(valid_ec[..., None], torch.cat((vf, dist_f), dim=-1), 0.0)

        # Residual amplitude scale per field: fine on slow fields, wide on transient fields
        b_iqr_scale[:, qi] = torch.where(
            is_zero_inflated,
            iqr.clamp(0.5, 10.0),
            torch.where(is_crel | is_cspr, iqr.clamp(0.25, 4.0), iqr.clamp(0.05, 1.0)),
        )

    return b_anchors, b_regime, b_iqr_scale


@dataclass
class CoralHistory:
    decay_gating_state: torch.Tensor      # [B, Q, E, C, 32]
    statistics: torch.Tensor     # [B, Q, E, C, 165]
    a_anchors: torch.Tensor
    a_amp_scale: torch.Tensor
    has_phys: torch.Tensor       # [B, Q, E, C] bool (transient powertrain fields)
    b_anchors: torch.Tensor
    b_regime: torch.Tensor
    b_amp_scale: torch.Tensor
    phys_all: torch.Tensor
    fields: torch.Tensor         # [B, E, C]
    exists: torch.Tensor         # [B, E]


@torch.no_grad()
def prepare_coral_history(decay_gating_encoder, inputs, positions, phys_center, phys_scale):

    require(set(inputs) == n.INPUT_KEYS, "coral expects only the registered CORAL inputs")
    latent, width_history = fixed_width.prepare_history(decay_gating_encoder.parent, inputs, positions)
    decay_gating_state = decay_gating_encoder.branch(width_history)
    a_anc, a_amp, has_phys, a_phys_feat = physics_net.compute_causal_physics(inputs, positions, phys_center, phys_scale)
    b_anc, b_regime, b_amp = compute_causal_b_view(inputs, positions, phys_center, phys_scale, a_phys_feat)
    phys_all = torch.cat((a_phys_feat, b_regime), dim=-1)      # [B, Q, E, C, 28]
    history = CoralHistory(
        decay_gating_state=decay_gating_state, statistics=width_history.statistics,
        a_anchors=a_anc, a_amp_scale=a_amp, has_phys=has_phys,
        b_anchors=b_anc, b_regime=b_regime, b_amp_scale=b_amp,
        phys_all=phys_all, fields=width_history.fields, exists=width_history.exists,
    )
    return latent, decay_gating_state, history


class CoralBranch(nn.Module):
    """Lightweight task-independent shared representation branch (~21.4K params)."""

    def __init__(self):
        super().__init__()
        self.decay_gating_proj = nn.Linear(fixed_width.WIDTH, WIDTH)
        self.stat_proj = nn.Linear(enc.FEATURE_WIDTH, WIDTH)
        self.phys_proj = nn.Linear(TOTAL_PHYS_DIM, WIDTH)
        self.field_emb = nn.Embedding(len(n.FIELDS), WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, history):
        B, Q, E, C = history.statistics.shape[:4]
        valid = history.exists[:, None, :, None] & (history.fields[:, None, :, :] >= 0)
        out = history.decay_gating_state.new_zeros((B, Q, E, C, WIDTH))
        b_i, q_i, e_i, c_i = torch.where(valid)
        if not b_i.numel():
            return out
        f_ids = history.fields[b_i, e_i, c_i]
        base = (
            self.decay_gating_proj(history.decay_gating_state[b_i, q_i, e_i, c_i])
            + self.stat_proj(history.statistics[b_i, q_i, e_i, c_i])
            + self.phys_proj(history.phys_all[b_i, q_i, e_i, c_i])
            + self.field_emb(f_ids)
        )
        out[b_i, q_i, e_i, c_i] = self.norm(base + self.mlp(base))
        return out


class CoralRecoveryHead(PhysicsRecoveryHead):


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
        anc = history.a_anchors[b_i, q_i, e_i, c_i]            # [N, 4]
        amp = history.a_amp_scale[b_i, q_i, e_i, c_i]          # [N]
        has_p = history.has_phys[b_i, q_i, e_i, c_i].float()   # [N]

        feat = torch.cat((
            state[b_i, q_i, e_i, c_i],
            self.field_emb(f_ids),
            torch.asinh(anc - old_f32[:, None]),
            torch.asinh(old_f32)[:, None],
            has_p[:, None],
        ), dim=-1)
        params = self.out(F.gelu(self.hidden(feat)))
        anc_w = params[:, :physics_net.NUM_ANCHORS].softmax(dim=-1)
        y_phys = (anc_w * anc).sum(dim=-1)
        beta = torch.tanh(params[:, physics_net.NUM_ANCHORS]) * has_p
        g_active = torch.where(
            has_p > 0.5,
            torch.clamp(1.0 + 1.05 * torch.tanh(params[:, physics_net.NUM_ANCHORS + 1]), 0.0, 1.5),
            torch.ones_like(has_p),
        )
        delta_nl = 0.25 * amp * params[:, physics_net.NUM_ANCHORS + 2]
        pred_f64 = g_active.double() * (old_val.double() + beta.double() * (y_phys.double() - old_val.double()) + delta_nl.double())
        delta_total = pred_f64 - old_val.double()

        result = original["a"].clone()
        result[b_i, t_i, e_i, c_i] = old_val + delta_total.to(old_val.dtype)
        return {"a": result}


class CoralForecastHead(nn.Module):


    def __init__(self):
        super().__init__()
        self.field_emb = nn.Embedding(len(n.FIELDS), 16)
        in_dim = WIDTH + 16 + NUM_B_ANCHORS + 1 + REGIME_DIM + 1  # 48+16+6+1+12+1 = 84
        self.hidden = nn.Linear(in_dim, 48)
        self.out = nn.Linear(48, NUM_B_ANCHORS + 3)  # 6 anchor logits, alpha, raw_shrink, raw_delta
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, history, inputs, positions, original):
        valid = history.exists[..., None] & (history.fields >= 0)
        b_i, e_i, c_i = torch.where(valid)
        if not b_i.numel():
            return {"b": original["b"]}

        old_val = original["b"][b_i, e_i, c_i]
        old_f32 = old_val.float()
        f_ids = history.fields[b_i, e_i, c_i]
        b_anc = history.b_anchors[b_i, 0, e_i, c_i]            # [N, 6]
        b_reg = history.b_regime[b_i, 0, e_i, c_i]             # [N, 12]
        amp = history.b_amp_scale[b_i, 0, e_i, c_i]            # [N]
        is_tr = history.has_phys[b_i, 0, e_i, c_i].float()     # [N]

        feat = torch.cat((
            state[b_i, 0, e_i, c_i],
            self.field_emb(f_ids),
            torch.asinh(b_anc - old_f32[:, None]),
            torch.asinh(old_f32)[:, None],
            b_reg,
            is_tr[:, None],
        ), dim=-1)
        params = self.out(F.gelu(self.hidden(feat)))
        anc_w = params[:, :NUM_B_ANCHORS].softmax(dim=-1)
        y_anc = (anc_w * b_anc).sum(dim=-1)
        # Allow full mixing (0..1) on EVERY field (temp_max/temp_min can jump directly to last/extrap!)
        alpha = torch.tanh(params[:, NUM_B_ANCHORS])
        g_shrink = torch.where(
            is_tr > 0.5,
            torch.clamp(1.0 + 1.05 * torch.tanh(params[:, NUM_B_ANCHORS + 1]), 0.0, 1.5),
            torch.ones_like(is_tr),
        )
        delta_nl = 0.25 * amp * params[:, NUM_B_ANCHORS + 2]
        pred_f64 = g_shrink.double() * (old_val.double() + alpha.double() * (y_anc.double() - old_val.double()) + delta_nl.double())

        result = original["b"].clone()
        result[b_i, e_i, c_i] = old_val + (pred_f64 - old_val.double()).to(old_val.dtype)
        return {"b": result}


class FrozenCoralRankingHead(nn.Module):


    def forward(self, state, history, inputs, positions, original, probability_offset):
        return original


class CoralAdapters(nn.Module):


    def __init__(self, scaler=None):
        super().__init__()
        self.variant = VARIANT
        centers, scales, avail = scaler_buffers(scaler)
        self.register_buffer("phys_center", centers)
        self.register_buffer("phys_scale", scales)
        self.register_buffer("field_available", avail)
        self.branch = CoralBranch()
        self.heads = nn.ModuleDict({"A": CoralRecoveryHead(), "B": CoralForecastHead(), "C": FrozenCoralRankingHead()})


class CoralSharedEncoder(nn.Module):


    def __init__(self, parent_decay_gating_encoder, additions):
        super().__init__()
        self.parent = parent_decay_gating_encoder
        self.additions = additions
        self.branch = additions.branch

    def forward(self, inputs, positions):
        latent, decay_gating_state, history = prepare_coral_history(
            self.parent, inputs, positions, self.additions.phys_center, self.additions.phys_scale
        )
        return latent, decay_gating_state, history, self.branch(history)


class CoralTaskModel(nn.Module):


    def __init__(self, parent_decay_gating_task, encoder, head, task):
        super().__init__()
        self.parent = parent_decay_gating_task
        self.encoder = encoder
        self.head = head
        self.task = task

    def forward(self, inputs, base=None):
        positions = fixed_width.query_positions(inputs, self.task)
        latent, decay_gating_state, history, state = self.encoder(inputs, positions)
        if base is None and self.task == "B":
            base, _ = gpu_protocol_base(inputs, self.encoder.additions.field_available)
        frozen_encoder_old = fixed_width.parent_output(self.parent.parent, inputs, base, latent)
        offset = self.parent.parent.head.offset if self.task == "C" else None
        old_decay_gating = self.parent.head(decay_gating_state, inputs, positions, frozen_encoder_old, offset)
        if self.task == "C":
            return self.head(state, history, inputs, positions, old_decay_gating, offset)
        return self.head(state, history, inputs, positions, old_decay_gating)


def make_bundle(parent_decay_gating_bundle, additions):
    shared_enc = CoralSharedEncoder(parent_decay_gating_bundle["A"].encoder, additions)
    return {t: CoralTaskModel(parent_decay_gating_bundle[t], shared_enc, additions.heads[t], t) for t in ("A", "B", "C")}


@torch.no_grad()
def verify_bc_reuse(bundle, inputs):
    """Verify B and C share the exact same encoder pass with zero numerical drift."""
    dev = next(bundle["B"].parameters()).device
    inputs = {k: val.to(dev) for k, val in inputs.items()}
    enc_b = bundle["B"].encoder
    require(enc_b is bundle["C"].encoder and enc_b is bundle["A"].encoder,
            "coral A/B/C do not share one encoder object")
    pos = fixed_width.query_positions(inputs, "B")
    latent, decay_gating_s, hist, state = enc_b(inputs, pos)
    base, _ = gpu_protocol_base(inputs, enc_b.additions.field_available)

    out_b_sep = bundle["B"](inputs, base=base)["b"]
    frozen_encoder_b = fixed_width.parent_output(bundle["B"].parent.parent, inputs, base, latent)
    decay_gating_b = bundle["B"].parent.head(decay_gating_s, inputs, pos, frozen_encoder_b, None)
    out_b_shared = bundle["B"].head(state, hist, inputs, pos, decay_gating_b)["b"]

    out_c_sep = bundle["C"](inputs)["c"]
    frozen_encoder_c = fixed_width.parent_output(bundle["C"].parent.parent, inputs, None, latent)
    off = bundle["C"].parent.parent.head.offset
    decay_gating_c = bundle["C"].parent.head(decay_gating_s, inputs, pos, frozen_encoder_c, off)
    out_c_shared = bundle["C"].head(state, hist, inputs, pos, decay_gating_c, off)["c"]

    b_diff = float((out_b_sep - out_b_shared).abs().max().item())
    c_diff = float((out_c_sep - out_c_shared).abs().max().item())
    require(b_diff == 0.0 and c_diff == 0.0, f"B/C reuse drift: B={b_diff}, C={c_diff}")
    return {"b_max_diff": b_diff, "c_max_diff": c_diff, "exact_zero_drift": True}
