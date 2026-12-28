#!/usr/bin/env python3
"""Generate controlled changes to input windows for robustness experiments."""


import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
import hashlib
import sampling_keys as sampling
import math

import numpy as np
import torch

import statistical_baselines as b
import neural_pipeline as n
import preprocess as f
import physics_features as physics_net


VERSION = "CORAL-ROBUSTNESS-perturb"


# Represents realistic unquarantined engineering-unit sentinel codes when quality gates are bypassed.
SENTINEL_PHYSICAL = {
    "pack_voltage": 0.0,        # unverified zero-voltage sentinel (line 174)
    "pack_current": 5553.5,     # 0xFFFF -> 65535*0.1 - 1000 A (GB/T 32960 current offset)
    "soc": 255.0,               # 0xFF raw SOC code
    "speed": 6553.5,            # 0xFFFF * 0.1 km/h
    "motor_speed": 45535.0,     # 0xFFFF - 20000 rpm (GB/T 32960 motor speed offset)
    "motor_torque": 65.535,
    "temp_max": 215.0,          # 0xFF - 40 degC (line 172)
    "temp_min": 215.0,          # 0xFF - 40 degC (line 172)
    "cell": 65.535,             # 0xFFFF * 0.001 V (line 182)
    "probe": 215.0,             # 0xFF - 40 degC
}

# Empirical p90 injection rate from quality_summary.csv (scalar p90=0.95%, motor p90=1.27%).
DEFAULT_SENTINEL_RATE = 0.01
DEFAULT_PARTIAL_FRAME_RATE = 0.10
DEFAULT_PARTIAL_TAIL_FRAC = 0.30

BURST_WIDTHS_A = (0, 30, 60, 120, 240, 300)
BURST_WIDTHS_B = (0, 30, 60, 120, 240, 300)
BURST_WIDTHS_C = (0, 30, 60, 120, 240)
STORAGE_STRIDES = (1, 2, 4)


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    part: str
    group: str           # e.g. "burst_speed", "burst_motor_torque", "dirty_sentinel", ...
    task: str            # "A" | "B" | "C"
    kind: str            # perturbation operator kind
    param: str           # human-readable parameter (e.g. "0", "30", "gated", "ungated", "2x")
    target_fields: tuple # empty tuple means all qualified fields for task
    dual_motor_only: bool = False
    window_sec: int = 0
    stride: int = 1
    gate_on: bool = True
    drop_motor_idx: int = -1
    rate: float = 0.0
    tail_frac: float = 0.0


def build_robustness_scenarios(include_outages=True, include_filtering=True):

    specs = []
    if include_outages:
        # 1. Task A escalating burst blackouts on three cross-table coupled fields (fixed t=-1 target!)
        for fld in ("speed", "motor_torque", "pack_current"):
            for w in BURST_WIDTHS_A:
                specs.append(ScenarioSpec(
                    name=f"outages_A_burst_{fld}_w{w:03d}", part="OUTAGES", group=f"burst_{fld}_A",
                    task="A", kind="field_burst", param=f"{w}s", target_fields=(fld,), window_sec=w,
                ))
        # 2. Task A whole-motor-table outage (Table 2: motor_speed + motor_torque erased together)
        for w in BURST_WIDTHS_A:
            specs.append(ScenarioSpec(
                name=f"outages_A_motor_table_w{w:03d}", part="OUTAGES", group="motor_table_A",
                task="A", kind="motor_table_burst", param=f"{w}s",
                target_fields=("motor_speed", "motor_torque"), window_sec=w,
            ))
        # 3. Task B whole-motor-table outage (H300 forecast under Table 2 blackout)
        for w in BURST_WIDTHS_B:
            specs.append(ScenarioSpec(
                name=f"outages_B_motor_table_w{w:03d}", part="OUTAGES", group="motor_table_B",
                task="B", kind="motor_table_burst", param=f"{w}s",
                target_fields=(), window_sec=w,
            ))
        # 4. Task C cell-array tail blackout (H300 low-voltage ranking under Table 3 tail outage)
        for w in BURST_WIDTHS_C:
            specs.append(ScenarioSpec(
                name=f"outages_C_cell_tail_w{w:03d}", part="OUTAGES", group="cell_tail_C",
                task="C", kind="cell_tail_burst", param=f"{w}s",
                target_fields=("low_voltage_ranking",), window_sec=w,
            ))
        # 5. Dual-motor single-motor complete drop (drop motor #2 across [-300, 0]; keep motor #1)
        specs.append(ScenarioSpec(
            name="outages_A_dual_motor_w000", part="OUTAGES", group="dual_motor_drop_A",
            task="A", kind="dual_motor_drop", param="0s",
            target_fields=("motor_speed", "motor_torque"), dual_motor_only=True,
            window_sec=0, drop_motor_idx=1,
        ))
        specs.append(ScenarioSpec(
            name="outages_A_dual_motor_w300", part="OUTAGES", group="dual_motor_drop_A",
            task="A", kind="dual_motor_drop", param="300s",
            target_fields=("motor_speed", "motor_torque"), dual_motor_only=True,
            window_sec=300, drop_motor_idx=1,
        ))
        specs.append(ScenarioSpec(
            name="outages_B_dual_motor_w000", part="OUTAGES", group="dual_motor_drop_B",
            task="B", kind="dual_motor_drop", param="0s",
            target_fields=("motor_speed", "motor_torque"), dual_motor_only=True,
            window_sec=0, drop_motor_idx=1,
        ))
        specs.append(ScenarioSpec(
            name="outages_B_dual_motor_w300", part="OUTAGES", group="dual_motor_drop_B",
            task="B", kind="dual_motor_drop", param="300s",
            target_fields=("motor_speed", "motor_torque"), dual_motor_only=True,
            window_sec=300, drop_motor_idx=1,
        ))
        # 6. Multi-rate asynchronous storage-table throttling (Table 3 1x / 2x / 4x)
        for stride in STORAGE_STRIDES:
            specs.append(ScenarioSpec(
                name=f"outages_B_storage_stride_{stride}x", part="OUTAGES", group="storage_throttle_B",
                task="B", kind="storage_throttle", param=f"{stride}x",
                target_fields=(), stride=stride,
            ))
            specs.append(ScenarioSpec(
                name=f"outages_C_storage_stride_{stride}x", part="OUTAGES", group="storage_throttle_C",
                task="C", kind="storage_throttle", param=f"{stride}x",
                target_fields=("low_voltage_ranking",), stride=stride,
            ))

    if include_filtering:

        for task in ("A", "B", "C"):
            tf = ("low_voltage_ranking",) if task == "C" else ()
            for gate_on in (True, False):
                tag = "gated" if gate_on else "ungated"
                specs.append(ScenarioSpec(
                    name=f"filtering_{task}_sentinel_{tag}", part="FILTERING", group=f"dirty_sentinel_{task}",
                    task=task, kind="dirty_sentinel", param=tag, target_fields=tf,
                    gate_on=gate_on, rate=DEFAULT_SENTINEL_RATE,
                ))
        # 2. Dual-motor per-entity (time, motor_id) vs naive single-motor averaging
        for task in ("A", "B"):
            for gate_on in (True, False):
                tag = "per_entity" if gate_on else "merged_avg"
                specs.append(ScenarioSpec(
                    name=f"filtering_{task}_dual_motor_{tag}", part="FILTERING", group=f"dirty_dual_motor_{task}",
                    task=task, kind="dirty_dual_motor", param=tag,
                    target_fields=("motor_speed", "motor_torque"),
                    dual_motor_only=True, gate_on=gate_on,
                ))

        for task in ("A", "B", "C"):
            tf = ("low_voltage_ranking",) if task == "C" else ("cell", "cell_relative", "cell_spread", "pack_voltage")
            for gate_on in (True, False):
                tag = "gated" if gate_on else "ungated_zero"
                specs.append(ScenarioSpec(
                    name=f"filtering_{task}_partial_cell_{tag}", part="FILTERING", group=f"dirty_partial_cell_{task}",
                    task=task, kind="dirty_partial_cell", param=tag, target_fields=tf,
                    gate_on=gate_on, rate=DEFAULT_PARTIAL_FRAME_RATE, tail_frac=DEFAULT_PARTIAL_TAIL_FRAC,
                ))
    return specs


def _window_seed(window_id, salt=""):
    return int(hashlib.sha256(f"{window_id}:{salt}".encode("utf-8")).hexdigest()[:8], 16)


def _field_group_cols(ep, field):
    """Locate (group_name, [col_indices]) for a registered raw field in an episode."""
    has_motor = "motor_values" in ep
    if field == "cell":
        return "cell", list(range(ep["cell_values"].shape[1]))
    if field == "probe":
        return "probe", list(range(ep["probe_values"].shape[1]))
    if field in f.MOTOR_FIELDS:
        if has_motor:
            nm = len(ep["motor_ids"])
            offset = f.MOTOR_FIELDS.index(field)
            return "motor", list(range(offset, nm * 2, 2))
        return "scalar", [f.SCALAR_NAMES.index(field)]
    if field in f.SCALAR_NAMES:
        return "scalar", [f.SCALAR_NAMES.index(field)]
    return None, []


def _propagate_raw_index_closure(groups, masks, active):
    """Propagate any masked raw observation to all forward carried copies (exact preprocess rule)."""
    for g in active:
        idx = groups[g]["raw_index"]
        for j in range(idx.shape[1]):
            hidden = idx[:, j][masks[g][:, j] & (idx[:, j] >= 0)]
            if len(hidden):
                masks[g][:, j] |= np.isin(idx[:, j], hidden)


def _apply_derived_closures(ep, groups, masks, pack_voltage_policy):
    """Apply exact probe->temp and cell->pack_voltage closures matching preprocess.make_input."""
    direct = str(ep["pack_voltage_dependency"]) == "direct"
    if direct:
        primary_pack_hidden = masks["scalar"][:, f.SCALAR_NAMES.index("pack_voltage")].copy()
        masks["cell"][primary_pack_hidden] = True
    active = f.groups_for(ep)
    _propagate_raw_index_closure(groups, masks, active)
    if np.any(masks["probe"]):
        rows = masks["probe"].any(axis=1)
        for name in ("temp_max", "temp_min"):
            masks["scalar"][rows, f.SCALAR_NAMES.index(name)] = True
    cell_hidden_rows = masks["cell"].any(axis=1)
    if direct or pack_voltage_policy == "remove":
        masks["scalar"][cell_hidden_rows, f.SCALAR_NAMES.index("pack_voltage")] = True
    # Close carried copies of newly masked scalar summaries/pack_voltage
    idx = groups["scalar"]["raw_index"]
    for j in range(idx.shape[1]):
        hidden = idx[:, j][masks["scalar"][:, j] & (idx[:, j] >= 0)]
        if len(hidden):
            masks["scalar"][:, j] |= np.isin(idx[:, j], hidden)


def _causal_recarry_group(grp, keep_orig_mask, grid_ns):


    t_len, n_cols = grp["values"].shape
    new_vals = np.full((t_len, n_cols), np.nan, np.float32)
    new_vis = np.zeros((t_len, n_cols), bool)
    new_orig = np.zeros((t_len, n_cols), bool)
    new_carry = np.zeros((t_len, n_cols), bool)
    new_age = np.full((t_len, n_cols), -1.0, np.float32)
    new_ridx = np.full((t_len, n_cols), -1, np.int64)

    for j in range(n_cols):
        last_val = np.nan
        last_t_ns = -1
        last_ridx = -1
        has_last = False
        for t in range(t_len):
            if keep_orig_mask[t, j] and grp["original"][t, j] and grp["visible"][t, j]:
                val = float(grp["values"][t, j])
                age_s = float(grp["age_seconds"][t, j])
                obs_t_ns = int(grid_ns[t]) - int(round(age_s * 1e9))
                new_vals[t, j] = val
                new_vis[t, j] = True
                new_orig[t, j] = True
                new_carry[t, j] = False
                new_age[t, j] = age_s
                new_ridx[t, j] = int(grp["raw_index"][t, j])
                last_val, last_t_ns, last_ridx, has_last = val, obs_t_ns, int(grp["raw_index"][t, j]), True
            elif t == 0 and keep_orig_mask[0, j] and grp["carried"][0, j] and grp["visible"][0, j]:
                val = float(grp["values"][0, j])
                age_s = float(grp["age_seconds"][0, j])
                obs_t_ns = int(grid_ns[0]) - int(round(age_s * 1e9))
                new_vals[0, j] = val
                new_vis[0, j] = True
                new_orig[0, j] = False
                new_carry[0, j] = True
                new_age[0, j] = age_s
                new_ridx[0, j] = int(grp["raw_index"][0, j])
                last_val, last_t_ns, last_ridx, has_last = val, obs_t_ns, int(grp["raw_index"][0, j]), True
            elif has_last:
                new_vals[t, j] = last_val
                new_vis[t, j] = True
                new_orig[t, j] = False
                new_carry[t, j] = True
                new_age[t, j] = float((int(grid_ns[t]) - last_t_ns) / 1e9)
                new_ridx[t, j] = last_ridx

    return {
        "values": new_vals, "visible": new_vis, "original": new_orig,
        "carried": new_carry, "age_seconds": new_age, "raw_index": new_ridx,
    }


def _clone_groups(groups):
    return {
        g: ({k: v.copy() for k, v in val.items()} if isinstance(val, dict) else val.copy())
        for g, val in groups.items()
    }


def _finalize_allowed(ep, grid, groups, masks, artificial_masks, scaler, *, override_phys=None):


    active = f.groups_for(ep)
    inputs = {"elapsed_seconds": ((grid - grid[-1]) / 1e9).astype(np.float32)}
    inputs["cell_exists"] = np.ones(ep["cell_values"].shape[1], bool)
    inputs["probe_exists"] = np.ones(ep["probe_values"].shape[1], bool)
    if "motor" in groups:
        inputs["motor_exists"] = np.ones(len(ep["motor_ids"]), bool)

    phys_for_derived = {}
    for g in active:
        a = groups[g]
        phys_vals = override_phys[g] if (override_phys is not None and g in override_phys) else a["values"]
        phys_for_derived[g] = phys_vals
        visible = a["visible"] & ~masks[g]
        if g == "scalar":
            visible &= np.array([scaler["fields"][name]["available"] for name in f.SCALAR_NAMES])[None, :]
        elif g == "motor":
            visible &= np.tile([scaler["fields"][name]["available"] for name in f.MOTOR_FIELDS], len(ep["motor_ids"]))[None, :]
        elif g in {"cell", "probe"} and not scaler["fields"][g]["available"]:
            visible[:] = False
        art_m = artificial_masks[g]
        inputs[f"{g}_visible"] = visible
        inputs[f"{g}_original"] = a["original"] & visible
        inputs[f"{g}_carried"] = a["carried"] & visible
        inputs[f"{g}_age_seconds"] = np.where(visible, a["age_seconds"], -1.0).astype(np.float32)
        inputs[f"{g}_artificial_mask"] = art_m
        inputs[f"{g}_unavailable"] = ~visible & ~art_m
        if g == "scalar":
            vals = np.zeros(phys_vals.shape, np.float32)
            for j, name in enumerate(f.SCALAR_NAMES):
                vals[:, j] = f.normalize(phys_vals[:, j], visible[:, j], scaler["fields"][name])
        elif g == "motor":
            vals = np.zeros(phys_vals.shape, np.float32)
            for j in range(vals.shape[1]):
                name = f.MOTOR_FIELDS[j % len(f.MOTOR_FIELDS)]
                vals[:, j] = f.normalize(phys_vals[:, j], visible[:, j], scaler["fields"][name])
        elif g == "category":
            vals = np.where(visible, phys_vals, -1).astype(np.int32)
        else:
            vals = f.normalize(phys_vals, visible, scaler["fields"][g])
        inputs[f"{g}_values"] = vals

    # Recompute derived features STRICTLY on post-perturbation visible observations (zero leakage!)
    cell = phys_for_derived["cell"]
    cm = inputs["cell_visible"]
    relative = np.zeros(cell.shape, np.float32)
    spread = np.zeros(len(grid), np.float32)
    spread_valid = cm.sum(axis=1) >= 2
    for i in range(len(grid)):
        if cm[i].any():
            relative[i, cm[i]] = cell[i, cm[i]] - np.median(cell[i, cm[i]])
        if spread_valid[i]:
            spread[i] = np.ptp(cell[i, cm[i]])
    inputs["cell_relative"] = f.normalize(relative, cm, scaler["fields"]["cell_relative"])
    inputs["cell_spread"] = f.normalize(spread, spread_valid, scaler["fields"]["cell_spread"])
    inputs["cell_spread_visible"] = spread_valid

    probe, pm = phys_for_derived["probe"], inputs["probe_visible"]
    count = pm.sum(axis=1)
    mean = np.divide(np.where(pm, probe, 0.0).sum(axis=1), count, out=np.zeros(len(grid), np.float32), where=count > 0)
    inputs["probe_mean"] = f.normalize(mean, count > 0, scaler["fields"]["probe_mean"])
    inputs["probe_mean_visible"] = count > 0
    return inputs


def _statistical_from_allowed(allowed, task, example):
    """Recompute exact statistical reference predictions strictly from perturbed `allowed` inputs."""
    t_len, ne = example["inputs"]["x"].shape[:2]
    layout = example["layout"]
    if task == "C":
        if not layout["cell"]:
            return {name: np.zeros(0, np.float32) for name in b.RANK_METHODS}
        scores = b.ranking_scores(allowed)
        return {name: np.asarray(scores[name], np.float32) for name in b.RANK_METHODS}

    methods = b.REGRESSION_METHODS[:-1] if task == "A" else b.REGRESSION_METHODS
    query_times = np.array([0.0 if task == "A" else 300.0], dtype=float)
    # Build output tensor matching task shape: A -> [T, E, C] (only cutoff t=-1 populated), B -> [E, C]
    if task == "A":
        out = {m: np.full((t_len, ne, n.CHANNELS), np.nan, np.float32) for m in methods}
    else:
        out = {m: np.full((ne, n.CHANNELS), np.nan, np.float32) for m in methods}

    def assign(entity, channel, pred_dict, col_idx):
        for m in methods:
            val = float(pred_dict[m][0, col_idx])
            if task == "A":
                out[m][-1, entity, channel] = val
            else:
                out[m][entity, channel] = val

    # Scalar fields
    sp = b.group_predictions(allowed, "scalar", query_times, methods)
    for j, name in enumerate(f.SCALAR_NAMES):
        if name in f.MOTOR_FIELDS:
            if not layout["legacy_scalar_motor"]:
                continue
            ent, ch = layout["motor"][0], f.MOTOR_FIELDS.index(name)
        elif name == "speed":
            ent, ch = layout["vehicle"], 0
        else:
            ent, ch = layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(name)
        assign(ent, ch, sp, j)

    # Motor group
    if not layout["legacy_scalar_motor"] and layout["motor"]:
        mp = b.group_predictions(allowed, "motor", query_times, methods)
        for j in range(len(layout["motor"]) * 2):
            assign(layout["motor"][j // 2], j % 2, mp, j)

    # Cell & probe groups
    if layout["cell"]:
        cp = b.group_predictions(allowed, "cell", query_times, methods)
        for j, ent in enumerate(layout["cell"]):
            assign(ent, 0, cp, j)
        if task == "B":
            crp = b.derived_predictions(allowed, "cell_relative", query_times)
            for j, ent in enumerate(layout["cell"]):
                assign(ent, 1, crp, j)
            csp = b.derived_predictions(allowed, "cell_spread", query_times)
            assign(layout["pack"], 5, csp, 0)
    if layout["probe"]:
        pp = b.group_predictions(allowed, "probe", query_times, methods)
        for j, ent in enumerate(layout["probe"]):
            assign(ent, 0, pp, j)
    return out


def _protocol_base_from_allowed(allowed, layout):
    """Exact NumPy equivalent of b_readout.protocol_base computed strictly on perturbed `allowed`."""
    n_entities = layout["vehicle"] + 1
    base = np.zeros((n_entities, n.CHANNELS), np.float32)

    def put_mean(ent, ch, vals, vis, orig):
        obs = vis & orig
        cnt = int(obs.sum())
        if cnt > 0:
            base[ent, ch] = float(vals[obs].astype(np.float64).mean())

    for j, name in enumerate(f.SCALAR_NAMES):
        if name in f.MOTOR_FIELDS:
            if not layout["legacy_scalar_motor"]:
                continue
            ent, ch = layout["motor"][0], f.MOTOR_FIELDS.index(name)
        elif name == "speed":
            ent, ch = layout["vehicle"], 0
        else:
            ent, ch = layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(name)
        put_mean(ent, ch, allowed["scalar_values"][:, j], allowed["scalar_visible"][:, j], allowed["scalar_original"][:, j])

    if not layout["legacy_scalar_motor"] and layout["motor"]:
        for j in range(len(layout["motor"]) * 2):
            put_mean(layout["motor"][j // 2], j % 2, allowed["motor_values"][:, j],
                     allowed["motor_visible"][:, j], allowed["motor_original"][:, j])

    if layout["cell"]:
        cv, cvis, corig = allowed["cell_values"], allowed["cell_visible"], allowed["cell_original"]
        dense = cvis.mean(axis=1) >= 0.9
        orig_dense = (corig & cvis).mean(axis=1) >= 0.9
        for j, ent in enumerate(layout["cell"]):
            put_mean(ent, 0, cv[:, j], cvis[:, j], corig[:, j])
            put_mean(ent, 1, allowed["cell_relative"][:, j], cvis[:, j] & dense, corig[:, j] & dense)
        svis = allowed["cell_spread_visible"] & dense
        put_mean(layout["pack"], 5, allowed["cell_spread"], svis, svis & orig_dense)

    if layout["probe"]:
        for j, ent in enumerate(layout["probe"]):
            put_mean(ent, 0, allowed["probe_values"][:, j], allowed["probe_visible"][:, j], allowed["probe_original"][:, j])
    return base


def _entity_position(layout, g, col):
    if g == "cell":
        return layout["cell"][col], 0
    if g == "probe":
        return layout["probe"][col], 0
    if g == "motor":
        return layout["motor"][col // 2], col % 2
    name = f.SCALAR_NAMES[col]
    if name in f.MOTOR_FIELDS:
        return layout["motor"][0], f.MOTOR_FIELDS.index(name)
    if name == "speed":
        return layout["vehicle"], 0
    return layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(name)


def make_perturbed_example(ep, row, scaler, settings, spec, qualified_fields=None):


    has_motor_group = "motor_values" in ep
    n_motors = len(ep["motor_ids"]) if has_motor_group else 1
    if spec.dual_motor_only and (not has_motor_group or n_motors < 2):
        return None

    start, end = int(row["input_index_start"]), int(row["input_index_end"])
    cutoff = int(row["input_end_ns"])
    grid = ep["grid_time_ns"][start:end + 1]
    if int(grid[-1]) != cutoff:
        raise ValueError("Input index cutoff mismatch")

    clean_groups = f.align_episode(ep, grid)
    groups = _clone_groups(clean_groups)
    active = f.groups_for(ep)
    numeric_groups = tuple(g for g in active if g != "category")
    elapsed_s = ((grid - grid[-1]) / 1e9).astype(np.float64)  # [-300, 0]

    # Separate total erasure mask (invisible) from Task A query mask (artificial_mask flag 5)
    masks = {g: np.zeros(groups[g]["visible"].shape, bool) for g in active}
    art_masks = {g: np.zeros(groups[g]["visible"].shape, bool) for g in active}
    a_truth_mask = {g: np.zeros(groups[g]["visible"].shape, bool) for g in active}
    override_phys = None
    pack_v_policy = "remove" if spec.task == "A" else "keep"


    if spec.kind == "field_burst":
        # Task A single-field escalating burst: fixed target at t=-1; erase (-W, 0]
        assert spec.task == "A" and len(spec.target_fields) == 1
        fld = spec.target_fields[0]
        g, cols = _field_group_cols(ep, fld)
        if g is None or not cols:
            return None
        for col in cols:
            if clean_groups[g]["original"][-1, col]:
                art_masks[g][-1, col] = True
                a_truth_mask[g][-1, col] = True
        if not a_truth_mask[g].any():
            return None
        tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
        tail_t[-1] = True
        for col in cols:
            masks[g][tail_t, col] = True

    elif spec.kind == "motor_table_burst":
        # Erase entire Table 2 (both motor_speed & motor_torque) over (-W, 0]
        m_targets = []
        for fld in f.MOTOR_FIELDS:
            g, cols = _field_group_cols(ep, fld)
            if g is not None and cols:
                m_targets.append((g, cols))
        if not m_targets:
            return None
        if spec.task == "A":
            for g, cols in m_targets:
                for col in cols:
                    if clean_groups[g]["original"][-1, col]:
                        art_masks[g][-1, col] = True
                        a_truth_mask[g][-1, col] = True
            if not any(m.any() for m in a_truth_mask.values()):
                return None
            tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
            tail_t[-1] = True
            for g, cols in m_targets:
                for col in cols:
                    masks[g][tail_t, col] = True
        else:
            # Task B: at W=0 nothing erased; at W>0 erase (-W, 0] (W=300 erases entire [-300, 0])
            if spec.window_sec > 0:
                tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
                for g, cols in m_targets:
                    for col in cols:
                        masks[g][tail_t, col] = True

    elif spec.kind == "cell_tail_burst":
        # Task C: erase entire cell array on (-W, 0] (with pack_voltage_policy="remove" if W>0 to close pack_v)
        if ep["cell_values"].shape[1] == 0:
            return None
        if spec.window_sec > 0:
            tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
            masks["cell"][tail_t, :] = True
            pack_v_policy = "remove"

    elif spec.kind == "dual_motor_drop":
        # Dual-motor cars: drop motor #drop_motor_idx (default index 1) over (-W, 0], keep motor #0 intact.
        m_idx = spec.drop_motor_idx
        cols = [2 * m_idx, 2 * m_idx + 1]
        if spec.task == "A":
            for col in cols:
                if clean_groups["motor"]["original"][-1, col]:
                    art_masks["motor"][-1, col] = True
                    a_truth_mask["motor"][-1, col] = True
            if not a_truth_mask["motor"].any():
                return None
            tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
            tail_t[-1] = True
            for col in cols:
                masks["motor"][tail_t, col] = True
        else:
            if spec.window_sec > 0:
                tail_t = (elapsed_s > -float(spec.window_sec)) if spec.window_sec < 300 else np.ones(len(grid), bool)
                for col in cols:
                    masks["motor"][tail_t, col] = True

    elif spec.kind == "storage_throttle":
        # Multi-rate async Table 3 downsampling: keep every stride-th grid step's original cell/probe
        if spec.stride > 1:
            keep_t = (np.arange(len(grid)) % spec.stride) == 0
            for g in ("cell", "probe"):
                if groups[g]["values"].shape[1] > 0:
                    keep_m = np.broadcast_to(keep_t[:, None], groups[g]["values"].shape)
                    groups[g] = _causal_recarry_group(clean_groups[g], keep_m, grid)

    elif spec.kind == "dirty_sentinel":

        # For Task A, preserve exact point30_remove cutoff targets identical between gated & ungated.
        if spec.task == "A":
            seed_a = _window_seed(row["window_id"], "")
            rng_a = np.random.default_rng(seed_a)
            avail = [(g, j) for g in numeric_groups for j in np.flatnonzero(clean_groups[g]["original"][-1])]
            if not avail:
                return None
            for i in rng_a.choice(len(avail), max(1, math.ceil(len(avail) * 0.3)), replace=False):
                g, j = avail[i]
                masks[g][-1, j] = True
                art_masks[g][-1, j] = True
                a_truth_mask[g][-1, j] = True

        # Deterministic sentinel injection on original packets (matching real GB/T 32960 event arrival)
        # Never overwrite a Task A ground-truth target at t=-1.
        rng_s = np.random.default_rng(_window_seed(row["window_id"], sampling.INVALID_CODES))
        override_phys = {g: groups[g]["values"].copy() for g in active}
        for g in numeric_groups:
            orig_vis = groups[g]["original"] & groups[g]["visible"] & ~masks[g]
            if not orig_vis.any():
                continue
            draw = (rng_s.random(orig_vis.shape) < spec.rate) & orig_vis
            if spec.task == "A":
                draw[-1] &= ~a_truth_mask[g][-1]
            if not draw.any():
                continue
            # Propagate corrupted raw packet across all forward grid slots carrying the same raw_index
            prop = draw.copy()
            ridx = groups[g]["raw_index"]
            for j in range(ridx.shape[1]):
                bad_ids = ridx[:, j][draw[:, j] & (ridx[:, j] >= 0)]
                if len(bad_ids):
                    prop[:, j] |= np.isin(ridx[:, j], bad_ids) & groups[g]["visible"][:, j] & ~masks[g][:, j]
            if spec.task == "A":
                prop[-1] &= ~a_truth_mask[g][-1]
            if spec.gate_on:

                masks[g] |= prop
            else:
                # Naive ungated OFF: inject physical GB/T 32960 sentinel value as valid numeric reading
                if g == "scalar":
                    for j, name in enumerate(f.SCALAR_NAMES):
                        if prop[:, j].any():
                            override_phys[g][prop[:, j], j] = SENTINEL_PHYSICAL[name]
                elif g == "motor":
                    for j in range(prop.shape[1]):
                        name = f.MOTOR_FIELDS[j % 2]
                        if prop[:, j].any():
                            override_phys[g][prop[:, j], j] = SENTINEL_PHYSICAL[name]
                else:
                    override_phys[g][prop] = SENTINEL_PHYSICAL[g]
        if spec.gate_on:
            override_phys = None  # clean values only; quarantined positions are masked

    elif spec.kind == "dirty_dual_motor":

        if spec.task == "A":
            for col in range(n_motors * 2):
                if clean_groups["motor"]["original"][-1, col]:
                    masks["motor"][-1, col] = True
                    art_masks["motor"][-1, col] = True
                    a_truth_mask["motor"][-1, col] = True
            if not a_truth_mask["motor"].any():
                return None
        if not spec.gate_on:
            # Naive ingestion averages visible motors per timestamp for each motor channel (speed, torque)
            override_phys = {g: groups[g]["values"].copy() for g in active}
            m_vis = groups["motor"]["visible"] & ~masks["motor"]
            m_vals = groups["motor"]["values"]
            for ch in range(2):
                cols = list(range(ch, n_motors * 2, 2))
                sub_vis = m_vis[:, cols]
                sub_val = np.where(sub_vis, m_vals[:, cols], 0.0)
                cnt = sub_vis.sum(axis=1, keepdims=True)
                avg = np.divide(sub_val.sum(axis=1, keepdims=True), cnt,
                                out=np.zeros_like(sub_val[:, :1]), where=cnt > 0)
                for c_idx, col in enumerate(cols):
                    upd = sub_vis[:, c_idx]
                    override_phys["motor"][upd, col] = avg[upd, 0]

    elif spec.kind == "dirty_partial_cell":

        nc = ep["cell_values"].shape[1]
        if nc < 4:
            return None
        if spec.task == "A":
            seed_a = _window_seed(row["window_id"], "")
            rng_a = np.random.default_rng(seed_a)
            avail = [(g, j) for g in numeric_groups for j in np.flatnonzero(clean_groups[g]["original"][-1])]
            if not avail:
                return None
            for i in rng_a.choice(len(avail), max(1, math.ceil(len(avail) * 0.3)), replace=False):
                g, j = avail[i]
                masks[g][-1, j] = True
                art_masks[g][-1, j] = True
                a_truth_mask[g][-1, j] = True

        rng_p = np.random.default_rng(_window_seed(row["window_id"], sampling.TRUNCATION))
        # Select truncated timestamps (exclude t=-1 if Task A has cell targets there so GT stays identical)
        cand_t = clean_groups["cell"]["original"].any(axis=1).copy()
        if spec.task == "A" and a_truth_mask["cell"][-1].any():
            cand_t[-1] = False
        idx_cand = np.flatnonzero(cand_t)
        if len(idx_cand) > 0:
            n_bad = max(1, int(round(len(idx_cand) * spec.rate)))
            bad_t = rng_p.choice(idx_cand, size=min(n_bad, len(idx_cand)), replace=False)
            trunc_start = max(1, int(round(nc * (1.0 - spec.tail_frac))))
            if spec.gate_on:

                keep_m = np.ones_like(groups["cell"]["visible"], dtype=bool)
                keep_m[bad_t, :] = False
                groups["cell"] = _causal_recarry_group(clean_groups["cell"], keep_m, grid)
            else:
                # Naive wide-table ingestion: zero-fill truncated tail cells (0.0 V) and keep frame valid.
                override_phys = {g: groups[g]["values"].copy() for g in active}
                for t_i in bad_t:
                    override_phys["cell"][t_i, trunc_start:] = 0.0
                    was_orig = groups["cell"]["original"][t_i, trunc_start:].copy()
                    groups["cell"]["visible"][t_i, trunc_start:] = True
                    groups["cell"]["original"][t_i, trunc_start:] = True
                    groups["cell"]["carried"][t_i, trunc_start:] = False
                    # Keep existing sub-grid age if already original so timestamps stay strictly monotonic
                    groups["cell"]["age_seconds"][t_i, trunc_start:] = np.where(
                        was_orig, groups["cell"]["age_seconds"][t_i, trunc_start:], 0.0
                    )
    else:
        raise ValueError(f"Unknown ROBUSTNESS scenario kind: {spec.kind}")

    # Apply strict causal & derived closures (probe->temp, cell->pack_voltage, raw_index carry closure)
    _apply_derived_closures(ep, groups, masks, pack_v_policy)

    allowed = _finalize_allowed(ep, grid, groups, masks, art_masks, scaler, override_phys=override_phys)
    inputs, layout, field_ids = n.encode_inputs(allowed, "all")
    t_len, ne = inputs["x"].shape[:2]

    # Build ground-truth targets strictly from UNPERTURBED clean_groups / episode future
    a = np.zeros((t_len, ne, n.CHANNELS), np.float32)
    am = np.zeros((t_len, ne, n.CHANNELS), bool)
    y = np.zeros((ne, n.CHANNELS), np.float32)
    ym = np.zeros((ne, n.CHANNELS), bool)
    c = np.zeros(ne, np.float32)
    cm = np.zeros(ne, bool)
    ranking = None

    def permitted(task_k, track_k, fld_name):
        if not scaler["fields"][fld_name]["available"]:
            return False
        if spec.target_fields and fld_name not in spec.target_fields:
            return False
        return qualified_fields is None or fld_name in qualified_fields.get((task_k, track_k), set())

    if spec.task == "A":
        for g, fld, cols in b.field_specs(ep, scaler):
            if not permitted("A", "point30_remove", fld):
                continue
            orig_clean = clean_groups[g]["original"]
            valid_cols = b.candidate_columns(row, ep, g, fld, cols, "A", orig_clean, settings["min_observed_fraction"])
            stats = scaler["fields"][fld]
            for j in valid_cols:
                if spec.dual_motor_only and spec.drop_motor_idx >= 0 and g == "motor":
                    if (j // 2) != spec.drop_motor_idx:
                        continue
                ent, ch = _entity_position(layout, g, j)
                tm = a_truth_mask[g][:, j] & orig_clean[:, j]
                if not tm.any():
                    continue
                vals = clean_groups[g]["values"][:, j]
                a[:, ent, ch] = np.where(tm, (vals - stats["center"]) / stats["scale"], 0.0)
                am[:, ent, ch] = tm
        if not am.any():
            return None

    elif spec.task == "B":
        future = f.prediction_target(ep, cutoff, 300, settings["future_tolerance_seconds"])
        for g, fld, cols in b.field_specs(ep, scaler):
            if not permitted("B", "H300", fld):
                continue
            # Eligibility uses clean original history so ground-truth denominator is fixed across W.
            valid_cols = b.candidate_columns(row, ep, g, fld, cols, "B", clean_groups[g]["original"], settings["min_observed_fraction"])
            stats = scaler["fields"][fld]
            for j in valid_cols:
                if spec.dual_motor_only and spec.drop_motor_idx >= 0 and g == "motor":
                    if (j // 2) != spec.drop_motor_idx:
                        continue
                ent, ch = _entity_position(layout, g, j)
                if future[g]["valid"][j]:
                    y[ent, ch] = (future[g]["values"][j] - stats["center"]) / stats["scale"]
                    ym[ent, ch] = True
        if f.truth(row["B_cell"]):
            for fld in ("cell_relative", "cell_spread"):
                if not permitted("B", "H300", fld):
                    continue
                stats = scaler["fields"][fld]
                if fld == "cell_relative":
                    for j, ent in enumerate(layout["cell"]):
                        if future[fld]["valid"][j]:
                            y[ent, 1] = (future[fld]["values"][j] - stats["center"]) / stats["scale"]
                            ym[ent, 1] = True
                elif future[fld] is not None:
                    y[layout["pack"], 5] = (future[fld] - stats["center"]) / stats["scale"]
                    ym[layout["pack"], 5] = True
        if not ym.any():
            return None

    elif spec.task == "C":
        if not f.truth(row["C_candidate"]):
            return None
        if qualified_fields is not None and "low_voltage_ranking" not in qualified_fields.get(("C", "H300"), set()):
            return None
        ranking = f.ranking_target(
            ep, cutoff, 300, scaler["fields"]["cell"]["resolution"],
            settings["future_tolerance_seconds"], settings["min_future_fraction"], settings["min_cell_fraction"],
        )
        if not ranking["eligible"]:
            return None
        c[layout["cell"]] = ranking["relevance"]
        cm[layout["cell"]] = ranking["eligible_cells"]
        if not cm.any():
            return None

    targets = {
        "a": torch.from_numpy(a), "a_mask": torch.from_numpy(am),
        "b": torch.from_numpy(y), "b_mask": torch.from_numpy(ym),
        "c": torch.from_numpy(c), "c_mask": torch.from_numpy(cm),
        "field_index": torch.from_numpy(field_ids),
    }
    example = {
        "inputs": inputs, "targets": targets, "layout": layout,
        "time_block": int(row["time_block"]),
        "window_id": row["window_id"],
        "vehicle_id": row["vehicle_id"],
        "ranking": ranking,
    }
    example["statistical"] = _statistical_from_allowed(allowed, spec.task, example)
    if spec.task == "B":
        example["past_base"] = _protocol_base_from_allowed(allowed, layout)
    return example


@torch.no_grad()
def extract_physics_invariants(inputs, phys_center, phys_scale):


    clean = physics_net.frozen_encoder.m.SystemReadout.permitted_channels(inputs)
    B, T, E, C, _ = clean.shape
    dev, dtype = clean.device, torch.float32
    exists = inputs["entity_exists"]
    types = inputs["entity_type"]
    ids = physics_net.enc.field_ids(inputs)

    vis = clean[..., 1].bool()
    orig = vis & clean[..., 2].bool()
    val_n = clean[..., 0].float()
    age_s = clean[..., 4].float() * 300.0

    c_buf = phys_center.to(device=dev, dtype=dtype)
    s_buf = phys_scale.to(device=dev, dtype=dtype)
    val_p = torch.where(
        vis & (ids[:, None] >= 0),
        val_n * s_buf[ids.clamp_min(0)][:, None] + c_buf[ids.clamp_min(0)][:, None],
        0.0,
    )

    is_veh = (types == n.VEHICLE) & exists
    is_pack = (types == n.PACK) & exists
    is_motor = (types == n.MOTOR) & exists
    is_cell = (types == n.CELL) & exists
    is_probe = (types == n.PROBE) & exists

    def single(mask_e, ch):
        m = mask_e[:, None, :]
        v_p = torch.where(m, val_p[:, :, :, ch], 0.0).sum(dim=2)
        v_vis = (vis[:, :, :, ch] & m).any(dim=2)
        v_orig = (orig[:, :, :, ch] & m).any(dim=2)
        v_age = torch.where(m & vis[:, :, :, ch], age_s[:, :, :, ch], 0.0).sum(dim=2)
        return v_p, v_vis, v_orig, v_age

    v_p, v_vis, v_orig, v_age = single(is_veh, 0)
    I_p, I_vis, I_orig, I_age = single(is_pack, 1)

    m_mask = is_motor[:, None, :]
    w_p = torch.where(m_mask, val_p[:, :, :, 0], 0.0)
    w_vis = vis[:, :, :, 0] & m_mask
    w_orig = orig[:, :, :, 0] & m_mask
    w_age = torch.where(w_vis, age_s[:, :, :, 0], 0.0)

    tau_p = torch.where(m_mask, val_p[:, :, :, 1], 0.0)
    tau_vis = vis[:, :, :, 1] & m_mask
    tau_orig = orig[:, :, :, 1] & m_mask
    tau_age = torch.where(tau_vis, age_s[:, :, :, 1], 0.0)

    # 1. Idle / auxiliary current I_aux [B]
    any_motor_moving = (w_vis & (w_p.abs() > 30.0)).any(dim=2)
    idle_t = I_vis & (I_p.abs() < 15.0) & ((v_vis & (v_p < 0.5)) | (~any_motor_moving & w_vis.any(dim=2)))
    I_aux_med, _, I_aux_cnt = physics_net._masked_median_iqr(I_p, idle_t, dim=-1)
    I_aux = torch.where(I_aux_cnt >= 2, I_aux_med.clamp(-15.0, 15.0), torch.full_like(I_aux_med, float("nan")))

    # 2. Gear ratio g_hat = median(w / v) [B, E]
    v_p_e, v_vis_e, v_orig_e, v_age_e = v_p[:, :, None], v_vis[:, :, None], v_orig[:, :, None], v_age[:, :, None]
    g_pair_o = w_orig & v_orig_e & (v_p_e > 3.0) & (w_p.abs() > 10.0) & ((w_age - v_age_e).abs() <= 15.0)
    g_pair_v = w_vis & v_vis_e & (v_p_e > 3.0) & (w_p.abs() > 10.0) & ((w_age - v_age_e).abs() <= 20.0)
    g_ratio_raw = (w_p / v_p_e.clamp_min(3.0)).clamp(-500.0, 500.0).permute(0, 2, 1)  # [B, E, T]
    g_mo = g_pair_o.permute(0, 2, 1)
    g_mv = g_pair_v.permute(0, 2, 1)
    g_use = torch.where(g_mo.sum(-1, keepdim=True) >= 2, g_mo, g_mv)
    g_hat, g_iqr, g_cnt = physics_net._masked_median_iqr(g_ratio_raw, g_use, dim=-1)
    has_g = (g_cnt >= 2) & (g_hat.abs() > 1.0) & is_motor
    g_rel = torch.where(has_g, 1.0 / (1.0 + g_iqr / (g_hat.abs() + 1.0)), torch.zeros_like(g_hat))

    # 3. Power-to-torque gain c_hat = median(tau*w / (I - I_aux)) [B, E]
    I_aux_safe = torch.where(torch.isfinite(I_aux), I_aux, torch.zeros_like(I_aux))
    dI_hist = (I_p - I_aux_safe[:, None])[:, None, :]  # [B, 1, T]
    tau_bt = tau_p.permute(0, 2, 1)
    w_bt = w_p.permute(0, 2, 1)
    age_sync_o = ((tau_age.permute(0, 2, 1) - I_age[:, None, :]).abs() <= 15.0) & (
        (w_age.permute(0, 2, 1) - I_age[:, None, :]).abs() <= 15.0
    )
    c_mo = tau_orig.permute(0, 2, 1) & w_orig.permute(0, 2, 1) & I_orig[:, None, :] & age_sync_o & (w_bt.abs() > 80.0) & (dI_hist.abs() > 3.0) & (tau_bt.abs() > 1.0)
    c_mv = tau_vis.permute(0, 2, 1) & w_vis.permute(0, 2, 1) & I_vis[:, None, :] & (w_bt.abs() > 80.0) & (dI_hist.abs() > 3.0) & (tau_bt.abs() > 1.0)
    c_use = torch.where(c_mo.sum(-1, keepdim=True) >= 2, c_mo, c_mv)
    dI_safe = torch.where(dI_hist.abs() > 3.0, dI_hist, torch.ones_like(dI_hist))
    c_samples = ((tau_bt * w_bt) / dI_safe).clamp(-15000.0, 15000.0)
    c_hat, c_iqr, c_cnt = physics_net._masked_median_iqr(c_samples, c_use, dim=-1)
    has_c = (c_cnt >= 2) & (c_hat.abs() >= 200.0) & is_motor
    c_rel = torch.where(has_c, 1.0 / (1.0 + c_iqr / (c_hat.abs() + 100.0)), torch.zeros_like(c_hat))

    # 4. Stall / low-speed current-to-torque gain k_hat = median(tau / (I - I_aux)) [B, E]
    k_lo = tau_vis.permute(0, 2, 1) & I_vis[:, None, :] & (dI_hist.abs() > 3.0) & (w_bt.abs() <= 500.0)
    k_all = tau_vis.permute(0, 2, 1) & I_vis[:, None, :] & (dI_hist.abs() > 3.0)
    k_use = torch.where(k_lo.sum(-1, keepdim=True) >= 2, k_lo, k_all)
    k_samples = (tau_bt / dI_safe).clamp(-50.0, 50.0)
    k_hat, _, k_cnt = physics_net._masked_median_iqr(k_samples, k_use, dim=-1)
    has_k = (k_cnt >= 2) & is_motor

    # Aggregate across valid motors per window (permutation-invariant mean across valid motors)
    rows = []
    for i in range(B):
        nc = int(is_cell[i].sum().item())
        npb = int(is_probe[i].sum().item())
        nm = int(is_motor[i].sum().item())

        def motor_agg(vals, valid, rels=None, cnts=None):
            idx = torch.where(valid[i])[0]
            if idx.numel() == 0:
                return None, 0, None
            v = vals[i, idx].float().cpu().numpy()
            c_tot = int(cnts[i, idx].sum().item()) if cnts is not None else int(idx.numel())
            r_mean = float(rels[i, idx].mean().item()) if rels is not None else None
            return float(np.median(v)), c_tot, r_mean

        gv, gc, gr = motor_agg(g_hat, has_g, g_rel, g_cnt)
        cv, cc, cr = motor_agg(c_hat, has_c, c_rel, c_cnt)
        kv, kc, _ = motor_agg(k_hat, has_k, None, k_cnt)
        ia = float(I_aux[i].item()) if torch.isfinite(I_aux[i]) else None
        rows.append(dict(
            n_cells=nc, n_probes=npb, n_motors=nm,
            g_hat=gv, g_cnt=gc, g_rel=gr,
            c_hat=cv, c_cnt=cc, c_rel=cr,
            k_hat=kv, k_cnt=kc,
            I_aux=ia, I_aux_cnt=int(I_aux_cnt[i].item()),
        ))
    return rows


def compute_icc1(values_by_vehicle, min_windows_per_vehicle=3):
    """Exact unbalanced one-way random-effects ANOVA ICC(1), within-vehicle CV, and between-vehicle IQR.

    `values_by_vehicle`: dict[vehicle_id -> list[float]] of finite per-window estimates.
    Returns summary dict; ICC(1) near 1.0 confirms estimates are vehicle-level physical invariants.
    """
    groups = [
        np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
        for vals in values_by_vehicle.values()
    ]
    groups = [g for g in groups if len(g) >= min_windows_per_vehicle]
    k = len(groups)
    if k < 2:
        return dict(vehicles=k, total_windows=sum(len(g) for g in groups), icc1=None,
                    within_std=None, between_std=None, median_within_cv=None,
                    between_median=None, between_iqr=None)
    ns = np.array([len(g) for g in groups], dtype=np.float64)
    N = float(ns.sum())
    means = np.array([g.mean() for g in groups], dtype=np.float64)
    medians = np.array([np.median(g) for g in groups], dtype=np.float64)
    grand_mean = float(np.sum(ns * means) / N)

    ss_between = float(np.sum(ns * (means - grand_mean) ** 2))
    ss_within = float(sum(np.sum((g - m) ** 2) for g, m in zip(groups, means)))
    ms_between = ss_between / (k - 1.0)
    ms_within = ss_within / (N - k)
    # Effective group size n0 for unbalanced one-way ANOVA (Shrout & Fleiss / McGraw & Wong)
    n0 = (N - float(np.sum(ns ** 2)) / N) / (k - 1.0)
    var_between = max(0.0, (ms_between - ms_within) / max(n0, 1e-12))
    var_within = max(0.0, ms_within)
    denom = var_between + var_within
    icc1 = float(var_between / denom) if denom > 0 else 0.0

    # Within-vehicle CV = IQR/(1.349*|median|) or std/|mean| across vehicles with non-zero median
    cvs = []
    for g in groups:
        med = float(np.median(g))
        if abs(med) > 1e-6:
            iqr = float(np.percentile(g, 75) - np.percentile(g, 25))
            cvs.append((iqr / 1.349) / abs(med))
    return dict(
        vehicles=k,
        total_windows=int(N),
        icc1=icc1,
        within_std=float(math.sqrt(var_within)),
        between_std=float(math.sqrt(var_between)),
        median_within_cv=float(np.median(cvs)) if cvs else None,
        between_median=float(np.median(medians)),
        between_iqr=float(np.percentile(medians, 75) - np.percentile(medians, 25)),
    )
