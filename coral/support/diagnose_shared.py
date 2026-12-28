#!/usr/bin/env python3
"""Diagnose shared."""


import sys
import sampling_keys as sampling
sys.dont_write_bytecode = True

import argparse
import hashlib
import math
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import random_frozen_control as control

f, b, n, st, rt = control.f, control.b, control.n, control.st, control.rt
d, r, train, transfer = control.d, control.r, control.train, control.transfer
VERSION = "CORAL-bounded-shared-diagnostic"
STATUS = "complete_bounded_shared_diagnostic"
STAGES = ("patch", "spatial", "final")
PROBE_KEYS = ("task", "target", "field", "base_kind", "stage")
require = rt.require


class Moments:
    """Weighted sufficient statistics; add gives a matrix total weight w."""
    def __init__(self, width):
        self.w, self.y, self.yy, self.points = 0., 0., 0., 0
        self.x = np.zeros(width, np.float64)
        self.xx = np.zeros((width, width), np.float64)
        self.xy = np.zeros(width, np.float64)

    def add(self, x, y, weight=1.):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        require(x.ndim == 2 and y.shape == (len(x),) and len(x) > 0
                and x.shape[1] == len(self.x) and weight > 0
                and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid probe observations")
        factor = weight / len(x)
        self.w += weight
        self.x += x.sum(0) * factor
        self.xx += (x.T @ x) * factor
        self.y += y.sum() * factor
        self.xy += (x.T @ y) * factor
        self.yy += float(y @ y) * factor
        self.points += len(x)

    def merge(self, other, factor=1.):
        for key in ("w", "x", "xx", "y", "xy", "yy"):
            setattr(self, key, getattr(self, key) + getattr(other, key) * factor)
        self.points += other.points

    def to_dict(self):
        return {key: value.tolist() if isinstance(value, np.ndarray) else value.item() if isinstance(value, np.generic) else value
                for key, value in vars(self).items()}

    @classmethod
    def from_dict(cls, value):
        result = cls(len(value["x"]))
        for key in ("w", "y", "yy", "points"):
            setattr(result, key, value[key])
        for key in ("x", "xx", "xy"):
            setattr(result, key, np.asarray(value[key], np.float64))
        return result


def fit_probe(moment, alpha):
    require(moment.w > 0 and math.isfinite(alpha) and alpha > 0, "No source probe support or invalid ridge penalty")
    mean, ym = moment.x / moment.w, moment.y / moment.w
    covariance = moment.xx / moment.w - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.))
    scale = np.where(scale > 1e-8, scale, 1.)
    cross = moment.xy / moment.w - mean * ym
    z = covariance / scale[:, None] / scale[None, :]
    coef = np.linalg.solve(z + alpha * np.eye(len(mean)), cross / scale)
    raw_coef = coef / scale
    variance = max(0., moment.yy / moment.w - ym * ym)
    mse = variance - 2 * raw_coef @ cross + raw_coef @ covariance @ raw_coef
    require(np.isfinite(coef).all() and mse >= -1e-6 * max(1., variance), "Nonfinite/unstable source probe fit")
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(), intercept=float(ym),
                source_mse=float(max(0., mse)), source_intercept_mse=float(variance),
                source_vehicles=int(round(moment.w)), source_elements=moment.points,
                ridge_alpha=alpha, fitted_roles=["source"])


def predict_probe(model, x):
    return ((np.asarray(x, np.float64) - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]


def extract_stages(encoder, inputs):
    """Forward sees allowed tensors only. Hooks do not change frozen modules."""
    require(set(inputs) == n.INPUT_KEYS, "Layer diagnostic only accepts allowed inputs")
    require(not encoder.training and not any(p.requires_grad for p in encoder.parameters()), "Probe encoder must be frozen/eval")
    saved, hooks = {}, []
    def capture_spatial(module, args, output):
        saved["spatial"] = output.detach()
        saved["spatial_calls"] = saved.get("spatial_calls", 0) + 1
    hooks.append(encoder.patch.register_forward_hook(lambda module, args, out: saved.update(patch=out.detach())))
    hooks.append(encoder.spatial.register_forward_hook(capture_spatial))
    try:
        with torch.no_grad():
            output = encoder(inputs)
            require(saved["spatial_calls"] == 2, "Expected exactly two frozen spatial passes")
            final = output["encoded"].detach()
            batch, patches, entities, width = final.shape
            patch = saved["patch"] + encoder.type_embedding(inputs["entity_type"].clamp(min=0))[:, None]
            patch = patch * inputs["entity_exists"][:, None, :, None]
            stages = dict(patch=patch.detach(), spatial=saved["spatial"].reshape(batch, patches, entities, width), final=final)
            require(all(value.shape == final.shape and bool(torch.isfinite(value).all()) for value in stages.values()), "Invalid layer feature shape/value")
            return stages
    finally:
        for hook in hooks:
            hook.remove()


def history_targets(inputs, return_audit=False):
    """Last patch's genuine primary observations, excluding carry/derived data."""
    require(set(inputs) == n.INPUT_KEYS, "History targets only accept allowed inputs")
    values = inputs["x"].detach().cpu().numpy()
    times = inputs["elapsed_seconds"].detach().cpu().numpy().astype(float)
    require(len(times) == len(values) and np.all(np.diff(times) > 0) and times[-1] <= 0, "Invalid historical grid")
    start = max(0, len(values) - n.PATCH_POINTS)
    raw = values[start:].reshape(len(values) - start, -1, n.CHANNELS, n.FLAGS)
    exists = inputs["entity_exists"].cpu().numpy()
    present = inputs["time_exists"].cpu().numpy()[start:]
    genuine = (raw[..., 1] > .5) & (raw[..., 2] > .5) & (raw[..., 3] < .5)
    genuine &= (raw[..., 7] > .5) & (raw[..., 8] < .5) & exists[None, :, None] & present[:, None, None]
    shape = raw.shape[1:3]
    level, change = np.zeros(shape), np.zeros(shape)
    lm, cm = np.zeros(shape, bool), np.zeros(shape, bool)
    spans, observation_counts = [], []
    for entity, channel in np.ndindex(shape):
        indices = np.flatnonzero(genuine[:, entity, channel])
        actual = times[start:][indices] - raw[indices, entity, channel, 4].astype(float) * 300.

        # reconstructed source times rather than counting a carried frame twice.
        unique = []
        for ordinal, stamp in enumerate(actual):
            if not unique or stamp - actual[unique[-1]] > 1e-3:
                unique.append(ordinal)
        indices = indices[unique]
        if len(indices):
            v = raw[indices, entity, channel, 0].astype(float)
            require(np.isfinite(v).all(), "Nonfinite genuine history")
            level[entity, channel], lm[entity, channel] = v.mean(), True
            if len(indices) >= 2:
                change[entity, channel], cm[entity, channel] = v[-1] - v[0], True
                stamps = times[start:][indices] - raw[indices, entity, channel, 4].astype(float) * 300.
                spans.append(float(stamps[-1] - stamps[0]))
                observation_counts.append(len(indices))
    targets = dict(history_level=(level, lm), history_change=(change, cm))
    if return_audit:
        audit = dict(history_level_elements=int(lm.sum()), history_change_elements=int(cm.sum()),
                     history_change_span_min_seconds=min(spans) if spans else None,
                     history_change_span_max_seconds=max(spans) if spans else None,
                     history_change_mean_genuine_points=float(np.mean(observation_counts)) if spans else None)
        return targets, audit
    return targets


def probe_rows(example, stages, original_prediction, task, max_elements):
    """Identical selected entities for every layer; labels never enter forward."""
    require(task in ("A", "B") and max_elements > 0 and set(stages) == set(STAGES), "Invalid probe task/layers")
    ids = r.input_fields(example["inputs"])
    prediction = np.asarray(original_prediction)
    require(prediction.shape == ids.shape and np.isfinite(prediction).all(), "Invalid original prediction")
    if task == "A":
        candidates = [("restore", "not_applicable", example["targets"]["a"][-1].numpy(), example["targets"]["a_mask"][-1].numpy(), prediction)]
    else:
        base, ready = example["past_base"].numpy(), example["past_available"].numpy()
        residual = example["targets"]["b"].numpy() - base
        mask = example["targets"]["b_mask"].numpy()
        candidates = [("future_residual", kind, residual, mask & condition, prediction - base)
                      for kind, condition in (("history_mean", ready), ("source_center_fallback", ~ready))]
        candidates += [(name, "not_applicable", truth, selected, None)
                       for name, (truth, selected) in history_targets(example["inputs"]).items()]
    output = []
    for target, kind, truth, mask, reference in candidates:
        for index in sorted(set(ids[mask]) - {-1}):
            positions = np.argwhere(mask & (ids == index))
            selected = np.linspace(0, len(positions) - 1, min(len(positions), max_elements), dtype=int)
            entities, channels = positions[selected].T
            y = truth[entities, channels].astype(float)
            require(np.isfinite(y).all(), "Nonfinite probe truth")
            for stage in STAGES:
                x = stages[stage][0, -1, entities].detach().cpu().numpy().astype(float)
                output.append(dict(task=task, target=target, field=n.FIELDS[int(index)], base_kind=kind, stage=stage,
                                   features=x, truth=y, reference=None if reference is None else reference[entities, channels].astype(float)))
    return output


def selection(ctx, connection, count):
    """Select by a fixed identity hash, not by loss, target amplitude or model."""
    records = defaultdict(list)
    def order(item, vehicle, task):
        window = item["window"]["window_id"]
        return hashlib.sha256((sampling.DIAGNOSTIC_ORDER + vehicle + ":" + task + ":" + window).encode()).hexdigest(), window
    def keep(key, item):
        records[key].append(item)
        records[key].sort(key=lambda value: order(value, key[1], key[2]))
        del records[key][count:]
    for index, record in enumerate(ctx.source_manifest["records"]):
        vehicle = record["window"]["vehicle_id"]
        require(ctx.roles[vehicle] == "source", "Non-source cache in source manifest")
        for task in ("A", "B"):
            if task in record["tasks"]:
                keep(("source", vehicle, task), dict(index=index, window=record["window"]))
    for vehicle in sorted(v for v, role in ctx.roles.items() if role == "validation"):
        for row, episode in d.window_rows(connection, vehicle):
            for task in ("A", "B"):
                if d.task_fields(vehicle, task, ctx.qualified) and d.candidate(row, task):
                    keep(("validation", vehicle, task), dict(window=row, episode=episode))
    result = []
    for (role, vehicle, task), choices in sorted(records.items()):
        for item in choices[:count]:
            result.append(dict(role=role, vehicle_id=vehicle, task=task, **item))
    require({item["role"] for item in result} == {"source", "validation"}, "Missing source/validation diagnostic samples")
    return result


def get_example(ctx, dataset, item):
    if item["role"] == "source":
        value = dataset.example(item["index"], item["task"])
    else:
        ep, row = ctx.archives.bounded(item["window"], item["episode"])
        value = n.make_example(ep, row, ctx.scaler, ctx.settings, d.TASK_PHASE[item["task"]], ctx.qualified.get(item["vehicle_id"], {}))
        base, ready = control.br.protocol_base(ep, row, ctx.scaler)
        value["past_base"], value["past_available"] = torch.from_numpy(base), torch.from_numpy(ready)
    require(value["audit"]["vehicle_id"] == item["vehicle_id"] and value["audit"]["window_id"] == item["window"]["window_id"], "Diagnostic window identity differs")
    return value


def head_prediction(head, stages, task, example):
    with torch.no_grad():
        output = head(stages["final"][:, -1])[0]
        if task == "A":
            output = output.reshape(len(output), n.PATCH_POINTS, n.CHANNELS)[:, -1]
        else:
            output = output + example["past_base"].to(output.device)
    return output.detach().cpu().numpy()


def rows_for_window(ctx, dataset, item, encoder, heads, max_elements):
    example = get_example(ctx, dataset, item)
    inputs, _, _ = st.collate([example])
    stages = extract_stages(encoder, n.to_device(inputs, ctx.device))
    prediction = head_prediction(heads[item["task"]], stages, item["task"], example)
    rows = probe_rows(example, stages, prediction, item["task"], max_elements)
    mask = example["targets"]["b_mask"]
    audit = dict(role=item["role"], vehicle_id=item["vehicle_id"], task=item["task"], window_id=item["window"]["window_id"],
                 A_full_real_elements=int(example["targets"]["a_mask"].sum()),
                 A_last_real_elements=int(example["targets"]["a_mask"][-1].sum()),
                 B_full_real_elements=int(mask.sum()),
                 B_history_mean_elements=int((mask & example["past_available"]).sum()),
                 B_source_center_fallback_elements=int((mask & ~example["past_available"]).sum()),
                 probe_selected_elements={"|".join(row[k] for k in PROBE_KEYS): len(row["truth"]) for row in rows})
    if item["task"] == "B":
        audit.update(history_targets(example["inputs"],return_audit=True)[1])
    return rows, audit


def moments_for_vehicle(rows):
    result = {}
    counts = defaultdict(int)
    for row in rows:
        key = "|".join(row[k] for k in PROBE_KEYS)
        result.setdefault(key, Moments(row["features"].shape[1])).add(row["features"], row["truth"])
        counts[key] += 1
    # Each represented source vehicle has weight one per probe; within it

    for key, value in result.items():
        total = Moments(len(value.x))
        total.merge(value, 1 / counts[key])
        result[key] = total
    return result


def checkpoint_source(folder, digest, cursor, moments, audits, previous):
    name = f"source_{cursor:06d}.pt"
    payload = dict(config_sha256=digest, cursor=cursor,
                   moments={key: {k: torch.from_numpy(np.asarray(v)) if isinstance(v, list) else v for k, v in value.to_dict().items()}
                            for key, value in moments.items()}, audits=audits)
    control.p.atomic_torch(folder / name, payload)
    f.atomic_json(folder / "source_state.json", dict(config_sha256=digest, cursor=cursor, file=name, sha256=f.sha256(folder / name)))
    if previous and previous != name:
        (folder / previous).unlink(missing_ok=True)
    return name


def source_probes(ctx, dataset, selected, encoder, heads, folder, digest, args):
    by_vehicle = defaultdict(list)
    for item in selected:
        if item["role"] == "source":
            by_vehicle[item["vehicle_id"]].append(item)
    vehicles = sorted(by_vehicle)
    moments, audits, cursor, previous = {}, [], 0, None
    path = folder / "source_state.json"
    require(path.exists() or not (folder / "probe_models.json").exists(), "Source checkpoint missing after completed probe fit")
    if path.exists():
        state = b.read_json(path)
        require(state["config_sha256"] == digest and 0 < state["cursor"] <= len(vehicles), "Source diagnostic checkpoint differs")
        rt.check_files(folder, {state["file"]: state["sha256"]})
        saved = torch.load(r.inside(folder, state["file"]), map_location="cpu", weights_only=True)
        require(saved["config_sha256"] == digest and saved["cursor"] == state["cursor"], "Source checkpoint metadata differs")
        moments = {key: Moments.from_dict(value) for key, value in saved["moments"].items()}
        audits, cursor, previous = saved["audits"], state["cursor"], state["file"]
    for ordinal in range(cursor, len(vehicles)):
        rows = []
        for item in by_vehicle[vehicles[ordinal]]:
            current, audit = rows_for_window(ctx, dataset, item, encoder, heads, args.max_elements)
            rows.extend(current)
            audits.append(audit)
        for key, value in moments_for_vehicle(rows).items():
            moments.setdefault(key, Moments(len(value.x))).merge(value)
        previous = checkpoint_source(folder, digest, ordinal + 1, moments, audits, previous)
        print(f"{folder.name} source diagnostic {ordinal+1}/{len(vehicles)} {vehicles[ordinal]}", flush=True)
    require(bool(moments), "No genuine source probe labels")
    models = {key: fit_probe(value, args.ridge_alpha) for key, value in moments.items()}
    payload = dict(config_sha256=digest, models=models, source_only=True)
    model_path = folder / "probe_models.json"
    if model_path.exists():
        require(b.read_json(model_path) == payload, "Committed source probe models changed")
    else:
        f.atomic_json(model_path, payload)
    return models, audits


def validate_vehicle(ctx, dataset, selected, encoder, heads, models, args):
    window_rows, audits, missing = [], [], []
    for item in selected:
        rows, audit = rows_for_window(ctx, dataset, item, encoder, heads, args.max_elements)
        audits.append(audit)
        for row in rows:
            key = "|".join(row[k] for k in PROBE_KEYS)
            identity = {name: row[name] for name in PROBE_KEYS}
            identity.update(vehicle_id=item["vehicle_id"], window_id=item["window"]["window_id"], elements=len(row["truth"]))
            if key not in models:
                missing.append(dict(identity, reason="no_source_support"))
                continue
            model = models[key]
            predicted, truth = predict_probe(model, row["features"]), row["truth"]
            require(np.isfinite(predicted).all(), "Nonfinite probe prediction; do not remove diagnostic windows")
            methods = dict(probe=predicted, source_intercept=np.full(len(truth), model["intercept"]))
            if row["target"] == "future_residual":
                methods["zero_residual"] = np.zeros(len(truth))
            if row["reference"] is not None:
                methods["original_task_head"] = row["reference"]
            for method, prediction in methods.items():
                error = prediction - truth
                window_rows.append(dict(identity, method=method, mse=float(np.mean(error**2)), mae=float(np.mean(np.abs(error)))))
    grouped = defaultdict(list)
    for row in window_rows:
        grouped[tuple(row[k] for k in PROBE_KEYS) + (row["method"],)].append(row)
    metrics = []
    for key, rows in sorted(grouped.items()):
        value = dict(zip(PROBE_KEYS + ("method",), key))
        value.update(vehicle_id=selected[0]["vehicle_id"], windows=len(rows), elements=sum(x["elements"] for x in rows),
                     mse=float(np.mean([x["mse"] for x in rows])), mae=float(np.mean([x["mae"] for x in rows])))
        metrics.append(value)
    return dict(metrics=metrics, audits=audits, unsupported=missing)


def run_architecture(ctx, dataset, selected, arch, pretrain, pretrained, folder, digest, args):
    folder.mkdir(exist_ok=True)
    info = next(job for job in pretrain["jobs"] if job["architecture"] == arch)
    payload = torch.load(r.inside(args.pretrain_dir.resolve(), info["encoder_file"]), map_location="cpu", weights_only=True)
    encoder = st.load_encoder_payload(payload, ctx.device).requires_grad_(False).eval()
    before = st.encoder_digest(encoder)
    heads, head_states = {}, {}
    for task in ("A", "B"):
        job = next(j for j in pretrained["jobs"] if j["architecture"] == arch and j["task"] == task)
        saved = torch.load(r.inside(args.transfer_dir.resolve() / (arch + "_" + task), job["head_checkpoint"]), map_location=ctx.device, weights_only=True)
        head = torch.nn.Linear(encoder.width, n.PATCH_POINTS*n.CHANNELS if task == "A" else n.CHANNELS).to(ctx.device)
        head.load_state_dict(saved["head"], strict=True)
        heads[task] = head.requires_grad_(False).eval()
        head_states[task] = {key:value.detach().clone() for key,value in head.state_dict().items()}
    models, audits = source_probes(ctx, dataset, selected, encoder, heads, folder, digest, args)
    model_sha = f.sha256(folder / "probe_models.json")
    metrics, unsupported = [], []
    by_vehicle = defaultdict(list)
    for item in selected:
        if item["role"] == "validation":
            by_vehicle[item["vehicle_id"]].append(item)
    for ordinal, (vehicle, items) in enumerate(sorted(by_vehicle.items()), 1):
        path = folder / (hashlib.sha256(vehicle.encode()).hexdigest() + ".json")
        state_path = path.with_suffix(".state.json")
        if state_path.exists():
            state = b.read_json(state_path)
            require(state["config_sha256"] == digest and state["vehicle_id"] == vehicle and state["probe_models_sha256"] == model_sha, "Diagnostic validation state differs")
            rt.check_files(folder, {path.name: state["sha256"]})
            value = b.read_json(path)
        else:
            value = validate_vehicle(ctx, dataset, items, encoder, heads, models, args)
            f.atomic_json(path, value)
            f.atomic_json(state_path, dict(config_sha256=digest, vehicle_id=vehicle, probe_models_sha256=model_sha, sha256=f.sha256(path)))
        metrics.extend(dict(architecture=arch, **row) for row in value["metrics"])
        unsupported.extend(dict(architecture=arch, **row) for row in value["unsupported"])
        audits.extend(value["audits"])
        print(f"{arch} sampled validation {ordinal}/{len(by_vehicle)} {vehicle}", flush=True)
    require(before == st.encoder_digest(encoder) == info["encoder_digest"], "Frozen encoder changed during diagnostics")
    require(all(torch.equal(value,heads[task].state_dict()[key]) for task,state in head_states.items() for key,value in state.items()), "Original task head changed during diagnostics")
    source = [dict(architecture=arch, **dict(zip(PROBE_KEYS, key.split("|"))), **{k:v for k,v in model.items() if k not in ("mean", "scale", "coef")}) for key, model in models.items()]
    return metrics, [dict(architecture=arch, **row) for row in audits], unsupported, source


def full_decomposition(reference, random):
    fields, vehicles, summary = control.paired_tables(
        r.read_csv(reference / "transfer_per_vehicle.csv"), r.read_csv(random / "transfer_per_vehicle.csv"),
        r.read_csv(reference / "transfer_summary.csv"), r.read_csv(random / "transfer_summary.csv"))
    baselines = r.read_csv(random / "reference_baselines.csv")
    for row in summary:
        method = {"A":"ridge", "B":"history_mean", "C":"history_relative_bias"}[row["task"]]
        matches = [x for x in baselines if x["task"] == row["task"] and x["scope"] == row["scope"] and x["field"] == row["field"]
                   and x["method"] == method and x.get("architecture") in (row["architecture"], "shared")]
        value = None
        if row["stage"] == "final" and matches:
            require(len(matches) == 1, "Duplicate strong reference")
            value = float(matches[0][row["metric"] + "_vehicle_macro"])
        row.update(strong_reference_method=method, strong_reference=value,
                   P_minus_strong_reference=None if value is None else row["P_macro"] - value)
    return [x for x in fields if x["stage"] == "final"], [x for x in vehicles if x["stage"] == "final"], [x for x in summary if x["stage"] == "final"]


def aggregate_probe_metrics(metrics):
    grouped = defaultdict(list)
    for row in metrics:
        grouped[tuple(row[k] for k in ("architecture",) + PROBE_KEYS + ("method",))].append(row)
    output = []
    for key, rows in sorted(grouped.items()):
        require(len({row["vehicle_id"] for row in rows}) == len(rows), "Duplicate probe vehicle")
        item = dict(zip(("architecture",) + PROBE_KEYS + ("method",), key))
        item.update(vehicles=len(rows), windows=sum(x["windows"] for x in rows), elements=sum(x["elements"] for x in rows),
                    mae_vehicle_macro=float(np.mean([x["mae"] for x in rows])), mse_vehicle_macro=float(np.mean([x["mse"] for x in rows])))
        output.append(item)
    return output


def format_report(report, decomposition, probes):
    lines = ["SHARED_DIAGNOSTIC", "config_sha256=" + report["config_sha256"],
             "development_diagnostic_only=True; probes source-only; sampled windows do not replace full ABC",
             "FULL architecture task scope metric vehicles P R P_benefit strong_reference"]
    for row in decomposition:
        if row["field"] == transfer.OVERALL:
            benefit = -row["P_minus_R"] if row["metric"] == "normalized_mae" else row["P_minus_R"]
            lines.append("FULL " + " ".join(str(x) for x in (row["architecture"],row["task"],row["scope"],row["metric"],row["vehicles_scored"],row["P_macro"],row["R_macro"],benefit,row["strong_reference"])))
    lines.append("COVERAGE role task vehicles selected_windows windows_without_task_probe A_full_elements A_last_elements B_full_elements B_history_mean_elements B_fallback_elements")
    for row in report["sample_coverage"]:
        lines.append("COVERAGE " + " ".join(str(row[key]) for key in ("role","task","vehicles","selected_windows","windows_without_task_probe","A_full_elements","A_last_elements","B_full_elements","B_history_mean_elements","B_fallback_elements")))
    # Equal fields within each vehicle, then equal vehicles, for a compact view.
    grouped = defaultdict(lambda: defaultdict(list))
    for row in probes:
        key = tuple(row[k] for k in ("architecture", "target", "base_kind", "stage", "method"))
        grouped[key][row["vehicle_id"]].append(row)
    lines.append("PROBE architecture target base_kind stage method vehicles windows selected_elements sampled_mae (different target scales; do not average targets)")
    for key, vehicles in sorted(grouped.items()):
        score = float(np.mean([np.mean([row["mae"] for row in values]) for values in vehicles.values()]))
        # Fields can have different masks; report window-field and element

        windows = sum(row["windows"] for values in vehicles.values() for row in values)
        elements = sum(row["elements"] for values in vehicles.values() for row in values)
        lines.append("PROBE " + " ".join(str(x) for x in (*key,len(vehicles),windows,elements,score)))
    lines += ["source_only_probe_fits=True", "original_backbones_and_heads_unchanged=True",
              "mechanism_established=False", "END_SHARED_DIAGNOSTIC"]
    return "\n".join(lines) + "\n"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "pretrain-dir", "transfer-dir", "control-dir", "output-dir"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--windows-per-vehicle", type=int, default=4)
    result.add_argument("--max-elements", type=int, default=64, help="Fixed cap per window, field and probe target")
    result.add_argument("--ridge-alpha", type=float, default=.01, help="Fixed source-standardized penalty; never selected on validation")
    result.add_argument("--resume", action="store_true")
    return result


def run(args):
    require(args.windows_per_vehicle > 0 and args.max_elements > 0 and math.isfinite(args.ridge_alpha) and args.ridge_alpha > 0, "Invalid fixed diagnostic budget")
    for key in ("pretrain_dir", "transfer_dir", "control_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    for protected in (args.transfer_dir, args.control_dir):
        require(args.output_dir != protected and protected not in args.output_dir.parents and args.output_dir not in protected.parents, "Output overlaps immutable diagnostic inputs")
    pretrain = control.completed_input(args.pretrain_dir, "pretrain", "complete_shared_pretraining")
    pretrained = control.completed_input(args.transfer_dir, "transfer", transfer.STATUS)
    random = control.completed_input(args.control_dir, "control", control.STATUS)
    args.steps = pretrained["config"]["settings"]["steps"]
    ctx = rt.preflight(args)
    for value in (pretrain, pretrained, random):
        control.check_code(value["config"])
        require(value["training_roles"] == ["source"] and not value["target_used"], "Input roles differ")
        for key, expected in (("SUPERVISED_report_sha256", f.sha256(ctx.supervised_dir / "run_report.json")), ("source_manifest_sha256", ctx.SUPERVISED_report["source_manifest_sha256"]),
                              ("scaler_sha256", f.sha256(ctx.scaler_file)), ("input_validation_sha256", f.sha256(ctx.input_validation_file)), ("index_sha256", ctx.index["sha256"])):
            require(value["config"][key] == expected, "Diagnostic source/data binding differs: " + key)
    require(not pretrain["validation_used"] and not pretrain["C_supervision_used"] and not pretrain["supervised_SUPERVISED_initialization"], "Pretraining provenance differs")
    require(pretrained["config"]["pretrain_report_sha256"] == f.sha256(args.pretrain_dir / "pretrain_run_report.json")
            and random["config"]["transfer_report_sha256"] == f.sha256(args.transfer_dir / "transfer_run_report.json")
            and random["config"]["pretrain_report_sha256"] == f.sha256(args.pretrain_dir / "pretrain_run_report.json"), "P/R/pretraining linkage differs")
    require(random["same_P_R_source_sequence_and_real_supervision"] and random["strict_original_task_denominator_match"] and random["encoder_frozen"] and pretrained["encoder_frozen"], "Matched frozen control must be complete")
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], control, transfer, st, rt, f, b, n, control.p, d, control.m, train, r, control.br),
        dict(pretrain_dir=str(args.pretrain_dir), transfer_dir=str(args.transfer_dir), control_dir=str(args.control_dir),
             input_report_sha256={key:f.sha256(getattr(args,key) / name) for key,name in (("pretrain_dir","pretrain_run_report.json"),("transfer_dir","transfer_run_report.json"),("control_dir","control_run_report.json"))},
             windows_per_vehicle=args.windows_per_vehicle, max_elements=args.max_elements, ridge_alpha=args.ridge_alpha,
             stages=list(STAGES), training_roles=["source"], evaluation_roles=["validation"], confirmatory_result=False,
             diagnostic_selection="fixed_identity_hash_no_error_selection", original_weights_updated=False))
    for key in ("width", "layers", "heads", "seed"):
        require(pretrained["config"]["settings"][key] == config["settings"][key], "Encoder capacity/seed differs")
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, "diagnostic") as out:
        try:
            report = rt.read_completed(out, "diagnostic", digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(), end="", flush=True)
                return report
            f.atomic_json(out / "diagnostic_status.json", dict(status="source_probe_and_sampled_diagnostic", completion_expected=False))
            fields, vehicles, decomposition = full_decomposition(args.transfer_dir, args.control_dir)
            for name, rows in (("full_task_decomposition.csv",decomposition),("full_vehicle_pairs.csv",vehicles),("full_vehicle_field_pairs.csv",fields)):
                train.atomic_csv(out / name, rows)
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
            try:
                selected = selection(ctx, connection, args.windows_per_vehicle)
            finally:
                connection.close()
            selection_path = out / "diagnostic_selection.json"
            if selection_path.exists():
                require(b.read_json(selection_path) == selected, "Frozen diagnostic selection differs")
            else:
                f.atomic_json(selection_path, selected)
            inventory = []
            for vehicle, role in sorted(ctx.roles.items()):
                if role not in ("source", "validation"):
                    continue
                for task in ("A", "B"):
                    fields = sorted(d.task_fields(vehicle,task,ctx.qualified))
                    count = sum(item["role"] == role and item["vehicle_id"] == vehicle and item["task"] == task for item in selected)
                    reason = "selected_by_fixed_hash" if count else "no_original_task_qualification" if not fields else "no_original_candidate_or_frozen_cache_window"
                    inventory.append(dict(vehicle_id=vehicle, role=role, task=task, original_qualified_fields=fields, sampled_windows=count, reason=reason))
            train.atomic_csv(out / "diagnostic_inventory.csv",inventory)
            dataset = transfer.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            metrics, audits, unsupported, source = [], [], [], []
            for arch in transfer.ARCHITECTURES:
                rows = run_architecture(ctx,dataset,selected,arch,pretrain,pretrained,out/arch,digest,args)
                for destination, values in zip((metrics,audits,unsupported,source),rows):
                    destination.extend(values)
            require(bool(metrics), "No supported sampled validation probe metrics")
            for name, rows in (("probe_source_fit.csv",source),("probe_per_vehicle.csv",metrics),("probe_summary.csv",aggregate_probe_metrics(metrics)),("sample_coverage.csv",audits)):
                train.atomic_csv(out / name, rows)
            f.atomic_json(out / "unsupported_probe_fields.json", unsupported)
            coverage = []
            for role in ("source","validation"):
                for task in ("A","B"):
                    values = [row for row in audits if row["architecture"] == "flat" and row["role"] == role and row["task"] == task]
                    probe_target = "restore" if task == "A" else "future_residual"
                    missing = sum(not any(key.split("|")[1] == probe_target and count > 0 for key,count in row["probe_selected_elements"].items()) for row in values)
                    coverage.append(dict(role=role,task=task,vehicles=len({row["vehicle_id"] for row in values}), selected_windows=len(values), windows_without_task_probe=missing,
                                         A_full_elements=sum(row["A_full_real_elements"] for row in values), A_last_elements=sum(row["A_last_real_elements"] for row in values),
                                         B_full_elements=sum(row["B_full_real_elements"] for row in values), B_history_mean_elements=sum(row["B_history_mean_elements"] for row in values),
                                         B_fallback_elements=sum(row["B_source_center_fallback_elements"] for row in values)))
            report = dict(status=STATUS, version=VERSION, config=config, config_sha256=digest,
                          training_roles=["source"], evaluation_roles=["validation"], target_used=False,
                          original_results_modified=False, encoder_frozen=True, source_scaler_refitted=False,
                          sample_windows=len(selected), source_probe_parameters_fitted_on_source_only=True,
                          sample_coverage=coverage,
                          full_ABC_reference_preserved=True, sampled_probe_replaces_original_tasks=False,
                          mechanism_established=False, confirmatory_result=False,
                          interpretation="linear decodability only; field-specific probes differ from original shared task heads; layer receptive fields differ")
            (out / "summary_report.txt").write_text(format_report(report,decomposition,metrics),encoding="utf-8")
            rt.write_completed(out,"diagnostic",report)
            print((out / "summary_report.txt").read_text(),end="",flush=True)
            return report
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,sqlite3.Error,KeyboardInterrupt) as exc:
            rt.fail(out,"diagnostic",exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MemoryError,sqlite3.Error) as error:
        parser_.exit(2, f"diagnose_shared failed; committed diagnostics preserved: {error}\n")
