#!/usr/bin/env python3
"""Neural pipeline."""


import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import preprocess as f
import statistical_baselines as baseline

VERSION = "CORAL-neural-pipeline"
CELL, PROBE, PACK, MOTOR, VEHICLE = range(5)
CHANNELS, FLAGS, PATCH_POINTS = 7, 9, 6
FIELDS = tuple(f.SCALAR_NAMES) + ("cell", "probe", "cell_relative", "cell_spread")
FIELD_ID = {name: i for i, name in enumerate(FIELDS)}
INPUT_KEYS = {"x", "entity_type", "entity_exists", "category_codes", "category_flags", "elapsed_seconds", "time_exists"}
PHASES = ("point30_remove", "tail60_remove", "B", "C")


def encode_inputs(inputs, input_mode="all"):

    if input_mode not in {"all", "cell-only"}: raise ValueError("unknown input scope")
    t = len(inputs["elapsed_seconds"])
    nc, npb = len(inputs["cell_exists"]), len(inputs["probe_exists"])
    nm = len(inputs["motor_exists"]) if "motor_values" in inputs else 1
    pack, motor_start, vehicle = nc+npb, nc+npb+1, nc+npb+1+nm
    n = vehicle+1
    layout = {"cell": list(range(nc)), "probe": list(range(nc, nc+npb)),
              "pack": pack, "motor": list(range(motor_start, vehicle)), "vehicle": vehicle,
              "legacy_scalar_motor": "motor_values" not in inputs}
    types = np.array([CELL]*nc+[PROBE]*npb+[PACK]+[MOTOR]*nm+[VEHICLE], np.int64)
    exists = np.ones(n, bool)
    exists[:nc] = inputs["cell_exists"]
    exists[nc:nc+npb] = inputs["probe_exists"]
    if "motor_exists" in inputs: exists[motor_start:vehicle] = inputs["motor_exists"]
    x = np.zeros((t, n, CHANNELS, FLAGS), np.float32)
    field_ids = np.full((n, CHANNELS), -1, np.int64)

    def put(entities, channel, field, values, visible, original, carried, age, artificial, unavailable, derived=False):
        entities = list(entities)
        if not entities: return
        arrays = [np.asarray(a).reshape(t, len(entities)) for a in
                  (values, visible, original, carried, age, artificial, unavailable)]
        v, vis, orig, carry, ages, mask, missing = arrays
        vis = vis.astype(bool)
        if not np.isfinite(v[vis]).all() or not np.isfinite(ages[vis]).all():
            raise ValueError("nonfinite visible value or age")

        parts = [np.where(vis, v, 0), vis, orig & vis, carry & vis,
                 np.where(vis, ages, 0)/300., mask, missing, np.ones(vis.shape),
                 np.full(vis.shape, derived)]
        x[:, entities, channel] = np.stack(parts, axis=-1)
        if field in FIELD_ID: field_ids[entities, channel] = FIELD_ID[field]

    def group(entities, channel, field, g, columns):
        put(entities, channel, field, *[inputs[f"{g}_{suffix}"][:, columns] for suffix in
            ("values", "visible", "original", "carried", "age_seconds", "artificial_mask", "unavailable")])

    group(layout["cell"], 0, "cell", "cell", list(range(nc)))
    if nc:
        visible = inputs["cell_visible"]
        zeros = np.zeros(visible.shape, bool)
        put(layout["cell"], 1, "cell_relative", inputs["cell_relative"], visible, zeros, zeros,
            inputs["cell_age_seconds"], inputs["cell_artificial_mask"], inputs["cell_unavailable"], True)
    group(layout["probe"], 0, "probe", "probe", list(range(npb)))
    for channel, name in enumerate(("pack_voltage", "pack_current", "soc", "temp_max", "temp_min")):
        group([pack], channel, name, "scalar", [f.SCALAR_NAMES.index(name)])
    for channel, field, visible_name, g in ((5, "cell_spread", "cell_spread_visible", "cell"),
                                           (6, "probe_mean", "probe_mean_visible", "probe")):
        visible = inputs[visible_name][:, None]
        source_visible = inputs[f"{g}_visible"]
        source_age = inputs[f"{g}_age_seconds"]
        age = np.max(np.where(source_visible, source_age, 0), axis=1, initial=0)[:, None]
        artificial = inputs[f"{g}_artificial_mask"].any(axis=1)[:, None]
        zeros = np.zeros(visible.shape, bool)
        put([pack], channel, field, inputs[field][:, None], visible, zeros, zeros, age,
            artificial, ~visible & ~artificial, True)
    for channel, name in enumerate(f.MOTOR_FIELDS):
        if "motor_values" in inputs:
            group(layout["motor"], channel, name, "motor", list(range(channel, nm*2, 2)))
        else:
            group(layout["motor"], channel, name, "scalar", [f.SCALAR_NAMES.index(name)])
    group([vehicle], 0, "speed", "scalar", [f.SCALAR_NAMES.index("speed")])
    cv = inputs["category_visible"]
    raw_codes = inputs["category_values"]

    codes = np.where(cv, np.where((raw_codes >= 0) & (raw_codes <= 253), raw_codes+1, 255), 0).astype(np.int64)
    category_flags = np.stack((cv, inputs["category_original"] & cv,
        inputs["category_carried"] & cv, np.where(cv, inputs["category_age_seconds"], 0)/300.), axis=-1).astype(np.float32)
    if input_mode == "cell-only":
        x[:, types != CELL] = 0
        exists[(types == PROBE) | (types == MOTOR)] = False
        codes[:] = 0; category_flags[:] = 0

    x[:, ~exists] = 0
    elapsed = np.asarray(inputs["elapsed_seconds"], np.float32)
    if not np.isfinite(elapsed).all() or np.any(elapsed > 0): raise ValueError("input exceeds cutoff")
    tensors = {"x": torch.from_numpy(x.reshape(t, n, CHANNELS*FLAGS)),
               "entity_type": torch.from_numpy(types), "entity_exists": torch.from_numpy(exists),
               "category_codes": torch.from_numpy(codes), "category_flags": torch.from_numpy(category_flags),
               "elapsed_seconds": torch.from_numpy(elapsed.copy()), "time_exists": torch.ones(t, dtype=torch.bool)}
    return tensors, layout, field_ids


def make_example(ep, row, scaler, settings, phase, qualified_fields=None, input_mode="all"):
    if phase not in PHASES: raise ValueError("unknown task stage")
    start, end = int(row["input_index_start"]), int(row["input_index_end"])
    cutoff = int(row["input_end_ns"])
    if int(ep["grid_time_ns"][end]) != cutoff: raise ValueError("input index and cutoff differ")
    seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
    scenario = "point" if phase.startswith("point") else "tail" if phase.startswith("tail") else "none"
    allowed, hidden = f.make_input(ep, start, end, scaler, scenario=scenario, seed=seed,
        fraction=.3, block_seconds=60, pack_voltage_policy="remove" if scenario != "none" else "keep")
    inputs, layout, field_ids = encode_inputs(allowed, input_mode)
    t, ne = inputs["x"].shape[:2]
    a, am = np.zeros((t, ne, CHANNELS), np.float32), np.zeros((t, ne, CHANNELS), bool)
    y, ym = np.zeros((ne, CHANNELS), np.float32), np.zeros((ne, CHANNELS), bool)
    c, cm = np.zeros(ne, np.float32), np.zeros(ne, bool)
    ranking_reason, future_elements = "not_requested", 0

    def permitted(task, track, field):
        return scaler["fields"][field]["available"] and (qualified_fields is None or field in qualified_fields.get((task, track), set()))

    def positions(g, column):
        if g == "cell": return layout["cell"][column], 0
        if g == "probe": return layout["probe"][column], 0
        if g == "motor": return layout["motor"][column//2], column % 2
        name = f.SCALAR_NAMES[column]
        if name in f.MOTOR_FIELDS: return layout["motor"][0], f.MOTOR_FIELDS.index(name)
        if name == "speed": return layout["vehicle"], 0
        return layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(name)

    if scenario != "none":
        for g, field, columns in baseline.field_specs(ep, scaler):
            if not permitted("A", phase, field): continue
            original = allowed[f"{g}_original"] | hidden[g]["target_mask"]
            columns = baseline.candidate_columns(row, ep, g, field, columns, "A", original, settings["min_observed_fraction"])
            stats = scaler["fields"][field]
            for j in columns:
                entity, channel = positions(g, j)
                mask = hidden[g]["target_mask"][:, j]
                values = hidden[g]["values"][:, j]
                a[:, entity, channel] = np.where(mask, (values-stats["center"])/stats["scale"], 0)
                am[:, entity, channel] = mask
    elif phase == "B":
        future = f.prediction_target(ep, cutoff, 300, settings["future_tolerance_seconds"])
        for g, field, columns in baseline.field_specs(ep, scaler):
            if not permitted("B", "H300", field): continue
            columns = baseline.candidate_columns(row, ep, g, field, columns, "B", allowed[f"{g}_original"], settings["min_observed_fraction"])
            stats = scaler["fields"][field]
            for j in columns:
                entity, channel = positions(g, j)
                if future[g]["valid"][j]:
                    y[entity, channel] = (future[g]["values"][j]-stats["center"])/stats["scale"]
                    ym[entity, channel] = True

                    raw_row = int(future[g]["raw_row"][j])
                    if np.any(ep["raw_time_ns"][ep["raw_row"] == raw_row] <= cutoff): raise ValueError("forecast target references past observations")
        if f.truth(row["B_cell"]):
            for field in ("cell_relative", "cell_spread"):
                if not permitted("B", "H300", field): continue
                stats = scaler["fields"][field]
                if field == "cell_relative":
                    for j, entity in enumerate(layout["cell"]):
                        if future[field]["valid"][j]:
                            y[entity, 1] = (future[field]["values"][j]-stats["center"])/stats["scale"]
                            ym[entity, 1] = True
                elif future[field] is not None:
                    y[layout["pack"], 5] = (future[field]-stats["center"])/stats["scale"]
                    ym[layout["pack"], 5] = True
        future_elements = int(ym.sum())
    elif f.truth(row["C_candidate"]) and (qualified_fields is None or "low_voltage_ranking" in qualified_fields.get(("C", "H300"), set())):
        ranking = f.ranking_target(ep, cutoff, 300, scaler["fields"]["cell"]["resolution"],
            settings["future_tolerance_seconds"], settings["min_future_fraction"], settings["min_cell_fraction"])
        ranking_reason = ranking["reason"]
        if ranking["eligible"]:
            if np.any(ranking["raw_times_ns"] <= cutoff) or len(np.unique(ranking["raw_rows"])) != len(ranking["raw_rows"]):
                raise ValueError("invalid ranking label times or duplicates")
            c[layout["cell"]] = ranking["relevance"]
            cm[layout["cell"]] = ranking["eligible_cells"]
    elif phase == "C": ranking_reason = "not_qualified_candidate"
    if input_mode == "cell-only":
        valid_fields = np.isin(field_ids, [FIELD_ID[n] for n in ("cell", "cell_relative", "cell_spread")])
        am &= valid_fields[None]; ym &= valid_fields
    for values, mask in ((a, am), (y, ym), (c, cm)):
        if not np.isfinite(values[mask]).all(): raise ValueError("nonfinite target")
    targets = {"a": torch.from_numpy(a), "a_mask": torch.from_numpy(am),
               "b": torch.from_numpy(y), "b_mask": torch.from_numpy(ym),
               "c": torch.from_numpy(c), "c_mask": torch.from_numpy(cm),
               "field_index": torch.from_numpy(field_ids)}
    return {"inputs": inputs, "targets": targets, "layout": layout,
            "audit": {"window_id": row["window_id"], "vehicle_id": row["vehicle_id"], "phase": phase,
                      "A_targets": int(am.sum()), "B_targets": int(ym.sum()), "C_targets": int(cm.sum()),
                      "C_status": ranking_reason, "B_real_future_elements_before_input_scope": future_elements}}


def collate_examples(examples):
    if not examples: raise ValueError("empty batch")
    sizes = [e["inputs"]["x"].shape for e in examples]
    if len({s[0] for s in sizes}) != 1: raise ValueError("inconsistent grid lengths in batch")
    batch, t, ne = len(examples), sizes[0][0], max(s[1] for s in sizes)
    inputs = {"x": torch.zeros(batch, t, ne, CHANNELS*FLAGS),
              "entity_type": torch.full((batch, ne), -1, dtype=torch.long),
              "entity_exists": torch.zeros(batch, ne, dtype=torch.bool),
              "category_codes": torch.zeros(batch, t, 3, dtype=torch.long),
              "category_flags": torch.zeros(batch, t, 3, 4),
              "elapsed_seconds": torch.zeros(batch, t), "time_exists": torch.zeros(batch, t, dtype=torch.bool)}
    targets = {"a": torch.zeros(batch, t, ne, CHANNELS), "a_mask": torch.zeros(batch, t, ne, CHANNELS, dtype=torch.bool),
               "b": torch.zeros(batch, ne, CHANNELS), "b_mask": torch.zeros(batch, ne, CHANNELS, dtype=torch.bool),
               "c": torch.zeros(batch, ne), "c_mask": torch.zeros(batch, ne, dtype=torch.bool),
               "field_index": torch.full((batch, ne, CHANNELS), -1, dtype=torch.long)}
    for i, example in enumerate(examples):
        n = sizes[i][1]
        for key, tensor in example["inputs"].items():
            if key == "x": inputs[key][i, :, :n] = tensor
            elif key in ("entity_type", "entity_exists"): inputs[key][i, :n] = tensor
            else: inputs[key][i] = tensor
        for key, tensor in example["targets"].items():
            if key in ("a", "a_mask"): targets[key][i, :, :n] = tensor
            else: targets[key][i, :n] = tensor
    return inputs, targets


def to_device(tensors, device):
    return {key: value.to(device) for key, value in tensors.items()}


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, width*4), nn.GELU(), nn.Linear(width*4, width))

    def forward(self, x, mask=None, padding=None):
        normalized = self.norm1(x)
        x = x+self.attention(normalized, normalized, normalized, attn_mask=mask,
                             key_padding_mask=padding, need_weights=False)[0]
        x = x+self.ff(self.norm2(x))
        return x if padding is None else x.masked_fill(padding[..., None], 0)


class CoralModel(nn.Module):

    def __init__(self, architecture="hierarchical", width=64, layers=2, heads=4):
        super().__init__()
        if architecture not in {"flat", "hierarchical"} or width <= 0 or layers <= 0 or width % heads:
            raise ValueError("invalid model architecture or capacity")
        self.architecture, self.heads, self.width = architecture, heads, width
        self.point = nn.Linear(CHANNELS*FLAGS, width)
        self.category = nn.ModuleList([nn.Embedding(256, width, padding_idx=0) for _ in range(3)])
        self.category_flags = nn.Linear(12, width)
        self.time = nn.Linear(1, width)
        self.patch = nn.Linear(width*PATCH_POINTS, width)
        self.type_embedding = nn.Embedding(5, width)
        self.spatial = AttentionBlock(width, heads)
        self.temporal = nn.ModuleList([AttentionBlock(width, heads) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(width)
        self.restore = nn.Linear(width, PATCH_POINTS*CHANNELS)
        self.predict = nn.Linear(width, CHANNELS)
        self.rank = nn.Linear(width, 1)

    def forward(self, batch):
        if set(batch) != INPUT_KEYS: raise ValueError("network requires allowed inputs only")
        x, exists, types = batch["x"], batch["entity_exists"], batch["entity_type"]
        b, t, ne, _ = x.shape
        if torch.any((types[exists] < 0) | (types[exists] >= 5)) or not torch.all(exists.any(dim=1)):
            raise ValueError("invalid component type or presence")
        x = torch.where(exists[:, None, :, None] & batch["time_exists"][:, :, None, None], x, 0.)
        channels = x.reshape(b, t, ne, CHANNELS, FLAGS)
        visible = channels[..., 1].bool() & channels[..., 7].bool()
        pieces = list(channels.unbind(dim=-1))
        pieces[0] = torch.where(visible, pieces[0], 0.)
        pieces[4] = torch.where(visible, pieces[4], 0.)
        x = torch.stack(pieces, dim=-1).reshape(b, t, ne, CHANNELS*FLAGS)
        point = self.point(x)+self.time(batch["elapsed_seconds"][:, :, None]/300.)[:, :, None]
        cat_visible = batch["category_flags"][..., 0].bool()
        codes = torch.where(cat_visible, batch["category_codes"], 0)
        flags = torch.where(cat_visible[..., None], batch["category_flags"], 0.)
        category = sum(embedding(codes[:, :, j]) for j, embedding in enumerate(self.category))
        category = category+self.category_flags(flags.reshape(b, t, 12))
        point = point+category[:, :, None]*(types == VEHICLE)[:, None, :, None]
        point = point*batch["time_exists"][:, :, None, None]*exists[:, None, :, None]
        pad = (-t) % PATCH_POINTS
        point = F.pad(point, (0, 0, 0, 0, pad, 0))
        patches = (t+pad)//PATCH_POINTS
        point = point.reshape(b, patches, PATCH_POINTS, ne, self.width).permute(0, 1, 3, 2, 4)
        encoded = self.patch(point.reshape(b, patches, ne, PATCH_POINTS*self.width))
        encoded = encoded+self.type_embedding(types.clamp(min=0))[:, None]
        encoded = encoded*exists[:, None, :, None]
        spatial = encoded.reshape(b*patches, ne, self.width)
        expanded_types = types[:, None].expand(b, patches, ne).reshape(b*patches, ne)
        present = exists[:, None].expand(b, patches, ne).reshape(b*patches, ne)
        allowed = torch.ones((b*patches, ne, ne), device=x.device, dtype=torch.bool)
        if self.architecture == "hierarchical":
            allowed[:] = False

            pairs = ((CELL, PACK), (PROBE, PACK), (PACK, CELL), (PACK, PROBE),
                     (PACK, MOTOR), (PACK, VEHICLE), (MOTOR, PACK), (MOTOR, VEHICLE),
                     (VEHICLE, PACK), (VEHICLE, MOTOR))
            for source, target in pairs:
                allowed |= (expanded_types == source)[:, :, None] & (expanded_types == target)[:, None, :]
            allowed |= torch.eye(ne, device=x.device, dtype=torch.bool)[None]

        allowed |= (~present)[:, :, None] & present[:, None, :]
        mask = (~allowed).repeat_interleave(self.heads, dim=0)
        for _ in range(2): spatial = self.spatial(spatial, mask=mask, padding=~present)

        temporal = spatial.reshape(b, patches, ne, self.width).permute(0, 2, 1, 3).reshape(b*ne, patches, self.width)
        causal = torch.ones(patches, patches, dtype=torch.bool, device=x.device).triu(1)
        for block in self.temporal: temporal = block(temporal, mask=causal)
        encoded = self.output_norm(temporal).reshape(b, ne, patches, self.width).permute(0, 2, 1, 3)
        encoded = encoded*exists[:, None, :, None]
        a = self.restore(encoded).reshape(b, patches, ne, PATCH_POINTS, CHANNELS).permute(0, 1, 3, 2, 4)
        a = a.reshape(b, patches*PATCH_POINTS, ne, CHANNELS)[:, pad:]
        y = self.predict(encoded[:, -1])
        c = torch.sigmoid(self.rank(encoded[:, -1])).squeeze(-1)
        vehicle = (types == VEHICLE) & exists
        system = (encoded[:, -1]*vehicle[..., None]).sum(dim=1)/vehicle.sum(dim=1).clamp(min=1)[:, None]
        return {"a": a*exists[:, None, :, None], "b": y*exists[..., None],
                "c": c*((types == CELL) & exists), "system": system, "encoded": encoded}


def supervised_loss(outputs, targets):

    losses, count = [], 0
    for i in range(len(targets["c"])):
        terms = []
        for task in ("a", "b"):
            mask = targets[task+"_mask"][i]
            if not mask.any(): continue
            ids = targets["field_index"][i]
            if task == "a": ids = ids[None].expand(mask.shape[0], -1, -1)
            for field in torch.unique(ids[mask]):
                if int(field) < 0: raise ValueError("target lacks field semantics")
                selected = mask & (ids == field)
                terms.append(F.huber_loss(outputs[task][i][selected].float(), targets[task][i][selected], reduction="mean", delta=1.))
            count += int(mask.sum())
        mask = targets["c_mask"][i]
        if mask.any():
            terms.append(F.huber_loss(outputs["c"][i][mask].float(), targets["c"][i][mask], reduction="mean", delta=1.))
            count += int(mask.sum())
        if terms: losses.append(torch.stack(terms).mean())
    if not losses: return None, 0

    return torch.stack(losses).mean(), count


def assert_tensor_inputs_equal(before, after, name):
    if set(before) != set(after) or any(not torch.equal(before[k], after[k]) for k in before):
        raise ValueError(name+"changed allowed inputs")


def assert_outputs_equal(before, after, name, permutation=None):
    for key in before:
        expected = before[key]
        if permutation is not None:
            if key == "a": expected = expected[:, :, permutation]
            elif key in ("b", "c"): expected = expected[:, permutation]
            elif key == "encoded": expected = expected[:, :, permutation]
        if not torch.isfinite(after[key]).all() or not torch.allclose(expected, after[key], atol=3e-5, rtol=1e-4):
            raise ValueError(name+" network output "+key+" inconsistent or nonfinite")


def check_neural_window(ep, row, scaler, settings, model, device="cpu", input_mode="all"):

    training = model.training; model.eval()
    start, end, cutoff = int(row["input_index_start"]), int(row["input_index_end"]), int(row["input_end_ns"])
    results = {}
    try:
        with torch.no_grad():
            for phase in ("point30_remove", "tail60_remove", "B"):
                example = make_example(ep, row, scaler, settings, phase, input_mode=input_mode)
                inputs, _ = collate_examples([example]); inputs = to_device(inputs, device)
                predicted = model(inputs)
                if any(not torch.isfinite(v).all() for v in predicted.values()): raise ValueError("nonfinite model output")
                changed = {k: v.copy() for k, v in ep.items()}
                future = ep["raw_time_ns"] > cutoff
                for g in f.groups_for(ep):
                    changed[f"{g}_values"][future] = 123456
                    changed[f"{g}_valid"][future] = False
                    if f"{g}_quality" in changed: changed[f"{g}_quality"][future] = 255
                counter = make_example(changed, row, scaler, settings, phase, input_mode=input_mode)
                tensor, _ = collate_examples([counter]); tensor = to_device(tensor, device)
                assert_tensor_inputs_equal(inputs, tensor, "future values or quality flags")
                assert_outputs_equal(predicted, model(tensor), "future values or quality flags")
                results[phase+"_future"] = True
                scenario = "point" if phase.startswith("point") else "tail" if phase.startswith("tail") else "none"
                seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
                permitted, _ = f.make_input(ep, start, end, scaler, scenario=scenario, seed=seed,
                    fraction=.3, block_seconds=60, pack_voltage_policy="remove" if scenario != "none" else "keep")
                placeholder = {k: v.copy() for k, v in permitted.items()}
                for g in f.groups_for(ep): placeholder[f"{g}_values"][~placeholder[f"{g}_visible"]] = 987654
                placeholder["cell_relative"][~placeholder["cell_visible"]] = 987654
                for field in ("cell_spread", "probe_mean"):
                    placeholder[field][~placeholder[field+"_visible"]] = 987654
                encoded, _, _ = encode_inputs(placeholder, input_mode)
                altered = dict(example, inputs=encoded)
                tensor, _ = collate_examples([altered]); tensor = to_device(tensor, device)
                assert_tensor_inputs_equal(inputs, tensor, "masked placeholders")
                assert_outputs_equal(predicted, model(tensor), "masked placeholders")
                results[phase+"_placeholder"] = True
                if scenario != "none":
                    changed = {k: v.copy() for k, v in ep.items()}
                    aligned = f.align_episode(ep, ep["grid_time_ns"][start:end+1])
                    for g in f.groups_for(ep):
                        if g == "category": continue
                        for j in range(aligned[g]["raw_index"].shape[1]):
                            hidden = aligned[g]["raw_index"][:, j][permitted[f"{g}_artificial_mask"][:, j]]
                            hidden = np.unique(hidden[hidden >= 0])
                            changed[f"{g}_values"][hidden, j] += 1234
                    counter = make_example(changed, row, scaler, settings, phase, input_mode=input_mode)
                    tensor, _ = collate_examples([counter]); tensor = to_device(tensor, device)
                    assert_tensor_inputs_equal(inputs, tensor, "artificially hidden values")
                    assert_outputs_equal(predicted, model(tensor), "artificially hidden values")
                    results[phase+"_hidden"] = True

            example = make_example(ep, row, scaler, settings, "B", input_mode=input_mode)
            inputs, _ = collate_examples([example]); inputs = to_device(inputs, device)
            predicted = model(inputs)
            changed = {k: v.copy() for k, v in ep.items()}
            if "motor_ids" in changed: changed["motor_ids"] = np.array([str(i+9000) for i in range(len(changed["motor_ids"]))])
            altered_row = dict(row, vehicle_id="audit_renamed_vehicle")
            counter = make_example(changed, altered_row, scaler, settings, "B", input_mode=input_mode)
            tensor, _ = collate_examples([counter]); tensor = to_device(tensor, device)
            assert_tensor_inputs_equal(inputs, tensor, "vehicle or motor identifier")
            assert_outputs_equal(predicted, model(tensor), "vehicle or motor identifier")
            results["identity_metadata"] = True
            for kind, name in ((CELL, "cell"), (PROBE, "probe"), (MOTOR, "motor")):
                permutation = torch.arange(inputs["x"].shape[2], device=device)
                selected = torch.nonzero(inputs["entity_type"][0] == kind).flatten()
                permutation[selected] = selected.flip(0)
                tensor = {k: v.clone() for k, v in inputs.items()}
                tensor["x"] = tensor["x"][:, :, permutation]
                for key in ("entity_type", "entity_exists"): tensor[key] = tensor[key][:, permutation]
                assert_outputs_equal(predicted, model(tensor), name+"permutation", permutation)
                results[name+"_permutation"] = True
            doubled, _ = collate_examples([example, example]); doubled = to_device(doubled, device)
            out = model(doubled)
            assert_outputs_equal(predicted, {k: v[:1] for k, v in out.items()}, "batch isolation")
            results["batch_separation"] = True
            missing = {k: v.copy() for k, v in permitted.items()}
            for g in f.groups_for(ep):
                for suffix in ("visible", "original", "carried"): missing[f"{g}_{suffix}"][:] = False
                missing[f"{g}_values"][:] = 0
            missing["cell_relative"][:] = 0
            for field in ("cell_spread", "probe_mean"):
                missing[field][:] = 0; missing[field+"_visible"][:] = False
            encoded, _, _ = encode_inputs(missing, input_mode)
            tensor, _ = collate_examples([dict(example, inputs=encoded)]); tensor = to_device(tensor, device)
            if any(not torch.isfinite(v).all() for v in model(tensor).values()): raise ValueError("nonfinite output for missing subsystem")
            results["all_observations_missing_finite"] = True
    finally:
        model.train(training)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", required=True)
    parser.parse_args()
    counts = {kind: sum(p.numel() for p in CoralModel(kind).parameters()) for kind in ("flat", "hierarchical")}
    print(json.dumps({"version": VERSION, "input_keys": sorted(INPUT_KEYS), "numeric_channels": CHANNELS,
        "features_per_channel": FLAGS, "patch_points": PATCH_POINTS, "target_fields": list(FIELDS),
        "additional_input_only_fields": ["probe_mean"],
        "default_parameter_counts": counts, "training_executed": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
