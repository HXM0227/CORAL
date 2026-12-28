#!/usr/bin/env python3
"""Shared tasks."""


import sys
import sampling_keys as sampling
sys.dont_write_bytecode = True

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import preprocess as f
import statistical_baselines as b
import training_data as d
import neural_pipeline as n
import b_readout as br

VERSION = "CORAL-shared-tasks"
OBJECTIVES = ("sensor", "subsystem", "future")
SUBSYSTEMS = ("Cell", "Motor", "Pack")
SCHEDULE = ("sensor", "sensor", "subsystem", "future", "future")
HEAD_PREFIXES = ("restore.", "predict.", "rank.")
WINDOWS_PER_VEHICLE = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def objective_step(step):
    """Return objective and its independent, zero-based vehicle-cycle ordinal."""
    _require(isinstance(step, int) and not isinstance(step, bool) and step >= 0,
             "Objective update index must be a nonnegative integer")
    cycles, offset = divmod(step, len(SCHEDULE))
    objective = SCHEDULE[offset]
    return objective, cycles * SCHEDULE.count(objective) + SCHEDULE[:offset].count(objective)


def _position(group, column, layout):
    if group in ("cell", "probe"):
        return layout[group][column], 0
    if group == "motor":
        return layout["motor"][column // 2], column % 2
    field = f.SCALAR_NAMES[column]
    if field in f.MOTOR_FIELDS:
        return layout["motor"][0], f.MOTOR_FIELDS.index(field)
    if field == "speed":
        return layout["vehicle"], 0
    return layout["pack"], ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min").index(field)


def _subsystem_example(ep, row, scaler, settings, subsystem):
    start, end = int(row["input_index_start"]), int(row["input_index_end"])
    _require(int(ep["grid_time_ns"][end]) == int(row["input_end_ns"]),
             "Input index and service cutoff disagree")
    seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
    allowed, hidden = f.make_input(ep, start, end, scaler, scenario="subsystem", seed=seed,
                                  subsystem=subsystem, pack_voltage_policy="remove")
    inputs, layout, field_ids = n.encode_inputs(allowed)
    times, entities = inputs["x"].shape[:2]
    values = np.zeros((times, entities, n.CHANNELS), np.float32)
    mask = np.zeros(values.shape, bool)
    field_counts = Counter()
    for group, field, columns in b.field_specs(ep, scaler):

        # scalar motor slots may never duplicate it as inputs or supervision.
        if group == "scalar" and "motor_values" in ep and field in f.MOTOR_FIELDS:
            continue
        originals = allowed[group + "_original"] | hidden[group]["target_mask"]
        columns = b.candidate_columns(row, ep, group, field, columns, "A", originals,
                                      settings["min_observed_fraction"])
        stats = scaler["fields"][field]
        for column in columns:
            entity, channel = _position(group, column, layout)
            actual = hidden[group]["target_mask"][:, column]
            original_values = hidden[group]["values"][:, column]
            _require(np.isfinite(original_values[actual]).all(), "Subsystem target is not finite")
            normalized = np.zeros(times, np.float32)
            normalized[actual] = (original_values[actual] - stats["center"]) / stats["scale"]
            _require(np.isfinite(normalized[actual]).all(), "Normalized subsystem target is not finite")
            values[:, entity, channel], mask[:, entity, channel] = normalized, actual
            field_counts[field] += int(actual.sum())
    targets = {"a": torch.from_numpy(values), "a_mask": torch.from_numpy(mask),
               "b": torch.zeros(entities, n.CHANNELS),
               "b_mask": torch.zeros(entities, n.CHANNELS, dtype=torch.bool),
               "c": torch.zeros(entities), "c_mask": torch.zeros(entities, dtype=torch.bool),
               "field_index": torch.from_numpy(field_ids)}
    primary_fields = {"Cell": {"cell"}, "Motor": set(f.MOTOR_FIELDS),
                      "Pack": {"cell", "probe"} | {field for field in f.SCALAR_NAMES
                                                   if f.SCALARS[field][2] == "Pack"}}[subsystem]
    primary_count = sum(count for field, count in field_counts.items() if field in primary_fields)
    return {"inputs": inputs, "targets": targets, "layout": layout,
            "audit": {"window_id": row["window_id"], "vehicle_id": row["vehicle_id"],
                      "phase": "subsystem_remove", "subsystem": subsystem,
                      "A_targets": int(mask.sum()), "B_targets": 0, "C_targets": 0,
                      "C_status": "not_requested", "B_real_future_elements_before_input_scope": 0,
                      "field_target_counts": dict(field_counts),
                      "primary_subsystem_target_count": primary_count,
                      "qualification": "source_self_supervision_original_A_candidate_column_coverage",
                      "pack_voltage_policy": "remove"}}


def make_pretrain_example(ep, row, scaler, settings, objective):
    """Build one independent genuine-label objective, never a synthetic fill target."""
    _require(objective in OBJECTIVES, "Unknown shared pretraining objective")
    if objective == "sensor":
        example = n.make_example(ep, row, scaler, settings, "point30_remove", qualified_fields=None)
    elif objective == "future":
        example = n.make_example(ep, row, scaler, settings, "B", qualified_fields=None)
    else:
        first = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16) % len(SUBSYSTEMS)
        attempts = []
        for offset in range(len(SUBSYSTEMS)):
            subsystem = SUBSYSTEMS[(first + offset) % len(SUBSYSTEMS)]
            example = _subsystem_example(ep, row, scaler, settings, subsystem)
            attempts.append(subsystem)
            if d.real_count(example) and example["audit"]["primary_subsystem_target_count"] > 0:
                break
        example["audit"]["subsystem_attempts"] = attempts
        if not example["audit"]["primary_subsystem_target_count"]:
            # Dependency closure can hide a Pack scalar even when the primary
            # Cell group has no qualified real labels. Such a window is not a
            # Cell reconstruction example; try the next group or reject it.
            example["targets"]["a"].zero_()
            example["targets"]["a_mask"].zero_()
            example["audit"]["A_targets"] = 0
            example["audit"]["field_target_counts"] = {}
            example["audit"]["subsystem"] = None
    example["audit"]["objective"] = objective
    example["audit"]["target_count"] = d.real_count(example)
    if objective == "future":
        base, available = br.protocol_base(ep, row, scaler)
        example["past_base"], example["past_available"] = torch.from_numpy(base), torch.from_numpy(available)
    else:
        example["past_base"] = torch.zeros_like(example["targets"]["b"])
        example["past_available"] = torch.zeros_like(example["targets"]["b_mask"])
    return example


def _cache_path(root, record):
    path = (root / record["cache_file"]).resolve()
    _require(root in path.parents, "Source cache path escapes the original SUPERVISED directory")
    _require(path.is_file() and f.sha256(path) == record["cache_sha256"], "Original source cache SHA changed")
    return path


def _source_inventory(source_manifest):
    sources = source_manifest["source_vehicles"]
    _require(len(sources) == len(set(sources)) and bool(sources), "Empty or duplicate source vehicle inventory")
    records, seen = defaultdict(list), set()
    for index, record in enumerate(source_manifest["records"]):
        row, episode = record["window"], record["episode"]
        vehicle = row["vehicle_id"]
        _require(vehicle in sources and episode["vehicle_id"] == vehicle,
                 "Pretraining cache references a non-source vehicle")
        key = (vehicle, row["window_id"])
        _require(key not in seen, "Duplicate original source window")
        seen.add(key)
        records[vehicle].append(index)
    return sorted(sources), records


def _validate_pool_records(records, originals, vehicle=None):
    seen, counts = set(), Counter()
    for record in records:
        index = record["record_index"]
        _require(isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(originals),
                 "Pretraining pool original record index invalid")
        original = originals[index]
        objective, source = record["objective"], original["window"]["vehicle_id"]
        _require(bool(set(original["tasks"]) & {"A", "B"}),
                 "Pretraining may not use a cache selected only by C/ranking qualification")
        _require(objective in OBJECTIVES and record["vehicle_id"] == source
                 and record["window_id"] == original["window"]["window_id"]
                 and (vehicle is None or source == vehicle), "Pretraining pool window identity changed")
        _require(isinstance(record["target_count"], int) and record["target_count"] > 0,
                 "Pretraining pool contains no genuine target")
        key = (index, objective)
        _require(key not in seen, "Duplicate pretraining objective/window")
        seen.add(key)
        counts[(source, objective)] += 1
        _require(counts[(source, objective)] <= WINDOWS_PER_VEHICLE,
                 "Pretraining source objective exceeds the frozen window cap")
        _require((objective == "subsystem" and record["subsystem"] in SUBSYSTEMS)
                 or (objective != "subsystem" and record["subsystem"] is None), "Pool subsystem audit changed")


def prepare_pool(supervised_dir, source_manifest, scaler, settings, out, config_sha):
    """Freeze at most 64 unique existing windows per source vehicle/objective.

    Each vehicle commits an atomic JSON plus a checksum state.  A missing state
    is an interrupted, uncommitted vehicle and is regenerated.  An existing state
    must verify exactly; a global/configuration mismatch never becomes a data skip.
    """
    source_root, output = Path(supervised_dir).resolve(), Path(out).resolve()
    _require(output != source_root and source_root not in output.parents and output not in source_root.parents,
             "Pool output overlaps original SUPERVISED data")
    root = output / "pretrain_source_pool"
    root.mkdir(parents=True, exist_ok=True)
    sources, inventory = _source_inventory(source_manifest)
    source_sha = b.canonical_hash(source_manifest)
    all_records, vehicles = [], []
    for ordinal, vehicle in enumerate(sources, 1):
        name = hashlib.sha256(vehicle.encode()).hexdigest()
        path, state_path = root / (name + ".json"), root / (name + ".state.json")
        if state_path.exists():
            state = b.read_json(state_path)
            _require(state["config_sha256"] == config_sha and state["source_manifest_identity"] == source_sha,
                     "Pretraining pool checkpoint configuration changed")
            _require(path.is_file() and f.sha256(path) == state["record_sha256"],
                     "Pretraining pool vehicle checkpoint changed")
            saved = b.read_json(path)
            _require(saved["vehicle_id"] == vehicle, "Pretraining pool vehicle changed")
            _validate_pool_records(saved["records"], source_manifest["records"], vehicle)
            for index in {record["record_index"] for record in saved["records"]}:
                _cache_path(source_root, source_manifest["records"][index])
        else:
            counts, targets, rejections, records = Counter(), Counter(), Counter(), []
            eligible = [index for index in inventory[vehicle]
                        if set(source_manifest["records"][index]["tasks"]) & {"A", "B"}]
            rejections["ranking_only_cached_window_not_used"] = len(inventory[vehicle]) - len(eligible)
            indices = sorted(eligible, key=lambda index: hashlib.sha256(
                (sampling.TRAINING_ORDER + vehicle + ":" + source_manifest["records"][index]["window"]["window_id"]).encode()).hexdigest())
            for index in indices:
                original = source_manifest["records"][index]
                objectives = [objective for objective in OBJECTIVES if counts[objective] < WINDOWS_PER_VEHICLE]
                if not objectives:
                    break
                ep = f.open_episode(_cache_path(source_root, original))
                for objective in objectives:
                    task = "B" if objective == "future" else "A"
                    if not d.candidate(original["window"], task):
                        rejections[objective + ":not_original_candidate"] += 1
                        continue
                    example = make_pretrain_example(ep, original["window"], scaler, settings, objective)
                    count = d.real_count(example)
                    if not count:
                        rejections[objective + ":no_genuine_target"] += 1
                        continue
                    records.append({"record_index": index, "objective": objective, "target_count": count,
                                    "vehicle_id": vehicle, "window_id": original["window"]["window_id"],
                                    "subsystem": example["audit"].get("subsystem")})
                    counts[objective] += 1
                    targets[objective] += count
            saved = {"vehicle_id": vehicle, "records": records,
                     "selected_windows_by_objective": {objective: counts[objective] for objective in OBJECTIVES},
                     "real_targets_by_objective": {objective: targets[objective] for objective in OBJECTIVES},
                     "objective_rejections": dict(rejections)}
            f.atomic_json(path, saved)
            f.atomic_json(state_path, {"config_sha256": config_sha, "source_manifest_identity": source_sha,
                                       "record_sha256": f.sha256(path)})
        all_records.extend(saved["records"])
        vehicles.append({key: value for key, value in saved.items() if key != "records"})
        print(f"Shared source pool {ordinal}/{len(sources)} {vehicle} {saved['selected_windows_by_objective']}", flush=True)
    _validate_pool_records(all_records, source_manifest["records"])
    objective_vehicles = {objective: sorted({record["vehicle_id"] for record in all_records if record["objective"] == objective})
                          for objective in OBJECTIVES}
    _require(all(objective_vehicles.values()), "One shared objective has no genuine source training pool")
    manifest = {"version": VERSION, "config_sha256": config_sha, "source_manifest_identity": source_sha,
                "source_vehicles": sources, "selection": "original_A_B_cached_windows_fixed_hash_unique_per_vehicle_objective_cap64",
                "windows_per_vehicle_objective": WINDOWS_PER_VEHICLE,
                "qualification": "source_self_supervision_original_candidates_no_validation_qualification",
                "objective_vehicles": objective_vehicles,
                "objective_windows": {objective: sum(record["objective"] == objective for record in all_records) for objective in OBJECTIVES},
                "objective_real_targets": {objective: sum(record["target_count"] for record in all_records if record["objective"] == objective)
                                           for objective in OBJECTIVES},
                "vehicles": vehicles, "records": all_records}
    path, state_path = output / "pretrain_source_manifest.json", output / "pretrain_source_manifest_state.json"
    if state_path.exists():
        state = b.read_json(state_path)
        _require(state["config_sha256"] == config_sha and path.is_file()
                 and state["manifest_sha256"] == f.sha256(path) and b.read_json(path) == manifest,
                 "Frozen joint pretraining source manifest changed")
    else:
        f.atomic_json(path, manifest)
        f.atomic_json(state_path, {"config_sha256": config_sha, "manifest_sha256": f.sha256(path)})
    return manifest


class PretrainData:
    """Byte-bounded source examples; cache_mib is MiB, not a byte count."""
    def __init__(self, supervised_dir, source_manifest, pool_manifest, scaler, settings, cache_mib=256):
        self.root, self.originals = Path(supervised_dir).resolve(), source_manifest["records"]
        sources, _ = _source_inventory(source_manifest)
        _require(pool_manifest["source_vehicles"] == sources
                 and pool_manifest["source_manifest_identity"] == b.canonical_hash(source_manifest),
                 "Pretraining pool is not tied to this original source manifest")
        _require(np.isfinite(cache_mib) and cache_mib >= 0, "Cache MiB must be finite and nonnegative")
        self.records, self.scaler, self.settings = pool_manifest["records"], scaler, settings
        _validate_pool_records(self.records, self.originals)
        self.examples, self.verified = d.ByteLRU(int(cache_mib * 2**20)), set()
        self.pools = defaultdict(lambda: defaultdict(list))
        for index, record in enumerate(self.records):
            self.pools[record["objective"]][record["vehicle_id"]].append(index)
        _require(all(self.pools[objective] for objective in OBJECTIVES), "Missing source objective pool")

    def example(self, index):
        value = self.examples.get(index)
        if value is not None:
            return value
        record = self.records[index]
        original = self.originals[record["record_index"]]
        path = (self.root / original["cache_file"]).resolve()
        if path not in self.verified:
            _cache_path(self.root, original)
            self.verified.add(path)
        value = make_pretrain_example(f.open_episode(path), original["window"], self.scaler, self.settings, record["objective"])
        _require(d.real_count(value) == record["target_count"] and value["audit"].get("subsystem") == record["subsystem"],
                 "Cached source objective genuine targets or selected subsystem changed")
        value["audit"].update(source_cache=original["cache_file"], cache_sha256=original["cache_sha256"],
                               source_record_index=record["record_index"])
        return self.examples.put(index, value)

    def sample(self, objective, ordinal, batch_size):
        _require(objective in OBJECTIVES and isinstance(ordinal, int) and ordinal >= 0
                 and isinstance(batch_size, int) and batch_size > 0, "Invalid source sampling request")
        vehicles = sorted(self.pools[objective])
        vehicle = vehicles[ordinal % len(vehicles)]
        choices = self.pools[objective][vehicle]
        indices = [choices[((ordinal // len(vehicles)) * batch_size + number) % len(choices)] for number in range(batch_size)]
        return [self.example(index) for index in indices]


def collate(examples):
    """Original input/target batches plus a target-free future baseline tensor."""
    inputs, targets = n.collate_examples(examples)
    base = torch.zeros_like(targets["b"])
    for index, example in enumerate(examples):
        value = example["past_base"]
        _require(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                 and value.shape == example["targets"]["b"].shape and bool(torch.isfinite(value).all()),
                 "Shared source past baseline has invalid shape, dtype or finite values")
        base[index, :value.shape[0]] = value
    return inputs, targets, base


def encoder_state(model):
    """Return CPU copies of backbone parameters/buffers, excluding all three heads."""
    _require(isinstance(model, n.CoralModel), "Encoder state requires the CoralModel backbone")
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if not name.startswith(HEAD_PREFIXES)}


def encoder_digest(model):
    """Stable digest of names, dtypes, shapes and bytes of the pure backbone."""
    digest = hashlib.sha256()
    for name, tensor in sorted(encoder_state(model).items()):
        tensor = tensor.contiguous()
        descriptor = json.dumps([name, str(tensor.dtype), list(tensor.shape)],
                                ensure_ascii=True, separators=(",", ":")).encode()
        payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(descriptor).to_bytes(8, "big")); digest.update(descriptor)
        digest.update(len(payload).to_bytes(8, "big")); digest.update(payload)
    return digest.hexdigest()


def load_encoder_payload(payload, device="cpu"):
    """Load a pure encoder export; architecture/capacity and state must agree."""
    _require(isinstance(payload, dict), "Invalid shared encoder payload")
    required = {"architecture", "width", "layers", "heads", "encoder_state", "encoder_digest"}
    _require(required.issubset(payload), "Shared encoder payload is incomplete")
    model = n.CoralModel(payload["architecture"], payload["width"], payload["layers"], payload["heads"])
    expected = set(encoder_state(model))
    state = payload["encoder_state"]
    _require(isinstance(state, dict) and set(state) == expected, "Pure encoder contains missing, unexpected or task-head parameters")
    _require(all(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all()) for value in state.values()),
             "Pure encoder has nonfinite or invalid tensors")
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = {name for name in model.state_dict() if name.startswith(HEAD_PREFIXES)}
    _require(set(incompatible.missing_keys) == expected_missing and not incompatible.unexpected_keys,
             "Pure encoder state is not the full backbone")
    _require(encoder_digest(model) == payload["encoder_digest"], "Pure encoder payload digest mismatch")
    model.to(device).requires_grad_(False)
    return model.eval()


class FrozenTaskReadout(nn.Module):
    """Fresh zero linear head on one immutable encoder, for A, B or C only."""
    def __init__(self, encoder, task):
        super().__init__()
        _require(isinstance(encoder, n.CoralModel) and task in {"A", "B", "C"},
                 "Frozen transfer needs one CoralModel and task A/B/C")
        self.encoder, self.task = encoder, task
        encoder.requires_grad_(False).eval()
        for parameter in encoder.parameters():
            parameter.grad = None
        reference = next(encoder.parameters())
        channels = {"A": n.PATCH_POINTS * n.CHANNELS, "B": n.CHANNELS, "C": 1}[task]
        self.head = nn.Linear(encoder.width, channels, device=reference.device, dtype=reference.dtype)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encoder_digest(self):
        return encoder_digest(self.encoder)

    def forward(self, inputs, base=None):
        _require(set(inputs) == n.INPUT_KEYS, "Transfer forward only accepts allowed input tensors")
        self.encoder.eval()
        with torch.no_grad():
            outputs = dict(self.encoder(inputs))
            encoded = outputs["encoded"].detach()
        exists = inputs["entity_exists"]
        if self.task == "A":
            batch, patches, entities, _ = encoded.shape
            points = inputs["x"].shape[1]
            padding = (-points) % n.PATCH_POINTS
            prediction = self.head(encoded).reshape(batch, patches, entities, n.PATCH_POINTS, n.CHANNELS)
            prediction = prediction.permute(0, 1, 3, 2, 4).reshape(batch, patches * n.PATCH_POINTS, entities, n.CHANNELS)[:, padding:]
            outputs["a"] = prediction * exists[:, None, :, None]
        elif self.task == "B":
            shape = (inputs["x"].shape[0], inputs["x"].shape[2], n.CHANNELS)
            _require(isinstance(base, torch.Tensor) and tuple(base.shape) == shape
                     and base.is_floating_point() and bool(torch.isfinite(base).all())
                     and base.device == encoded.device, "B transfer requires a finite target-free historical baseline")
            prediction = self.head(encoded[:, -1]) + base.detach().to(dtype=encoded.dtype)
            outputs["b"] = torch.where(exists[..., None], prediction, 0.)
        else:
            prediction = torch.sigmoid(self.head(encoded[:, -1])).squeeze(-1)
            outputs["c"] = prediction * ((inputs["entity_type"] == n.CELL) & exists)
        return outputs
