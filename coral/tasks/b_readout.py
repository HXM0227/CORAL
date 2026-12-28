#!/usr/bin/env python3
"""B readout."""


import sys
sys.dont_write_bytecode = True

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n
import training_data as d

VERSION = "CORAL-B-readout"
VARIANTS = ("direct_zero", "mean_residual_zero")


def _slot(group, column, layout):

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


def protocol_base(ep, row, scaler):


    allowed, _ = f.make_input(ep, int(row["input_index_start"]), int(row["input_index_end"]),
        scaler, scenario="none", pack_voltage_policy="keep")
    encoded, layout, field_ids = n.encode_inputs(allowed)
    base = np.zeros(field_ids.shape, np.float32)
    available = np.zeros(field_ids.shape, bool)

    def assign(entity, channel, value):
        field_id = int(field_ids[entity, channel])
        if field_id < 0 or not scaler["fields"][n.FIELDS[field_id]]["available"]:
            return
        if np.isfinite(value):
            converted = np.float32(value)
            if not np.isfinite(converted):
                raise ValueError("nonfinite float32 history mean")
            base[entity, channel], available[entity, channel] = converted, True

    groups = ("scalar", "cell", "probe") + (("motor",) if "motor_values" in allowed else ())
    for group in groups:
        values = b.group_predictions(allowed, group, [300.])["history_mean"][0]
        for column, value in enumerate(values):
            if group == "scalar" and "motor_values" in allowed and f.SCALAR_NAMES[column] in f.MOTOR_FIELDS:
                continue
            assign(*_slot(group, column, layout), value)
    for field in ("cell_relative", "cell_spread"):
        values = b.derived_predictions(allowed, field, [300.])["history_mean"][0]
        if field == "cell_relative":
            for entity, value in zip(layout["cell"], values):
                assign(entity, 1, value)
        else:
            assign(layout["pack"], 5, values[0])
    exists = encoded["entity_exists"].numpy()
    base[~exists], available[~exists] = 0., False
    return base, available


class FrozenBReadout(nn.Module):

    def __init__(self, encoder, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("unknown forecast calibration variant")
        if not isinstance(encoder, n.CoralModel):
            raise TypeError("forecast calibration requires the original encoder")
        self.encoder, self.variant = encoder, variant
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.grad = None
        reference = next(encoder.parameters())
        self.head = nn.Linear(encoder.width, n.CHANNELS, device=reference.device, dtype=reference.dtype)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encoder_digest(self):

        digest = hashlib.sha256()
        for name, tensor in sorted(self.encoder.state_dict().items()):
            tensor = tensor.detach().cpu().contiguous()
            descriptor = json.dumps([name, str(tensor.dtype), list(tensor.shape)],
                ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            digest.update(len(descriptor).to_bytes(8, "big"))
            digest.update(descriptor)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        return digest.hexdigest()

    def forward(self, inputs, base):
        if set(inputs) != n.INPUT_KEYS:
            raise ValueError("forecast inputs cannot include labels or metadata")
        shape = (inputs["x"].shape[0], inputs["x"].shape[2], n.CHANNELS)
        if not isinstance(base, torch.Tensor) or tuple(base.shape) != shape:
            raise ValueError("history mean must have shape [batch, components, channels]")
        if not base.is_floating_point() or not bool(torch.isfinite(base).all()):
            raise ValueError("history mean must be finite and floating point")
        if base.device != inputs["x"].device:
            raise ValueError("history and inputs must share a device")

        self.encoder.eval()
        with torch.no_grad():
            outputs = self.encoder(inputs)
            last = outputs["encoded"][:, -1].detach()
        prediction = self.head(last)
        if self.variant == "mean_residual_zero":
            prediction = prediction + base.detach().to(dtype=prediction.dtype)
        outputs = dict(outputs)
        outputs["b"] = torch.where(inputs["entity_exists"][..., None], prediction, 0.)
        return outputs


class SourceDataset(d.SourceData):

    def __init__(self, out, manifest, scaler, settings, qualified, limit):
        root = Path(out).resolve()
        sources = set(manifest["source_vehicles"])
        for record in manifest["records"]:
            vehicle = record["window"]["vehicle_id"]
            if vehicle not in sources or record["episode"]["vehicle_id"] != vehicle:
                raise ValueError("forecast cache vehicle mismatch")
            path = (root / record["cache_file"]).resolve()
            if root not in path.parents:
                raise ValueError("forecast cache path outside root")
        super().__init__(root, manifest, scaler, settings, qualified, limit)

    def example(self, index, task):
        if task != "B":
            raise ValueError("forecast adaptation requires Task B")
        key = (index, task)
        value = self.examples.get(key)
        if value is not None:
            return value
        record = self.records[index]
        if task not in record["tasks"]:
            raise ValueError("window absent from frozen forecast manifest")
        path = (self.out / record["cache_file"]).resolve()
        if path not in self.verified:
            if f.sha256(path) != record["cache_sha256"]:
                raise ValueError("window cache digest mismatch")
            self.verified.add(path)
        ep = f.open_episode(path)
        value = n.make_example(ep, record["window"], self.scaler, self.settings, "B",
            self.qualified.get(record["window"]["vehicle_id"], {}))
        if d.real_count(value) != record["real_targets"][task]:
            raise ValueError("cached target count changed")
        base, available = protocol_base(ep, record["window"], self.scaler)
        value["past_base"], value["past_available"] = torch.from_numpy(base), torch.from_numpy(available)
        return self.examples.put(key, value)

    def sample(self, task, ordinal, batch_size):
        if task != "B":
            raise ValueError("forecast adaptation requires Task B")
        return super().sample(task, ordinal, batch_size)


def collate(examples):

    inputs, targets = n.collate_examples(examples)
    base = torch.zeros_like(targets["b"])
    available = torch.zeros_like(targets["b_mask"])
    for index, example in enumerate(examples):
        value, mask = example["past_base"], example["past_available"]
        expected = tuple(example["targets"]["b"].shape)
        if (not isinstance(value, torch.Tensor) or not isinstance(mask, torch.Tensor)
                or tuple(value.shape) != expected or tuple(mask.shape) != expected
                or value.dtype != torch.float32 or mask.dtype != torch.bool):
            raise ValueError("invalid history or availability shape or dtype")
        if not bool(torch.isfinite(value).all()) or bool(torch.any(value[~mask] != 0)):
            raise ValueError("history must be finite and unavailable entries zero")
        entities = value.shape[0]
        base[index, :entities], available[index, :entities] = value, mask
    return inputs, targets, base, available
