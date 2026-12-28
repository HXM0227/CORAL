#!/usr/bin/env python3
"""Component hierarchy."""


import sys
sys.dont_write_bytecode = True
import math
from types import SimpleNamespace
import torch
from torch import nn
import neural_pipeline as n
from neural_pipeline import CHANNELS, FLAGS
import shared_tasks as original_tasks
import pretrain_encoder as original_pretrain
import ridge_encoder as original_wrapper
import random_frozen_control as original_control
import local_encoder as isolate
import typed_encoder as typed

VERSION = "CORAL-hierarchy"
TYPES = 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


class GroupedTypedSpatial(nn.Module):
    """Typed Q/K/V/O; one softmax per sender type, then a learned type mixture."""

    def __init__(self, source):
        super().__init__()
        self.width, self.heads = source.width, source.heads
        # Reuse the typed modules as constructed, so no random draw is consumed.
        self.norm1, self.norm2, self.ff = source.norm1, source.norm2, source.ff
        self.q, self.k, self.v, self.out = source.q, source.k, source.v, source.out
        # Zero logits start as an equal average over the sender types present.
        self.mix = nn.Parameter(torch.zeros(TYPES, TYPES, self.heads))

    project = typed.TypedSpatial.project

    def forward(self, x, types, mask, padding):
        batch, entities, width = x.shape
        size = width // self.heads
        normalized = self.norm1(x)
        q, k, v = [self.project(normalized, types, modules).reshape(batch, entities, self.heads, size).transpose(1, 2)
                   for modules in (self.q, self.k, self.v)]
        allowed = ~mask.reshape(batch, self.heads, entities, entities) & ~padding[:, None, None, :]
        logits = q @ k.transpose(-1, -2) / math.sqrt(size)
        messages, present = [], []
        for kind in range(TYPES):
            group = allowed & (types == kind)[:, None, None, :]
            has = group.any(-1)
            # Empty groups get finite zero logits and a zero weight, so neither
            # the forward nor the backward pass meets an all -inf softmax.
            scores = torch.where(has[..., None], logits.masked_fill(~group, float("-inf")), 0.)
            weights = torch.softmax(scores, -1) * has[..., None]
            messages.append(weights @ v)
            present.append(has)
        messages, present = torch.stack(messages, -2), torch.stack(present, -1)
        mix = self.mix[types.clamp(min=0)].permute(0, 3, 1, 2)
        mix = torch.where(present.any(-1, keepdim=True), mix.masked_fill(~present, float("-inf")), 0.)
        mix = torch.softmax(mix, -1) * present
        value = (mix[..., None] * messages).sum(-2).transpose(1, 2).reshape(batch, entities, width)
        x = x + self.project(value, types, self.out)
        x = x + self.ff(self.norm2(x))
        return x.masked_fill(padding[..., None], 0)


def visible_mean(batch):
    """Mean of permitted visible values per entity and channel; zero if none."""
    x, exists, times = batch["x"], batch["entity_exists"], batch["time_exists"]
    b, t, entities, _ = x.shape
    channels = x.reshape(b, t, entities, CHANNELS, FLAGS)
    visible = (channels[..., 1].bool() & channels[..., 7].bool()
               & exists[:, None, :, None] & times[:, :, None, None])
    total = torch.where(visible, channels[..., 0], 0.).sum(1)
    return total / visible.sum(1).clamp(min=1)


class HierarchyModel(typed.TypedCoralModel):
    grouped, residual = False, False

    def __init__(self, architecture="hierarchical", width=64, layers=2, heads=4):
        super().__init__(architecture, width, layers, heads)
        if self.grouped:
            self.spatial = GroupedTypedSpatial(self.spatial)

    def forward(self, batch):
        outputs = super().forward(batch)
        if self.residual:
            base = visible_mean(batch) * batch["entity_exists"][..., None]
            outputs["a"] = outputs["a"] + base[:, None]
        return outputs


class ResidualTypedModel(HierarchyModel):
    residual = True


class GroupedModel(HierarchyModel):
    grouped = True


class GroupedResidualModel(HierarchyModel):
    grouped, residual = True, True


class Variant:
    """Isolated task, pretraining, wrapper and step-zero APIs for one model class."""

    def __init__(self, label, model):
        self.label, self.model, self.version = label, model, VERSION + ":" + label

    def neural(self):
        return SimpleNamespace(**dict(vars(n), CoralModel=self.model))

    def task_api(self):
        return isolate.make_api(original_tasks, dict(n=self.neural(), VERSION=self.version))

    def load_encoder_payload(self, payload, device="cpu"):
        require(payload.get("version") == self.version, "Expected a " + self.version + " encoder export")
        return self.task_api().load_encoder_payload(payload, device)

    def pretrain_api(self):
        shared = self.task_api()
        shared.load_encoder_payload = self.load_encoder_payload
        return isolate.make_api(original_pretrain, dict(n=self.neural(), st=shared, VERSION=self.version))

    def wrapper_api(self):
        shared = SimpleNamespace(**dict(vars(original_tasks), load_encoder_payload=self.load_encoder_payload))
        return isolate.make_api(original_wrapper, dict(st=shared))

    def initial_payload(self, root, report, architecture):
        """Authenticate the true zero-update checkpoint of this variant."""
        api = isolate.make_api(original_control, dict(n=self.neural(), st=self.task_api(), VERSION=self.version))
        return api.initial_payload(root, report, architecture)


VARIANTS = {"H1res": Variant("H1res", ResidualTypedModel),
            "H2abs": Variant("H2abs", GroupedModel),
            "H2res": Variant("H2res", GroupedResidualModel)}
