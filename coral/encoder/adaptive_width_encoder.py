"""Adaptive width encoder."""
import sys
sys.dont_write_bytecode = True

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

import fixed_width_encoder as net

WIDTHS = (4, 8, net.RULES)


class WidthRules(nn.Module):
    def __init__(self, branch):
        super().__init__()
        net.require(branch.variant == "full", "Expected fitted full fixed_width")
        self.local = deepcopy(branch.local_gate)
        self.context = deepcopy(branch.context_gate)
        self.threshold = deepcopy(branch.threshold)
        self.output = deepcopy(branch.rule_output)
        self.requires_grad_(True)

    def forward(self, history, width):
        net.require(width in WIDTHS, "Unsupported rule width")
        stats = history.statistics
        local = F.linear(stats[..., :net.LOCAL_FEATURES], self.local.weight[:width], self.local.bias[:width])
        context = F.linear(stats[..., net.LOCAL_FEATURES:], self.context.weight[:width], self.context.bias[:width])
        left, right = self.threshold(history.fields.clamp_min(0))[:, None].chunk(2, -1)
        local = (local - left[..., :width]).tanh()
        context = (context - right[..., :width]).tanh()
        weights = self.output.weight.unflatten(-1, (3, net.RULES))[..., :width].flatten(-2)
        return F.linear(torch.cat((local, context, local * context), -1), weights)


@torch.no_grad()
def prepare(model, inputs, base):
    positions = net.query_positions(inputs, model.task)
    latent, history = net.prepare_history(model.encoder.parent, inputs, positions)
    branch = model.encoder.branch
    anchor = branch.parent_project(history.query_state.asinh())
    temporal = (anchor + branch.pool_history(history, anchor)).unsqueeze(-2)
    old = net.parent_output(model.parent, inputs, base, latent)
    return history, temporal, old


def predict(model, inputs, prepared, rules, width):
    history, temporal, old = prepared
    state = model.encoder.branch.norm(temporal + rules(history, width))
    valid = history.exists[..., None] & (history.fields >= 0)
    offset = model.parent.head.offset if model.task == "C" else None
    return model.head(state * valid[:, None, :, :, None], inputs, history.positions, old, offset)


@torch.no_grad()
def descriptor(inputs, end):
    """Single-window, type-balanced visible signal level, magnitude and coverage."""
    clean = net.frozen_encoder.m.SystemReadout.permitted_channels(inputs)[:, :end + 1]
    net.require(clean.shape[0] == 1, "Window routing expects batch size one")
    values = clean[..., 0].asinh()
    parts = []
    for kind in range(5):
        members = (inputs["entity_type"] == kind) & inputs["entity_exists"]
        visible = clean[..., 1] * members[:, None, :, None]
        count = visible.sum()
        slots = (clean[..., 7] * members[:, None, :, None]).sum()
        parts.extend(((values * visible).sum() / count.clamp_min(1),
                      (values.abs() * visible).sum() / count.clamp_min(1),
                      count / slots.clamp_min(1)))
    return torch.stack(parts).double()


def router_input(current, historical):
    previous = torch.zeros_like(current) if historical is None else historical.to(current)
    return torch.cat((current, previous, current.new_tensor([historical is not None])))


def fit_router(features, gains, weights):
    x, y = torch.stack(features).cpu().double(), torch.tensor(gains, dtype=torch.float64)
    w = torch.tensor(weights, dtype=x.dtype)
    w = w * (len(w) / w.sum())
    mean = (x * w[:, None]).sum(0) / w.sum()
    scale = (((x - mean).square() * w[:, None]).sum(0) / w.sum()).sqrt().clamp_min(1e-5)
    z = (x - mean) / scale
    # Fixed ridge penalty. The deployment threshold is calibrated on source only.
    coef = torch.linalg.solve((z.T * w) @ z + torch.eye(z.shape[1], dtype=z.dtype), (z.T * w) @ y)
    scores = z @ coef
    return dict(mean=mean, scale=scale, coef=coef, threshold=torch.quantile(scores, .5))


def route_score(router, features):
    return float(((features.cpu() - router["mean"]) / router["scale"]) @ router["coef"])


def routing_features(inputs, task, anchor, row):
    previous, available = None, False
    if anchor is not None:
        h, previous = anchor
        net.require(h["vehicle_id"] == row["vehicle_id"], "Cross-vehicle profile")
        available = int(h["input_end_ns"]) < int(row["span_start_ns"])
    end = int(net.query_positions(inputs, task)[0])
    current = descriptor(inputs, end)
    return current, router_input(current, previous if available else None), available


class SharedWidthEncoder(nn.Module):
    """All tasks use the same rule weights, router coefficients and threshold."""
    def __init__(self, parent_encoder, rules, routers):
        super().__init__()
        self.parent = parent_encoder
        self.rules = rules
        self.routers = routers  # small CPU ridge coefficients

    def decide(self, inputs, task, anchor, row, policy):
        if policy == "current":
            features = descriptor(inputs, int(net.query_positions(inputs, task)[0]))
            available = None
        else:
            _, features, available = routing_features(inputs, task, anchor, row)
        router = self.routers[policy]
        score = route_score(router, features)
        return (12 if score > float(router["threshold"]) else 4), score, available

    def forward(self, model, inputs, base, width):
        net.require(model.encoder is self.parent, "Mismatched parent encoder")
        return predict(model, inputs, prepare(model, inputs, base), self.rules, width)


class RoutedTask(nn.Module):
    def __init__(self, model, encoder):
        super().__init__()
        self.model, self.encoder = model, encoder

    def forward(self, inputs, base, *, anchor, row):
        width, _, _ = self.encoder.decide(inputs, self.model.task, anchor, row, "history")
        return self.encoder(self.model, inputs, base, width)
