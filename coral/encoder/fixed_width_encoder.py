#!/usr/bin/env python3
"""Fixed width encoder."""
import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

import refine_shared_encoder as frozen_encoder
import train_expanded_encoder as pilot

n, enc, require = frozen_encoder.n, frozen_encoder.enc, frozen_encoder.require
VERSION, PARENT_VERSION = "fixed_width", "frozen_encoder"
VARIANTS = ("full", "uniform_time", "additive_rules")
WIDTH, HEADS, RULES = 32, 2, 12
# ridge_encoder.statistics orders entity channel summaries and six per-field
# history statistics first, followed by entity type, population subsystem and category context.
LOCAL_FEATURES = 4 * n.CHANNELS + 6


def query_positions(inputs, task):
    times = inputs["x"].shape[1]
    if task == "A":
        flags = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        requested = flags[..., 5].bool() & flags[..., 7].bool() & inputs["entity_exists"][:, None, :, None]
        positions = torch.where(requested.any(dim=(0, 2, 3)))[0]
        if positions.numel():
            return positions
    return torch.tensor([times - 1], device=inputs["x"].device)


@dataclass
class History:
    query_state: torch.Tensor
    observations: torch.Tensor
    context: torch.Tensor
    statistics: torch.Tensor
    elapsed: torch.Tensor
    positions: torch.Tensor
    fields: torch.Tensor
    exists: torch.Tensor


@torch.no_grad()
def prepare_history(parent, inputs, positions):
    """One frozen pass and one set of legal features shared by all matched arms."""
    require(set(inputs) == n.INPUT_KEYS, "fixed_width expects only the registered CORAL inputs")
    latent = parent.neural(inputs)["encoded"]
    clean = frozen_encoder.m.SystemReadout.permitted_channels(inputs)
    exists = inputs["entity_exists"]
    kind = F.one_hot(inputs["entity_type"].clamp_min(0), 5).to(clean.dtype) * exists[..., None]
    count = torch.einsum("btec,beg->btgc", clean[..., 1], kind)
    total = torch.einsum("btec,beg->btgc", clean[..., 0], kind)
    mean = torch.asinh(total / count.clamp_min(1))
    coverage = count / kind.sum(1)[:, None, :, None].clamp_min(1)
    elapsed = inputs["elapsed_seconds"] / 300.
    context = torch.cat((mean.flatten(-2), coverage.flatten(-2), elapsed[..., None]), -1)
    stats = torch.stack([parent.statistical_state(inputs, pos)[0].float().asinh()
                         for pos in positions.tolist()], dim=1)
    pad = (-elapsed.shape[1]) % n.PATCH_POINTS
    query_state = latent.index_select(1, (positions + pad) // n.PATCH_POINTS)
    history = History(query_state, clean.flatten(-2).asinh(), context, stats, elapsed,
                      positions, enc.field_ids(inputs), exists)
    return latent, history


class TemporalRules(nn.Module):
    """Two queries per entity attend to past observations. Soft thresholds on
    per-field history and contemporaneous context contribute jointly to the shared state.
    """

    def __init__(self, parent_width, variant="full"):
        super().__init__()
        require(variant in VARIANTS, "Unknown fixed_width variant")
        self.variant = variant
        self.parent_project = nn.Linear(parent_width, WIDTH)
        self.observation_project = nn.Linear(n.CHANNELS * n.FLAGS, WIDTH)
        self.context_project = nn.Linear(10 * n.CHANNELS + 1, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.log_decay = nn.Parameter(torch.zeros(HEADS))
        self.local_gate = nn.Linear(LOCAL_FEATURES, RULES)
        self.context_gate = nn.Linear(enc.FEATURE_WIDTH - LOCAL_FEATURES, RULES)
        self.threshold = nn.Embedding(len(n.FIELDS), 2 * RULES)
        nn.init.zeros_(self.threshold.weight)
        self.rule_output = nn.Linear(3 * RULES, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def pool_history(self, history, anchor):
        tokens = F.gelu(self.observation_project(history.observations)
                        + self.context_project(history.context)[:, :, None])
        values = self.value(tokens).unflatten(-1, (HEADS, WIDTH // HEADS))
        elapsed, positions = history.elapsed, history.positions
        age = elapsed[:, positions, None] - elapsed[:, None, :]
        past = age >= 0
        if self.variant == "uniform_time":
            weights = past.to(values.dtype) / past.sum(-1, keepdim=True)
            return torch.einsum("bqt,btehd->bqehd", weights, values).flatten(-2)
        query = self.query(anchor + tokens.index_select(1, positions)).unflatten(-1, (HEADS, WIDTH // HEADS))
        key = self.key(tokens).unflatten(-1, (HEADS, WIDTH // HEADS))
        logits = torch.einsum("bqehd,btehd->bqeht", query, key) / math.sqrt(WIDTH // HEADS)
        logits = logits - age[:, :, None, None, :] * F.softplus(self.log_decay)[None, None, None, :, None]
        weights = logits.masked_fill(~past[:, :, None, None, :], -torch.inf).softmax(-1)
        return torch.einsum("bqeht,btehd->bqehd", weights, values).flatten(-2)

    def forward(self, history):
        anchor = self.parent_project(history.query_state.asinh())
        temporal = self.pool_history(history, anchor)
        offsets = self.threshold(history.fields.clamp_min(0))[:, None]
        left, right = offsets.chunk(2, dim=-1)
        stats = history.statistics
        local = torch.tanh(self.local_gate(stats[..., :LOCAL_FEATURES]) - left)
        context = torch.tanh(self.context_gate(stats[..., LOCAL_FEATURES:]) - right)
        joint = local * context if self.variant != "additive_rules" else torch.zeros_like(local)
        rules = self.rule_output(torch.cat((local, context, joint), -1))
        state = self.norm((anchor + temporal).unsqueeze(-2) + rules)
        valid = history.exists[..., None] & (history.fields >= 0)
        return state * valid[:, None, :, :, None]


class SharedEncoder(nn.Module):
    def __init__(self, parent, branch):
        super().__init__()
        self.parent = parent
        self.branch = branch

    def forward(self, inputs, positions):
        latent, history = prepare_history(self.parent, inputs, positions)
        return latent, self.branch(history)


class ResidualHead(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        shape = (2 * WIDTH,) if task == "C" else (len(n.FIELDS), WIDTH)
        self.weight = nn.Parameter(torch.zeros(shape))

    def forward(self, state, inputs, positions, original, probability_offset=None):
        task = self.task
        if task == "C":
            cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
            # Scores for all structural cells; centering leaves pair differences intact.
            local = state[:, 0, :, :2].flatten(-2)
            raw = F.linear(local, self.weight[None]).squeeze(-1).double()
            delta = raw - (raw * cells).sum(-1, keepdim=True) / cells.sum(-1, keepdim=True).clamp_min(1)
            score = torch.where(cells, original["c"] + delta, 0.)
            return dict(original, c=score, c_probability=(score + probability_offset).sigmoid().float() * cells)
        ids = enc.field_ids(inputs)
        delta = (state * self.weight[ids.clamp_min(0)][:, None]).sum(-1)
        if task == "B":
            return {"b": original["b"] + delta[:, 0]}
        request = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))[..., 5].bool()
        delta = torch.where(request.index_select(1, positions), delta, 0.)
        return {"a": original["a"].index_add(1, positions, delta.to(original["a"].dtype))}


class Additions(nn.Module):
    def __init__(self, parent_width, variant):
        super().__init__()
        self.branch = TemporalRules(parent_width, variant)
        self.heads = nn.ModuleDict({task: ResidualHead(task) for task in frozen_encoder.TASKS})


@torch.no_grad()
def parent_output(model, inputs, base, latent):
    if model.task == "B":
        require(isinstance(base, torch.Tensor) and base.shape == (*inputs["entity_exists"].shape, n.CHANNELS)
                and base.device == latent.device and bool(torch.isfinite(base).all()), "B needs its legal history base")
    return pilot.differentiable_output(model, model.task, inputs, base, latent)


class TaskModel(nn.Module):
    def __init__(self, parent, encoder, head):
        super().__init__()
        self.task = parent.task
        self.parent, self.encoder, self.head = parent, encoder, head

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def forward(self, inputs, base=None):
        positions = query_positions(inputs, self.task)
        latent, state = self.encoder(inputs, positions)
        old = parent_output(self.parent, inputs, base, latent)
        offset = self.parent.head.offset if self.task == "C" else None
        return self.head(state, inputs, positions, old, offset)


def make_bundle(parent_bundle, additions):
    parent = parent_bundle["A"].encoder
    require(all(model.encoder is parent for model in parent_bundle.values())
            and parent_bundle["A"].baseline.encoder is parent, "frozen_encoder tasks must share the authenticated encoder")
    for model in parent_bundle.values():
        model.requires_grad_(False).eval()
    encoder = SharedEncoder(parent, additions.branch)
    return {task: TaskModel(parent_bundle[task], encoder, additions.heads[task]) for task in frozen_encoder.TASKS}
