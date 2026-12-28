#!/usr/bin/env python3
"""Support encoder."""


import sys
sys.dont_write_bytecode = True

import math
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import neural_pipeline as n
import shared_tasks as st

VERSION = "CORAL-source-support-encoder"
VARIANTS = ("support_fusion", "support_permuted", "relation_bias")
RECEIVER_CHUNK = 32
AGE_SECONDS = 300.
# Only fields capable of genuine support instantiate relation tensors. Derived
# Cell-relative/Pack-spread/probe-mean remain in the unchanged point path, but
# always have zero genuine support and therefore no inactive relation tensors.
SLOTS = ((n.CELL, 0, "cell"), (n.PROBE, 0, "probe"),
         *((n.PACK, c, name) for c, name in enumerate(
             ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min"))),
         (n.MOTOR, 0, "motor_speed"), (n.MOTOR, 1, "motor_torque"),
         (n.VEHICLE, 0, "speed"),
         *((n.VEHICLE, c + 7, "category_" + str(c)) for c in range(3)))
FEATURE_DIMS = tuple(1590 if channel >= 7 else 60 for _, channel, _ in SLOTS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sanitize(batch):
    require(set(batch) == n.INPUT_KEYS, "Encoder forward accepts permitted inputs only")
    x, exists, kinds, time_exists = (batch[k] for k in ("x", "entity_exists", "entity_type", "time_exists"))
    B, T, E, width = x.shape
    require(width == 63 and exists.shape == kinds.shape == (B, E)
            and time_exists.shape == (B, T) and T > 0 and bool(exists.any(dim=1).all()),
            "Invalid encoder input shapes or empty vehicle")
    require(bool(((kinds[exists] >= 0) & (kinds[exists] < 5)).all()), "Invalid existing entity type")
    require(bool((((kinds == n.VEHICLE) & exists).sum(-1) <= 1).all()), "Frozen layout permits at most one Vehicle readout entity")
    active = exists[:, None, :, None] & time_exists[:, :, None, None]
    raw = torch.where(active, x, 0.).reshape(B, T, E, 7, 9)
    visible = raw[..., 1].bool() & raw[..., 7].bool() & ~raw[..., 5].bool() & ~raw[..., 6].bool()
    parts = list(raw.unbind(-1))
    parts[0] = torch.where(visible, parts[0], 0.)
    valid_age = torch.isfinite(parts[4]) & (parts[4] >= 0)
    parts[4] = torch.where(visible & valid_age, parts[4], 0.)
    parts[1] = visible.to(x.dtype)
    numeric = torch.stack(parts, -1)
    require(bool(torch.isfinite(numeric).all()), "Nonfinite permitted numeric feature/flag")
    elapsed = torch.where(time_exists, batch["elapsed_seconds"], 0.)
    require(bool(torch.isfinite(elapsed).all()) and bool((elapsed[time_exists] <= 0).all()),
            "Invalid permitted elapsed time")
    flags = batch["category_flags"]
    require(flags.shape == (B, T, 3, 4) and batch["category_codes"].shape == (B, T, 3),
            "Invalid category interface")
    category_visible = flags[..., 0].bool() & time_exists[..., None]
    codes = torch.where(category_visible, batch["category_codes"], 0)
    require(bool(((codes[category_visible] > 0) & (codes[category_visible] < 256)).all()),
            "Visible category code outside frozen 256-code space")
    category_age_valid = torch.isfinite(flags[..., 3]) & (flags[..., 3] >= 0)
    flags = torch.where(category_visible[..., None], flags, 0.)
    flags = torch.cat((flags[..., :3], torch.where(category_age_valid, flags[..., 3], 0.)[..., None]), -1)
    require(bool(torch.isfinite(flags).all()), "Nonfinite permitted category flag")
    return SimpleNamespace(numeric=numeric, age_valid=valid_age, codes=codes, flags=flags,
                           category_age_valid=category_age_valid, elapsed=elapsed,
                           time_exists=time_exists, exists=exists, kinds=kinds,
                           B=B, T=T, E=E, padding=(-T) % 6, patches=(T + 5) // 6)


def observations(clean, vehicle, tau_seconds=None, features=True):
    """Current-patch raw fields; no labels, raw rows or updated sender latent.

    Age arithmetic/decay use float64. Learned projections and the equivalent
    small solve use the original FP32. Padding does not create feature slots.
    """
    z = clean
    times = F.pad(z.elapsed[vehicle].double(), (z.padding, 0)).reshape(z.patches, 6)
    time_valid = F.pad(z.time_exists[vehicle], (z.padding, 0)).reshape(z.patches, 6)
    endpoint = times.masked_fill(~time_valid, -torch.inf).amax(-1)
    endpoint = torch.where(time_valid.any(-1), endpoint, 0.)
    result = []
    for slot, (kind, channel, _) in enumerate(SLOTS):
        indices = torch.where(z.exists[vehicle] & (z.kinds[vehicle] == kind))[0]
        N = len(indices)
        if channel < 7:
            field = z.numeric[vehicle, :, indices, channel]
            field = F.pad(field, (0, 0, 0, 0, z.padding, 0)).reshape(z.patches, 6, N, 9).permute(0, 2, 1, 3)
            age_ok = z.age_valid[vehicle, :, indices, channel]
            age_ok = F.pad(age_ok, (0, 0, z.padding, 0)).reshape(z.patches, 6, N).permute(0, 2, 1)
            visible = field[..., 1].bool() & field[..., 7].bool()
            eligible = visible & (field[..., 2].bool() | field[..., 3].bool()) & age_ok
            eligible &= ~field[..., 5].bool() & ~field[..., 6].bool() & ~field[..., 8].bool()
            age = field[..., 4].double()
            feat = torch.cat((field, time_valid[:, None, :, None].expand(-1, N, -1, 1)), -1) if features else None
        else:
            c = channel - 7
            flag = F.pad(z.flags[vehicle, :, c], (0, 0, z.padding, 0)).reshape(z.patches, 6, 4)
            flag = flag[:, None].expand(-1, N, -1, -1)
            code = F.pad(z.codes[vehicle, :, c], (z.padding, 0)).reshape(z.patches, 6)
            visible = flag[..., 0].bool() & time_valid[:, None]
            age_ok = F.pad(z.category_age_valid[vehicle, :, c], (z.padding, 0)).reshape(z.patches, 6)
            eligible = visible & (flag[..., 1].bool() | flag[..., 2].bool()) & age_ok[:, None]
            age = flag[..., 3].double()
            feat = None
            if features:
                onehot = F.one_hot(code.long(), 256).to(flag.dtype)[:, None].expand(-1, N, -1, -1)
                onehot = torch.where(visible[..., None], onehot, 0.)
                exists = time_valid[:, None].expand(-1, N, -1).to(flag.dtype)
                zeros = torch.zeros_like(exists)
                adapter = torch.stack((visible.to(flag.dtype), flag[..., 1], flag[..., 2],
                                       age.to(flag.dtype), zeros, exists * ~visible, exists, zeros, exists), -1)
                feat = torch.cat((onehot, adapter), -1)
        eligible = eligible & time_valid[:, None]
        d = endpoint[:, None, None] - times[:, None] + AGE_SECONDS * age
        eligible &= torch.isfinite(d) & (d >= 0)
        q = None if tau_seconds is None else torch.where(eligible, torch.exp(-d / tau_seconds), 0.).amax(-1)
        result.append(dict(slot=slot, indices=indices, features=None if feat is None else feat.reshape(z.patches, N, FEATURE_DIMS[slot]),
                           eligible=eligible, d=d, q=q))
    return result


def support_totals(obs, kinds, exists):
    """Total all-other support for every receiver; no content/model needed."""
    P, E = obs[0]["q"].shape[0], len(kinds)
    total = torch.zeros(P, E, dtype=torch.float64, device=kinds.device)
    for item in obs:
        q = item["q"]
        contribution = q.sum(-1)[:, None].expand(-1, E).clone()
        if len(item["indices"]):
            contribution[:, item["indices"]] -= q
        total += contribution
    return total[:, exists]


def permute_support(support, priority):
    """Seeded cyclic permutation of positive groups only; stable under E reorder.

    Sort the present semantic groups by fixed seeded priorities, cycle their
    support by one, and scatter back. Empty groups remain empty. No entity ID,
    sample ID, ordinal, label, score or future patch seeds the intervention.
    """
    positive = support > 0
    count = positive.sum(-1, keepdim=True)
    order = torch.argsort(torch.where(positive, priority.expand_as(support), len(priority) + priority), dim=-1)
    values = support.gather(-1, order)
    rank = torch.arange(support.shape[-1], device=support.device).expand_as(order)
    source_rank = torch.where(rank < count, (rank + 1) % count.clamp(min=1), rank)
    return torch.zeros_like(support).scatter(-1, order, values.gather(-1, source_rank))


def fuse(h, support, mean, directions, strength, low_rank=True):
    """Equivalent WLS/linear-Gaussian algebra; no inverse/jitter/top-k."""
    support, mean, directions = (x.to(dtype=h.dtype) for x in (support, mean, directions))
    strength = torch.as_tensor(strength, dtype=h.dtype, device=h.device)
    require(bool(torch.isfinite(strength)) and bool(strength > 0), "Invalid fusion prior strength")
    require(bool(torch.isfinite(support).all()) and bool((support >= 0).all()), "Invalid semantic support")
    if low_rank:
        A = directions.T * support.sqrt()[..., None, :]
        matrix = A.transpose(-2, -1) @ A + strength * torch.eye(directions.shape[0], device=h.device, dtype=h.dtype)
        rhs = support.sqrt() * mean - (A.transpose(-2, -1) @ h[..., None]).squeeze(-1)
    else:
        matrix = torch.einsum("...r,rd,re->...de", support, directions, directions)
        matrix = matrix + strength * torch.eye(h.shape[-1], device=h.device, dtype=h.dtype)
        rhs = strength * h + torch.einsum("...r,...r,rd->...d", support, mean, directions)
    chol, info = torch.linalg.cholesky_ex(matrix)
    require(bool((info == 0).all()) and bool(torch.isfinite(chol).all()), "Fusion Cholesky failed; checkpoint preserved")
    solved = torch.cholesky_solve(rhs[..., None], chol).squeeze(-1)
    output = h + (A @ solved[..., None]).squeeze(-1) if low_rank else solved
    require(bool(torch.isfinite(output).all()), "Nonfinite fusion result")
    return output


class SupportSpatial(nn.Module):
    def __init__(self, original, width, seed, permuted):
        super().__init__()
        self.norm2, self.ff = original.norm2, original.ff
        self.queries = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(5))
        self.keys = nn.ModuleList(nn.Linear(dim, width, bias=False) for dim in FEATURE_DIMS)
        self.contents = nn.ModuleList(nn.Linear(dim, 5) for dim in FEATURE_DIMS)
        self.directions = nn.Parameter(F.normalize(torch.randn(5, len(SLOTS), width), dim=-1))
        self.directions._unit_rows = True
        order = [np.random.default_rng(seed + a).permutation(len(SLOTS)).tolist() for a in range(5)]
        self.register_buffer("permutation_priority", torch.tensor(order, dtype=torch.long))
        self.permuted = permuted

    def prepare(self, obs):
        return [dict(item, key=self.keys[i](item["features"]), content=self.contents[i](item["features"]))
                for i, item in enumerate(obs)]

    def forward(self, h, prepared, kinds, exists, strength):
        out = torch.zeros_like(h)
        for a in range(5):
            receivers = torch.where(exists & (kinds == a))[0]
            for start in range(0, len(receivers), RECEIVER_CHUNK):
                indices = receivers[start:start + RECEIVER_CHUNK]
                prior = h[:, indices]
                query = self.queries[a](prior)
                supports, means = [], []
                for item in prepared:
                    q = item["q"][:, None].expand(-1, len(indices), -1)
                    q = torch.where(indices[:, None] != item["indices"][None], q, 0.)
                    S = q.sum(-1)
                    if len(item["indices"]):
                        score = torch.einsum("pid,pjd->pij", query, item["key"]) / math.sqrt(h.shape[-1])
                        valid = q > 0
                        score = score + q.clamp(min=torch.finfo(q.dtype).tiny).log().to(score.dtype)
                        score = score.masked_fill(~valid, -torch.inf)
                        maximum = score.amax(-1, keepdim=True)
                        maximum = torch.where(valid.any(-1, keepdim=True), maximum, 0.)
                        weights = torch.where(valid, torch.exp(score - maximum), 0.)
                        denom = weights.sum(-1).clamp(min=torch.finfo(weights.dtype).tiny)
                        mean = torch.einsum("pij,pj->pi", weights, item["content"][..., a]) / denom
                    else:
                        mean = torch.zeros_like(S, dtype=h.dtype)
                    supports.append(S); means.append(mean)
                support, mean = torch.stack(supports, -1), torch.stack(means, -1)
                if self.permuted:
                    support = permute_support(support, self.permutation_priority[a])
                out[:, indices] = fuse(prior, support, mean, self.directions[a], strength)
        return (out + self.ff(self.norm2(out))) * exists[None, :, None]


class SupportEncoder(n.CoralModel):
    def __init__(self, variant, width=64, layers=2, heads=4, tau_seconds=1., strength=1., seed=17):
        require(variant in VARIANTS and width == 64, "New experiment requires a declared variant and D=64")
        super().__init__("hierarchical", width, layers, heads)
        self.variant = variant
        self.register_buffer("tau_seconds", torch.tensor(float(tau_seconds), dtype=torch.float64))
        self.register_buffer("prior_strength", torch.tensor(float(strength), dtype=torch.float64))
        self.register_buffer("permutation_seed", torch.tensor(int(seed), dtype=torch.int64))
        if variant == "relation_bias":
            self.relation_bias = nn.Parameter(torch.zeros(heads, 2))
        else:
            self.spatial = SupportSpatial(self.spatial, width, seed, variant == "support_permuted")
        self.validate_state()

    def validate_state(self):
        require(bool(torch.isfinite(self.tau_seconds)) and bool(self.tau_seconds > 0)
                and bool(torch.isfinite(self.prior_strength)) and bool(self.prior_strength > 0), "Invalid frozen calibration buffers")
        if self.variant != "relation_bias":
            value = self.spatial.directions.detach()
            require(bool(torch.isfinite(value).all()) and bool(torch.allclose(value.norm(dim=-1), torch.ones_like(value[..., 0]), atol=2e-6, rtol=2e-6)),
                    "Non-unit or nonfinite semantic directions")
            expected = torch.tensor([np.random.default_rng(int(self.permutation_seed) + a).permutation(len(SLOTS)).tolist()
                                     for a in range(5)], dtype=torch.long, device=value.device)
            require(torch.equal(self.spatial.permutation_priority, expected), "Semantic permutation priority differs from frozen seed/rule")

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self.validate_state()
        return result

    def forward(self, batch):
        z = sanitize(batch)
        point = self.point(z.numeric.reshape(z.B, z.T, z.E, 63))
        point = point + self.time(z.elapsed[..., None] / AGE_SECONDS)[:, :, None]
        category = sum(embed(z.codes[:, :, c]) for c, embed in enumerate(self.category))
        category = category + self.category_flags(z.flags.reshape(z.B, z.T, 12))
        point = point + category[:, :, None] * (z.kinds == n.VEHICLE)[:, None, :, None]
        point = point * z.time_exists[:, :, None, None] * z.exists[:, None, :, None]
        point = F.pad(point, (0, 0, 0, 0, z.padding, 0))
        point = point.reshape(z.B, z.patches, 6, z.E, self.width).permute(0, 1, 3, 2, 4)
        local = self.patch(point.reshape(z.B, z.patches, z.E, 6 * self.width))
        local = (local + self.type_embedding(z.kinds.clamp(0, 4))[:, None]) * z.exists[:, None, :, None]
        if self.variant == "relation_bias":
            h = local.reshape(z.B * z.patches, z.E, self.width)
            present = z.exists[:, None].expand(-1, z.patches, -1).reshape(z.B * z.patches, z.E)
            same = torch.eye(z.E, dtype=torch.bool, device=h.device)
            mask = torch.where(same[None], self.relation_bias[:, 0, None, None], self.relation_bias[:, 1, None, None])
            mask = mask[None].expand(z.B * z.patches, -1, -1, -1)
            mask = mask.masked_fill(~present[:, None, None, :], -torch.inf).reshape(-1, z.E, z.E)
            for _ in range(2):
                h = self.spatial(h, mask=mask)
                h = h.masked_fill(~present[..., None], 0.)
            spatial = h.reshape(z.B, z.patches, z.E, self.width)
        else:
            vehicles = []
            for b in range(z.B):
                prepared = self.spatial.prepare(observations(z, b, self.tau_seconds))
                h = local[b]
                for _ in range(2):
                    h = self.spatial(h, prepared, z.kinds[b], z.exists[b], self.prior_strength)
                vehicles.append(h)
            spatial = torch.stack(vehicles)
        temporal = spatial.permute(0, 2, 1, 3).reshape(z.B * z.E, z.patches, self.width)
        causal = torch.ones(z.patches, z.patches, dtype=torch.bool, device=point.device).triu(1)
        for block in self.temporal:
            temporal = block(temporal, mask=causal)
        encoded = self.output_norm(temporal).reshape(z.B, z.E, z.patches, self.width).permute(0, 2, 1, 3)
        encoded = encoded * z.exists[:, None, :, None]
        restored = self.restore(encoded).reshape(z.B, z.patches, z.E, 6, 7).permute(0, 1, 3, 2, 4)
        restored = restored.reshape(z.B, z.patches * 6, z.E, 7)[:, z.padding:]
        vehicle = (z.kinds == n.VEHICLE) & z.exists
        system = (encoded[:, -1] * vehicle[..., None]).sum(1) / vehicle.sum(1).clamp(min=1)[:, None]
        return {"encoded": encoded, "a": restored * z.exists[:, None, :, None],
                "b": self.predict(encoded[:, -1]) * z.exists[..., None],
                "c": torch.sigmoid(self.rank(encoded[:, -1])).squeeze(-1) * ((z.kinds == n.CELL) & z.exists), "system": system}


class ProjectedAdamW(torch.optim.AdamW):
    """Ordinary AdamW, followed by the declared unit-row constraint."""
    @torch.no_grad()
    def step(self, closure=None):
        rows = [p for group in self.param_groups for p in group["params"] if getattr(p, "_unit_rows", False)]
        previous = [p.detach().clone() for p in rows]
        for value in previous:
            require(bool(torch.isfinite(value).all()) and bool(torch.allclose(value.norm(dim=-1), torch.ones_like(value[..., 0]), atol=2e-6, rtol=2e-6)),
                    "Direction constraint missing before optimizer step")
        result = super().step(closure)
        for p, before in zip(rows, previous):
            require(bool(torch.isfinite(p).all()), "Nonfinite direction after optimizer update")
            norm = p.norm(dim=-1, keepdim=True)
            require(bool(torch.isfinite(norm).all()), "Nonfinite direction norm")
            p.copy_(torch.where(norm > 0, p / norm.clamp(min=torch.finfo(p.dtype).tiny), before))
        return result


def new_model(variant, settings, device):
    device = torch.device(device)
    random.seed(settings["seed"]); np.random.seed(settings["seed"]); torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    require("tau_seconds" in settings and "prior_strength" in settings, "Source-only calibration must be resolved before model creation")
    model = SupportEncoder(variant, settings["width"], settings["layers"], settings["heads"],
                            settings["tau_seconds"], settings["prior_strength"], settings["seed"])
    nn.init.zeros_(model.predict.weight); nn.init.zeros_(model.predict.bias)
    return model.to(device)


def load_encoder_payload(payload, device="cpu"):
    required = {"architecture", "width", "layers", "heads", "encoder_state", "encoder_digest"}
    require(isinstance(payload, dict) and required.issubset(payload), "Incomplete shared-hierarchy pure encoder payload")
    state = payload["encoder_state"]
    require(isinstance(state, dict) and all(k in state for k in ("tau_seconds", "prior_strength", "permutation_seed")), "Missing frozen calibration/seed state")
    for key in ("tau_seconds", "prior_strength", "permutation_seed"):
        require(isinstance(state[key], torch.Tensor) and state[key].ndim == 0, "Invalid calibration/seed tensor")
    model = SupportEncoder(payload["architecture"], payload["width"], payload["layers"], payload["heads"],
                            state["tau_seconds"].item(), state["prior_strength"].item(), state["permutation_seed"].item())
    expected = st.encoder_state(model)
    require(set(state) == set(expected), "Pure encoder has missing/unexpected/task-head tensors")
    for name, tensor in state.items():
        require(isinstance(tensor, torch.Tensor) and tensor.shape == expected[name].shape and tensor.dtype == expected[name].dtype
                and bool(torch.isfinite(tensor).all()), "Invalid pure encoder tensor: " + name)
    incompatible = model.load_state_dict(state, strict=False)
    require(set(incompatible.missing_keys) == {name for name in model.state_dict() if name.startswith(st.HEAD_PREFIXES)}
            and not incompatible.unexpected_keys, "Pure encoder is not the full backbone")
    require(st.encoder_digest(model) == payload["encoder_digest"], "Pure encoder digest mismatch")
    return model.to(device).requires_grad_(False).eval()
