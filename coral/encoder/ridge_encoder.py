#!/usr/bin/env python3
"""Ridge encoder."""


import sys
sys.dont_write_bytecode = True

import hashlib
import torch
from torch import nn

import preprocess as f
import neural_pipeline as n
import shared_tasks as st

VERSION = "CORAL-ridge-statistics-encoder"
FEATURE_WIDTH = 4 * n.CHANNELS + 6 + 5 + 15 * n.CHANNELS + 21
ARMS = ("statistics_only", "statistics_neural")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@torch.no_grad()
def statistics(inputs, query_index=-1):
    """FP64 Torch equivalent of ridge_baselines.features, including A prefixes.

    All examples must have the same complete history grid, as in the frozen
    Ridge protocol. Entity padding is allowed. Original observations and legal
    derived grid values are counted; carried raw values are not counted twice.
    The temporary state is one query, never a T*E*C*F feature materialization.
    """
    require(set(inputs) == n.INPUT_KEYS, "Statistics accepts permitted inputs only")
    x = inputs["x"]
    require(x.ndim == 4 and x.shape[-1] == n.CHANNELS * n.FLAGS, "Invalid batched numeric input")
    B, T, E, _ = x.shape
    require(type(query_index) is int and query_index >= -1, "Statistics query outside history")
    stop = query_index if query_index >= 0 else T - 1
    require(0 <= stop < T, "Statistics query outside history")
    elapsed = inputs["elapsed_seconds"].double() / 300.
    require(bool(inputs["time_exists"].all()) and bool(torch.isfinite(elapsed).all())
            and bool((elapsed[:, -1] == 0).all()) and bool((elapsed <= 0).all())
            and bool((elapsed[:, 1:] > elapsed[:, :-1]).all()), "Statistics requires complete causal history grids")
    exists, types = inputs["entity_exists"], inputs["entity_type"]
    require(exists.shape == types.shape == (B, E) and bool(exists.any(-1).all())
            and bool(((types[exists] >= 0) & (types[exists] < 5)).all()), "Invalid entity layout")
    raw = x[:, :stop + 1].reshape(B, stop + 1, E, n.CHANNELS, n.FLAGS)
    visible = raw[..., 1].bool() & exists[:, None, :, None]
    observed = visible & (raw[..., 2].bool() | raw[..., 8].bool())
    values = torch.where(visible, raw[..., 0], 0.).double()
    ages = torch.where(visible, raw[..., 4], 0.).double()
    require(bool(torch.isfinite(values).all()) and bool(torch.isfinite(ages).all()), "Nonfinite permitted statistics")
    count = observed.sum(1)
    available = count > 0
    divisor = count.clamp(min=1)
    mean = (values * observed).sum(1) / divisor
    variance = ((values - mean[:, None]).square() * observed).sum(1) / divisor
    times = elapsed[:, :stop + 1] - elapsed[:, stop:stop + 1]
    moment_times = times[:, :, None, None] - ages
    mt = (moment_times * observed).sum(1) / divisor
    denominator = ((moment_times - mt[:, None]).square() * observed).sum(1)
    numerator = ((moment_times - mt[:, None]) * (values - mean[:, None]) * observed).sum(1)
    slope = torch.where(denominator > 1e-12, numerator / denominator.clamp(min=1e-12), 0.)
    order = torch.arange(stop + 1, device=x.device)[None, :, None, None]
    last_index = torch.where(visible, order, -1).amax(1)
    last = values.gather(1, last_index.clamp(min=0)[:, None]).squeeze(1)
    last = torch.where(last_index >= 0, last, 0.)
    last_age = ages.gather(1, last_index.clamp(min=0)[:, None]).squeeze(1)
    last_times = times[:, :, None, None].expand_as(values).gather(1, last_index.clamp(min=0)[:, None]).squeeze(1)
    age = torch.where(last_index >= 0, -last_times + last_age, 0.)
    own = torch.stack((mean, last, values[:, -1], visible[:, -1].double()), -1).flatten(-2)
    context = []
    for kind in range(5):
        group = (types == kind) & exists
        hist_count = (available & group[..., None]).sum(1)
        current_count = (visible[:, -1] & group[..., None]).sum(1)
        context.extend(((mean * available * group[..., None]).sum(1) / hist_count.clamp(min=1),
                        (values[:, -1] * group[..., None]).sum(1) / current_count.clamp(min=1),
                        current_count.double() / group.sum(-1, keepdim=True).clamp(min=1)))
    flags = inputs["category_flags"][:, stop]
    codes = torch.where(flags[..., 0].bool(), inputs["category_codes"][:, stop], 0)
    category = torch.cat(((codes[..., None] == torch.arange(1, 5, device=x.device)).double(),
                          (codes > 4).double()[..., None], flags[..., 0:1].double(),
                          torch.where(flags[..., 0].bool(), flags[..., 3], 0.).double()[..., None]), -1).flatten(-2)
    common = torch.cat((*context, category), -1)
    extra = torch.stack((variance.sqrt(), slope, count.double() / float(stop + 1), visible.double().mean(1), age, available.double()), -1)
    onehot = torch.nn.functional.one_hot(types.clamp(min=0, max=4), 5).double()
    output = torch.cat((own[:, :, None].expand(-1, -1, n.CHANNELS, -1), extra,
                        onehot[:, :, None].expand(-1, -1, n.CHANNELS, -1),
                        common[:, None, None].expand(-1, E, n.CHANNELS, -1)), -1)
    require(output.shape[-1] == FEATURE_WIDTH and bool(torch.isfinite(output).all()), "Nonfinite or changed statistic schema")
    return output, mean


def field_ids(inputs):
    """Semantic fields only; no entity number, vehicle identity or target mask."""
    types = inputs["entity_type"]
    ids = torch.full((*types.shape, n.CHANNELS), -1, device=types.device, dtype=torch.long)
    mapping = {n.CELL: ("cell", "cell_relative"), n.PROBE: ("probe",),
               n.PACK: ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min", "cell_spread"),
               n.MOTOR: tuple(f.MOTOR_FIELDS), n.VEHICLE: ("speed",)}
    for kind, fields in mapping.items():
        for channel, name in enumerate(fields):
            ids[..., channel] = torch.where(types == kind, n.FIELD_ID[name], ids[..., channel])
    return ids


class ZeroOutput(nn.Module):
    """Remove unused random task-head parameters from the backbone export."""
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, value):
        return value.new_zeros((*value.shape[:-1], self.width))


class RidgeStatisticsEncoder(nn.Module):
    """One structured shared state: D64 neural state AND uncompressed statistics.

    Statistics can be queried at any permitted prefix. They are not projected
    into D64, and the enlarged state must be counted when comparing capacity.
    """
    def __init__(self, backbone):
        super().__init__()
        self.neural = backbone
        self.width = backbone.width
        self.neural.restore = ZeroOutput(n.PATCH_POINTS * n.CHANNELS)
        self.neural.predict = ZeroOutput(n.CHANNELS)
        self.neural.rank = ZeroOutput(1)
        self.requires_grad_(False).eval()

    def statistical_state(self, inputs, query_index=-1):
        return statistics(inputs, query_index)

    def forward(self, inputs):
        phi, mean = self.statistical_state(inputs)
        with torch.no_grad():
            latent = self.neural(inputs)["encoded"]
        return {"encoded": latent, "statistics": phi, "history_mean": mean}


def export_payload(base_payload):
    model = RidgeStatisticsEncoder(st.load_encoder_payload(base_payload))
    return dict(version=VERSION, architecture="ridge_statistics", feature_width=FEATURE_WIDTH,
                width=model.width, base_payload=base_payload, encoder_digest=encoder_digest(model))


def encoder_digest(model):
    require(isinstance(model, RidgeStatisticsEncoder), "Expected a statistical shared encoder")
    return hashlib.sha256((VERSION + ":" + str(FEATURE_WIDTH) + ":" + st.encoder_digest(model.neural)).encode()).hexdigest()


def load_encoder_payload(payload, device="cpu"):
    require(set(payload) == {"version", "architecture", "feature_width", "width", "base_payload", "encoder_digest"}
            and payload["version"] == VERSION and payload["architecture"] == "ridge_statistics"
            and payload["feature_width"] == FEATURE_WIDTH, "Invalid statistical encoder export")
    model = RidgeStatisticsEncoder(st.load_encoder_payload(payload["base_payload"]))
    require(model.width == payload["width"] and encoder_digest(model) == payload["encoder_digest"], "Statistical encoder digest mismatch")
    return model.to(device).requires_grad_(False).eval()


class SourceRidge(nn.Module):
    """Immutable A field coefficients; stored in the readout checkpoint as buffers."""
    def __init__(self, models):
        super().__init__()
        count = len(n.FIELDS)
        mean, scale = torch.zeros(count, FEATURE_WIDTH, dtype=torch.float64), torch.ones(count, FEATURE_WIDTH, dtype=torch.float64)
        coef, intercept = torch.zeros_like(mean), torch.zeros(count, dtype=torch.float64)
        present = torch.zeros(count, dtype=torch.bool)
        for name, state in models.items():
            if not name.startswith("A__"):
                continue
            field = name[3:]
            require(field in n.FIELD_ID, "Unknown Ridge A field")
            index = n.FIELD_ID[field]
            for key, buffer in (("mean", mean), ("scale", scale), ("coef", coef)):
                value = torch.as_tensor(state[key], dtype=torch.float64)
                require(value.shape == (FEATURE_WIDTH,) and bool(torch.isfinite(value).all()), "Invalid Ridge coefficient shape/value")
                buffer[index] = value
            intercept[index] = float(state["intercept"])
            present[index] = True
        require(bool(present.any()) and bool((scale > 0).all()) and bool(torch.isfinite(intercept).all()), "No valid source Ridge A models")
        for name, tensor in (("mean", mean), ("scale", scale), ("coef", coef), ("intercept", intercept), ("present", present)):
            self.register_buffer(name, tensor)

    def normalize(self, phi, ids):
        return (phi - self.mean[ids.clamp(min=0)]) / self.scale[ids.clamp(min=0)]

    def predict(self, phi, mean, ids):
        active = (ids >= 0) & self.present[ids.clamp(min=0)]
        residual = (self.normalize(phi, ids) * self.coef[ids.clamp(min=0)]).sum(-1) + self.intercept[ids.clamp(min=0)]
        return mean + torch.where(active, residual, 0.)


class HybridHead(nn.Module):
    def __init__(self, width, task, ridge_models, use_neural):
        super().__init__()
        self.task = task
        self.prior = SourceRidge(ridge_models)
        if task == "C":
            self.stat = nn.Linear(2 * FEATURE_WIDTH, 1)
        else:
            self.stat_weight = nn.Parameter(torch.zeros(len(n.FIELDS), FEATURE_WIDTH))
            self.stat_bias = nn.Parameter(torch.zeros(len(n.FIELDS)))
        if use_neural:
            self.neural = nn.Linear(width, {"A": n.PATCH_POINTS * n.CHANNELS, "B": n.CHANNELS, "C": 1}[task])
        else:
            self.neural = None
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def statistical_correction(self, phi, ids):
        normalized = self.prior.normalize(phi, ids).float()
        if self.task == "C":
            return self.stat(normalized[..., :2, :].flatten(-2)).squeeze(-1)
        result = (normalized * self.stat_weight[ids.clamp(min=0)]).sum(-1) + self.stat_bias[ids.clamp(min=0)]
        return torch.where(ids >= 0, result, 0.)


class FrozenHybridReadout(nn.Module):
    """Source-only zero corrections to Ridge(A), legal mean(B), and .5(C).

    Both experiment arms see the same statistics and immutable priors. Only the
    candidate can use the pretrained temporal state. No final-score guarantee.
    """
    def __init__(self, encoder, task, ridge_models, use_neural=True):
        super().__init__()
        require(isinstance(encoder, RidgeStatisticsEncoder) and task in {"A", "B", "C"}, "Invalid hybrid readout")
        self.encoder, self.task = encoder.requires_grad_(False).eval(), task
        reference = next(encoder.parameters())
        self.head = HybridHead(encoder.width, task, ridge_models, use_neural).to(reference.device)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, inputs, base=None):
        require(set(inputs) == n.INPUT_KEYS, "Hybrid forward accepts permitted inputs only")
        ids, exists = field_ids(inputs), inputs["entity_exists"]
        B, T, E, _ = inputs["x"].shape
        latent = None
        if self.head.neural is not None:
            with torch.no_grad():
                latent = self.encoder.neural(inputs)["encoded"]
        if self.task == "A":
            output = torch.zeros(B, T, E, n.CHANNELS, device=inputs["x"].device, dtype=torch.float64)
            raw = inputs["x"].reshape(B, T, E, n.CHANNELS, n.FLAGS)
            queries = (raw[..., 5].bool() & exists[:, None, :, None]).any(dim=(-1, -2))
            neural = None
            if latent is not None:
                pad = (-T) % n.PATCH_POINTS
                neural = self.head.neural(latent).reshape(B, -1, E, n.PATCH_POINTS, n.CHANNELS)
                neural = neural.permute(0, 1, 3, 2, 4).reshape(B, -1, E, n.CHANNELS)[:, pad:]
            for query in torch.where(queries.any(0))[0].tolist():
                phi, mean = self.encoder.statistical_state(inputs, query)
                prediction = self.head.prior.predict(phi, mean, ids) + self.head.statistical_correction(phi, ids).double()
                if neural is not None:
                    prediction = prediction + neural[:, query].double()
                output[:, query] = torch.where(queries[:, query, None, None] & exists[..., None], prediction, 0.)
            return {"a": output}
        phi, _ = self.encoder.statistical_state(inputs)
        correction = self.head.statistical_correction(phi, ids)
        if latent is not None:
            prediction = self.head.neural(latent[:, -1])
            correction = correction + (prediction.squeeze(-1) if self.task == "C" else prediction)
        if self.task == "B":
            require(isinstance(base, torch.Tensor) and base.shape == (B, E, n.CHANNELS)
                    and base.device == correction.device and bool(torch.isfinite(base).all()), "B requires a finite legal history mean")
            return {"b": torch.where(exists[..., None], base.detach() + correction, 0.)}
        return {"c": torch.sigmoid(correction) * ((inputs["entity_type"] == n.CELL) & exists)}
