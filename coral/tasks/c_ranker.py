#!/usr/bin/env python3
"""C ranker."""
import sys
sys.dont_write_bytecode = True

from pathlib import Path

import torch
from torch import nn

import ridge_encoder as enc
import ridge_baselines as r
import shared_runtime as rt
import neural_pipeline as n

VERSION = "CORAL-C-prior-contrast"
ARMS = ("prior_linear", "prior_contrast")
HIDDEN = 32
require = rt.require


@torch.no_grad()
def history_prior(inputs):
    """Exact legal history-relative-bias definition, with finite neutral fallback.

    Unlike Ridge's derived-grid mean, the strong C prior uses only real cell
    observations in frames with >=90% visible physical cells. Counts include
    physical but unavailable cells; batch-padding entities do not count.
    No future eligibility, relevance, target mask or entity identity is read.
    """
    require(set(inputs) == n.INPUT_KEYS, "C prior accepts permitted inputs only")
    raw = inputs["x"].reshape(*inputs["x"].shape[:3], n.CHANNELS, n.FLAGS)
    types, exists = inputs["entity_type"], inputs["entity_exists"]
    physical_cells = types == n.CELL
    cells = physical_cells & exists
    visible = raw[..., 0, 1].bool() & raw[..., 0, 7].bool() & cells[:, None]
    visible &= ~raw[..., 0, 5].bool() & ~raw[..., 0, 6].bool() & inputs["time_exists"][..., None]
    dense = 10 * visible.sum(-1) >= 9 * physical_cells.sum(-1, keepdim=True)
    dense &= physical_cells.any(-1, keepdim=True)
    observed = visible & raw[..., 0, 2].bool() & dense[..., None]
    observed &= raw[..., 1, 1].bool() & raw[..., 1, 7].bool()
    elapsed = inputs["elapsed_seconds"].double()
    age = torch.where(visible, raw[..., 0, 4], 0.).double() * 300.
    require(bool(torch.isfinite(elapsed).all()) and bool((elapsed[inputs["time_exists"]] <= 0).all())
            and bool(torch.isfinite(age).all()) and bool((age >= 0).all()), "Invalid causal prior times")
    observed &= (elapsed[..., None] - age) <= 0
    values = torch.where(observed, raw[..., 1, 0], 0.).double()
    require(bool(torch.isfinite(values).all()), "Nonfinite permitted C prior")
    count = observed.sum(1)
    available = (count > 0) & cells
    score = -values.sum(1) / count.clamp(min=1)
    return torch.where(available, score, 0.), available


def models_from_head(state):
    """Recover the immutable normalization schema from an authenticated old head."""
    keys = ("mean", "scale", "coef", "intercept", "present")
    require(all("prior." + key in state for key in keys), "Original head has no source Ridge buffers")
    buffers = {key: state["prior." + key].detach().cpu() for key in keys}
    count, width = len(n.FIELDS), enc.FEATURE_WIDTH
    require(all(buffers[key].shape == (count, width) for key in ("mean", "scale", "coef"))
            and all(buffers[key].shape == (count,) for key in ("intercept", "present"))
            and buffers["present"].dtype == torch.bool, "Original source buffers have changed shape")
    models = {}
    for index in torch.where(buffers["present"])[0].tolist():
        models["A__" + n.FIELDS[index]] = {key: buffers[key][index].tolist() for key in ("mean", "scale", "coef", "intercept")}
    enc.SourceRidge(models)
    return models


def masked_mean(value, cells):
    return (torch.where(cells[..., None], value, 0.).sum(1, keepdim=True)
            / cells.sum(-1, keepdim=True).clamp(min=1)[..., None])


class PriorResidualHead(nn.Module):
    def __init__(self, width, models, variant):
        super().__init__()
        require(variant in ARMS, "Unknown C ranker")
        self.variant = variant
        self.prior = enc.SourceRidge(models)
        self.input_width = 2 * enc.FEATURE_WIDTH + width + 2
        if variant == "prior_linear":
            self.output = nn.Linear(self.input_width, 1, bias=False)
        else:
            self.hidden = nn.Linear(2 * self.input_width, HIDDEN)
            self.output = nn.Linear(HIDDEN, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        # A shared calibration offset changes probabilities, not within-car rank.
        self.offset = nn.Parameter(torch.zeros(()))

    def correction(self, features, cells):
        if self.variant == "prior_contrast":
            relative = features - masked_mean(features, cells)
            features = torch.tanh(self.hidden(torch.cat((features, relative), -1)))
        result = self.output(features).squeeze(-1)
        result = result - masked_mean(result[..., None], cells).squeeze(-1)
        return torch.where(cells, result, 0.)

    def assert_initial(self):
        require(bool((self.output.weight == 0).all()) and float(self.offset.detach()) == 0., "Initial C residual is not zero")


class FrozenCRanker(nn.Module):
    def __init__(self, encoder, models, variant):
        super().__init__()
        require(isinstance(encoder, enc.RidgeStatisticsEncoder), "C requires the retained shared encoder")
        self.encoder = encoder.requires_grad_(False).eval()
        self.task = "C"
        self.head = PriorResidualHead(encoder.width, models, variant).to(next(encoder.parameters()).device)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, inputs, base=None):
        require(set(inputs) == n.INPUT_KEYS, "C forward accepts permitted inputs only")
        with torch.no_grad():
            state = self.encoder(inputs)
            ids = enc.field_ids(inputs)
            phi = self.head.prior.normalize(state["statistics"], ids).float()[..., :2, :].flatten(-2)
            prior, available = history_prior(inputs)
            features = torch.cat((phi, state["encoded"][:, -1], prior.float()[..., None], available.float()[..., None]), -1)
        require(bool(torch.isfinite(features).all()), "Nonfinite C residual features")
        cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
        delta = self.head.correction(features, cells)
        # Rank raw FP64 scores to preserve close scores/ties and avoid sigmoid
        # saturation creating ties. Training still uses the original Huber on
        # sigmoid(score), against the unchanged future relevance target.
        score = torch.where(cells, prior + delta.double(), 0.)
        return {"c": score, "c_probability": torch.sigmoid(score + self.head.offset.double()).float() * cells,
                "prior_available": available}


def supervised_loss(outputs, targets):
    require(not bool(targets["a_mask"].any()) and not bool(targets["b_mask"].any()), "C-only training received another task")
    return n.supervised_loss(dict(outputs, c=outputs["c_probability"]), targets)


class RetainedABC(nn.Module):
    """Inference bundle: one encoder object, original A/B heads and new C head."""
    def __init__(self, encoder, a, b, c):
        super().__init__()
        self.encoder = encoder
        self.readouts = nn.ModuleDict({"A": a, "B": b, "C": c})
        require(all(model.encoder is encoder for model in self.readouts.values()), "ABC must share one encoder object")

    def forward(self, inputs, base):
        return dict(self.readouts["A"](inputs), **self.readouts["B"](inputs, base), **self.readouts["C"](inputs))


def load_bundle(folder, device="cpu"):
    """Load only a fully committed new run; all copied heads stay authenticated."""
    import statistical_baselines as b
    folder = Path(folder).resolve()
    config = b.read_json(folder / "c_structure_config.json")
    report = rt.read_completed(folder, "c_structure", b.canonical_hash(config), "complete_C_structure_experiment", repair_status=False)
    require(report is not None, "C experiment bundle is incomplete")
    rt.check_sources(config["code_sha256"])
    manifest = b.read_json(folder / "bundle_manifest.json")
    require(manifest["config_sha256"] == report["config_sha256"] and manifest["version"] == VERSION
            and manifest["primary_C_variant"] == "prior_contrast", "Bundle identity changed")
    require(manifest["encoder"]["sha256"] == config["encoder_sha256"]
            and all(manifest["heads"][task]["sha256"] == config["retained_AB_sha256"][task] for task in ("A", "B")), "Retained bundle identities changed")
    rt.check_files(folder, {manifest["encoder"]["file"]: manifest["encoder"]["sha256"]})
    payload = torch.load(r.inside(folder, manifest["encoder"]["file"]), map_location="cpu", weights_only=True)
    encoder = enc.load_encoder_payload(payload, device)
    require(enc.encoder_digest(encoder) == manifest["encoder"]["digest"], "Bundle encoder changed")
    loaded = {}
    for task in ("A", "B", "C"):
        info = manifest["heads"][task]
        rt.check_files(folder, {info["file"]: info["sha256"]})
        saved = torch.load(r.inside(folder, info["file"]), map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["config_sha256"] == info["config_sha256"]
                and saved["encoder_sha256"] == manifest["encoder"]["sha256"]
                and saved["encoder_digest"] == manifest["encoder"]["digest"], "ABC checkpoint binding changed")
        models = models_from_head(saved["head"])
        model = FrozenCRanker(encoder, models, "prior_contrast") if task == "C" else enc.FrozenHybridReadout(encoder, task, models, True)
        model.head.load_state_dict(saved["head"], strict=True)
        require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()), "Nonfinite bundle head")
        loaded[task] = model
    return RetainedABC(encoder, loaded["A"], loaded["B"], loaded["C"]).to(device).requires_grad_(False).eval()
