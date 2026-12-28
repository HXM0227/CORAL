#!/usr/bin/env python3
"""C bounded."""
import sys
sys.dont_write_bytecode = True

import math
from pathlib import Path

import torch
from torch import nn

import c_ranker as c
import c_ranking_loss as rank

enc, b, rt, n, r = c.enc, rank.b, c.rt, c.n, c.r
require = rt.require
VERSION = "CORAL-C-bounded-residual"
PREFIX, STATUS = "c_bounded", "complete_C_bounded_residual_experiment"
ARMS = ("bounded_pretrained", "bounded_random")


@torch.no_grad()
def positive_gap(inputs):
    """Median positive adjacent gap of the legal available history prior."""
    score, available = c.history_prior(inputs)
    require(score.shape[0] == 1, "Calibration uses one source query at a time")
    values = torch.sort(score[available]).values
    gaps = values[1:] - values[:-1]
    gaps = gaps[gaps > 0]
    return float(torch.quantile(gaps, .5)) if len(gaps) else None


class BoundedHead(nn.Module):
    def __init__(self, width, models, pair_budget):
        super().__init__()
        require(math.isfinite(pair_budget) and pair_budget > 0, "Source pair budget must be finite and positive")
        self.prior = enc.SourceRidge(models)
        self.neural_width = width
        self.output = nn.Linear(2*enc.FEATURE_WIDTH+width+1, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        self.register_buffer("pair_budget", torch.tensor(pair_budget, dtype=torch.float64))
        self.register_buffer("offset", torch.zeros((), dtype=torch.float64))

    def correction(self, features, cells):

        end = 2*enc.FEATURE_WIDTH+self.neural_width
        features = torch.cat((features[..., :end], features[..., end+1:]), -1)
        raw = self.output(features).squeeze(-1).double()
        require(bool(torch.isfinite(raw).all()), "Nonfinite bounded C readout")
        half = self.pair_budget/2
        unit = raw/(half+raw.abs())
        delta = half*(unit-c.masked_mean(unit[..., None], cells).squeeze(-1))
        # |delta_i| <= budget and |delta_i-delta_j| <= budget within a query.
        return torch.where(cells, delta, 0.)

    def assert_initial(self):
        require(bool((self.output.weight == 0).all()) and float(self.offset) == 0.
                and bool(torch.isfinite(self.pair_budget)) and float(self.pair_budget) > 0, "Bounded initial head differs")


class FrozenBoundedCRanker(c.FrozenCRanker):
    def __init__(self, encoder, models, pair_budget):
        super().__init__(encoder, models, "prior_linear")
        self.head = BoundedHead(encoder.width, models, pair_budget).to(next(encoder.parameters()).device)


def load_bundle(folder, device="cpu"):
    folder = Path(folder).resolve()
    config = b.read_json(folder/(PREFIX+"_config.json"))
    report = rt.read_completed(folder, PREFIX, b.canonical_hash(config), STATUS, repair_status=False)
    require(report is not None, "Bounded C experiment incomplete")
    rt.check_sources(config["code_sha256"])
    manifest = b.read_json(folder/"bundle_manifest.json")
    require(manifest["config_sha256"] == report["config_sha256"] and manifest["primary_C_variant"] == ARMS[0], "Bounded bundle identity changed")
    scale = b.read_json(folder/"source_scale.json")
    require(scale["config_sha256"] == report["config_sha256"] and scale["pair_budget"] == report["source_pair_budget"]
            and r.f.sha256(folder/"source_scale.json") == report["source_scale_sha256"], "Source scale binding differs")
    info = manifest["encoder"]
    require(info["sha256"] == config["encoder_sha256"] == report["encoder_sha256"], "Shared encoder identity differs")
    rt.check_files(folder, {info["file"]:info["sha256"]})
    encoder = enc.load_encoder_payload(torch.load(r.inside(folder, info["file"]), map_location="cpu", weights_only=True), device)
    require(enc.encoder_digest(encoder) == info["digest"] == report["encoder_digest"], "Encoder tensor differs")
    models = {}
    for task in ("A", "B", "C"):
        head = manifest["heads"][task]
        rt.check_files(folder, {head["file"]:head["sha256"]})
        saved = torch.load(r.inside(folder, head["file"]), map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["config_sha256"] == head["config_sha256"] and saved["encoder_sha256"] == info["sha256"]
                and saved["encoder_digest"] == info["digest"], "Bounded ABC weight binding differs")
        priors = c.models_from_head(saved["head"])
        if task == "C":
            require(saved["architecture"] == ARMS[0] and saved["completed_steps"] == config["settings"]["steps"], "C is not the fixed final candidate")
            budget = report["source_pair_budget"]
            require(float(saved["head"]["pair_budget"]) == budget, "C source scale changed")
            model = FrozenBoundedCRanker(encoder, priors, budget)
        else:
            require(saved["architecture"] == "statistics_neural" and head["sha256"] == report["retained_AB_sha256"][task], "Original AB changed")
            model = enc.FrozenHybridReadout(encoder, task, priors, True)
        model.head.load_state_dict(saved["head"], strict=True)
        require(all(bool(torch.isfinite(value).all()) for value in model.head.state_dict().values()), "Nonfinite bounded ABC state")
        models[task] = model
    return c.RetainedABC(encoder, models["A"], models["B"], models["C"]).to(device).requires_grad_(False).eval()
