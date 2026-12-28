#!/usr/bin/env python3
"""C ranking loss."""


import sys
sys.dont_write_bytecode = True

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import c_ranker as c
import statistical_baselines as b

enc, r, rt, n = c.enc, c.r, c.rt, c.n
require = rt.require
VERSION = "CORAL-C-NDCG-pair-loss"
PREFIX = "c_ranking"
STATUS = "complete_C_ranking_loss_experiment"
ARMS = ("rank_pretrained", "rank_random")
PAIR_BLOCK = 128


@torch.no_grad()
def discounts(scores, k):
    """Per-item mean discount and within-tie E|d(r_i)-d(r_j)|."""
    size = len(scores)
    order = torch.argsort(scores, descending=True)
    sorted_scores = scores[order]
    _, groups, counts = torch.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    positions = torch.arange(size, dtype=torch.float64, device=scores.device)
    positional = torch.where(positions < k, 1. / torch.log2(positions + 2.), 0.)
    means = torch.zeros(len(counts), dtype=torch.float64, device=scores.device)
    means.scatter_add_(0, groups, positional)
    means /= counts
    within = torch.zeros_like(means)
    start = 0
    for group, count in enumerate(counts.tolist()):
        if count > 1:
            coefficient = count - 1 - 2 * torch.arange(count, dtype=torch.float64, device=scores.device)
            within[group] = 2 * (coefficient * positional[start:start+count]).sum() / (count * (count-1))
        start += count
    original_groups = torch.empty_like(groups)
    original_groups[order] = groups
    return means[original_groups], original_groups, within


@torch.no_grad()
def query_gradient(scores, relevance, block_size=PAIR_BLOCK):
    require(scores.ndim == relevance.ndim == 1 and scores.shape == relevance.shape, "Invalid C pair vectors")
    require(block_size > 0 and bool(torch.isfinite(scores).all()) and bool(torch.isfinite(relevance).all())
            and bool(((relevance >= 0) & (relevance <= 1)).all()), "Nonfinite/out-of-range source pair labels or scores")
    score, gain = scores.double(), relevance.double()
    size = len(score)
    gradient = torch.zeros_like(score)
    if size < 2:
        return score.sum()*0, gradient, dict(weighted_pairs=0, informative_queries=0, label_elements=size)
    k = math.ceil(.1*size)
    ideal = torch.sort(gain, descending=True).values[:k]
    idcg = (ideal / torch.log2(torch.arange(k, dtype=torch.float64, device=score.device)+2)).sum()
    if float(idcg) <= 0:
        return score.sum()*0, gradient, dict(weighted_pairs=0, informative_queries=0, label_elements=size)
    mean_discount, group, within = discounts(score, k)
    loss_sum, weight_sum = score.new_zeros(()), score.new_zeros(())
    pair_count = 0
    for start in range(0, size, block_size):
        end = min(start+block_size, size)
        difference = gain[start:end, None] - gain[None, :]
        distance = (mean_discount[start:end, None] - mean_discount[None, :]).abs()
        tied = group[start:end, None] == group[None, :]
        distance = torch.where(tied, within[group[start:end]][:, None], distance)
        weight = difference.clamp(min=0) * distance / idcg
        margin = score[start:end, None] - score[None, :]
        loss_sum += (weight * F.softplus(-margin)).sum()
        weight_sum += weight.sum()
        push = weight * torch.sigmoid(-margin)
        gradient[start:end] -= push.sum(1)
        gradient += push.sum(0)
        pair_count += int((weight > 0).sum())
    if float(weight_sum) <= 0:
        return score.sum()*0, gradient, dict(weighted_pairs=0, informative_queries=0, label_elements=size)
    return loss_sum/weight_sum, gradient/weight_sum, dict(weighted_pairs=pair_count, informative_queries=1, label_elements=size)


def supervised_loss(outputs, targets):
    require(not bool(targets["a_mask"].any()) and not bool(targets["b_mask"].any()), "C loss received A/B supervision")
    terms, count = [], 0
    for index, mask in enumerate(targets["c_mask"]):
        if not bool(mask.any()):
            continue
        score, relevance = outputs["c"][index, mask], targets["c"][index, mask]
        value, gradient, _ = query_gradient(score, relevance)
        # Numerically equal to value; d/dscore is the detached pair gradient.
        terms.append(value + ((score-score.detach()).double()*gradient).sum())
        count += int(mask.sum())
    return (torch.stack(terms).mean(), count) if terms else (None, 0)


@torch.no_grad()
def source_probe(model, examples):
    """Fixed source queries only; labels/masks never enter model.forward."""
    device = next(model.parameters()).device
    model.eval()
    rows = []
    neural_norm = float(model.head.output.weight[:, 2*enc.FEATURE_WIDTH:2*enc.FEATURE_WIDTH+model.encoder.width].norm())
    for example in examples:
        inputs, targets = n.collate_examples([example])
        inputs, targets = n.to_device(inputs, device), n.to_device(targets, device)
        actual = model(inputs)
        def zero_latent(module, arguments, state):
            return dict(state, encoded=torch.zeros_like(state["encoded"]))
        handle = model.encoder.register_forward_hook(zero_latent)
        try:
            ablated = model(inputs)
        finally:
            handle.remove()
        cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
        maximum = float((actual["c"]-ablated["c"])[cells].abs().max()) if bool(cells.any()) else 0.
        mask = targets["c_mask"][0]
        score, gain = actual["c"][0, mask], targets["c"][0, mask]
        rank_value, _, detail = query_gradient(score, gain)
        huber, count = c.supervised_loss(actual, targets)
        require(huber is not None and count > 0, "Fixed source C probe has no legal targets")
        array = gain.cpu().numpy()
        relevant = (array > 0) & (array >= np.percentile(array, 90))
        ndcg, recall = b.tie_aware_ranking(score.cpu().numpy(), array, np.ones(len(array), bool), relevant, math.ceil(.1*len(array)))
        rows.append(dict(vehicle_id=example["audit"]["vehicle_id"], window_id=example["audit"]["window_id"],
            real_C_elements=count, huber=float(huber), pair_loss=float(rank_value), ndcg=ndcg, recall=recall,
            maximum_latent_zero_score_change=maximum, **detail))
    require(rows, "No fixed source probes")
    return dict(rows=rows, fixed_source_queries=len(rows), diagnostic_forward_calls=2*len(rows),
        source_neural_weight_norm=neural_norm,
        maximum_latent_zero_score_change=max(row["maximum_latent_zero_score_change"] for row in rows),
        shared_state_dependence_on_fixed_source=neural_norm > 0 and any(row["maximum_latent_zero_score_change"] > 1e-12 for row in rows),
        dependence_scope="source_connectivity_only_not_generalization_gain", labels_only_in_loss_and_metrics=True)


def load_bundle(folder, device="cpu"):
    """A/B bytes retained; learned C on the SAME pretrained shared encoder."""
    folder = Path(folder).resolve()
    config = b.read_json(folder/(PREFIX+"_config.json"))
    report = rt.read_completed(folder, PREFIX, b.canonical_hash(config), STATUS, repair_status=False)
    require(report is not None, "C ranking experiment incomplete")
    rt.check_sources(config["code_sha256"])
    manifest = b.read_json(folder/"bundle_manifest.json")
    require(manifest["primary_C_variant"] == "rank_pretrained" and manifest["config_sha256"] == report["config_sha256"]
            and manifest["heads"]["C"]["uses_shared_state"] is True, "Learned C bundle identity changed")
    info = manifest["encoder"]
    require(info["sha256"] == config["encoder_sha256"] == report["encoder_sha256"]
            and all(manifest["heads"][task]["sha256"] == report["retained_AB_sha256"][task] for task in ("A","B")), "Retained AB/encoder identity changed")
    rt.check_files(folder, {info["file"]:info["sha256"]})
    encoder = enc.load_encoder_payload(torch.load(r.inside(folder, info["file"]), map_location="cpu", weights_only=True), device)
    require(enc.encoder_digest(encoder) == info["digest"] == report["encoder_digest"], "C bundle encoder tensor changed")
    models = {}
    for task in ("A", "B", "C"):
        head = manifest["heads"][task]
        rt.check_files(folder, {head["file"]:head["sha256"]})
        saved = torch.load(r.inside(folder, head["file"]), map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["config_sha256"] == head["config_sha256"]
                and saved["encoder_sha256"] == info["sha256"] and saved["encoder_digest"] == info["digest"], "ABC weight binding changed")
        require(saved["architecture"] == ("rank_pretrained" if task == "C" else "statistics_neural"), "Unexpected task readout branch")
        if task == "C":require(saved["completed_steps"] == config["settings"]["steps"], "C is not the fixed final checkpoint")
        prior_models = c.models_from_head(saved["head"])
        model = c.FrozenCRanker(encoder, prior_models, "prior_linear") if task == "C" else enc.FrozenHybridReadout(encoder, task, prior_models, True)
        model.head.load_state_dict(saved["head"], strict=True)
        require(all(bool(torch.isfinite(value).all()) for value in model.head.state_dict().values()), "Nonfinite ABC readout")
        models[task] = model
    return c.RetainedABC(encoder, models["A"], models["B"], models["C"]).to(device).requires_grad_(False).eval()
