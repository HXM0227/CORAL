#!/usr/bin/env python3
"""Abc baseline models."""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import neural_pipeline as n
import ridge_baselines as ridge
from shared_runtime import require


TABULAR = ("ridge", "random_forest", "svr", "xgboost", "lightgbm", "catboost")
NEURAL = ("mlp", "cnn1d", "lstm", "gru", "tcn", "transformer")
RANK_FIELD = "low_voltage_ranking"
WIDTH = 64
LEARNING_RATE = 1e-3
TREES = 200
FOREST_TREES = 120
RIDGE_ALPHA = 0.001
SVR_C = 2.0
SVR_EPSILON = 0.05


def output_shape(inputs, task):
    times, entities = inputs["x"].shape[:2]
    if task == "A":
        return times, entities, n.CHANNELS
    if task == "B":
        return entities, n.CHANNELS
    return (entities,)


def tabular_rows(inputs, task):
    """Return feature rows, legal history offsets and flat output positions."""
    exists = inputs["entity_exists"].numpy()
    raw = inputs["x"].numpy().reshape(*inputs["x"].shape[:2], n.CHANNELS, n.FLAGS)
    if task == "C":
        cells = np.flatnonzero(exists & (inputs["entity_type"].numpy() == n.CELL))
        if not len(cells):
            return {}
        phi, _ = ridge.features(inputs)
        own = raw[:, cells]
        visible = own[:, :, 0, 1].astype(bool)
        observed = visible & own[:, :, 0, 2].astype(bool) & (visible.mean(1) >= .9)[:, None]
        count = observed.sum(0)
        bias = np.divide(-np.where(observed, own[:, :, 1, 0], 0.).sum(0, dtype=float), count,
                         out=np.zeros(len(cells)), where=count > 0)
        features = np.column_stack((phi[cells, 1], bias, count > 0)).astype(np.float32)
        return {RANK_FIELD: (features, np.zeros(len(cells)), cells)}

    ids = ridge.input_fields(inputs)
    selected = ((ids >= 0) & exists[:, None])[None, ...]
    queries = [-1]
    if task == "A":
        # Closure can mask a carried summary and its original sample before
        # the service cutoff. Query positions come from the input mask.
        selected = selected & raw[..., 5].astype(bool)
        queries = np.flatnonzero(selected.any(axis=(1, 2)))
    rows = defaultdict(list)
    for query in queries:
        phi, mean = ridge.features(inputs, int(query))
        active = selected[query]
        for field_id in np.unique(ids[active]):
            keep = active & (ids == field_id)
            positions = np.flatnonzero(keep) + max(0, int(query)) * ids.size
            rows[n.FIELDS[int(field_id)]].append((phi[keep].astype(np.float32), mean[keep], positions))
    return {field: tuple(np.concatenate(column) for column in zip(*parts)) for field, parts in rows.items()}


@dataclass
class FitData:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    group_weight: np.ndarray
    weight: np.ndarray
    vehicles: int


def make_fit_data(parts, seed, row_cap=None):
    """Each part is one source vehicle; within it, each window is one group."""
    matrices, labels, groups, weights = [], [], [], []
    require(parts and (row_cap is None or row_cap >= len(parts)), "SVR row cap must cover every source vehicle for this field")
    quota = None if row_cap is None else row_cap // len(parts)
    rng = np.random.default_rng(seed)
    for x, y, sizes in parts:
        require(len(x) == len(y) == int(sizes.sum()) and len(sizes) and np.all(sizes > 0),
                "Invalid source rows or group boundaries")
        if quota is not None and len(y) > quota:
            indices = np.sort(rng.choice(len(y), size=quota, replace=False))
            group_indices = np.searchsorted(np.cumsum(sizes), indices, side="right")
            sizes = np.bincount(group_indices, minlength=len(sizes))
            sizes = sizes[sizes > 0]
            x, y = x[indices], y[indices]
        require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite source training data")
        matrices.append(x)
        labels.append(y)
        groups.append(sizes)
        weights.append(np.full(len(sizes), 1. / len(sizes)))
    x, y, sizes = np.concatenate(matrices), np.concatenate(labels), np.concatenate(groups)
    group_weight = np.concatenate(weights)
    weight = np.repeat(group_weight / sizes, sizes)
    weight /= weight.mean()
    group_weight /= group_weight.mean()
    return FitData(x, y, sizes, group_weight, weight, len(parts))


@dataclass
class ConstantRegressor:
    value: float

    def predict(self, x):
        return np.full(len(x), self.value)


def fit_estimator(method, task, data, seed, threads):
    """Fit a fixed recipe. C train groups never cross windows."""
    x, y, weight = data.x, data.y, data.weight
    rank = task == "C" and method in ("xgboost", "lightgbm", "catboost")
    variable_features = any(np.any(x[start:start + 8192] != x[0]) for start in range(0, len(x), 8192))
    if not rank and (np.all(y == y[0]) or not variable_features):
        value = float(np.average(y, weights=weight))
        return ConstantRegressor(value), {"objective": "constant_source_regression"}
    if rank:
        require(np.all((0 <= y) & (y <= 1)), "C relevance outside [0, 1]")
        # A constant input has no learnable rank regardless of group relevance.
        if not variable_features:
            return ConstantRegressor(0.), {"objective": "constant_source_features"}
    if method in ("ridge", "svr"):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR

        alpha = RIDGE_ALPHA * len(y)
        regressor = Ridge(alpha=alpha, solver="cholesky") if method == "ridge" else SVR(
            kernel="rbf", C=SVR_C, epsilon=SVR_EPSILON, gamma="scale", cache_size=512)
        scaler = StandardScaler().fit(x, sample_weight=weight)
        scaled = scaler.transform(x)
        if method == "svr":
            variance = scaled.astype(np.float64).var()
            regressor.set_params(gamma=1. / (scaled.shape[1] * variance) if variance > 0 else 1.)
        regressor.fit(scaled, y, sample_weight=weight)
        model = Pipeline([("scale", scaler), ("regressor", regressor)])
        details = {"objective": method, "source_feature_scaling": True}
        if method == "ridge":
            details["alpha"] = alpha
        else:
            details.update(support_vectors=int(len(regressor.support_)), gamma=regressor.gamma)
        return model, details
    if method == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=FOREST_TREES, max_depth=16, max_leaf_nodes=1024,
                                     min_samples_leaf=5, max_features=.5, max_samples=min(65536, len(y)),
                                     n_jobs=threads, random_state=seed)
        model.fit(x, y, sample_weight=weight)
        return model, {"objective": "squared_error", "bootstrap_rows": min(65536, len(y))}
    if method == "xgboost":
        from xgboost import XGBRanker, XGBRegressor

        options = dict(n_estimators=TREES, learning_rate=.05, max_depth=6, tree_method="hist",
                       n_jobs=threads, random_state=seed)
        if rank:
            model = XGBRanker(objective="rank:ndcg", ndcg_exp_gain=False,
                              lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=20, **options)
            model.fit(x, y, group=data.groups, sample_weight=data.group_weight, verbose=False)
            return model, {"objective": "rank:ndcg", "gain": "continuous_linear"}
        model = XGBRegressor(objective="reg:squarederror", **options)
        model.fit(x, y, sample_weight=weight)
        return model, {"objective": "reg:squarederror"}
    if method == "lightgbm":
        from lightgbm import LGBMRanker, LGBMRegressor

        options = dict(n_estimators=TREES, learning_rate=.05, num_leaves=31, min_child_samples=20,
                       random_state=seed, n_jobs=threads, deterministic=True, force_col_wise=True, verbosity=-1)
        if rank:
            gain, grades = np.unique(y, return_inverse=True)
            model = LGBMRanker(objective="lambdarank", label_gain=gain.tolist(), lambdarank_truncation_level=20, **options)
            model.fit(x, grades, group=data.groups, sample_weight=np.repeat(data.group_weight, data.groups))
            return model, {"objective": "lambdarank", "label_gain": gain.tolist()}
        model = LGBMRegressor(objective="regression", **options)
        model.fit(x, y, sample_weight=weight)
        return model, {"objective": "regression"}
    if method == "catboost":
        from catboost import CatBoostRanker, CatBoostRegressor

        options = dict(iterations=TREES, learning_rate=.05, depth=6, random_seed=seed, thread_count=threads,
                       verbose=False, allow_writing_files=False, task_type="CPU")
        if rank:
            model = CatBoostRanker(loss_function="PairLogit:max_pairs=64", **options)
            group_ids = np.repeat(np.arange(len(data.groups)), data.groups)
            model.fit(x, y, group_id=group_ids, group_weight=np.repeat(data.group_weight, data.groups))
            return model, {"objective": "PairLogit:max_pairs=64", "gain": "continuous_label_order"}
        model = CatBoostRegressor(loss_function="RMSE", **options)
        model.fit(x, y, sample_weight=weight)
        return model, {"objective": "RMSE"}
    raise ValueError("Unknown estimator: " + method)


def predict_estimator(method, model, x, threads):
    if method == "svr" and not isinstance(model, ConstantRegressor):
        from sklearn.metrics.pairwise import rbf_kernel

        # Same fitted RBF expansion as libsvm, batched for full-population scoring.
        fit = model.named_steps["regressor"]
        if not len(fit.support_):
            return np.full(len(x), fit.intercept_[0])
        query = model.named_steps["scale"].transform(x).astype(np.float64)
        result = np.empty(len(query))
        for start in range(0, len(query), 512):
            batch = query[start:start + 512]
            kernel = rbf_kernel(batch, fit.support_vectors_, gamma=fit.gamma)
            result[start:start + len(batch)] = kernel @ fit.dual_coef_[0] + fit.intercept_[0]
        return result
    if method == "lightgbm" and hasattr(model, "booster_"):
        return model.booster_.predict(x, num_threads=threads)
    if method == "catboost" and not isinstance(model, ConstantRegressor):
        return model.predict(x, thread_count=threads)
    return model.predict(x)


class CausalConv(nn.Module):
    def __init__(self, dilation, residual=False):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        self.residual = residual

    def forward(self, x):
        result = F.gelu(self.conv(F.pad(x, (self.pad, 0))))
        return x + result if self.residual else result


class SequenceModel(nn.Module):
    """Task-specific model with shared weights across entities of each window."""

    def __init__(self, method, task, timesteps):
        super().__init__()
        # Own flags/values, by-type means and visible fractions, categories,
        # relative time and entity type.
        channels = n.CHANNELS * n.FLAGS + 2 * 5 * n.CHANNELS + 3 * 7 + 1 + 5
        self.method, self.task, self.timesteps = method, task, timesteps
        if method == "mlp":
            self.encoder = nn.Sequential(nn.Flatten(1), nn.Linear(timesteps * channels, WIDTH),
                                         nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())
        else:
            self.project = nn.Linear(channels, WIDTH)
            if method in ("cnn1d", "tcn"):
                dilations = (1, 1, 1) if method == "cnn1d" else (1, 2, 4, 8, 16)
                self.encoder = nn.Sequential(*(CausalConv(d, method == "tcn") for d in dilations))
            elif method in ("lstm", "gru"):
                hidden = nn.LSTM if method == "lstm" else nn.GRU
                self.encoder = hidden(WIDTH, WIDTH, num_layers=2, batch_first=True)
            elif method == "transformer":
                layer = nn.TransformerEncoderLayer(WIDTH, 4, 128, dropout=0., activation="gelu", batch_first=True)
                self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            else:
                raise ValueError("Unknown neural model: " + method)
        width = {"A": n.PATCH_POINTS * n.CHANNELS, "B": n.CHANNELS, "C": 1}[task]
        self.output = nn.Linear(WIDTH, width)

    def encode_at(self, sequence, stops):
        """Read the temporal backbone at the given ends of permitted histories."""
        times = sequence.shape[1]
        if self.method == "mlp":
            states = [self.encoder(sequence if stop == times-1 else
                                   F.pad(sequence[:, :stop+1], (0, 0, 0, times-1-stop))) for stop in stops]
            return torch.stack(states, dim=1)
        sequence = self.project(sequence)
        if self.method in ("cnn1d", "tcn"):
            return self.encoder(sequence.transpose(1, 2))[:, :, stops].transpose(1, 2)
        if self.method in ("lstm", "gru"):
            return self.encoder(sequence)[0][:, stops]
        mask = torch.ones(times, times, device=sequence.device, dtype=torch.bool).triu(1)
        return self.encoder(sequence, mask=mask)[:, stops]

    def forward(self, inputs):
        require(set(inputs) == n.INPUT_KEYS, "Model accepts only permitted inputs")
        batch, times, entities, _ = inputs["x"].shape
        require(times == self.timesteps and bool(inputs["time_exists"].all()), "Changed L300 time grid")
        exists, types = inputs["entity_exists"], inputs["entity_type"]
        raw = inputs["x"].reshape(batch, times, entities, n.CHANNELS, n.FLAGS)
        visible = raw[..., 1].bool() & raw[..., 7].bool() & exists[:, None, :, None]
        parts = list(raw.unbind(-1))
        for i in (0, 2, 3, 4):
            parts[i] = torch.where(visible, parts[i], 0.)
        parts[1] = visible.to(raw.dtype)
        clean = torch.stack(parts, -1).flatten(-2)
        kinds = F.one_hot(types.clamp(min=0), 5).to(raw.dtype) * exists.unsqueeze(-1)
        count = torch.einsum("btec,beg->btgc", parts[1], kinds)
        total = torch.einsum("btec,beg->btgc", parts[0], kinds)
        mean = (total / count.clamp_min(1)).flatten(-2)
        coverage = (count / kinds.sum(1)[:, None, :, None].clamp_min(1)).flatten(-2)
        flags = inputs["category_flags"]
        seen = flags[..., 0].bool()
        codes = torch.where(seen, inputs["category_codes"], 0)
        category = torch.cat(((codes[..., None] == torch.arange(1, 5, device=raw.device)).to(raw.dtype),
                              (codes > 4)[..., None], seen[..., None],
                              torch.where(seen, flags[..., 3], 0.)[..., None]), -1).flatten(-2)
        context = torch.cat((mean, coverage, category, inputs["elapsed_seconds"][..., None] / 300.), -1)
        active = exists
        shape = (batch, entities, self.output.out_features)
        if self.task == "A":
            artificial = raw[..., 5].bool() & exists[:, None, :, None]
            active = artificial.any(dim=(1, 3))
            shape = (batch, times, entities, n.CHANNELS)
        elif self.task == "C":
            active = exists & (types == n.CELL)
        car, entity = torch.where(active)
        out = raw.new_zeros(shape)
        if len(car):
            own = clean.permute(0, 2, 1, 3)[car, entity]
            kind = kinds[car, entity, None].expand(-1, times, -1)
            sequence = torch.cat((own, context[car], kind), -1)
            if self.task == "A":


                queries = torch.where(artificial.any(dim=(0, 2, 3)))[0]
                pad = (-times) % n.PATCH_POINTS
                patch, phase = (queries+pad) // n.PATCH_POINTS, (queries+pad) % n.PATCH_POINTS
                patches, patch_position = torch.unique(patch, sorted=True, return_inverse=True)
                stops = ((patches + 1) * n.PATCH_POINTS - pad - 1).tolist()
                scores = self.output(self.encode_at(sequence, stops)).reshape(
                    len(car), len(stops), n.PATCH_POINTS, n.CHANNELS)
                out[car[:, None], queries[None, :], entity[:, None]] = scores[:, patch_position, phase]
                out = torch.where(artificial, out, 0.)
            else:
                out[car, entity] = self.output(self.encode_at(sequence, [times-1])[:, 0])
        if self.task == "C":
            return out.squeeze(-1).sigmoid()
        observed = visible & (parts[2].bool() | raw[..., 8].bool())
        values = parts[0] * observed
        if self.task == "A":
            return out + values.cumsum(1) / observed.cumsum(1).clamp_min(1)
        return out + values.sum(1) / observed.sum(1).clamp_min(1)


def supervised_loss(prediction, targets, task):
    """Average labels within field and window, then windows within a batch."""
    truth, mask = targets[task.lower()], targets[task.lower() + "_mask"]
    require(prediction.shape == truth.shape, f"{task} prediction and target shapes differ")
    if task == "C":
        error = torch.where(mask, (prediction - truth).square(), 0.)
        counts = mask.sum(1)
        require(bool((counts > 0).all()), "C source batch has an unlabelled window")
        return (error.sum(1) / counts).mean()
    ids = targets["field_index"]
    if task == "A":
        ids = ids[:, None].expand_as(mask)
    ids = ids.flatten(1).clamp_min(0)
    error = torch.where(mask, (prediction - truth).abs(), 0.).flatten(1)
    counts = error.new_zeros((len(error), len(n.FIELDS))).scatter_add_(1, ids, mask.flatten(1).to(error.dtype))
    sums = torch.zeros_like(counts).scatter_add_(1, ids, error)
    fields = (counts > 0).sum(1)
    require(bool((fields > 0).all()), "Regression source batch has an unlabelled window")
    return ((sums / counts.clamp_min(1)).sum(1) / fields).mean()
