"""Readout calibration."""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from statistics import mean

import numpy as np

import experiment_inputs as io


STRENGTHS = (200, 50, 10, 0)
CAPS = (0., .25, .5, .75)
ALPHAS = tuple(i / 8 for i in range(7))
RANK = "low_voltage_ranking"


def ranking(scores, rank):
    return io.b.tie_aware_ranking(scores, rank["relevance"], rank["eligible_cells"], rank["relevant_set"], rank["k"])


def blend(base, other, alpha):
    if not alpha:
        return base
    return base + alpha * (other - base)


def current_like_prior(current, prior):
    # Both scores increase for low cells. Match their spreads using only visible history.
    sd = current.std()
    return prior.mean() + (current - current.mean()) * (prior.std() / sd if sd else 0.)


def fit_support(task, support, setting):
    """Each element is one genuine, complete support window. Missing fields carry no weight."""
    if task != "C":
        residuals = defaultdict(list)
        for w in support:
            for field, (truth, pred, history, _) in w["fields"].items():
                for arm, values in (("model", pred), ("history", history)):
                    mask = np.isfinite(values)
                    if mask.any():
                        residuals[arm, field].append(float((truth[mask] - values[mask]).mean()))
        return {arm: {field: sum(delta) / (len(delta) + setting)
                      for (method, field), delta in residuals.items() if method == arm}
                for arm in ("model", "history")}
    epoch = support[0]["epoch"] if support else None
    result = dict(epoch=epoch)
    for arm in ("model", "history"):
        totals = {a: [] for a in ALPHAS if a <= setting}
        for w in support:
            if w["epoch"] != epoch or not w["prior_ready"] or (arm == "history" and not w["current_ready"]):
                continue
            first, second = (w["pred"], w["history"]) if arm == "model" else (w["history"], w["current"])
            for alpha, values in totals.items():
                values.append(ranking(blend(first, second, alpha), w["rank"])[0])
        result[arm] = max(totals, key=lambda a: mean(totals[a])) if totals[0.] else None
    return result


def window_scores(task, w, fit, fields):
    """All arms use exactly the same target elements. Z0 is the raw frozen tensor."""
    if task == "C":
        if RANK not in fields or not w["common"]:
            return {}
        usable = fit["epoch"] == w["epoch"]
        alpha = fit["model"] if usable else None
        beta = fit["history"] if usable else None
        preds = [w["pred"], blend(w["pred"], w["history"], alpha),
                 blend(w["history"], w["current"], beta)]
        return {RANK: ([ranking(p, w["rank"]) for p in preds], alpha is not None)}
    result = {}
    for field in fields.intersection(w["fields"]):
        truth, pred, history, mask = w["fields"][field]
        if mask.any():
            raw = pred[mask]
            bias = fit["model"].get(field)
            calibrated = raw if bias is None else raw.astype(float) + bias
            values = (raw, calibrated, history[mask] + fit["history"].get(field, 0.))
            result[field] = ([(float(np.abs(p - truth[mask]).astype(float).mean()),) for p in values], bias is not None)
    return result


class Scores:
    def __init__(self):
        self.sums = {}
        self.counts = defaultdict(int)
        self.blocks = defaultdict(set)
        self.fallback = defaultdict(int)

    def add(self, values, block):
        for field, (metrics, usable) in values.items():
            numbers = np.asarray(metrics, dtype=float)
            io.require(np.isfinite(numbers).all(), "Nonfinite CALIBRATION score")
            if field not in self.sums:
                self.sums[field] = np.zeros_like(numbers)
            self.sums[field] += numbers
            self.counts[field] += 1
            self.blocks[field].add(block)
            self.fallback[field] += int(not usable)

    def fields(self):
        return {f for f, n in self.counts.items() if n >= io.b.MIN_WINDOWS and len(self.blocks[f]) >= io.b.MIN_BLOCKS}

    def field_mean(self, field):
        return self.sums[field] / self.counts[field]

    def macro(self, fields):
        return np.mean([self.field_mean(f) for f in sorted(fields)], axis=0)
