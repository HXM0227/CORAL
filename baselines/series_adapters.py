"""Series adapters."""
import sys
sys.dont_write_bytecode = True

import torch
from torch import nn
from torch.nn import functional as F

from series_models import FORECASTERS, IMPUTERS, Forecaster, Imputer, Interface, brits_direction, n, require

METHODS = IMPUTERS + FORECASTERS
TASKS = ("A", "B", "C")


class TemporalReadout(Forecaster):
    """Retain the forecasting backbone and select a task-specific output width."""
    def __init__(self, method, steps, width, task):
        super().__init__(method, steps, width)
        self.task = task
        self.output_steps = steps if task == "A" else 1
        if task == "A":
            if method == "dlinear":
                self.trend = nn.Linear(steps, steps)
                self.remainder = nn.Linear(steps, steps)
                self.mask_head = nn.Linear(steps, steps, bias=False)
            else:
                self.readout = nn.Linear(self.readout.in_features, steps)

    def forward(self, values, visible, present):
        x, m = values.transpose(1, 2), visible.transpose(1, 2).float()
        if self.method == "dlinear":
            trend = F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 5, stride=1)
            return (self.trend(trend) + self.remainder(x - trend) + self.mask_head(m)).transpose(1, 2)
        if self.task == "C":
            features, scale = x, 1.
        else:
            count = m.sum(-1, keepdim=True).clamp_min(1)
            centered = (x - x.sum(-1, keepdim=True) / count) * m
            scale = (centered.square().sum(-1, keepdim=True) / count + 1e-5).sqrt()
            scale = torch.where(scale > .004, scale, 1.)
            features = centered / scale
        if self.method == "patchtst":
            patches = [F.pad(v[present], (0, self.stride), mode="replicate").unfold(-1, self.patch, self.stride)
                       for v in (features, m)]
            tokens = self.project(torch.cat(patches, -1)) + self.position
            scores = x.new_zeros((*present.shape, self.output_steps))
            scores[present] = self.readout(self.encoder(tokens).flatten(1))
        else:
            tokens = self.project(torch.cat((features, m), -1))
            scores = self.readout(self.encoder(tokens, src_key_padding_mask=~present))
        return (scores * scale).transpose(1, 2)


class TaskModel(nn.Module):
    def __init__(self, method, task, steps, interface, width, grid_seconds):
        super().__init__()
        self.method, self.task, self.interface = method, task, interface
        if method in IMPUTERS:
            if task == "B":
                require(grid_seconds > 0 and 300 % grid_seconds == 0, "Unexpected H300 grid")
                horizon = 300 // grid_seconds
                self.register_buffer("future_time", torch.arange(1, horizon + 1) / horizon)
                steps += horizon
            self.core = Imputer(method, steps, interface.features, width)
        else:
            self.core = TemporalReadout(method, steps, width, task)
        if task == "C":
            self.cell_head = nn.Linear(2, 1)

    def reconstruct(self, values, mask, present):
        if self.method in FORECASTERS:
            return self.core(values, mask, present)
        if self.task == "C" and self.method == "brits":
            # BRITS imputation copies known values. C uses the learned reconstructions.
            directions = dict(forward=brits_direction(values, mask),
                              backward=brits_direction(values.flip([1]), mask.flip([1])))
            _, forward, backward, *_ = self.core.core(directions)
            return (forward + backward) / 2
        return self.core(values, mask)

    def forward(self, inputs):
        values, mask, present, mapping = self.interface.pack(inputs)
        if self.task == "C":
            features = self.interface.unpack(self.reconstruct(values, mask, present)[:, -1], mapping)
            score = self.cell_head(features[..., :2]).squeeze(-1).sigmoid()
            cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
            return torch.where(cells, score, 0.)

        raw = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        observed = (raw[..., 1].bool() & raw[..., 7].bool() & (raw[..., 2].bool() | raw[..., 8].bool())
                    & inputs["entity_exists"][:, None, :, None])
        history = torch.where(observed, raw[..., 0], 0.)
        if self.task == "A":
            return self.restore_masked(values, mask, present, mapping, raw[..., 5].bool(),
                                       history.cumsum(1) / observed.cumsum(1).clamp_min(1))
        if self.method in IMPUTERS:
            future = values.new_zeros(values.shape[0], len(self.future_time), values.shape[2])
            future[..., -1] = self.future_time
            known = torch.zeros_like(future, dtype=torch.bool)
            known[..., -1] = True
            values, mask = torch.cat((values, future), 1), torch.cat((mask, known), 1)
        residual = self.interface.unpack(self.reconstruct(values, mask, present)[:, -1], mapping)
        return residual + history.sum(1) / observed.sum(1).clamp_min(1)

    def restore_masked(self, values, mask, present, mapping, artificial, history_mean):
        queried = artificial.any(dim=(0, 2, 3))
        times = values.shape[1]
        pad = (-times) % n.PATCH_POINTS
        patches = (torch.arange(times, device=values.device) + pad) // n.PATCH_POINTS
        residual = values.new_zeros(artificial.shape)
        for patch in patches[queried].unique():
            within = (patches == patch) & queried
            allowed = mask & (patches <= patch)[None, :, None]
            reconstructed = self.reconstruct(values.masked_fill(~allowed, 0.), allowed, present)
            residual[:, within] = self.interface.unpack(reconstructed[:, within], mapping)
        return (residual + history_mean).masked_fill(~artificial, 0.)


def make_model(method, task, steps, interface, width, grid_seconds):
    require(method in METHODS and task in TASKS, f"Unsupported source fit: {task}/{method}")
    return TaskModel(method, task, steps, interface, width, grid_seconds)
