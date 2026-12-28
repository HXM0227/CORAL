"""Series models."""
import sys
sys.dont_write_bytecode = True

from importlib.metadata import version

import torch
from torch import nn
from torch.nn import functional as F

import neural_pipeline as n
from shared_runtime import require


IMPUTERS = ("saits", "brits", "timesnet")
FORECASTERS = ("dlinear", "patchtst", "itransformer")

CHANNELS = (2, 1, 7, 2, 1)


class Interface:
    """Retain each entity's within-type index, including holes in the layout."""
    def __init__(self, cells, probes, motors):
        self.caps = (cells, probes, 1, motors, 1)
        self.slots = sum(a*b for a, b in zip(self.caps, CHANNELS))
        self.features = self.slots + 2*sum(CHANNELS) + 3*7 + 1

    def pack(self, inputs):
        require(set(inputs) == n.INPUT_KEYS, "Expected frozen permitted inputs only")
        types, exists = inputs["entity_type"], inputs["entity_exists"]
        b, t, e, _ = inputs["x"].shape
        raw = inputs["x"].reshape(b, t, e, n.CHANNELS, n.FLAGS)
        require(bool(inputs["time_exists"].all()), "Unexpected padded L300 time grid")
        values = raw.new_zeros(b, t, self.features)
        visible = torch.zeros_like(values, dtype=torch.bool)
        present = torch.zeros_like(values[:, 0], dtype=torch.bool)
        mapping = torch.full((b, e, n.CHANNELS), -1, device=raw.device, dtype=torch.long)
        offset, summary = 0, self.slots
        for kind, (capacity, width) in enumerate(zip(self.caps, CHANNELS)):
            typed = types == kind
            car, entity = torch.where(typed & exists)
            slot = typed.long().cumsum(1)[car, entity] - 1
            require(bool((slot < capacity).all()), f"Entity type {kind} exceeds frozen capacity {capacity}")
            ch = torch.arange(width, device=raw.device)
            idx = offset + slot[:, None]*width + ch
            mapping[car, entity, :width] = idx
            observed = raw[car, :, entity, :width, 1].bool() & raw[car, :, entity, :width, 7].bool()
            # Index in B,feature,T order to keep the cell and channel axes together.
            block = torch.where(observed, raw[car, :, entity, :width, 0], 0.)
            for dest, src in ((values, block), (visible, observed)):
                dest.transpose(1, 2)[car[:, None], idx] = src.transpose(1, 2)
            present[car[:, None], idx] = True
            size = capacity * width
            v = values[:, :, offset:offset+size].reshape(b, t, capacity, width)
            m = visible[:, :, offset:offset+size].reshape_as(v)
            count = m.sum(2)
            values[:, :, summary:summary+width] = v.sum(2) / count.clamp_min(1)
            visible[:, :, summary:summary+width] = count > 0
            present[:, summary:summary+width] = present[:, offset:offset+size].reshape(b, capacity, width).any(1)
            coverage = slice(summary+sum(CHANNELS), summary+sum(CHANNELS)+width)
            members = (typed & exists).sum(1)[:, None, None]
            values[:, :, coverage] = count / members.clamp_min(1)
            visible[:, :, coverage] = members > 0
            present[:, coverage] = members[:, 0] > 0
            summary += width
            offset += size
        start = self.slots + 2*sum(CHANNELS)
        flags = inputs["category_flags"]
        seen = flags[..., 0].bool()
        codes = inputs["category_codes"].masked_fill(~seen, 0)
        one_hot = codes[..., None] == torch.arange(1, 5, device=raw.device)
        category = torch.cat((one_hot, (codes > 4)[..., None], seen[..., None],
                              flags[..., 3].masked_fill(~seen, 0.)[..., None]), -1)
        values[:, :, start:-1] = category.flatten(-2)
        values[:, :, -1] = inputs["elapsed_seconds"] / 300.
        visible[:, :, start:] = True
        present[:, start:] = True
        return values, visible, present, mapping

    @staticmethod
    def unpack(prediction, mapping):
        batch = torch.arange(len(mapping), device=mapping.device)[:, None, None]
        if prediction.ndim == 3:
            result = prediction.transpose(1, 2)[batch, mapping.clamp_min(0)].permute(0, 3, 1, 2)
            return result.masked_fill(mapping[:, None] < 0, 0.)
        return prediction[batch, mapping.clamp_min(0)].masked_fill(mapping < 0, 0.)


def brits_direction(values, mask):
    steps = torch.arange(values.size(1), device=values.device)[None, :, None]
    previous = torch.where(mask, steps, 0).cummax(1).values
    delta = steps - F.pad(previous[:, :-1], (0, 0, 1, 0))
    return dict(X=values, missing_mask=mask.float(), deltas=delta.float())


class Imputer(nn.Module):
    def __init__(self, method, steps, features, width):
        super().__init__()
        require(version("pypots") == "1.5", "SERIES requires pypots==1.5")
        self.method = method
        if method == "saits":
            from pypots.nn.modules.saits import BackboneSAITS
            self.core = BackboneSAITS(steps, features, 1, width, 4, width//4, width//4, 2*width, 0., 0.)
            self.register_buffer("attention", (~torch.eye(steps, dtype=torch.bool))[None])
        elif method == "brits":
            from pypots.nn.modules.brits import BackboneBRITS
            self.core = BackboneBRITS(steps, features, width)
        elif method == "timesnet":
            from pypots.imputation.timesnet.core import _TimesNet
            from pypots.nn.modules.loss import MAE
            self.core = _TimesNet(1, steps, 2*features, 2, width, 2*width, 3, 0., False, MAE(), MAE())
        else:
            raise ValueError(method)

    def forward(self, values, mask):
        if self.method == "saits":
            return self.core(values, mask.float(), self.attention)[2]
        if self.method == "brits":
            directions = dict(forward=brits_direction(values, mask),
                              backward=brits_direction(values.flip([1]), mask.flip([1])))
            return self.core(directions)[0]
        data = torch.cat((values, mask.float()), -1)
        return self.core(dict(X=data, missing_mask=torch.cat((mask, torch.ones_like(mask)), -1).float())
                         )["reconstruction"][..., :values.size(-1)]


class Forecaster(nn.Module):
    """Mask-aware lightweight DLinear, PatchTST and iTransformer at H300."""
    def __init__(self, method, steps, width):
        super().__init__()
        self.method = method
        if method == "dlinear":
            self.trend = nn.Linear(steps, 1)
            self.remainder = nn.Linear(steps, 1)
            self.mask_head = nn.Linear(steps, 1, bias=False)
            return
        if method == "patchtst":
            self.patch = min(8, steps)
            self.stride = max(1, self.patch//2)
            patches = 1 + (steps + self.stride - self.patch)//self.stride
            self.project = nn.Linear(2*self.patch, width)
            self.position = nn.Parameter(torch.empty(patches, width))
            nn.init.normal_(self.position, std=.02)
            self.readout = nn.Linear(width*patches, 1)
        elif method == "itransformer":
            self.project = nn.Linear(2*steps, width)
            self.readout = nn.Linear(width, 1)
        else:
            raise ValueError(method)
        layer = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, values, visible, present):
        x, m = values.transpose(1, 2), visible.transpose(1, 2).float()
        if self.method == "dlinear":
            trend = F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 5, stride=1)
            return (self.trend(trend) + self.remainder(x-trend) + self.mask_head(m)).squeeze(-1)
        count = m.sum(-1, keepdim=True).clamp_min(1)
        mean = x.sum(-1, keepdim=True) / count
        centered = (x-mean)*m
        scale = ((centered.square().sum(-1, keepdim=True)/count) + 1e-5).sqrt()
        # All-missing or effectively constant histories retain the source scale.
        scale = torch.where(scale > .004, scale, 1.)
        z = centered / scale
        if self.method == "patchtst":
            features = [F.pad(v[present], (0, self.stride), mode="replicate").unfold(-1, self.patch, self.stride)
                        for v in (z, m)]
            tokens = self.project(torch.cat(features, -1)) + self.position
            scores = x.new_zeros(present.shape)
            scores[present] = self.readout(self.encoder(tokens).flatten(1)).squeeze(-1)
        else:
            tokens = self.project(torch.cat((z, m), -1))
            scores = self.readout(self.encoder(tokens, src_key_padding_mask=~present)).squeeze(-1)
        return scores*scale.squeeze(-1) + mean.squeeze(-1)


class SeriesModel(nn.Module):
    def __init__(self, method, steps, interface, width):
        super().__init__()
        self.method, self.interface = method, interface
        self.core = (Imputer(method, steps, interface.features, width) if method in IMPUTERS
                     else Forecaster(method, steps, width))

    def forward(self, inputs):
        values, mask, present, mapping = self.interface.pack(inputs)
        if self.method not in IMPUTERS:
            return self.interface.unpack(self.core(values, mask, present), mapping)
        b, t, e, _ = inputs["x"].shape
        artificial = inputs["x"].reshape(b, t, e, n.CHANNELS, n.FLAGS)[..., 5].bool()
        query = artificial.any(dim=(0, 2, 3))

        pad = (-t) % n.PATCH_POINTS
        patches = (torch.arange(t, device=values.device) + pad) // n.PATCH_POINTS
        out = values.new_zeros(b, t, e, n.CHANNELS)
        for patch in patches[query].unique():
            within = (patches == patch) & query
            allowed = mask & (patches <= patch)[None, :, None]
            reconstructed = self.core(values.masked_fill(~allowed, 0.), allowed)
            out[:, within] = self.interface.unpack(reconstructed[:, within], mapping)
        return out.masked_fill(~artificial, 0.)


class RankVoltage(nn.Module):
    """C uses B's standardized raw cell voltage at +300 s; lower ranks first."""
    def __init__(self, forecaster):
        super().__init__()
        self.forecaster = forecaster

    def forward(self, inputs):
        voltage = self.forecaster(inputs)[..., 0]
        cells = (inputs["entity_type"] == n.CELL) & inputs["entity_exists"]
        return torch.where(cells, -voltage, 0.)


class BoltForecast(nn.Module):
    def __init__(self, directory, device, interface):
        super().__init__()
        from chronos import BaseChronosPipeline, ChronosBoltPipeline
        self.pipeline = BaseChronosPipeline.from_pretrained(str(directory), device_map=str(device),
                                                            local_files_only=True, torch_dtype=torch.float32)
        require(isinstance(self.pipeline, ChronosBoltPipeline), "Expected Chronos-Bolt weights")
        self.interface = interface

    def forward(self, inputs):
        x, visible, _, mapping = self.interface.pack(inputs)
        elapsed = inputs["elapsed_seconds"]
        spacing = elapsed.diff(dim=1)
        dt = float(spacing[0, 0])
        require(dt > 0 and bool((spacing == dt).all()) and 300 % dt == 0, "Unexpected H300 grid")
        horizon = int(300/dt)
        series = x.masked_fill(~visible, torch.nan).transpose(1, 2)
        active = visible.any(1)
        active[:, self.interface.slots:] = False
        # Empty channels have no univariate context. Use the frozen source center.
        pred = x.new_zeros(active.shape)
        rows = series[active]
        if len(rows):
            forecasts = []
            for group in rows.split(64):
                quantiles, _ = self.pipeline.predict_quantiles(group.cpu(), prediction_length=horizon,
                                                              quantile_levels=[.5])
                forecasts.append(quantiles[:, -1, 0].to(x.device))
            pred[active] = torch.cat(forecasts)
        return self.interface.unpack(pred, mapping)
