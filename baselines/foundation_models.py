"""Foundation models."""
import sys
sys.dont_write_bytecode = True

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from series_models import Interface, n, require

TASKS = ("A", "B", "C")
MODELS = {
    "chronos_bolt": ("amazon/chronos-bolt-small", "chronos-forecasting"),
    "moment": ("AutonLab/MOMENT-1-small", "momentfm"),
}
ENCODER_CONFIGS = {
    "chronos_bolt": dict(
        t5=dict(d_model=512, d_ff=2048, d_kv=64, num_heads=8, num_layers=6, num_decoder_layers=6,
                decoder_start_token_id=0, feed_forward_proj="relu", dropout_rate=.1,
                initializer_factor=.05, vocab_size=2),
        patches=dict(context_length=2048, input_patch_size=16, input_patch_stride=16,
                     prediction_length=64, use_reg_token=True,
                     quantiles=[.1, .2, .3, .4, .5, .6, .7, .8, .9]),
    ),
    "moment": dict(
        t5=dict(d_model=512, d_ff=1024, d_kv=64, num_heads=6, num_layers=8, num_decoder_layers=8,
                decoder_start_token_id=0, feed_forward_proj="gated-gelu", dropout_rate=.1,
                tie_word_embeddings=False, vocab_size=32128),
        context_length=512, patch_length=8,
    ),
}


def pool(tokens, support):
    return (tokens * support[..., None]).sum(1) / support.sum(1, keepdim=True).clamp_min(1)


class ChronosEncoder(nn.Module):
    def __init__(self, settings):
        super().__init__()
        from chronos.chronos_bolt import ChronosBoltModelForForecasting
        from transformers import T5Config

        config = T5Config(**settings["t5"], chronos_config=settings["patches"])
        model = ChronosBoltModelForForecasting(config)
        del model.decoder, model.output_patch_embedding
        self.model = model
        self.width = model.config.d_model
        self.context_length = model.chronos_config.context_length

    def forward(self, values, seen):
        require(values.shape[-1] <= self.context_length, "L300 exceeds the Chronos-Bolt context limit")
        tokens, _, _, support = self.model.encode(values.masked_fill(~seen, torch.nan), mask=seen)
        return pool(tokens, support)


class MomentEncoder(nn.Module):
    def __init__(self, settings):
        super().__init__()
        from momentfm.models.layers.embed import PatchEmbedding, Patching
        from transformers import T5Config, T5EncoderModel

        config = T5Config(**settings["t5"])
        self.encoder = T5EncoderModel(config).get_encoder()
        self.patch_length = settings["patch_length"]
        self.context_length = settings["context_length"]
        self.width = config.d_model
        self.embedding = PatchEmbedding(d_model=self.width, seq_len=self.context_length, patch_len=self.patch_length,
                                        stride=self.patch_length, add_positional_embedding=True)
        self.tokenizer = Patching(patch_len=self.patch_length, stride=self.patch_length)

    def forward(self, values, seen):

        support = seen.sum(-1, keepdim=True).clamp_min(1)
        centered = (values - values.sum(-1, keepdim=True) / support).masked_fill(~seen, 0.)
        scale = (centered.square().sum(-1, keepdim=True) / support).sqrt() + 1e-5
        pad = (-values.shape[-1]) % self.patch_length
        require(values.shape[-1] + pad <= self.context_length, "L300 exceeds the MOMENT context limit")
        series = F.pad(centered / scale, (pad, 0))
        patch_seen = F.pad(seen, (pad, 0)).unfold(-1, self.patch_length, self.patch_length).any(-1)
        embedding_mask = patch_seen.repeat_interleave(self.patch_length, dim=-1).long()
        tokens = self.embedding(self.tokenizer(series[:, None]), mask=embedding_mask)[:, 0]
        attention = patch_seen.clone()
        # Give a completely absent channel one mask token as context.
        attention[:, -1] |= ~attention.any(-1)
        hidden = self.encoder(inputs_embeds=tokens, attention_mask=attention).last_hidden_state
        return pool(hidden, attention)


class TaskModel(nn.Module):
    def __init__(self, method, task, settings, interface, width, series_chunk):
        super().__init__()
        require(method in MODELS and task in TASKS, f"Unsupported TSFM task {task}/{method}")
        self.task, self.interface, self.series_chunk = task, interface, series_chunk
        self.backbone = (ChronosEncoder if method == "chronos_bolt" else MomentEncoder)(settings)
        # Include the source-scaled history mean and observed fraction per channel.
        feature_width = self.backbone.width + 2
        if task == "C":
            feature_width *= 2
        self.head = nn.Sequential(nn.Linear(feature_width, width), nn.GELU(),
                                  nn.Linear(width, n.PATCH_POINTS if task == "A" else 1))
        self.backbone.requires_grad_(True)

    def encode(self, values, seen):
        features = []
        for start in range(0, len(values), self.series_chunk):
            v = values[start:start+self.series_chunk]
            m = seen[start:start+self.series_chunk]
            observed = m.sum(-1, keepdim=True)
            stats = (v.sum(-1, keepdim=True) / observed.clamp_min(1), observed.to(v.dtype) / v.shape[-1])
            state = (checkpoint(self.backbone, v, m, use_reentrant=False) if self.training and torch.is_grad_enabled()
                     else self.backbone(v, m))
            features.append(torch.cat((state, *stats), dim=-1))
        return torch.cat(features)

    def forward(self, inputs):
        values, seen, _, mapping = self.interface.pack(inputs)
        values, seen = values.transpose(1, 2), seen.transpose(1, 2)
        exists = inputs["entity_exists"]
        if self.task == "C":
            cells = exists & (inputs["entity_type"] == n.CELL)
            result = values.new_zeros(cells.shape)
            car, entity = torch.where(cells)
            if len(car):
                channels = mapping[car, entity, :2]
                rt_values = values[car[:, None], channels].flatten(0, 1)
                rt_seen = seen[car[:, None], channels].flatten(0, 1)
                features = self.encode(rt_values, rt_seen).reshape(len(car), -1)
                result[car, entity] = self.head(features).squeeze(-1).sigmoid()
            return result

        raw = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        known = (raw[..., 1].bool() & raw[..., 7].bool() & (raw[..., 2].bool() | raw[..., 8].bool())
                 & exists[:, None, :, None])
        history = torch.where(known, raw[..., 0], 0.)
        if self.task == "A":
            queried = raw[..., 5].bool() & exists[:, None, :, None] & (mapping[:, None] >= 0)
            mean = history.cumsum(1) / known.cumsum(1).clamp_min(1)
            return self.impute(values, seen, mapping, queried, mean)
        base = history.sum(1) / known.sum(1).clamp_min(1)
        car, entity, channel = torch.where(mapping >= 0)
        slots = mapping[car, entity, channel]
        residual = values.new_zeros(mapping.shape)
        if len(car):
            residual[car, entity, channel] = self.head(self.encode(values[car, slots], seen[car, slots])).squeeze(-1)
        return residual + base

    def impute(self, values, seen, mapping, queried, mean):
        times = queried.shape[1]
        positions = torch.arange(times, device=values.device)
        pad = (-times) % n.PATCH_POINTS
        groups, offsets = (positions + pad) // n.PATCH_POINTS, (positions + pad) % n.PATCH_POINTS
        residual = values.new_zeros(queried.shape)
        for group in groups[queried.any(dim=(0, 2, 3))].unique():
            indices = positions[groups == group]
            stop = int(indices[-1]) + 1
            car, entity, channel = torch.where(queried[:, indices].any(dim=1))
            slots = mapping[car, entity, channel]
            scores = self.head(self.encode(values[car, slots, :stop], seen[car, slots, :stop]))
            residual[car[:, None], indices, entity[:, None], channel[:, None]] = scores[:, offsets[indices]]
        return (residual + mean).masked_fill(~queried, 0.)
