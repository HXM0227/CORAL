#!/usr/bin/env python3
"""Local encoder."""


import sys
sys.dont_write_bytecode = True

import random
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import neural_pipeline as n
import shared_tasks as st

VERSION = "CORAL-local-encoder"
VARIANTS = ("local_context", "context_only")


class LocalContextModel(n.CoralModel):
    """Keep entity-local patches directly available alongside final context."""
    def __init__(self, variant, width=64, layers=2, heads=4):
        if variant not in VARIANTS or isinstance(width, bool) or width <= 0 or width % 2:
            raise ValueError("Invalid local/context variant or even model width")
        super().__init__("hierarchical", width, layers, heads)
        self.variant = variant
        self.local_projection = nn.Linear(width, width // 2)
        self.context_projection = nn.Linear(width, width // 2)

    def combine_representations(self, local, context, exists):
        """Concatenate separate halves; ablation changes only the first input."""
        first = local if self.variant == "local_context" else context
        shared = torch.cat((self.local_projection(first), self.context_projection(context)), dim=-1)
        return shared * exists[:, None, :, None]

    def forward(self, batch):
        # This is the original permitted-input path, through the identical two
        # hierarchical spatial passes and causal temporal blocks. It is kept
        # explicit so collecting the local tensor needs no hooks or mutation.
        if set(batch) != n.INPUT_KEYS:
            raise ValueError("network requires allowed inputs only")
        x, exists, kinds = batch["x"], batch["entity_exists"], batch["entity_type"]
        batch_size, points, entities, _ = x.shape
        if torch.any((kinds[exists] < 0) | (kinds[exists] >= 5)) or not torch.all(exists.any(dim=1)):
            raise ValueError("invalid component type or presence")
        x = torch.where(exists[:, None, :, None] & batch["time_exists"][:, :, None, None], x, 0.)
        channels = x.reshape(batch_size, points, entities, n.CHANNELS, n.FLAGS)
        visible = channels[..., 1].bool() & channels[..., 7].bool()
        pieces = list(channels.unbind(dim=-1))
        pieces[0] = torch.where(visible, pieces[0], 0.)
        pieces[4] = torch.where(visible, pieces[4], 0.)
        x = torch.stack(pieces, dim=-1).reshape(batch_size, points, entities, n.CHANNELS * n.FLAGS)
        point = self.point(x) + self.time(batch["elapsed_seconds"][:, :, None] / 300.)[:, :, None]
        category_visible = batch["category_flags"][..., 0].bool()
        codes = torch.where(category_visible, batch["category_codes"], 0)
        flags = torch.where(category_visible[..., None], batch["category_flags"], 0.)
        category = sum(embedding(codes[:, :, j]) for j, embedding in enumerate(self.category))
        category = category + self.category_flags(flags.reshape(batch_size, points, 12))
        point = point + category[:, :, None] * (kinds == n.VEHICLE)[:, None, :, None]
        point = point * batch["time_exists"][:, :, None, None] * exists[:, None, :, None]
        padding = (-points) % n.PATCH_POINTS
        point = F.pad(point, (0, 0, 0, 0, padding, 0))
        patches = (points + padding) // n.PATCH_POINTS
        point = point.reshape(batch_size, patches, n.PATCH_POINTS, entities, self.width).permute(0, 1, 3, 2, 4)
        local = self.patch(point.reshape(batch_size, patches, entities, n.PATCH_POINTS * self.width))
        local = local + self.type_embedding(kinds.clamp(min=0))[:, None]
        local = local * exists[:, None, :, None]
        spatial = local.reshape(batch_size * patches, entities, self.width)
        expanded_types = kinds[:, None].expand(batch_size, patches, entities).reshape(batch_size * patches, entities)
        present = exists[:, None].expand(batch_size, patches, entities).reshape(batch_size * patches, entities)
        allowed = torch.zeros((batch_size * patches, entities, entities), device=x.device, dtype=torch.bool)
        pairs = ((n.CELL, n.PACK), (n.PROBE, n.PACK), (n.PACK, n.CELL), (n.PACK, n.PROBE),
                 (n.PACK, n.MOTOR), (n.PACK, n.VEHICLE), (n.MOTOR, n.PACK), (n.MOTOR, n.VEHICLE),
                 (n.VEHICLE, n.PACK), (n.VEHICLE, n.MOTOR))
        for source, target in pairs:
            allowed |= (expanded_types == source)[:, :, None] & (expanded_types == target)[:, None, :]
        allowed |= torch.eye(entities, device=x.device, dtype=torch.bool)[None]
        allowed |= (~present)[:, :, None] & present[:, None, :]
        mask = (~allowed).repeat_interleave(self.heads, dim=0)
        for _ in range(2):
            spatial = self.spatial(spatial, mask=mask, padding=~present)
        temporal = spatial.reshape(batch_size, patches, entities, self.width).permute(0, 2, 1, 3)
        temporal = temporal.reshape(batch_size * entities, patches, self.width)
        causal = torch.ones(patches, patches, dtype=torch.bool, device=x.device).triu(1)
        for block in self.temporal:
            temporal = block(temporal, mask=causal)
        context = self.output_norm(temporal).reshape(batch_size, entities, patches, self.width).permute(0, 2, 1, 3)
        context = context * exists[:, None, :, None]
        encoded = self.combine_representations(local, context, exists)
        restored = self.restore(encoded).reshape(batch_size, patches, entities, n.PATCH_POINTS, n.CHANNELS)
        restored = restored.permute(0, 1, 3, 2, 4).reshape(batch_size, patches * n.PATCH_POINTS, entities, n.CHANNELS)[:, padding:]
        predicted = self.predict(encoded[:, -1])
        ranked = torch.sigmoid(self.rank(encoded[:, -1])).squeeze(-1)
        vehicle = (kinds == n.VEHICLE) & exists
        system = (encoded[:, -1] * vehicle[..., None]).sum(dim=1) / vehicle.sum(dim=1).clamp(min=1)[:, None]
        return {"a": restored * exists[:, None, :, None], "b": predicted * exists[..., None],
                "c": ranked * ((kinds == n.CELL) & exists), "system": system, "encoded": encoded}


def new_model(variant, settings, device):
    """Same fresh initialization tensors in both variants; zero future residual."""
    device = torch.device(device)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    model = LocalContextModel(variant, settings["width"], settings["layers"], settings["heads"])
    nn.init.zeros_(model.predict.weight)
    nn.init.zeros_(model.predict.bias)
    return model.to(device)


def load_encoder_payload(payload, device="cpu"):
    """Strict pure-backbone loading; the original shared loader stays intact."""
    required = {"architecture", "width", "layers", "heads", "encoder_state", "encoder_digest"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Local encoder payload is incomplete")
    model = LocalContextModel(payload["architecture"], payload["width"], payload["layers"], payload["heads"])
    expected = st.encoder_state(model)
    state = payload["encoder_state"]
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("Pure local encoder contains missing, unexpected or task-head parameters")
    for name, tensor in state.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape
                or tensor.dtype != expected[name].dtype or not bool(torch.isfinite(tensor).all())):
            raise ValueError("Pure local encoder has invalid shape, dtype or tensor values: " + name)
    incompatible = model.load_state_dict(state, strict=False)
    head_names = {name for name in model.state_dict() if name.startswith(st.HEAD_PREFIXES)}
    if set(incompatible.missing_keys) != head_names or incompatible.unexpected_keys:
        raise ValueError("Pure local encoder state is not the full backbone")
    if st.encoder_digest(model) != payload["encoder_digest"]:
        raise ValueError("Pure local encoder payload digest mismatch")
    return model.to(device).requires_grad_(False).eval()


def make_api(module, overrides):
    """Clone module-defined functions into an isolated globals namespace.

    Imported objects are shared unless explicitly overridden. Rebinding module
    globals and recursive calls stay inside the clone; no original module,
    function globals, class method or process-wide alias is monkeypatched.
    """
    namespace = dict(vars(module))
    for name, original in vars(module).items():
        if isinstance(original, types.FunctionType) and original.__globals__ is vars(module) and name not in overrides:
            cloned = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
            cloned.__kwdefaults__ = original.__kwdefaults__
            cloned.__annotations__ = dict(original.__annotations__)
            cloned.__dict__.update(original.__dict__)
            cloned.__doc__, cloned.__qualname__, cloned.__module__ = original.__doc__, original.__qualname__, original.__module__
            namespace[name] = cloned
    namespace.update(overrides)
    return types.SimpleNamespace(**namespace)
