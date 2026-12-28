#!/usr/bin/env python3
"""Typed encoder."""


import sys
sys.dont_write_bytecode = True
import copy
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
import neural_pipeline as n
from neural_pipeline import INPUT_KEYS, CHANNELS, FLAGS, PATCH_POINTS, CELL, PROBE, PACK, MOTOR, VEHICLE
import shared_tasks as original_tasks
import pretrain_encoder as original_pretrain
import ridge_encoder as original_wrapper
import local_encoder as isolate

VERSION = "CORAL-typed-spatial"


class TypedSpatial(nn.Module):
    def __init__(self, original, width, heads):
        super().__init__()
        self.width, self.heads = width, heads
        self.norm1 = copy.deepcopy(original.norm1)
        self.norm2 = copy.deepcopy(original.norm2)
        self.ff = copy.deepcopy(original.ff)

        # Each type starts at the same function, then receives its own gradients.
        self.q = nn.ModuleList([nn.Linear(width, width) for _ in range(5)])
        self.k = nn.ModuleList([nn.Linear(width, width) for _ in range(5)])
        self.v = nn.ModuleList([nn.Linear(width, width) for _ in range(5)])
        self.out = nn.ModuleList([copy.deepcopy(original.attention.out_proj) for _ in range(5)])
        with torch.no_grad():
            for j, modules in enumerate((self.q, self.k, self.v)):
                for linear in modules:
                    linear.weight.copy_(original.attention.in_proj_weight[j*width:(j+1)*width])
                    linear.bias.copy_(original.attention.in_proj_bias[j*width:(j+1)*width])

    def project(self, x, types, modules):
        result = torch.zeros_like(x)
        for kind, linear in enumerate(modules):
            mask = types == kind
            result[mask] = linear(x[mask])
        return result

    def forward(self, x, types, mask, padding):
        batch, entities, width = x.shape
        normalized = self.norm1(x)
        q, k, v = [self.project(normalized, types, modules).reshape(batch, entities, self.heads, width//self.heads).transpose(1, 2)
                   for modules in (self.q, self.k, self.v)]
        allowed = ~mask.reshape(batch, self.heads, entities, entities)
        allowed = allowed & ~padding[:, None, None, :]
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.)
        value = value.transpose(1, 2).reshape(batch, entities, width)
        x = x + self.project(value, types, self.out)
        x = x + self.ff(self.norm2(x))
        return x.masked_fill(padding[..., None], 0)


class TypedCoralModel(n.CoralModel):
    def __init__(self, architecture="hierarchical", width=64, layers=2, heads=4):
        super().__init__(architecture, width, layers, heads)
        self.spatial = TypedSpatial(self.spatial, width, heads)

    def forward(self, batch):
        if set(batch) != INPUT_KEYS: raise ValueError("network requires allowed inputs only")
        x, exists, types = batch["x"], batch["entity_exists"], batch["entity_type"]
        b, t, ne, _ = x.shape
        if torch.any((types[exists] < 0) | (types[exists] >= 5)) or not torch.all(exists.any(dim=1)):
            raise ValueError("invalid component type or presence")
        x = torch.where(exists[:, None, :, None] & batch["time_exists"][:, :, None, None], x, 0.)
        channels = x.reshape(b, t, ne, CHANNELS, FLAGS)
        visible = channels[..., 1].bool() & channels[..., 7].bool()
        pieces = list(channels.unbind(dim=-1))
        pieces[0] = torch.where(visible, pieces[0], 0.)
        pieces[4] = torch.where(visible, pieces[4], 0.)
        x = torch.stack(pieces, dim=-1).reshape(b, t, ne, CHANNELS*FLAGS)
        point = self.point(x)+self.time(batch["elapsed_seconds"][:, :, None]/300.)[:, :, None]
        cat_visible = batch["category_flags"][..., 0].bool()
        codes = torch.where(cat_visible, batch["category_codes"], 0)
        flags = torch.where(cat_visible[..., None], batch["category_flags"], 0.)
        category = sum(embedding(codes[:, :, j]) for j, embedding in enumerate(self.category))
        category = category+self.category_flags(flags.reshape(b, t, 12))
        point = point+category[:, :, None]*(types == VEHICLE)[:, None, :, None]
        point = point*batch["time_exists"][:, :, None, None]*exists[:, None, :, None]
        pad = (-t) % PATCH_POINTS
        point = F.pad(point, (0, 0, 0, 0, pad, 0))
        patches = (t+pad)//PATCH_POINTS
        point = point.reshape(b, patches, PATCH_POINTS, ne, self.width).permute(0, 1, 3, 2, 4)
        encoded = self.patch(point.reshape(b, patches, ne, PATCH_POINTS*self.width))
        encoded = encoded+self.type_embedding(types.clamp(min=0))[:, None]
        encoded = encoded*exists[:, None, :, None]
        spatial = encoded.reshape(b*patches, ne, self.width)
        expanded_types = types[:, None].expand(b, patches, ne).reshape(b*patches, ne)
        present = exists[:, None].expand(b, patches, ne).reshape(b*patches, ne)
        allowed = torch.ones((b*patches, ne, ne), device=x.device, dtype=torch.bool)
        if self.architecture == "hierarchical":
            allowed[:] = False

            pairs = ((CELL, PACK), (PROBE, PACK), (PACK, CELL), (PACK, PROBE),
                     (PACK, MOTOR), (PACK, VEHICLE), (MOTOR, PACK), (MOTOR, VEHICLE),
                     (VEHICLE, PACK), (VEHICLE, MOTOR))
            for source, target in pairs:
                allowed |= (expanded_types == source)[:, :, None] & (expanded_types == target)[:, None, :]
            allowed |= torch.eye(ne, device=x.device, dtype=torch.bool)[None]

        allowed |= (~present)[:, :, None] & present[:, None, :]
        mask = (~allowed).repeat_interleave(self.heads, dim=0)
        for _ in range(2): spatial = self.spatial(spatial, expanded_types, mask=mask, padding=~present)

        temporal = spatial.reshape(b, patches, ne, self.width).permute(0, 2, 1, 3).reshape(b*ne, patches, self.width)
        causal = torch.ones(patches, patches, dtype=torch.bool, device=x.device).triu(1)
        for block in self.temporal: temporal = block(temporal, mask=causal)
        encoded = self.output_norm(temporal).reshape(b, ne, patches, self.width).permute(0, 2, 1, 3)
        encoded = encoded*exists[:, None, :, None]
        a = self.restore(encoded).reshape(b, patches, ne, PATCH_POINTS, CHANNELS).permute(0, 1, 3, 2, 4)
        a = a.reshape(b, patches*PATCH_POINTS, ne, CHANNELS)[:, pad:]
        y = self.predict(encoded[:, -1])
        c = torch.sigmoid(self.rank(encoded[:, -1])).squeeze(-1)
        vehicle = (types == VEHICLE) & exists
        system = (encoded[:, -1]*vehicle[..., None]).sum(dim=1)/vehicle.sum(dim=1).clamp(min=1)[:, None]
        return {"a": a*exists[:, None, :, None], "b": y*exists[..., None],
                "c": c*((types == CELL) & exists), "system": system, "encoded": encoded}


def task_api():
    neural = SimpleNamespace(**dict(vars(n), CoralModel=TypedCoralModel))
    return isolate.make_api(original_tasks, dict(n=neural, VERSION=VERSION))


def load_encoder_payload(payload, device="cpu"):
    if payload.get("version") != VERSION:
        raise ValueError("Expected a typed-spatial encoder export")
    return task_api().load_encoder_payload(payload, device)


def pretrain_api():
    shared = task_api()
    shared.load_encoder_payload = load_encoder_payload
    neural = SimpleNamespace(**dict(vars(n), CoralModel=TypedCoralModel))
    return isolate.make_api(original_pretrain, dict(n=neural, st=shared, VERSION=VERSION))


def wrapper_api():
    shared = SimpleNamespace(**dict(vars(original_tasks), load_encoder_payload=load_encoder_payload))
    return isolate.make_api(original_wrapper, dict(st=shared))


def initial_payload(root, report, architecture):
    """Authenticate the true zero-update checkpoint of this new architecture."""
    control = __import__('random_frozen_control')
    neural = SimpleNamespace(**dict(vars(n), CoralModel=TypedCoralModel))
    api = isolate.make_api(control, dict(n=neural, st=task_api(), VERSION=VERSION))
    return api.initial_payload(root, report, architecture)
