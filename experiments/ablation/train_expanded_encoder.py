#!/usr/bin/env python3
"""Train expanded encoder."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import sampling_keys as sampling
import io
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import complete_bc as bc
import refine_shared_encoder as frozen_encoder

m, f, b, r, rt, st, n = bc.m, bc.f, bc.b, bc.r, bc.rt, bc.st, bc.n
train, transfer, control, enc, require = bc.train, bc.transfer, bc.control, bc.enc, bc.require
VERSION = 'capacity_control'
PARENT_ENCODER_VERSION = 'frozen_encoder'
DEPTH = 2
SCALES_SECONDS = (60., 120., 300.)
IMPLEMENTATION_REVISION = 'expanded'
PREFIX, STATUS = 'expanded_encoder_forecast', 'complete_expanded_encoder_forecast'
TASKS = ('A', 'B', 'C')
EVALUATION_TASKS = ('B',)


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def heads_state(bundle):
    return {name: {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            for name, head in (('A', bundle['A'].head), ('A_linear', bundle['A'].baseline.head),
                               ('B', bundle['B'].head), ('C', bundle['C'].head))}


def heads_digest(bundle):
    return b.canonical_hash({name: tensor_digest(state) for name, state in heads_state(bundle).items()})


class DynamicResidual(nn.Module):
    """Task-independent, permutation-equivariant context at each causal patch.

    Local latent, causal prefix mean/change, within-type deviation, and typed
    Pack/Motor/Vehicle means share one MLP. Legal raw patch summaries retain
    short-term changes that the old representation may have compressed away.
    """
    def __init__(self, width, hidden=256):
        super().__init__()
        self.width, self.hidden = width, hidden
        self.temporal = nn.ModuleList([n.AttentionBlock(width, 4) for _ in range(DEPTH)])
        feature_width = 7*width + 3*n.CHANNELS*n.FLAGS + 5 + 6*width
        self.network = nn.Sequential(nn.Linear(feature_width, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, width, bias=False))
        nn.init.zeros_(self.network[-1].weight)

    def forward(self, z, inputs):
        require(set(inputs) == n.INPUT_KEYS, 'Adapter accepts permitted inputs only')
        B, P, E, W = z.shape
        types, exists = inputs['entity_type'], inputs['entity_exists']
        means = []
        relative = torch.zeros_like(z)
        for kind in range(5):
            mask = (types == kind) & exists
            mean = (z*mask[:, None, :, None]).sum(2)/mask.sum(1).clamp(min=1)[:, None, None]
            means.append(mean[:, :, None].expand_as(z))
            relative = relative + (z-means[-1])*mask[:, None, :, None]
        prefix = z.cumsum(1)/torch.arange(1, P+1, device=z.device, dtype=z.dtype)[None, :, None, None]
        previous = torch.cat((z[:, :1], z[:, :-1]), 1)
        clean = m.SystemReadout.permitted_channels(inputs).flatten(-2)
        T = clean.shape[1]; pad = (-T) % n.PATCH_POINTS
        raw = F.pad(clean, (0, 0, 0, 0, pad, 0)).reshape(B, P, n.PATCH_POINTS, E, -1)
        valid = F.pad(inputs['time_exists'], (pad, 0)).reshape(B, P, n.PATCH_POINTS)
        mean = (raw*valid[..., None, None]).sum(2)/valid.sum(2).clamp(min=1)[..., None, None]
        last = raw[:, :, -1]
        raw_features = torch.asinh(torch.cat((mean, last, last-mean), -1))
        semantic = F.one_hot(types.clamp(min=0), 5).to(z.dtype)[:, None].expand(-1, P, -1, -1)
        features = torch.cat((z, prefix, z-previous, relative, means[n.PACK], means[n.MOTOR],
                              means[n.VEHICLE], raw_features, semantic), -1)

        # encoder path is unchanged, and final zero projection preserves step 0.
        h = z.permute(0, 2, 1, 3).reshape(B*E, P, W)
        causal = torch.ones(P, P, device=z.device, dtype=torch.bool).triu(1)
        for block in self.temporal: h = block(h, mask=causal)
        h = h.reshape(B, E, P, W).permute(0, 2, 1, 3)*exists[:, None, :, None]
        times = F.pad(inputs['elapsed_seconds'], (pad, 0)).reshape(B, P, n.PATCH_POINTS)[:, :, -1]
        differences = times[:, :, None]-times[:, None, :]
        causal_pairs = torch.ones(P, P, device=z.device, dtype=torch.bool).tril()[None]
        scales = []
        for seconds in SCALES_SECONDS:
            allowed = (differences >= 0) & (differences < seconds) & causal_pairs
            weights = allowed.to(h.dtype)/allowed.sum(-1).clamp(min=1)[..., None]
            average = torch.einsum('bpq,bqew->bpew', weights, h)
            scales.extend((average, h-average))
        features = torch.cat((features, *scales), -1)
        return self.network(features)*exists[:, None, :, None]


class AdaptedNeural(nn.Module):
    def __init__(self, backbone, hidden=256):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.width = backbone.width
        self.adapter = DynamicResidual(self.width, hidden).to(next(backbone.parameters()).device)

    def forward(self, inputs):
        with torch.no_grad():
            original = self.backbone(inputs)
        z = original['encoded']
        return dict(original, encoded=z+self.adapter(z, inputs), original_encoded=z)


def attach_adapter(bundle, hidden):
    encoder = bundle['A'].encoder
    require(all(model.encoder is encoder for model in bundle.values()), 'Different ABC encoder objects')
    require(bundle['A'].baseline.encoder is encoder, 'A baseline encoder differs')
    for model in bundle.values(): model.requires_grad_(False).eval()
    require(isinstance(encoder.neural, frozen_encoder.AdaptedNeural), 'Expected trained frozen_encoder parent neural module')
    encoder.neural = AdaptedNeural(encoder.neural, hidden)
    return encoder.neural


def differentiable_A(model, inputs, latent):
    """Exact SystemResidual A math with frozen weights and live d/dlatent."""
    ids, exists = enc.field_ids(inputs), inputs['entity_exists']
    B, T, E, _ = inputs['x'].shape
    raw = inputs['x'].reshape(B, T, E, n.CHANNELS, n.FLAGS)
    queries = (raw[..., 5].bool() & exists[:, None, :, None]).any(dim=(-1, -2))
    pad = (-T) % n.PATCH_POINTS
    head = model.baseline.head
    projected = head.neural(latent).reshape(B, -1, E, n.PATCH_POINTS, n.CHANNELS)
    projected = projected.permute(0, 1, 3, 2, 4).reshape(B, -1, E, n.CHANNELS)[:, pad:]
    original = torch.zeros(B, T, E, n.CHANNELS, device=latent.device, dtype=torch.float64)
    for query in torch.where(queries.any(0))[0].tolist():
        phi, mean = model.encoder.statistical_state(inputs, query)
        prediction = head.prior.predict(phi, mean, ids) + head.statistical_correction(phi, ids).double()
        prediction = prediction + projected[:, query].double()
        original[:, query] = torch.where(queries[:, query, None, None] & exists[..., None], prediction, 0.)
    output = original.clone()
    clean = model.permitted_channels(inputs)
    B, T, E = clean.shape[:3]
    exists, types = inputs['entity_exists'], inputs['entity_type']
    pack, vehicle = (types == n.PACK) & exists, (types == n.VEHICLE) & exists
    pack_history = model.single_context(clean[:, :, :, :2], pack, 2).flatten(-2)
    speed_history = model.single_context(clean[:, :, :, 0], vehicle, 2)
    context_history = torch.cat((pack_history, speed_history), -1)
    ids = enc.field_ids(inputs)
    queries = (clean[..., 5].bool() & exists[:, None, :, None]).any(dim=(-1, -2))
    pad = (-T) % n.PATCH_POINTS
    for query in torch.where(queries.any(0))[0].tolist():
        z = latent[:, (query + pad) // n.PATCH_POINTS]
        zp = model.single_context(z, pack, 1); zv = model.single_context(z, vehicle, 1)
        phi, _ = model.encoder.statistical_state(inputs, query)
        stats = torch.asinh(model.baseline.head.prior.normalize(phi, ids).float())
        for field in m.FIELDS:
            channel = 0 if field == 'motor_speed' else 1
            kind = n.PACK if field == 'pack_current' else n.MOTOR
            active = (types == kind) & exists & queries[:, query, None]
            batch_index, entity_index = torch.where(active)
            if not len(batch_index):
                continue
            own = clean[batch_index, :query+1, entity_index, :2].flatten(-2)
            times = (inputs['elapsed_seconds'][batch_index, :query+1] - inputs['elapsed_seconds'][batch_index, query:query+1]) / 300.
            history = torch.cat((own, context_history[batch_index, :query+1], times[..., None]), -1)
            state = torch.cat((z[batch_index, entity_index], zp[batch_index], zv[batch_index]), -1)
            phase = torch.nn.functional.one_hot(torch.tensor((query + pad) % n.PATCH_POINTS,
                device=z.device), n.PATCH_POINTS).to(z.dtype).expand(len(batch_index), -1)
            correction = model.head[field](history, inputs['time_exists'][batch_index, :query+1], state,
                stats[batch_index, entity_index, channel], original[batch_index, query, entity_index, channel].float(), phase)
            output[batch_index, query, entity_index, channel] = original[batch_index, query, entity_index, channel] + correction.double()
    # This assignment path never touches any other field, including cell.
    return {'a': output}

def differentiable_output(model, task, inputs, history, z):
    """Exact existing B/C head math, allowing derivatives w.r.t. encoded state.

    Original inference heads intentionally use no_grad around encoder features.
    This training path changes only autograd; head tensors/outputs are unchanged.
    """
    if task == 'A': return differentiable_A(model, inputs, z)
    ids, exists = enc.field_ids(inputs), inputs['entity_exists']
    phi, _ = model.encoder.statistical_state(inputs)
    if task == 'B':
        features = torch.cat((torch.tanh(bc.contextual_state(z[:, -1], inputs))[:, :, None].expand(-1, -1, n.CHANNELS, -1),
                              torch.asinh(model.head.prior.normalize(phi, ids).float())), -1)
        correction = model.head.statistical_correction(phi, ids)+model.head.neural(z[:, -1])
        correction = correction+(features*model.head.context_weight[ids.clamp(min=0)]).sum(-1)
        return {'b': torch.where(exists[..., None], history.detach()+correction, 0.)}
    require(task == 'C', 'Differentiable readout is B/C only')
    phi = torch.asinh(model.head.prior.normalize(phi, ids).float()[..., :2, :].flatten(-2))
    prior, available = bc.bounded.c.history_prior(inputs)
    features = torch.cat((phi, torch.tanh(bc.contextual_state(z[:, -1], inputs)), available.float()[..., None]), -1)
    cells = (inputs['entity_type'] == n.CELL) & exists
    score = torch.where(cells, prior+model.head.correction(features, cells), 0.)
    return {'c': score, 'c_probability': torch.sigmoid(score+model.head.offset.double()).float()*cells,
            'prior_available': available}


def field_mae(prediction, targets):
    terms, count = [], 0
    for index, mask in enumerate(targets['b_mask']):
        ids = targets['field_index'][index]
        fields = [(prediction[index][mask & (ids == field)]-targets['b'][index][mask & (ids == field)]).abs().mean()
                  for field in torch.unique(ids[mask])]
        if fields: terms.append(torch.stack(fields).mean())
        count += int(mask.sum())
    require(terms and count > 0, 'No legal B source supervision')
    return torch.stack(terms).mean(), count


def latent_distance(state, inputs):
    delta = (state['encoded']-state['original_encoded']).square().mean(-1)
    mask = inputs['entity_exists'][:, None].expand_as(delta)
    return delta[mask].mean()


class SourceSchedule:
    """Equal vehicle exposure; shuffled per-car window cycles, seed-bound.

    Per-car cycles are not whole-dataset epochs. No replacement within each
    car's window cycle. Report actual unique task/window coverage separately.
    """
    def __init__(self, dataset, roles, seed):
        self.dataset, self.seed, self.cache = dataset, seed, {}
        require(all(roles.get(v) == 'source' for pool in dataset.pools.values() for v in pool), 'Non-source training pool')

    def permutation(self, key, size):
        # Bound cache memory: usually one current order per task/car is needed.
        if key not in self.cache:
            if len(self.cache) > 4096: self.cache.clear()
            salt = int(hashlib.sha256(json.dumps([self.seed, key]).encode()).hexdigest()[:16], 16)
            self.cache[key] = np.random.default_rng(salt).permutation(size)
        return self.cache[key]

    def indices(self, task, ordinal, batch_size):
        cars = sorted(self.dataset.pools[task]); require(cars, 'Empty source task pool')
        sweep, slot = divmod(ordinal, len(cars))
        car = cars[int(self.permutation(('cars', task, sweep), len(cars))[slot])]
        choices = self.dataset.pools[task][car]
        indices = []
        for offset in range(batch_size):
            cycle, position = divmod(sweep*batch_size+offset, len(choices))
            order = self.permutation(('windows', task, car, cycle), len(choices))
            indices.append(choices[int(order[position])])
        return indices

    def sample(self, task, ordinal, batch_size):
        return [self.dataset.example(index, task) for index in self.indices(task, ordinal, batch_size)]


class Progress:
    def __init__(self, steps, cars):
        self.limits = {phase+'/'+task: cars for phase in ('parent', 'candidate') for task in EVALUATION_TASKS}
        self.limits.update(train=steps, commit=1)
        self.limits['diagnostic/B'] = cars
        self.done = dict.fromkeys(self.limits, 0)
        self.stream, self.pending, self.active = sys.stdout, '', ''

    def update(self, phase, count, detail=''):
        require(0 <= count <= self.limits[phase], 'Progress outside plan')
        self.done[phase] = max(self.done[phase], count)
        fraction = sum(self.done.values())/sum(self.limits.values())
        percent = 100. if fraction == 1 else min(99.99, 100*fraction)
        self.stream.write(f'GLOBAL {percent:6.2f}% | {phase} {100*count/self.limits[phase]:6.2f}% {count}/{self.limits[phase]} {detail}\n')
        self.stream.flush()

    def write(self, text):
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            match = re.search(r' final validation (\d+)/(\d+) ', line)
            if match:
                require(int(match[2]) == self.limits[self.active], 'Validation population changed')
                self.update(self.active, int(match[1]))
            elif line: self.stream.write(line+'\n'); self.stream.flush()
        return len(text)

    def flush(self): self.stream.flush()


def verify_fixed(bundle, neural, head_sha, backbone_sha):
    require(heads_digest(bundle) == head_sha, 'Frozen task heads changed')
    require(tensor_digest(neural.backbone.state_dict()) == backbone_sha, 'Frozen base encoder changed')
    require(all(p.grad is None for p in neural.backbone.parameters()), 'Base encoder received gradients')
    require(all(p.grad is None for model in bundle.values() for p in model.head.parameters()), 'Frozen task head received gradients')


def field_error(prediction, target, targets, task):
    terms = []
    for index, mask in enumerate(targets[task+'_mask']):
        ids = targets['field_index'][index]
        if task == 'a': ids = ids[None].expand_as(mask)
        fields = [(prediction[index][mask & (ids == field)]-target[index][mask & (ids == field)]).abs().mean()
                  for field in torch.unique(ids[mask])]
        if fields: terms.append(torch.stack(fields).mean())
    require(terms, 'No real fields for source loss')
    return torch.stack(terms).mean()


def source_plan(dataset, ctx, count, seed):
    """Fixed hashes, labels/errors not read. Purge all tasks' overlapping spans.

    Parent pretraining/heads may have seen these source windows. Isolation is
    only for this adaptation; it is not a new independent validation dataset.
    """
    records = dataset.records
    indices = set(i for pool in dataset.pools.values() for ids in pool.values() for i in ids)
    by_car = defaultdict(list)
    for i in sorted(indices):
        record = records[i]; window = record['window']; car = window['vehicle_id']
        require(ctx.roles.get(car) == 'source', 'Non-source monitoring candidate')
        start = min(int(window['span_start_ns']), int(window['input_start_ns']))
        end = max(int(window['span_end_ns']), int(window['label_end_ns']), int(window['input_end_ns'])+300_000_000_000)
        end += int(ctx.settings['future_tolerance_seconds']*1e9)
        by_car[car].append((i, start, end))
    bounds = {i:(car,start,end) for car, rs in by_car.items() for i,start,end in rs}
    def order(i): return hashlib.sha256((sampling.MONITOR+records[i]['window']['window_id']).encode()).hexdigest()
    # Round-robin cars prevents the monitor being filled by a single car.
    queues = [sorted((i for i,_,_ in by_car[car]), key=order) for car in sorted(by_car, key=lambda c:hashlib.sha256(c.encode()).hexdigest())]
    ordered = [q[j] for j in range(max(map(len,queues))) for q in queues if j < len(q)]
    chosen, excluded = {t:[] for t in TASKS}, set()
    for i in ordered:
        eligible = [t for t in TASKS if len(chosen[t]) < count and t in records[i]['tasks']]
        if not eligible or i in excluded: continue
        car,start,end = bounds[i]
        overlap = {j for j,s,e in by_car[car] if s <= end and e >= start}
        proposed = excluded | overlap
        if not all(any(j not in proposed for ids in dataset.pools[t].values() for j in ids) for t in TASKS): continue
        for t in eligible: chosen[t].append(i)
        excluded = proposed
        if all(len(chosen[t]) == count for t in TASKS): break
    require(all(len(chosen[t]) == count for t in TASKS), 'Insufficient disjoint source windows for requested monitor; use a smaller --monitor-windows in a NEW output directory')
    pools = {t:{car:[i for i in ids if i not in excluded] for car,ids in dataset.pools[t].items()
                if any(i not in excluded for i in ids)} for t in TASKS}
    training = SimpleNamespace(pools=pools, records=records, example=dataset.example)
    sampler = SourceSchedule(training, ctx.roles, seed)
    probes = {}
    for task in TASKS:
        probes[task] = []
        available = sum(len(ids) for ids in pools[task].values())
        wanted = min(count, available)
        limit = len(pools[task])*max(map(len,pools[task].values()))
        for ordinal in range(limit):
            for i in sampler.indices(task, ordinal, ctx.train_settings['batch_size']):
                if i not in probes[task]: probes[task].append(i)
                if len(probes[task]) == wanted: break
            if len(probes[task]) == wanted: break
        require(len(probes[task]) == wanted, 'Unable to register fixed training probes')
    def describe(i):
        car,start,end = bounds[i]
        return dict(index=i, vehicle_id=car, window_id=records[i]['window']['window_id'],
                    protected_start_ns=start, protected_end_ns=end, cache_sha256=records[i]['cache_sha256'])
    plan = dict(version=VERSION, selection='fixed_hash_round_robin_without_labels_or_errors',
                isolation='all_tasks_input_and_future_spans_purged_from_this_adaptation_only',
                parent_may_have_seen_monitor=True, monitor={t:[describe(i) for i in chosen[t]] for t in TASKS},
                training_probe={t:[describe(i) for i in probes[t]] for t in TASKS},
                excluded_indices=sorted(excluded), train_pool={t:{car:len(ids) for car,ids in pools[t].items()} for t in TASKS})
    return training, plan


def history_diagnostics(inputs):
    # Actual legal input state; carried values do not inflate volatility counts.
    raw = inputs['x'].reshape(*inputs['x'].shape[:3], n.CHANNELS, n.FLAGS)
    vis = raw[...,1].bool() & raw[...,7].bool() & inputs['entity_exists'][:,None,:,None] & inputs['time_exists'][:,:,None,None]
    observed = vis & (raw[...,2].bool() | raw[...,8].bool())
    value = torch.where(vis, raw[...,0], 0.)
    count = observed.sum(1)
    mean = (value*observed).sum(1)/count.clamp(min=1)
    spread = (((value-mean[:,None]).square()*observed).sum(1)/count.clamp(min=1)).sqrt()
    order = torch.arange(value.shape[1],device=value.device)[None,:,None,None]
    last_index = torch.where(vis,order,-1).amax(1)
    last = value.gather(1,last_index.clamp(min=0)[:,None]).squeeze(1)
    ages = torch.where(vis, raw[...,4]*300., 0.)
    age = ages.gather(1,last_index.clamp(min=0)[:,None]).squeeze(1)
    elapsed = inputs['elapsed_seconds'][:,:,None,None].expand_as(value)
    age = age-elapsed.gather(1,last_index.clamp(min=0)[:,None]).squeeze(1)
    coverage = vis.sum(1)/inputs['time_exists'].sum(1).clamp(min=1)[:,None,None]
    return dict(last=last, available=last_index>=0, volatility=spread, observed_count=count, age_seconds=age, coverage=coverage)


def add_B_diagnostics(counters, example, inputs, current, parent, history):
    """Single-window, per-field strata. Target-derived bins are audit-only."""
    desc = {k:v[0].detach().cpu() for k,v in history_diagnostics(inputs).items()}
    target, mask, ids = (example['targets'][k] for k in ('b','b_mask','field_index'))
    current, parent, history = (x.detach().cpu()[0,:target.shape[0]] for x in (current,parent,history))
    for field_id in torch.unique(ids[mask]):
        field = n.FIELDS[int(field_id)]; selected = mask & (ids==field_id)
        bins = [('all','all',selected)]
        for name, values, thresholds in (
            ('history_volatility',desc['volatility'],(.1,.5)),
            ('history_coverage',desc['coverage'],(.5,.9)),
            ('history_age_seconds',desc['age_seconds'],(30.,120.)),
            ('future_change_audit_only',(target-desc['last']).abs(),(.25,1.))):
            ready = selected & (desc['observed_count']>=2 if name=='history_volatility' else desc['available'])
            lo,hi = thresholds
            bins.extend((name,label,ready & test) for label,test in (
                (f'lt_{lo}',values<lo),(f'{lo}_to_{hi}',(values>=lo)&(values<hi)),(f'ge_{hi}',values>=hi)))
            bins.append((name,'unavailable',selected & ~ready))
        for dimension, width_group, choose in bins:
            if not bool(choose.any()): continue
            c = counters[(field,dimension,width_group)]
            c['windows'] += 1; c['elements'] += int(choose.sum())
            for name, prediction in (('candidate',current),('parent',parent),('history_mean',history)):
                error = prediction[choose]-target[choose]
                c[name+'_mae_sum'] += float(error.abs().mean());c[name+'_bias_sum'] += float(error.mean())
            c['needed_correction_sum'] += float((target-history)[choose].abs().mean())
            c['learned_correction_sum'] += float((current-history)[choose].abs().mean())
            ready = choose & desc['available']
            if bool(ready.any()):
                c['last_available_windows'] += 1
                c['last_available_mae_sum'] += float((target-desc['last'])[ready].abs().mean())


def diagnostic_rows(counters, vehicle, **extra):
    rows=[]
    for (field,dimension,width_group),c in sorted(counters.items()):
        row=dict(vehicle_id=vehicle,field=field,dimension=dimension,width_group=width_group,
                 windows=int(c['windows']),elements=int(c['elements']),**extra)
        for key,value in c.items():
            if key.endswith('_sum') and key!='last_available_mae_sum': row[key[:-4]]=value/c['windows']
        row['last_available_windows']=int(c['last_available_windows'])
        row['last_available_mae']=c['last_available_mae_sum']/c['last_available_windows'] if c['last_available_windows'] else None
        rows.append(row)
    return rows


@torch.no_grad()
def source_monitor(bundle, dataset, plan, step, out, config):
    folder=out/'monitor';folder.mkdir(exist_ok=True)
    path=folder/f'step_{step:06d}.json';anchor=path.with_suffix('.state.json')
    token=b.canonical_hash(dict(config=b.canonical_hash(config),plan=b.canonical_hash(plan),step=step,
                                adapter=tensor_digest(bundle['A'].encoder.neural.adapter.state_dict())))
    if anchor.exists():
        state=b.read_json(anchor)
        require(state['token']==token and state['sha256']==f.sha256(path),'Source monitor changed')
        return b.read_json(path)
    metrics,diagnostics=[],[]
    device=next(bundle['A'].parameters()).device
    for split in ('training_probe','monitor'):
        for task in TASKS:
            for record in plan[split][task]:
                example=dataset.example(record['index'],task)
                inputs,targets,history=st.collate([example])
                inputs,history=n.to_device(inputs,device),history.to(device)
                state=bundle[task].encoder.neural(inputs)
                output=differentiable_output(bundle[task],task,inputs,history,state['encoded'])
                teacher=differentiable_output(bundle[task],task,inputs,history,state['original_encoded'])
                if task in ('A','B'):
                    name=task.lower();pred=output[name].cpu()[0];old=teacher[name].cpu()[0]
                    mask=targets[name+'_mask'][0];ids=targets['field_index'][0]
                    if task=='A': ids=ids[None].expand_as(mask)
                    for field in torch.unique(ids[mask]):
                        selected=mask & (ids==field);truth=targets[name][0]
                        metrics.append(dict(step=step,split=split,task=task,field=n.FIELDS[int(field)],
                            vehicle_id=record['vehicle_id'],window_id=record['window_id'],metric='normalized_mae',
                            candidate=float((pred[selected]-truth[selected]).abs().mean()),
                            parent=float((old[selected]-truth[selected]).abs().mean()),
                            output_drift=float((pred[selected]-old[selected]).abs().mean())))
                    if task=='B':
                        counters=defaultdict(lambda:defaultdict(float))
                        add_B_diagnostics(counters,example,inputs,output['b'],teacher['b'],history)
                        diagnostics.extend(diagnostic_rows(counters,record['vehicle_id'],step=step,split=split,window_id=record['window_id']))
                else:
                    # Original exact ranking labels/R/k, not a reconstruction from rounded targets.
                    source=dataset.records[record['index']];ep=f.open_episode(dataset.out/source['cache_file'])
                    ranking=f.ranking_target(ep,int(source['window']['input_end_ns']),300,dataset.scaler['fields']['cell']['resolution'],
                        dataset.settings['future_tolerance_seconds'],dataset.settings['min_future_fraction'],dataset.settings['min_cell_fraction'])
                    positions=example['layout']['cell']; labels=ranking['eligible_cells']
                    require(ranking['eligible'],'Invalid fixed C monitor')
                    current=b.tie_aware_ranking(output['c'].cpu().numpy()[0,positions],ranking['relevance'],labels,ranking['relevant_set'],ranking['k'])
                    old=b.tie_aware_ranking(teacher['c'].cpu().numpy()[0,positions],ranking['relevance'],labels,ranking['relevant_set'],ranking['k'])
                    for j,metric in enumerate(('ndcg','recall')):
                        metrics.append(dict(step=step,split=split,task=task,field='low_voltage_ranking',vehicle_id=record['vehicle_id'],
                            window_id=record['window_id'],metric=metric,candidate=current[j],parent=old[j],
                            output_drift=float((output['c']-teacher['c'])[targets['c_mask'].to(device)].abs().mean())))
    report=dict(token=token,step=step,metrics=metrics,B_diagnostics=diagnostics)
    f.atomic_json(path,report);f.atomic_json(anchor,dict(token=token,sha256=f.sha256(path)))
    return report


def monitor_tables(out,steps,every,final=True):
    reports=[]
    selected_steps = {0, *range(every,steps+1,every)}
    if final: selected_steps.add(steps)
    for step in sorted(selected_steps):
        path=out/'monitor'/f'step_{step:06d}.json';anchor=path.with_suffix('.state.json')
        report,state=b.read_json(path),b.read_json(anchor)
        require(report['step']==step and state['token']==report['token'] and state['sha256']==f.sha256(path),'Monitor snapshot changed')
        reports.append(report)
    rows=[row for report in reports for row in report['metrics']]
    train.atomic_csv(out/'monitor_windows.csv',rows)
    train.atomic_csv(out/'monitor_B_diagnostics.csv',[row for report in reports for row in report['B_diagnostics']])
    groups=defaultdict(list)
    for row in rows: groups[(row['step'],row['split'],row['task'],row['metric'],row['field'],row['vehicle_id'])].append(row)
    carfields=[]
    for key,values in groups.items():
        carfields.append(dict(zip(('step','split','task','metric','field','vehicle_id'),key),
            **{name:float(np.mean([r[name] for r in values])) for name in ('candidate','parent','output_drift')}))
    fieldgroups=defaultdict(list);cargroups=defaultdict(list)
    for row in carfields:
        fieldgroups[tuple(row[k] for k in ('step','split','task','metric','field'))].append(row)
        cargroups[tuple(row[k] for k in ('step','split','task','metric','vehicle_id'))].append(row)
    fieldrows=[]
    for key,values in fieldgroups.items():
        fieldrows.append(dict(zip(('step','split','task','metric','field'),key),vehicles=len(values),
            **{name:float(np.mean([r[name] for r in values])) for name in ('candidate','parent','output_drift')}))
    overall=defaultdict(list)
    for key,values in cargroups.items():
        overall[key[:4]].append({name:float(np.mean([r[name] for r in values])) for name in ('candidate','parent','output_drift')})
    trajectories=[]
    for key,values in sorted(overall.items()):
        trajectories.append(dict(zip(('step','split','task','metric'),key),vehicles=len(values),
            **{name:float(np.mean([r[name] for r in values])) for name in ('candidate','parent','output_drift')}))
    train.atomic_csv(out/'monitor_fields.csv',fieldrows);train.atomic_csv(out/'monitor_trajectory.csv',trajectories)
    return trajectories


def diagnose_development_B(bundle,ctx,connection,out,config,progress):
    """All original B candidate windows, per-car resumable descriptive audit."""
    folder=out/'B_diagnostics';folder.mkdir(exist_ok=True)
    token=b.canonical_hash(dict(config=b.canonical_hash(config),encoder=f.sha256(out/'shared_encoder.pt')))
    rows=[]
    for number,car in enumerate(sorted(v for v,role in ctx.roles.items() if role=='validation'),1):
        slug=hashlib.sha256(car.encode()).hexdigest();path=folder/(slug+'.json');anchor=folder/(slug+'.state.json')
        if anchor.exists():
            state=b.read_json(anchor);require(state['token']==token and state['sha256']==f.sha256(path),'B diagnostic checkpoint changed')
            record=b.read_json(path)
            for archive in record['archives']:ctx.archives.verify(archive)
        else:
            counters=defaultdict(lambda:defaultdict(float));archives={};windows=0
            if bc.base.d.task_fields(car,'B',ctx.qualified):
                for row,episode in bc.base.d.window_rows(connection,car):
                    if not bc.base.d.candidate(row,'B'):continue
                    ep,local=ctx.archives.bounded(row,episode)
                    example=n.make_example(ep,local,ctx.scaler,ctx.settings,'B',ctx.qualified.get(car,{}))
                    history,_=bc.hybrid.br.protocol_base(ep,local,ctx.scaler)
                    inputs=n.collate_examples([example])[0];inputs=n.to_device(inputs,ctx.device)
                    history=torch.from_numpy(history)[None].to(ctx.device)
                    with torch.no_grad():
                        state=bundle['B'].encoder.neural(inputs)
                        current=differentiable_output(bundle['B'],'B',inputs,history,state['encoded'])['b']
                        parent=differentiable_output(bundle['B'],'B',inputs,history,state['original_encoded'])['b']
                    add_B_diagnostics(counters,example,inputs,current,parent,history)
                    windows+=1;archives[episode['file']]=episode
            record=dict(vehicle_id=car,windows=windows,archives=list(archives.values()),rows=diagnostic_rows(counters,car,
                scope='all_real_candidate_windows_diagnostic_not_primary_score'))
            f.atomic_json(path,record);f.atomic_json(anchor,dict(token=token,sha256=f.sha256(path)))
        rows.extend(record['rows']);progress.update('diagnostic/B',number,f'{car}; descriptive strata only')
    require(rows,'Empty B diagnostic population')
    train.atomic_csv(out/'B_diagnostics_per_vehicle.csv',rows)
    groups=defaultdict(list)
    for row in rows:groups[(row['field'],row['dimension'],row['width_group'])].append(row)
    summary=[]
    for key,values in sorted(groups.items()):
        summary.append(dict(zip(('field','dimension','width_group'),key),vehicles=len(values),windows=sum(x['windows'] for x in values),
            **{metric:float(np.mean([r[metric] for r in values])) for metric in ('candidate_mae','parent_mae','history_mean_mae',
                'candidate_bias','needed_correction','learned_correction')}))
    train.atomic_csv(out/'B_diagnostics_summary.csv',summary)
    train.atomic_csv(out/'B_source_scales.csv',[dict(field=field,**{k:ctx.scaler['fields'][field].get(k) for k in ('center','scale','iqr','resolution','resolution_status','count','constant','numeric_floor','available')})
                                               for field in sorted({row['field'] for row in rows})])


def refresh_training_reports(out, completed, options, logs):
    """Rebuild derived tables from committed history only, including on resume."""
    monitor_tables(out, completed, options['monitor_every'], final=completed == options['steps'])
    gradients = [dict(step=row['step'], **row['objective_gradient_diagnostics'])
                 for row in logs if row['objective_gradient_diagnostics']]
    path = out/'objective_gradient_diagnostics.csv'
    if gradients:
        train.atomic_csv(path, gradients)
    else:
        # A step-zero resume must clear any stale, uncommitted derived rows.
        temporary = path.with_name(path.name+'.tmp')
        f.write_csv(temporary, [], ['step', 'B_norm', 'C_norm', 'A_norm', 'B_A_cosine', 'B_C_cosine'])
        temporary.replace(path)


def train_adapter(bundle, dataset, ctx, out, config, progress):
    settings, options = config['settings'], config['refinement']
    digest = b.canonical_hash(config)
    neural = bundle['A'].encoder.neural
    folder = out/'adaptation'; folder.mkdir(exist_ok=True)
    head_sha, base_sha = heads_digest(bundle), tensor_digest(neural.backbone.state_dict())
    optimizer = torch.optim.AdamW(neural.adapter.parameters(), lr=options['learning_rate'], weight_decay=0.)
    training, plan = source_plan(dataset, ctx, options['monitor_windows'], options['seed'])
    plan_path = out/'source_monitor_plan.json'
    if plan_path.exists(): require(b.read_json(plan_path) == plan, 'Source monitor split changed')
    else: f.atomic_json(plan_path, plan)
    schedule = SourceSchedule(training, ctx.roles, options['seed'])
    logs, seen, completed = [], {task: set() for task in TASKS}, 0
    marker = folder/'state.json'
    if marker.exists():
        state = b.read_json(marker)
        require(state['config_sha256'] == digest and f.sha256(folder/state['checkpoint']) == state['sha256'], 'Adaptation checkpoint changed')
        saved = torch.load(folder/state['checkpoint'], map_location=ctx.device, weights_only=True)
        require(saved['config_sha256'] == digest and saved['head_digest'] == head_sha and saved['base_digest'] == base_sha, 'Checkpoint lineage changed')
        completed = saved['completed_steps']
        require(completed == state['completed_steps'] and 0 <= completed <= options['steps'], 'Invalid checkpoint step')
        neural.adapter.load_state_dict(saved['adapter'], strict=True); optimizer.load_state_dict(saved['optimizer'])
        rt.check_files(out, saved['monitor_files'])
        logs = saved['logs']; seen = {task: {tuple(x) for x in saved['seen'][task]} for task in TASKS}
        torch.set_rng_state(saved['rng_cpu'].cpu())
        if ctx.device.type == 'cuda': torch.cuda.set_rng_state_all([x.cpu() for x in saved['rng_cuda']])
        require(len(logs) == completed, 'Training log/checkpoint mismatch')
        if logs: train.atomic_csv(folder/'training_log.csv', logs)
        refresh_training_reports(out, completed, options, logs)

    def commit(step):
        verify_fixed(bundle, neural, head_sha, base_sha)
        filename = f'encoder_update_{step:06d}.pt'
        m.fusion.p.atomic_torch(folder/filename, dict(config_sha256=digest, completed_steps=step,
            adapter=neural.adapter.state_dict(), optimizer=optimizer.state_dict(), logs=logs,
            seen={t: sorted(seen[t]) for t in TASKS}, head_digest=head_sha, base_digest=base_sha,
            monitor_files={p.relative_to(out).as_posix(): f.sha256(p) for p in (out/'monitor').glob('step_*.json')
                           if int(p.name.split('_')[1].split('.')[0]) <= step},
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if ctx.device.type == 'cuda' else []))
        state = dict(config_sha256=digest, completed_steps=step, checkpoint=filename, sha256=f.sha256(folder/filename))
        f.atomic_json(marker, state)
        if logs: train.atomic_csv(folder/'training_log.csv', logs)
        refresh_training_reports(out, step, options, logs)
        # Retain initial and latest only; a replaced checkpoint was committed above.
        for path in folder.glob('encoder_update_*.pt'):
            if path.name not in {filename, 'encoder_update_000000.pt'}: path.unlink()
        return state

    if not marker.exists():
        source_monitor(bundle, dataset, plan, 0, out, config)
        commit(0)
    progress.update('train', completed, 'verified source-only checkpoint')
    neural.adapter.train()
    last_progress = time.monotonic()
    for step in range(completed, options['steps']):
        optimizer.zero_grad(set_to_none=True)
        lr = train.learning_rate(step+1, options['steps'], options['learning_rate'], .05)
        for group in optimizer.param_groups: group['lr'] = lr
        losses = defaultdict(float); presentations = defaultdict(int); signatures = []
        record_gradients = step % options['monitor_every'] == 0
        gradient_parts = {}
        def gradient_vector():
            return torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
                              for p in neural.adapter.parameters()])
        for micro in range(settings['accumulation']):
            ordinal = step*settings['accumulation']+micro
            for task in ('B', 'C') + (('A',) if step % 2 == 0 else ()):
                # A has its own consecutive ordinal despite its lower frequency.
                draw = ordinal if task != 'A' else (step//2)*settings['accumulation']+micro
                examples = schedule.sample(task, draw, settings['batch_size'])
                for ex in examples:
                    key = (ex['audit']['vehicle_id'], ex['audit']['window_id'])
                    seen[task].add(key); signatures.append((task, *key)); presentations[task] += 1
                inputs, targets, history = st.collate(examples)
                inputs, targets, history = n.to_device(inputs, ctx.device), n.to_device(targets, ctx.device), history.to(ctx.device)
                state = neural(inputs); anchor = latent_distance(state, inputs)
                if task == 'B':
                    prediction = differentiable_output(bundle[task], task, inputs, history, state['encoded'])
                    objective, _ = field_mae(prediction['b'], targets)
                    loss = objective + .001*anchor
                elif task == 'C':
                    prediction = differentiable_output(bundle[task], task, inputs, history, state['encoded'])
                    with torch.no_grad(): teacher = differentiable_output(bundle[task], task, inputs, history, state['original_encoded'])
                    objective, count = bc.ranking.supervised_loss(prediction, targets)
                    require(objective is not None and count > 0, 'No legal C source supervision')
                    cells = (inputs['entity_type'] == n.CELL) & inputs['entity_exists']
                    scale = max(float(bundle[task].head.pair_budget), 1e-8)
                    preservation = ((prediction['c'][cells]-teacher['c'][cells])/scale).square().mean()
                    loss = objective + .1*preservation + .001*anchor
                    losses['C_teacher'] += float(preservation.detach())/settings['accumulation']
                else:
                    prediction = differentiable_A(bundle['A'], inputs, state['encoded'])['a']
                    with torch.no_grad(): teacher = differentiable_A(bundle['A'], inputs, state['original_encoded'])['a']
                    drift = field_error(prediction, teacher, targets, 'a')
                    objective = field_error(prediction, targets['a'], targets, 'a')
                    loss = drift + .25*objective + .001*anchor
                    losses['A_drift'] += float(drift.detach())/settings['accumulation']
                require(bool(torch.isfinite(loss)), 'Nonfinite encoder objective')
                before = gradient_vector().clone() if record_gradients else None
                (loss/settings['accumulation']).backward()
                if record_gradients:
                    contribution = gradient_vector()-before
                    gradient_parts[task] = gradient_parts.get(task, torch.zeros_like(contribution))+contribution
                losses[task] += float(objective.detach())/settings['accumulation']
        norm = torch.nn.utils.clip_grad_norm_(neural.adapter.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        gradient_stats = {}
        if record_gradients:
            gradient_stats = {task+'_norm': float(value.norm()) for task,value in gradient_parts.items()}
            for task in ('A','C'):
                if task in gradient_parts:
                    u,v = gradient_parts['B'],gradient_parts[task]
                    denominator = float(u.norm()*v.norm())
                    gradient_stats['B_'+task+'_cosine'] = float(torch.dot(u,v))/denominator if denominator > 0 else None
        logs.append(dict(step=step+1, learning_rate=lr, B_mae=losses['B'], C_ranking=losses['C'],
                         C_teacher=losses['C_teacher'], A_updated=step % 2 == 0,
                         A_mae=losses['A'] if step % 2 == 0 else None,
                         A_prediction_drift=losses['A_drift'] if step % 2 == 0 else None, gradient_norm=float(norm),
                         sample_signature=b.canonical_hash(signatures), presentations=dict(presentations),
                         unique_task_windows={task: len(seen[task]) for task in TASKS}, objective_gradient_diagnostics=gradient_stats))
        if (step+1) % options['monitor_every'] == 0 or step+1 == options['steps']:
            with m.cp.checking('Fixed source monitor at update '+str(step+1)):
                source_monitor(bundle, dataset, plan, step+1, out, config)
        if (step+1) % options['checkpoint_every'] == 0 or step+1 == options['steps']: commit(step+1)
        if step == 0 or (step+1) % settings['log_every'] == 0 or step+1 == options['steps'] or time.monotonic()-last_progress >= 10:
            last_progress = time.monotonic()
            progress.update('train', step+1, f'B_source_mae={losses["B"]:.6f}; not validation')
    verify_fixed(bundle, neural, head_sha, base_sha)
    coverage = []
    for task in TASKS:
        pool = training.pools[task]
        coverage.append(dict(task=task, source_vehicles=len(pool), task_window_pool=sum(map(len, pool.values())),
                             unique_presented_task_windows=len(seen[task]), unique_presented_vehicles=len({v for v, _ in seen[task]}),
                             presentations=sum(row['presentations'].get(task, 0) for row in logs),
                             sampling='vehicle_equal_shuffled_window_cycles_not_global_epochs'))
    train.atomic_csv(folder/'sampling_coverage.csv', coverage)
    refresh_training_reports(out, options['steps'], options, logs)
    return b.read_json(marker)


def evaluate_bundle(bundle, phase, ctx, connection, out, config, encoder_sha, head_sha, progress):
    tables = {}
    coverage, metrics = r.read_csv(ctx.supervised_dir/'validation_coverage.csv'), r.read_csv(ctx.supervised_dir/'validation_per_vehicle.csv')
    for task in EVALUATION_TASKS:
        folder = out/(phase+'_'+task); folder.mkdir(exist_ok=True)
        selected = lambda row: row['architecture'] == 'hierarchical' and row['task'] == task and row['checkpoint_selection'] == 'fixed_final'
        references = ([row for row in coverage if selected(row)], [row for row in metrics if selected(row)])
        progress.active = phase+'/'+task
        evaluator = bc.ceval.evaluate if task == 'C' else bc.hybrid.evaluate
        with contextlib.redirect_stdout(progress), m.cp.checking(phase+'/'+task+' selected-vehicle pilot validation'):
            record = evaluator(bundle[task], task, 'final', head_sha, encoder_sha, folder, b.canonical_hash(config),
                               ctx, connection, ctx.train_settings, references)
        transfer.verify_validation(folder, record, ctx.archives)
        root = folder/'validation/final'
        tables[task] = {name: r.read_csv(root/('validation_'+name+'.csv')) for name in ('summary', 'per_vehicle', 'coverage')}
        progress.update(phase+'/'+task, progress.limits[phase+'/'+task], 'verified selected pilot vehicles')
    return tables


def summarize(out, parent, candidate):
    field_rows, car_rows = [], []
    for task in EVALUATION_TASKS:
        left, right = candidate[task], parent[task]
        control.same_coverage(left['coverage'], right['coverage'], ('task', 'scope', 'field', 'vehicle_id'))
        for label, other, method in (('candidate_vs_parent', right, 'neural'),
                                     ('candidate_vs_strong', left, {'A': 'ridge', 'B': 'history_mean', 'C': 'history_relative_bias'}[task])):
            # This evaluator has no Ridge A predictions. Compare A to the
            # actual parent SystemResidual, without renaming another baseline.
            if task == 'A' and label.endswith('strong'): continue
            choose = bc.base.results.choose
            fields, cars, _ = control.paired_tables(choose(left['per_vehicle'], scope='shared_statistical'),
                choose(other['per_vehicle'], method, 'shared_statistical'), choose(left['summary'], scope='shared_statistical'),
                choose(other['summary'], method, 'shared_statistical'))
            field_rows.extend(dict(row, comparison=label) for row in fields)
            car_rows.extend(dict(row, comparison=label) for row in cars)
    summary = bc.base.results.intervals(car_rows)
    for row in summary:
        # Bootstrap seed identifies resampling, not independent training seeds.
        row.pop('training_seed', None)
        row['interval_scope'] = 'vehicle_only_conditional_on_fixed_parent_and_one_adaptation_seed'
    for name, rows in (('comparison_fields', field_rows), ('comparison_per_vehicle', car_rows), ('comparison_summary', summary)):
        train.atomic_csv(out/(name+'.csv'), rows)
    scores = []
    for phase, tables in (('parent', parent), ('candidate', candidate)):
        for task, table in tables.items():
            for row in table['summary']:
                if row['scope'] == 'shared_statistical' and row['field'] == transfer.OVERALL and row['method'] == 'neural':
                    for metric in (('ndcg', 'recall') if task == 'C' else ('normalized_mae',)):
                        scores.append(dict(phase=phase, task=task, metric=metric, vehicles=int(row['vehicles_scored']),
                                           value=float(row[metric+'_vehicle_macro'])))
    train.atomic_csv(out/'scores.csv', scores)
    B = next(row['value'] for row in scores if row['phase'] == 'candidate' and row['task'] == 'B')
    verdict = dict(pilot_only=True, full_development_validation=False, encoder_version=VERSION,
                   evaluated_tasks=list(EVALUATION_TASKS), A_evaluated=False, C_evaluated=False,
                   B_below_0_3=B < .3, seed_stability_tested=False,
                   pretrained_seed_stability_tested=False, automatic_promotion=False)
    f.atomic_json(out/'development_checks.json', verdict)
    return scores, summary, verdict


def load_parent_encoder(payload, device='cpu'):

    require(payload['version'] == frozen_encoder.VERSION, 'Expected frozen_encoder shared_encoder.pt, not preprocessing or capacity_study')
    encoder = frozen_encoder.load_parent_encoder(payload['parent_payload'], device)
    encoder.neural = frozen_encoder.AdaptedNeural(encoder.neural, payload['hidden'])
    encoder.neural.adapter.load_state_dict(payload['adapter'], strict=True)
    encoder.requires_grad_(False).eval()
    return encoder


def verify_export(saved, expected):
    require(saved['version'] == VERSION and saved['hidden'] == expected['hidden'] and
            saved['parent_encoder_version'] == PARENT_ENCODER_VERSION, 'Encoder export schema changed')
    old = load_parent_encoder(saved['parent_payload'])
    wanted = load_parent_encoder(expected['parent_payload'])
    require(saved['parent_payload']['parent_payload']['encoder_digest'] ==
            expected['parent_payload']['parent_payload']['encoder_digest'] and
            tensor_digest(old.neural.state_dict()) == tensor_digest(wanted.neural.state_dict()) and
            tensor_digest(saved['adapter']) == tensor_digest(expected['adapter']), 'Encoder export tensors changed')


def check_zero(bundle, dataset):
    neural = bundle['A'].encoder.neural
    encoder = bundle['A'].encoder
    require(bool((neural.adapter.network[-1].weight == 0).all()), 'Adapter is not zero initialized')
    rows = []
    with torch.no_grad():
        for task in TASKS:
            examples = bc.base.temporal.fixed_examples(dataset, task)
            for example in examples:
                inputs, _, history = st.collate([example])
                device = next(neural.parameters()).device
                inputs, history = n.to_device(inputs, device), history.to(device)
                actual = bundle[task](inputs, history)[task.lower()]
                if task in TASKS:
                    z = neural(inputs)['encoded']
                    direct = differentiable_output(bundle[task], task, inputs, history, z)[task.lower()]
                    require(torch.equal(actual, direct), 'Gradient-enabled frozen head math differs')
                try:
                    encoder.neural = neural.backbone
                    old = bundle[task](inputs, history)[task.lower()]
                finally: encoder.neural = neural
                require(torch.equal(actual, old), 'Zero-step ABC predictions changed')
                rows.append(dict(task=task, vehicle_id=example['audit']['vehicle_id'],
                                 window_id=example['audit']['window_id'], maximum_absolute_difference=0.))
    return rows


def load_bundle(root, device='cpu'):
    root = Path(root).resolve()
    report = control.completed_input(root, PREFIX, STATUS); control.check_code(report['config'])
    payload = torch.load(root/'shared_encoder.pt', map_location='cpu', weights_only=True)
    require(payload['version'] == VERSION, 'Unknown refined encoder version')
    base_payload = payload['parent_payload']
    encoder = load_parent_encoder(base_payload, device)
    heads = torch.load(root/'frozen_heads.pt', map_location=device, weights_only=True)
    models = bc.base.reuse.ranker.models_from_head(heads['A_linear'])
    bundle = {'A': m.SystemReadout(encoder, models, heads['A_linear'])}
    for task in ('B', 'C'): bundle[task] = bc.make_model(encoder, task, 'contextual', models, report['config']['source_pair_budget'])
    for task in TASKS: bundle[task].head.load_state_dict(heads[task], strict=True)
    neural = attach_adapter(bundle, payload['hidden']); neural.adapter.load_state_dict(payload['adapter'], strict=True)
    for model in bundle.values(): model.requires_grad_(False).eval()
    require(heads_digest(bundle) == report['head_digest'], 'Frozen head export mismatch')
    return bundle


def select_pilot(ctx, source_limit, validation_limit):
    require(source_limit >= 0 and validation_limit > 0, 'Source cap must be nonnegative (0 means all); validation cap must be positive')
    source_cars = {record['window']['vehicle_id'] for record in ctx.source_manifest['records']}
    require(all(ctx.roles.get(car) == 'source' for car in source_cars), 'Source manifest role mismatch')
    validation_cars = {car for car,role in ctx.roles.items() if role == 'validation'}
    def choose(cars, limit, role):
        return sorted(cars, key=lambda car: hashlib.sha256((sampling.PILOT+role+':'+car).encode()).hexdigest())[:limit]
    sources, validators = choose(source_cars, len(source_cars) if source_limit == 0 else source_limit, 'source'), choose(validation_cars, validation_limit, 'validation')
    require(sources and validators, 'Empty pilot population')
    for task in TASKS:
        require(any(record['window']['vehicle_id'] in sources and task in record['tasks'] for record in ctx.source_manifest['records']),
                'Selected source pilot has no '+task+' pool; increase cap in a NEW output directory')
    for task in EVALUATION_TASKS:
        require(any(bc.base.d.task_fields(car,task,ctx.qualified) for car in validators),
                'Selected validation pilot has no original '+task+' qualification; increase cap in a NEW output directory')
    inventory = dict(selection='fixed_role_specific_vehicle_hash_without_scores',
                     requested_source_vehicles=source_limit, requested_validation_vehicles=validation_limit,
                     all_source_vehicles_selected=set(sources) == source_cars,
                     source_selection='all_frozen_manifest_source_vehicles' if source_limit == 0 else 'bounded_source_vehicles',
                     available_source_vehicles=len(source_cars), available_validation_vehicles=len(validation_cars),
                     source_vehicles=sources, validation_vehicles=validators,
                     validation_windows='all_original_candidate_windows_within_selected_vehicles',
                     parent_pretraining_and_heads_reused=True, source_scaler_refitted=False)
    roles = {car:('validation_outside_pilot' if role == 'validation' and car not in validators else role)
             for car,role in ctx.roles.items()}
    return SimpleNamespace(**dict(vars(ctx), roles=roles, pilot=inventory))


class PilotSourceData(transfer.SourceData):
    def __init__(self, ctx):
        super().__init__(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                         ctx.train_settings['example_cache_mib']*2**20)
        self.selected = set(ctx.pilot['source_vehicles'])
        # Keep manifest indices intact for audit/resume; only selected pools can be sampled.
        self.pools = {task:{car:ids for car,ids in self.pools[task].items() if car in self.selected} for task in TASKS}
        require(all(self.pools[task] for task in TASKS), 'Empty pilot source task pool')

    def example(self, index, task):
        require(self.records[index]['window']['vehicle_id'] in self.selected, 'Attempt to read source example outside pilot')
        return super().example(index, task)


def run(args):
    root, output = args.parent_dir.resolve(), args.output_dir.resolve()
    require(root != output and root not in output.parents and output not in root.parents, 'Output overlaps parent')
    require(args.steps > 0 and args.seed >= 0 and args.hidden > 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0 and args.checkpoint_every > 0 and args.monitor_every > 0 and args.monitor_windows > 0, 'Invalid adaptation parameters')
    with m.cp.checking('Authenticate completed frozen_encoder and inherited frozen ABC lineage'):
        parent_report = control.completed_input(root, frozen_encoder.PREFIX, frozen_encoder.STATUS)
        control.check_code(parent_report['config'])
        bc_root = Path(parent_report['config']['parent_dir'])
        bc_report = control.completed_input(bc_root, bc.PREFIX, bc.STATUS)
        control.check_code(bc_report['config'])
        require(f.sha256(bc_root/(bc.PREFIX+'_run_report.json')) == parent_report['config']['parent_report_sha256'],
                'frozen_encoder BC parent report changed')
        auth_args = SimpleNamespace(parent_dir=Path(bc_report['config']['parent_dir']), output_dir=output, resume=args.resume)
        _, _, inherited, ctx, base_payload, _, encoder_file, _, pair_budget, _ = bc.authenticate(auth_args)
        require(f.sha256(bc_root/'encoder.pt') == f.sha256(encoder_file) == parent_report['config']['parent_encoder_sha256'],
                'frozen_encoder base encoder lineage changed')
        payload = torch.load(root/'shared_encoder.pt', map_location='cpu', weights_only=True)
        encoder = load_parent_encoder(payload)
        require(payload['parent_payload']['encoder_digest'] == base_payload['encoder_digest'], 'frozen_encoder nested base differs')
        bundle = frozen_encoder.load_bundle(root, str(ctx.device))
        require(tensor_digest(encoder.neural.state_dict()) == tensor_digest(bundle['A'].encoder.neural.state_dict()),
                'frozen_encoder nested weights differ from parent bundle')
        del encoder
        require(heads_digest(bundle) == heads_digest(bc.load_bundle(bc_root, str(ctx.device))), 'frozen_encoder frozen heads differ from BC')
        require(parent_report['config']['source_pair_budget'] == pair_budget, 'frozen_encoder source pair budget changed')
        current = rt.make_config(ctx, inherited, VERSION, (bc, frozen_encoder))
        require(all(parent_report['config'][k] == current[k] for k in control.BINDINGS+control.RUNTIME), 'Parent input/runtime changed')
    ctx = select_pilot(ctx, args.source_vehicles, args.validation_vehicles)
    print(f"[CAPACITY_CONTROL TRAIN] all_source={ctx.pilot['all_source_vehicles_selected']}; source={len(ctx.pilot['source_vehicles'])}, validation={len(ctx.pilot['validation_vehicles'])}; no full-cohort evaluation", flush=True)
    options = dict(seed=args.seed, steps=args.steps, hidden=args.hidden, learning_rate=args.learning_rate, checkpoint_every=args.checkpoint_every, monitor_every=args.monitor_every, monitor_windows=args.monitor_windows)
    config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], bc, frozen_encoder), dict(
        encoder_version=VERSION, implementation_revision=IMPLEMENTATION_REVISION, parent_encoder_version=PARENT_ENCODER_VERSION, temporal_depth=DEPTH, scales_seconds=list(SCALES_SECONDS),
        parent_dir=str(root), parent_report_sha256=f.sha256(root/(frozen_encoder.PREFIX+'_run_report.json')),
        parent_encoder_sha256=f.sha256(root/'shared_encoder.pt'), refinement=options, source_pair_budget=pair_budget,
        pilot_only=True, full_development_validation=False, all_source_vehicles_selected=ctx.pilot['all_source_vehicles_selected'], pilot_inventory=ctx.pilot,
        tasks=list(TASKS), evaluated_tasks=list(EVALUATION_TASKS), parent_frozen_encoder_adapter_frozen=True, head_weights_frozen=True, base_encoder_frozen=True, adapter_trainable=True,
        training_roles=['source'], evaluation_roles=['validation'], target_used=False,
        source_statistics_unchanged=True, fixed_final_selection=True, single_seed_development=True,
        parent_pretraining_seed=parent_report['config']['settings']['seed'], new_head_updates=0,
        objectives=dict(B='field_balanced_MAE', C='original_ranking_plus_0.1_normalized_teacher_MSE',
                        latent_anchor=.001, A_output_drift=1., A_supervised_MAE=.25, A_every=2)))
    for name, sha in parent_report['config']['code_sha256'].items():
        require(name not in config['code_sha256'] or config['code_sha256'][name] == sha, 'Frozen dependency code conflict')
        config['code_sha256'][name] = sha
    require(config['code_sha256'][Path(__file__).name] == f.sha256(Path(__file__)), 'Code binding conflict')
    digest = b.canonical_hash(config)
    cars = sum(role == 'validation' for role in ctx.roles.values())
    progress = Progress(args.steps, cars)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS)
            if done is not None:
                progress.done = dict(progress.limits); progress.update('commit', 1, 'verified complete; no new training')
                print((out/'summary_report.txt').read_text(), end=''); return done
            f.atomic_json(out/'pilot_inventory.json', ctx.pilot)
            head_sha = heads_digest(bundle)
            heads_path = out/'frozen_heads.pt'
            if heads_path.exists():
                saved = torch.load(heads_path, map_location='cpu', weights_only=True)
                require(b.canonical_hash({k: tensor_digest(v) for k,v in saved.items()}) == head_sha, 'Frozen head file changed')
            else: m.fusion.p.atomic_torch(heads_path, heads_state(bundle))
            with contextlib.closing(sqlite3.connect((ctx.baseline_dir/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as connection:
                parent = evaluate_bundle(bundle, 'parent', ctx, connection, out, config, f.sha256(root/'shared_encoder.pt'), f.sha256(heads_path), progress)
                torch.manual_seed(args.seed)
                if ctx.device.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
                neural = attach_adapter(bundle, args.hidden)
                dataset = PilotSourceData(ctx)
                zero_rows = check_zero(bundle, dataset)
                train.atomic_csv(out/'zero_equivalence.csv', zero_rows)
                checkpoint = train_adapter(bundle, dataset, ctx, out, config, progress)
                pure = dict(version=VERSION, parent_encoder_version=PARENT_ENCODER_VERSION, parent_payload=payload, adapter=neural.adapter.state_dict(), hidden=args.hidden)
                encoder_path = out/'shared_encoder.pt'
                if encoder_path.exists():
                    old = torch.load(encoder_path, map_location='cpu', weights_only=True)
                    verify_export(old, pure)
                else: m.fusion.p.atomic_torch(encoder_path, pure)
                candidate = evaluate_bundle(bundle, 'candidate', ctx, connection, out, config, f.sha256(encoder_path), f.sha256(heads_path), progress)
                with m.cp.checking('B selected-vehicle pilot error strata'):
                    diagnose_development_B(bundle, ctx, connection, out, config, progress)
            scores, summary, verdict = summarize(out, parent, candidate)
            verdict['encoder_version'] = VERSION
            probes = []
            for task in EVALUATION_TASKS:
                examples = bc.base.temporal.fixed_examples(dataset, task)
                probe = bc.source_probe(bundle[task], task, examples)
                probes.append({k: probe[k] for k in ('task', 'maximum_latent_zero_output_change', 'depends_on_shared_state')})
            train.atomic_csv(out/'source_dependence.csv', probes)
            require(heads_digest(bundle) == head_sha, 'Task head changed during evaluation')
            f.atomic_json(out/'abc_lineage.json', dict(encoder_sha256=f.sha256(encoder_path),
                same_encoder_object_for_ABC=all(x.encoder is bundle['A'].encoder for x in bundle.values()),
                encoder_version=VERSION, parent_encoder_version=PARENT_ENCODER_VERSION, pilot_only=True,
                all_source_vehicles_selected=ctx.pilot['all_source_vehicles_selected'],
                source_statistics_unchanged=True, frozen_heads_sha256=f.sha256(heads_path), head_tensor_digest=head_sha,
                parent_encoder_sha256=config['parent_encoder_sha256'], A_reevaluated=False, B_reevaluated=True, C_reevaluated=False,
                adaptation_seed=args.seed, parent_pretraining_seed=config['parent_pretraining_seed']))
            lines = ['ENCODER_CAPACITY_CONTROL_ALL_SOURCE_B', 'status='+STATUS, 'encoder_version=capacity_control;implementation_revision=expanded;parent_encoder_version=frozen_encoder;evaluated_tasks=B;head_weights_frozen=True;pilot_only=True',
                     f"all_source_vehicles_selected={ctx.pilot['all_source_vehicles_selected']};selected_source_vehicles={len(ctx.pilot['source_vehicles'])};selected_validation_vehicles={len(ctx.pilot['validation_vehicles'])}",
                     f'adaptation_seed={args.seed};single_seed_development=True;head_updates=0;encoder_adapter_updates={args.steps}',
                     'MODEL phase task metric vehicles value']
            lines += ['MODEL '+' '.join(str(row[k]) for k in ('phase','task','metric','vehicles','value')) for row in scores]
            lines += ['RESULT task comparison metric vehicles left right benefit lower upper']
            lines += ['RESULT '+' '.join(str(row[k]) for k in ('task','comparison','metric','vehicles_scored','left_macro','right_macro','benefit','vehicle_interval_lower','vehicle_interval_upper')) for row in summary]
            lines += ['CHECKS '+json.dumps(verdict, sort_keys=True), 'not_full_validation;not_multiseed;not_target_confirmation;no_pretraining_gain_claim;no_automatic_promotion', 'END_ENCODER_CAPACITY_CONTROL_ALL_SOURCE_B']
            (out/'summary_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
            report = dict(status=STATUS, pilot_only=True, full_development_validation=False, all_source_vehicles_selected=ctx.pilot['all_source_vehicles_selected'], pilot_inventory=ctx.pilot, config=config, config_sha256=digest, head_digest=head_sha,
                          new_head_updates=0, new_encoder_adapter_updates=args.steps, checkpoint=checkpoint,
                          trainable_encoder_parameters=sum(p.numel() for p in neural.adapter.parameters()),
                          checks=verdict, target_used=False, automatic_promotion=False)
            rt.write_completed(out, PREFIX, report); progress.update('commit', 1, 'report and hashes committed')
            print('\n'.join(lines), flush=True); return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc); raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--parent-dir', type=Path, help='Completed frozen_encoder refine_shared_encoder.py output directory')
    cli.add_argument('--output-dir', type=Path, help='New separate output directory')
    cli.add_argument('--steps', type=int, default=16000)
    cli.add_argument('--seed', type=int, default=17, help='Adapter/sampling seed; fixed parent pretraining seed remains unchanged')
    cli.add_argument('--hidden', type=int, default=256)
    cli.add_argument('--monitor-every', type=int, default=100)
    cli.add_argument('--monitor-windows', type=int, default=4)
    cli.add_argument('--source-vehicles', type=int, default=0, help='0 selects all source vehicles in the frozen manifest; positive values cap vehicles')
    cli.add_argument('--validation-vehicles', type=int, default=12)
    cli.add_argument('--learning-rate', type=float, default=3e-4)
    cli.add_argument('--checkpoint-every', type=int, default=100)
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--self-test', action='store_true')
    return cli


if __name__ == '__main__':
    args = parser().parse_args()
    if args.self_test:
        from test_train_expanded_encoder import self_test
        raise SystemExit(self_test())
    else:
        if not args.parent_dir or not args.output_dir: raise SystemExit('--parent-dir and --output-dir are required')
        run(args)
