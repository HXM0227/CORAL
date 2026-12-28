#!/usr/bin/env python3
"""Refine shared encoder."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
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

m, f, b, r, rt, st, n = bc.m, bc.f, bc.b, bc.r, bc.rt, bc.st, bc.n
train, transfer, control, enc, require = bc.train, bc.transfer, bc.control, bc.enc, bc.require
VERSION = 'CORAL-shared-dynamic-residual'
PREFIX, STATUS = 'shared_refine', 'complete_shared_encoder_refinement_development'
TASKS = ('A', 'B', 'C')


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
    def __init__(self, width, hidden=128):
        super().__init__()
        self.width, self.hidden = width, hidden
        self.network = nn.Sequential(nn.Linear(7*width + 3*n.CHANNELS*n.FLAGS + 5, hidden),
                                     nn.GELU(), nn.Linear(hidden, width, bias=False))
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
        return self.network(features)*exists[:, None, :, None]


class AdaptedNeural(nn.Module):
    def __init__(self, backbone, hidden=128):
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
    encoder.neural = AdaptedNeural(encoder.neural, hidden)
    return encoder.neural


def differentiable_output(model, task, inputs, history, z):
    """Exact existing B/C head math, allowing derivatives w.r.t. encoded state.

    Original inference heads intentionally use no_grad around encoder features.
    This training path changes only autograd; head tensors/outputs are unchanged.
    """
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

    def sample(self, task, ordinal, batch_size):
        cars = sorted(self.dataset.pools[task]); require(cars, 'Empty source task pool')
        sweep, slot = divmod(ordinal, len(cars))
        car = cars[int(self.permutation(('cars', task, sweep), len(cars))[slot])]
        choices = self.dataset.pools[task][car]
        indices = []
        for offset in range(batch_size):
            cycle, position = divmod(sweep*batch_size+offset, len(choices))
            order = self.permutation(('windows', task, car, cycle), len(choices))
            indices.append(choices[int(order[position])])
        return [self.dataset.example(index, task) for index in indices]


class Progress:
    def __init__(self, steps, cars):
        self.limits = {phase+'/'+task: cars for phase in ('parent', 'candidate') for task in TASKS}
        self.limits.update(train=steps, commit=1)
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


def train_adapter(bundle, dataset, ctx, out, config, progress):
    settings, options = config['settings'], config['refinement']
    digest = b.canonical_hash(config)
    neural = bundle['A'].encoder.neural
    folder = out/'adaptation'; folder.mkdir(exist_ok=True)
    head_sha, base_sha = heads_digest(bundle), tensor_digest(neural.backbone.state_dict())
    optimizer = torch.optim.AdamW(neural.adapter.parameters(), lr=options['learning_rate'], weight_decay=0.)
    schedule = SourceSchedule(dataset, ctx.roles, options['seed'])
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
        logs = saved['logs']; seen = {task: {tuple(x) for x in saved['seen'][task]} for task in TASKS}
        torch.set_rng_state(saved['rng_cpu'].cpu())
        if ctx.device.type == 'cuda': torch.cuda.set_rng_state_all([x.cpu() for x in saved['rng_cuda']])
        require(len(logs) == completed, 'Training log/checkpoint mismatch')
        if logs: train.atomic_csv(folder/'training_log.csv', logs)

    def commit(step):
        verify_fixed(bundle, neural, head_sha, base_sha)
        filename = f'encoder_update_{step:06d}.pt'
        m.fusion.p.atomic_torch(folder/filename, dict(config_sha256=digest, completed_steps=step,
            adapter=neural.adapter.state_dict(), optimizer=optimizer.state_dict(), logs=logs,
            seen={t: sorted(seen[t]) for t in TASKS}, head_digest=head_sha, base_digest=base_sha,
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if ctx.device.type == 'cuda' else []))
        state = dict(config_sha256=digest, completed_steps=step, checkpoint=filename, sha256=f.sha256(folder/filename))
        f.atomic_json(marker, state)
        if logs: train.atomic_csv(folder/'training_log.csv', logs)
        # Retain initial and latest only; a replaced checkpoint was committed above.
        for path in folder.glob('encoder_update_*.pt'):
            if path.name not in {filename, 'encoder_update_000000.pt'}: path.unlink()
        return state

    if not marker.exists(): commit(0)
    progress.update('train', completed, 'verified source-only checkpoint')
    neural.adapter.train()
    last_progress = time.monotonic()
    for step in range(completed, options['steps']):
        optimizer.zero_grad(set_to_none=True)
        lr = train.learning_rate(step+1, options['steps'], options['learning_rate'], .05)
        for group in optimizer.param_groups: group['lr'] = lr
        losses = defaultdict(float); presentations = defaultdict(int); signatures = []
        for micro in range(settings['accumulation']):
            ordinal = step*settings['accumulation']+micro
            for task in ('B', 'C') + (('A',) if step % 4 == 0 else ()):
                # A has its own consecutive ordinal despite its lower frequency.
                draw = ordinal if task != 'A' else (step//4)*settings['accumulation']+micro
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

                    objective = anchor; loss = .02*anchor
                require(bool(torch.isfinite(loss)), 'Nonfinite encoder objective')
                (loss/settings['accumulation']).backward()
                losses[task] += float(objective.detach())/settings['accumulation']
        norm = torch.nn.utils.clip_grad_norm_(neural.adapter.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        logs.append(dict(step=step+1, learning_rate=lr, B_mae=losses['B'], C_ranking=losses['C'],
                         C_teacher=losses['C_teacher'], A_latent_anchor=losses['A'], gradient_norm=float(norm),
                         sample_signature=b.canonical_hash(signatures), presentations=dict(presentations),
                         unique_task_windows={task: len(seen[task]) for task in TASKS}))
        if (step+1) % options['checkpoint_every'] == 0 or step+1 == options['steps']: commit(step+1)
        if step == 0 or (step+1) % settings['log_every'] == 0 or step+1 == options['steps'] or time.monotonic()-last_progress >= 10:
            last_progress = time.monotonic()
            progress.update('train', step+1, f'B_source_mae={losses["B"]:.6f}; not validation')
    verify_fixed(bundle, neural, head_sha, base_sha)
    coverage = []
    for task in TASKS:
        pool = dataset.pools[task]
        coverage.append(dict(task=task, source_vehicles=len(pool), task_window_pool=sum(map(len, pool.values())),
                             unique_presented_task_windows=len(seen[task]), unique_presented_vehicles=len({v for v, _ in seen[task]}),
                             presentations=sum(row['presentations'].get(task, 0) for row in logs),
                             sampling='vehicle_equal_shuffled_window_cycles_not_global_epochs'))
    train.atomic_csv(folder/'sampling_coverage.csv', coverage)
    return b.read_json(marker)


def evaluate_bundle(bundle, phase, ctx, connection, out, config, encoder_sha, head_sha, progress):
    tables = {}
    coverage, metrics = r.read_csv(ctx.supervised_dir/'validation_coverage.csv'), r.read_csv(ctx.supervised_dir/'validation_per_vehicle.csv')
    for task in TASKS:
        folder = out/(phase+'_'+task); folder.mkdir(exist_ok=True)
        selected = lambda row: row['architecture'] == 'hierarchical' and row['task'] == task and row['checkpoint_selection'] == 'fixed_final'
        references = ([row for row in coverage if selected(row)], [row for row in metrics if selected(row)])
        progress.active = phase+'/'+task
        evaluator = bc.ceval.evaluate if task == 'C' else bc.hybrid.evaluate
        with contextlib.redirect_stdout(progress), m.cp.checking(phase+'/'+task+' full development validation'):
            record = evaluator(bundle[task], task, 'final', head_sha, encoder_sha, folder, b.canonical_hash(config),
                               ctx, connection, ctx.train_settings, references)
        transfer.verify_validation(folder, record, ctx.archives)
        root = folder/'validation/final'
        tables[task] = {name: r.read_csv(root/('validation_'+name+'.csv')) for name in ('summary', 'per_vehicle', 'coverage')}
        progress.update(phase+'/'+task, progress.limits[phase+'/'+task], 'verified all registered development vehicles')
    return tables


def summarize(out, parent, candidate):
    field_rows, car_rows = [], []
    for task in TASKS:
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
    cstrong = [row for row in summary if row['task'] == 'C' and row['comparison'] == 'candidate_vs_strong']
    cparent = [row for row in summary if row['task'] == 'C' and row['comparison'] == 'candidate_vs_parent']
    B = next(row['value'] for row in scores if row['phase'] == 'candidate' and row['task'] == 'B')
    A = next(row for row in summary if row['task'] == 'A' and row['comparison'] == 'candidate_vs_parent')
    verdict = dict(B_below_0_3=B < .3, C_both_metrics_above_strong=len(cstrong)==2 and all(row['benefit'] > 0 for row in cstrong),
                   C_both_vehicle_interval_lower_positive=len(cstrong)==2 and all(row['vehicle_interval_lower'] > 0 for row in cstrong),
                   C_no_mean_regression_vs_parent=len(cparent)==2 and all(row['benefit'] >= 0 for row in cparent),
                   A_no_mean_regression_vs_parent=A['benefit'] >= 0, seed_stability_tested=False,
                   pretrained_seed_stability_tested=False, automatic_promotion=False)
    f.atomic_json(out/'development_checks.json', verdict)
    return scores, summary, verdict


def load_parent_encoder(payload, device='cpu'):
    version = payload['base_payload']['version']
    variant = m.cp.PEER_VARIANT if version == m.cp.PEER_VARIANT.version else m.hierarchy.VARIANTS['H2res']
    return variant.wrapper_api().load_encoder_payload(payload, device)


def verify_export(saved, expected):
    require(saved['version'] == VERSION and saved['hidden'] == expected['hidden'], 'Encoder export schema changed')
    # Load validates both nested backbone tensors and declared encoder digests.
    load_parent_encoder(saved['parent_payload'])
    require(saved['parent_payload']['encoder_digest'] == expected['parent_payload']['encoder_digest'] and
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
                if task in ('B', 'C'):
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


def run(args):
    root, output = args.parent_dir.resolve(), args.output_dir.resolve()
    require(root != output and root not in output.parents and output not in root.parents, 'Output overlaps parent')
    require(args.steps > 0 and args.seed >= 0 and args.hidden > 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0 and args.checkpoint_every > 0, 'Invalid adaptation parameters')
    with m.cp.checking('Authenticate completed SystemResidual BC and frozen ABC lineage'):
        parent_report = control.completed_input(root, bc.PREFIX, bc.STATUS); control.check_code(parent_report['config'])
        auth_args = SimpleNamespace(parent_dir=Path(parent_report['config']['parent_dir']), output_dir=output, resume=args.resume)
        _, _, inherited, ctx, payload, _, encoder_file, _, pair_budget, _ = bc.authenticate(auth_args)
        bundle = bc.load_bundle(root, str(ctx.device))
        require(f.sha256(root/'encoder.pt') == f.sha256(encoder_file), 'BC parent encoder changed')
        current = rt.make_config(ctx, inherited, VERSION, (bc,))
        require(all(parent_report['config'][k] == current[k] for k in control.BINDINGS+control.RUNTIME), 'Parent input/runtime changed')
    options = dict(seed=args.seed, steps=args.steps, hidden=args.hidden, learning_rate=args.learning_rate, checkpoint_every=args.checkpoint_every)
    config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], bc), dict(
        parent_dir=str(root), parent_report_sha256=f.sha256(root/(bc.PREFIX+'_run_report.json')),
        parent_encoder_sha256=f.sha256(root/'encoder.pt'), refinement=options, source_pair_budget=pair_budget,
        tasks=list(TASKS), head_weights_frozen=True, base_encoder_frozen=True, adapter_trainable=True,
        training_roles=['source'], evaluation_roles=['validation'], target_used=False,
        source_statistics_unchanged=True, fixed_final_selection=True, single_seed_development=True,
        parent_pretraining_seed=parent_report['config']['settings']['seed'], new_head_updates=0,
        objectives=dict(B='field_balanced_MAE', C='original_ranking_plus_0.1_normalized_teacher_MSE',
                        latent_anchor=.001, A_latent_anchor=.02, A_every=4)))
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
            head_sha = heads_digest(bundle)
            heads_path = out/'frozen_heads.pt'
            if heads_path.exists():
                saved = torch.load(heads_path, map_location='cpu', weights_only=True)
                require(b.canonical_hash({k: tensor_digest(v) for k,v in saved.items()}) == head_sha, 'Frozen head file changed')
            else: m.fusion.p.atomic_torch(heads_path, heads_state(bundle))
            with contextlib.closing(sqlite3.connect((ctx.baseline_dir/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as connection:
                parent = evaluate_bundle(bundle, 'parent', ctx, connection, out, config, f.sha256(root/'encoder.pt'), f.sha256(heads_path), progress)
                torch.manual_seed(args.seed)
                if ctx.device.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
                neural = attach_adapter(bundle, args.hidden)
                dataset = transfer.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings['example_cache_mib']*2**20)
                zero_rows = check_zero(bundle, dataset)
                train.atomic_csv(out/'zero_equivalence.csv', zero_rows)
                checkpoint = train_adapter(bundle, dataset, ctx, out, config, progress)
                pure = dict(version=VERSION, parent_payload=payload, adapter=neural.adapter.state_dict(), hidden=args.hidden)
                encoder_path = out/'shared_encoder.pt'
                if encoder_path.exists():
                    old = torch.load(encoder_path, map_location='cpu', weights_only=True)
                    verify_export(old, pure)
                else: m.fusion.p.atomic_torch(encoder_path, pure)
                candidate = evaluate_bundle(bundle, 'candidate', ctx, connection, out, config, f.sha256(encoder_path), f.sha256(heads_path), progress)
            scores, summary, verdict = summarize(out, parent, candidate)
            probes = []
            for task in ('B', 'C'):
                examples = bc.base.temporal.fixed_examples(dataset, task)
                probe = bc.source_probe(bundle[task], task, examples)
                probes.append({k: probe[k] for k in ('task', 'maximum_latent_zero_output_change', 'depends_on_shared_state')})
            train.atomic_csv(out/'source_dependence.csv', probes)
            require(heads_digest(bundle) == head_sha, 'Task head changed during evaluation')
            f.atomic_json(out/'abc_lineage.json', dict(encoder_sha256=f.sha256(encoder_path),
                same_encoder_object_for_ABC=all(x.encoder is bundle['A'].encoder for x in bundle.values()),
                source_statistics_unchanged=True, frozen_heads_sha256=f.sha256(heads_path), head_tensor_digest=head_sha,
                parent_encoder_sha256=config['parent_encoder_sha256'], A_reevaluated=True,
                adaptation_seed=args.seed, parent_pretraining_seed=config['parent_pretraining_seed']))
            lines = ['SHARED_ENCODER_REFINE', 'status='+STATUS,
                     f'adaptation_seed={args.seed};single_seed_development=True;head_updates=0;encoder_adapter_updates={args.steps}',
                     'MODEL phase task metric vehicles value']
            lines += ['MODEL '+' '.join(str(row[k]) for k in ('phase','task','metric','vehicles','value')) for row in scores]
            lines += ['RESULT task comparison metric vehicles left right benefit lower upper']
            lines += ['RESULT '+' '.join(str(row[k]) for k in ('task','comparison','metric','vehicles_scored','left_macro','right_macro','benefit','vehicle_interval_lower','vehicle_interval_upper')) for row in summary]
            lines += ['CHECKS '+json.dumps(verdict, sort_keys=True), 'not_multiseed;not_target_confirmation;no_pretraining_gain_claim;no_automatic_promotion', 'END_SHARED_ENCODER_REFINE']
            (out/'summary_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
            report = dict(status=STATUS, config=config, config_sha256=digest, head_digest=head_sha,
                          new_head_updates=0, new_encoder_adapter_updates=args.steps, checkpoint=checkpoint,
                          trainable_encoder_parameters=sum(p.numel() for p in neural.adapter.parameters()),
                          checks=verdict, target_used=False, automatic_promotion=False)
            rt.write_completed(out, PREFIX, report); progress.update('commit', 1, 'report and hashes committed')
            print('\n'.join(lines), flush=True); return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc); raise


def self_test():
    import unittest
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    import test_a_budget as budget
    import test_neural_pipeline as nf

    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root = fixture.ComponentHierarchyCampaignTests.root
            with contextlib.redirect_stdout(io.StringIO()):
                budget.run(SimpleNamespace(hierarchy_dir=cls.root/'hierarchy', output_dir=cls.root/'refine_long', pretrain_steps=4, device='cpu', resume=True))
                m.run(SimpleNamespace(parent_dir=cls.root/'refine_long', output_dir=cls.root/'refine_A', device='cpu', resume=True, audit_only=False))
                bc.run(SimpleNamespace(parent_dir=cls.root/'refine_A', output_dir=cls.root/'refine_BC', resume=True))
                cls.before = {p: f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
                cls.report = run(cls.args('refined'))

        @classmethod
        def args(cls, name):
            return parser().parse_args(['--parent-dir', str(cls.root/'refine_BC'), '--output-dir', str(cls.root/name),
                                       '--steps', '3', '--hidden', '16', '--checkpoint-every', '1', '--resume'])

        def test_full_ABC_frozen_heads_and_readonly_parent(self):
            self.assertEqual(self.report['new_head_updates'], 0)
            self.assertEqual(self.report['new_encoder_adapter_updates'], 3)
            for path, sha in self.before.items(): self.assertEqual(f.sha256(path), sha, str(path))
            old = bc.load_bundle(self.root/'refine_BC'); new = load_bundle(self.root/'refined')
            self.assertEqual(heads_digest(old), heads_digest(new))
            self.assertTrue(all(x.encoder is new['A'].encoder for x in new.values()))
            self.assertIs(new['A'].baseline.encoder, new['A'].encoder)
            self.assertGreater(float(new['A'].encoder.neural.adapter.network[-1].weight.abs().sum()), 0)
            self.assertEqual({r['task'] for r in r.read_csv(self.root/'refined/scores.csv')}, set(TASKS))
            self.assertFalse(self.report['checks']['seed_stability_tested'])

        def test_zero_equivalence_gradient_only_in_adapter(self):
            bundle = bc.load_bundle(self.root/'refine_BC')
            ep = nf.motor_episode(cells=20, motors=2); row, settings = nf.window(ep)
            inputs, targets = n.collate_examples([n.make_example(ep, row, nf.fixtures.scaler(), settings, 'B')])
            history = torch.randn_like(targets['b'])
            with torch.no_grad(): old = {t: bundle[t](inputs, history)[t.lower()] for t in TASKS}
            hsha = heads_digest(bundle); neural = attach_adapter(bundle, 16)
            bsha = tensor_digest(neural.backbone.state_dict())
            with torch.no_grad():
                for t in TASKS: torch.testing.assert_close(bundle[t](inputs, history)[t.lower()], old[t], atol=0, rtol=0)
            state = neural(inputs)
            for task in ('B', 'C'):
                direct = differentiable_output(bundle[task], task, inputs, history, state['encoded'])[task.lower()]
                torch.testing.assert_close(direct, old[task], atol=0, rtol=0)
            objective, _ = field_mae(differentiable_output(bundle['B'], 'B', inputs, history, state['encoded'])['b'], targets)
            objective.backward()
            self.assertGreater(float(neural.adapter.network[-1].weight.grad.abs().sum()), 0)
            verify_fixed(bundle, neural, hsha, bsha)
            with self.assertRaises(ValueError): neural(dict(inputs, task='B'))

        def test_nonzero_equivalence_and_input_boundaries(self):
            bundle = load_bundle(self.root/'refined')
            class Inference(nn.Module):
                def __init__(self, model, task): super().__init__(); self.model, self.task = model, task
                def forward(self, inputs):
                    history = inputs['x'].new_zeros((len(inputs['x']), inputs['x'].shape[2], n.CHANNELS))
                    return {self.task.lower(): self.model(inputs, history)[self.task.lower()]}
            ep = nf.motor_episode(cells=20, motors=2); row, settings = nf.window(ep)
            for task in TASKS:
                self.assertTrue(all(n.check_neural_window(ep, row, nf.fixtures.scaler(), settings, Inference(bundle[task], task)).values()))
            examples = []
            for cells, motors in ((80, 1), (200, 2)):
                ep = nf.motor_episode(cells=cells, motors=motors); row, settings = nf.window(ep)
                examples.append(n.make_example(ep, row, nf.fixtures.scaler(), settings, 'B'))
            mixed, targets = n.collate_examples(examples); single = n.collate_examples(examples[:1])[0]
            for task in ('B', 'C'):
                model = Inference(bundle[task], task)
                with torch.no_grad():
                    both, alone = model(mixed)[task.lower()], model(single)[task.lower()]
                    z = bundle[task].encoder.neural(mixed)['encoded']
                    history = torch.zeros_like(targets['b'])
                    direct = differentiable_output(bundle[task], task, mixed, history, z)[task.lower()]
                torch.testing.assert_close(both, direct, atol=0, rtol=0)
                torch.testing.assert_close(both[:1, :alone.shape[1]], alone, atol=2e-6, rtol=2e-5)

        def test_resume_training_and_validation_exact_no_target(self):
            verify = bc.base.d.Archives.verify
            def guard(archives, episode):
                if episode['vehicle_id'] == '1 (3)': raise AssertionError('Target accessed')
                return verify(archives, episode)
            atomic = f.atomic_json
            for phase in ('train', 'validation'):
                hit = []
                def interrupt(path, value):
                    atomic(path, value); path = Path(path)
                    wanted = (path.parent.name == 'adaptation' and path.name == 'state.json' and value.get('completed_steps') == 1) if phase == 'train' else ('candidate_B' in path.parts and path.name.endswith('.state.json'))
                    if wanted and not hit: hit.append(path); raise KeyboardInterrupt()
                args = self.args('resume_'+phase)
                with contextlib.redirect_stdout(io.StringIO()), patch.object(bc.base.d.Archives, 'verify', new=guard):
                    with patch.object(f, 'atomic_json', new=interrupt), self.assertRaises(KeyboardInterrupt): run(args)
                    self.assertTrue(hit)
                    run(args)
                expected = torch.load(self.root/'refined/shared_encoder.pt', weights_only=True)
                actual = torch.load(args.output_dir/'shared_encoder.pt', weights_only=True)
                self.assertEqual(tensor_digest(expected['adapter']), tensor_digest(actual['adapter']))
                self.assertEqual(r.read_csv(self.root/'refined/scores.csv'), r.read_csv(args.output_dir/'scores.csv'))

        def test_completed_resume_and_tamper(self):
            with contextlib.redirect_stdout(io.StringIO()), patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No training')):
                self.assertEqual(run(self.args('refined')), self.report)
            path = self.root/'refined/frozen_heads.pt'; raw = path.read_bytes()
            try:
                path.write_bytes(raw+b'x')
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError): run(self.args('refined'))
            finally: path.write_bytes(raw)

        def test_source_schedule_balanced_and_seed_bound(self):
            class Dataset:
                pools = {'B': {'s1': list(range(5)), 's2': list(range(5, 10))}}
                def example(self, index, task): return index
            a = SourceSchedule(Dataset(), {'s1': 'source', 's2': 'source'}, 17)
            b0 = SourceSchedule(Dataset(), {'s1': 'source', 's2': 'source'}, 17)
            first = [a.sample('B', i, 1)[0] for i in range(10)]
            self.assertEqual(first, [b0.sample('B', i, 1)[0] for i in range(10)])
            self.assertEqual(len(set(first)), 10)
            self.assertTrue(all((first[i] < 5) != (first[i+1] < 5) for i in range(0, 10, 2)))
            with self.assertRaises(ValueError): SourceSchedule(Dataset(), {'s1': 'source', 's2': 'target'}, 17)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--parent-dir', type=Path, help='Completed complete_bc.py output directory')
    cli.add_argument('--output-dir', type=Path, help='New separate output directory')
    cli.add_argument('--steps', type=int, default=1000)
    cli.add_argument('--seed', type=int, default=17, help='Adapter/sampling seed; fixed parent pretraining seed remains unchanged')
    cli.add_argument('--hidden', type=int, default=128)
    cli.add_argument('--learning-rate', type=float, default=3e-4)
    cli.add_argument('--checkpoint-every', type=int, default=100)
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--self-test', action='store_true')
    return cli


if __name__ == '__main__':
    args = parser().parse_args()
    if args.self_test: raise SystemExit(self_test())
    else:
        if not args.parent_dir or not args.output_dir: raise SystemExit('--parent-dir and --output-dir are required')
        run(args)
