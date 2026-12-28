#!/usr/bin/env python3
"""Field residual."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import io
import math
import sqlite3
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import a_fusion as fusion

cp, base, hierarchy, enc = fusion.cp, fusion.base, fusion.hierarchy, fusion.enc
f, b, r, rt, st, n = fusion.f, fusion.b, fusion.r, fusion.rt, fusion.st, fusion.n
train, transfer, control, validation, require = fusion.train, fusion.transfer, fusion.control, fusion.validation, fusion.require
VERSION, PREFIX, STATUS = 'CORAL-system-residual', 'system_residual', 'complete_system_residual_A_pilot'
FIELDS = ('motor_torque', 'motor_speed', 'pack_current')
ARMS = ('SystemResidual', 'SystemResidual_zero_latent')


class FieldResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        # 2 own channels + Pack voltage/current + Vehicle speed, 9 flags each;
        # one elapsed-time coordinate. Each Motor keeps its own 2 channels.
        self.key, self.value = nn.Linear(46, 32), nn.Linear(46, 32)
        self.query = nn.Linear(3 * width, 32)
        self.output = nn.Sequential(nn.Linear(3 * width + 32 + enc.FEATURE_WIDTH + 1 + n.PATCH_POINTS, 64),
                                    nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.output[-1].weight); nn.init.zeros_(self.output[-1].bias)

    def forward(self, history, times, latent, stats, prediction, phase):
        logits = (self.key(history) * self.query(latent)[:, None]).sum(-1) / math.sqrt(32)
        require(bool(times.any(-1).all()), 'Empty permitted history')
        weight = torch.softmax(logits.masked_fill(~times, float('-inf')), -1)
        pooled = (weight[..., None] * self.value(history)).sum(1)
        return self.output(torch.cat((latent, pooled, stats, prediction[:, None], phase), -1)).squeeze(-1)


class SystemReadout(nn.Module):
    def __init__(self, encoder, models, old_head, use_latent=True):
        super().__init__()
        self.encoder, self.task, self.use_latent = encoder, 'A', use_latent
        self.baseline = enc.FrozenHybridReadout(encoder, 'A', models)
        self.baseline.head.load_state_dict(old_head, strict=True)
        self.baseline.requires_grad_(False).eval()
        self.head = nn.ModuleDict({field: FieldResidual(encoder.width) for field in FIELDS})
        self.head.to(next(encoder.parameters()).device)
        self.ridge_models = models

    def train(self, mode=True):
        super().train(mode); self.baseline.eval()
        return self

    @staticmethod
    def permitted_channels(inputs):
        B, T, E, _ = inputs['x'].shape
        raw = inputs['x'].reshape(B, T, E, n.CHANNELS, n.FLAGS)
        exists = inputs['entity_exists'][:, None, :, None] & inputs['time_exists'][:, :, None, None]
        visible = raw[..., 1].bool() & raw[..., 7].bool() & exists
        pieces = list(raw.unbind(-1))
        for index in (0, 2, 3, 4):
            pieces[index] = torch.where(visible, pieces[index], 0.)
        pieces[1] = visible.to(raw.dtype)
        clean = torch.stack(pieces, -1) * exists[..., None]
        require(bool(torch.isfinite(clean).all()), 'Nonfinite permitted residual inputs')
        return clean

    @staticmethod
    def single_context(value, member, entity_axis):
        require(bool((member.sum(-1) <= 1).all()), 'Expected at most one registered Pack/Vehicle')
        mask = member
        if entity_axis == 2:
            mask = mask[:, None]
        while mask.ndim < value.ndim:
            mask = mask[..., None]
        return torch.where(mask, value, 0.).sum(entity_axis)

    def forward(self, inputs, base=None):
        require(set(inputs) == n.INPUT_KEYS, 'Residual readout accepts permitted inputs only')
        # Capture the same pass used by the frozen base. No second encoder pass.
        captured = []
        hook = self.encoder.neural.register_forward_hook(lambda module, args, state: captured.append(state['encoded']))
        try:
            with torch.no_grad():
                original = self.baseline(inputs, base)['a']
        finally:
            hook.remove()
        require(len(captured) == 1, 'Expected one shared encoder forward')
        latent = captured[0] if self.use_latent else torch.zeros_like(captured[0])
        output = original.clone()
        clean = self.permitted_channels(inputs)
        B, T, E = clean.shape[:3]
        exists, types = inputs['entity_exists'], inputs['entity_type']
        pack, vehicle = (types == n.PACK) & exists, (types == n.VEHICLE) & exists
        pack_history = self.single_context(clean[:, :, :, :2], pack, 2).flatten(-2)
        speed_history = self.single_context(clean[:, :, :, 0], vehicle, 2)
        context_history = torch.cat((pack_history, speed_history), -1)
        ids = enc.field_ids(inputs)
        queries = (clean[..., 5].bool() & exists[:, None, :, None]).any(dim=(-1, -2))
        pad = (-T) % n.PATCH_POINTS
        for query in torch.where(queries.any(0))[0].tolist():
            z = latent[:, (query + pad) // n.PATCH_POINTS]
            zp = self.single_context(z, pack, 1); zv = self.single_context(z, vehicle, 1)
            phi, _ = self.encoder.statistical_state(inputs, query)
            stats = torch.asinh(self.baseline.head.prior.normalize(phi, ids).float())
            for field in FIELDS:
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
                correction = self.head[field](history, inputs['time_exists'][batch_index, :query+1], state,
                    stats[batch_index, entity_index, channel], original[batch_index, query, entity_index, channel].float(), phase)
                output[batch_index, query, entity_index, channel] = original[batch_index, query, entity_index, channel] + correction.double()
        # This assignment path never touches any other field, including cell.
        return {'a': output}


def source_files(ctx):
    require(not ctx.scaler.get('registered_window_budget_used', False), 'This audit requires the original all-source-observation scaler')
    require(ctx.scaler['fit_pool'] == 'source_original_valid_observations_only' and not ctx.scaler['target_statistics_used'], 'Invalid scaler provenance')
    sources = {v for v, role in ctx.roles.items() if role == 'source'}
    require(set(ctx.scaler['source_vehicles']) == sources, 'Scaler source roles differ')
    items = {}
    for row in r.read_csv(ctx.data_dir / 'episodes.csv'):
        if row['vehicle_id'] not in sources:
            continue
        if row['file'] in items:
            require(items[row['file']]['sha256'] == row['sha256'] and items[row['file']]['vehicle_id'] == row['vehicle_id'], 'Ambiguous source archive')
        else:
            items[row['file']] = row
    require(items, 'No source archives to audit')
    return [items[key] for key in sorted(items)]


def audit_episode(ep, protocol):
    """Internal encoding checks; no guessed physical range or unit conversion."""
    multi = 'motor_values' in ep
    if multi:
        require(ep['motor_ids'].ndim == 1, 'Motor identities must be a one-dimensional array')
        ids = [str(v) for v in ep['motor_ids']]
        # Preprocessing registers identities causally. Before the first valid

        # Motor arrays. It contributes no Motor samples, but its Pack samples
        # must still be included in the exact source-scale audit.
        require(len(ids) == len(set(ids)) and all(v.isdigit() and int(v) > 0 for v in ids),
                'Invalid motor identities: ' + repr(ids))
        require(tuple(ep['motor_fields']) == f.MOTOR_FIELDS, 'Motor field order changed')
        expected = (ep['scalar_values'].shape[0], 2 * len(ids))
        require(all(ep['motor_' + suffix].shape == expected for suffix in ('values', 'valid', 'quality')),
                'Motor entity/column count differs: ids=' + repr(ids) + ', expected=' + str(expected))
        require(not ep['scalar_valid'][:, [f.SCALAR_NAMES.index(x) for x in f.MOTOR_FIELDS]].any(), 'Duplicate legacy scalar motor inputs')
    else:
        ids = ['legacy_single_motor']
    parts, summary = {}, {'motor_count': len(ids), 'layout': 'per_motor' if multi else 'legacy_scalar', 'trace_checked': False,
                         'motor_registration': 'none_registered_in_archive' if multi and not ids else 'registered' if multi else 'legacy_single'}
    if multi and 'source_sheet_names' in ep and 'Motor' in ep['source_sheet_names'].tolist():
        for suffix in ('row', 'sheet'):
            key = 'raw_motor_source_' + suffix
            require(key in ep and ep[key].shape == ep['motor_values'].shape, 'Missing motor source trace')
        valid = ep['motor_valid']; rows, sheets = ep['raw_motor_source_row'], ep['raw_motor_source_sheet']
        index = ep['source_sheet_names'].tolist().index('Motor')
        require(bool((rows[valid] >= 1).all() and (sheets[valid] == index).all()), 'Motor trace points to wrong row/sheet')
        # At an event two motor entities cannot claim the same original sheet row.
        for left in range(len(ids)):
            for right in range(left + 1, len(ids)):
                for lc in range(2):
                    for rc in range(2):
                        good = valid[:, 2*left+lc] & valid[:, 2*right+rc]
                        require(not bool((rows[good, 2*left+lc] == rows[good, 2*right+rc]).any()), 'Different motors share one source row')
        summary['trace_checked'] = bool(valid.any())
    for field in FIELDS:
        group = 'motor' if multi and field in f.MOTOR_FIELDS else 'scalar'
        columns = list(range(f.MOTOR_FIELDS.index(field), 2 * len(ids), 2)) if group == 'motor' else [f.SCALAR_NAMES.index(field)]
        values, valid, flags = (ep[group + '_' + suffix][:, columns] for suffix in ('values', 'valid', 'quality'))
        require(values.shape == valid.shape == flags.shape and np.array_equal(valid, np.isfinite(values) & (flags == 0)), 'Legal flags inconsistent: ' + field)
        spec = protocol['fields'][field]
        require(np.isfinite(spec['scale']) and spec['scale'] != 0 and np.isfinite(spec['offset']), 'Invalid protocol affine conversion')
        for code in spec.get('invalid_codes', []) + spec.get('special_code_candidates', []):
            converted = np.float32(code) * np.float32(spec['scale']) + np.float32(spec['offset'])
            require(not bool((valid & np.isclose(values, converted, rtol=0, atol=1e-5 * abs(spec['scale']))).any()), 'Excluded code is marked legal: ' + field)
        bounds = spec.get('encoding_range')
        if bounds is not None:
            require(spec.get('unit_verified'), 'Unverified physical range')
            lo, hi = sorted(np.asarray(bounds) * spec['scale'] + spec['offset'])
            tolerance = max(abs(lo), abs(hi), 1.) * np.finfo(np.float32).eps * 4
            require(bool(((values[valid] >= lo-tolerance) & (values[valid] <= hi+tolerance)).all()), 'Out-of-range legal observation: ' + field)
        parts[field] = values[valid].astype(np.float32)
        summary[field] = dict(valid=int(valid.sum()), excluded=int(valid.size-valid.sum()),
            zero_fraction=float((parts[field] == 0).mean()) if valid.any() else None,
            minimum=float(parts[field].min()) if valid.any() else None, maximum=float(parts[field].max()) if valid.any() else None)
    return parts, summary


def source_audit(ctx, files, out, digest, progress):
    path, anchor = out / 'source_system_audit.json', out / 'source_system_audit_state.json'
    if anchor.exists():
        state = b.read_json(anchor)
        require(state['config_sha256'] == digest and f.sha256(path) == state['sha256'], 'Source audit changed')
        report = b.read_json(path)
        require(report['source_files'] == [{k: x[k] for k in ('file', 'sha256', 'vehicle_id')} for x in files], 'Source audit inventory differs')
        progress.update('audit', len(files) + len(FIELDS), 'verified completed source audit')
        return report
    totals, layout, rows = Counter(), Counter(), []
    with tempfile.TemporaryDirectory(prefix='source_audit_', dir=out) as scratch:
        scratch = Path(scratch)
        with contextlib.ExitStack() as stack:
            sinks = {field: stack.enter_context((scratch / (field + '.bin')).open('wb')) for field in FIELDS}
            for number, record in enumerate(files, 1):
                archive = ctx.archives.verify(record)
                with np.load(archive, allow_pickle=False) as stored:
                    # Read each required compressed member once; do not load
                    # Cell/Probe arrays for a three-system-field source audit.
                    needed = ('scalar_values', 'scalar_valid', 'scalar_quality', 'motor_values', 'motor_valid',
                              'motor_quality', 'motor_ids', 'motor_fields', 'source_sheet_names',
                              'raw_motor_source_row', 'raw_motor_source_sheet')
                    episode = {key: stored[key] for key in needed if key in stored}
                    try:
                        parts, info = audit_episode(episode, ctx.protocol)
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        detail = dict(vehicle_id=record['vehicle_id'], file=record['file'], archive_number=number,
                            motor_ids=episode['motor_ids'].tolist() if 'motor_ids' in episode else None,
                            motor_shapes={key: list(episode[key].shape) for key in ('motor_values', 'motor_valid', 'motor_quality') if key in episode},
                            reason=str(exc), source_modified=False)
                        f.atomic_json(out / 'source_archive_failure.json', detail)
                        raise ValueError(str(exc) + '; vehicle=' + record['vehicle_id'] + '; archive=' + record['file']
                                         + '; see source_archive_failure.json') from exc
                for field, values in parts.items():
                    values.tofile(sinks[field]); totals[field] += len(values)
                layout[(info['layout'], info['motor_count'])] += 1
                rows.append(dict(vehicle_id=record['vehicle_id'], file=record['file'], **info))
                progress.update('audit', number, 'source archive ' + str(number) + '/' + str(len(files)))
        scales = {}
        for number, field in enumerate(FIELDS, 1):
            expected = ctx.scaler['fields'][field]
            require(totals[field] > 0 and totals[field] == expected['count'], 'Source scale observation count differs: ' + field)
            disk = np.memmap(scratch / (field + '.bin'), mode='r+', dtype=np.float32, shape=(totals[field],))
            spec = ctx.protocol['fields'][field]
            if spec.get('resolution') is not None:
                require(spec.get('unit_verified'), 'Unverified resolution override')
            observed = f.stats_from_values(disk, spec.get('resolution'))
            disk.flush(); del disk
            for key in ('count', 'center', 'scale', 'iqr', 'numeric_floor', 'available', 'constant', 'resolution', 'resolution_status'):
                a, b0 = observed.get(key), expected.get(key)
                ok = math.isclose(a, b0, rel_tol=1e-6, abs_tol=1e-7) if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b0, (int, float)) else a == b0
                require(ok, 'Recomputed source scale differs: ' + field + '/' + key)
            require(observed['available'] and math.isfinite(observed['scale']) and observed['scale'] > 0, 'Unavailable system scale')
            scales[field] = dict(original=expected, recomputed=observed, protocol=spec,
                iqr_fallback=observed['iqr'] <= observed['numeric_floor'])
            progress.update('audit', len(files) + number, 'exact source scale verified: ' + field)
    pending_units = [field for field in FIELDS if not ctx.protocol['fields'][field].get('unit_verified', False)]
    report = dict(status='passed_internal_consistency', physical_units_verified=not pending_units,
        fields_with_unverified_units=pending_units, scaler_sha256=f.sha256(ctx.scaler_file),
        source_files=[{k: x[k] for k in ('file', 'sha256', 'vehicle_id')} for x in files],
        scales=scales, archives=rows, layouts=[dict(layout=k[0], motor_count=k[1], archives=v) for k, v in sorted(layout.items())],
        data_modified=False, source_scale_refitted_for_training=False, target_read=False,
        boundary='Internal archive/schema/declared-protocol checks, not independent physical-unit or raw-XLSX certification')
    f.atomic_json(path, report); f.atomic_json(anchor, dict(config_sha256=digest, sha256=f.sha256(path)))
    return report


class Progress(fusion.Progress):
    def __init__(self, steps, vehicles, files, stream=None):
        super().__init__(steps, vehicles, stream)
        self.limits = {'audit': files + len(FIELDS), **{a+':'+phase: count for a in ARMS for phase, count in (('head', steps), ('validation', vehicles))}, 'finalize': 1}
        self.done = dict.fromkeys(self.limits, 0); self.arm = ARMS[0]

    def update(self, phase, count, detail=''):
        cp.Progress.update(self, phase if phase in ('audit', 'finalize') or ':' in phase else self.arm+':'+phase, count, detail)


@torch.no_grad()
def source_probe(path, model, examples, token):
    anchor = path.with_name(path.stem + '_state.json')
    if anchor.exists():
        state = b.read_json(anchor)
        require(state['token'] == token and state['sha256'] == f.sha256(path), 'Source probe changed')
        return b.read_json(path)
    device = next(model.parameters()).device
    rows = []; model.eval()
    for example in examples:
        inputs, targets, past = st.collate([example]); inputs = n.to_device(inputs, device)
        actual = model(inputs)['a']; old = model.baseline(inputs)['a']
        ids = enc.field_ids(inputs)
        selected = torch.zeros_like(ids, dtype=torch.bool)
        for field in FIELDS:
            selected |= ids == n.FIELD_ID[field]
        protected = (~selected)[:, None].expand_as(actual)
        require(torch.equal(actual[protected], old[protected]), 'Protected field prediction changed')
        use = model.use_latent; model.use_latent = False
        try:
            ablated = model(inputs)['a']
        finally:
            model.use_latent = use
        mask = targets['a_mask'].to(device)
        rows.append(dict(vehicle_id=example['audit']['vehicle_id'], window_id=example['audit']['window_id'],
            maximum_new_residual=float((actual-old)[mask].abs().max()),
            maximum_residual_latent_zero_change=float((actual-ablated)[mask].abs().max()), protected_fields_exact=True))
    result = dict(token=token, rows=rows, scope='source_output_connectivity_not_validation_gain',
        original_linear_head_preserved=True, latent_ablation_applies_only_to_new_branches=True)
    f.atomic_json(path, result); f.atomic_json(anchor, dict(token=token, sha256=f.sha256(path)))
    return result


def task_api(wrapper, models, old_head, use_latent, evaluator, source, reference, examples):
    def factory(encoder, task):
        require(task == 'A', 'Only A is permitted')
        return SystemReadout(encoder, models, old_head, use_latent)
    def evaluate(model, task, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        out = folder / 'validation' / phase; out.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=phase))
        source_probe(out / 'source_probe.json', model, examples, token)
        if phase == 'zero':
            record = reuse_linear(source, reference, model, weight_sha, encoder_sha, folder, digest, ctx)
        else:
            record = evaluator(model, task, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references)
        path = folder / record['path']; report = b.read_json(path)
        report['files'].update({name: f.sha256(out / name) for name in ('source_probe.json', 'source_probe_state.json')})
        f.atomic_json(path, report)
        return dict(path=record['path'], sha256=f.sha256(path))
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=wrapper.load_encoder_payload,
        encoder_digest=wrapper.encoder_digest, FrozenTaskReadout=factory))
    return base.seeds.le.make_api(sys.modules[__name__], dict(st=shared, evaluate=evaluate))


def reuse_linear(source, reference, model, weight_sha, encoder_sha, folder, digest, ctx):
    require(all(not bool(p.count_nonzero()) for branch in model.head.values() for p in branch.output[-1].parameters()), 'Nonzero initial residual')
    original = source / reference['evaluations']['final']['path']
    old = transfer.verify_validation(source, reference['evaluations']['final'], ctx.archives)
    require(old['head_sha256'] == reference['head_checkpoint_sha256'] and old['encoder_sha256'] == encoder_sha, 'Base evaluation mismatch')
    saved = torch.load(source / reference['head_checkpoint'], map_location='cpu', weights_only=True)
    base.reuse.equal_state(model.baseline.head.state_dict(), saved['head'], 'Frozen base head changed')
    out = folder / 'validation/zero'; out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task='A', stage='zero'))
    path = out / 'validation_report.json'
    if path.exists():
        record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
        checked = transfer.verify_validation(folder, record, ctx.archives)
        require(checked['token'] == token and checked['stage'] == 'zero', 'Zero reuse context differs')
        return record
    files = {name: old['files'][name] for name in ('validation_summary.csv', 'validation_per_vehicle.csv', 'validation_coverage.csv')}
    for name, sha in files.items():
        base.copy_bound(original.parent / name, out / name, sha)
    records = []
    for item in old['vehicle_records']:
        base.copy_bound(original.parent / item['record'], out / item['record'], item['record_sha256'])
        state = b.read_json(original.parent / item['state']); state['token'] = token
        f.atomic_json(out / item['state'], state); records.append(dict(item, state_sha256=f.sha256(out / item['state'])))
    report = dict(old, stage='zero', token=token, head_sha256=weight_sha, vehicle_records=records, files=files,
        original_validation_report_sha256=f.sha256(original), zero_result_reused=True, newly_evaluated=False,
        initial_prediction='frozen_trained_linear_head_plus_zero_residual', elapsed_seconds_this_completed_validation_attempt=0.)
    f.atomic_json(path, report)
    return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))


def run(args):
    with cp.checking('Authenticate original linear head, encoder and source-only audit inventory'):
        root, oldcfg, inherited, ctx, plan, entries, source, payload, wrapper = fusion.authenticate(args)
        original_job = entries['Linear_same_encoder']['job']
        files = source_files(ctx)
        config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], fusion, cp, enc), dict(
            parent_dir=str(root), parent_config_sha256=b.canonical_hash(oldcfg),
            selection_sha256=b.canonical_hash(plan), arms=list(ARMS), tasks=['A'], residual_fields=list(FIELDS),
            frozen_linear_head_sha256=original_job['head_checkpoint_sha256'], encoder_frozen=True,
            source_files_sha256=b.canonical_hash([{k: x[k] for k in ('file', 'sha256', 'vehicle_id')} for x in files]),
            audit='exact_source_scales_declared_legality_motor_mapping_before_training',
            new_pretrain_updates=0, source_scale_refitted=False, loss='original_field_balanced_huber',
            initialization='frozen_trained_linear_plus_zero_system_residual',
            control='zero_new_branch_latent_only_base_and_visible_history_unchanged',
            same_allocated_head_capacity=True, same_effective_capacity=False,
            training_roles=['source'], evaluation_roles=['validation'], target_used=False, pilot_only=True, confirmatory_result=False))
        for key in control.BINDINGS + control.RUNTIME:
            require(config[key] == oldcfg[key], 'Data/runtime/head budget changed: ' + key)
        for name, sha in oldcfg['code_sha256'].items():
            require(name not in config['code_sha256'] or config['code_sha256'][name] == sha, 'Frozen code conflict')
            config['code_sha256'][name] = sha
        digest = b.canonical_hash(config)
    progress = Progress(inherited.steps, len(plan['tasks']['A']), len(files))
    with rt.run_directory(ctx, inherited, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
            if done is not None:
                progress.done = dict(progress.limits); progress.update('finalize', 1, 'verified complete')
                print((out / 'summary_report.txt').read_text(encoding='utf-8'), end=''); return done
            f.atomic_json(out / (PREFIX+'_status.json'), dict(status='auditing_before_training', completion_expected=False))
            f.atomic_json(out / 'pilot_selection.json', plan)
            audit = source_audit(ctx, files, out, digest, progress)
            print('[AUDIT] Internal consistency passed; unverified physical units: ' + str(audit['fields_with_unverified_units']), flush=True)
            if args.audit_only:
                f.atomic_json(out / (PREFIX+'_status.json'), dict(status='audit_complete_training_not_started', completion_expected=False))
                print('[AUDIT COMPLETE] Training not started. Repeat without --audit-only to train.', flush=True)
                return audit
            saved = torch.load(source / original_job['head_checkpoint'], map_location='cpu', weights_only=True)
            models = base.reuse.ranker.models_from_head(saved['head'])
            logs = r.read_csv(source / 'training_log.csv')
            require(len(logs) == inherited.steps, 'Original head budget differs')
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings,
                ctx.qualified, ctx.train_settings['example_cache_mib'] * 2**20)
            examples = base.temporal.fixed_examples(dataset, 'A')
            references = validation.references(source, original_job['evaluations']['final'])
            ledger = []
            for arm in ARMS:
                progress.arm = arm
                arm_root = out / arm; arm_root.mkdir(exist_ok=True)
                base.copy_bound(root / 'P/encoder.pt', arm_root / 'encoder.pt', original_job['encoder_sha256'])
                base.copy_bound(source / original_job['head_checkpoint'], arm_root / 'fixed_linear_head.pt', original_job['head_checkpoint_sha256'])
                identity = dict(encoder_file='encoder.pt', encoder_sha256=original_job['encoder_sha256'], encoder_digest=payload['encoder_digest'])
                folder = arm_root / 'statistics_neural_A'
                fusion.restore_progress(folder, digest, progress, identity, ctx, plan)
                api = task_api(wrapper, models, saved['head'], arm == ARMS[0], validation.evaluator('A', plan, ctx), source, original_job, examples)
                dataset.bind('A', logs, config['settings'])
                with contextlib.closing(sqlite3.connect((ctx.baseline_dir / 'index.sqlite').as_uri()+'?mode=ro', uri=True)) as connection:
                    with contextlib.redirect_stdout(progress):
                        job = api.train_job('statistics_neural', 'A', dataset, arm_root, digest, ctx, config['settings'], identity, payload, connection, references)
                base.seeds.source_log_check(r.read_csv(folder / 'training_log.csv'), logs)
                evaluated = transfer.verify_validation(folder, job['evaluations']['final'], ctx.archives)
                progress.update('head', inherited.steps); progress.update('validation', len(plan['tasks']['A']))
                entries[arm] = dict(label=arm, root=arm_root, job=job, reused=False)
                ledger.append(dict(arm=arm, task='A', updates=job['completed_optimizer_updates'], residual_parameters=job['trainable_parameter_count'],
                    frozen_original_head_parameters=4722, train_seconds=job['train_seconds_excluding_validation'],
                    validation_seconds=evaluated['elapsed_seconds_this_completed_validation_attempt']))
            base.reuse.equal_state(torch.load(out / ARMS[0] / 'statistics_neural_A/head_000000.pt', map_location='cpu', weights_only=True)['head'],
                torch.load(out / ARMS[1] / 'statistics_neural_A/head_000000.pt', map_location='cpu', weights_only=True)['head'], 'Matched initial branches differ')
            require(ledger[0]['residual_parameters'] == ledger[1]['residual_parameters'], 'Matched capacity differs')
            summary = base.seeds.le.make_api(cp, dict(LABEL=ARMS[0])).aggregate(out, entries, source / 'validation/zero')
            protected = [row for row in r.read_csv(out / 'comparison_fields.csv') if row['comparison'] in (ARMS[0]+'_vs_Linear_same_encoder', ARMS[0]+'_vs_'+ARMS[1])
                         and row['common_qualified'] == 'True' and row['field'] not in FIELDS]
            require(protected and all(float(row['P']) == float(row['R']) for row in protected), 'Protected validation field changed')
            f.atomic_json(out / 'protected_fields_check.json', dict(checked_vehicle_field_scope_rows=len(protected), exact=True, fields=sorted({row['field'] for row in protected})))
            train.atomic_csv(out / 'resource_ledger.csv', ledger)
            report = dict(status=STATUS, config=config, config_sha256=digest, jobs=[dict(e, root=str(e['root'])) for e in entries.values()],
                tasks=['A'], new_pretrain_updates=0, new_head_updates=2*inherited.steps, encoder_unchanged=True,
                original_linear_head_unchanged=True, protected_fields_exact=True, source_audit_passed=True,
                physical_units_verified=audit['physical_units_verified'], pilot_only=True, target_used=False, original_results_modified=False)
            lines = ['SYSTEM_RESIDUAL_A_PILOT', 'status='+STATUS, 'seed=17;pilot_only=True;tasks=A;encoder_and_original_linear_head_frozen=True',
                'new_pretrain_updates=0;new_head_updates='+str(report['new_head_updates']),
                'source_audit=passed_internal_consistency;physical_units_verified='+str(audit['physical_units_verified']),
                'RESULT task comparison metric vehicles left right benefit lower upper']
            for row in summary:
                if row['scope'] == 'shared_statistical':
                    lines.append('RESULT '+' '.join(str(row[k]) for k in ('task','comparison','metric','vehicles_scored','left_macro','right_macro','benefit','vehicle_interval_lower','vehicle_interval_upper')))
            lines += ['protected_fields_exact=True;residual_fields=motor_torque,motor_speed,pack_current',
                'latent_zero_control_applies_to_new_branches_only;not_random_encoder_control',
                'vehicle_intervals_conditional_on_seed17_fixed_pilot;not_full_validation;not_ABC_result', 'END_SYSTEM_RESIDUAL_A_PILOT']
            (out / 'summary_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
            rt.write_completed(out, PREFIX, report); progress.update('finalize', 1, 'report and hashes committed')
            print('\n'.join(lines), flush=True); return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc); raise


def load_readout(root, arm='SystemResidual', device='cpu'):
    root = Path(root).resolve()
    report = control.completed_input(root, PREFIX, STATUS); control.check_code(report['config'])
    require(arm in ARMS, 'Unknown arm')
    folder = root / arm
    payload = torch.load(folder / 'encoder.pt', map_location='cpu', weights_only=True)
    version = payload['base_payload']['version']
    variant = cp.PEER_VARIANT if version == cp.PEER_VARIANT.version else hierarchy.VARIANTS['H2res']
    encoder = variant.wrapper_api().load_encoder_payload(payload, device)
    old = torch.load(folder / 'fixed_linear_head.pt', map_location='cpu', weights_only=True)['head']
    model = SystemReadout(encoder, base.reuse.ranker.models_from_head(old), old, arm == ARMS[0]).to(device)
    job = next(e['job'] for e in report['jobs'] if e['label'] == arm)
    model.head.load_state_dict(torch.load(folder / 'statistics_neural_A' / job['head_checkpoint'], map_location=device, weights_only=True)['head'])
    return model.requires_grad_(False).eval()


def train_job(architecture, task, dataset, out, digest, ctx, settings, encoder_info, payload, connection, references):
    folder = out / (architecture + "_" + task)
    folder.mkdir(exist_ok=True)
    completed_report, saved = None, None
    if (folder / "state.json").exists():
        completed_report, saved, state = transfer.verify_job(folder, digest, settings["steps"], encoder_info, ctx)
        if completed_report is not None:
            print("Reuse completed frozen task " + folder.name, flush=True)
            return completed_report
    else:
        require(not (folder / "job_report.json").exists() and not list(folder.glob("validation/*/validation_report.json")), "Completed task state missing; cannot rebuild")
    torch.manual_seed(settings["seed"])
    if ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    model = st.FrozenTaskReadout(st.load_encoder_payload(payload, ctx.device), task).to(ctx.device)
    before = st.encoder_digest(model.encoder)
    fixed_head = {k: v.detach().clone() for k, v in model.baseline.head.state_dict().items()}
    require(before == encoder_info["encoder_digest"], "Loaded encoder digest differs")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    completed, logs, evaluations, seconds = 0, [], {}, 0.
    if saved is not None:
        model.head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng_cpu"].cpu())
        if ctx.device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        completed, logs, seconds, evaluations = saved["completed_steps"], saved["logs"], saved["train_seconds"], state["evaluations"]
        require(0 <= completed <= settings["steps"], "Invalid saved task step")
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)

    def commit(step):
        require(st.encoder_digest(model.encoder) == before, "Frozen shared encoder changed")
        fusion.base.reuse.equal_state(fixed_head, model.baseline.head.state_dict(), "Frozen linear head changed")
        name = f"head_{step:06d}.pt"
        fusion.p.atomic_torch(folder / name, {"config_sha256": digest, "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
            "encoder_digest": before, "head": model.head.state_dict(), "optimizer": optimizer.state_dict(), "completed_steps": step, "logs": logs,
            "train_seconds": seconds, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if ctx.device.type == "cuda" else []})
        state = {"config_sha256": digest, "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
                 "completed_steps": step, "checkpoint_file": name, "checkpoint_sha256": f.sha256(folder / name), "evaluations": evaluations}
        f.atomic_json(folder / "state.json", state)
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)
        for path in folder.glob("head_*.pt"):
            if path.name not in {name, "head_000000.pt"}:
                path.unlink()
        return state

    state = b.read_json(folder / "state.json") if (folder / "state.json").exists() else commit(0)
    if "zero" not in evaluations:
        require(completed == 0, "Missing initial task evaluation after updates")
        evaluations["zero"] = evaluate(model, task, "zero", state["checkpoint_sha256"], encoder_info["encoder_sha256"], folder, digest, ctx, connection, settings, references)
        state["evaluations"] = evaluations
        f.atomic_json(folder / "state.json", state)
    model.train()
    for step in range(completed, settings["steps"]):
        begin = time.perf_counter()
        lr = train.learning_rate(step + 1, settings["steps"], settings["learning_rate"], settings["warmup_fraction"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value, elements, tokens = 0., 0, 0
        fields, cars, order = Counter(), Counter(), []
        field_mae, field_huber, field_windows = Counter(), Counter(), Counter()
        for micro in range(settings["accumulation"]):
            examples = dataset.sample(task, step * settings["accumulation"] + micro, settings["batch_size"])
            for example in examples:
                cars[example["audit"]["vehicle_id"]] += 1
                order.append((example["audit"]["vehicle_id"], example["audit"]["window_id"]))
                if task == "C":
                    fields["low_voltage_ranking"] += int(example["targets"]["c_mask"].sum())
                else:
                    mask, ids = example["targets"][task.lower() + "_mask"], example["targets"]["field_index"]
                    if task == "A":
                        ids = ids[None].expand(mask.shape[0], -1, -1)
                    for field in torch.unique(ids[mask]):
                        fields[n.FIELDS[int(field)]] += int((mask & (ids == field)).sum())
            inputs, target, base = st.collate(examples)
            tokens += train.effective_tokens(inputs)
            output = model(n.to_device(inputs, ctx.device), base.to(ctx.device))
            loss, count = n.supervised_loss(output, n.to_device(target, ctx.device))
            require(loss is not None and bool(torch.isfinite(loss)) and count > 0, "No finite real source task loss")
            if loss.requires_grad:
                (loss / settings["accumulation"]).backward()
            with torch.no_grad():
                for bi in range(len(examples)):
                    ids = target['field_index'][bi].to(ctx.device)
                    mask = target['a_mask'][bi].to(ctx.device)
                    actual = target['a'][bi].to(ctx.device)
                    for fid in torch.unique(ids[mask.any(0)]):
                        name = n.FIELDS[int(fid)]
                        chosen = mask & (ids == fid)[None]
                        error = (output['a'][bi][chosen].float() - actual[chosen]).abs()
                        field_mae[name] += float(error.mean())
                        field_huber[name] += float(torch.where(error < 1, .5 * error.square(), error - .5).mean())
                        field_windows[name] += 1
            loss_value += float(loss.detach()) / settings["accumulation"]
            elements += count
        norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        require(all(bool(torch.isfinite(value).all()) for value in model.head.parameters()), "Nonfinite task head")
        if ctx.device.type == "cuda":
            torch.cuda.synchronize(ctx.device)
        seconds += time.perf_counter() - begin
        logs.append({"step": step + 1, "task": task, "loss": loss_value, "learning_rate": lr, "real_supervision_elements": elements,
                     "supervision_by_field": dict(fields), "source_window_presentations_by_vehicle": dict(cars), "sample_signature": b.canonical_hash(order),
                     "effective_entity_patch_tokens": tokens, "gradient_norm_before_clip": float(norm),
                     "field_window_mean_mae": {k: field_mae[k] / field_windows[k] for k in field_windows},
                     "field_window_mean_huber": {k: field_huber[k] / field_windows[k] for k in field_windows},
                     "field_supervised_windows": dict(field_windows)})
        if (step + 1) % settings["log_every"] == 0 or step == 0 or step + 1 == settings["steps"]:
            print(f"{folder.name} frozen head {step+1}/{settings['steps']} loss={loss_value:.6f}", flush=True)
        if (step + 1) % settings["checkpoint_every"] == 0 or step + 1 == settings["steps"]:
            state = commit(step + 1)
    if "final" not in evaluations:
        evaluations["final"] = evaluate(model, task, "final", state["checkpoint_sha256"], encoder_info["encoder_sha256"], folder, digest, ctx, connection, settings, references)
        state["evaluations"] = evaluations
        f.atomic_json(folder / "state.json", state)
    after = st.encoder_digest(model.encoder)
    require(before == after, "Frozen shared encoder changed")
    report = {"status": "complete_shared_task_head", "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
              "encoder_digest_before": before, "encoder_digest_after": after, "encoder_frozen": True, "completed_optimizer_updates": settings["steps"],
              "trainable_parameter_count": sum(value.numel() for value in model.head.parameters()), "head_checkpoint": state["checkpoint_file"], "head_checkpoint_sha256": state["checkpoint_sha256"],
              "unique_source_vehicles": len(dataset.pools[task]), "unique_source_windows": sum(len(rows) for rows in dataset.pools[task].values()),
              "train_seconds_excluding_validation": seconds, "initialization": "frozen_trained_linear_plus_zero_system_residual", "evaluations": evaluations,
              "primary_result": "fixed_final_update_checkpoint", "files": {"training_log.csv": f.sha256(folder / "training_log.csv")}}
    f.atomic_json(folder / "job_report.json", report)
    state["job_report_sha256"] = f.sha256(folder / "job_report.json")
    f.atomic_json(folder / "state.json", state)
    return report


def self_test():
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    import test_a_budget as long_run
    import test_neural_pipeline as nf
    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root = fixture.ComponentHierarchyCampaignTests.root
            with contextlib.redirect_stdout(io.StringIO()):
                long_run.run(SimpleNamespace(hierarchy_dir=cls.root/'hierarchy', output_dir=cls.root/'long', pretrain_steps=4, device='cpu', resume=True))
            cls.before = {p: f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
            cls.calls = []; evaluate, verify = validation.evaluator, base.d.Archives.verify
            def guard(task, *a, **kw):
                cls.calls.append(task)
                if task != 'A': raise AssertionError('Only A')
                return evaluate(task, *a, **kw)
            def archive_guard(archives, ep):
                if ep['vehicle_id'] == '1 (3)': raise AssertionError('Target read')
                return verify(archives, ep)
            with patch.object(validation, 'evaluator', new=guard), patch.object(base.d.Archives, 'verify', new=archive_guard), contextlib.redirect_stdout(io.StringIO()):
                cls.report = run(cls.args('residual'))

        @classmethod
        def args(cls, name):
            return SimpleNamespace(parent_dir=cls.root/'long', output_dir=cls.root/name, device='cpu', resume=True, audit_only=False)

        def model_and_inputs(self, motors=2, trained=False):
            root = self.root/'residual'/ARMS[0]
            encoder = hierarchy.VARIANTS['H2res'].wrapper_api().load_encoder_payload(torch.load(root/'encoder.pt', weights_only=True))
            old = torch.load(root/'fixed_linear_head.pt', weights_only=True)['head']
            model = SystemReadout(encoder, base.reuse.ranker.models_from_head(old), old)
            checkpoint = 'head_000002.pt' if trained else 'head_000000.pt'
            model.head.load_state_dict(torch.load(root/'statistics_neural_A'/checkpoint, weights_only=True)['head'])
            ep = nf.motor_episode(cells=80, motors=motors); row, settings = nf.window(ep)
            example = n.make_example(ep, row, nf.fixtures.scaler(), settings, 'point30_remove')
            return model.eval(), n.collate_examples([example])[0]

        def test_source_scale_exact_and_no_original_changes(self):
            self.assertEqual(self.calls, ['A','A'])
            self.assertEqual((self.report['new_pretrain_updates'],self.report['new_head_updates']), (0,4))
            audit = b.read_json(self.root/'residual/source_system_audit.json')
            self.assertEqual(audit['status'], 'passed_internal_consistency')
            for field in FIELDS:
                self.assertEqual(audit['scales'][field]['original'], audit['scales'][field]['recomputed'])
            for path, sha in self.before.items(): self.assertEqual(f.sha256(path), sha, str(path))
            self.assertTrue(b.read_json(self.root/'residual/protected_fields_check.json')['exact'])
            log = r.read_csv(self.root/'residual'/ARMS[0]/'statistics_neural_A/training_log.csv')
            self.assertIn('field_window_mean_mae',log[0])

        def test_initial_exact_and_protected_after_optimizer(self):
            model, inputs = self.model_and_inputs()
            old_state = {k:v.clone() for k,v in model.baseline.head.state_dict().items()}
            calls = []
            hook = model.encoder.neural.register_forward_hook(lambda m,a,s: calls.append(1))
            actual = model(inputs)['a']; hook.remove()
            self.assertEqual(len(calls),1)
            with torch.no_grad(): original = model.baseline(inputs)['a']
            torch.testing.assert_close(actual, original, atol=0, rtol=0)
            optimizer = torch.optim.AdamW(model.head.parameters(), lr=.001)
            ids = enc.field_ids(inputs)
            selected = torch.zeros_like(ids,dtype=torch.bool)
            for name in FIELDS: selected |= ids == n.FIELD_ID[name]
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                actual = model(inputs)['a']; mask = selected[:,None].expand_as(actual)
                ((actual[mask]-original[mask]-1.)**2).mean().backward(); optimizer.step()
            with torch.no_grad(): changed = model(inputs)['a']
            self.assertGreater(float((changed-original).abs().max()),0)
            torch.testing.assert_close(changed[~mask],original[~mask],atol=0,rtol=0)
            base.reuse.equal_state(old_state,model.baseline.head.state_dict(),'Base mutated')
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.baseline.parameters()))
            for branch in model.head.values():
                self.assertGreater(float(branch.output[0].weight.grad.abs().sum()),0.)

        def test_motor_permutation_hidden_values_padding_and_future(self):
            model, inputs = self.model_and_inputs()
            for branch in model.head.values(): nn.init.constant_(branch.output[-1].weight,.01)
            with torch.no_grad(): expected=model(inputs)['a']
            order=torch.arange(inputs['entity_type'].shape[1]); motors=torch.where(inputs['entity_type'][0]==n.MOTOR)[0];order[motors]=motors.flip(0)
            other={k:v.clone() for k,v in inputs.items()}
            for key in ('entity_type','entity_exists'): other[key]=other[key][:,order]
            other['x']=other['x'][:,:,order]
            with torch.no_grad():torch.testing.assert_close(model(other)['a'],expected[:,:,order],atol=2e-6,rtol=2e-5)
            hidden={k:v.clone() for k,v in inputs.items()}
            raw=hidden['x'].reshape(*hidden['x'].shape[:-1],n.CHANNELS,n.FLAGS)
            raw[...,0][~raw[...,1].bool()]=1e6;raw[...,4][~raw[...,1].bool()]=999.
            with torch.no_grad():torch.testing.assert_close(model(hidden)['a'],expected,atol=0,rtol=0)
            # Padding never becomes a Motor source or actor.
            padded={k:v.clone() for k,v in inputs.items()}
            padded['x']=torch.cat((padded['x'],torch.full_like(padded['x'][:,:,:1],1e5)),2)
            padded['entity_type']=torch.cat((padded['entity_type'],torch.tensor([[n.MOTOR]])),1)
            padded['entity_exists']=torch.cat((padded['entity_exists'],torch.zeros(1,1,dtype=torch.bool)),1)
            with torch.no_grad():torch.testing.assert_close(model(padded)['a'][:,:,:-1],expected,atol=2e-6,rtol=2e-5)

            ep=nf.motor_episode(cells=80,motors=2);row,settings=nf.window(ep)
            alt={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in ep.items()}
            for group in ('scalar','motor','cell','probe'):alt[group+'_values'][31:]=123456.
            example=n.make_example(alt,row,nf.fixtures.scaler(),settings,'point30_remove')
            future=n.collate_examples([example])[0]
            with torch.no_grad():torch.testing.assert_close(model(future)['a'],expected,atol=0,rtol=0)
            with self.assertRaisesRegex(ValueError,'permitted inputs'):model(dict(inputs,labels=torch.zeros(1)))

        def test_prefix_history_and_separate_branches(self):
            model, inputs=self.model_and_inputs()
            for branch in model.head.values():nn.init.constant_(branch.output[-1].weight,.01)
            # Direct branch history pool: a change in own history changes output.
            branch=model.head['motor_torque'];hist=torch.randn(2,5,46,requires_grad=True)
            latent=torch.randn(2,192);stats=torch.randn(2,enc.FEATURE_WIDTH);pred=torch.zeros(2);phase=torch.zeros(2,n.PATCH_POINTS)
            branch(hist,torch.ones(2,5,dtype=torch.bool),latent,stats,pred,phase).sum().backward()
            self.assertGreater(float(hist.grad.abs().sum()),0.)
            self.assertEqual(len(set(id(p) for p in model.head.parameters())),sum(1 for p in model.head.parameters()))
            with torch.no_grad():
                old=model.baseline(inputs)['a']; full=model(inputs)['a'];model.use_latent=False;zero=model(inputs)['a']
                torch.testing.assert_close(model.baseline(inputs)['a'],old,atol=0,rtol=0)
            self.assertGreater(float((full-zero).abs().max()),1e-8)
            # Both single- and multi-motor layouts remain finite.
            single,one=self.model_and_inputs(motors=1)
            self.assertTrue(bool(torch.isfinite(single(one)['a']).all()))

        def test_audit_rejects_bad_scale_codes_and_mapping(self):
            protocol=f.default_protocol();ep=nf.motor_episode()
            audit_episode(ep,protocol)
            traced={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in ep.items()}
            traced['source_sheet_names']=np.array(['Vehicle','Motor'])
            traced['raw_motor_source_row']=np.tile(np.array([2,2,3,3]),(len(ep['motor_values']),1))
            traced['raw_motor_source_sheet']=np.ones_like(traced['raw_motor_source_row'])
            self.assertTrue(audit_episode(traced,protocol)[1]['trace_checked'])
            for fault in ('duplicate','field_order','legacy_duplicate','special','valid_flags','trace'):
                x={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in ep.items()}
                if fault=='duplicate':x['motor_ids'][:]='1'
                elif fault=='field_order':x['motor_fields']=x['motor_fields'][::-1]
                elif fault=='legacy_duplicate':x['scalar_valid'][0,f.SCALAR_NAMES.index('motor_torque')]=True
                elif fault=='special':x['motor_values'][0,1]=65.535
                elif fault=='valid_flags':x['motor_quality'][0,1]=f.SPECIAL
                else:
                    x['source_sheet_names']=np.array(['Vehicle','Motor'])
                    x['raw_motor_source_row']=np.ones_like(x['motor_values'],dtype=np.int64)
                    x['raw_motor_source_sheet']=np.ones_like(x['motor_values'],dtype=np.int64)
                with self.assertRaises(ValueError,msg=fault):audit_episode(x,protocol)
            with contextlib.redirect_stdout(io.StringIO()):
                _,_,_,ctx,_,_,_,_,_=fusion.authenticate(self.args('bad_scale'))
                ctx.scaler=dict(ctx.scaler,fields={k:dict(v) for k,v in ctx.scaler['fields'].items()})
                ctx.scaler['fields']['motor_torque']['scale']*=2
                files=source_files(ctx)
                with tempfile.TemporaryDirectory() as temp,self.assertRaisesRegex(ValueError,'source scale differs'):
                    source_audit(ctx,files,Path(temp),'bad',Progress(2,1,len(files),io.StringIO()))

        def test_audit_only_then_train_and_completed_resume(self):
            args=self.args('audited');args.audit_only=True
            with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer in audit')),contextlib.redirect_stdout(io.StringIO()):
                run(args)
            self.assertFalse((args.output_dir/ARMS[0]).exists())
            args.audit_only=False
            with contextlib.redirect_stdout(io.StringIO()):run(args)
            with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer on completed resume')),contextlib.redirect_stdout(io.StringIO()):
                done=run(args)
            self.assertTrue(done['protected_fields_exact'])
            loaded=load_readout(args.output_dir)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))

        def test_head_validation_and_audit_interruption(self):
            for phase in ('audit','head','validation'):
                hit=[];atomic=f.atomic_json
                def interrupt(path,value):
                    atomic(path,value);path=Path(path)
                    wanted=(path.name=='source_system_audit_state.json') if phase=='audit' else ((path.name=='state.json' and path.parent.name=='statistics_neural_A' and value.get('completed_steps')==1) if phase=='head' else (path.name.endswith('.state.json') and path.parent.name=='final'))
                    if wanted and not hit:hit.append(path);raise KeyboardInterrupt()
                args=self.args('interrupted_'+phase)
                with patch.object(f,'atomic_json',new=interrupt),contextlib.redirect_stdout(io.StringIO()),self.assertRaises(KeyboardInterrupt):run(args)
                self.assertTrue(hit)
                with contextlib.redirect_stdout(io.StringIO()):run(args)
                for arm in ARMS:
                    name=arm+'/statistics_neural_A/head_000002.pt'
                    base.reuse.equal_state(torch.load(self.root/'residual'/name,weights_only=True)['head'],torch.load(args.output_dir/name,weights_only=True)['head'],'Resume differs')

        def test_progress_includes_audit_and_final_commit(self):
            stream=io.StringIO();progress=Progress(1000,12,10,stream)
            progress.update('audit',13)
            for arm in ARMS:
                progress.arm=arm;progress.write('statistics_neural_A frozen head 1000/1000 loss=0.1\n');progress.update('validation',12)
            self.assertNotIn('100.00% 2038/2038',stream.getvalue())
            progress.update('finalize',1);self.assertIn('100.00% 2038/2038',stream.getvalue())

        def test_actual_motor_histories_stay_separate_and_audit_fail_blocks_training(self):
            model,inputs=self.model_and_inputs()
            captured=[]
            handle=model.head['motor_torque'].register_forward_pre_hook(lambda m,a:captured.append(a[0].detach().clone()))
            with torch.no_grad():model(inputs)
            handle.remove()
            self.assertTrue(captured)
            self.assertTrue(any(h.shape[0]==2 and not torch.equal(h[0,:,:18],h[1,:,:18]) for h in captured))
            # Context is shared; each actor's own two channels are distinct.
            for h in captured:
                if h.shape[0]==2:torch.testing.assert_close(h[0,:,18:],h[1,:,18:],atol=0,rtol=0)
            with patch.object(sys.modules[__name__],'source_audit',side_effect=ValueError('audit blocked')),\
                 patch.object(torch.optim,'AdamW',side_effect=AssertionError('Optimizer before passed audit')),\
                 contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(ValueError,'audit blocked'):
                run(self.args('blocked_audit'))

        def test_empty_registered_motor_archive_retains_pack_and_rejects_bad_shapes(self):
            import system_residual as previous
            ep = nf.motor_episode(motors=0)
            protocol = f.default_protocol()
            with self.assertRaisesRegex(ValueError, 'Invalid motor identities'):
                previous.audit_episode(ep, protocol)
            parts, info = audit_episode(ep, protocol)
            self.assertEqual(info['motor_count'], 0)
            self.assertEqual(info['motor_registration'], 'none_registered_in_archive')
            self.assertEqual(len(parts['motor_torque']), 0)
            self.assertEqual(len(parts['motor_speed']), 0)
            self.assertGreater(len(parts['pack_current']), 0)
            for suffix in ('values', 'valid', 'quality'):
                bad = dict(ep)
                bad['motor_' + suffix] = np.zeros((len(ep['scalar_values']), 2), dtype=ep['motor_' + suffix].dtype)
                with self.assertRaisesRegex(ValueError, 'Motor entity/column count differs'):
                    audit_episode(bad, protocol)
            duplicate = dict(ep); duplicate['scalar_valid'] = ep['scalar_valid'].copy()
            duplicate['scalar_valid'][0, f.SCALAR_NAMES.index('motor_torque')] = True
            with self.assertRaisesRegex(ValueError, 'Duplicate legacy'):
                audit_episode(duplicate, protocol)

        def test_mixed_empty_and_multi_motor_source_audit_and_error_context(self):

            # contribute its legal Pack current observations to the scale.
            protocol = f.default_protocol()
            episodes = [nf.motor_episode(motors=0), nf.motor_episode(motors=2)]
            for ep in episodes:
                ep['scalar_values'][:, f.SCALAR_NAMES.index('pack_current')] += np.arange(len(ep['scalar_values']), dtype=np.float32) * .1
            expected_parts = {field: [] for field in FIELDS}
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve(); files = []
                for index, ep in enumerate(episodes):
                    file = str(index) + '.npz'; np.savez_compressed(root/file, **ep)
                    files.append(dict(file=file, sha256=f.sha256(root/file), vehicle_id='source_test'))
                    parts, _ = audit_episode(ep, protocol)
                    for field in FIELDS: expected_parts[field].append(parts[field])
                ctx = SimpleNamespace(protocol=protocol, archives=base.d.Archives(root, 1024), scaler_file=root/'scaler.json',
                    scaler={'fields': {field: f.robust_stats(expected_parts[field]) for field in FIELDS}})
                f.atomic_json(ctx.scaler_file, ctx.scaler)
                audit_out = root/'audit'; audit_out.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    result = source_audit(ctx, files, audit_out, 'mixed', Progress(2,1,2,io.StringIO()))
                self.assertEqual(result['scales']['pack_current']['recomputed']['count'], sum(len(v) for v in expected_parts['pack_current']))
                self.assertEqual([row['motor_count'] for row in result['archives']], [0,2])
                ep = episodes[1]; ep['motor_ids'][:] = '0'
                np.savez_compressed(root/'bad.npz', **ep)
                bad = dict(file='bad.npz', sha256=f.sha256(root/'bad.npz'), vehicle_id='source_bad')
                fail_out=root/'failure';fail_out.mkdir()
                with self.assertRaisesRegex(ValueError, 'vehicle=source_bad; archive=bad.npz'):
                    source_audit(ctx,[bad],fail_out,'bad',Progress(2,1,1,io.StringIO()))
                detail=b.read_json(fail_out/'source_archive_failure.json')
                self.assertEqual(detail['motor_ids'], ['0','0'])
                self.assertEqual(detail['vehicle_id'], 'source_bad')
                self.assertFalse((fail_out/'source_system_audit_state.json').exists())
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--parent-dir',type=Path,help='Completed original linear-head A-budget or CellPeer run; not Fusion')
    cli.add_argument('--output-dir',type=Path,help='New independent experiment output')
    cli.add_argument('--audit-only',action='store_true',help='Audit and stop before any optimizer; same directory can subsequently train')
    cli.add_argument('--device',choices=('cpu','cuda'),help='Must match original runtime; default inherits it')
    cli.add_argument('--resume',action='store_true')
    return cli


if __name__=='__main__':
    cli=parser();args=cli.parse_args()
    if args.self_test:sys.exit(self_test())
    if args.parent_dir is None or args.output_dir is None:cli.error('--parent-dir and --output-dir required unless --self-test')
    try:run(args)
    except (Exception,KeyboardInterrupt) as exc:cli.exit(1,'System residual stopped; checkpoints retained: '+str(exc)+'\n')

