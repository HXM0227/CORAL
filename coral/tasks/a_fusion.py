#!/usr/bin/env python3
"""A fusion."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import io
import sqlite3
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import cell_peer as cp
import ridge_encoder as enc
import training_checks as p

base, hierarchy, validation = cp.base, cp.hierarchy, cp.validation
f, b, r, rt, st = cp.f, cp.b, cp.r, cp.rt, cp.st
train, transfer, control, require, n = cp.train, cp.transfer, cp.control, cp.require, hierarchy.n
VERSION, PREFIX, STATUS = 'CORAL-A-fusion', 'a_fusion', 'complete_A_fusion_pilot'
ARMS = ('Fusion', 'Fusion_zero_latent')


class FusionReadout(enc.FrozenHybridReadout):
    """Ridge + original linear corrections + field-conditioned nonlinear fusion.

No trainable backbone. New inputs are functions of the same shared state.
Statistics use the original permitted query prefix. Patch indexing is unchanged.
"""
    def __init__(self, encoder, models, use_latent=True):
        super().__init__(encoder, 'A', models, True)
        self.use_latent, self.ridge_models = use_latent, models
        self.head.field_embedding = nn.Embedding(len(n.FIELDS), 8)
        self.head.fusion = nn.Sequential(
            nn.Linear(2 * encoder.width + enc.FEATURE_WIDTH + 8 + n.PATCH_POINTS, 64),
            nn.GELU(), nn.Linear(64, 1))
        # Hidden layers must not all start at zero: that would block learning.
        # Zero only the output layer, retaining exact source Ridge at step zero.
        nn.init.zeros_(self.head.fusion[-1].weight)
        nn.init.zeros_(self.head.fusion[-1].bias)
        self.head.to(next(encoder.parameters()).device)

    @staticmethod
    def relative_state(z, types, exists):
        result = torch.zeros_like(z)
        for kind in range(5):
            member = (types == kind) & exists
            mean = (z * member[..., None]).sum(1) / member.sum(1).clamp(min=1)[:, None]
            result = result + (z - mean[:, None]) * member[..., None]
        return result

    def forward(self, inputs, base=None):
        require(set(inputs) == n.INPUT_KEYS, 'Fusion accepts permitted inputs only')
        ids, exists = enc.field_ids(inputs), inputs['entity_exists']
        B, T, E, _ = inputs['x'].shape
        with torch.no_grad():
            latent = self.encoder.neural(inputs)['encoded']
        if not self.use_latent:
            latent = torch.zeros_like(latent)
        pad = (-T) % n.PATCH_POINTS
        linear = self.head.neural(latent).reshape(B, -1, E, n.PATCH_POINTS, n.CHANNELS)
        linear = linear.permute(0, 1, 3, 2, 4).reshape(B, -1, E, n.CHANNELS)[:, pad:]
        output = torch.zeros(B, T, E, n.CHANNELS, device=latent.device, dtype=torch.float64)
        raw = inputs['x'].reshape(B, T, E, n.CHANNELS, n.FLAGS)
        queries = (raw[..., 5].bool() & exists[:, None, :, None]).any(dim=(-1, -2))
        fields = self.head.field_embedding(ids.clamp(min=0))
        for query in torch.where(queries.any(0))[0].tolist():
            phi, mean = self.encoder.statistical_state(inputs, query)
            # Source scaling is immutable; asinh limits extremes without fitting

            stats = torch.asinh(self.head.prior.normalize(phi, ids).float())
            z = latent[:, (query + pad) // n.PATCH_POINTS]
            relative = self.relative_state(z, inputs['entity_type'], exists)
            phase = torch.nn.functional.one_hot(torch.tensor((query + pad) % n.PATCH_POINTS,
                device=z.device), n.PATCH_POINTS).to(z.dtype).expand(B, E, n.CHANNELS, -1)
            features = torch.cat((z[:, :, None].expand(-1, -1, n.CHANNELS, -1),
                relative[:, :, None].expand(-1, -1, n.CHANNELS, -1), stats, fields, phase), -1)
            fused = self.head.fusion(features).squeeze(-1)
            correction = self.head.statistical_correction(phi, ids) + linear[:, query] + fused
            prediction = self.head.prior.predict(phi, mean, ids) + correction.double()
            output[:, query] = torch.where(queries[:, query, None, None] & exists[..., None], prediction, 0.)
        return {'a': output}

    def assert_zero_correction(self, initial):
        for name in ('stat_weight', 'stat_bias', 'neural.weight', 'neural.bias'):
            require(not bool(torch.count_nonzero(self.head.state_dict()[name])), 'Nonzero linear initialization')
        require(all(not bool(torch.count_nonzero(x)) for x in self.head.fusion[-1].parameters()), 'Nonzero fusion output')
        prior = {k: v for k, v in self.head.state_dict().items() if k.startswith('prior.')}
        base.reuse.equal_state(prior, {k: v for k, v in initial['head'].items() if k.startswith('prior.')}, 'Source priors changed')


class Progress(cp.Progress):
    def __init__(self, steps, vehicles, stream=None):
        super().__init__(0, steps, vehicles, stream)
        self.limits = {a + ':' + phase: count for a in ARMS for phase, count in (('head', steps), ('validation', vehicles))}
        self.limits['finalize'] = 1
        self.done = dict.fromkeys(self.limits, 0)
        self.arm = ARMS[0]

    def update(self, phase, count, detail=''):
        super().update(phase if ':' in phase or phase == 'finalize' else self.arm + ':' + phase, count, detail)

    def write(self, text):
        # Base parser checks the active stage length before invoking update.
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            phase = 'head' if ' frozen head ' in line else 'validation' if ' final validation ' in line else None
            match = cp.re.search(r' (\d+)/(\d+)(?: |$)', line)
            if phase and match:
                require(int(match[2]) == self.limits[self.arm + ':' + phase], 'Stage length changed')
                self.update(phase, int(match[1]), line[match.end():])
            elif line:
                self.stream.write(line + '\n'); self.stream.flush()
        return len(text)


def authenticate(args):
    root = args.parent_dir.resolve()
    candidates = [('a_budget', 'complete_A_budget_pilot', 'H2res_P_long', hierarchy.VARIANTS['H2res']),
                  ('cell_peer', 'complete_cell_peer_A_pilot', 'CellPeer_P', cp.PEER_VARIANT)]
    found = [x for x in candidates if (root / (x[0] + '_config.json')).exists()]
    require(len(found) == 1, 'Expected a completed A-budget or CellPeer parent')
    prefix, status, label, variant = found[0]
    report = control.completed_input(root, prefix, status)
    cfg = report['config']; control.check_code(cfg)
    inherited_args = SimpleNamespace(hierarchy_dir=Path(cfg['parent_hierarchy_dir']), output_dir=args.output_dir,
                                    device=args.device, resume=args.resume)
    _, oldcfg, _, inherited, ctx, _, plan, entries = cp.parent_run(inherited_args)
    require(root != ctx.output_dir and root not in ctx.output_dir.parents and ctx.output_dir not in root.parents,
            'Output overlaps parent')
    require(b.canonical_hash(plan) == cfg['selection_sha256'] and b.read_json(root / 'pilot_selection.json') == plan,
            'Parent selection changed')
    require(all(cfg[k] == oldcfg[k] for k in control.BINDINGS + control.RUNTIME), 'Parent runtime/data differs')
    entry = next(e for e in report['jobs'] if e['label'] == label and e['job']['task'] == 'A')
    folder = root / 'P/statistics_neural_A'
    job = entry['job']
    require(f.sha256(folder / job['head_checkpoint']) == job['head_checkpoint_sha256'], 'Reference head SHA changed')
    evaluated = transfer.verify_validation(folder, job['evaluations']['final'], ctx.archives)
    require(evaluated['selection_sha256'] == cfg['selection_sha256'], 'Reference selection changed')
    payload_path = root / 'P/encoder.pt'
    require(f.sha256(payload_path) == job['encoder_sha256'], 'Parent encoder SHA changed')
    payload = torch.load(payload_path, weights_only=True, map_location='cpu')
    wrapper = variant.wrapper_api()
    require(wrapper.encoder_digest(wrapper.load_encoder_payload(payload)) == payload['encoder_digest'], 'Parent encoder digest differs')
    entries['Linear_same_encoder'] = dict(label='Linear_same_encoder', root=root / 'P', job=job, reused=True)
    return root, cfg, inherited, ctx, plan, entries, folder, payload, wrapper


def restore_progress(folder, digest, progress, identity, ctx, plan):
    if not (folder / 'state.json').exists():
        return
    _, saved, state = transfer.verify_job(folder, digest, progress.limits[progress.arm + ':head'], identity, ctx)
    progress.update('head', saved['completed_steps'], 'verified checkpoint')
    token = b.canonical_hash(dict(config=digest, head=state['checkpoint_sha256'], encoder=identity['encoder_sha256'], task='A', stage='final'))
    count = 0
    for car in plan['tasks']['A']:
        path = folder / 'validation/final' / (hashlib.sha256(car.encode()).hexdigest() + '.state.json')
        if path.exists():
            state = b.read_json(path)
            record_path = path.with_name(path.name.replace('.state.json', '.json'))
            require(state['token'] == token and f.sha256(record_path) == state['record_sha256'], 'Validation checkpoint changed')
            record = b.read_json(record_path)
            require(record['vehicle_id'] == car and record['task'] == 'A', 'Validation identity changed')
            for episode in record['archives']:
                ctx.archives.verify(episode)
            count += 1
    progress.update('validation', count, 'verified vehicle checkpoints')


def task_api(wrapper, models, use_latent, evaluator, source, initial, examples):
    def factory(encoder, task):
        require(task == 'A', 'Only A is permitted')
        return FusionReadout(encoder, models, use_latent)
    def evaluate(model, task, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        out = folder / 'validation' / phase; out.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=phase))
        base.temporal.ab_probe(out / 'source_probe.json', model, examples, token)
        if phase == 'zero':
            model.assert_zero_correction(initial)
            record = reuse_zero(source, initial, model, task, weight_sha, encoder_sha, folder, digest, ctx)
        else:
            record = evaluator(model, task, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references)
        path = folder / record['path']; report = b.read_json(path)
        report['files'].update({name: f.sha256(out / name) for name in ('source_probe.json', 'source_probe_state.json')})
        f.atomic_json(path, report)
        return dict(path=record['path'], sha256=f.sha256(path))
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=wrapper.load_encoder_payload,
        encoder_digest=wrapper.encoder_digest, FrozenTaskReadout=factory))
    return base.seeds.le.make_api(sys.modules[__name__], dict(st=shared, evaluate=evaluate))


def run(args):
    with cp.checking('Authenticate parent, encoder and unchanged A pilot'):
        root, oldcfg, inherited, ctx, plan, entries, source, payload, wrapper = authenticate(args)
        config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], cp, enc), dict(
            parent_dir=str(root), parent_config_sha256=b.canonical_hash(oldcfg),
            parent_report_sha256=f.sha256(root / ('a_budget_run_report.json' if (root / 'a_budget_config.json').exists() else 'cell_peer_run_report.json')),
            selection_sha256=b.canonical_hash(plan), arms=list(ARMS), tasks=['A'],
            encoder_frozen=True, new_pretrain_updates=0, same_head_capacity_across_new_arms=True,
            same_effective_capacity=False, source_scale_refitted=False, pilot_only=True,
            interaction='own_and_type_relative_latent_plus_prefix_statistics_field_and_patch_phase',
            initialization='zero_output_random_hidden', loss='unchanged_field_balanced_huber',
            training_roles=['source'], evaluation_roles=['validation'], target_used=False, confirmatory_result=False))
        for key in control.BINDINGS + control.RUNTIME:
            require(config[key] == oldcfg[key], 'Data/runtime/head budget changed: ' + key)
        for name, sha in oldcfg['code_sha256'].items():
            require(name not in config['code_sha256'] or config['code_sha256'][name] == sha, 'Frozen code conflict')
            config['code_sha256'][name] = sha
        digest = b.canonical_hash(config)
    progress = Progress(inherited.steps, len(plan['tasks']['A']))
    with rt.run_directory(ctx, inherited, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
            if done is not None:
                progress.done = dict(progress.limits); progress.update('finalize', 1, 'verified complete')
                print((out / 'summary_report.txt').read_text(encoding='utf-8'), end='')
                return done
            f.atomic_json(out / (PREFIX + '_status.json'), dict(status='training_A_fusion', completion_expected=False))
            f.atomic_json(out / 'pilot_selection.json', plan)
            original_job = entries['Linear_same_encoder']['job']
            initial = torch.load(source / 'head_000000.pt', weights_only=True, map_location='cpu')
            saved = torch.load(source / original_job['head_checkpoint'], weights_only=True, map_location='cpu')
            models = base.reuse.ranker.models_from_head(saved['head'])
            logs = r.read_csv(source / 'training_log.csv')
            require(len(logs) == inherited.steps, 'Original A head budget differs')
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings,
                ctx.qualified, ctx.train_settings['example_cache_mib'] * 2**20)
            examples = base.temporal.fixed_examples(dataset, 'A')
            refs = validation.references(source, original_job['evaluations']['final'])
            ledger, dependence = [], []
            for arm in ARMS:
                progress.arm = arm
                arm_root = out / arm; arm_root.mkdir(exist_ok=True)
                base.copy_bound(root / 'P/encoder.pt', arm_root / 'encoder.pt', original_job['encoder_sha256'])
                identity = dict(encoder_file='encoder.pt', encoder_sha256=original_job['encoder_sha256'], encoder_digest=payload['encoder_digest'])
                folder = arm_root / 'statistics_neural_A'
                restore_progress(folder, digest, progress, identity, ctx, plan)
                api = task_api(wrapper, models, arm == 'Fusion', validation.evaluator('A', plan, ctx), source, initial, examples)
                dataset.bind('A', logs, config['settings'])
                with contextlib.closing(sqlite3.connect((ctx.baseline_dir / 'index.sqlite').as_uri() + '?mode=ro', uri=True)) as connection:
                    with contextlib.redirect_stdout(progress):
                        job = api.train_job('statistics_neural', 'A', dataset, arm_root, digest, ctx, config['settings'], identity, payload, connection, refs)
                base.seeds.source_log_check(r.read_csv(folder / 'training_log.csv'), logs)
                evaluated = transfer.verify_validation(folder, job['evaluations']['final'], ctx.archives)
                progress.update('head', inherited.steps); progress.update('validation', len(plan['tasks']['A']))
                entries[arm] = dict(label=arm, root=arm_root, job=job, reused=False)
                probe = b.read_json(folder / 'validation/final/source_probe.json')
                dependence.append(dict(arm=arm, **probe))
                ledger.append(dict(arm=arm, task='A', updates=job['completed_optimizer_updates'],
                    head_parameters=job['trainable_parameter_count'], train_seconds=job['train_seconds_excluding_validation'],
                    validation_seconds=evaluated['elapsed_seconds_this_completed_validation_attempt']))
            base.reuse.equal_state(torch.load(out / ARMS[0] / 'statistics_neural_A/head_000000.pt', weights_only=True, map_location='cpu')['head'],
                torch.load(out / ARMS[1] / 'statistics_neural_A/head_000000.pt', weights_only=True, map_location='cpu')['head'], 'Matched initial heads differ')
            require(ledger[0]['head_parameters'] == ledger[1]['head_parameters'], 'Matched head capacity differs')
            summary = base.seeds.le.make_api(cp, dict(LABEL='Fusion')).aggregate(out, entries, source / 'validation/zero')
            train.atomic_csv(out / 'resource_ledger.csv', ledger)
            f.atomic_json(out / 'source_dependence.json', dependence)
            report = dict(status=STATUS, config=config, config_sha256=digest,
                jobs=[dict(e, root=str(e['root'])) for e in entries.values()], new_pretrain_updates=0,
                new_head_updates=2 * inherited.steps, tasks=['A'], pilot_only=True, target_used=False,
                encoder_unchanged=True, matched_source_sequence_and_supervision=True, original_results_modified=False)
            lines = ['A_FUSION_PILOT', 'status=' + STATUS, 'seed=17;pilot_only=True;tasks=A;encoder_frozen=True',
                     'new_pretrain_updates=0;new_head_updates=' + str(report['new_head_updates']),
                     'RESULT task comparison metric vehicles left right benefit lower upper']
            for row in summary:
                if row['scope'] == 'shared_statistical':
                    lines.append('RESULT ' + ' '.join(str(row[k]) for k in ('task', 'comparison', 'metric', 'vehicles_scored',
                        'left_macro', 'right_macro', 'benefit', 'vehicle_interval_lower', 'vehicle_interval_upper')))
            lines += ['nonlinear_head_capacity_exceeds_old_linear;paired_latent_zero_control_included',
                      'vehicle_intervals_conditional_on_seed17_fixed_pilot;not_full_validation;not_ABC_result', 'END_A_FUSION_PILOT']
            (out / 'summary_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            rt.write_completed(out, PREFIX, report)
            progress.update('finalize', 1, 'report and hashes committed'); print('\n'.join(lines), flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc); raise


def reuse_zero(source, initial, model, task, weight_sha, encoder_sha, folder, digest, ctx):
    model.assert_zero_correction(initial)
    saved = torch.load(folder / "head_000000.pt", map_location="cpu", weights_only=True)
    require(not saved["optimizer"]["state"] and saved["completed_steps"] == 0, "Nonempty initial optimizer")
    base.reuse.equal_state(saved["head"], model.head.state_dict(), "Initial saved head differs")
    original = source / "validation/zero/validation_report.json"
    reference = transfer.verify_validation(source, dict(path=original.relative_to(source).as_posix(), sha256=f.sha256(original)), ctx.archives)
    require(reference["task"] == task and reference["stage"] == "zero"
            and reference["head_sha256"] == f.sha256(source / "head_000000.pt"), "Original zero-stage binding differs")
    out = folder / "validation/zero"
    out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage="zero"))
    path = out / "validation_report.json"
    if path.exists():
        record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
        report = transfer.verify_validation(folder, record, ctx.archives)
        require(report["token"] == token and report["zero_result_reused"] is True, "New zero reuse context differs")
        return record
    files = {name: reference["files"][name] for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv")}
    for name, sha in files.items():
        base.copy_bound(original.parent / name, out / name, sha)
    records = []
    for item in reference["vehicle_records"]:
        base.copy_bound(original.parent / item["record"], out / item["record"], item["record_sha256"])
        state = b.read_json(original.parent / item["state"])
        state["token"] = token
        f.atomic_json(out / item["state"], state)
        records.append(dict(item, state_sha256=f.sha256(out / item["state"])))
    report = dict(reference, token=token, head_sha256=weight_sha, encoder_sha256=encoder_sha, vehicle_records=records, files=files,
        zero_output_proof="zero_linear_and_final_fusion_output_with_identical_source_prior", zero_result_reused=True, actual_model_forward_at_zero=False, newly_evaluated=False,
        original_validation_report_sha256=f.sha256(original), elapsed_seconds_this_completed_validation_attempt=0.)
    f.atomic_json(path, report)
    return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))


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
        name = f"head_{step:06d}.pt"
        p.atomic_torch(folder / name, {"config_sha256": digest, "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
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
            (loss / settings["accumulation"]).backward()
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
                     "effective_entity_patch_tokens": tokens, "gradient_norm_before_clip": float(norm)})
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
              "train_seconds_excluding_validation": seconds, "initialization": "zero_output_random_hidden", "evaluations": evaluations,
              "primary_result": "fixed_final_update_checkpoint", "files": {"training_log.csv": f.sha256(folder / "training_log.csv")}}
    f.atomic_json(folder / "job_report.json", report)
    state["job_report_sha256"] = f.sha256(folder / "job_report.json")
    f.atomic_json(folder / "state.json", state)
    return report


def self_test():
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root = fixture.ComponentHierarchyCampaignTests.root
            with contextlib.redirect_stdout(io.StringIO()):
                cp.run(SimpleNamespace(hierarchy_dir=cls.root / 'hierarchy', output_dir=cls.root / 'peer', pretrain_steps=2, device='cpu', resume=True))
            cls.before = {p: f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
            cls.calls = []
            original = validation.evaluator
            verify = base.d.Archives.verify
            def guard(task, *a, **kw):
                cls.calls.append(task)
                if task != 'A':
                    raise AssertionError('Non-A evaluation')
                return original(task, *a, **kw)
            def archive_guard(archives, episode):
                if episode['vehicle_id'] == '1 (3)':
                    raise AssertionError('Target access')
                return verify(archives, episode)
            with patch.object(validation, 'evaluator', new=guard), patch.object(base.d.Archives, 'verify', new=archive_guard), contextlib.redirect_stdout(io.StringIO()):
                cls.report = run(cls.args('fusion'))

        @classmethod
        def args(cls, name):
            return SimpleNamespace(parent_dir=cls.root / 'peer', output_dir=cls.root / name, device='cpu', resume=True)

        def model_and_inputs(self, arm='Fusion', trained=True):
            import test_neural_pipeline as nf
            root = self.root / 'fusion' / arm
            saved = torch.load(root / ('statistics_neural_A/head_000002.pt' if trained else 'statistics_neural_A/head_000000.pt'), weights_only=True)
            wrapper = cp.PEER_VARIANT.wrapper_api()
            encoder = wrapper.load_encoder_payload(torch.load(root / 'encoder.pt', weights_only=True))
            models = base.reuse.ranker.models_from_head(saved['head'])
            model = FusionReadout(encoder, models, arm == 'Fusion')
            model.head.load_state_dict(saved['head']); model.eval()
            ep = nf.motor_episode(cells=80, motors=2); row, settings = nf.window(ep)
            example = n.make_example(ep, row, nf.fixtures.scaler(), settings, 'point30_remove')
            inputs = n.collate_examples([example])[0]
            return model, inputs

        def test_initial_zero_output_and_trainability(self):
            model, inputs = self.model_and_inputs(trained=False)
            old = enc.FrozenHybridReadout(model.encoder, 'A', model.ridge_models)
            with torch.no_grad():
                torch.testing.assert_close(model(inputs)['a'], old(inputs)['a'], atol=0, rtol=0)
            output = model(inputs)['a']
            ((output - 1.).square().mean()).backward()
            self.assertGreater(float(model.head.fusion[-1].weight.grad.norm()), 0.)
            optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.001)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            self.assertGreater(float(model.head.fusion[-1].weight.detach().norm()), 0.)
            (model(inputs)['a'] - 1.).square().mean().backward()
            self.assertGreater(float(model.head.fusion[0].weight.grad.norm()), 0.)
            self.assertIsNone(next(model.encoder.parameters()).grad)
            self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))

        def test_permutation_masking_batch_isolation_and_no_extra_inputs(self):
            model, inputs = self.model_and_inputs()
            order = torch.arange(inputs['entity_type'].shape[1])
            cells = torch.where(inputs['entity_type'][0] == n.CELL)[0]
            order[cells] = cells.flip(0)
            altered = {k: v.clone() for k, v in inputs.items()}
            for k in ('entity_type', 'entity_exists'):
                altered[k] = altered[k][:, order]
            altered['x'] = altered['x'][:, :, order]
            with torch.no_grad():
                expected = model(inputs)['a']
                torch.testing.assert_close(model(altered)['a'], expected[:, :, order], atol=2e-6, rtol=2e-5)
                hidden = {k: v.clone() for k, v in inputs.items()}
                raw = hidden['x'].reshape(*hidden['x'].shape[:-1], n.CHANNELS, n.FLAGS)
                raw[..., 0][~raw[..., 1].bool()] = 12345.
                torch.testing.assert_close(model(hidden)['a'], expected, atol=0, rtol=0)
                batch = {k: torch.cat((v, v), 0) for k, v in inputs.items()}
                batch['x'][1] *= 0
                torch.testing.assert_close(model(batch)['a'][:1], expected, atol=2e-6, rtol=2e-5)
            with self.assertRaisesRegex(ValueError, 'permitted inputs'):
                model(dict(inputs, labels=torch.zeros(1)))

        def test_latent_ablation_and_relative_peer_path(self):
            for arm in ARMS:
                model, inputs = self.model_and_inputs(arm)
                # The tiny integration fixture can be exactly fit by Ridge.

                # than claiming the fixture supplies real transfer evidence.
                nn.init.constant_(model.head.fusion[-1].weight, 0.01)
                with torch.no_grad():
                    actual = model(inputs)['a']
                    handle = model.encoder.neural.register_forward_hook(lambda module, args, out: dict(out, encoded=torch.zeros_like(out['encoded'])))
                    try:
                        zero = model(inputs)['a']
                    finally:
                        handle.remove()
                difference = float((actual - zero).abs().max())
                self.assertGreater(difference, 1e-8) if arm == 'Fusion' else self.assertEqual(difference, 0.)
            z = torch.randn(1, 3, 64, requires_grad=True)
            relative = FusionReadout.relative_state(z, torch.tensor([[n.CELL, n.CELL, n.PACK]]), torch.ones(1, 3, dtype=torch.bool))
            relative[0, 0].sum().backward()
            self.assertGreater(float(z.grad[0, 1].abs().sum()), 0.)
            self.assertEqual(float(z.grad[0, 2].abs().sum()), 0.)

        def test_source_budget_parent_immutable_and_report(self):
            self.assertEqual(self.calls, ['A', 'A'])
            self.assertEqual((self.report['new_pretrain_updates'], self.report['new_head_updates']), (0, 4))
            for path, sha in self.before.items():
                self.assertEqual(f.sha256(path), sha, str(path))
            for arm in ARMS:
                job = next(e['job'] for e in self.report['jobs'] if e['label'] == arm)
                self.assertEqual(job['initialization'], 'zero_output_random_hidden')
                self.assertEqual(job['encoder_sha256'], f.sha256(self.root / 'peer/P/encoder.pt'))
            comparisons = {x['comparison'] for x in r.read_csv(self.root / 'fusion/comparison_summary.csv')}
            self.assertIn('Fusion_vs_Fusion_zero_latent', comparisons)
            self.assertIn('Fusion_vs_Linear_same_encoder', comparisons)

        def test_finished_resume_and_tamper_rejection(self):
            with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer')), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(self.args('fusion'))['files'], self.report['files'])
            path = self.root / 'peer/P/encoder.pt'; raw = path.read_bytes()
            try:
                path.write_bytes(raw + b' ')
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'SHA'):
                    run(self.args('tampered'))
            finally:
                path.write_bytes(raw)

        def test_long_budget_parent(self):
            import test_a_budget as long_run
            with contextlib.redirect_stdout(io.StringIO()):
                long_run.run(SimpleNamespace(hierarchy_dir=self.root / 'hierarchy', output_dir=self.root / 'long', pretrain_steps=4, device='cpu', resume=True))
                args = self.args('fusion_long'); args.parent_dir = self.root / 'long'
                report = run(args)
            self.assertEqual(report['new_pretrain_updates'], 0)
            self.assertEqual(report['new_head_updates'], 4)
            self.assertEqual(report['config']['parent_dir'], str((self.root / 'long').resolve()))

        def test_interrupt_resume_exact(self):
            for phase in ('head', 'validation'):
                hit = []
                atomic = f.atomic_json
                def interrupt(path, value):
                    atomic(path, value)
                    path = Path(path)
                    wanted = (path.name == 'state.json' and path.parent.name == 'statistics_neural_A' and value.get('completed_steps') == 1) if phase == 'head' else (path.name.endswith('.state.json') and path.parent.name == 'final')
                    if wanted and not hit:
                        hit.append(path); raise KeyboardInterrupt()
                args = self.args('interrupted_' + phase)
                with patch.object(f, 'atomic_json', new=interrupt), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                    run(args)
                self.assertTrue(hit)
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                for arm in ARMS:
                    name = arm + '/statistics_neural_A/head_000002.pt'
                    base.reuse.equal_state(torch.load(self.root / 'fusion' / name, weights_only=True)['head'],
                        torch.load(args.output_dir / name, weights_only=True)['head'], 'Resume differs')

        def test_global_progress(self):
            stream = io.StringIO(); progress = Progress(1000, 12, stream)
            for arm in ARMS:
                progress.arm = arm
                progress.write('statistics_neural_A frozen head 1000/1000 loss=0.1\n')
                progress.update('validation', 12)
            self.assertNotIn('100.00% 2025/2025', stream.getvalue())
            progress.update('finalize', 1)
            self.assertIn('100.00% 2025/2025', stream.getvalue())
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--self-test', action='store_true')
    cli.add_argument('--parent-dir', type=Path, help='Completed H2res A-budget or CellPeer pilot directory')
    cli.add_argument('--output-dir', type=Path, help='New separate experiment output directory')
    cli.add_argument('--device', choices=('cpu', 'cuda'), help='Must match parent runtime; default inherits it')
    cli.add_argument('--resume', action='store_true')
    return cli


if __name__ == '__main__':
    cli = parser(); args = cli.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if args.parent_dir is None or args.output_dir is None:
        cli.error('--parent-dir and --output-dir are required unless --self-test')
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        cli.exit(1, 'A fusion stopped; checkpoints retained: ' + str(exc) + '\n')

