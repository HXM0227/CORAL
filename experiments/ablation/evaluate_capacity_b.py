#!/usr/bin/env python3
"""Evaluate capacity b."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import torch
import train_expanded_encoder as v

bc, f, b, r, rt, control, require = v.bc, v.f, v.b, v.r, v.rt, v.control, v.require
PREFIX, STATUS = 'capacity_control_full_B', 'complete_capacity_control_full_development_B'
VERSION = 'CORAL-capacity_control-full-B-evaluation'


def validation_inventory(ctx, pilot_cars):
    cars = sorted(car for car, role in ctx.roles.items() if role == 'validation')
    require(cars, 'No registered development validation vehicles')
    require(set(pilot_cars) <= set(cars), 'Original pilot vehicles differ from development roles')
    rows = [dict(vehicle_id=car, original_pilot=car in pilot_cars,
                 qualified_B_fields=sorted(bc.base.d.task_fields(car, 'B', ctx.qualified))) for car in cars]
    require(any(row['qualified_B_fields'] for row in rows), 'No qualified B development vehicles')
    return rows


def authenticate(args):
    root, output = args.model_dir.resolve(), args.output_dir.resolve()
    report = control.completed_input(root, v.PREFIX, v.STATUS)
    control.check_code(report['config'])
    require(report['config']['encoder_version'] == 'capacity_control' and report['config']['implementation_revision'] == 'expanded',
            'Expected a completed expanded encoder training run')
    parent = Path(report['config']['parent_dir']).resolve()
    for protected in (root, parent):
        require(output != protected and protected not in output.parents and output not in protected.parents,
                'Output overlaps model input')
    parent_report = control.completed_input(parent, v.frozen_encoder.PREFIX, v.frozen_encoder.STATUS)
    control.check_code(parent_report['config'])
    require(f.sha256(parent/(v.frozen_encoder.PREFIX+'_run_report.json')) == report['config']['parent_report_sha256'] and
            f.sha256(parent/'shared_encoder.pt') == report['config']['parent_encoder_sha256'], 'frozen_encoder parent lineage changed')
    bc_root = Path(parent_report['config']['parent_dir']).resolve()
    require(output != bc_root and bc_root not in output.parents and output not in bc_root.parents, 'Output overlaps BC input')
    bc_report = control.completed_input(bc_root, bc.PREFIX, bc.STATUS)
    control.check_code(bc_report['config'])
    require(f.sha256(bc_root/(bc.PREFIX+'_run_report.json')) == parent_report['config']['parent_report_sha256'], 'BC lineage changed')
    nested = SimpleNamespace(parent_dir=Path(bc_report['config']['parent_dir']), output_dir=output, resume=args.resume)
    _, _, inherited, ctx, base_payload, _, encoder_file, _, pair_budget, _ = bc.authenticate(nested)
    require(f.sha256(bc_root/'encoder.pt') == f.sha256(encoder_file) == parent_report['config']['parent_encoder_sha256'],
            'Base encoder lineage changed')
    current = rt.make_config(ctx, inherited, VERSION, (v, bc))
    for previous in (report, parent_report, bc_report):
        require(all(previous['config'][k] == current[k] for k in control.BINDINGS+control.RUNTIME), 'Input/protocol/runtime changed')
        require(previous['config']['source_pair_budget'] == pair_budget, 'Source pair budget changed')

    candidate = v.load_bundle(root, str(ctx.device))
    parent_bundle = v.frozen_encoder.load_bundle(parent, str(ctx.device))
    require(v.heads_digest(candidate) == v.heads_digest(parent_bundle), 'Candidate and parent heads differ')
    require(v.tensor_digest(candidate['B'].encoder.neural.backbone.state_dict()) ==
            v.tensor_digest(parent_bundle['B'].encoder.neural.state_dict()), 'Candidate nested frozen_encoder weights differ')
    exported = torch.load(parent/'shared_encoder.pt', map_location='cpu', weights_only=True)
    require(exported['parent_payload']['encoder_digest'] == base_payload['encoder_digest'], 'Nested base encoder differs')
    require(v.heads_digest(parent_bundle) == v.heads_digest(bc.load_bundle(bc_root, str(ctx.device))), 'Frozen BC heads differ')
    inventory = validation_inventory(ctx, set(report['pilot_inventory']['validation_vehicles']))
    config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], v, v.frozen_encoder, bc), dict(
        model_dir=str(root), model_report_sha256=f.sha256(root/(v.PREFIX+'_run_report.json')),
        candidate_encoder_sha256=f.sha256(root/'shared_encoder.pt'),
        parent_dir=str(parent), parent_encoder_sha256=f.sha256(parent/'shared_encoder.pt'),
        frozen_heads_sha256=f.sha256(root/'frozen_heads.pt'), encoder_version='capacity_control', parent_encoder_version='frozen_encoder',
        implementation_revision='expanded', evaluation_only=True, evaluated_tasks=['B'], training_roles=[],
        evaluation_roles=['validation'], target_used=False, pilot_only=False, full_development_validation=True,
        new_encoder_updates=0, new_head_updates=0, trained_encoder_updates=report['new_encoder_adapter_updates'],
        adaptation_seed=report['config']['refinement']['seed'], validation_inventory=inventory,
        source_scaler_refitted=False, original_pilot_vehicles=report['pilot_inventory']['validation_vehicles']))
    for previous in (report, parent_report):
        for name, sha in previous['config']['code_sha256'].items():
            require(name not in config['code_sha256'] or config['code_sha256'][name] == sha, 'Dependency code conflict')
            config['code_sha256'][name] = sha
    return root, ctx, config, candidate, parent_bundle


def evaluate(model, phase, ctx, connection, out, config, encoder_sha, progress):
    folder = out/(phase+'_B'); folder.mkdir(exist_ok=True)
    def selected(row):
        return row['architecture'] == 'hierarchical' and row['task'] == 'B' and row['checkpoint_selection'] == 'fixed_final'
    references = tuple([row for row in r.read_csv(ctx.supervised_dir/name) if selected(row)]
                       for name in ('validation_coverage.csv', 'validation_per_vehicle.csv'))
    progress.active = phase+'/B'
    with contextlib.redirect_stdout(progress), v.m.cp.checking(phase+'/B ALL development vehicles'):
        record = bc.hybrid.evaluate(model['B'], 'B', 'final', v.heads_digest(model), encoder_sha,
            folder, b.canonical_hash(config), ctx, connection, ctx.train_settings, references)
    checked = v.transfer.verify_validation(folder, record, ctx.archives)
    visited = [b.read_json(folder/'validation/final'/item['record'])['vehicle_id'] for item in checked['vehicle_records']]
    require(len(visited) == len(set(visited)) and set(visited) == {row['vehicle_id'] for row in config['validation_inventory']},
            'Evaluation did not cover the full registered development population')
    progress.update(phase+'/B', progress.limits[phase+'/B'], 'verified ALL registered development vehicles')
    result = folder/'validation/final'
    return {'B': {name: r.read_csv(result/('validation_'+name+'.csv')) for name in ('summary', 'per_vehicle', 'coverage')}}


def run(args):
    with v.m.cp.checking('Authenticate completed expanded encoder, frozen_encoder and full development roles'):
        root, ctx, config, candidate, parent = authenticate(args)
    digest = b.canonical_hash(config)
    progress = v.Progress(0, len(config['validation_inventory']))
    progress.limits = {key: value for key, value in progress.limits.items() if key in ('parent/B', 'candidate/B', 'commit')}
    progress.done = dict.fromkeys(progress.limits, 0)
    print(f"FULL B: {len(config['validation_inventory'])} registered development vehicles; no cap; zero training updates", flush=True)
    before = {name: v.tensor_digest(bundle['B'].state_dict()) for name, bundle in (('parent', parent), ('candidate', candidate))}
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS)
            if done is not None:
                print((out/'summary_report.txt').read_text(), end=''); return done
            v.train.atomic_csv(out/'validation_inventory.csv', config['validation_inventory'])
            with contextlib.closing(sqlite3.connect((ctx.baseline_dir/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as connection:
                old = evaluate(parent, 'parent', ctx, connection, out, config, config['parent_encoder_sha256'], progress)
                new = evaluate(candidate, 'candidate', ctx, connection, out, config, config['candidate_encoder_sha256'], progress)
            scores, summary, checks = v.summarize(out, old, new)
            checks.update(pilot_only=False, full_development_validation=True, evaluation_only=True,
                          new_encoder_updates=0, new_head_updates=0)
            f.atomic_json(out/'development_checks.json', checks)

            rows = r.read_csv(out/'comparison_per_vehicle.csv'); subsets = []
            pilot = set(config['original_pilot_vehicles'])
            for label, included in (('original_pilot', lambda car: car in pilot), ('remaining_development', lambda car: car not in pilot)):
                selected = [dict(row, **{k: float(row[k]) for k in ('P','R','P_minus_R','P_benefit')})
                            for row in rows if included(row['vehicle_id'])]
                if selected:
                    for row in bc.base.results.intervals(selected):
                        row.pop('training_seed', None)
                        subsets.append(dict(row, subgroup=label, interval_scope='vehicle_only_conditional_on_fixed_models'))
            if subsets: v.train.atomic_csv(out/'subgroup_comparison_summary.csv', subsets)
            for name, bundle in (('parent', parent), ('candidate', candidate)):
                require(v.tensor_digest(bundle['B'].state_dict()) == before[name], 'Evaluation changed model tensors')
            lines = ['CAPACITY_CONTROL_FULL_DEVELOPMENT_B', 'status='+STATUS,
                'encoder_version=capacity_control;parent_encoder_version=frozen_encoder;evaluated_tasks=B;full_development_validation=True;pilot_only=False',
                f"registered_validation_vehicles={len(config['validation_inventory'])};trained_encoder_updates={config['trained_encoder_updates']};new_encoder_updates=0;head_updates=0",
                'MODEL phase task metric vehicles value']
            lines += ['MODEL '+' '.join(str(row[k]) for k in ('phase','task','metric','vehicles','value')) for row in scores]
            lines += ['RESULT task comparison metric vehicles left right benefit lower upper']
            lines += ['RESULT '+' '.join(str(row[k]) for k in ('task','comparison','metric','vehicles_scored','left_macro','right_macro','benefit','vehicle_interval_lower','vehicle_interval_upper')) for row in summary]
            lines += ['CHECKS '+json.dumps(checks, sort_keys=True), 'not_multiseed;not_target_confirmation;A_C_not_evaluated;no_automatic_promotion', 'END_CAPACITY_CONTROL_FULL_DEVELOPMENT_B']
            (out/'summary_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
            report = dict(status=STATUS, config=config, config_sha256=digest, checks=checks, evaluation_only=True,
                          full_development_validation=True, pilot_only=False, new_encoder_updates=0, new_head_updates=0,
                          target_used=False, scores=scores, automatic_promotion=False)
            rt.write_completed(out, PREFIX, report); progress.update('commit', 1, 'full B evaluation complete')
            print('\n'.join(lines), flush=True); return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc); raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model-dir', type=Path, required=True, help='Completed train_expanded_encoder.py output directory')
    cli.add_argument('--output-dir', type=Path, required=True, help='New evaluation-only output directory')
    cli.add_argument('--resume', action='store_true')
    return cli


if __name__ == '__main__':
    run(parser().parse_args())
