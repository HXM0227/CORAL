#!/usr/bin/env python3
"""Test shared pretraining."""


import sys
sys.dont_write_bytecode = True

import contextlib
import copy
import io
import json
import shutil
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import training_data as d
import neural_pipeline as n
import train_tasks as train
import b_readout as br
import ridge_baselines as r
import shared_tasks as st
import pretrain_encoder as pretrain
import test_neural_pipeline as fixture
import test_ridge_baselines as pipeline_fixture


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.ep = fixture.motor_episode(cells=20, motors=2)
        self.row, self.settings = fixture.window(self.ep)
        self.scaler = fixture.fixtures.scaler()
        torch.manual_seed(17)

    def example(self, objective, ep=None, row=None):
        return st.make_pretrain_example(self.ep if ep is None else ep,
            self.row if row is None else row, self.scaler, self.settings, objective)

    def subsystem_examples(self, ep=None):
        result = {}
        for index in range(100):
            row = dict(self.row, window_id=self.row['window_id'] + ':subsystem:' + str(index))
            example = self.example('subsystem', ep=ep, row=row)
            result.setdefault(example['audit']['subsystem'], (row, example))
            if len(result) == 3:
                break
        self.assertEqual(set(result), set(st.SUBSYSTEMS))
        return result

    def test_objective_ratio_has_separate_vehicle_cycle_ordinals(self):
        expected = [('sensor', 0), ('sensor', 1), ('subsystem', 0), ('future', 0), ('future', 1),
                    ('sensor', 2), ('sensor', 3), ('subsystem', 1), ('future', 2), ('future', 3)]
        self.assertEqual([st.objective_step(i) for i in range(10)], expected)
        values = [st.objective_step(i) for i in range(100)]
        self.assertEqual(Counter(name for name, _ in values), {'sensor': 40, 'subsystem': 20, 'future': 40})
        for objective in st.OBJECTIVES:
            self.assertEqual([ordinal for name, ordinal in values if name == objective], list(range(20 if objective == 'subsystem' else 40)))
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                st.objective_step(value)

    def test_real_subsystems_hide_entire_history_and_never_supervise_carried_fill(self):
        ep = {key: value.copy() for key, value in self.ep.items()}
        ep['cell_valid'][10, 0] = False  # alignment can carry row 9; row 10 is not a real target.
        for subsystem, (_, example) in self.subsystem_examples(ep).items():
            x = example['inputs']['x'].reshape(31, -1, n.CHANNELS, n.FLAGS)
            layout, mask = example['layout'], example['targets']['a_mask']
            self.assertGreater(int(mask.sum()), 0)
            self.assertFalse(example['targets']['b_mask'].any())
            self.assertFalse(example['targets']['c_mask'].any())
            entities = layout['motor'] if subsystem == 'Motor' else layout['cell']
            self.assertFalse(x[:, entities, :, 1].bool().any())
            self.assertTrue(mask[0, entities].any())
            self.assertTrue(mask[30, entities].any())
            if subsystem in ('Cell', 'Pack'):
                self.assertFalse(mask[10, layout['cell'][0], 0])
                self.assertFalse(x[:, layout['cell'], 1, 1].bool().any())
                self.assertFalse(x[:, layout['pack'], 0, 1].bool().any())
            if subsystem == 'Pack':
                self.assertFalse(x[:, layout['probe'], :, 1].bool().any())
                self.assertTrue(x[:, layout['motor'], 0, 1].bool().all())
            if subsystem == 'Motor':
                ids = example['targets']['field_index'][mask.any(0)]
                self.assertEqual(Counter(ids.tolist()), {n.FIELD_ID['motor_speed']: 2, n.FIELD_ID['motor_torque']: 2})
        sensor = self.example('sensor')
        mask = sensor['targets']['a_mask']
        self.assertFalse(mask[:-1].any())
        self.assertGreater(int(mask[-1].sum()), 0)

    def test_subsystem_dependency_only_labels_cannot_impersonate_hidden_primary_group(self):
        ep = {key: value.copy() for key, value in self.ep.items()}
        ep['motor_valid'][:] = False
        row = next(row for subsystem, (row, _) in self.subsystem_examples().items() if subsystem == 'Cell')
        row = dict(row, A_cell=False, A_system=True)
        example = self.example('subsystem', ep, row)
        self.assertEqual(example['audit']['subsystem'], 'Pack')
        self.assertEqual(example['audit']['subsystem_attempts'], ['Cell', 'Motor', 'Pack'])
        self.assertGreater(example['audit']['primary_subsystem_target_count'], 0)
        row = dict(row, A_system=False)
        example = self.example('subsystem', ep, row)
        self.assertEqual(example['audit']['subsystem'], None)
        self.assertEqual(example['audit']['target_count'], 0)
        self.assertFalse(example['targets']['a_mask'].any())

    def test_hidden_future_and_invisible_values_do_not_reach_forward(self):
        examples = [self.example(name) for name in st.OBJECTIVES]
        changed = {key: value.copy() for key, value in self.ep.items()}
        future = changed['raw_time_ns'] > int(self.row['input_end_ns'])
        for group in f.groups_for(changed):
            changed[group + '_values'][future] += 10000
        for objective, original in zip(st.OBJECTIVES, examples):
            counter = self.example(objective, changed)
            n.assert_tensor_inputs_equal(original['inputs'], counter['inputs'], 'future counterfactual')
            torch.testing.assert_close(original['past_base'], counter['past_base'], atol=0, rtol=0)
        for subsystem, (row, original) in self.subsystem_examples().items():
            hidden = {key: value.copy() for key, value in self.ep.items()}
            groups = ('motor',) if subsystem == 'Motor' else ('cell',) if subsystem == 'Cell' else ('cell', 'probe')
            for group in groups:
                hidden[group + '_values'] += 9999
            counter = self.example('subsystem', hidden, row)
            n.assert_tensor_inputs_equal(original['inputs'], counter['inputs'], 'hidden subsystem counterfactual')
            self.assertFalse(torch.equal(original['targets']['a'], counter['targets']['a']))
        inputs, targets, _ = st.collate([examples[1]])
        noisy = {key: value.clone() for key, value in inputs.items()}
        values = noisy['x'].reshape(1, 31, -1, n.CHANNELS, n.FLAGS)
        invisible = ~values[..., 1].bool()
        values[..., 0][invisible] = float('nan')
        values[..., 4][invisible] = float('nan')
        masked = {key: value.clone() for key, value in targets.items()}
        masked['a'][~masked['a_mask']] = float('nan')
        for architecture in ('flat', 'hierarchical'):
            model = n.CoralModel(architecture, 16, 1, 4).eval()
            with torch.no_grad():
                original, counter = model(inputs), model(noisy)
            n.assert_outputs_equal(original, counter, 'invisible placeholders')
            old, _ = n.supervised_loss(original, targets)
            new, _ = n.supervised_loss(original, masked)
            torch.testing.assert_close(old, new, atol=0, rtol=0)

    def test_pure_encoder_excludes_heads_and_preserves_same_type_permutation(self):
        example = self.example('future')
        inputs, _, _ = st.collate([example])
        order = torch.arange(inputs['x'].shape[2])
        for group in ('cell', 'probe', 'motor'):
            positions = example['layout'][group]
            order[positions] = order[positions].flip(0)
        changed = {key: value.clone() for key, value in inputs.items()}
        changed['x'] = changed['x'][:, :, order]
        for key in ('entity_type', 'entity_exists'):
            changed[key] = changed[key][:, order]
        counts = []
        for architecture in ('flat', 'hierarchical'):
            model = n.CoralModel(architecture, 16, 1, 4).eval()
            state, digest = st.encoder_state(model), st.encoder_digest(model)
            self.assertFalse(any(key.startswith(st.HEAD_PREFIXES) for key in state))
            counts.append(sum(value.numel() for value in state.values()))
            with torch.no_grad():
                n.assert_outputs_equal(model(inputs), model(changed), 'same-type entity permutation', order)
                for head in (model.restore, model.predict, model.rank):
                    head.weight.add_(100)
            self.assertEqual(st.encoder_digest(model), digest)
            payload = dict(architecture=architecture, width=16, layers=1, heads=4, encoder_state=state, encoder_digest=digest)
            loaded = st.load_encoder_payload(payload)
            self.assertEqual(st.encoder_digest(loaded), digest)
            bad = copy.deepcopy(payload); bad['encoder_state']['rank.bias'] = torch.zeros(1)
            with self.assertRaises(ValueError):
                st.load_encoder_payload(bad)
            bad = copy.deepcopy(payload); bad['encoder_digest'] = '0' * 64
            with self.assertRaises(ValueError):
                st.load_encoder_payload(bad)
        self.assertEqual(counts[0], counts[1])

    def test_frozen_abc_heads_share_one_encoder_and_B_base_is_target_free(self):
        future = self.example('future')
        targets_changed = copy.deepcopy(future)
        for key in ('b', 'b_mask', 'c', 'c_mask'):
            targets_changed['targets'][key].zero_()
        torch.testing.assert_close(st.collate([future])[2], st.collate([targets_changed])[2], atol=0, rtol=0)
        for architecture in ('flat', 'hierarchical'):
            torch.manual_seed(17)
            encoder = n.CoralModel(architecture, 16, 1, 4)
            digest = st.encoder_digest(encoder)
            for task in ('A', 'B', 'C'):
                ep = {key: value.copy() for key, value in self.ep.items()}
                if task == 'B':
                    ep['cell_values'][ep['raw_time_ns'] > int(self.row['input_end_ns'])] += .2
                example = n.make_example(ep, self.row, self.scaler, self.settings, d.TASK_PHASE[task])
                self.assertGreater(d.real_count(example), 0)
                inputs, targets = n.collate_examples([example])
                model = st.FrozenTaskReadout(encoder, task).train()
                self.assertFalse(model.encoder.training)
                self.assertTrue(all(not value.requires_grad for value in model.encoder.parameters()))
                base = future['past_base'][None] if task == 'B' else None
                outputs = model(inputs, base)
                if task == 'B':
                    torch.testing.assert_close(outputs['b'], base, atol=0, rtol=0)
                loss, count = n.supervised_loss(outputs, targets)
                self.assertGreater(count, 0)
                optimizer = torch.optim.AdamW(model.head.parameters(), lr=.01)
                before = model.head.weight.detach().clone()
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                self.assertFalse(torch.equal(model.head.weight, before))
                self.assertEqual(st.encoder_digest(model.encoder), digest)
                self.assertTrue(all(value.grad is None for value in model.encoder.parameters()))
                with self.assertRaises(ValueError):
                    model(dict(inputs, targets=targets), base)

    def test_each_fixed_real_source_objective_can_reduce_loss(self):
        ep = {key: value.copy() for key, value in self.ep.items()}
        future = ep['raw_time_ns'] > int(self.row['input_end_ns'])
        ep['cell_values'][future] += .2
        for architecture in ('flat', 'hierarchical'):
            for objective in st.OBJECTIVES:
                example = self.example(objective, ep)
                inputs, targets, base = st.collate([example])
                torch.manual_seed(17)
                model = n.CoralModel(architecture, 16, 1, 4)
                if objective == 'future':
                    torch.nn.init.zeros_(model.predict.weight)
                    torch.nn.init.zeros_(model.predict.bias)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
                losses = []
                for _ in range(20):
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(inputs)
                    if objective == 'future':
                        outputs['b'] = outputs['b'] + base
                    loss, count = n.supervised_loss(outputs, targets)
                    self.assertGreater(count, 0)
                    self.assertTrue(torch.isfinite(loss))
                    losses.append(float(loss.detach()))
                    loss.backward(); optimizer.step()
                self.assertLess(losses[-1], losses[0], (architecture, objective, losses))
                self.assertTrue(any(value.grad is not None and bool(torch.count_nonzero(value.grad))
                    for name, value in model.named_parameters() if not name.startswith(st.HEAD_PREFIXES)))


class SharedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pipeline_fixture.PipelineTests.setUpClass()
        cls.root = pipeline_fixture.PipelineTests.root
        cls.pretrain_args = cls.make_args(pretrain.parser(), 'shared_complete', steps=5)
        cls.pretrain_report = quiet(pretrain.run, cls.pretrain_args)
        import evaluate_tasks
        cls.transfer = evaluate_tasks
        cls.transfer_args = cls.make_args(evaluate_tasks.parser(), 'transfer_complete', steps=2)
        cls.transfer_report = quiet(evaluate_tasks.run, cls.transfer_args)

    @classmethod
    def tearDownClass(cls):
        pipeline_fixture.PipelineTests.tearDownClass()

    @classmethod
    def make_args(cls, parser, name, steps):
        values = ['--data-dir', str(cls.root/'prepared'), '--scaler-file', str(cls.root/'scaler/source_scaler.json'),
            '--input-validation-file', str(cls.root/'validation/input_validation.json'), '--baseline-dir', str(cls.root/'baselines'),
            '--supervised-dir', str(cls.root/'supervised'), '--output-dir', str(cls.root/name), '--device', 'cpu', '--steps', str(steps), '--resume']
        if '--pretrain-dir' in parser._option_string_actions:
            values += ['--pretrain-dir', str(cls.root/'shared_complete')]
        return parser.parse_args(values)

    def copied_args(self, parser, original, name, steps):
        args = self.make_args(parser, name, steps)
        shutil.copytree(self.root/original, args.output_dir)
        return args

    def test_joint_source_budgets_real_qualification_and_completed_reuse(self):
        report = self.pretrain_report
        self.assertEqual(report['status'], 'complete_shared_pretraining')
        self.assertFalse(report['target_used'])
        self.assertFalse(report['validation_used'])
        self.assertFalse(report['C_supervision_used'])
        self.assertFalse(report['supervised_SUPERVISED_initialization'])
        pool = report['source_pool']
        self.assertEqual(pool['source_vehicles'], ['1 (1)'])
        self.assertTrue(all(value > 0 for value in pool['objective_windows'].values()))
        self.assertTrue(all(value <= 64 for value in pool['objective_windows'].values()))
        manifest = b.read_json(self.root/'supervised/source_manifest.json')
        self.assertTrue(any('C' in record['tasks'] for record in manifest['records']))
        qualifications = r.read_csv(self.root/'baselines/task_qualification.csv')
        c = next(row for row in qualifications if row['vehicle_id'] == '1 (2)' and row['task'] == 'C')
        self.assertTrue(f.truth(c['common_qualified']))
        self.assertGreaterEqual(int(c['common_windows']), 40)
        self.assertGreaterEqual(int(c['common_time_blocks']), 3)
        budgets = [job['objective_budgets'] for job in report['jobs']]
        self.assertEqual(budgets[0], budgets[1])
        self.assertEqual({name: value['optimizer_updates'] for name, value in budgets[0].items()}, {'sensor': 2, 'subsystem': 1, 'future': 2})
        with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('Completed jobs cannot train again')):
            self.assertEqual(quiet(pretrain.run, self.pretrain_args)['files'], report['files'])

    def test_source_only_fresh_pretraining_and_exact_optimizer_resume(self):
        args = self.make_args(pretrain.parser(), 'shared_interrupted', 5)
        original_step, original_load, original_verify = torch.optim.AdamW.step, torch.load, d.Archives.verify
        calls, accessed, weights = 0, set(), []
        def fail(optimizer, *a, **kw):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt()
            return original_step(optimizer, *a, **kw)
        def guarded_load(path, *a, **kw):
            weights.append(Path(path).resolve())
            self.assertNotIn((self.root/'supervised').resolve(), Path(path).resolve().parents)
            return original_load(path, *a, **kw)
        def guarded_verify(archives, episode):
            accessed.add(episode['vehicle_id'])
            self.assertEqual(episode['vehicle_id'], '1 (1)')
            return original_verify(archives, episode)
        with patch.object(torch.optim.AdamW, 'step', new=fail), patch.object(torch, 'load', side_effect=guarded_load), patch.object(d.Archives, 'verify', new=guarded_verify):
            with self.assertRaises(KeyboardInterrupt):
                quiet(pretrain.run, args)
        self.assertEqual(b.read_json(args.output_dir/'flat/state.json')['completed_steps'], 2)
        with patch.object(torch.optim.AdamW, 'step', autospec=True, side_effect=original_step) as resumed:
            report = quiet(pretrain.run, args)
        self.assertEqual(resumed.call_count, 8)
        self.assertEqual([job['encoder_digest'] for job in report['jobs']], [job['encoder_digest'] for job in self.pretrain_report['jobs']])
        self.assertEqual(report['source_sequence_and_supervision_budget_matched'], True)
        self.assertNotIn('1 (2)', accessed)
        self.assertNotIn('1 (3)', accessed)

    def test_completed_pretrain_tables_weights_reports_and_markers_cannot_be_rebuilt(self):
        candidates = ['flat/encoder.pt', 'flat/training_log.csv', 'pretrain_run_report.json', 'completion_state.json', 'flat/state.json']
        for index, name in enumerate(candidates):
            args = self.copied_args(pretrain.parser(), 'shared_complete', 'tamper_pretrain_' + str(index), 5)
            path = args.output_dir/name
            if name.endswith('state.json'):
                path.unlink()
            else:
                with path.open('ab') as handle:
                    handle.write(b'changed')
            for _ in range(2):
                with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('Cannot rebuild completed model')):
                    with self.assertRaises((ValueError, json.JSONDecodeError, KeyError)):
                        quiet(pretrain.run, args)
            self.assertTrue((args.output_dir/'pretrain_failure.json').is_file())

    def test_pool_cache_configuration_and_foreign_output_are_refused(self):
        args = self.copied_args(pretrain.parser(), 'shared_complete', 'changed_pool', 5)
        state = next((args.output_dir/'pretrain_source_pool').glob('*.state.json'))
        state.write_text('{}', encoding='utf-8')
        with self.assertRaises((ValueError, KeyError)):
            quiet(pretrain.run, args)
        args = self.copied_args(pretrain.parser(), 'shared_complete', 'changed_config', 5)
        args.steps = 6
        with self.assertRaises(ValueError):
            quiet(pretrain.run, args)
        args = self.make_args(pretrain.parser(), 'foreign_shared', 5)
        args.output_dir.mkdir(); keep = args.output_dir/'keep.txt'; keep.write_text('keep')
        with self.assertRaises(ValueError):
            quiet(pretrain.run, args)
        self.assertEqual(keep.read_text(), 'keep')
        args = self.make_args(pretrain.parser(), 'changed_original_cache', 5)
        args.supervised_dir = self.root/'changed_supervised'
        shutil.copytree(self.root/'supervised', args.supervised_dir)
        cache = next((args.supervised_dir/'source_cache').glob('*/*.npz'))
        with cache.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaises(ValueError):
            quiet(pretrain.run, args)

    def test_ranking_only_cached_windows_do_not_select_pretraining_corpus(self):
        manifest = b.read_json(self.root/'supervised/source_manifest.json')
        original = copy.deepcopy(manifest['records'][0])
        original['window']['window_id'] += ':C_ONLY'
        original['tasks'] = ['C']
        original['real_targets'] = {'C': original['real_targets'].get('C', 1)}
        manifest['records'].append(original)
        scaler = b.read_json(self.root/'scaler/source_scaler.json')
        settings = b.read_json(self.root/'prepared/run_manifest.json')['settings']
        out = self.root/'ranking_only_pool'
        pool = quiet(st.prepare_pool, self.root/'supervised', manifest, scaler, settings, out, 'ranking-only-test')
        self.assertTrue(pool['records'])
        self.assertTrue(all(record['record_index'] != len(manifest['records']) - 1 for record in pool['records']))
        self.assertFalse(any(record['window_id'].endswith(':C_ONLY') for record in pool['records']))
        self.assertEqual(pool['vehicles'][0]['objective_rejections']['ranking_only_cached_window_not_used'], 1)
        bad = copy.deepcopy(pool)
        bad['records'][0].update(record_index=len(manifest['records']) - 1, window_id=original['window']['window_id'])
        with self.assertRaises(ValueError):
            st.PretrainData(self.root/'supervised', manifest, bad, scaler, settings)

    def test_frozen_transfer_six_jobs_same_encoder_sha_and_full_ABC_denominators(self):
        report = self.transfer_report
        self.assertEqual(len(report['jobs']), 6)
        self.assertFalse(report['target_used'])
        for architecture in ('flat', 'hierarchical'):
            jobs = [job for job in report['jobs'] if job['architecture'] == architecture]
            self.assertEqual({job['task'] for job in jobs}, {'A', 'B', 'C'})
            self.assertEqual(len({job['encoder_sha256'] for job in jobs}), 1)
            self.assertEqual(len({job['encoder_digest_before'] for job in jobs}), 1)
            self.assertTrue(all(job['encoder_digest_before'] == job['encoder_digest_after'] for job in jobs))
            self.assertEqual(jobs[0]['encoder_sha256'], next(job for job in self.pretrain_report['jobs'] if job['architecture'] == architecture)['encoder_sha256'])
        self.assertTrue(report['same_encoder_SHA_reused_for_ABC'])
        self.assertTrue(report['same_source_sequence_and_supervision_per_task'])
        self.assertTrue(report['strict_original_task_denominator_match'])
        for name in ('transfer_coverage.csv', 'transfer_per_vehicle.csv'):
            self.assertTrue((self.transfer_args.output_dir/name).is_file())
        key = lambda row: (row['architecture'], row['vehicle_id'], row['task'], row['scope'], row['field'])
        old = {key(row): row for row in r.read_csv(self.root/'supervised/validation_coverage.csv') if row['checkpoint_selection'] == 'fixed_final'}
        rows = [row for row in r.read_csv(self.transfer_args.output_dir/'transfer_coverage.csv') if row['stage'] == 'final']
        self.assertEqual(set(old), {key(row) for row in rows})
        for row in rows:
            previous = old[key(row)]
            for name in r.DENOMINATORS:
                self.assertEqual(int(row[name]), int(previous[name]), (key(row), name))
            for name in ('common_qualified', 'original_label_qualified'):
                self.assertEqual(f.truth(row[name]), f.truth(previous[name]))
        with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('Completed transfer cannot train again')):
            self.assertEqual(quiet(self.transfer.run, self.transfer_args)['files'], report['files'])

    def test_transfer_committed_validation_vehicle_resumes_without_inference(self):
        args = self.make_args(self.transfer.parser(), 'transfer_validation_interrupted', 2)
        original_json, original_forward = f.atomic_json, st.FrozenTaskReadout.forward
        interrupted = False
        def fail(path, value):
            nonlocal interrupted
            result = original_json(path, value)
            path = Path(path)
            if not interrupted and path.parent.resolve() == (args.output_dir/'flat_A/validation/final').resolve() and path.name.endswith('.state.json'):
                interrupted = True
                raise KeyboardInterrupt()
            return result
        with patch.object(f, 'atomic_json', side_effect=fail):
            with self.assertRaises(KeyboardInterrupt):
                quiet(self.transfer.run, args)
        self.assertTrue(interrupted)
        self.assertEqual(b.read_json(args.output_dir/'flat_A/state.json')['completed_steps'], 2)
        def guard(model, *a, **kw):
            if model.task == 'A' and model.encoder.architecture == 'flat':
                raise AssertionError('Committed flat A validation vehicle must not infer again')
            return original_forward(model, *a, **kw)
        with patch.object(st.FrozenTaskReadout, 'forward', new=guard):
            report = quiet(self.transfer.run, args)
        self.assertEqual(len(report['jobs']), 6)

    def test_transfer_interrupted_training_and_completed_artifact_integrity(self):
        args = self.make_args(self.transfer.parser(), 'transfer_interrupted', 2)
        original_step = torch.optim.AdamW.step
        calls = 0
        def fail(optimizer, *a, **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt()
            return original_step(optimizer, *a, **kw)
        with patch.object(torch.optim.AdamW, 'step', new=fail):
            with self.assertRaises(KeyboardInterrupt):
                quiet(self.transfer.run, args)
        report = quiet(self.transfer.run, args)
        self.assertEqual(len(report['jobs']), 6)
        self.assertEqual([job['encoder_digest_after'] for job in report['jobs']], [job['encoder_digest_after'] for job in self.transfer_report['jobs']])
        candidates = ['transfer_summary.csv', 'transfer_run_report.json', 'completion_state.json']
        for index, name in enumerate(candidates):
            args = self.copied_args(self.transfer.parser(), 'transfer_complete', 'tamper_transfer_' + str(index), 2)
            path = args.output_dir/name
            if name == 'completion_state.json':
                path.unlink()
            else:
                with path.open('ab') as handle:
                    handle.write(b'changed')
            for _ in range(2):
                with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('Cannot rebuild completed transfer')):
                    with self.assertRaises((ValueError, json.JSONDecodeError, KeyError)):
                        quiet(self.transfer.run, args)


if __name__ == '__main__':
    unittest.main()
