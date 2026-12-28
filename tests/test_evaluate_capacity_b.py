#!/usr/bin/env python3
"""Test evaluate capacity b."""
import sys
sys.dont_write_bytecode = True
import contextlib
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import torch
import evaluate_capacity_b as e
v = e.v


class FullBEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_train_component_hierarchy as fixture
        import test_a_budget as budget
        fixture.ComponentHierarchyCampaignTests.setUpClass()
        cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
        cls.root = fixture.ComponentHierarchyCampaignTests.root
        with contextlib.redirect_stdout(io.StringIO()):
            budget.run(SimpleNamespace(hierarchy_dir=cls.root/'hierarchy', output_dir=cls.root/'long', pretrain_steps=4, device='cpu', resume=True))
            v.m.run(SimpleNamespace(parent_dir=cls.root/'long', output_dir=cls.root/'A', device='cpu', resume=True, audit_only=False))
            v.bc.run(SimpleNamespace(parent_dir=cls.root/'A', output_dir=cls.root/'BC', resume=True))
            v.frozen_encoder.run(v.frozen_encoder.parser().parse_args(['--parent-dir', str(cls.root/'BC'), '--output-dir', str(cls.root/'frozen_encoder'), '--steps', '3', '--hidden', '16', '--resume']))
            v.run(v.parser().parse_args(['--parent-dir', str(cls.root/'frozen_encoder'), '--output-dir', str(cls.root/'capacity_control'), '--steps', '3', '--hidden', '16', '--monitor-windows', '1', '--resume']))
            cls.before = {p: v.f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
            with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer')), \
                 patch.object(v, 'train_adapter', side_effect=AssertionError('No training')), \
                 patch.object(v, 'select_pilot', side_effect=AssertionError('No pilot filtering')):
                cls.report = e.run(cls.args('full'))

    @classmethod
    def args(cls, name):
        return e.parser().parse_args(['--model-dir', str(cls.root/'capacity_control'), '--output-dir', str(cls.root/name), '--resume'])

    def test_full_flags_readonly_and_same_pilot_scores(self):
        self.assertTrue(self.report['full_development_validation'])
        self.assertFalse(self.report['pilot_only'])
        self.assertEqual(self.report['new_encoder_updates'], 0)
        self.assertEqual(self.report['new_head_updates'], 0)
        self.assertEqual(v.r.read_csv(self.root/'full/scores.csv'), v.r.read_csv(self.root/'capacity_control/scores.csv'))
        self.assertEqual(len(v.r.read_csv(self.root/'full/validation_inventory.csv')), 1)
        for path, sha in self.before.items(): self.assertEqual(v.f.sha256(path), sha, str(path))
        self.assertFalse((self.root/'full/adaptation').exists())
        for phase in ('parent', 'candidate'):
            for task in ('A', 'C'): self.assertFalse((self.root/'full'/(phase+'_'+task)).exists())
        self.assertTrue((self.root/'full/subgroup_comparison_summary.csv').is_file())

    def test_more_than_12_and_no_source_or_target(self):
        roles = {f'v{i}': 'validation' for i in range(35)}
        roles.update(source='source', target='target')
        ctx = SimpleNamespace(roles=roles, qualified={})
        with patch.object(v.bc.base.d, 'task_fields', return_value={'motor_speed'}):
            rows = e.validation_inventory(ctx, {f'v{i}' for i in range(12)})
        self.assertEqual(len(rows), 35)
        self.assertEqual(sum(row['original_pilot'] for row in rows), 12)
        self.assertEqual({row['vehicle_id'] for row in rows}, {f'v{i}' for i in range(35)})
        with patch.object(v.bc.base.d, 'task_fields', return_value=set()):
            with self.assertRaises(ValueError): e.validation_inventory(ctx, set())

    def test_resume_mid_evaluation_and_never_target(self):
        args = self.args('interrupted'); atomic = v.f.atomic_json; verify = v.bc.base.d.Archives.verify
        hit = []
        def guard(archives, episode):
            if episode['vehicle_id'] == '1 (3)': raise AssertionError('Target accessed')
            return verify(archives, episode)
        def interrupt(path, value):
            atomic(path, value)
            if 'candidate_B' in Path(path).parts and str(path).endswith('.state.json') and not hit:
                hit.append(path); raise KeyboardInterrupt()
        with contextlib.redirect_stdout(io.StringIO()), patch.object(v.bc.base.d.Archives, 'verify', guard), patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer')):
            with patch.object(v.f, 'atomic_json', interrupt), self.assertRaises(KeyboardInterrupt): e.run(args)
            self.assertTrue(hit)
            result = e.run(args)
        self.assertEqual(result['scores'], self.report['scores'])
        with contextlib.redirect_stdout(io.StringIO()), patch.object(v.bc.hybrid, 'evaluate', side_effect=AssertionError('No reevaluation')):
            self.assertEqual(e.run(args), result)

    def test_reject_wrong_parent_and_overlapping_output(self):
        args = self.args('invalid'); args.model_dir = self.root/'frozen_encoder'
        with self.assertRaises((ValueError, FileNotFoundError)): e.run(args)
        self.assertFalse(args.output_dir.exists())
        args = self.args('capacity_control')
        with self.assertRaises(ValueError): e.run(args)

    def test_reject_modified_export(self):
        path = self.root/'capacity_control/shared_encoder.pt'; raw = path.read_bytes()
        try:
            path.write_bytes(raw+b'changed')
            with self.assertRaises(ValueError): e.run(self.args('tampered'))
        finally: path.write_bytes(raw)


if __name__ == '__main__':
    unittest.main(verbosity=2)
