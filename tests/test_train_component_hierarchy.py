#!/usr/bin/env python3
"""Test train component hierarchy."""
import sys
sys.dont_write_bytecode = True
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import train_component_hierarchy as stage
import test_run_typed_hierarchy as typed_fixture


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


class ComponentHierarchyCampaignTests(unittest.TestCase):
    @classmethod
    def args(cls, name):
        args = typed_fixture.TypedCampaignTests.args(name)
        args.typed_dir = cls.root / 'typed'
        return args

    @classmethod
    def setUpClass(cls):
        typed_fixture.TypedCampaignTests.setUpClass()
        cls.addClassCleanup(typed_fixture.TypedCampaignTests.doClassCleanups)
        cls.root = typed_fixture.TypedCampaignTests.root
        cls.originals = {p: stage.f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
        cls.calls, cls.seen = [], set()
        verify, original = stage.base.d.Archives.verify, stage.validation.evaluator

        def evaluator(task, plan, ctx, bootstrap=False):
            cls.calls.append(task)
            return original(task, plan, ctx, bootstrap)

        def guard(archives, episode):
            cls.seen.add(episode['vehicle_id'])
            if episode['vehicle_id'] == '1 (3)':
                raise AssertionError('No target access')
            return verify(archives, episode)
        with patch.object(stage.base.d.Archives, 'verify', new=guard), patch.object(stage.validation, 'evaluator', new=evaluator):
            cls.report = quiet(stage.run, cls.args('hierarchy'))

    def test_budgets_parameters_and_readonly_inputs(self):
        self.assertEqual(self.report['new_pretrain_updates'], 6)
        self.assertEqual(self.report['new_head_updates'], 24)
        self.assertEqual(len(self.calls), 12)
        self.assertNotIn('1 (3)', self.seen)
        for path, sha in self.originals.items():
            self.assertEqual(stage.f.sha256(path), sha, str(path))
        counts = {row['variant']: int(row['pure_encoder_parameters']) for row in stage.r.read_csv(self.root / 'hierarchy/parameter_counts.csv')}
        self.assertEqual(counts['H1res'], counts['H1_typed_hierarchical'])
        self.assertEqual(counts['H2abs'], counts['H2res'])
        self.assertEqual(counts['H2abs'] - counts['H1res'], 5 * 5 * 4)
        budgets = stage.r.read_csv(self.root / 'hierarchy/matched_source_budgets.csv')
        typed_budgets = stage.r.read_csv(self.root / 'typed/matched_source_budgets.csv')
        for task in ('A', 'B', 'C'):
            signatures = {r['source_sequence_budget_sha256'] for r in budgets + typed_budgets if r['task'] == task}
            self.assertEqual(len(signatures), 1)

    def test_residual_changes_pretraining_loss_not_the_source_sequence(self):
        typed_log = stage.r.read_csv(self.root / 'typed/hierarchical/pretrain/hierarchical/training_log.csv')
        for point in ('H1res', 'H2abs', 'H2res'):
            log = stage.r.read_csv(self.root / 'hierarchy' / point / 'pretrain/hierarchical/training_log.csv')
            self.assertEqual([r['sample_signature'] for r in log], [r['sample_signature'] for r in typed_log])
        h1res = stage.r.read_csv(self.root / 'hierarchy/H1res/pretrain/hierarchical/training_log.csv')
        sensor = [i for i, row in enumerate(typed_log) if row['objective'] == 'sensor']
        self.assertTrue(sensor)
        self.assertNotEqual(float(h1res[sensor[0]]['loss']), float(typed_log[sensor[0]]['loss']))

    def test_bundles_share_one_encoder_and_comparison_signs(self):
        for label, cls in (('H1res_P', stage.hierarchy.ResidualTypedModel), ('H2abs_P', stage.hierarchy.GroupedModel),
                           ('H2res_P', stage.hierarchy.GroupedResidualModel), ('H2_R', stage.hierarchy.GroupedModel)):
            bundle = stage.load_bundle(self.root / 'hierarchy', label)
            self.assertTrue(all(m.encoder is bundle.encoder for m in bundle.readouts.values()))
            self.assertIs(type(bundle.encoder.neural), cls)
        # Two synthetic head updates leave the A temporal weights at zero, also for the typed run.
        for row in stage.r.read_csv(self.root / 'hierarchy/source_dependence.csv'):
            if row['task'] == 'A':
                continue
            self.assertGreater(float(row['weight_norm']), 0)
            self.assertGreater(float(row['maximum_latent_zero_output_change']), 0)
        summary = stage.r.read_csv(self.root / 'hierarchy/comparison_summary.csv')
        names = {r['comparison'] for r in summary}
        self.assertTrue({name for name, _, _ in stage.results.COMPARISONS} <= names)
        for row in summary:
            sign = -1 if row['metric'] == 'normalized_mae' else 1
            self.assertAlmostEqual(float(row['benefit']), sign * (float(row['left_macro']) - float(row['right_macro'])), places=12)
        text = (self.root / 'hierarchy/summary_report.txt').read_text(encoding='utf-8')
        self.assertTrue(text.startswith('HIERARCHY_HIERARCHY_PILOT') and 'H2res_P_vs_H2abs_P' in text)

    def test_completed_resume_no_optimizer_or_forward(self):
        with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer')), \
             patch.object(stage.validation, 'evaluator', side_effect=AssertionError('No forward')):
            report = quiet(stage.run, self.args('hierarchy'))
        self.assertEqual(report['files'], self.report['files'])

    def test_pretrain_interrupt_restores_exact_tensors(self):
        atomic, hit = stage.f.atomic_json, []

        def interrupt(path, value):
            atomic(path, value)
            path = Path(path)
            if path.name == 'state.json' and 'H2res' in path.parts and path.parent.name == 'hierarchical' \
                    and value.get('completed_steps') == 1 and not hit:
                hit.append(path)
                raise KeyboardInterrupt()
        with patch.object(stage.f, 'atomic_json', new=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                quiet(stage.run, self.args('hierarchy_interrupted'))
        self.assertTrue(hit)
        quiet(stage.run, self.args('hierarchy_interrupted'))
        for label in ('H2res_P', 'H2_R'):
            left, right = stage.load_bundle(self.root / 'hierarchy', label), stage.load_bundle(self.root / 'hierarchy_interrupted', label)
            for key, value in left.state_dict().items():
                torch.testing.assert_close(value, right.state_dict()[key], atol=0, rtol=0)

    def test_tampered_typed_parent_is_rejected(self):
        job =stage.b.read_json(self.root / 'typed/hierarchical/P/abc_manifest.json')['heads']['A']
        path = self.root / 'typed/hierarchical/P' / job['file']
        raw = path.read_bytes()
        try:
            path.write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'SHA'):
                quiet(stage.run, self.args('hierarchy_tampered'))
        finally:
            path.write_bytes(raw)


if __name__ == '__main__':
    unittest.main()
