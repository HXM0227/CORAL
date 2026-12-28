#!/usr/bin/env python3
"""Test run typed hierarchy."""
import sys
sys.dont_write_bytecode=True
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import run_typed_hierarchy as stage
import test_run_temporal_controls as fixture
import test_run_pretrain_budgets as pilot_fixture


def quiet(call,*args):
    with contextlib.redirect_stdout(io.StringIO()):return call(*args)


class TypedCampaignTests(unittest.TestCase):
    @classmethod
    def args(cls,name,stop='hierarchical'):
        pilot_fixture.BudgetTests.root=cls.root
        args=pilot_fixture.BudgetTests.args(name)
        args.budget_pilot_dir=cls.root/'old_pilot'
        args.stop_after=stop
        return args

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(fixture.ABCControlTests.doClassCleanups)
        original=stage.base.seeds.pretrain.run
        def small(args):
            args.steps=2
            return original(args)
        with patch.object(stage.base.seeds.pretrain,'run',new=small):fixture.ABCControlTests.setUpClass()
        cls.root=fixture.ABCControlTests.root
        pilot_fixture.BudgetTests.root=cls.root
        quiet(stage.budget.run,pilot_fixture.BudgetTests.args('old_pilot'))
        cls.originals={p:stage.f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
        cls.calls=[];cls.seen=set()
        verify=stage.base.d.Archives.verify
        original=stage.validation.evaluator
        def evaluator(task,plan,ctx,bootstrap=False):
            cls.calls.append(task)
            if bootstrap:raise AssertionError('Old pilot must be reused without forwards')
            return original(task,plan,ctx,bootstrap)
        def guard(archives,episode):
            cls.seen.add(episode['vehicle_id'])
            if episode['vehicle_id']=='1 (3)':raise AssertionError('No target access')
            return verify(archives,episode)
        with patch.object(stage.base.d.Archives,'verify',new=guard),patch.object(stage.validation,'evaluator',new=evaluator):
            cls.first=quiet(stage.run,cls.args('typed'))
            cls.report=quiet(stage.run,cls.args('typed','flat'))

    def test_matching_and_readonly_old_pilot(self):
        self.assertEqual(self.first['new_pretrain_updates'],2)
        self.assertEqual(self.first['new_head_updates'],12)
        self.assertEqual(self.report['new_pretrain_updates'],4)
        self.assertEqual(self.report['new_head_updates'],24)
        self.assertEqual(len(self.calls),12)
        self.assertNotIn('1 (3)',self.seen)
        for path,sha in self.originals.items():self.assertEqual(stage.f.sha256(path),sha,str(path))
        params=stage.r.read_csv(self.root/'typed/parameter_counts.csv')
        self.assertEqual(params[1]['pure_encoder_parameters'],params[2]['pure_encoder_parameters'])
        self.assertEqual(int(params[1]['pure_encoder_parameters'])-int(params[0]['pure_encoder_parameters']),66560)
        budgets=stage.r.read_csv(self.root/'typed/matched_source_budgets.csv')
        for task in ('A','B','C'):
            self.assertEqual(len({r['source_sequence_budget_sha256'] for r in budgets if r['task']==task}),1)

    def test_real_shared_ABC_branches_and_comparison_directions(self):
        for variant in ('hierarchical','flat'):
            for arm in ('P','R'):
                bundle=stage.load_bundle(self.root/'typed',variant,arm)
                self.assertTrue(all(m.encoder is bundle.encoder for m in bundle.readouts.values()))
                self.assertIsInstance(bundle.encoder.neural,stage.typed.TypedCoralModel)
                self.assertEqual(bundle.encoder.neural.architecture,variant)
        usage=stage.r.read_csv(self.root/'typed/source_dependence.csv')
        self.assertEqual(len(usage),12)
        for row in usage:
            if row['task']=='C':
                self.assertGreater(float(row['weight_norm']),0)
                self.assertGreater(float(row['maximum_latent_zero_output_change']),0)
        summary=stage.r.read_csv(self.root/'typed/comparison_summary.csv')
        self.assertIn('H1_P_vs_F1_P',{r['comparison'] for r in summary})
        for row in summary:
            sign=-1 if row['metric']=='normalized_mae' else 1
            self.assertAlmostEqual(float(row['benefit']),sign*(float(row['left_macro'])-float(row['right_macro'])),places=12)

    def test_completed_resume_no_optimizer_or_forward(self):
        with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer')),patch.object(stage.validation,'evaluator',side_effect=AssertionError('No forward')):
            report=quiet(stage.run,self.args('typed','flat'))
        self.assertEqual(report['files'],self.report['files'])

    def test_pretrain_interrupt_restores_exact_final_tensors(self):
        atomic=stage.f.atomic_json;hit=[]
        def interrupt(path,value):
            atomic(path,value)
            if Path(path).name=='state.json' and Path(path).parent.name=='hierarchical' and value.get('completed_steps')==1 and not hit:
                hit.append(1);raise KeyboardInterrupt()
        with patch.object(stage.f,'atomic_json',new=interrupt):
            with self.assertRaises(KeyboardInterrupt):quiet(stage.run,self.args('interrupted'))
        self.assertTrue(hit);quiet(stage.run,self.args('interrupted'))
        left=stage.load_bundle(self.root/'typed');right=stage.load_bundle(self.root/'interrupted')
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=0,rtol=0)

    def test_head_and_validation_interrupt_restore(self):
        atomic=stage.f.atomic_json
        for name,mode in (("head_interrupted","head"),("validation_interrupted","validation")):
            hit=[]
            def interrupt(path,value):
                atomic(path,value);path=Path(path)
                wanted=(path.name=="state.json" and path.parent.name=="statistics_neural_A" and value.get("completed_steps")==1) if mode=="head" else (path.name.endswith(".state.json") and path.parent.name=="final" and "hierarchical" in path.parts)
                if wanted and not hit:hit.append(path);raise KeyboardInterrupt()
            with patch.object(stage.f,"atomic_json",new=interrupt):
                with self.assertRaises(KeyboardInterrupt):quiet(stage.run,self.args(name))
            self.assertTrue(hit);prior=hit[0].read_bytes()
            quiet(stage.run,self.args(name))
            if mode=="validation":self.assertEqual(hit[0].read_bytes(),prior)
            expected=stage.load_bundle(self.root/"typed");actual=stage.load_bundle(self.root/name)
            for key,value in expected.state_dict().items():torch.testing.assert_close(value,actual.state_dict()[key],atol=0,rtol=0)

    def test_selection_changes_and_artifact_tamper_fail(self):
        args=self.args('typed');args.pilot_windows=2
        with self.assertRaisesRegex(ValueError,'subset'):quiet(stage.run,args)
        path=self.root/'typed/hierarchical/P/abc_manifest.json';raw=path.read_bytes()
        try:
            path.write_bytes(raw+b' ')
            with self.assertRaisesRegex(ValueError,'SHA'):stage.load_bundle(self.root/'typed')
        finally:path.write_bytes(raw)

if __name__=='__main__':unittest.main()
