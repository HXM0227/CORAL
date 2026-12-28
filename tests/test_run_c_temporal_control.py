#!/usr/bin/env python3
"""Test run c temporal control."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_c_temporal_control as stage
import test_run_c_seeds as campaign


def quiet(call,*args):
    with contextlib.redirect_stdout(io.StringIO()):return call(*args)


class TemporalControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse only synthetic upstream construction, never user experiment files.
        cls.addClassCleanup(campaign.CSeedTests.doClassCleanups)
        campaign.CSeedTests.setUpClass()
        cls.root=campaign.CSeedTests.root
        cls.originals={str(p):stage.f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
        cls.calls=[];cls.seen=set()
        original=stage.stage.previous.old_c.evaluate;verify=stage.stage.d.Archives.verify
        def evaluate(model,task,phase,*args):
            cls.calls.append((type(model).__name__,task,phase))
            if not isinstance(model,stage.model.FrozenStatisticsCRanker) or task!='C' or phase!='final':raise AssertionError('Only S final evaluation')
            return original(model,task,phase,*args)
        def guard(archives,episode):
            cls.seen.add(episode['vehicle_id'])
            if episode['vehicle_id']=='1 (3)':raise AssertionError('No target data')
            return verify(archives,episode)
        with patch.object(stage.inherited.ab_stage.pretrain,'new_model',side_effect=AssertionError('No pretraining')),patch.object(stage.inherited.ab_stage.hybrid,'evaluate',side_effect=AssertionError('No AB')),patch.object(stage.stage,'calibrate',side_effect=AssertionError('No scale refit')),patch.object(stage.stage.previous.old_c,'evaluate',new=evaluate),patch.object(stage.stage.d.Archives,'verify',new=guard):
            cls.report=quiet(stage.run,cls.args('attribution'))

    @classmethod
    def args(cls,name):
        old=campaign.CSeedTests.args(name)
        old.c_seed_controls_dir=cls.root/'complete'
        old.expected_c_seed_config=campaign.CSeedTests.digest('complete/c_seed_controls_config.json')
        return old

    def test_only_three_S_heads_and_all_existing_artifacts_unchanged(self):
        self.assertEqual(self.report['new_C_updates'],6)
        self.assertEqual(self.report['added_training_seeds'],[])
        self.assertEqual(self.report['existing_seeds'],[17,29,43])
        for k in ('new_AB_updates','new_pretrain_updates','new_original_C_updates'):self.assertEqual(self.report[k],0)
        self.assertEqual(self.calls,[('FrozenStatisticsCRanker','C','final')]*3)
        self.assertNotIn('1 (3)',self.seen)
        for path,sha in self.originals.items():self.assertEqual(stage.f.sha256(Path(path)),sha,path)
        self.assertEqual((self.root/'attribution/source_scale.json').read_bytes(),(self.root/'bounded/source_scale.json').read_bytes())
        budgets=stage.r.read_csv(self.root/'attribution/matched_source_budgets.csv')
        self.assertEqual(len(budgets),9)
        self.assertEqual(len({r['source_sequence_budget_sha256'] for r in budgets}),1)
        self.assertEqual({r['allocated_parameters'] for r in budgets},{'395'})
        self.assertEqual({r['effective_input_weights'] for r in budgets if r['arm']=='S'},{'331'})
        self.assertFalse(self.report['same_effective_capacity'])

    def test_zero_neural_gradient_and_invariance_under_arbitrary_latents(self):
        c=stage.model
        trained=c.load_control(self.root/'attribution',17)
        head=c.StatisticsHead(64,stage.stage.c.models_from_head(trained.head.state_dict()),.02)
        with torch.no_grad():head.output.weight.fill_(.1)
        start=2*c.enc.FEATURE_WIDTH;cells=torch.ones(1,7,dtype=torch.bool)
        features=torch.randn(1,7,start+64+2,requires_grad=True)
        actual=head.correction(features,cells)
        changed=features.detach().clone();changed[...,start:start+64]=torch.randn_like(changed[...,start:start+64])*100
        torch.testing.assert_close(actual,head.correction(changed,cells),atol=0,rtol=0)
        (actual*torch.arange(7)).sum().backward()
        self.assertEqual(int(torch.count_nonzero(features.grad[...,start:start+64])),0)
        self.assertEqual(int(torch.count_nonzero(head.output.weight.grad[:,start:start+64])),0)
        self.assertGreater(float(head.output.weight.grad[:,:start].abs().sum()),0)
        self.assertLessEqual(float((actual.max()-actual.min()).detach()),.02)

    def test_trained_S_uses_statistics_and_is_identical_with_P_or_R_encoder(self):
        entry=next(e for e in self.report['jobs'] if e['arm']=='S' and e['seed']==17)
        model=stage.model.load_control(self.root/'attribution',17)
        self.assertGreater(float(model.head.output.weight[:,:2*stage.enc.FEATURE_WIDTH].abs().sum()),0.)
        stage.model.assert_masked_head(model.head)
        episode=campaign.fixture.motor_episode(cells=20,motors=2);window,settings=campaign.fixture.window(episode)
        ex=stage.stage.n.make_example(episode,window,campaign.fixture.fixtures.scaler(),settings,'C')
        inputs,_=stage.stage.n.collate_examples([ex])
        random=stage.inherited.results.load_seed_bundle(self.root/'complete',17,'R')
        reference=stage.model.FrozenStatisticsCRanker(random.encoder,stage.stage.c.models_from_head(model.head.state_dict()),self.report['source_pair_budget'])
        reference.head.load_state_dict(model.head.state_dict())
        with torch.no_grad():torch.testing.assert_close(model(inputs)['c'],reference(inputs)['c'],atol=0,rtol=0)
        rows=stage.r.read_csv(self.root/'attribution/source_dependence.csv')
        for row in rows:
            if row['arm']=='S':
                self.assertEqual(float(row['maximum_latent_zero_score_change']),0.)
                self.assertEqual(row['shared_state_dependence_on_fixed_source'],'False')

    def test_complete_pairing_and_vehicle_statistics_do_not_triple_sample_size(self):
        rows=stage.r.read_csv(self.root/'attribution/multiseed_comparison.csv')
        self.assertEqual({r['comparison'] for r in rows},{x[0] for x in stage.model.COMPARISONS})
        for row in rows:
            self.assertEqual(row['training_seeds'],'3');self.assertEqual(row['vehicles_scored'],'1')
            self.assertEqual(row['bootstrap_replicates'],'20000')
        original=stage.r.read_csv(self.root/'complete/multiseed_comparison.csv')
        keys=('comparison','task','scope','metric')
        indexed={tuple(r[k] for k in keys):r for r in rows}
        for row in original:
            current=indexed[tuple(row[k] for k in keys)]
            for key in ('candidate_macro','reference_macro','benefit','seed_macro_benefit_std','positive_seeds','negative_seeds','vehicle_interval_lower','vehicle_interval_upper'):
                self.assertEqual(current[key],row[key])
        # The two scopes are retained for audit; only shared_statistical is printed.
        per=stage.r.read_csv(self.root/'attribution/results_per_vehicle.csv')
        old=stage.r.read_csv(self.root/'complete/results_per_vehicle.csv')
        keys=('training_seed','arm','scope','field','vehicle_id','method','ndcg','recall')
        self.assertEqual({tuple(r[k] for k in keys) for r in per if r['arm'] in ('P','R')},{tuple(r[k] for k in keys) for r in old})

    def test_completed_resume_performs_no_optimization_or_evaluation(self):
        with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer')),patch.object(stage.stage.previous.old_c,'evaluate',side_effect=AssertionError('No forward')):
            result=quiet(stage.run,self.args('attribution'))
        self.assertEqual(result['files'],self.report['files'])

    def test_interruption_after_first_training_checkpoint_resumes_same_tensors(self):
        original=stage.f.atomic_json;hit=[]
        def interrupt(path,value):
            original(path,value)
            if Path(path).name=='state.json' and Path(path).parent.name=='statistics_only_C' and value.get('completed_steps')==1 and not hit:
                hit.append(str(path));raise KeyboardInterrupt()
        # The fallback below the test is intentionally absent: if checkpoint
        # naming changes, this test must fail instead of claiming resume coverage.
        with patch.object(stage.f,'atomic_json',new=interrupt):
            with self.assertRaises(KeyboardInterrupt):quiet(stage.run,self.args('interrupted_S'))
        self.assertTrue(hit)
        recovered=quiet(stage.run,self.args('interrupted_S'))
        for seed in stage.SEEDS:
            for root in ('attribution','interrupted_S'):
                entry=next(e for e in (self.report if root=='attribution' else recovered)['jobs'] if e['arm']=='S' and e['seed']==seed)
                path=Path(entry['root'])/('statistics_only_C')/entry['job']['head_checkpoint']
                state=torch.load(path,map_location='cpu',weights_only=True)['head']
                if root=='attribution':expected=state
                else:
                    for k,v in state.items():torch.testing.assert_close(v,expected[k],atol=0,rtol=0)

    def test_wrong_C_identity_and_corruption_are_rejected_before_output(self):
        args=self.args('wrong_C');args.expected_c_seed_config='0'*64
        with self.assertRaisesRegex(ValueError,'Unexpected completed C seed'):quiet(stage.run,args)
        self.assertFalse((self.root/'wrong_C').exists())
        with self.assertRaisesRegex(ValueError,'overlaps'):quiet(stage.run,self.args('complete'))
        copied=self.root/'bad_control';shutil.copytree(self.root/'attribution',copied)
        path=copied/'seed_17/statistics_only_C/head_000002.pt';path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'SHA'):stage.model.load_control(copied,17)


if __name__=='__main__':unittest.main()
