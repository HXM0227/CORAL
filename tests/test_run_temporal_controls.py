#!/usr/bin/env python3
"""Test run temporal controls."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_temporal_controls as stage
import test_run_c_temporal_control as campaign


def quiet(call,*args):
    with contextlib.redirect_stdout(io.StringIO()):return call(*args)


class ABCControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(campaign.TemporalControlTests.doClassCleanups)
        campaign.TemporalControlTests.setUpClass()
        cls.root=campaign.TemporalControlTests.root
        cls.originals={str(p):stage.f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
        cls.calls=[];cls.seen=set()
        old_ab=stage.ab_stage.hybrid.evaluate;old_c=stage.stage.previous.old_c.evaluate;verify=stage.stage.d.Archives.verify
        def ab(model,task,phase,*args):
            cls.calls.append((task,phase))
            if not isinstance(model,stage.models.StatisticsReadout) or phase!='final':raise AssertionError('Only S AB final validation')
            return old_ab(model,task,phase,*args)
        def c(model,task,phase,*args):
            cls.calls.append((task,phase))
            if not isinstance(model,stage.c_stage.model.FrozenStatisticsCRanker) or phase!='final':raise AssertionError('Only S C final validation')
            return old_c(model,task,phase,*args)
        def guard(archives,episode):
            cls.seen.add(episode['vehicle_id'])
            if episode['vehicle_id']=='1 (3)':raise AssertionError('No target archive')
            return verify(archives,episode)
        with patch.object(stage.ab_stage.pretrain,'new_model',side_effect=AssertionError('No pretraining')),patch.object(stage.stage,'calibrate',side_effect=AssertionError('No scale')),patch.object(stage.ab_stage.hybrid,'evaluate',new=ab),patch.object(stage.stage.previous.old_c,'evaluate',new=c),patch.object(stage.stage.d.Archives,'verify',new=guard):
            cls.report=quiet(stage.run,cls.args('ABC_control'))

    @classmethod
    def args(cls,name,reuse=False):
        args=campaign.TemporalControlTests.args(name)
        args.reuse_c_control_dir=cls.root/'attribution' if reuse else None
        return args

    def test_nine_matched_heads_original_ABC_immutable_no_new_seeds(self):
        self.assertEqual(self.report['new_control_updates_by_task'],dict(A=6,B=6,C=6))
        self.assertEqual(self.report['new_control_updates'],18)
        self.assertEqual(self.report['new_original_head_updates'],0);self.assertEqual(self.report['new_pretrain_updates'],0)
        self.assertEqual(self.report['added_training_seeds'],[])
        self.assertCountEqual(self.calls,[('A','final'),('B','final'),('C','final')]*3)
        self.assertNotIn('1 (3)',self.seen)
        for path,sha in self.originals.items():self.assertEqual(stage.f.sha256(Path(path)),sha,path)
        budget=stage.r.read_csv(self.root/'ABC_control/matched_source_budgets.csv')
        self.assertEqual(len(budget),27)
        for task,allocated,retained in (('A',4722,2034),('B',2447,1999),('C',395,331)):
            rows=[r for r in budget if r['task']==task]
            self.assertEqual(len(rows),9);self.assertEqual(len({r['source_sequence_budget_sha256'] for r in rows}),1)
            self.assertEqual({r['allocated_parameters'] for r in rows},{str(allocated)})
            self.assertEqual({r['retained_path_parameters'] for r in rows if r['arm']=='S'},{str(retained)})
        self.assertEqual((self.root/'ABC_control/source_scale.json').read_bytes(),(self.root/'bounded/source_scale.json').read_bytes())

    def test_masked_AB_linear_retains_bias_learning_and_zero_state_gradient(self):
        linear=stage.models.MaskedLinear(64,7)
        with torch.no_grad():linear.weight.normal_();linear.bias.fill_(.25)
        x=torch.randn(2,5,64,requires_grad=True);z=torch.randn_like(x)*100
        torch.testing.assert_close(linear(x),linear(z),atol=0,rtol=0)
        torch.testing.assert_close(linear(x),torch.full((2,5,7),.25),atol=0,rtol=0)
        linear(x).sum().backward()
        self.assertEqual(int(torch.count_nonzero(linear.weight.grad)),0)
        self.assertTrue(x.grad is None or int(torch.count_nonzero(x.grad))==0)
        self.assertTrue(bool((linear.bias.grad==10).all()))

    def test_all_tasks_read_statistics_share_one_encoder_and_ignore_P_R_latents(self):
        fixture=campaign.campaign.fixture
        episode=fixture.motor_episode(cells=20,motors=2);window,settings=fixture.window(episode)
        for seed in stage.SEEDS:
            bundle=stage.models.load_controls(self.root/'ABC_control',seed)
            self.assertTrue(all(m.encoder is bundle.encoder for m in bundle.readouts.values()))
            random=stage.c_stage.inherited.results.load_seed_bundle(self.root/'complete',seed,'R')
            for task,phase in (('A','point30_remove'),('B','B'),('C','C')):
                current=bundle.readouts[task];priors=stage.stage.c.models_from_head(current.head.state_dict())
                alternate=stage.c_stage.model.FrozenStatisticsCRanker(random.encoder,priors,self.report['source_pair_budget']) if task=='C' else stage.models.StatisticsReadout(random.encoder,task,priors)
                alternate.head.load_state_dict(current.head.state_dict())
                example=stage.stage.n.make_example(episode,window,fixture.fixtures.scaler(),settings,phase)
                inputs,target=stage.stage.n.collate_examples([example]);base=torch.zeros_like(target['b'])
                with torch.no_grad():torch.testing.assert_close(current(inputs,base)[task.lower()],alternate(inputs,base)[task.lower()],atol=0,rtol=0)
                state=current.head.state_dict();stage.models.assert_masked(state,task,64)
                if task=='C':self.assertGreater(float(state['output.weight'].abs().sum()),0.)

    def test_AB_statistical_path_responds_and_receives_gradients(self):
        bundle=stage.models.load_controls(self.root/'ABC_control',17)
        ids=torch.arange(stage.stage.n.CHANNELS)[None,None].expand(1,2,-1)
        for task in ('A','B'):
            old=bundle.readouts[task]
            model=stage.models.StatisticsReadout(bundle.encoder,task,stage.stage.c.models_from_head(old.head.state_dict()))
            with torch.no_grad():model.head.stat_weight.fill_(.01)
            prior=model.head.prior
            phi=prior.mean[ids]+prior.scale[ids]*torch.randn(1,2,7,stage.enc.FEATURE_WIDTH,dtype=torch.float64)
            before=model.head.statistical_correction(phi,ids)
            changed=phi.clone();changed[...,0]+=prior.scale[ids][...,0]
            after=model.head.statistical_correction(changed,ids)
            torch.testing.assert_close(after-before,torch.full_like(before,.01),atol=1e-6,rtol=1e-5)
            before.sum().backward()
            self.assertGreater(float(model.head.stat_weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.head.stat_bias.grad.abs().sum()),0.)

    def test_pairing_preserves_old_scores_vehicle_units_and_benefit_directions(self):
        rows=stage.r.read_csv(self.root/'ABC_control/multiseed_comparison.csv')
        self.assertEqual({r['task'] for r in rows},{'A','B','C'})
        self.assertEqual({r['comparison'] for r in rows},{x[0] for x in stage.models.COMPARISONS})
        for row in rows:
            self.assertEqual(row['training_seeds'],'3');self.assertEqual(row['vehicles_scored'],'1');self.assertEqual(row['bootstrap_replicates'],'20000')
            direction=-1 if row['task']!='C' else 1
            self.assertAlmostEqual(float(row['benefit']),direction*float(row['difference']),places=12)
            self.assertAlmostEqual(float(row['difference']),float(row['candidate_macro'])-float(row['reference_macro']),places=12)
        raw=stage.r.read_csv(self.root/'ABC_control/results_per_vehicle.csv')
        keys=('training_seed','arm','task','scope','field','vehicle_id','method','normalized_mae','ndcg','recall')
        for original in ('AB','complete'):
            old=stage.r.read_csv(self.root/original/'results_per_vehicle.csv')
            tasks={'A','B'} if original=='AB' else {'C'}
            self.assertEqual({tuple(r[k] for k in keys) for r in raw if r['arm'] in ('P','R') and r['task'] in tasks},{tuple(r[k] for k in keys) for r in old})
        # C method, training sequence and numerical outputs stay exactly the

        old=stage.r.read_csv(self.root/'attribution/multiseed_comparison.csv')
        index={(r['comparison'],r['scope'],r['metric']):r for r in rows if r['task']=='C'}
        for row in old:
            label=row['comparison'].replace('history_prior','strong');current=index[(label,row['scope'],row['metric'])]
            for k in ('candidate_macro','reference_macro','benefit','vehicle_interval_lower','vehicle_interval_upper'):self.assertEqual(current[k],row[k])
        source=stage.r.read_csv(self.root/'ABC_control/source_dependence.csv')
        for row in source:
            if row['arm']=='S':
                self.assertEqual(float(row['maximum_latent_zero_output_change']),0.)
                self.assertEqual(row['shared_state_dependence_on_fixed_source'],'False')

    def test_completed_resume_has_no_optimizer_or_forward(self):
        with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer')),patch.object(stage.ab_stage.hybrid,'evaluate',side_effect=AssertionError('No AB forward')),patch.object(stage.stage.previous.old_c,'evaluate',side_effect=AssertionError('No C forward')),patch.object(stage,'ab_probe',side_effect=AssertionError('No probe')):
            result=quiet(stage.run,self.args('ABC_control'))
        self.assertEqual(result['files'],self.report['files'])

    def test_first_AB_training_checkpoint_resumes_identical_all_nine_head_tensors(self):
        original=stage.f.atomic_json;hit=[]
        def interrupt(path,value):
            original(path,value)
            if Path(path).name=='state.json' and Path(path).parent.name=='statistics_only_A' and value.get('completed_steps')==1 and not hit:
                hit.append(str(path));raise KeyboardInterrupt()
        with patch.object(stage.f,'atomic_json',new=interrupt):
            with self.assertRaises(KeyboardInterrupt):quiet(stage.run,self.args('ABC_interrupted'))
        self.assertTrue(hit);quiet(stage.run,self.args('ABC_interrupted'))
        for seed in stage.SEEDS:
            left=stage.models.load_controls(self.root/'ABC_control',seed);right=stage.models.load_controls(self.root/'ABC_interrupted',seed)
            for task in stage.TASKS:
                for k,v in left.readouts[task].head.state_dict().items():torch.testing.assert_close(v,right.readouts[task].head.state_dict()[k],atol=0,rtol=0)

    def test_certified_C_reuse_trains_only_six_AB_heads_and_preserves_C_bytes(self):
        with patch.object(stage.stage.previous.old_c,'evaluate',side_effect=AssertionError('No new C validation')):
            result=quiet(stage.run,self.args('ABC_reuse',True))
        self.assertTrue(result['C_control_reused']);self.assertEqual(result['new_control_updates_by_task'],dict(A=6,B=6,C=0))
        self.assertEqual(result['new_control_updates'],12)
        source=stage.b.read_json(self.root/'attribution/c_temporal_control_run_report.json')
        for entry in result['jobs']:
            if entry['arm']=='S' and entry['job']['task']=='C':
                original=next(e for e in source['jobs'] if e['arm']=='S' and e['seed']==entry['seed'])
                self.assertEqual(entry['job'],original['job']);self.assertTrue(entry['reused'])
        for seed in stage.SEEDS:
            fresh=stage.models.load_controls(self.root/'ABC_control',seed);reused=stage.models.load_controls(self.root/'ABC_reuse',seed)
            for task in stage.TASKS:
                for k,v in fresh.readouts[task].head.state_dict().items():torch.testing.assert_close(v,reused.readouts[task].head.state_dict()[k],atol=0,rtol=0)

    def test_bad_identity_incomplete_reuse_overlap_and_corrupt_snapshot_stop(self):
        args=self.args('ABC_wrong');args.expected_c_seed_config='0'*64
        with self.assertRaisesRegex(ValueError,'Unexpected completed'):quiet(stage.run,args)
        self.assertFalse((self.root/'ABC_wrong').exists())
        with self.assertRaisesRegex(ValueError,'overlaps'):quiet(stage.run,self.args('AB'))
        copied=self.root/'incomplete_C';shutil.copytree(self.root/'attribution',copied);(copied/'completion_state.json').unlink()
        args=self.args('ABC_incomplete');args.reuse_c_control_dir=copied
        with self.assertRaisesRegex(ValueError,'missing'):quiet(stage.run,args)
        self.assertFalse((self.root/'ABC_incomplete').exists())
        copied=self.root/'bad_ABC_control';shutil.copytree(self.root/'ABC_control',copied)
        file=copied/'seed_17/controls/A/head.pt';file.write_bytes(file.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'SHA'):stage.models.load_controls(copied,17)


if __name__=='__main__':unittest.main()
