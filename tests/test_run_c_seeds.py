#!/usr/bin/env python3
"""Test run c seeds."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_c_seeds as stage
import test_neural_pipeline as fixture

p=stage.stage.previous.old_c


def quiet(call,*args):
    with contextlib.redirect_stdout(io.StringIO()):return call(*args)


class CSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp=tempfile.TemporaryDirectory(prefix='coral_C_seeds_');cls.addClassCleanup(cls.temp.cleanup);cls.root=Path(cls.temp.name)
        inputs=cls.root/'input';inputs.mkdir()
        for index,car in enumerate(('1 (1)','1 (2)','1 (3)')):
            rows=fixture.fixtures.operating_data_rows(4501)
            for row in rows:row['SOC']+=index
            p.f.pd.DataFrame(rows).to_csv(inputs/(car+'.csv'),encoding='utf-8-sig',index=False)
        split=cls.root/'split.json';p.f.dump_json(split,dict(scope='development',source=['1 (1)'],validation=['1 (2)'],target=['1 (3)']))
        with contextlib.redirect_stdout(io.StringIO()):
            p.f.prepare(p.f.parser().parse_args(['prepare','--input-dir',str(inputs),'--output-dir',str(cls.root/'prepared'),'--input-format','csv','--resume']))
            p.f.fit(p.f.parser().parse_args(['fit','--data-dir',str(cls.root/'prepared'),'--split-file',str(split),'--output-dir',str(cls.root/'scaler')]))
            fixture.v.validate(cls.root/'prepared',cls.root/'scaler/source_scaler.json',cls.root/'validation')
            p.b.run_baselines(cls.root/'prepared',cls.root/'scaler/source_scaler.json',cls.root/'validation/input_validation.json',cls.root/'baselines',True)
            base=cls.base()
            p.train.run(p.train.parser().parse_args(base+['--output-dir',str(cls.root/'supervised'),'--device','cpu','--steps','2','--validate-every','2','--checkpoint-every','1','--source-windows-per-vehicle','8','--batch-size','1','--accumulation','1','--width','64','--layers','1','--cpu-threads','1','--resume']))
            shared=base+['--supervised-dir',str(cls.root/'supervised'),'--device','cpu','--resume']
            stage.ab_stage.pretrain.run(stage.ab_stage.pretrain.parser().parse_args(shared+['--output-dir',str(cls.root/'pretrain'),'--steps','5']))
            p.transfer.run(p.transfer.parser().parse_args(shared+['--pretrain-dir',str(cls.root/'pretrain'),'--output-dir',str(cls.root/'transfer'),'--steps','2']))
            p.r.run(p.r.parser().parse_args(base+['--supervised-dir',str(cls.root/'supervised'),'--output-dir',str(cls.root/'ridge'),'--resume']))
            p.prior.run(p.prior.parser().parse_args(shared+['--pretrain-dir',str(cls.root/'pretrain'),'--transfer-dir',str(cls.root/'transfer'),'--ridge-dir',str(cls.root/'ridge'),'--output-dir',str(cls.root/'hybrid'),'--steps','2']))
            p.run(p.parser().parse_args(shared+['--ridge-shared-dir',str(cls.root/'hybrid'),'--output-dir',str(cls.root/'C'),'--steps','2']))
            freeze=stage.ab_stage.freeze
            freeze.create(freeze.parser().parse_args(['create','--resume','--expected-ridge-config',cls.digest('hybrid/ridge_shared_config.json'),'--expected-c-config',cls.digest('C/c_structure_config.json')]+base+cls.upstream()+['--c-structure-dir',str(cls.root/'C'),'--output-dir',str(cls.root/'candidate')]))
            stage.stage.previous.run(stage.stage.previous.parser().parse_args(cls.common('ranking')))
            stage.stage.run(stage.stage.parser().parse_args(cls.common('bounded')+['--ranking-dir',str(cls.root/'ranking'),'--expected-ranking-config',cls.digest('ranking/c_ranking_config.json')]))
            stage.ab_stage.run(stage.ab_stage.parser().parse_args(base+cls.upstream()+['--device','cpu','--resume','--candidate-dir',str(cls.root/'candidate'),'--expected-candidate-sha256',p.f.sha256(cls.root/'candidate/candidate_manifest.json'),'--output-dir',str(cls.root/'AB')]))
        cls.originals={str(path):p.f.sha256(path) for name in ('prepared','scaler','validation','baselines','supervised','pretrain','transfer','ridge','hybrid','C','candidate','ranking','bounded','AB') for path in (cls.root/name).rglob('*') if path.is_file()}
        cls.evaluated=[];cls.seen=set();old_evaluate=stage.stage.previous.old_c.evaluate;old_verify=stage.d.Archives.verify
        def final_only(model,task,phase,*args):
            cls.evaluated.append((task,phase))
            if task!='C' or phase!='final':raise AssertionError('Only four new C final evaluations')
            return old_evaluate(model,task,phase,*args)
        def guard(archives,episode):
            cls.seen.add(episode['vehicle_id'])
            if episode['vehicle_id']=='1 (3)':raise AssertionError('No target archives')
            return old_verify(archives,episode)
        with patch.object(stage.ab_stage.pretrain,'new_model',side_effect=AssertionError('No new pretraining')),patch.object(stage.ab_stage.hybrid,'evaluate',side_effect=AssertionError('No AB evaluation')),patch.object(stage.stage,'calibrate',side_effect=AssertionError('No source refit')),patch.object(stage.stage.previous.old_c,'evaluate',new=final_only),patch.object(stage.d.Archives,'verify',new=guard):
            cls.report=quiet(stage.run,cls.args('complete'))

    @classmethod
    def digest(cls,relative):return p.b.canonical_hash(p.b.read_json(cls.root/relative))

    @classmethod
    def base(cls):
        return ['--data-dir',str(cls.root/'prepared'),'--scaler-file',str(cls.root/'scaler/source_scaler.json'),'--input-validation-file',str(cls.root/'validation/input_validation.json'),'--baseline-dir',str(cls.root/'baselines')]

    @classmethod
    def upstream(cls):
        result=[]
        for key,path in (('supervised-dir','supervised'),('pretrain-dir','pretrain'),('transfer-dir','transfer'),('ridge-dir','ridge'),('ridge-shared-dir','hybrid')):result.extend(['--'+key,str(cls.root/path)])
        return result

    @classmethod
    def common(cls,name):
        return cls.base()+cls.upstream()+['--c-structure-dir',str(cls.root/'C'),'--output-dir',str(cls.root/name),'--device','cpu','--resume','--expected-ridge-config',cls.digest('hybrid/ridge_shared_config.json'),'--expected-c-config',cls.digest('C/c_structure_config.json')]

    @classmethod
    def args(cls,name):
        return stage.parser().parse_args(cls.common(name)+['--ranking-dir',str(cls.root/'ranking'),'--expected-ranking-config',cls.digest('ranking/c_ranking_config.json'),'--bounded-dir',str(cls.root/'bounded'),'--expected-bounded-config',cls.digest('bounded/c_bounded_config.json'),'--seed-controls-dir',str(cls.root/'AB'),'--expected-ab-config',cls.digest('AB/seed_controls_config.json')])

    def test_only_four_new_C_heads_original_AB_pretraining_scale_and_inputs_immutable(self):
        self.assertEqual(self.report['status'],stage.STATUS);self.assertEqual(self.report['new_C_updates'],8)
        self.assertEqual(self.report['new_pretrain_updates'],0);self.assertEqual(self.report['new_AB_updates'],0)
        self.assertFalse(self.report['source_scale_refitted']);self.assertTrue(self.report['seed17_C_reused'])
        self.assertEqual(self.evaluated,[('C','final')]*4);self.assertNotIn('1 (3)',self.seen)
        self.assertEqual({e['seed'] for e in self.report['jobs'] if not e['reused']},{29,43})
        for file,sha in self.originals.items():self.assertEqual(p.f.sha256(Path(file)),sha,file)
        budget=p.r.read_csv(self.root/'complete/matched_source_budgets.csv')
        self.assertEqual(len(budget),6);self.assertEqual(len({row['source_sequence_budget_sha256'] for row in budget}),1)
        self.assertEqual({row['parameters'] for row in budget},{'395'})

    def test_six_ABC_snapshots_have_exact_encoder_AB_and_C_checkpoint_bytes(self):
        lineage={(int(row['training_seed']),row['arm']):row for row in p.r.read_csv(self.root/'AB/encoder_lineage.csv')}
        episode=fixture.motor_episode(cells=20,motors=2);window,settings=fixture.window(episode)
        for entry in self.report['jobs']:
            seed,arm=entry['seed'],entry['arm'];folder=self.root/'complete'/('seed_'+str(seed))/arm
            self.assertEqual((folder/'encoder.pt').read_bytes(),Path(lineage[(seed,arm)]['encoder_file']).read_bytes())
            job=entry['job'];original=Path(entry['root'])/(job['architecture']+'_C')/job['head_checkpoint']
            self.assertEqual((folder/'heads/C/head.pt').read_bytes(),original.read_bytes())
            bundle=stage.results.load_seed_bundle(self.root/'complete',seed,arm)
            self.assertTrue(all(model.encoder is bundle.encoder for model in bundle.readouts.values()))
            for task,phase in (('A','point30_remove'),('B','B')):
                old=next(e for e in p.b.read_json(self.root/'AB/seed_controls_run_report.json')['jobs'] if e['seed']==seed and e['arm']==arm and e['job']['task']==task)
                file=Path(old['root'])/('statistics_neural_'+task)/old['job']['head_checkpoint']
                self.assertEqual((folder/'heads'/task/'head.pt').read_bytes(),file.read_bytes())
                saved=torch.load(file,weights_only=True)
                reference=p.enc.FrozenHybridReadout(p.enc.load_encoder_payload(torch.load(folder/'encoder.pt',weights_only=True)),task,p.c.models_from_head(saved['head']),True)
                reference.head.load_state_dict(saved['head'])
                example=p.n.make_example(episode,window,fixture.fixtures.scaler(),settings,phase);inputs,target=p.n.collate_examples([example]);base=torch.zeros_like(target['b'])
                with torch.no_grad():torch.testing.assert_close(reference(inputs,base)[task.lower()],bundle.readouts[task](inputs,base)[task.lower()],atol=0,rtol=0)

    def test_three_seed_vehicle_aggregation_does_not_triple_vehicle_count(self):
        summary=p.r.read_csv(self.root/'complete/multiseed_comparison.csv')
        self.assertEqual({row['comparison'] for row in summary},{'P_vs_R','P_vs_history_prior','R_vs_history_prior'})
        for row in summary:
            self.assertEqual(int(row['training_seeds']),3);self.assertEqual(int(row['vehicles_scored']),1)
            self.assertEqual(int(row['bootstrap_replicates']),20000)
            self.assertIn('vehicle_only',row['interval_scope'])
        self.assertEqual(len(p.r.read_csv(self.root/'complete/ABC_encoder_alignment.csv')),6)
        ledger=p.r.read_csv(self.root/'complete/resource_ledger.csv')
        self.assertEqual(sum(int(row['new_updates']) for row in ledger),8)
        self.assertEqual(sum(row['reused']=='True' for row in ledger),2)
        self.assertEqual((self.root/'complete/source_scale.json').read_bytes(),(self.root/'bounded/source_scale.json').read_bytes())

    def test_completed_resume_has_no_new_optimizer_scale_or_model_evaluation(self):
        with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer')),patch.object(stage.stage,'calibrate',side_effect=AssertionError('No scale')),patch.object(stage.stage.previous.old_c,'evaluate',side_effect=AssertionError('No C forward')):
            result=quiet(stage.run,self.args('complete'))
        self.assertEqual(result['files'],self.report['files'])

    def test_interrupted_C_stage_resumes_identical_four_head_tensors(self):
        with patch.object(stage.stage.previous.old_c,'evaluate',side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):quiet(stage.run,self.args('interrupted'))
        report=quiet(stage.run,self.args('interrupted'))
        expected={(e['seed'],e['arm']):e for e in self.report['jobs']}
        for entry in report['jobs']:
            if entry['reused']:continue
            other=expected[(entry['seed'],entry['arm'])];job=entry['job'];name=job['architecture']+'_C/'+job['head_checkpoint']
            a=torch.load(Path(entry['root'])/name,weights_only=True)['head'];z=torch.load(Path(other['root'])/name,weights_only=True)['head']
            for key,value in a.items():torch.testing.assert_close(value,z[key],atol=0,rtol=0)

    def test_wrong_identity_output_overlap_and_corrupt_snapshot_are_rejected(self):
        args=self.args('wrong');args.expected_ab_config='0'*64
        with self.assertRaisesRegex(ValueError,'Unexpected completed'):quiet(stage.run,args)
        with self.assertRaisesRegex(ValueError,'overlaps'):quiet(stage.run,self.args('AB'))
        copied=self.root/'bad_snapshot';shutil.copytree(self.root/'complete',copied)
        file=copied/'seed_29/P/heads/C/head.pt';file.write_bytes(file.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'SHA'):stage.results.load_seed_bundle(copied,29)

    def test_AB_nested_completion_marker_is_required_before_any_new_C_work(self):
        copied=self.root/'bad_AB';shutil.copytree(self.root/'AB',copied)
        (copied/'seed_29/pretrain/completion_state.json').unlink()
        args=self.args('bad_AB_output');args.seed_controls_dir=copied
        with self.assertRaisesRegex(ValueError,'SHA'):quiet(stage.run,args)
        self.assertFalse((self.root/'bad_AB_output').exists())


if __name__=='__main__':unittest.main()
