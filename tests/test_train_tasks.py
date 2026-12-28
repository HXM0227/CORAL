#!/usr/bin/env python3
"""Test train tasks."""
import sys
sys.dont_write_bytecode = True

import contextlib
import csv
import io
import json
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n
import training_data as d
import task_metrics as m
import train_tasks as train
import test_neural_pipeline as fixture


class MetricTests(unittest.TestCase):
    def test_warmup_cosine_has_registered_endpoints(self):
        self.assertAlmostEqual(train.learning_rate(1, 1000, .0003, .05), .000006)
        self.assertAlmostEqual(train.learning_rate(50, 1000, .0003, .05), .0003)
        self.assertEqual(train.learning_rate(1000, 1000, .0003, .05), 0.)
        self.assertGreater(train.learning_rate(51, 1000, .0003, .05), train.learning_rate(750, 1000, .0003, .05))

    def test_byte_lru_keeps_a_real_memory_bound(self):
        cache = d.ByteLRU(32)
        cache.put('a', np.zeros(4, np.float32)); cache.put('b', np.zeros(4, np.float32))
        cache.get('a'); cache.put('c', np.zeros(4, np.float32))
        self.assertIsNone(cache.get('b')); self.assertIsNotNone(cache.get('a')); self.assertLessEqual(cache.used, 32)
        cache.put('too_large', np.zeros(100, np.float32)); self.assertIsNone(cache.get('too_large'))

    def test_macro_averages_fields_inside_vehicle_before_vehicles(self):
        rows = [dict(task='B', scope='all_real', field=field, method='neural', vehicle_id=vehicle, common_qualified=True,
                     common_windows=40, common_elements=100, mae=value, rmse=value, normalized_mae=value, ndcg=None, recall=None)
                for vehicle, field, value in [('one','soc',1.),('one','speed',3.),('two','soc',10.)]]
        summary = m.summarize(rows)
        self.assertEqual(m.selection_score(summary, 'B'), 6.)

    def test_missing_baseline_changes_only_shared_denominator(self):
        example = {'audit': {'phase': 'B'}, 'targets': {'b': torch.tensor([[1.,3.]]), 'b_mask': torch.tensor([[True,True]]),
                   'field_index': torch.tensor([[n.FIELD_ID['soc'],n.FIELD_ID['soc']]])}}
        counter = defaultdict(b.new_counter)
        m.add_regression(counter, example, np.array([[2.,5.]]), {'last': np.array([[2.,np.nan]])}, {'soc'}, {'fields': {'soc': {'scale': 2.}}}, 1)
        self.assertEqual(counter[('soc','all_real')]['common_elements'], 2)
        self.assertEqual(counter[('soc','shared_statistical')]['common_elements'], 1)
        self.assertEqual(counter[('soc','all_real')]['sum_abs']['neural'], 3.)
        self.assertEqual(counter[('soc','shared_statistical')]['sum_abs']['neural'], 2.)

    def test_originally_unqualified_car_keeps_zero_rows(self):
        coverage, metrics = m.finalize(defaultdict(b.new_counter), 'car', 'B', {'car': {('B','H300','soc'): False}}, {'fields': {'soc': {'scale':1.}}})
        self.assertTrue(coverage); self.assertTrue(metrics)
        self.assertTrue(all(not row['common_qualified'] and row['common_windows']==0 for row in coverage))
        self.assertTrue(all(row['mae'] is None for row in metrics))

    def test_ranking_requires_all_input_cell_scores_before_future_mask(self):
        example = {'layout': {'cell':[0,1,2,3]}, 'targets': {'c_mask':torch.tensor([True,True,True,False])}}
        ranking = {'eligible':True,'eligible_cells':np.array([True,True,True,False]),'relevance':np.array([1.,.5,0.,0.]),
                   'relevant_set':np.array([True,False,False,False]),'k':1}
        counters = defaultdict(b.new_counter)
        m.add_ranking(counters, example, np.array([.5,.5,.5,.5]), {'bias':np.array([.5,.5,.5,np.nan])}, ranking, 0)
        self.assertEqual(counters[('low_voltage_ranking','all_real')]['common'],1)
        self.assertEqual(counters[('low_voltage_ranking','shared_statistical')]['common'],0)
        self.assertAlmostEqual(counters[('low_voltage_ranking','all_real')]['sum_recall']['neural'],1/3)

    def test_statistical_slots_match_true_multi_motor_and_exclude_categories(self):
        ep, scaler = fixture.motor_episode(), fixture.fixtures.scaler()
        row, settings = fixture.window(ep)
        for task in ('A','B'):
            example = n.make_example(ep,row,scaler,settings,d.TASK_PHASE[task])
            values = m.statistical_predictions(ep,row,scaler,task,example)
            seed = int(__import__('hashlib').sha256(row['window_id'].encode()).hexdigest()[:8],16)
            inputs,_=f.make_input(ep,0,30,scaler,scenario='point' if task=='A' else 'none',seed=seed,fraction=.3,pack_voltage_policy='remove' if task=='A' else 'keep')
            expected = b.group_predictions(inputs,'motor', inputs['elapsed_seconds'] if task=='A' else [300.], b.REGRESSION_METHODS[:-1] if task=='A' else b.REGRESSION_METHODS)
            for method in values:
                for j in range(4):
                    entity,channel=m.slot('motor',j,example['layout'])
                    actual=values[method][:,entity,channel] if task=='A' else values[method][entity,channel]
                    np.testing.assert_allclose(actual,expected[method][:,j] if task=='A' else expected[method][0,j],equal_nan=True)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.SourceProbeTests.setUpClass(); cls.root=fixture.SourceProbeTests.root

    @classmethod
    def tearDownClass(cls): fixture.SourceProbeTests.tearDownClass()

    def args(self,name):
        return train.parser().parse_args(['--data-dir',str(self.root/'prepared'),'--scaler-file',str(self.root/'scaler/source_scaler.json'),
            '--input-validation-file',str(self.root/'validation/input_validation.json'),'--baseline-dir',str(self.root/'baselines'),
            '--output-dir',str(self.root/name),'--device','cpu','--steps','4','--validate-every','2','--checkpoint-every','1',
            '--batch-size','1','--accumulation','1','--source-windows-per-vehicle','8','--width','16','--layers','1','--cpu-threads','1','--resume'])

    def run_quiet(self,args):
        with contextlib.redirect_stdout(io.StringIO()): return train.run(args)

    def test_six_task_specific_jobs_and_all_qualified_validation_windows(self):
        args=self.args('complete');report=self.run_quiet(args)
        self.assertEqual(report['status'],'complete_supervised_development');self.assertEqual(len(report['jobs']),6)
        self.assertFalse(report['target_used']);self.assertFalse(report['source_scaler_refitted'])
        self.assertFalse(report['pretraining_complete']);self.assertFalse(report['Ridge_baseline_complete'])
        manifest=b.read_json(args.output_dir/'source_manifest.json')
        self.assertEqual(manifest['source_vehicles'],['1 (1)'])
        self.assertTrue(all(r['window']['vehicle_id']=='1 (1)' for r in manifest['records']))
        for job in report['jobs']:
            folder=args.output_dir/f"{job['architecture']}_{job['task']}"
            self.assertEqual(job['completed_optimizer_updates'],4)
            self.assertEqual(set(job['evaluations']),{'2','4'})
            with (folder/'training_log.csv').open(encoding='utf-8-sig') as handle: logs=list(csv.DictReader(handle))
            self.assertEqual({r['task'] for r in logs},{job['task']})
            self.assertTrue(all(sum(json.loads(row['supervision_by_field']).values())==int(row['real_supervision_elements']) for row in logs))
            self.assertTrue(all(sum(json.loads(row['source_window_presentations_by_vehicle']).values())==1 for row in logs))
            with (folder/'validation/step_000004/validation_coverage.csv').open(encoding='utf-8-sig') as handle: rows=list(csv.DictReader(handle))
            self.assertEqual({r['vehicle_id'] for r in rows},{'1 (2)'})
            self.assertTrue(any(int(r['label_windows'])>=40 for r in rows))
        with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('cannot retrain after completion')):
            repeated=self.run_quiet(args)
        self.assertEqual(report['jobs'],repeated['jobs'])

    def test_fresh_training_never_loads_probe_or_pretrained_weights(self):
        args=self.args('fresh');args.tasks=['B'];args.models=['flat']
        with patch.object(torch,'load',side_effect=AssertionError('fresh training must not load weights')):
            report=self.run_quiet(args)
        self.assertEqual(report['jobs'][0]['initialization'],'fresh_random_not_probe_or_pretraining')

    def test_only_requested_task_head_is_updated(self):
        args=self.args('task_head');args.tasks=['A'];args.models=['flat'];report=self.run_quiet(args)
        saved=torch.load(args.output_dir/'flat_A'/report['jobs'][0]['final_checkpoint'],weights_only=True)['model']
        torch.manual_seed(args.seed);initial=n.CoralModel('flat',args.width,args.layers,args.heads).state_dict()
        self.assertTrue(torch.equal(saved['predict.weight'],initial['predict.weight']))
        self.assertTrue(torch.equal(saved['rank.weight'],initial['rank.weight']))
        self.assertFalse(torch.equal(saved['restore.weight'],initial['restore.weight']))

    def test_no_target_archive_is_read_by_training_or_validation(self):
        args=self.args('role_access');args.tasks=['B'];args.models=['flat'];original=d.Archives.verify;seen=set()
        def guard(archives,episode):
            seen.add(episode['vehicle_id'])
            self.assertNotEqual(episode['vehicle_id'],'1 (3)')
            return original(archives,episode)
        with patch.object(d.Archives,'verify',new=guard): self.run_quiet(args)
        self.assertEqual(seen,{'1 (1)','1 (2)'})

    def test_best_checkpoint_direction_differs_for_error_and_ranking(self):
        for task, scores in [('B',[.1,.2]),('C',[.9,.8])]:
            args=self.args('best_'+task);args.tasks=[task];args.models=['flat']
            with patch.object(m,'selection_score',side_effect=scores): report=self.run_quiet(args)
            self.assertEqual(report['jobs'][0]['best_validation_step'],2)
            self.assertEqual(report['jobs'][0]['final_checkpoint'],'checkpoint_000004.pt')

    def test_committed_optimizer_resume_matches_uninterrupted_model(self):
        args=self.args('interrupted');args.tasks=['B'];args.models=['flat']
        original=torch.optim.AdamW.step;updates=0
        def fail(optimizer,*a,**kw):
            nonlocal updates
            updates+=1
            if updates==3: raise KeyboardInterrupt()
            return original(optimizer,*a,**kw)
        with patch.object(torch.optim.AdamW,'step',new=fail):
            with self.assertRaises(KeyboardInterrupt): self.run_quiet(args)
        self.assertEqual(b.read_json(args.output_dir/'flat_B/state.json')['completed_steps'],2)
        with patch.object(torch.optim.AdamW,'step',autospec=True,side_effect=original) as calls: resumed=self.run_quiet(args)
        self.assertEqual(calls.call_count,2)
        other=self.args('uninterrupted');other.tasks=['B'];other.models=['flat'];direct=self.run_quiet(other)
        one=torch.load(args.output_dir/'flat_B'/resumed['jobs'][0]['final_checkpoint'],weights_only=True)
        two=torch.load(other.output_dir/'flat_B'/direct['jobs'][0]['final_checkpoint'],weights_only=True)
        self.assertTrue(all(torch.equal(one['model'][key],two['model'][key]) for key in one['model']))

    def test_interrupted_validation_is_completed_before_more_training(self):
        args=self.args('validation_interrupt');args.tasks=['C'];args.models=['flat']
        with patch.object(train,'evaluate',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): self.run_quiet(args)
        self.assertEqual(b.read_json(args.output_dir/'flat_C/state.json')['completed_steps'],2)
        original=train.evaluate
        with patch.object(train,'evaluate',side_effect=original) as calls: report=self.run_quiet(args)
        self.assertEqual([call.args[2] for call in calls.call_args_list],[2,4]);self.assertEqual(set(report['jobs'][0]['evaluations']),{'2','4'})

    def test_modified_window_cache_stops_and_preserves_failure_status(self):
        args=self.args('cache_modified');args.tasks=['B'];args.models=['flat'];self.run_quiet(args)
        path=next((args.output_dir/'source_cache').glob('*/*.npz'))
        with path.open('ab') as handle: handle.write(b'changed')
        with self.assertRaisesRegex(ValueError,'cache changed'): self.run_quiet(args)
        self.assertEqual(b.read_json(args.output_dir/'training_status.json')['status'],'failed_or_interrupted')

    def test_modified_source_manifest_is_refused(self):
        args=self.args('manifest_modified');args.tasks=['A'];args.models=['flat'];self.run_quiet(args)
        path=args.output_dir/'source_manifest.json';value=b.read_json(path);value['records'][0]['window']['window_id']='edited';f.dump_json(path,value)
        with self.assertRaisesRegex(ValueError,'frozen training manifest changed'): self.run_quiet(args)

    def test_modified_completed_validation_table_is_refused(self):
        args=self.args('metrics_modified');args.tasks=['B'];args.models=['flat'];self.run_quiet(args)
        path=args.output_dir/'flat_B/validation/step_000004/validation_summary.csv'
        with path.open('a') as handle: handle.write('edited\n')
        with self.assertRaisesRegex(ValueError,'validation table digest changed'): self.run_quiet(args)

    def test_modified_weights_are_refused(self):
        args=self.args('weights_modified');args.tasks=['B'];args.models=['flat'];report=self.run_quiet(args)
        path=args.output_dir/'flat_B'/report['jobs'][0]['final_checkpoint']
        with path.open('ab') as handle: handle.write(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint version or digest changed'): self.run_quiet(args)

    def test_changed_configuration_and_foreign_directory_are_refused(self):
        args=self.args('config_changed');args.tasks=['B'];args.models=['flat'];self.run_quiet(args);args.batch_size=2
        with self.assertRaisesRegex(ValueError,'cannot resume'): self.run_quiet(args)
        args.output_dir=self.root/'foreign';args.output_dir.mkdir();(args.output_dir/'keep.txt').write_text('keep')
        with self.assertRaisesRegex(ValueError,'nonempty directory'): self.run_quiet(args)
        self.assertEqual((args.output_dir/'keep.txt').read_text(),'keep')

    def test_final_report_recovery_does_not_repeat_training(self):
        args=self.args('report_recovery');args.tasks=['B'];args.models=['flat'];self.run_quiet(args)
        (args.output_dir/'flat_B/job_report.json').unlink()
        with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('cannot retrain')): report=self.run_quiet(args)
        self.assertEqual(report['jobs'][0]['completed_optimizer_updates'],4)

    def test_duplicate_qualification_records_are_refused(self):
        roles={'1 (1)':'source','1 (2)':'validation','1 (3)':'target'}
        path=self.root/'duplicate_qualification.csv'
        with (self.root/'baselines/task_qualification.csv').open(encoding='utf-8-sig') as handle: rows=list(csv.DictReader(handle))
        f.write_csv(path,rows+[rows[0]],list(rows[0]))
        with self.assertRaisesRegex(ValueError,'duplicate task field'): d.load_qualifications(path,roles)


if __name__ == '__main__': unittest.main()
