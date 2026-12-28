#!/usr/bin/env python3
"""Test train expanded encoder."""
import sys
sys.dont_write_bytecode = True
from train_expanded_encoder import *

def self_test():
    import unittest
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    import test_a_budget as budget
    import test_neural_pipeline as nf

    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root = fixture.ComponentHierarchyCampaignTests.root
            with contextlib.redirect_stdout(io.StringIO()):
                budget.run(SimpleNamespace(hierarchy_dir=cls.root/'hierarchy', output_dir=cls.root/'refine_long', pretrain_steps=4, device='cpu', resume=True))
                m.run(SimpleNamespace(parent_dir=cls.root/'refine_long', output_dir=cls.root/'refine_A', device='cpu', resume=True, audit_only=False))
                bc.run(SimpleNamespace(parent_dir=cls.root/'refine_A', output_dir=cls.root/'refine_BC', resume=True))
                frozen_encoder.run(frozen_encoder.parser().parse_args(['--parent-dir', str(cls.root/'refine_BC'), '--output-dir', str(cls.root/'frozen_encoder'), '--steps', '3', '--hidden', '16', '--resume']))
                cls.before = {p: f.sha256(p) for p in cls.root.rglob('*') if p.is_file()}
                cls.report = run(cls.args('refined'))

        @classmethod
        def args(cls, name):
            return parser().parse_args(['--parent-dir', str(cls.root/'frozen_encoder'), '--output-dir', str(cls.root/name),
                                       '--steps', '3', '--hidden', '16', '--checkpoint-every', '1', '--monitor-every', '1', '--monitor-windows', '1', '--resume'])

        def test_pilot_ABC_frozen_heads_and_readonly_parent(self):
            self.assertEqual(self.report['new_head_updates'], 0)
            self.assertEqual(self.report['config']['parent_encoder_version'], 'frozen_encoder')
            self.assertFalse(self.report['checks']['A_evaluated'])
            self.assertFalse(self.report['checks']['C_evaluated'])
            for phase in ('parent', 'candidate'):
                for task in ('A', 'C'): self.assertFalse((self.root/'refined'/(phase+'_'+task)).exists())
            self.assertEqual(self.report['new_encoder_adapter_updates'], 3)
            for path, sha in self.before.items(): self.assertEqual(f.sha256(path), sha, str(path))
            old = frozen_encoder.load_bundle(self.root/'frozen_encoder'); new = load_bundle(self.root/'refined')
            self.assertEqual(heads_digest(old), heads_digest(new))
            self.assertEqual(tensor_digest(old['A'].encoder.neural.state_dict()), tensor_digest(new['A'].encoder.neural.backbone.state_dict()))
            self.assertGreater(float(old['A'].encoder.neural.adapter.network[-1].weight.abs().sum()), 0)
            self.assertTrue(all(x.encoder is new['A'].encoder for x in new.values()))
            self.assertIs(new['A'].baseline.encoder, new['A'].encoder)
            self.assertGreater(float(new['A'].encoder.neural.adapter.network[-1].weight.abs().sum()), 0)
            self.assertEqual({r['task'] for r in r.read_csv(self.root/'refined/scores.csv')}, set(EVALUATION_TASKS))
            self.assertFalse(self.report['checks']['seed_stability_tested'])
            self.assertTrue(self.report['pilot_only'])
            self.assertFalse(self.report['full_development_validation'])
            self.assertEqual(self.report['pilot_inventory']['source_vehicles'], ['1 (1)'])
            self.assertEqual(self.report['pilot_inventory']['validation_vehicles'], ['1 (2)'])

        def test_zero_equivalence_gradient_only_in_adapter(self):
            bundle = frozen_encoder.load_bundle(self.root/'frozen_encoder')
            ep = nf.motor_episode(cells=20, motors=2); row, settings = nf.window(ep)
            inputs, targets = n.collate_examples([n.make_example(ep, row, nf.fixtures.scaler(), settings, 'B')])
            history = torch.randn_like(targets['b'])
            with torch.no_grad(): old = {t: bundle[t](inputs, history)[t.lower()] for t in TASKS}
            hsha = heads_digest(bundle); neural = attach_adapter(bundle, 16)
            bsha = tensor_digest(neural.backbone.state_dict())
            with torch.no_grad():
                for t in TASKS: torch.testing.assert_close(bundle[t](inputs, history)[t.lower()], old[t], atol=0, rtol=0)
            state = neural(inputs)
            for task in TASKS:
                direct = differentiable_output(bundle[task], task, inputs, history, state['encoded'])[task.lower()]
                torch.testing.assert_close(direct, old[task], atol=0, rtol=0)
            objective, _ = field_mae(differentiable_output(bundle['B'], 'B', inputs, history, state['encoded'])['b'], targets)
            objective.backward()
            self.assertGreater(float(neural.adapter.network[-1].weight.grad.abs().sum()), 0)
            verify_fixed(bundle, neural, hsha, bsha)
            with self.assertRaises(ValueError): neural(dict(inputs, task='B'))

        def test_nonzero_equivalence_and_input_boundaries(self):
            bundle = load_bundle(self.root/'refined')
            class Inference(nn.Module):
                def __init__(self, model, task): super().__init__(); self.model, self.task = model, task
                def forward(self, inputs):
                    history = inputs['x'].new_zeros((len(inputs['x']), inputs['x'].shape[2], n.CHANNELS))
                    return {self.task.lower(): self.model(inputs, history)[self.task.lower()]}
            ep = nf.motor_episode(cells=20, motors=2); row, settings = nf.window(ep)
            for task in TASKS:
                self.assertTrue(all(n.check_neural_window(ep, row, nf.fixtures.scaler(), settings, Inference(bundle[task], task)).values()))
            examples = []
            for cells, motors in ((80, 1), (200, 2)):
                ep = nf.motor_episode(cells=cells, motors=motors); row, settings = nf.window(ep)
                examples.append(n.make_example(ep, row, nf.fixtures.scaler(), settings, 'B'))
            mixed, targets = n.collate_examples(examples); single = n.collate_examples(examples[:1])[0]
            for task in ('B', 'C'):
                model = Inference(bundle[task], task)
                with torch.no_grad():
                    both, alone = model(mixed)[task.lower()], model(single)[task.lower()]
                    z = bundle[task].encoder.neural(mixed)['encoded']
                    history = torch.zeros_like(targets['b'])
                    direct = differentiable_output(bundle[task], task, mixed, history, z)[task.lower()]
                torch.testing.assert_close(both, direct, atol=0, rtol=0)
                torch.testing.assert_close(both[:1, :alone.shape[1]], alone, atol=2e-6, rtol=2e-5)

        def test_resume_training_and_validation_exact_no_target(self):
            verify = bc.base.d.Archives.verify
            def guard(archives, episode):
                if episode['vehicle_id'] == '1 (3)': raise AssertionError('Target accessed')
                return verify(archives, episode)
            atomic = f.atomic_json
            for phase in ('train', 'validation'):
                hit = []
                def interrupt(path, value):
                    atomic(path, value); path = Path(path)
                    wanted = (path.parent.name == 'adaptation' and path.name == 'state.json' and value.get('completed_steps') == 1) if phase == 'train' else ('candidate_B' in path.parts and path.name.endswith('.state.json'))
                    if wanted and not hit: hit.append(path); raise KeyboardInterrupt()
                args = self.args('resume_'+phase)
                with contextlib.redirect_stdout(io.StringIO()), patch.object(bc.base.d.Archives, 'verify', new=guard):
                    with patch.object(f, 'atomic_json', new=interrupt), self.assertRaises(KeyboardInterrupt): run(args)
                    self.assertTrue(hit)
                    run(args)
                expected = torch.load(self.root/'refined/shared_encoder.pt', weights_only=True)
                actual = torch.load(args.output_dir/'shared_encoder.pt', weights_only=True)
                self.assertEqual(tensor_digest(expected['adapter']), tensor_digest(actual['adapter']))
                self.assertEqual(r.read_csv(self.root/'refined/scores.csv'), r.read_csv(args.output_dir/'scores.csv'))

        def test_reject_preprocessing_parent_and_nested_export_tamper(self):
            import copy
            base = bc.load_bundle(self.root/'refine_BC')
            with self.assertRaisesRegex(ValueError, 'Expected trained frozen_encoder'):
                attach_adapter(base, 16)
            saved = torch.load(self.root/'refined/shared_encoder.pt', weights_only=True)
            verify_export(saved, saved)
            changed = copy.deepcopy(saved)
            key = next(iter(changed['parent_payload']['adapter']))
            changed['parent_payload']['adapter'][key].add_(1.)
            with self.assertRaisesRegex(ValueError, 'tensors changed'):
                verify_export(changed, saved)
            args = self.args('wrong_parent')
            args.parent_dir = self.root/'refine_BC'
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises((ValueError, FileNotFoundError)):
                run(args)
            self.assertFalse(args.output_dir.exists())

        def test_completed_resume_and_tamper(self):
            with contextlib.redirect_stdout(io.StringIO()), patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No training')):
                self.assertEqual(run(self.args('refined')), self.report)
            path = self.root/'refined/frozen_heads.pt'; raw = path.read_bytes()
            try:
                path.write_bytes(raw+b'x')
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError): run(self.args('refined'))
            finally: path.write_bytes(raw)

        def test_monitor_spans_and_checkpoint_provenance(self):
            root=self.root/'refined';plan=b.read_json(root/'source_monitor_plan.json')
            parent=control.completed_input((self.root/'refine_BC').resolve(),bc.PREFIX,bc.STATUS)
            records=b.read_json(Path(parent['config']['supervised_dir'])/'source_manifest.json')['records']
            excluded=set(plan['excluded_indices']);mon=[r for task in TASKS for r in plan['monitor'][task]]
            for i,record in enumerate(records):
                if i in excluded:continue
                window=record['window']
                start=min(int(window['span_start_ns']),int(window['input_start_ns']))
                end=max(int(window['span_end_ns']),int(window['label_end_ns']),int(window['input_end_ns'])+300_000_000_000)+15_000_000_000
                for chosen in mon:
                    if chosen['vehicle_id']==window['vehicle_id']:
                        self.assertTrue(end < chosen['protected_start_ns'] or start > chosen['protected_end_ns'])
            for task in TASKS:
                self.assertTrue(all(r['index'] not in excluded for r in plan['training_probe'][task]))
            rows=r.read_csv(root/'monitor_trajectory.csv')
            self.assertEqual({int(row['step']) for row in rows},{0,1,2,3})
            self.assertEqual({row['split'] for row in rows},{'monitor','training_probe'})
            initial=[row for row in rows if row['step']=='0']
            self.assertTrue(all(float(row['output_drift'])==0 for row in initial))
            saved=torch.load(root/'adaptation/encoder_update_000003.pt',weights_only=True)
            self.assertEqual(len(saved['monitor_files']),8)
            self.assertTrue((root/'B_diagnostics_summary.csv').is_file())

        def test_A_live_gradients_match_original_frozen_head(self):
            bundle=load_bundle(self.root/'refined');neural=bundle['A'].encoder.neural
            neural.adapter.requires_grad_(True)

            # exercise a nonzero frozen neural head without altering any file.
            with torch.no_grad(): bundle['A'].baseline.head.neural.weight.normal_(0,.01)
            ep=nf.motor_episode(cells=20,motors=2);row,settings=nf.window(ep)
            example=n.make_example(ep,row,nf.fixtures.scaler(),settings,'point30_remove')
            inputs,targets=n.collate_examples([example])
            state=neural(inputs);actual=differentiable_A(bundle['A'],inputs,state['encoded'])['a']
            # Compare head math on the exact same latent tensor. MHA eval
            # fastpaths may differ in last bits from gradient-enabled attention.
            with patch.object(neural,'forward',return_value=state), torch.no_grad():
                expected=bundle['A'](inputs)['a']
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            hsha=heads_digest(bundle);bsha=tensor_digest(neural.backbone.state_dict())
            field_error(actual,targets['a'],targets,'a').backward()
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in neural.adapter.parameters() if p.grad is not None),0)
            verify_fixed(bundle,neural,hsha,bsha)

        def test_multiscale_layer_is_causal(self):
            ep=nf.motor_episode(cells=20,motors=2);row,settings=nf.window(ep)
            inputs=n.collate_examples([n.make_example(ep,row,nf.fixtures.scaler(),settings,'B')])[0]
            B,T,E,_=inputs['x'].shape;P=(T+n.PATCH_POINTS-1)//n.PATCH_POINTS
            adapter=DynamicResidual(64,16).eval()
            with torch.no_grad():adapter.network[-1].weight.normal_(0,.01)
            latent=torch.randn(B,P,E,64);changed=latent.clone();changed[:,-1]+=100
            with torch.no_grad():left=adapter(latent,inputs);right=adapter(changed,inputs)
            torch.testing.assert_close(left[:,:-1],right[:,:-1],atol=0,rtol=0)
            self.assertGreater(float((left[:,-1]-right[:,-1]).abs().sum()),0)

        def test_pilot_caps_and_no_outside_reads(self):
            cars=[f'source_{i}' for i in range(40)]+[f'validation_{i}' for i in range(30)]+['target']
            roles={car:('source' if car.startswith('source') else 'validation' if car.startswith('validation') else 'target') for car in cars}
            manifest={'records':[dict(window=dict(vehicle_id=car),tasks=list(TASKS)) for car in cars if car.startswith('source')]}
            context=SimpleNamespace(roles=roles,source_manifest=manifest,qualified={})
            with patch.object(bc.base.d,'task_fields',return_value={'synthetic_field'}):
                first=select_pilot(context,24,12);second=select_pilot(context,24,12)
                small=select_pilot(context,8,4)
            self.assertEqual(first.pilot,second.pilot)
            self.assertEqual(len(first.pilot['source_vehicles']),24)
            self.assertEqual(sum(role=='validation' for role in first.roles.values()),12)
            self.assertTrue(set(small.pilot['source_vehicles']) <= set(first.pilot['source_vehicles']))
            self.assertTrue(set(small.pilot['validation_vehicles']) <= set(first.pilot['validation_vehicles']))
            self.assertEqual(first.roles['target'],'target')
            self.assertEqual(sum(role=='validation' for role in context.roles.values()),30)
            dataset=PilotSourceData.__new__(PilotSourceData)
            dataset.selected=set(first.pilot['source_vehicles']);dataset.records=manifest['records']
            outside=next(i for i,r0 in enumerate(dataset.records) if r0['window']['vehicle_id'] not in dataset.selected)
            with patch.object(transfer.SourceData,'example',side_effect=AssertionError('Raw data must not be opened')):
                with self.assertRaises(ValueError):dataset.example(outside,'B')

        def test_all_source_selection_and_defaults(self):
            args = parser().parse_args([])
            self.assertEqual((args.steps, args.source_vehicles, args.validation_vehicles), (16000, 0, 12))
            cars = [f'source_{i}' for i in range(60)] + [f'validation_{i}' for i in range(30)] + ['target']
            roles = {car: ('source' if car.startswith('source') else 'validation' if car.startswith('validation') else 'target') for car in cars}
            manifest = {'records': [dict(window=dict(vehicle_id=car), tasks=list(TASKS)) for car in cars if car.startswith('source')]}
            ctx = SimpleNamespace(roles=roles, source_manifest=manifest, qualified={})
            with patch.object(bc.base.d, 'task_fields', return_value={'field'}):
                all_sources = select_pilot(ctx, 0, 12)
                bounded = select_pilot(ctx, 24, 12)
                self.assertEqual(all_sources.pilot['validation_vehicles'], bounded.pilot['validation_vehicles'])
                self.assertEqual(set(all_sources.pilot['source_vehicles']), {c for c in cars if roles[c] == 'source'})
                self.assertTrue(all_sources.pilot['all_source_vehicles_selected'])
                self.assertFalse(bounded.pilot['all_source_vehicles_selected'])
                self.assertEqual(sum(role == 'validation' for role in all_sources.roles.values()), 12)
                self.assertNotIn('target', all_sources.pilot['source_vehicles'])
                with self.assertRaises(ValueError): select_pilot(ctx, -1, 12)
            self.assertTrue(self.report['all_source_vehicles_selected'])
            self.assertEqual(self.report['config']['pilot_inventory']['source_selection'], 'all_frozen_manifest_source_vehicles')

        def test_B_only_validation_eligibility(self):
            ctx = SimpleNamespace(roles={'s': 'source', 'v': 'validation'},
                source_manifest={'records': [dict(window=dict(vehicle_id='s'), tasks=list(TASKS))]}, qualified={})
            with patch.object(bc.base.d, 'task_fields', side_effect=lambda car, task, q: {'field'} if task == 'B' else set()):
                selected = select_pilot(ctx, 0, 12)
                self.assertEqual(selected.pilot['validation_vehicles'], ['v'])
            with patch.object(bc.base.d, 'task_fields', return_value=set()):
                with self.assertRaisesRegex(ValueError, 'validation pilot has no original B'):
                    select_pilot(ctx, 0, 12)
            ctx.source_manifest['records'][0]['tasks'] = ['B']
            with self.assertRaisesRegex(ValueError, 'source pilot has no A'):
                select_pilot(ctx, 0, 12)

        def test_skipped_A_logs_are_missing_not_zero(self):
            rows = r.read_csv(self.root/'refined/adaptation/training_log.csv')
            self.assertEqual([row['A_updated'] for row in rows], ['True', 'False', 'True'])
            self.assertEqual(rows[1]['A_mae'], '')
            self.assertEqual(rows[1]['A_prediction_drift'], '')
            self.assertNotEqual(rows[0]['A_mae'], '')
            saved = torch.load(self.root/'refined/adaptation/encoder_update_000003.pt', weights_only=True)
            self.assertIsNone(saved['logs'][1]['A_mae'])
            self.assertFalse(saved['logs'][1]['A_updated'])

        def test_live_reports_and_resume_rebuild(self):
            args = self.args('live_reports')
            write = train.atomic_csv
            hit = []
            def interrupt(path, rows):
                write(path, rows)
                if Path(path).resolve() == (args.output_dir/'objective_gradient_diagnostics.csv').resolve() and not hit:
                    hit.append(True)
                    self.assertEqual(b.read_json(args.output_dir/'adaptation/state.json')['completed_steps'], 1)
                    self.assertEqual({int(row['step']) for row in r.read_csv(args.output_dir/'monitor_trajectory.csv')}, {0, 1})
                    raise KeyboardInterrupt()
            with contextlib.redirect_stdout(io.StringIO()):
                with patch.object(train, 'atomic_csv', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    run(args)
                self.assertTrue(hit)
                (args.output_dir/'monitor_trajectory.csv').unlink()
                (args.output_dir/'objective_gradient_diagnostics.csv').write_text('stale derived content')
                run(args)
            for filename in ('monitor_trajectory.csv', 'monitor_fields.csv', 'objective_gradient_diagnostics.csv', 'scores.csv'):
                self.assertEqual(r.read_csv(args.output_dir/filename), r.read_csv(self.root/'refined'/filename))
            actual = torch.load(args.output_dir/'shared_encoder.pt', weights_only=True)
            expected = torch.load(self.root/'refined/shared_encoder.pt', weights_only=True)
            self.assertEqual(tensor_digest(actual['adapter']), tensor_digest(expected['adapter']))

        def test_monitor_and_checkpoint_intervals_may_differ(self):
            args = self.args('different_intervals')
            args.monitor_every = 2
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            rows = r.read_csv(args.output_dir/'monitor_trajectory.csv')
            self.assertEqual({int(row['step']) for row in rows}, {0, 2, 3})
            self.assertEqual(b.read_json(args.output_dir/'adaptation/state.json')['completed_steps'], 3)

        def test_source_schedule_balanced_and_seed_bound(self):
            class Dataset:
                pools = {'B': {'s1': list(range(5)), 's2': list(range(5, 10))}}
                def example(self, index, task): return index
            a = SourceSchedule(Dataset(), {'s1': 'source', 's2': 'source'}, 17)
            b0 = SourceSchedule(Dataset(), {'s1': 'source', 's2': 'source'}, 17)
            first = [a.sample('B', i, 1)[0] for i in range(10)]
            self.assertEqual(first, [b0.sample('B', i, 1)[0] for i in range(10)])
            self.assertEqual(len(set(first)), 10)
            self.assertTrue(all((first[i] < 5) != (first[i+1] < 5) for i in range(0, 10, 2)))
            with self.assertRaises(ValueError): SourceSchedule(Dataset(), {'s1': 'source', 's2': 'target'}, 17)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(self_test())
