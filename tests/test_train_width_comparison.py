"""Test train width comparison."""
import sys
sys.dont_write_bytecode = True

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import train_width_comparison as train
from test_fit_adaptive_width import fixture, Dataset


class PairTraining(unittest.TestCase):
    def test_independent_heads_resume_and_inference(self):
        torch.set_num_threads(1)
        origin = fixture()
        data = Dataset()
        data.records = [dict(window=dict(vehicle_id="source_vehicle", window_id=str(i), span_start_ns=i*10,
                                         input_end_ns=i*10+5)) for i in range(4)]
        ctx = SimpleNamespace(device="cpu", roles={"source_vehicle":"source"})
        cfg = dict(settings=dict(steps=3, batch_size=2, gradient_clip=1.), adaptation_seed=17,
                   learning_rate=.0003, warmup_fraction=.05, checkpoint_every=1, weight_decay=.0001)
        digest = train.v.frozen_encoder.tensor_digest
        self.assertEqual(train.coverage_steps(data.pools,2),2)
        parts, bundles, rules = train.initialize(origin)
        original = digest(parts["fixed_width"].state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            other = folder/"uninterrupted"
            other.mkdir()
            train.fit(parts,rules,origin,data,ctx,cfg,other)
            expected = digest(parts.state_dict())
            parts,bundles,rules = train.initialize(origin)
            original_update = train.update_task
            def interrupt(*args):
                if (folder/"fit_state.json").exists():
                    raise KeyboardInterrupt()
                return original_update(*args)
            with patch.object(train,"update_task",side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train.fit(parts,rules,origin,data,ctx,cfg,folder)
            parts,bundles,rules = train.initialize(origin)
            train.fit(parts,rules,origin,data,ctx,cfg,folder)
            self.assertEqual(expected,digest(parts.state_dict()))
            for arm in train.ARMS:
                self.assertNotEqual(original,digest(parts[arm].state_dict()))
                for task in train.v.TASKS:
                    model = bundles[arm][task]
                    self.assertIs(model.encoder,bundles[arm]["A"].encoder)
                    self.assertFalse(torch.equal(model.head.weight,origin[task].head.weight))
                self.assertFalse(torch.equal(parts[arm].branch.query.weight,origin["A"].encoder.branch.query.weight))
            self.assertNotEqual(digest(parts["fixed_width"].heads.state_dict()),digest(parts["adaptive_width"].heads.state_dict()))
            for m in origin.values():
                self.assertTrue(all(w.grad is None for w in m.parameters()))
            routers = train.calibrate(bundles,rules,data,ctx,folder,"fixture")
            route = train.CandidatePath(bundles,rules,routers)
            for t in train.v.TASKS:
                pair = SimpleNamespace(model=bundles["fixed_width"][t],encoder=route)
                sample = data.example(0,t)
                row = data.records[0]["window"]
                outputs,w,_,_ = train.evaluation.compare_window(pair,sample,None,row,"cpu")
                x,_,base = train.p.tensors(sample,"cpu")
                zero = bundles["adaptive_width"][t]
                expected_zero = train.p.net.predict(zero,x,train.p.net.prepare(zero,x,base),rules,w)
                for arm, result in (("fixed_width",pair.model(x,base)),("adaptive_width",expected_zero)):
                    torch.testing.assert_close(torch.from_numpy(outputs[arm][t.lower()]),result[t.lower()][0])


if __name__ == "__main__":
    unittest.main()
