"""Test train pair batch32."""
import sys
sys.dont_write_bytecode = True

import unittest
import torch

import train_pair_batch32 as b
from test_fit_adaptive_width import fixture, example


class BatchTests(unittest.TestCase):
    def test_training_and_mixed_routes(self):
        torch.set_num_threads(1)
        origin = fixture()
        parts, bundles, rules = b.pair.initialize(origin)
        optimizer = torch.optim.AdamW(parts.parameters(), lr=.0003)
        original = {arm: b.v.frozen_encoder.tensor_digest(parts[arm].heads.state_dict()) for arm in b.pair.ARMS}
        for task in b.v.TASKS:
            examples = [example(task,i,cells=6+i%2) for i in range(32)]
            b.pair.update_task(parts,rules,origin,task,examples,"cpu")
        optimizer.step()
        for arm in b.pair.ARMS:
            self.assertNotEqual(original[arm],b.v.frozen_encoder.tensor_digest(parts[arm].heads.state_dict()))
        router = dict(mean=torch.zeros(31).double(), scale=torch.ones(31).double(),
                      coef=torch.zeros(31).double(),threshold=torch.tensor(.5))
        router["coef"][-1] = 1
        anchor = dict(vehicle_id="s",input_end_ns=5),torch.ones(15).double()
        for task in b.v.TASKS:
            examples = [example(task,i,cells=6+i%2) for i in range(32)]
            rows = [dict(vehicle_id="s",window_id=str(i),span_start_ns=5+i%2) for i in range(32)]
            # Include different A query cutoffs and check the signal-dependent policy.
            if task == "A":
                raw = examples[1]["inputs"]["x"].unflatten(-1,(b.v.n.CHANNELS,b.v.n.FLAGS))
                raw[3,...,5] = 0
            probe = dict(router,coef=torch.linspace(-1,1,31).double())
            oracle = []
            for ex,row in zip(examples,rows):
                x,_,_ = b.p.tensors(ex,"cpu")
                feature = b.p.net.routing_features(x,task,anchor,row)[1]
                oracle.append(b.p.net.route_score(probe,feature))
            ordered = sorted(oracle)
            probe["threshold"] = torch.tensor((ordered[15]+ordered[16])/2,dtype=torch.float64)
            x,_,_ = b.v.frozen_encoder.st.collate(examples)
            actual,_ = b.select_widths(x,task,anchor,rows,probe)
            self.assertEqual(actual.tolist(),[s>float(probe["threshold"]) for s in oracle])
            for size in (32,3):
                outputs,wide,ready,_ = b.forward_batch(bundles,rules,router,task,examples[:size],rows[:size],anchor,"cpu")
                self.assertEqual(wide,[bool(i%2) for i in range(size)])
                self.assertEqual(ready,size//2)
                for i in range(size):
                    x,_,base = b.p.tensors(examples[i],"cpu")
                    entities = base.shape[1]
                    with torch.no_grad():
                        full = bundles["fixed_width"][task](x,base)
                        zero = bundles["adaptive_width"][task]
                        features = b.p.net.routing_features(x,task,anchor,rows[i])[1]
                        ref_wide = b.p.net.route_score(router,features) > float(router["threshold"])
                        self.assertEqual(wide[i],ref_wide)
                        dynamic = b.p.net.predict(zero,x,b.p.net.prepare(zero,x,base),rules,12 if ref_wide else 4)
                    for arm,single in (("fixed_width",full),("adaptive_width",dynamic)):
                        for key,value in single.items():
                            actual = torch.from_numpy(outputs[arm][key][i])
                            actual = actual[:,:entities] if key=="a" else actual[:entities]
                            torch.testing.assert_close(actual,value[0],rtol=2e-4,atol=3e-5)


if __name__ == "__main__":
    unittest.main()
