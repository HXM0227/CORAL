"""Test fit adaptive width."""
import sys
sys.dont_write_bytecode = True

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

import fit_adaptive_width as p
from test_fit_fixed_width import Dataset, example, parent_model


def fixture():
    parent = parent_model()
    parts, bundles = p.v.initialize(parent, dict(variants=["full"], adaptation_seed=17), "cpu")
    with torch.no_grad():
        for head in parts["full"].heads.values():
            head.weight.normal_(std=.03)
    bundle = bundles["full"]
    for model in bundle.values():
        model.requires_grad_(False).eval()
    return bundle


class WidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_parent_prefix_and_gradient(self):
        bundle = fixture()
        rules = p.net.WidthRules(bundle["A"].encoder.branch)
        for task, model in bundle.items():
            x, targets, base = p.tensors(example(task), "cpu")
            shared = p.net.prepare(model, x, base)
            parent = model(x, base)
            actual = p.net.predict(model, x, shared, rules, 12)
            for k in parent:
                torch.testing.assert_close(actual[k], parent[k])
            narrow = p.net.predict(model, x, shared, rules, 4)
            rules.zero_grad(set_to_none=True)
            p.v.fit_loss(narrow, parent, targets, task).backward()
            self.assertGreater(rules.local.weight.grad[:4].abs().sum().item(), 0)
            self.assertEqual(rules.local.weight.grad[4:].count_nonzero().item(), 0)
            self.assertFalse(any(t.grad is not None for t in model.parameters()))
            old = narrow[task.lower()].detach()
            with torch.no_grad():
                rules.local.bias[4:].add_(1)
            torch.testing.assert_close(p.net.predict(model,x,shared,rules,4)[task.lower()], old)
            with torch.no_grad():
                rules.local.bias[4:].sub_(1)

    def test_mask_future_and_disjoint_history(self):
        x, _, _ = p.tensors(example("A"), "cpu")
        row = dict(vehicle_id="s", span_start_ns=10)
        anchor = dict(vehicle_id="s", input_end_ns=10), torch.ones(15)
        original, cold, available = p.net.routing_features(x,"A",anchor,row)
        self.assertFalse(available)
        self.assertEqual(cold[15:].count_nonzero(), 0)
        raw = x["x"].unflatten(-1,(p.v.n.CHANNELS,p.v.n.FLAGS))
        raw[:,4:,...,0] += 500
        raw[...,0].masked_fill_(~raw[...,1].bool(), -999.)
        current, hot, available = p.net.routing_features(x,"A",anchor,dict(row,span_start_ns=11))
        torch.testing.assert_close(current, original)
        self.assertTrue(available)
        self.assertTrue(hot[-1])
        with self.assertRaises(ValueError):
            p.net.routing_features(x,"A",anchor,dict(row,vehicle_id="other"))

    def test_fit_calibrate_online_and_matched_replay(self):
        bundle = fixture()
        data = Dataset()
        data.records = [dict(window=dict(vehicle_id="source_vehicle",window_id=str(i),
                            input_end_ns=10*i+5,span_start_ns=10*i)) for i in range(4)]
        ctx = SimpleNamespace(device="cpu", roles={"source_vehicle":"source"})
        args = SimpleNamespace(seed=17,steps=2,windows=4)
        rules = p.net.WidthRules(bundle["A"].encoder.branch)
        with tempfile.TemporaryDirectory() as folder:
            p.fit(bundle,rules,data,ctx,args,Path(folder).resolve(),"fixture")
            state = p.v.frozen_encoder.tensor_digest(rules.state_dict())
            p.fit(bundle,rules,data,ctx,args,Path(folder).resolve(),"fixture")
            self.assertEqual(state,p.v.frozen_encoder.tensor_digest(rules.state_dict()))
            routers, audit = p.calibrate(bundle,rules,data,ctx,args)
            self.assertEqual(len(audit),12)
            encoder = p.net.SharedWidthEncoder(bundle["A"].encoder, rules, routers)
            deployed = {t: p.net.RoutedTask(m, encoder) for t, m in bundle.items()}
            for task, model in deployed.items():
                self.assertIs(model.encoder, deployed["A"].encoder)
                x, _, base = p.tensors(example(task), "cpu")
                row = data.records[0]["window"]
                width, _, ready = encoder.decide(x, task, None, row, "history")
                self.assertFalse(ready)
                actual = model(x, base, anchor=None, row=row)
                expected = p.net.predict(bundle[task], x, p.net.prepare(bundle[task], x, base), rules, width)
                torch.testing.assert_close(actual, expected)
            rows = []
            for task, model in bundle.items():
                for i in range(4):
                    rows.append(p.score_window(model,rules,routers,args,example(task,i),data.records[i]["window"],
                        (data.records[0]["window"],torch.ones(15)),"cpu"))
            _, summary = p.summarize(rows,17)
            for task in p.v.TASKS:
                matched = [r for r in summary if r["task"] == task and r["arm"].startswith("matched_")]
                self.assertEqual(len({r["rule_MACs"] for r in matched}),1)
                oracle = next(r for r in matched if r["arm"] == "matched_oracle")
                self.assertGreaterEqual(oracle["benefit"],-1e-8)


def real_inputs(sample_dir, scaler_file):
    """Exercise the archived small-vehicle split with a disposable test parent."""
    import csv
    import json

    scaler = json.loads(scaler_file.read_text(encoding="utf-8"))
    split = scaler["split"]
    sources = split["source"]
    validator, = split["validation"]
    cars = set(sources + [validator])
    p.require(validator not in sources and not cars.intersection(split["target"]), "Overlapping smoke split")
    ctx = SimpleNamespace(device="cpu", archives=p.d.Archives(sample_dir.resolve(), 128 * 2**20),
        scaler=scaler, settings=p.v.b.read_json(sample_dir/"run_manifest.json")["settings"],
        roles={car: "source" for car in sources})
    def selected(name):
        with (sample_dir/name).open(encoding="utf-8-sig", newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["vehicle_id"] in cars]
    episodes = {r["episode_id"]: r for r in selected("episodes.csv")}
    windows = sorted(selected("windows.csv"), key=lambda r: p.digest(r["window_id"]))
    examples, records = {}, []
    data = SimpleNamespace(pools={t: {} for t in p.v.TASKS}, records=records,
                           example=lambda index, task: examples[index, task])
    validation = []
    for car in sorted(cars):
        for task in p.v.TASKS:
            ids = []
            for row in windows:
                if row["vehicle_id"] != car or not p.d.candidate(row, task):
                    continue
                ep, local = ctx.archives.bounded(row, episodes[row["episode_id"]])
                ex = p.v.n.make_example(ep, local, scaler, ctx.settings, p.d.TASK_PHASE[task])
                if not ex["targets"][task.lower()+"_mask"].any():
                    continue
                ex["past_base"] = (torch.from_numpy(p.v.bc.hybrid.br.protocol_base(ep, local, scaler)[0])
                                   if task == "B" else torch.zeros_like(ex["targets"]["b"]))
                i = len(records)
                records.append(dict(window=row))
                examples[i, task] = ex
                ids.append(i)
                if car == validator:
                    validation.append((row, task, ex))
                if len(ids) == 4:
                    break
            p.require(len(ids) == 4, "Real-input smoke requires four windows per car/task")
            if car in sources:
                data.pools[task][car] = ids
    torch.set_num_threads(1)
    bundle = fixture()
    rules = p.net.WidthRules(bundle["A"].encoder.branch)
    args = SimpleNamespace(seed=17, steps=4, windows=4)
    with tempfile.TemporaryDirectory() as folder:
        p.fit(bundle, rules, data, ctx, args, Path(folder).resolve(), "real-input-fixture")
        routers, audit = p.calibrate(bundle, rules, data, ctx, args)
        first = min((r for r in windows if r["vehicle_id"] == validator), key=lambda r: int(r["input_end_ns"]))
        anchors = {t: p.profile(ctx, first, episodes[first["episode_id"]], t) for t in p.v.TASKS}
        rows = [p.score_window(bundle[t], rules, routers, args, ex, r, anchors[t], "cpu")
                for r, t, ex in validation]
        _, summary = p.summarize(rows, args.seed)
    print(json.dumps(dict(parent="test_fixture", source=sources, validation=validator, updates=args.steps,
                          calibration=len(audit), scored=len(rows), historical=sum(r["history_available"] for r in rows),
                          wide=sum(r["history_width"] == 12 for r in rows), endpoints=len(summary))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["real-inputs"]:
        import argparse
        parser = argparse.ArgumentParser(description="Real-input smoke test with synthetic weights")
        parser.add_argument("--sample-dir", type=Path, required=True)
        parser.add_argument("--scaler-file", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        real_inputs(args.sample_dir, args.scaler_file)
    else:
        unittest.main()
