#!/usr/bin/env python3
"""Test fit fixed width."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import fit_fixed_width as stage

net, n, frozen_encoder = stage.net, stage.n, stage.frozen_encoder


def parent_model():
    torch.manual_seed(31)
    backbone = frozen_encoder.m.hierarchy.GroupedResidualModel("hierarchical", 16, 1, 4)
    encoder = net.enc.RidgeStatisticsEncoder(backbone)
    width = net.enc.FEATURE_WIDTH
    prior = {"A__cell": dict(mean=[0.] * width, scale=[1.] * width, coef=[0.] * width, intercept=.04)}
    first = net.enc.FrozenHybridReadout(encoder, "A", prior).head.state_dict()
    bundle = {"A": frozen_encoder.m.SystemReadout(encoder, prior, first)}
    for task in ("B", "C"):
        bundle[task] = stage.bc.make_model(encoder, task, "contextual", prior, .05)
    neural = frozen_encoder.attach_adapter(bundle, 16)
    with torch.no_grad():
        neural.adapter.network[-1].weight.normal_(std=.02)
        for model in bundle.values():
            for weight in model.head.parameters():
                weight.normal_(std=.015)
    for model in bundle.values():
        model.requires_grad_(False).eval()
    return bundle


def example(task, index=0, cells=6):
    rng = torch.Generator().manual_seed(13 + index)
    types = torch.tensor([n.CELL] * cells + [n.PROBE, n.PACK, n.MOTOR, n.MOTOR, n.VEHICLE])
    times, entities = 13, len(types)
    ids = net.enc.field_ids({"entity_type": types[None]})[0]
    present = ids >= 0
    raw = torch.zeros(times, entities, n.CHANNELS, n.FLAGS)
    raw[..., 0] = torch.randn(times, entities, n.CHANNELS, generator=rng) * present
    for flag in (1, 2, 7):
        raw[..., flag] = present
    inputs = dict(entity_type=types, entity_exists=torch.ones(entities, dtype=torch.bool),
                  elapsed_seconds=torch.arange(1-times, 1, dtype=torch.float32) * 10,
                  time_exists=torch.ones(times, dtype=torch.bool), category_codes=torch.ones(times, 3, dtype=torch.long),
                  category_flags=torch.ones(times, 3, 4), x=raw.flatten(-2))
    targets = dict(field_index=ids, a=torch.zeros(times, entities, n.CHANNELS),
                   b=torch.zeros(entities, n.CHANNELS), c=torch.zeros(entities))
    for key in ("a", "b", "c"):
        targets[key + "_mask"] = torch.zeros_like(targets[key], dtype=torch.bool)
    if task == "A":
        for t, entity, channel in ((3, cells + 1, 0), (times-1, cells+2, 1), (times-1, 0, 0)):
            targets["a"][t, entity, channel] = raw[t, entity, channel, 0]
            targets["a_mask"][t, entity, channel] = True
            raw[t, entity, channel, :5] = 0
            raw[t, entity, channel, 5] = 1
    elif task == "B":
        targets["b"] = torch.randn(entities, n.CHANNELS, generator=rng) * present
        targets["b_mask"] = present
    else:
        targets["c"][:cells] = torch.linspace(0., 1., cells)
        targets["c_mask"][:cells] = True
    return dict(inputs=inputs, targets=targets, past_base=torch.zeros_like(targets["b"]),
                audit=dict(vehicle_id="source_vehicle", window_id=str(index)))


class Dataset:
    def __init__(self):
        self.pools = {task: {"source_vehicle": [0, 1, 2, 3]} for task in stage.TASKS}

    def example(self, index, task):
        return example(task, int(index))


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.parent = parent_model()
        cls.data = Dataset()

    def setUp(self):
        self.config = dict(variants=list(net.VARIANTS), adaptation_seed=17, learning_rate=.001, checkpoint_every=1,
                           weight_decay=.0001, warmup_fraction=.05,
                           settings=dict(steps=4, batch_size=2, accumulation=1, gradient_clip=1., log_every=1))
        self.parts, self.models = stage.initialize(self.parent, self.config, "cpu")
        self.ctx = SimpleNamespace(device=torch.device("cpu"), roles={"source_vehicle": "source"})

    def enable_heads(self):
        with torch.no_grad():
            for head in self.parts["full"].heads.values():
                head.weight.normal_(std=.08)

    def test_initial_outputs_and_shared_state(self):
        for name, bundle in self.models.items():
            self.assertTrue(all(m.encoder is bundle["C"].encoder for m in bundle.values()))
            self.assertEqual(len(stage.check_zero(self.parent, bundle, self.data, "cpu")), 6)
            self.assertEqual(frozen_encoder.tensor_digest(self.parts["full"].state_dict()), frozen_encoder.tensor_digest(self.parts[name].state_dict()))
        self.enable_heads()
        for task in stage.TASKS:
            model = self.models["full"][task]
            inputs, targets, base = frozen_encoder.st.collate([example(task)])
            output = model(inputs, base)
            parent = self.parent[task](inputs, base)
            loss = stage.fit_loss(output, parent, targets, task)
            self.parts["full"].zero_grad(set_to_none=True)
            loss.backward()
            for weight in (model.encoder.branch.key.weight, model.encoder.branch.local_gate.weight,
                           model.encoder.branch.context_gate.weight, model.head.weight):
                self.assertGreater(weight.grad.abs().sum().item(), 0, task)
            self.assertTrue(all(p.grad is None for p in self.parent[task].parameters()))
            self.assertTrue(stage.dependence(model, self.data, "cpu")["depends_on_new_shared_features"])

    @torch.no_grad()
    def test_earlier_a_labels_and_patch_boundary(self):
        self.enable_heads()
        inputs, targets, base = frozen_encoder.st.collate([example("A")])
        model = self.models["full"]["A"]
        self.assertEqual(net.query_positions(inputs, "A").tolist(), [3, 12])
        output = model(inputs, base)["a"]
        delta = output - self.parent["A"](inputs, base)["a"]
        self.assertGreater(delta[:, 3][targets["a_mask"][:, 3]].abs().max().item(), 0)
        self.assertEqual(delta[~targets["a_mask"]].abs().max().item(), 0)
        changed = dict(inputs, x=inputs["x"].clone())

        changed["x"][:, 7:].unflatten(-1, (n.CHANNELS, n.FLAGS))[..., 0] += 100.
        torch.testing.assert_close(model(changed, base)["a"][:, 3], output[:, 3], rtol=0, atol=0)

    @torch.no_grad()
    def test_permutations_padding_hidden_values_and_input_contract(self):
        self.enable_heads()
        for task in stage.TASKS:
            model = self.models["full"][task]
            inputs, _, base = frozen_encoder.st.collate([example(task)])
            output = model(inputs, base)[task.lower()]
            raw = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
            raw[..., 0].masked_fill_(~raw[..., 1].bool(), 12345.)
            torch.testing.assert_close(model(inputs, base)[task.lower()], output, rtol=0, atol=0)
            order = torch.tensor([3, 4, 2, 1, 0, 5, 6, 7, 9, 8, 10])
            swapped = dict(inputs, x=inputs["x"][:, :, order], entity_type=inputs["entity_type"][:, order],
                           entity_exists=inputs["entity_exists"][:, order])
            expected = output[:, :, order] if task == "A" else output[:, order]
            torch.testing.assert_close(model(swapped, base[:, order])[task.lower()], expected, atol=3e-5, rtol=1e-4)
            mixed, _, base2 = frozen_encoder.st.collate([example(task), example(task, cells=10)])
            result = model(mixed, base2)[task.lower()]
            single = result[:1, :, :len(order)] if task == "A" else result[:1, :len(order)]
            torch.testing.assert_close(single, output, atol=3e-5, rtol=1e-4)
            with self.assertRaises(ValueError):
                model(dict(inputs, future_labels=torch.ones(1)), base)

    def test_controls_switch_only_their_mechanism(self):
        inputs, _, _ = frozen_encoder.st.collate([example("B")])
        _, history = net.prepare_history(self.parent["B"].encoder, inputs, net.query_positions(inputs, "B"))
        for name, part in self.parts.items():
            part.branch(history).square().mean().backward()
            self.assertEqual(part.branch.query.weight.grad is None, name == "uniform_time")
            norm = part.branch.rule_output.weight.grad[:, 2 * net.RULES:].abs().sum().item()
            self.assertEqual(norm == 0, name == "additive_rules")

    def test_same_vehicle_macro_and_paired_direction(self):
        rows = []
        for car, field, left, right in (("one", "cell", .1, .2), ("one", "speed", .3, .5),
                                        ("two", "cell", .6, .4), ("other", "cell", 20., 1.)):
            for method, score in (("full", left), ("frozen_encoder", right)):
                row = dict(vehicle_id=car, field=field, task="A", scope="shared_statistical", method=method,
                           common_qualified="True", original_label_qualified="True", mae=str(score),
                           normalized_mae=str(score), rmse=str(score), ndcg="", recall="")
                row.update(dict.fromkeys(stage.r.DENOMINATORS, "45"))
                rows.append(row)
        selected = {"one", "two"}
        first, second = (stage.table(rows, selected, "A", name) for name in ("full", "frozen_encoder"))
        _, cars = stage.pair(first, second, "full_vs_frozen_encoder")
        summary = stage.bc.base.results.intervals(cars)[0]
        self.assertAlmostEqual(summary["left_macro"], .4)
        self.assertAlmostEqual(summary["right_macro"], .375)
        self.assertAlmostEqual(summary["benefit"], -.025)
        self.assertEqual(summary["vehicles_scored"], 2)
        second[0][0]["common_elements"] = "44"
        with self.assertRaisesRegex(ValueError, "denominator"):
            stage.pair(first, second, "mismatch")

    def test_matched_source_training_and_resume(self):
        before = frozen_encoder.tensor_digest(self.parent["A"].encoder.state_dict()), frozen_encoder.heads_digest(self.parent)
        def fit(parts, out):
            with contextlib.redirect_stdout(io.StringIO()):
                stage.fit(self.parent, parts, self.data, self.ctx, self.config, out)
        with tempfile.TemporaryDirectory() as temp:
            good, resumed = Path(temp) / "whole", Path(temp) / "restart"
            good.mkdir()
            resumed.mkdir()
            fit(self.parts, good)
            digest = frozen_encoder.tensor_digest(self.parts.state_dict())
            original = stage.f.atomic_json
            def interrupt(path, value):
                original(path, value)
                if Path(path).name == "state.json" and value["step"] == 2:
                    raise KeyboardInterrupt
            fresh, _ = stage.initialize(self.parent, self.config, "cpu")
            with patch.object(stage.f, "atomic_json", interrupt), self.assertRaises(KeyboardInterrupt):
                fit(fresh, resumed)
            restored, _ = stage.initialize(self.parent, self.config, "cpu")
            fit(restored, resumed)
            self.assertEqual(frozen_encoder.tensor_digest(restored.state_dict()), digest)
            rows = stage.r.read_csv(good / "fit/source_coverage.csv")
            self.assertEqual([row["presentations_per_variant"] for row in rows], ["8"] * 3)
            self.assertEqual(before, (frozen_encoder.tensor_digest(self.parent["A"].encoder.state_dict()), frozen_encoder.heads_digest(self.parent)))
            for model in self.models["full"].values():
                self.assertTrue(stage.dependence(model, self.data, "cpu")["depends_on_new_shared_features"])
            state = stage.b.read_json(resumed / "fit/state.json")
            with (resumed / "fit" / state["checkpoint"]).open("ab") as file:
                file.write(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA"):
                fit(restored, resumed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
