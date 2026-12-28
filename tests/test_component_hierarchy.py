#!/usr/bin/env python3
"""Test component hierarchy."""
import sys
sys.dont_write_bytecode = True
import unittest
import torch
import component_hierarchy as h
import test_neural_pipeline as fixture

CLASSES = (h.ResidualTypedModel, h.GroupedModel, h.GroupedResidualModel)


def hierarchical_mask(types, heads):
    pairs = ((h.n.CELL, h.n.PACK), (h.n.PROBE, h.n.PACK), (h.n.PACK, h.n.CELL), (h.n.PACK, h.n.PROBE),
             (h.n.PACK, h.n.MOTOR), (h.n.PACK, h.n.VEHICLE), (h.n.MOTOR, h.n.PACK), (h.n.MOTOR, h.n.VEHICLE),
             (h.n.VEHICLE, h.n.PACK), (h.n.VEHICLE, h.n.MOTOR))
    allowed = torch.eye(len(types), dtype=torch.bool)
    for source, target in pairs:
        allowed |= (types == source)[:, None] & (types == target)[None, :]
    return (~allowed)[None].repeat(heads, 1, 1)


class ComponentHierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def inputs(self, cells=20, motors=2):
        ep = fixture.motor_episode(cells=cells, motors=motors)
        row, settings = fixture.window(ep)
        return h.n.collate_examples([h.n.make_example(ep, row, fixture.fixtures.scaler(), settings, 'point30_remove')])[0]

    def test_same_random_draws_as_typed_model(self):
        for architecture in ('hierarchical', 'flat'):
            torch.manual_seed(17); typed = h.typed.TypedCoralModel(architecture, 64, 1, 4).state_dict()
            for cls in CLASSES:
                torch.manual_seed(17); state = cls(architecture, 64, 1, 4).state_dict()
                extra = set(state) - set(typed)
                self.assertEqual(extra, {'spatial.mix'} if cls.grouped else set())
                for name, value in typed.items():
                    torch.testing.assert_close(value, state[name], atol=0, rtol=0)
                if cls.grouped:
                    self.assertEqual(float(state['spatial.mix'].abs().sum()), 0.)

    def test_residual_adds_only_the_visible_mean_to_recovery(self):
        x = self.inputs()
        torch.manual_seed(17); typed = h.typed.TypedCoralModel('hierarchical', 64, 1, 4).eval()
        torch.manual_seed(17); residual = h.ResidualTypedModel('hierarchical', 64, 1, 4).eval()
        with torch.no_grad(): left, right = typed(x), residual(x)
        for key in ('b', 'c', 'system', 'encoded'):
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
        base = h.visible_mean(x) * x['entity_exists'][..., None]
        torch.testing.assert_close(right['a'] - left['a'], base[:, None].expand_as(left['a']), atol=1e-6, rtol=1e-6)
        channels = x['x'].reshape(*x['x'].shape[:3], h.CHANNELS, h.FLAGS)
        visible = channels[..., 1].bool() & channels[..., 7].bool()
        self.assertTrue(bool(visible.any()) and bool((~visible).any()))
        mean = h.visible_mean(x)
        for entity, channel in ((0, 0), (len(x['entity_type'][0]) - 1, 0)):
            seen = visible[0, :, entity, channel]
            expected = channels[0, :, entity, channel, 0][seen].mean() if seen.any() else torch.tensor(0.)
            torch.testing.assert_close(mean[0, entity, channel], expected, atol=1e-6, rtol=1e-6)

    def test_original_counterfactual_suite_all_variants(self):
        ep = fixture.motor_episode(cells=20, motors=2); row, settings = fixture.window(ep)
        for cls in CLASSES:
            for architecture in ('hierarchical', 'flat'):
                checks = h.n.check_neural_window(ep, row, fixture.fixtures.scaler(), settings, cls(architecture, 64, 1, 4))
                self.assertTrue(all(checks.values()), (cls.__name__, architecture))

    def test_grouped_pack_update_does_not_depend_on_cell_count(self):
        torch.manual_seed(5)
        typed_block = h.typed.TypedSpatial(h.n.AttentionBlock(64, 4), 64, 4)
        grouped_block = h.GroupedTypedSpatial(h.typed.TypedSpatial(h.n.AttentionBlock(64, 4), 64, 4))
        cell, others = torch.randn(64), torch.randn(3, 64)
        outputs = {}
        for count in (10, 200):
            types = torch.tensor([h.n.CELL] * count + [h.n.PACK, h.n.MOTOR, h.n.VEHICLE])
            x = torch.cat((cell.expand(count, 64), others))[None]
            mask, padding = hierarchical_mask(types, 4), torch.zeros(1, len(types), dtype=torch.bool)
            with torch.no_grad():
                outputs[count] = [block(x, types[None], mask, padding)[0, count:] for block in (typed_block, grouped_block)]
        self.assertGreater(float((outputs[10][0] - outputs[200][0]).abs().max()), 1e-3)
        torch.testing.assert_close(outputs[10][1], outputs[200][1], atol=1e-5, rtol=1e-5)

    def test_mixed_padding_missing_groups_and_finite_gradients(self):
        examples = []
        for cells, motors in ((80, 1), (200, 2)):
            ep = fixture.motor_episode(cells=cells, motors=motors); row, settings = fixture.window(ep)
            examples.append(h.n.make_example(ep, row, fixture.fixtures.scaler(), settings, 'point30_remove'))
        inputs, _ = h.n.collate_examples(examples)
        for cls in (h.GroupedModel, h.GroupedResidualModel):
            model = cls('hierarchical', 64, 1, 4).eval()
            with torch.no_grad():
                batch, single = model(inputs), model(h.n.collate_examples(examples[:1])[0])
            size = single['encoded'].shape[2]
            torch.testing.assert_close(batch['encoded'][:1, :, :size], single['encoded'], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(batch['a'][:1, :, :size], single['a'], atol=2e-6, rtol=2e-5)
            for kind in (h.n.CELL, h.n.PROBE, h.n.MOTOR):
                changed = {k: v.clone() for k, v in inputs.items()}
                changed['entity_exists'][changed['entity_type'] == kind] = False
                model.zero_grad(set_to_none=True)
                out = model.train()(changed)
                (out['a'].square().mean() + out['b'].square().mean() + out['c'].square().mean()).backward()
                self.assertTrue(all(bool(torch.isfinite(v).all()) for v in out.values()))
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))
                self.assertGreater(float(model.spatial.mix.grad.abs().sum()), 0)
                model.eval()

    def test_variant_exports_roundtrip_and_reject_other_versions(self):
        x = self.inputs()
        for label, variant in h.VARIANTS.items():
            model = variant.model('hierarchical', 64, 1, 4).eval(); api = variant.task_api()
            payload = dict(version=variant.version, architecture='hierarchical', width=64, layers=1, heads=4,
                           encoder_state=api.encoder_state(model), encoder_digest=api.encoder_digest(model))
            loaded = variant.load_encoder_payload(payload)
            self.assertIs(type(loaded), variant.model)
            with torch.no_grad(): torch.testing.assert_close(model(x)['encoded'], loaded(x)['encoded'], atol=0, rtol=0)
            wrapper = variant.wrapper_api(); wrapped = wrapper.export_payload(payload)
            self.assertEqual(wrapper.encoder_digest(wrapper.load_encoder_payload(wrapped)), wrapped['encoder_digest'])
            for other in h.VARIANTS.values():
                if other is not variant:
                    with self.assertRaises(ValueError): other.load_encoder_payload(payload)
            with self.assertRaises(ValueError): h.typed.load_encoder_payload(payload)


if __name__ == '__main__': unittest.main()
