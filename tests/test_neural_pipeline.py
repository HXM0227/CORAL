#!/usr/bin/env python3
"""Test neural pipeline."""
import sys
sys.dont_write_bytecode = True

import contextlib
import csv
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import preprocess as f
import validate_inputs as v
import statistical_baselines as b
import neural_pipeline as n
import training_checks as p
import test_preprocess as fixtures


def window(ep):
    args = fixtures.settings()
    args.input_seconds, args.horizons = [300], [300]
    row = next(f.make_windows(ep, f.align_episode(ep), "test_episode", "1 (test)", f.metadata_for("1 (test)", {}, "population"), args))
    return row, vars(args)


def motor_episode(cells=4, motors=2):
    ep = fixtures.episode(81, cells)
    for name in f.MOTOR_FIELDS: ep["scalar_valid"][:, f.SCALAR_NAMES.index(name)] = False
    ep["motor_ids"] = np.array([str(i+1) for i in range(motors)])
    ep["motor_fields"] = np.array(f.MOTOR_FIELDS)
    ep["motor_values"] = np.tile(np.arange(motors*2, dtype=np.float32), (81, 1))+10.
    ep["motor_valid"] = np.ones(ep["motor_values"].shape, bool)
    ep["motor_quality"] = np.zeros(ep["motor_values"].shape, np.uint8)
    return ep


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.ep = motor_episode()
        self.row, self.settings = window(self.ep)
        self.scaler = fixtures.scaler()

    def example(self, phase="B", ep=None, input_mode="all"):
        ep = self.ep if ep is None else ep
        row, settings = window(ep)
        return n.make_example(ep, row, self.scaler, settings, phase, input_mode=input_mode)

    def models(self):
        return [n.CoralModel(kind, 16, 1, 4).eval() for kind in ("flat", "hierarchical")]

    def test_default_capacity_exactly_equal(self):
        counts = [sum(x.numel() for x in n.CoralModel(kind).parameters()) for kind in ("flat", "hierarchical")]
        self.assertEqual(counts, [232498, 232498])

    def test_all_heads_shapes_real_masks_and_backward(self):
        for model in self.models():
            for phase in n.PHASES:
                example = self.example(phase)
                inputs, targets = n.collate_examples([example])
                outputs = model(inputs)
                self.assertEqual(outputs["a"].shape, (1, 31, 10, 7))
                self.assertEqual(outputs["b"].shape, (1, 10, 7))
                loss, count = n.supervised_loss(outputs, targets)
                self.assertIsNotNone(loss); self.assertGreater(count, 0)
                loss.backward()
                self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))
                model.zero_grad(set_to_none=True)

    def test_real_neural_counterfactuals_two_architectures(self):
        for model in self.models():
            checks = n.check_neural_window(self.ep, self.row, self.scaler, self.settings, model)
            self.assertEqual(len(checks), 14)
            self.assertTrue(all(checks.values()))

    def test_forward_rejects_raw_identity_or_targets(self):
        inputs, targets = n.collate_examples([self.example()])
        for model in self.models():
            with self.assertRaisesRegex(ValueError, "requires allowed inputs only"): model(dict(inputs, target=targets))
            with self.assertRaisesRegex(ValueError, "requires allowed inputs only"): model(dict(inputs, vehicle_id="secret"))

    def test_zero_cells_zero_motors_and_variable_entity_padding(self):
        empty = self.example(ep=motor_episode(0, 0))
        large = self.example(ep=motor_episode(9, 3))
        batch, _ = n.collate_examples([empty, large])
        single, _ = n.collate_examples([empty])
        length = empty["inputs"]["x"].shape[1]
        for model in self.models():
            with torch.no_grad():
                original, combined = model(single), model(batch)
            self.assertTrue(all(torch.isfinite(v).all() for v in combined.values()))
            trimmed = {key: value[:1, :, :length] if key in ("a", "encoded") else value[:1, :length] if key in ("b", "c") else value[:1] for key, value in combined.items()}
            n.assert_outputs_equal(original, trimmed, "variable-length padding")

    def test_padding_and_invisible_tensor_placeholders_are_ignored(self):
        inputs, _ = n.collate_examples([self.example("tail60_remove"), self.example(ep=motor_episode(8, 3))])
        changed = {key: value.clone() for key, value in inputs.items()}
        features = changed["x"].reshape(2, 31, changed["x"].shape[2], 7, 9)
        invisible = ~features[..., 1].bool()
        features[..., 0][invisible] = float("nan")
        features[..., 4][invisible] = float("nan")
        changed["x"][~changed["entity_exists"][:, None, :, None].expand_as(changed["x"])] = float("nan")
        for model in self.models():
            with torch.no_grad(): n.assert_outputs_equal(model(inputs), model(changed), "placeholder contamination")

    def test_batch_reordering_preserves_outputs(self):
        batch, _ = n.collate_examples([self.example("point30_remove"), self.example(ep=motor_episode(8, 3))])
        reordered = {key: value.flip(0) for key, value in batch.items()}
        for model in self.models():
            with torch.no_grad():
                expected, actual = model(batch), model(reordered)
                n.assert_outputs_equal(expected, {key: value.flip(0) for key, value in actual.items()}, "batch order")

    def test_raw_cell_probe_motor_permutation_through_loader(self):
        original = self.example()
        for group in ("cell", "probe", "motor"):
            altered = {key: value.copy() for key, value in self.ep.items()}
            if group == "motor":
                columns = np.array([2, 3, 0, 1]); altered["motor_ids"] = altered["motor_ids"][::-1]
            else: columns = np.arange(altered[group+"_values"].shape[1])[::-1]
            for suffix in ("values", "valid", "quality"): altered[group+"_"+suffix] = altered[group+"_"+suffix][:, columns]
            counter = self.example(ep=altered)
            permutation = torch.arange(original["inputs"]["x"].shape[1])
            selected = original["layout"][group]
            permutation[selected] = permutation[selected].flip(0)
            inputs, _ = n.collate_examples([original]); changed, _ = n.collate_examples([counter])
            for model in self.models():
                with torch.no_grad(): n.assert_outputs_equal(model(inputs), model(changed), "component permutation", permutation)

    def test_time_backbone_does_not_read_later_patches(self):
        inputs, _ = n.collate_examples([self.example()])
        changed = {key: value.clone() for key, value in inputs.items()}
        changed["x"][:, 25:] += 1000.
        changed["category_codes"][:, 25:] = 20
        for model in self.models():
            with torch.no_grad():
                old, new = model(inputs)["encoded"], model(changed)["encoded"]
            torch.testing.assert_close(old[:, :5], new[:, :5], atol=1e-5, rtol=1e-4)

    def test_cell_only_removes_other_observations_and_preserves_cell_targets(self):
        example = self.example(input_mode="cell-only")
        inputs, targets = n.collate_examples([example])
        types = inputs["entity_type"][0]
        self.assertTrue(torch.equal(inputs["x"][0, :, types != n.CELL], torch.zeros_like(inputs["x"][0, :, types != n.CELL])))
        self.assertEqual(int(inputs["category_codes"].sum()), 0)
        self.assertFalse(inputs["entity_exists"][0][(types == n.MOTOR) | (types == n.PROBE)].any())
        ids = targets["field_index"][targets["b_mask"]].tolist()
        self.assertTrue(all(i in [n.FIELD_ID[k] for k in ("cell", "cell_relative", "cell_spread")] for i in ids))

    def test_categories_are_discrete_and_invisible_codes_do_not_leak(self):
        ep = {key: value.copy() for key, value in self.ep.items()}
        ep["category_values"][:, 0] = 300
        ep["category_valid"][:, 1] = False
        example = self.example(ep=ep)
        self.assertTrue((example["inputs"]["category_codes"][:, 0] == 255).all())
        self.assertTrue((example["inputs"]["category_codes"][:, 1] == 0).all())

    def test_missing_targets_have_no_loss_or_gradient(self):
        inputs, targets = n.collate_examples([self.example()])
        model = self.models()[0]
        changed = {key: value.clone() for key, value in targets.items()}
        changed["b"][~changed["b_mask"]] = float("nan")
        prediction = model(inputs)
        old, _ = n.supervised_loss(prediction, targets); new, _ = n.supervised_loss(prediction, changed)
        torch.testing.assert_close(old, new)
        new.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))
        for key in ("a_mask", "b_mask", "c_mask"): changed[key][:] = False
        self.assertEqual(n.supervised_loss(prediction, changed), (None, 0))

    def test_real_target_eligibility_is_per_task_not_whole_vehicle(self):
        fields = {("B", "H300"): {"motor_speed"}}
        example = n.make_example(self.ep, self.row, self.scaler, self.settings, "B", fields)
        ids = example["targets"]["field_index"][example["targets"]["b_mask"]].tolist()
        self.assertEqual(ids, [n.FIELD_ID["motor_speed"]]*2)
        self.assertFalse(example["targets"]["c_mask"].any())

    def test_legacy_motor_and_entity_motor_have_no_duplicate_targets(self):
        legacy = fixtures.episode(81, 4)
        example = self.example(ep=legacy)
        self.assertTrue(example["layout"]["legacy_scalar_motor"])
        self.assertEqual(len(example["layout"]["motor"]), 1)
        example = self.example()
        ids = example["targets"]["field_index"][example["targets"]["b_mask"]].tolist()
        self.assertEqual(ids.count(n.FIELD_ID["motor_speed"]), 2)
        self.assertEqual(ids.count(n.FIELD_ID["motor_torque"]), 2)

    def test_three_sheet_xlsx_archive_through_neural_loader_and_backward(self):
        with tempfile.TemporaryDirectory() as folder:
            data = fixtures.prepare_three_sheet(Path(folder), fixtures.multi_motor_rows())
            with (data / "episodes.csv").open(encoding="utf-8-sig", newline="") as handle:
                episode = next(csv.DictReader(handle))
            with (data / "windows.csv").open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            archive = f.open_episode(data / episode["file"])
            ep = f.slice_episode(archive, p.SimpleNamespace(**episode))
            bounded, row = b.bounded_window_episode(ep, row)
            for phase in n.PHASES:
                example = n.make_example(bounded, row, self.scaler, self.settings, phase)
                self.assertEqual(len(example["layout"]["motor"]), 2)
                inputs, targets = n.collate_examples([example])
                for model in self.models():
                    loss, count = n.supervised_loss(model(inputs), targets)
                    self.assertIsNotNone(loss); self.assertGreater(count, 0)
                    loss.backward()

    def test_small_fixed_source_batch_loss_can_decrease(self):
        inputs, targets = n.collate_examples([self.example()])
        for model in self.models():
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
            initial, _ = n.supervised_loss(model(inputs), targets)
            for _ in range(20):
                optimizer.zero_grad(set_to_none=True)
                loss, _ = n.supervised_loss(model(inputs), targets)
                loss.backward(); optimizer.step()
            final, _ = n.supervised_loss(model(inputs), targets)
            self.assertLess(float(final.detach()), float(initial.detach()))


class SourceProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        inp = cls.root / "input"; inp.mkdir()

        for i, vehicle in enumerate(("1 (1)", "1 (2)", "1 (3)")):
            rows = fixtures.operating_data_rows(4501)
            for row in rows: row["SOC"] += i
            pd.DataFrame(rows).to_csv(inp / (vehicle+".csv"), encoding="utf-8-sig", index=False)
        args = f.parser().parse_args(["prepare", "--input-dir", str(inp), "--output-dir", str(cls.root / "prepared"), "--input-format", "csv", "--resume"])
        split = cls.root / "split.json"
        f.dump_json(split, {"scope": "development", "source": ["1 (1)"], "validation": ["1 (2)"], "target": ["1 (3)"]})
        with contextlib.redirect_stdout(io.StringIO()):
            f.prepare(args)
            f.fit(f.parser().parse_args(["fit", "--data-dir", str(args.output_dir), "--split-file", str(split), "--output-dir", str(cls.root / "scaler")]))
            v.validate(args.output_dir, cls.root / "scaler/source_scaler.json", cls.root / "validation")
            b.run_baselines(args.output_dir, cls.root / "scaler/source_scaler.json", cls.root / "validation/input_validation.json", cls.root / "baselines", True)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def args(self, name):
        return p.parser().parse_args(["--data-dir", str(self.root / "prepared"), "--scaler-file", str(self.root / "scaler/source_scaler.json"),
            "--input-validation-file", str(self.root / "validation/input_validation.json"), "--baseline-dir", str(self.root / "baselines"),
            "--output-dir", str(self.root / name), "--device", "cpu", "--steps", "4", "--batch-size", "1", "--accumulation", "1",
            "--vehicles", "1", "--windows-per-vehicle", "4", "--width", "16", "--layers", "1", "--cpu-threads", "1", "--resume"])

    def test_source_only_complete_probe_and_idempotent_resume(self):
        args = self.args("probe")
        with contextlib.redirect_stdout(io.StringIO()): report = p.run_probe(args)
        self.assertEqual(report["status"], "complete_resource_probe")
        self.assertEqual(report["selected_source_vehicles"], ["1 (1)"])
        self.assertFalse(report["target_vehicles_used"])
        self.assertTrue(report["parameter_counts_equal"])
        checks = b.read_json(args.output_dir / "neural_checks.json")
        self.assertTrue(all(value["before_training"] and value["after_training"] for value in checks["checked_models"].values()))
        self.assertTrue(all(x["completed_optimizer_updates"] == 4 for x in report["models"]))
        with patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("completed run must not retrain")), contextlib.redirect_stdout(io.StringIO()):
            repeated = p.run_probe(args)
        self.assertEqual(report["models"], repeated["models"])
        selection = b.read_json(args.output_dir / "probe_selection.json")
        self.assertTrue(all(x["window"]["vehicle_id"] == "1 (1)" for x in selection["windows"]))

    def test_modified_cache_refused_with_failure_report(self):
        args = self.args("tampered")
        with contextlib.redirect_stdout(io.StringIO()): p.run_probe(args)
        path = next((args.output_dir / "window_cache").glob("*.npz"))
        with path.open("ab") as handle: handle.write(b"tampered")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "window cache modified"):
            p.run_probe(args)
        self.assertEqual(b.read_json(args.output_dir / "probe_status.json")["status"], "failed_or_interrupted")

    def test_modified_window_selection_metadata_refused(self):
        args = self.args("selection_changed")
        with contextlib.redirect_stdout(io.StringIO()): p.run_probe(args)
        path = args.output_dir / "probe_selection.json"
        manifest = b.read_json(path)
        manifest["windows"][0]["window"]["window_id"] = "changed_seed_and_query"
        f.dump_json(path, manifest)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "window selection modified"):
            p.run_probe(args)

    def test_same_config_interruption_resumes_from_committed_optimizer_step(self):
        args = self.args("interrupted"); args.steps = 12; args.models = ["flat"]
        original, updates = torch.optim.AdamW.step, 0
        def interrupted(optimizer, *a, **kw):
            nonlocal updates
            updates += 1
            if updates == 11: raise KeyboardInterrupt()
            return original(optimizer, *a, **kw)
        with patch.object(torch.optim.AdamW, "step", new=interrupted), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt): p.run_probe(args)
        self.assertEqual(b.read_json(args.output_dir / "flat/state.json")["completed_steps"], 10)
        with patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=original) as compute, contextlib.redirect_stdout(io.StringIO()):
            report = p.run_probe(args)
        self.assertEqual(compute.call_count, 2)
        self.assertEqual(report["models"][0]["completed_optimizer_updates"], 12)

    def test_config_change_rejected_and_foreign_output_protected(self):
        args = self.args("config")
        with contextlib.redirect_stdout(io.StringIO()): p.run_probe(args)
        args.batch_size = 2
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "cannot resume"):
            p.run_probe(args)
        args.output_dir = self.root / "foreign"; args.output_dir.mkdir(); (args.output_dir / "keep.txt").write_text("keep")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "nonempty directory"):
            p.run_probe(args)
        self.assertEqual((args.output_dir / "keep.txt").read_text(), "keep")

    def test_report_write_interruption_recovers_without_retraining(self):
        args = self.args("report_recovery"); args.models = ["flat"]
        with contextlib.redirect_stdout(io.StringIO()): p.run_probe(args)
        (args.output_dir / "flat/model_probe_report.json").unlink()
        with patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("cannot retrain")), contextlib.redirect_stdout(io.StringIO()):
            recovered = p.run_probe(args)
        self.assertEqual(recovered["models"][0]["completed_optimizer_updates"], 4)


if __name__ == "__main__": unittest.main()
