"""Test series baselines."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import test_compare_abc as fixture
import series_baselines as run
import series_models as models


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        ep, row, settings = fixture.asynchronous_episode()
        cls.examples = {task: run.n.make_example(ep, row, fixture.sample_scaler(), settings, phase)
                        for task, phase in run.d.TASK_PHASE.items()}
        cls.interface = models.Interface(24, 4, 3)

    def test_models_train_and_preserve_earlier_A_boundary(self):
        for method in run.REQUIRED:
            with self.subTest(method=method):
                task = "A" if method in models.IMPUTERS else "B"
                inputs, targets = run.n.collate_examples([self.examples[task]])
                t = inputs["x"].shape[1]
                model = models.SeriesModel(method, t, self.interface, 16)
                prediction = model(inputs)
                loss = run.abc.models.supervised_loss(prediction, targets, task)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
                if task == "A":

                    clean = {k:v.clone() for k,v in inputs.items()}
                    x = clean["x"].unflatten(-1, (run.n.CHANNELS, run.n.FLAGS))
                    x[:, 0, 0, 0, 0:2] = 0
                    x[:, 0, 0, 0, 5] = 1
                    changed = {k:v.clone() for k,v in clean.items()}
                    stop = (t-1) % run.n.PATCH_POINTS
                    changed["x"][:, stop+1:, :, 0] += 70.
                    torch.testing.assert_close(model(clean)[:, 0], model(changed)[:, 0])
                elif method in ("patchtst", "itransformer"):
                    cells = inputs["entity_type"] == run.n.CELL
                    torch.testing.assert_close(models.RankVoltage(model)(inputs)[cells], -prediction[..., 0][cells])

    def test_entity_mapping_holes_and_overflow(self):
        inputs, _ = run.n.collate_examples([self.examples["B"]])
        inputs["entity_exists"][0, 1] = False
        values, _, _, idx = self.interface.pack(inputs)
        self.assertEqual(idx[0, 1, 0].item(), -1)
        self.assertEqual(idx[0, 2, 0].item(), 4)
        sequence = torch.arange(values.size(-1)).expand_as(values)
        restored = self.interface.unpack(sequence, idx)
        torch.testing.assert_close(restored[0, :, 2, 0], torch.full_like(restored[0, :, 2, 0], 4))
        with self.assertRaisesRegex(ValueError, "capacity"):
            models.Interface(2, 2, 2).pack(inputs)

    def test_bolt_horizon_missing_context_and_quantile(self):
        inputs, _ = run.n.collate_examples([self.examples["B"]])
        class Stub:
            def predict_quantiles(self, data, prediction_length, quantile_levels):
                self.args = prediction_length, quantile_levels
                return torch.arange(prediction_length).expand(len(data), -1)[..., None].float(), None
        bolt = models.BoltForecast.__new__(models.BoltForecast)
        torch.nn.Module.__init__(bolt)
        bolt.pipeline, bolt.interface = Stub(), self.interface
        result = bolt(inputs)
        self.assertEqual(bolt.pipeline.args, (30, [.5]))
        self.assertEqual(result[0, 0, 0], 29)
        inputs["x"][..., 1] = 0
        self.assertEqual(bolt(inputs)[0, 0, 0], 0)


    @unittest.skipUnless(importlib.util.find_spec("chronos"), "optional chronos-forecasting not installed")
    def test_bolt_local_checkpoint(self):
        from chronos.chronos_bolt import ChronosBoltModelForForecasting
        from transformers import T5Config
        cfg = T5Config(d_model=16, d_ff=32, d_kv=8, num_heads=2, num_layers=1,
                       num_decoder_layers=1, decoder_start_token_id=0)
        cfg.chronos_pipeline_class = "ChronosBoltPipeline"
        cfg.chronos_config = dict(context_length=32, prediction_length=32, input_patch_size=4,
                                  input_patch_stride=4, quantiles=[.1, .5, .9])
        with tempfile.TemporaryDirectory() as tmp:
            ChronosBoltModelForForecasting(cfg).save_pretrained(tmp)
            model = models.BoltForecast(Path(tmp), torch.device("cpu"), self.interface)
            inputs, targets = run.n.collate_examples([self.examples["B"]])
            output = model(inputs)
            self.assertEqual(output.shape, targets["b"].shape)
            self.assertTrue(torch.isfinite(output).all())


class CampaignTest(unittest.TestCase):
    def test_source_validation_resume_and_shared_B_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ctx = fixture.quiet(fixture.prepare_development_fixture, root)
            args = run.parser().parse_args([
                "--data-dir", str(ctx.data_dir), "--supervised-dir", str(ctx.supervised_dir),
                "--baseline-dir", str(ctx.baseline_dir), "--scaler-file", str(ctx.scaler_file),
                "--input-validation-file", str(ctx.input_validation_file), "--output-dir", str(root/"series"),
                "--neural-steps", "1", "--neural-batch-size", "1", "--eval-batch-size", "4",
                "--width", "16", "--threads", "1", "--max-cells", "8", "--max-probes", "4",
                "--max-motors", "2", "--resume"])
            original = run.d.Archives.verify
            def guard(archive, episode):
                self.assertNotEqual(ctx.roles[episode["vehicle_id"]], "target")
                return original(archive, episode)
            commit = run.f.atomic_json
            def interrupt_after_fit(path, value):
                commit(path, value)
                if path.name == "state.json" and path.parent.name == "fit":
                    raise KeyboardInterrupt("synthetic interruption after atomic checkpoint")
            with patch.object(run.d.Archives, "verify", new=guard):
                with patch.object(run.f, "atomic_json", new=interrupt_after_fit), self.assertRaises(KeyboardInterrupt):
                    fixture.quiet(run.run, args)
                self.assertFalse((args.output_dir/"frozen_models.json").exists())
                fixture.quiet(run.run, args)
                with patch.object(run, "fit", side_effect=AssertionError("refit on resume")):
                    fixture.quiet(run.run, args)
            report = run.b.read_json(args.output_dir/"series_run_report.json")
            self.assertFalse(report["target_used"])
            self.assertEqual(report["scored_model_tasks"], 8)
            rows = run.abc.r.read_csv(args.output_dir/"evaluations.csv")
            hashes = {r["method"]:r["model_sha256"] for r in rows}
            for method in ("patchtst", "itransformer"):
                self.assertEqual(hashes[method], hashes[method+"_voltage_rank"])
            args.models, args.tune, args.output_dir = ["dlinear"], True, root/"tune"
            fixture.quiet(run.run, args)
            candidates = run.abc.r.read_csv(args.output_dir/"trials.csv")
            selected = run.b.read_json(args.output_dir/"frozen_models.json")["checkpoints"][0]
            self.assertEqual(len(candidates), 2)
            self.assertEqual(sum(float(c["fit_limit_seconds"]) for c in candidates), args.fit_seconds)
            winner = min(candidates, key=lambda c: float(c["validation_nmae"]))
            self.assertEqual(selected["sha256"], winner["sha256"])


def sample10(directory, scaler_path):
    torch.set_num_threads(1)
    directory = directory.resolve()
    settings = run.b.read_json(directory/"run_manifest.json")["settings"]
    scaler = run.b.read_json(scaler_path)
    chosen = {}
    with (directory/"windows.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["input_seconds"] == row["horizon_seconds"] == "300" and run.f.truth(row["independent_window"]):
                chosen.setdefault(row["vehicle_id"], row)
    ids = {r["episode_id"] for r in chosen.values()}
    with (directory/"episodes.csv").open(encoding="utf-8-sig", newline="") as fh:
        episodes = {r["episode_id"]:r for r in csv.DictReader(fh) if r["episode_id"] in ids}
    if len(chosen) != 10:
        raise ValueError(f"Expected 10 sample vehicles, found {len(chosen)}")
    archives = run.d.Archives(directory, 64*2**20)
    interface = models.Interface(200, 64, 4)
    networks = {}
    with torch.inference_mode():
        for vehicle, row in chosen.items():
            ep, local = archives.bounded(row, episodes[row["episode_id"]])
            for task in ("A", "B", "C"):
                example = run.n.make_example(ep, local, scaler, settings, run.d.TASK_PHASE[task])
                inputs, targets = run.n.collate_examples([example])
                methods = {"A":models.IMPUTERS, "B":models.FORECASTERS, "C":("patchtst", "itransformer")}[task]
                for method in methods:
                    if method not in networks:
                        networks[method] = models.SeriesModel(method, inputs["x"].size(1), interface, 16).eval()
                    model = models.RankVoltage(networks[method]) if task == "C" else networks[method]
                    output = model(inputs)
                    if output.shape != targets[task.lower()].shape or not torch.isfinite(output).all():
                        raise ValueError(f"Invalid {vehicle}/{task}/{method} output")
            print(f"[sample10] {vehicle}: 8 model/task forward passes OK")
    print("10 vehicles, 80 forward passes; interface smoke check only.")


if __name__ == "__main__":
    if "--sample-dir" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--sample-dir", type=Path, required=True)
        parser.add_argument("--scaler-file", type=Path, required=True)
        args = parser.parse_args()
        sample10(args.sample_dir, args.scaler_file)
    else:
        unittest.main(verbosity=2)
