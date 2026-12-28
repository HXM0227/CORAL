"""Test foundation baselines."""
import sys
sys.dont_write_bytecode = True

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting
from transformers import T5EncoderModel

import test_compare_abc as fixture
import test_train_series
import foundation_baselines as run


def small_encoders():
    dimensions = dict(d_model=16, d_ff=32, d_kv=8, num_heads=2, num_layers=1, num_decoder_layers=1)
    return {method: dict(settings, t5=dict(settings["t5"], **dimensions, vocab_size=32))
            for method, settings in run.models.ENCODER_CONFIGS.items()}


class TSFMABCTest(unittest.TestCase):
    @patch.dict(run.models.ENCODER_CONFIGS, small_encoders())
    @patch.object(ChronosBoltModelForForecasting, "from_pretrained", side_effect=AssertionError("External initialization"))
    @patch.object(T5EncoderModel, "from_pretrained", side_effect=AssertionError("External initialization"))
    def test_six_source_fits_resume_and_holdout(self, t5_load, chronos_load):
        with tempfile.TemporaryDirectory(prefix="series-tsfm-abc-") as tmp:
            root = Path(tmp).resolve()
            ctx = fixture.quiet(fixture.prepare_development_fixture, root)
            val, test = root / "tsfm_validation", root / "tsfm_target"
            args = run.parser().parse_args([
                "validation", "--data-dir", str(ctx.data_dir), "--baseline-dir", str(ctx.baseline_dir),
                "--supervised-dir", str(ctx.supervised_dir), "--scaler-file", str(ctx.scaler_file),
                "--input-validation-file", str(ctx.input_validation_file), "--output-dir", str(val),
                "--resume",
                "--neural-steps", "2", "--neural-batch-size", "1", "--neural-accumulation", "1",
                "--threads", "1", "--width", "16", "--max-cells", "8", "--max-probes", "4",
                "--max-motors", "2", "--series-chunk", "8",
            ])
            source_loss = run.abc.models.supervised_loss
            verify = run.d.Archives.verify
            c_losses = []

            def loss(prediction, labels, task):
                value = source_loss(prediction, labels, task)
                if task == "C":
                    mask = labels["c_mask"]
                    self.assertFalse(bool(labels["b_mask"].any()))
                    self.assertTrue(bool(mask.any()) and bool(((prediction[mask] > 0) & (prediction[mask] < 1)).all()))
                    expected = ((prediction - labels["c"]).square() * mask).sum(1) / mask.sum(1)
                    torch.testing.assert_close(value, expected.mean())
                    c_losses.append(value.item())
                return value

            def guard(archives, episode):
                self.assertNotEqual(ctx.roles.get(episode.get("vehicle_id")), "target")
                return verify(archives, episode)

            commit = run.f.atomic_json

            def interrupt(path, record):
                commit(path, record)
                if path.name == "state.json" and record.get("task") == "C" and record.get("method") == "chronos_bolt":
                    raise KeyboardInterrupt("interrupt after the C checkpoint")

            with (patch.object(run.d.Archives, "verify", new=guard),
                  patch.object(run.abc.models, "supervised_loss", new=loss)):
                with (patch.object(run.f, "atomic_json", new=interrupt), self.assertRaises(KeyboardInterrupt)):
                    fixture.quiet(run.validation, args)
                fixture.quiet(run.validation, args)
                with patch.object(run, "fit", side_effect=AssertionError("Completed fit repeated")):
                    fixture.quiet(run.validation, args)
            self.assertEqual(len(c_losses), 4)
            cfg, _, checkpoints = run.check_validation(val, ctx)
            self.assertEqual(cfg["initialization"], run.INITIALIZATION)
            self.assertIs(cfg["external_pretraining"], False)
            self.assertEqual(set(checkpoints), run.METHOD_TASKS)
            for method in run.models.MODELS:
                self.assertNotEqual(checkpoints["C", method]["sha256"], checkpoints["B", method]["sha256"])
                c_model = run.restore(ctx, val, cfg, checkpoints, method, "C")
                torch.manual_seed(args.seed)
                start = run.build(ctx, cfg, method, "C")
                self.assertTrue(any(not torch.equal(trained, initial)
                                    for trained, initial in zip(c_model.backbone.parameters(), start.backbone.parameters())))
                torch.manual_seed(args.seed + 1)
                different = run.build(ctx, cfg, method, "C")
                self.assertTrue(any(not torch.equal(left, right)
                                    for left, right in zip(start.backbone.parameters(), different.backbone.parameters())))
            wrong = checkpoints.copy()
            wrong["C", "moment"] = checkpoints["B", "moment"]
            with self.assertRaisesRegex(ValueError, "Wrong TSFM checkpoint identity"):
                run.restore(ctx, val, cfg, wrong, "moment", "C")

            expected = dict.fromkeys(("source", "validation", "target"), 1)
            with (patch.object(run.evaluation, "EXPECTED_POOL_COUNTS", expected),
                  patch.object(run.evaluation.art, "runtime_dependencies", return_value={})):
                evaluation = test_train_series.SeriesCampaignTest().create_evaluation_fixture(root / "evaluation", ctx)
                cli = run.parser().parse_args(["target", "--validation-dir", str(val), "--evaluation-dir", str(evaluation),
                                               "--output-dir", str(test), "--resume"])
                fixture.quiet(run.target, cli)
                with patch.object(run, "restore", side_effect=AssertionError("Completed target scoring repeated")):
                    fixture.quiet(run.target, cli)
            table = run.abc.r.read_csv(test / "table_tsfm_abc_target.csv")
            self.assertEqual({row["method"] for row in table}, set(run.models.MODELS))
            self.assertEqual({row["initialization"] for row in table}, {run.INITIALIZATION})
            self.assertTrue(all(row[task + "_vehicles"] == "1" for row in table for task in ("a", "b", "c")))
            t5_load.assert_not_called()
            chronos_load.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
