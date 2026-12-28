"""Test train series."""
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_compare_abc as fixture
import train_series as validation
import evaluate_series as target
from series_adapters import METHODS, TASKS


class SeriesCampaignTest(unittest.TestCase):
    def test_source_only_fit_and_holdout_with_independent_C(self):
        with tempfile.TemporaryDirectory(prefix="series-full-test-") as tmp:
            root = Path(tmp).resolve()
            ctx = fixture.quiet(fixture.prepare_development_fixture, root)
            out = root / "validation_series"
            args = validation.parser().parse_args([
                "--data-dir", str(ctx.data_dir), "--baseline-dir", str(ctx.baseline_dir),
                "--supervised-dir", str(ctx.supervised_dir), "--scaler-file", str(ctx.scaler_file),
                "--input-validation-file", str(ctx.input_validation_file), "--output-dir", str(out),
                "--neural-steps", "1", "--neural-batch-size", "1", "--neural-accumulation", "1",
                "--threads", "1", "--width", "16", "--max-cells", "8", "--max-probes", "4",
                "--max-motors", "2", "--resume"])
            verify_archive = validation.d.Archives.verify
            source_loss = validation.abc.models.supervised_loss
            commit = validation.f.atomic_json
            c_calls = []

            def guard(archives, episode):
                self.assertNotEqual(ctx.roles.get(episode.get("vehicle_id")), "target")
                return verify_archive(archives, episode)

            def check_loss(prediction, labels, task):
                if task == "C":
                    mask = labels["c_mask"]
                    self.assertTrue(bool(mask.any()))
                    self.assertFalse(bool(labels["b_mask"].any()))
                    self.assertTrue(bool(((prediction[mask] > 0) & (prediction[mask] < 1)).all()))
                    expected = ((prediction - labels["c"]).square() * mask).sum(1) / mask.sum(1)
                    torch.testing.assert_close(source_loss(prediction, labels, task), expected.mean())
                    c_calls.append(task)
                return source_loss(prediction, labels, task)

            def interrupt_after_c_fit(path, record):
                commit(path, record)
                if path.name == "state.json" and record.get("task") == "C" and record.get("method") == "saits":
                    raise KeyboardInterrupt("synthetic interruption after C checkpoint")

            with (patch.object(validation.d.Archives, "verify", new=guard),
                  patch.object(validation.abc.models, "supervised_loss", new=check_loss)):
                with (patch.object(validation.f, "atomic_json", new=interrupt_after_c_fit),
                      self.assertRaises(KeyboardInterrupt)):
                    fixture.quiet(validation.run, args)
                self.assertFalse((out / "frozen_models.json").exists())
                fixture.quiet(validation.run, args)
            self.assertEqual(len(c_calls), len(METHODS))
            _, _, checkpoints = target.check_validation(out, ctx)
            self.assertEqual(set(checkpoints), {(task, method) for task in TASKS for method in METHODS})
            for method in METHODS:
                self.assertNotEqual(checkpoints["C", method]["sha256"], checkpoints["B", method]["sha256"])
            with patch.object(validation, "fit", side_effect=AssertionError("Refit after completion")):
                fixture.quiet(validation.run, args)

            with (patch.object(target.evaluation, "EXPECTED_POOL_COUNTS", dict.fromkeys(("source", "validation", "target"), 1)),
                  patch.object(target.evaluation.art, "runtime_dependencies", return_value={}),
                  patch.object(validation, "fit", side_effect=AssertionError("Training during holdout scoring"))):
                evaluation_dir = self.create_evaluation_fixture(root / "evaluation", ctx)
                holdout = argparse.Namespace(validation_dir=out, evaluation_dir=evaluation_dir, output_dir=root / "holdout", resume=True)
                fixture.quiet(target.run, holdout)
                with patch.object(target, "restore_models", side_effect=AssertionError("Rescored after completion")):
                    fixture.quiet(target.run, holdout)
            rows = validation.abc.r.read_csv(holdout.output_dir / "table_abc_target.csv")
            self.assertEqual(len(rows), len(METHODS))
            self.assertTrue(all(row["c_vehicles"] == "1" for row in rows))

            bad = checkpoints.copy()
            bad["C", "dlinear"] = checkpoints["B", "dlinear"]
            interface = validation.full_models.Interface(8, 4, 2)
            with self.assertRaisesRegex(ValueError, "Wrong SERIES checkpoint task"):
                target.restore_models(out, bad, "C", 31, interface, ctx)

    def create_evaluation_fixture(self, out, ctx):

        evaluation, abc = target.evaluation, validation.abc
        out.mkdir()
        paths = {key: str(getattr(ctx, key)) for key in
                 ("data_dir", "baseline_dir", "supervised_dir", "scaler_file", "input_validation_file")}
        options = {"device": "cpu", "threads": 1, "batch_size": 4}
        split = evaluation.split_lists(ctx.scaler["split"])
        registrations = evaluation.registered_records(ctx.baseline_dir / "task_qualification.csv", split, "target")
        jobs = {task: {} for task in TASKS}
        plan = dict(version=evaluation.VERSION, request=dict(paths=dict(paths, output_dir=str(out)), options=options),
                    split=split, protocol={"steps": 31}, context_sha256=evaluation.art.context_bindings(ctx),
                    runtime=evaluation.runtime(ctx, jobs), baseline_jobs=jobs, validation_replay={}, batches={}, files={})
        freeze = out / evaluation.FREEZE
        abc.f.atomic_json(freeze, {"plan": plan, "plan_sha256": abc.b.canonical_hash(plan)})
        digest = abc.f.sha256(freeze)
        evaluation.write_seal(out, digest)
        uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
        fields, vehicles = [], []
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            for car in split["target"]:
                for task in TASKS:
                    scored = evaluation.scoring.score_vehicle(ctx, connection, car, task, {}, {}, {}, options,
                                                     registrations[car, task])
                    fields.extend(row for row in scored["field_coverage"])
                    vehicles.extend(row for row in scored["vehicle_coverage"])
        names = ("denominators_per_vehicle_field.csv", "denominators_per_vehicle.csv")
        for name, rows in zip(names, (fields, vehicles), strict=True):

            unique = {(row["vehicle_id"], row["task"], row.get("field")): row for row in rows}
            abc.train.atomic_csv(out / name, [dict(row, method="decay_gating") for row in unique.values()])
        abc.f.atomic_json(out / evaluation.REPORT, dict(status="complete_evaluation_target", freeze_sha256=digest,
                                               files={name: abc.f.sha256(out / name) for name in names}))
        return out


if __name__ == "__main__":
    unittest.main(verbosity=2)
