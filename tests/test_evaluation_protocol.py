"""Test evaluation protocol."""
import sys
sys.dont_write_bytecode = True

import importlib.util
import sqlite3
from contextlib import closing
from functools import partial
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import test_compare_abc as fixture
import evaluation_protocol as evaluation

art, scorer, abc = evaluation.art, evaluation.scoring, evaluation.abc


class SyntheticReadout(nn.Module):
    """Task API fixture with one real, shared and file-backed encoder."""

    def __init__(self, task, encoder):
        super().__init__()
        self.task, self.encoder = task, encoder

    def forward(self, inputs, base):
        if self.task == "A":
            values = inputs["x"][..., :abc.n.CHANNELS]
        elif self.task == "B":
            values = base
        else:
            values = inputs["x"][:, -1, :, 0]
        return {self.task.lower(): self.encoder(values[..., None]).squeeze(-1)}


def load_synthetic_decay_gating(directory, device="cpu"):
    encoder = nn.Linear(1, 1, bias=False).to(device)
    encoder.load_state_dict(torch.load(directory / "encoder.pt", map_location=device, weights_only=True))
    return {task: SyntheticReadout(task, encoder) for task in art.TASKS}


def synthetic_decay_gating_jobs(root, expected, files, *, ctx):

    references_by_task = art.series.references(ctx)
    directory = Path(root)
    models, references = {}, {}
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for seed, name in zip(art.SEEDS, art.SEED_MODELS):
            folder = directory / f"seed{seed}"
            folder.mkdir()
            weights = folder / "encoder.pt"
            torch.save({"weight": torch.tensor([[seed/100.]])}, weights)
            files.bind(weights)
            models[name] = dict(directory=str(folder), config=dict(device="cpu", inference_batch_size=2))
            bundle = load_synthetic_decay_gating(folder)
            references[name] = []
            for car, role in ctx.roles.items():
                if role != "validation":
                    continue
                for task in art.TASKS:
                    net = bundle[task]

                    class Adapter(nn.Module):
                        def forward(self, inputs):
                            base = inputs["x"].new_zeros((*inputs["entity_exists"].shape, abc.n.CHANNELS))
                            return net(inputs, base)[task.lower()]

                    # B fixture returns its supplied base. Replay B's real history via the original
                    # closure instead of approximating it with an all-zero synthetic model.
                    if task == "B":
                        from train_encoder_seeds import score_vehicle
                        result = score_vehicle(net, ctx, car, task, list(abc.d.window_rows(connection, car)),
                                               references_by_task[task][car])
                        references[name].extend(result["scores"])
                    else:
                        coverage, metrics = abc.evaluate_vehicle(
                            ctx, connection, task, car, {}, {"neural": Adapter()}, ["neural"],
                            SimpleNamespace(threads=1, eval_batch_size=2),
                            references_by_task[task][car])
                        references[name].extend(row for row in metrics if row["method"] == "neural")
    return models, references


class StatisticsTest(unittest.TestCase):
    def test_historical_review_is_bound_to_its_cohort(self):
        self.assertEqual(evaluation.qualification_historical_review(evaluation.QUALIFICATION_REVIEW_TARGET_SHA)["status"], "documented")
        self.assertEqual(evaluation.qualification_historical_review("different_cohort")["status"], "unverified_for_cohort")

    def test_exact_sign_test_and_holm(self):
        stats = scorer.paired_statistics(np.array([.1, .1, .1, .1, .1, .1, 0.]))
        self.assertEqual((stats["wins"], stats["losses"], stats["ties"]), (6, 0, 1))
        self.assertAlmostEqual(stats["p_sign"], .03125)
        self.assertLess(stats["ci95_lower"], stats["ci95_upper"])
        rows = [dict(task=t, p_sign=p) for t, p in zip(art.TASKS, (.01, .04, .03))]
        scorer.apply_holm(rows)
        np.testing.assert_allclose([row["p_holm"] for row in rows], [.03, .06, .06])

    def test_missing_tabular_field_stays_missing(self):
        ep, row, settings = fixture.asynchronous_episode()
        example = abc.n.make_example(ep, row, fixture.sample_scaler(), settings, "point30_remove")
        result = scorer.predict_tabular([example["inputs"]], "A", {"ridge": {}}, 1)
        self.assertTrue(np.isnan(result[0]["ridge"]).all())

    def test_real_archive_layout_uses_fixed_seed17_and_two_seed_exports(self):
        import test_freeze_encoder_results as archive_fixture

        with tempfile.TemporaryDirectory(prefix="evaluation-decay_gating-lineage-") as tmp:
            make_config = archive_fixture.config
            with patch.object(archive_fixture, "config",
                              new=lambda *args: dict(make_config(*args), target_used=False)):
                args = archive_fixture.build(Path(tmp).resolve())
            top = art.experiment.decay_gating_inputs(args.multiseed_dir)
            config = {k: top["config"][k] for k in art.experiment.control.BINDINGS}
            models, references = art.decay_gating_jobs(args.multiseed_dir, config, art.FileBindings())
            self.assertEqual(set(references), set(art.SEED_MODELS))
            fixed = models["decay_gating_seed17"]["record"]
            self.assertEqual(Path(fixed["branch_directory"]).name, "fixed_width")
            for seed in (29, 43):
                self.assertEqual(Path(models[f"decay_gating_seed{seed}"]["record"]["branch_directory"]).name, f"seed{seed}")
            with patch.object(art.evaluate_calibration, "load_model", return_value={"A": object()}) as load:
                art.restore_decay_gating(models["decay_gating_seed17"], torch.device("cpu"))
                load.assert_called_once_with(top["config"], fixed, "cpu")

    def test_validation_failure_on_metric_or_denominator_drift(self):
        actual = dict(method="patchtst", field="cell", label_qualified=True, label_windows=50,
                      label_elements=200, label_time_blocks=5, paired_windows=45, paired_elements=180,
                      paired_time_blocks=4, paired_qualified=True)
        expected = dict(label_windows=50, label_elements=200, label_time_blocks=5, common_windows=45,
                        common_elements=180, common_time_blocks=4, common_qualified=True, normalized_mae=.3)
        result = dict(field_coverage=[actual], scores=[dict(method="patchtst", field="cell", normalized_mae=.3)])
        key = ("car", "B", "cell")
        self.assertEqual(evaluation.verify_replay(result, {key: expected}, "car", "B", "patchtst")["checked_fields"], 1)
        with self.assertRaisesRegex(ValueError, "Validation replay exceeds"):
            evaluation.verify_replay(result, {key: dict(expected, normalized_mae=.30001)}, "car", "B", "patchtst")
        with self.assertRaisesRegex(ValueError, "denominator differs"):
            evaluation.verify_replay(result, {key: dict(expected, common_windows=44)}, "car", "B", "patchtst")


class CampaignTest(unittest.TestCase):
    def test_freeze_and_score_on_fixture(self):
        with tempfile.TemporaryDirectory(prefix="evaluation-synthetic-") as tmp:
            root = Path(tmp).resolve()
            ctx = fixture.quiet(fixture.prepare_development_fixture, root)
            frozen_encoder_scores = fixture.quiet(fixture.write_reference_fixture, ctx)
            legacy, modern, out = root/"legacy", root/"modern", root/"evaluation"
            # Local CPU testing covers the persistence path of the optional tree libraries
            # even if their native runtimes are not installed.
            tree_libs = ("xgboost", "lightgbm", "catboost")
            available = [name for name in tree_libs if importlib.util.find_spec(name)]
            versions, fit_estimator = abc.library_versions, abc.models.fit_estimator

            def local_versions(methods):
                return versions([m for m in methods if m not in tree_libs or m in available])

            def fit_with_local_libraries(method, task, data, seed, threads):
                if method in tree_libs and method not in available:
                    return abc.models.ConstantRegressor(float(np.average(data.y, weights=data.weight))), {"fixture": True}
                return fit_estimator(method, task, data, seed, threads)

            model_args = [
                "--data-dir", str(ctx.data_dir), "--baseline-dir", str(ctx.baseline_dir), "--supervised-dir", str(ctx.supervised_dir),
                "--scaler-file", str(ctx.scaler_file), "--input-validation-file", str(ctx.input_validation_file),
            ]
            args_legacy = abc.parser().parse_args([
                "--frozen-encoder-dir", str(ctx.output_dir), "--scaler-file", str(ctx.scaler_file),
                "--input-validation-file", str(ctx.input_validation_file), "--output-dir", str(legacy),
                "--neural-steps", "1", "--neural-batch-size", "1", "--neural-accumulation", "1", "--threads", "1"])
            args_modern = art.series.parser().parse_args([
                *model_args, "--output-dir", str(modern), "--neural-steps", "1",
                "--neural-batch-size", "1", "--width", "16", "--threads", "1",
                "--max-cells", "8", "--max-probes", "4", "--max-motors", "2"])
            multiseed = root/"multiseed"
            multiseed.mkdir()
            role_file = root/"roles.csv"
            role_rows = [dict(vehicle_id=car, role=role, diagnostic_reason="") for car, role in ctx.roles.items()]
            role_rows.extend(dict(vehicle_id=f"diagnostic_{i}", role="diagnostic_only", diagnostic_reason=reason)
                             for i, reason in enumerate(evaluation.DIAGNOSTIC_REASONS))
            abc.train.atomic_csv(role_file, role_rows)
            args_freeze = evaluation.parser().parse_args([
                "freeze", *model_args, "--output-dir", str(out), "--abc-dir", str(legacy),
                "--series-dir", str(modern), "--multiseed-dir", str(multiseed),
                "--threads", "1", "--vehicle-roles-file", str(role_file), "--later-selection-use", "no"])
            args_score = evaluation.parser().parse_args(["score", "--output-dir", str(out), "--resume"])

            with (patch.object(abc, "FROZEN_ENCODER_STEPS", 2), patch.object(abc, "FROZEN_ENCODER_SCORES", frozen_encoder_scores),
                  patch.object(abc, "library_versions", new=local_versions),
                  patch.object(abc.models, "fit_estimator", new=fit_with_local_libraries),
                  patch.object(abc.models, "FOREST_TREES", 5), patch.object(abc.models, "TREES", 5),
                  patch.object(evaluation, "EXPECTED_POOL_COUNTS", dict.fromkeys(("source", "validation", "target"), 1)),
                  patch.object(art, "decay_gating_jobs", new=partial(synthetic_decay_gating_jobs, ctx=ctx)),
                  patch.object(art, "restore_decay_gating", new=lambda spec, device: load_synthetic_decay_gating(Path(spec["directory"]), device))):
                fixture.quiet(abc.run, args_legacy)
                fixture.quiet(art.series.run, args_modern)
                original = evaluation.d.Archives.verify

                def reject_target(archives, episode):
                    self.assertNotEqual(episode.get("vehicle_id"), "1 (3)")
                    return original(archives, episode)

                with patch.object(evaluation.d.Archives, "verify", new=reject_target):
                    plan = fixture.quiet(evaluation.freeze, args_freeze)
                self.assertEqual({t: len(plan["baseline_jobs"][t]) for t in art.TASKS},
                                 {"A": 15, "B": 15, "C": 14})
                self.assertFalse((out/evaluation.ATTEMPT).exists())
                expected_replays = {(t, name) for t in art.TASKS
                                    for name in (plan["primary_references"][t], *art.SERIES_METHODS[t], *art.SEED_MODELS)}
                self.assertEqual({(r["task"], r["method"]) for r in plan["validation_replay"]["rows"]}, expected_replays)
                self.assertEqual(plan["primary_references"]["A"], "random_forest")
                self.assertEqual(plan["development_audit"]["input_validation_target_checks"]["vehicles"], 1)
                self.assertGreater(plan["development_audit"]["qualification_target_scored_summary_rows"], 0)
                self.assertEqual(plan["development_audit"]["qualification_historical_review"]["status"], "unverified_for_cohort")
                self.assertEqual(plan["development_audit"]["later_selection_use"], "no")
                self.assertEqual(plan["development_audit"]["scaler_fit_records"]["target_overlap_vehicles"], 0)
                self.assertEqual(plan["development_audit"]["diagnostic_coverage"]["by_original_reason"],
                                 dict.fromkeys(evaluation.DIAGNOSTIC_REASONS, 1))
                self.assertEqual(plan["files"][str(role_file)], evaluation.f.sha256(role_file))
                for method in ("patchtst", "itransformer"):
                    self.assertEqual(plan["baseline_jobs"]["B"][method]["checkpoint"],
                                     plan["baseline_jobs"]["C"][method+"_voltage_rank"]["checkpoint"])
                # Changing any selected checkpoint must be detected before the attempt is claimed.
                weight = Path(plan["baseline_jobs"]["B"]["dlinear"]["checkpoint"])
                original_weight = weight.read_bytes()
                try:
                    weight.write_bytes(original_weight+b"changed")
                    with self.assertRaisesRegex(ValueError, "Frozen input changed"):
                        fixture.quiet(evaluation.score, args_score)
                    self.assertFalse((out/evaluation.ATTEMPT).exists())
                finally:
                    weight.write_bytes(original_weight)
                compute = scorer.score_vehicle
                attempted = []
                original_batch = scorer.predict_batch

                def missing_saits(examples, task, *args):
                    rows = original_batch(examples, task, *args)
                    for row in rows:
                        if "saits" in row:
                            row["saits"][:] = np.nan
                    return rows

                def interrupt(ctx, db, car, task, *rest, **kwargs):
                    self.assertEqual(ctx.roles[car], "target")
                    attempted.append(task)
                    if task == "B":
                        raise KeyboardInterrupt()
                    return compute(ctx, db, car, task, *rest, **kwargs)

                with (patch.object(scorer, "score_vehicle", new=interrupt),
                      patch.object(scorer, "predict_batch", new=missing_saits), self.assertRaises(KeyboardInterrupt)):
                    fixture.quiet(evaluation.score, args_score)
                self.assertEqual(attempted, ["A", "B"])
                self.assertFalse((out/"table3_target.csv").exists())
                with self.assertRaisesRegex(ValueError, "already started"):
                    fixture.quiet(evaluation.score, SimpleNamespace(output_dir=out, resume=False))

                def complete(ctx, db, car, task, *rest, **kwargs):
                    self.assertEqual(ctx.roles[car], "target")
                    attempted.append(task)
                    return compute(ctx, db, car, task, *rest, **kwargs)

                with (patch.object(scorer, "score_vehicle", new=complete),
                      patch.object(art.series, "fit", side_effect=AssertionError("EVALUATION must not train")),
                      patch.object(abc.fitting, "fit_neural", side_effect=AssertionError("EVALUATION must not train"))):
                    report = fixture.quiet(evaluation.score, args_score)
                    self.assertEqual(fixture.quiet(evaluation.score, args_score), report)
                self.assertEqual(attempted, ["A", "B", "B", "C"])
            self.assertEqual(report["scored_vehicles"], dict.fromkeys(art.TASKS, 1))
            self.assertEqual(report["optimizer_updates"], 0)
            main = art.r.read_csv(out/"table3_target.csv")
            denominator = art.r.read_csv(out/"denominators_target.csv")
            self.assertEqual(len(main), 3+44+sum(len(art.statistical_methods(task)) for task in art.TASKS))
            for row in denominator:
                self.assertGreaterEqual(int(row["candidate_windows"]), int(row["label_windows"]))
                self.assertGreaterEqual(int(row["label_windows"]), int(row["output_windows"]))
                self.assertGreaterEqual(int(row["output_windows"]), int(row["paired_windows"]))
            pairs = art.r.read_csv(out/"paired_per_vehicle.csv")
            self.assertEqual({row["vehicle_id"] for row in pairs}, {"1 (3)"})
            self.assertEqual(next(r for r in main if r["task"] == "A" and r["method"] == "decay_gating")["vehicles_scored"], "0")
            self.assertEqual(sum(r["task"] == "A" for r in pairs), 1)
            self.assertEqual({row["reference"] for row in pairs}, set(plan["primary_references"].values()))
            self.assertEqual({row["scope"] for row in main}, {"internal_development_holdout"})
            self.assertEqual({row["later_selection_use"] for row in main}, {"no"})
            self.assertEqual({row["qualification_historical_review_status"] for row in main}, {"unverified_for_cohort"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
