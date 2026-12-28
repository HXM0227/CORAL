#!/usr/bin/env python3
"""Test compare abc."""
import sys
sys.dont_write_bytecode = True

import contextlib
import hashlib
import importlib.util
import io
import sqlite3
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASELINE_SOURCES = {
    "compare_abc": "3f78327caf47bf9e78e1e1554ff7d7ac9a0957b1bf7f5085a47d51b6186fa8c6",
    "abc_baseline_models": "79899dc9ddd6b6f8d9ba68330a7a68e6f21ffe6ed9728e67f043968f113792df",
    "abc_baseline_training": "3d94686089a8c373f5c326eec1c5107342cdd485692ecd846c06c6c747fc6df4",
}


def verify_installation():
    okay = True
    for name, expected in BASELINE_SOURCES.items():
        spec = importlib.util.find_spec(name)
        path = Path(spec.origin).resolve() if spec is not None and spec.origin else None
        try:

            source = path.read_text(encoding="utf-8-sig") if path is not None else ""
            match = hashlib.sha256(source.encode("utf-8")).hexdigest() == expected
        except (OSError, UnicodeError):
            match = False
        print(f"[ABC {'OK' if match else 'MISMATCH'}] {name}.py: {path or 'not found'}", flush=True)
        okay = okay and match
    if not okay:
        print("Restore the baseline modules from the same distribution.", flush=True)
    return okay


if __name__ == "__main__":
    if not verify_installation():
        raise SystemExit(1)
    if sys.argv[1:] == ["--check-install"]:
        raise SystemExit(0)


import numpy as np
import torch

import compare_abc as stage
import abc_baseline_models as models
import validate_inputs as stream


def quiet(call, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


def sample_scaler():
    fields = (*stage.f.SCALAR_NAMES, "cell", "probe", "cell_relative", "cell_spread", "probe_mean")
    return {"fields": {name: dict(available=True, center=0., scale=1., resolution=.001) for name in fields}}


def sample_episode():
    points, step = 81, 10
    times = np.arange(points, dtype=np.int64) * step * 1_000_000_000
    ep = dict(raw_time_ns=times, raw_row=np.arange(1, points+1), grid_time_ns=times.copy(),
              grid_seconds=np.array(step), carry_seconds=np.array(20), pack_voltage_dependency=np.array("unknown"),
              motor_ids=np.array(["1", "2"]), motor_fields=np.array(stage.f.MOTOR_FIELDS))
    values = {
        "scalar": 10. + np.arange(len(stage.f.SCALAR_NAMES)),
        "category": np.arange(3),
        "cell": 3.2 + np.arange(20, dtype=np.float32) * .01,
        "probe": np.array([30., 31.]),
        "motor": 10. + np.arange(4),
    }
    for group, columns in values.items():
        ep[group+"_values"] = np.tile(np.asarray(columns, dtype=np.float32), (points, 1))
        ep[group+"_valid"] = np.ones((points, len(columns)), bool)
        ep[group+"_quality"] = np.zeros((points, len(columns)), np.uint8)
    ep["scalar_valid"][:, [stage.f.SCALAR_NAMES.index(field) for field in stage.f.MOTOR_FIELDS]] = False
    args = stage.f.parser().parse_args(["prepare", "--input-dir", "unused", "--output-dir", "unused"])
    car = "1 (test)"
    meta = stage.f.metadata_for(car, {}, "population")
    row = next(stage.f.make_windows(ep, stage.f.align_episode(ep), "test_episode", car, meta, args))
    return ep, row, vars(args)


def asynchronous_episode():
    ep, row, settings = sample_episode()
    row["window_id"] += "_asynchronous"
    end = int(row["input_index_end"])
    for field, lag in (("pack_voltage", 1), ("temp_max", 2), ("temp_min", 1)):
        column = stage.f.SCALAR_NAMES.index(field)
        ep["scalar_valid"][end-lag+1:end+1, column] = False
    return ep, row, settings


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_allowed_features_are_invariant_to_future_hidden_values_and_identity(self):
        ep, row, settings = asynchronous_episode()
        scaler = sample_scaler()
        for task in stage.TASKS:
            phase = stage.d.TASK_PHASE[task]
            original = stage.n.make_example(ep, row, scaler, settings, phase)
            changed = {key: value.copy() for key, value in ep.items()}
            after = ep["raw_time_ns"] > int(row["input_end_ns"])
            for group in stage.f.groups_for(ep):
                changed[group + "_values"][after] = 0
                changed[group + "_valid"][after] = False
            changed["motor_ids"] = np.array(["97", "13"])
            if task == "A":
                seed = int(hashlib.sha256(row["window_id"].encode()).hexdigest()[:8], 16)
                _, held = stage.f.make_input(ep, int(row["input_index_start"]), int(row["input_index_end"]),
                                             scaler, scenario="point", seed=seed, fraction=.3, pack_voltage_policy="remove")
                for group, data in held.items():
                    if group == "category":
                        continue
                    time, column = np.where(data["target_mask"])
                    changed[group + "_values"][data["raw_index"][time, column], column] += 123
            copy = stage.n.make_example(changed, dict(row, vehicle_id="no identity"), scaler, settings, phase)
            stage.n.assert_tensor_inputs_equal(original["inputs"], copy["inputs"], "input counterfactual")
            reference_table, new_table = (models.tabular_rows(case["inputs"], task) for case in (original, copy))
            self.assertEqual(set(reference_table), set(new_table))
            for key in reference_table:
                for p, q in zip(reference_table[key], new_table[key]):
                    np.testing.assert_array_equal(p, q)
        b = stage.n.make_example(ep, row, scaler, settings, "B")
        table = models.tabular_rows(b["inputs"], "B")
        self.assertEqual(len(table["motor_speed"][2]), 2)
        self.assertEqual(len(table["motor_torque"][2]), 2)

    def test_neural_output_and_cell_reordering(self):
        ep, row, settings = asynchronous_episode()
        for task in stage.TASKS:
            example = stage.n.make_example(ep, row, sample_scaler(), settings, stage.d.TASK_PHASE[task])
            inputs, targets = stage.n.collate_examples([example])
            order = torch.arange(inputs["x"].shape[2])
            order[:20] = order[:20].flip(0)
            reordered = dict(inputs, x=inputs["x"][:, :, order], entity_type=inputs["entity_type"][:, order],
                             entity_exists=inputs["entity_exists"][:, order])
            for name in models.NEURAL:
                with self.subTest(task=task, method=name):
                    model = models.SequenceModel(name, task, inputs["x"].shape[1])
                    score = model(inputs)
                    loss = models.supervised_loss(score, targets, task)
                    loss.backward()
                    self.assertTrue(any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in model.parameters()))
                    with torch.no_grad():
                        expected = score[:, :, order] if task == "A" else score[:, order]
                        torch.testing.assert_close(model(reordered), expected, atol=3e-6, rtol=3e-5)

    def test_a_closure_preserves_earlier_original_labels_in_training_and_inference(self):
        ep, row, settings = asynchronous_episode()
        example = stage.n.make_example(ep, row, sample_scaler(), settings, "point30_remove")
        inputs, targets = example["inputs"], example["targets"]
        labels, mask, ids = (targets[key].numpy() for key in ("a", "a_mask", "field_index"))
        earlier = {(t, stage.n.FIELDS[ids[entity, channel]]) for t, entity, channel in np.argwhere(mask[:-1])}
        self.assertEqual(earlier, {(28, "temp_max"), (29, "temp_min"), (29, "pack_voltage")})
        learned = stage.fitting.source_fields(example, "A", 24, 17)
        table = models.tabular_rows(inputs, "A")
        for query, field in earlier:
            semantic = ids == stage.n.FIELD_ID[field]
            self.assertFalse(mask[-1][semantic].any(), "Carried cutoff value must not add a label")
            x, offset = stage.r.features(inputs, query)
            true_rows = semantic & mask[query]
            np.testing.assert_array_equal(learned[field][0], x[true_rows].astype(np.float32))
            np.testing.assert_array_equal(learned[field][1], (labels[query][true_rows] - offset[true_rows]).astype(np.float32))
            positions = (query * ids.size) + np.flatnonzero(true_rows)
            self.assertTrue(np.isin(positions, table[field][2]).all())

        estimators = {field: models.ConstantRegressor(123.) for field in learned}
        networks = {name: models.SequenceModel(name, "A", inputs["x"].shape[0]).eval() for name in models.NEURAL}
        scores = stage.predict_batch([inputs], "A", {"ridge": estimators}, networks, SimpleNamespace(device="cpu"), 1)[0]
        for query, field in earlier:
            selected = (ids == stage.n.FIELD_ID[field]) & mask[query]
            _, offset = stage.r.features(inputs, query)
            np.testing.assert_array_equal(scores["ridge"][query][selected], (offset + 123.)[selected])
        self.assertTrue(all(value.shape == mask.shape for value in scores.values()))
        _, batch_targets = stage.n.collate_examples([example])
        changed = batch_targets["a"].clone()
        changed[:, :-1] += batch_targets["a_mask"][:, :-1]
        changed.requires_grad_()
        models.supervised_loss(changed, batch_targets, "A").backward()
        self.assertTrue((changed.grad[:, :-1][batch_targets["a_mask"][:, :-1]] > 0).all())

    def test_a_neural_patch_boundary(self):
        ep, row, settings = asynchronous_episode()
        example = stage.n.make_example(ep, row, sample_scaler(), settings, "point30_remove")
        inputs, _ = stage.n.collate_examples([example])
        features = inputs["x"].reshape(*inputs["x"].shape[:3], stage.n.CHANNELS, stage.n.FLAGS)
        query = 15
        features[0, query, 0, 0, :5] = 0
        features[0, query, 0, 0, 5] = 1
        changed = dict(inputs, x=inputs["x"].clone())
        raw = changed["x"].reshape_as(features)
        pad = (-features.shape[1]) % stage.n.PATCH_POINTS
        patch = (query + pad) // stage.n.PATCH_POINTS
        end = (patch + 1) * stage.n.PATCH_POINTS - pad - 1
        raw[:, end+1:, ..., 0] += 50.
        with torch.no_grad():
            for method in models.NEURAL:
                model = models.SequenceModel(method, "A", features.shape[1]).eval()
                torch.testing.assert_close(model(inputs)[:, query], model(changed)[:, query], rtol=1e-5, atol=1e-5)

    def test_a_development_earlier_labels_use_the_frozen_denominator(self):
        ep, row, settings = asynchronous_episode()
        car = row["vehicle_id"]
        fields = {"pack_voltage", "temp_max", "temp_min"}
        qualified = {("A", "point30_remove"): fields}
        registered = {car: {("A", "point30_remove", field): True for field in fields}}
        scaler = sample_scaler()
        example = stage.n.make_example(ep, row, scaler, settings, "point30_remove", qualified)
        statistical = stage.m.statistical_predictions(ep, row, scaler, "A", example)
        historical = stage.r.predict(example, "A", {})
        counters = defaultdict(stage.b.new_counter)
        stage.m.add_regression(counters, example, historical, statistical, fields, scaler, int(row["time_block"]))
        coverage, metrics = stage.m.finalize(counters, car, "A", registered, scaler)
        reference_scores = [{key: "" if value is None else str(value) for key, value in result.items()} for result in metrics]
        ctx = SimpleNamespace(qualified={car: qualified}, registered=registered, scaler=scaler, settings=settings,
                              archives=SimpleNamespace(bounded=lambda *_: (ep, row)), device="cpu")
        args = SimpleNamespace(threads=1, eval_batch_size=8)
        estimators = {field: models.ConstantRegressor(123.) for field in fields}
        model = models.SequenceModel("gru", "A", len(example["inputs"]["elapsed_seconds"])).eval()
        with patch.object(stage.d, "window_rows", return_value=[(row, {})]):
            rows, values = stage.evaluate_vehicle(ctx, None, "A", car, {"ridge": estimators}, {"gru": model},
                                                  ["ridge", "gru"], args, (coverage, reference_scores))
        for result in rows:
            self.assertEqual(result["label_elements"], 1)
            self.assertEqual(result["common_elements"], 1)
        for result in values:
            if result["method"] == "ridge":
                self.assertAlmostEqual(result["mae"], 123.)

    def test_only_committed_matching_a_source_shards_are_reused(self):
        ep, row, settings = sample_episode()
        final_only = stage.n.make_example(ep, row, sample_scaler(), settings, "point30_remove")
        ep, row, settings = asynchronous_episode()
        earlier = stage.n.make_example(ep, row, sample_scaler(), settings, "point30_remove")
        examples = [dict(case, audit=dict(case["audit"], vehicle_id=car)) for car, case in
                    (("good", final_only), ("damaged", final_only), ("missing", earlier))]
        windows = [{"real_targets": {"A": int(case["targets"]["a_mask"].sum())}} for case in examples]
        pools = {"good": [0], "damaged": [1], "missing": [2]}
        ctx = SimpleNamespace(roles=dict.fromkeys(pools, "source"))
        args = SimpleNamespace(b_max_targets=24, seed=17)
        with tempfile.TemporaryDirectory() as temp:
            old_root, new_root = (Path(temp).resolve() / name for name in ("old", "new"))
            old_dir, new_dir = (root / "A/tabular/source" for root in (old_root, new_root))
            old_dir.mkdir(parents=True)
            code = {name: hashes[1] for name, hashes in stage.LEGACY_CODE.items()}
            common = dict.fromkeys((*stage.control.BINDINGS, "numpy"), "fixture")
            old = dict(common, version=stage.LEGACY_VERSION, tasks=["A"], code_sha256=code)
            stage.f.atomic_json(old_root / "compare_abc_config.json", old)
            old_token = stage.b.canonical_hash(old)
            source = SimpleNamespace(pools={"A": {"good": [0], "damaged": [1]}}, records=windows,
                                     example=lambda index, task: examples[index])
            quiet(stage.fitting.source_shards, ctx, source, "A", old_dir, args, old_token)
            good = hashlib.sha256(b"good").hexdigest() + ".npz"
            damaged = hashlib.sha256(b"damaged").hexdigest() + ".npz"
            (old_dir / damaged).write_bytes(b"damaged")

            new = dict(common, version=stage.VERSION, code_sha256=code)
            previous = stage.legacy_a_source(old_root, new_root, new)
            read = []

            def example(index, task):
                read.append(index)
                return examples[index]

            amended = SimpleNamespace(pools={"A": pools}, records=windows, example=example)
            quiet(stage.fitting.source_shards, ctx, amended, "A", new_dir, args, "new-token", previous)
            self.assertEqual(read, [1, 2])
            self.assertEqual((new_dir / good).read_bytes(), (old_dir / good).read_bytes())
            self.assertEqual((old_dir / damaged).read_bytes(), b"damaged")
            state = stage.fitting.cached_state(new_dir, Path(good).with_suffix(".json").name, "new-token")
            self.assertEqual(state["reused_from"]["config_sha256"], old_token)

    def test_rankers_accept_exact_fractional_relevance_and_group_weights(self):
        rng = np.random.default_rng(17)
        y = np.tile(np.array([0., .25, 1./3, .5, .75, 1.], np.float32), 10)
        x = rng.normal(size=(len(y), 5)).astype(np.float32)
        x[:, 0] = y
        data = models.make_fit_data([(x, y, np.full(10, 6)), (x[:24], y[:24], np.full(4, 6))], 17)
        self.assertAlmostEqual(data.group_weight[:10].sum(), data.group_weight[10:].sum())
        self.assertAlmostEqual(data.weight[:60].sum(), data.weight[60:].sum())
        with patch.object(models, "TREES", 5):
            for name in ("xgboost", "lightgbm", "catboost"):
                model, details = models.fit_estimator(name, "C", data, 17, 1)
                actual = models.predict_estimator(name, model, x, 1)
                self.assertEqual(actual.shape, y.shape)
                self.assertTrue(np.isfinite(actual).all())
                if name == "lightgbm":
                    np.testing.assert_array_equal(details["label_gain"], np.unique(y))

    def test_svr_bounded_rows_and_batched_rbf_prediction(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(200, 9)).astype(np.float32)
        y = np.sin(x[:, 0])
        data = models.make_fit_data([(x[:100], y[:100], np.repeat(5, 20)),
                                     (x[100:], y[100:], np.repeat(10, 10))], 17, 80)
        self.assertEqual(len(data.y), 80)
        model, _ = models.fit_estimator("svr", "B", data, 17, 1)
        actual = models.predict_estimator("svr", model, x, 1)
        np.testing.assert_allclose(actual, model.predict(x), rtol=1e-10, atol=1e-10)
        almost_constant = models.make_fit_data([(x, 1e-3 * y, np.repeat(10, 20))], 17)
        model, details = models.fit_estimator("svr", "B", almost_constant, 17, 1)
        self.assertEqual(details["support_vectors"], 0)
        np.testing.assert_allclose(models.predict_estimator("svr", model, x, 1), model.predict(x))


def prepare_development_fixture(root):
    """Generate enough independent synthetic windows for frozen ABC qualification."""
    inputs = root / "input"
    inputs.mkdir()
    cars = ("1 (1)", "1 (2)", "1 (3)")
    times = stage.f.pd.date_range("2023-11-01", periods=4501, freq="10s")
    operating_data = []
    for index, timestamp in enumerate(times):
        operating_data.append({
            "timestamp": str(timestamp), "total_voltage": None if index % 7 == 1 else 320 + index * .01,
            "total_current": index % 5, "SOC": 50 - index * .01, "vehicle_speed": index % 23,
            "vehicle_status": 1, "charging_status": 3, "operating_mode": 1,
            "motor_speed": 10 + index % 400, "motor_torque": 2 + index % 50 * .01,
            "maximum_temperature": None if index % 7 == 2 else 30, "minimum_temperature": 29,
            "cell_volt_string": ",".join(str(3.2 + cell * .01 + index % 60 * .001) for cell in range(4)),
            "temp_string": "29,30", "highest_alarm_level": 2,
        })
    frame = stage.f.pd.DataFrame(operating_data)
    for index, car in enumerate(cars):
        frame.assign(SOC=frame["SOC"] + index).to_csv(inputs / (car + ".csv"), encoding="utf-8-sig", index=False)
    split = root / "split.json"
    stage.f.atomic_json(split, dict(scope="development", source=[cars[0]], validation=[cars[1]], target=[cars[2]]))
    data, base, supervised = root / "prepared", root / "baselines", root / "supervised"
    scaler = root / "scaler/source_scaler.json"
    validation = root / "validation/input_validation.json"
    stage.f.prepare(stage.f.parser().parse_args([
        "prepare", "--input-dir", str(inputs), "--output-dir", str(data), "--input-format", "csv", "--resume"]))
    stage.f.fit(stage.f.parser().parse_args([
        "fit", "--data-dir", str(data), "--split-file", str(split), "--output-dir", str(scaler.parent)]))
    stream.validate(data, scaler, validation.parent)
    stage.b.run_baselines(data, scaler, validation, base, True)
    stage.train.run(stage.train.parser().parse_args([
        "--data-dir", str(data), "--scaler-file", str(scaler), "--input-validation-file", str(validation),
        "--baseline-dir", str(base), "--output-dir", str(supervised), "--device", "cpu", "--steps", "1",
        "--validate-every", "1", "--checkpoint-every", "1", "--source-windows-per-vehicle", "8",
        "--batch-size", "1", "--accumulation", "1", "--width", "16", "--layers", "1", "--cpu-threads", "1",
    ]))
    return stage.rt.preflight(SimpleNamespace(data_dir=data, baseline_dir=base, supervised_dir=supervised, scaler_file=scaler,
                                              input_validation_file=validation, output_dir=root / "reference_fixture",
                                              device="cpu"))


class SyntheticReference(torch.nn.Module):
    """Deterministic test scores written using the frozen evaluation API."""

    def forward(self, inputs, history):
        batch, times, entities, _ = inputs["x"].shape
        return {"a": history.new_zeros((batch, times, entities, stage.n.CHANNELS)),
                "b": history, "c": history.new_full((batch, entities), .5)}


def write_reference_fixture(ctx):
    """Create the archive format used by the reader, entirely in the test directory."""
    root = ctx.output_dir
    root.mkdir()
    cfg = stage.rt.make_config(ctx, SimpleNamespace(steps=2), stage.FROZEN_ENCODER_VERSION, (), dict(
        refinement={"seed": 17, "steps": 2}, tasks=list(stage.TASKS), fixed_final_selection=True,
        training_roles=["source"], evaluation_roles=["validation"], target_used=False, synthetic_test_only=True))
    digest = stage.b.canonical_hash(cfg)
    stage.f.atomic_json(root / (stage.FROZEN_ENCODER_PREFIX + "_config.json"), cfg)
    encoder, heads = root / "shared_encoder.pt", root / "frozen_heads.pt"
    encoder.write_bytes(b"Synthetic fixture encoder identity")
    heads.write_bytes(b"Synthetic fixture heads identity")
    encoder_sha, head_sha = stage.f.sha256(encoder), stage.f.sha256(heads)
    stage.f.atomic_json(root / "abc_lineage.json", dict(
        encoder_sha256=encoder_sha, frozen_heads_sha256=head_sha, head_tensor_digest=head_sha,
        same_encoder_object_for_ABC=True, A_reevaluated=True, adaptation_seed=17, source_statistics_unchanged=True))
    previous = [stage.r.read_csv(ctx.supervised_dir / ("validation_" + name + ".csv")) for name in ("coverage", "per_vehicle")]
    scores = []
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as connection:
        for task in stage.TASKS:
            references = [[row for row in table if row["architecture"] == "hierarchical" and row["task"] == task
                           and row["checkpoint_selection"] == "fixed_final"] for table in previous]
            folder = root / ("candidate_" + task)
            stage.evaluator.evaluate(SyntheticReference(), task, "final", head_sha, encoder_sha, folder, digest, ctx,
                                     connection, ctx.train_settings, references)
            summary = next(row for row in stage.r.read_csv(folder / "validation/final/validation_summary.csv")
                           if row["scope"] == stage.SCOPE and row["field"] == stage.OVERALL and row["method"] == "neural")
            for metric in stage.METRICS[task]:
                scores.append(dict(phase="candidate", task=task, metric=metric, vehicles=summary["vehicles_scored"],
                                   value=summary[metric + "_vehicle_macro"]))
    stage.train.atomic_csv(root / "scores.csv", scores)
    stage.rt.write_completed(root, stage.FROZEN_ENCODER_PREFIX, dict(
        status=stage.FROZEN_ENCODER_STATUS, config=cfg, config_sha256=digest, head_digest=head_sha,
        new_head_updates=0, new_encoder_adapter_updates=2, target_used=False, synthetic_test_only=True))
    return {(row["task"], row["metric"]): (int(row["vehicles"]), float(row["value"])) for row in scores}


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="abc-test-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        ctx = quiet(prepare_development_fixture, cls.root)
        cls.frozen_root = ctx.output_dir
        cls.scores = quiet(write_reference_fixture, ctx)
        cls.before = {path: stage.f.sha256(path) for path in cls.root.rglob("*") if path.is_file()}

    def args(self, name, *extra):
        return stage.parser().parse_args(["--frozen-encoder-dir", str(self.frozen_root), "--output-dir", str(self.root / name),
                                          "--scaler-file", str(self.root / "scaler/source_scaler.json"),
                                          "--input-validation-file", str(self.root / "validation/input_validation.json"),
                                          "--threads", "1", "--neural-steps", "2", "--neural-batch-size", "1",
                                          "--neural-accumulation", "1", "--resume", *extra])

    def test_all_36_jobs_reuse_frozen_encoder_and_resume(self):
        args = self.args("abc")
        original_atomic = stage.f.atomic_json
        original_verify = stage.d.Archives.verify
        original_load = torch.load
        original_example = stage.n.make_example
        earlier_labels = set()
        calls = []

        def guard(archives, episode):
            if episode["vehicle_id"] == "1 (3)":
                raise AssertionError("Target archive was accessed")
            return original_verify(archives, episode)

        def load(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and self.frozen_root.resolve() in Path(path).resolve().parents:
                raise AssertionError("frozen_encoder weights were opened for model loading")
            return original_load(path, *args, **kwargs)

        def make_example(*args, **kwargs):
            example = original_example(*args, **kwargs)
            if bool(example["targets"]["a_mask"][:-1].any()):
                earlier_labels.add(example["audit"]["vehicle_id"])
            return example

        def interrupt(path, value):
            original_atomic(path, value)
            if Path(path).parent == args.output_dir.resolve() / "C/validation" and "files" in value:
                calls.append(path)
                raise KeyboardInterrupt()

        with (patch.object(stage, "FROZEN_ENCODER_STEPS", 2), patch.object(stage, "FROZEN_ENCODER_SCORES", self.scores),
              patch.object(torch, "load", new=load),
              patch.object(stage.n, "make_example", new=make_example),
              patch.object(stage.d.Archives, "verify", new=guard),
              patch.object(models, "TREES", 5), patch.object(models, "FOREST_TREES", 6)):
            with patch.object(stage.f, "atomic_json", new=interrupt), self.assertRaises(KeyboardInterrupt):
                quiet(stage.run, args)
            self.assertTrue(calls)
            self.assertFalse((args.output_dir / "comparison_summary.csv").exists())
            with patch.object(models, "fit_estimator", side_effect=AssertionError("Do not refit")):
                report = quiet(stage.run, args)
                self.assertEqual(report, quiet(stage.run, args))
        self.assertEqual(report["coral_forward_calls"], 0)
        self.assertEqual(report["model_task_runs"], 36)
        self.assertTrue(report["all_36_methods_tasks"])
        self.assertIn("1 (2)", earlier_labels)
        rows = stage.r.read_csv(args.output_dir / "comparison_summary.csv")
        self.assertEqual(len(rows), 48)
        for row in rows:
            key = row["task"], row["metric"]
            self.assertAlmostEqual(float(row["coral_frozen_encoder"]), self.scores[key][1], places=12)
            direction = 1 if key[1] != "normalized_mae" else -1
            self.assertAlmostEqual(float(row["coral_benefit"]),
                                   direction * (float(row["coral_frozen_encoder"]) - float(row["baseline"])), places=12)
        for path, digest in self.before.items():
            self.assertEqual(stage.f.sha256(path), digest, str(path))

    def test_reference_sha_and_denominator_are_required(self):
        args = self.args("broken", "--tasks", "B", "--models", "ridge")
        file = self.frozen_root / "candidate_B/validation/final/validation_coverage.csv"
        old = file.read_bytes()
        try:
            file.write_bytes(old + b" ")
            with patch.object(stage, "FROZEN_ENCODER_STEPS", 2), patch.object(stage, "FROZEN_ENCODER_SCORES", self.scores), self.assertRaisesRegex(ValueError, "SHA"):
                quiet(stage.run, args)
        finally:
            file.write_bytes(old)
        auth = stage.authenticate_reference

        def changed(arguments):
            ctx, refs, provenance = auth(arguments)
            rows = refs["B"]["by_car"]["1 (2)"][0]
            rows[0]["common_windows"] = str(int(rows[0]["common_windows"]) + 1)
            return ctx, refs, provenance

        with (patch.object(stage, "FROZEN_ENCODER_STEPS", 2), patch.object(stage, "FROZEN_ENCODER_SCORES", self.scores),
              patch.object(stage, "authenticate_reference", new=changed), self.assertRaisesRegex(ValueError, "denominator")):
            quiet(stage.run, args)
        self.assertFalse((args.output_dir / "comparison_summary.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
