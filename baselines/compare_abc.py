#!/usr/bin/env python3
"""Compare abc."""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib
import math
import sqlite3
import time
from collections import defaultdict
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import abc_baseline_models as models
import abc_baseline_training as fitting
import evaluate_tasks as evaluator
import statistical_baselines as b
import training_data as d
import task_metrics as m
import train_tasks as train
import neural_pipeline as n
import preprocess as f
import random_frozen_control as control
import ridge_baselines as r
import shared_runtime as rt
import train_support_encoder


VERSION = "CORAL-external-ABC"
PREFIX, STATUS = "compare_abc", "complete_external_ABC_development"
LEGACY_VERSION = "CORAL-external-ABC-cutoff"

LEGACY_CODE = {
    "compare_abc.py": ("569215ac549fadbf121802fe746b3088f22cfac7b5eab26f9893a4cd2f33fc2c",
                       "035612e772fe5fed8f8c3036c7b04bcc5d7731bfe50635a2ff2234fd9895498b"),
    "abc_baseline_training.py": ("885634ee36a4e104e8b27c0929c2643af893d649044aa5bf43030377d7bd8ffa",
                                "84632bd2948e741620e793e5de3a1b3ff785cad71b9e29a7f5a94ca35db453fd"),
    "abc_baseline_models.py": ("303dddb3ce3899c4b812e4f6e6ebcdc2df2ff6cc92065eace2436c4395784256",
                              "445abdb2152a3e352dc19e81c5f2daa802dbd44e7b5aa89cd144c35704182636"),
}
FROZEN_ENCODER_PREFIX = "shared_refine"
FROZEN_ENCODER_STATUS = "complete_shared_encoder_refinement_development"
FROZEN_ENCODER_VERSION = "CORAL-shared-dynamic-residual"
FROZEN_ENCODER_STEPS = 1000

FROZEN_ENCODER_SCORES = {
    ("A", "normalized_mae"): (123, .20372079254791198),
    ("B", "normalized_mae"): (124, .3637088627690925),
    ("C", "ndcg"): (111, .9758916075325265),
    ("C", "recall"): (111, .7180252608699135),
}
TASKS = ("A", "B", "C")
METHODS = models.TABULAR + models.NEURAL
METRICS = {"A": ("normalized_mae",), "B": ("normalized_mae",), "C": ("ndcg", "recall")}
SCOPE = "shared_statistical"
CORAL = "CORAL_frozen_encoder"
OVERALL = evaluator.OVERALL
require = rt.require


def authenticate_reference(args):
    root, out = (path.expanduser().resolve() for path in (args.frozen_encoder_dir, args.output_dir))
    require(root != out and root not in out.parents and out not in root.parents, "Output overlaps frozen frozen_encoder")
    print("[PREFLIGHT] Checking saved CORAL frozen_encoder artifact hashes", flush=True)
    config = b.read_json(root / (FROZEN_ENCODER_PREFIX + "_config.json"))
    report = rt.read_completed(root, FROZEN_ENCODER_PREFIX, b.canonical_hash(config), FROZEN_ENCODER_STATUS, repair_status=False)
    require(report is not None and config == report["config"] and config["version"] == FROZEN_ENCODER_VERSION
            and config["refinement"]["seed"] == 17 and config["refinement"]["steps"] == FROZEN_ENCODER_STEPS
            and report["new_encoder_adapter_updates"] == FROZEN_ENCODER_STEPS and report["new_head_updates"] == 0
            and config["tasks"] == list(TASKS) and config["fixed_final_selection"]
            and config["training_roles"] == ["source"] and config["evaluation_roles"] == ["validation"]
            and config["target_used"] is False and report["target_used"] is False,
            "Expected the completed seed-17, 1000-step CORAL frozen_encoder ABC run")
    require(all(name in report["files"] for name in ("abc_lineage.json", "scores.csv")), "Unbound frozen_encoder reports")
    lineage = b.read_json(root / "abc_lineage.json")
    encoder_sha, head_sha = lineage["encoder_sha256"], lineage["frozen_heads_sha256"]
    require(encoder_sha == report["files"]["shared_encoder.pt"] and head_sha == report["files"]["frozen_heads.pt"]
            and lineage["head_tensor_digest"] == report["head_digest"]
            and lineage["same_encoder_object_for_ABC"] and lineage["A_reevaluated"]
            and lineage["adaptation_seed"] == 17 and lineage["source_statistics_unchanged"],
            "CORAL frozen_encoder ABC lineage differs")
    score_rows = [row for row in r.read_csv(root / "scores.csv") if row["phase"] == "candidate"]
    scores = {(row["task"], row["metric"]): (int(row["vehicles"]), float(row["value"])) for row in score_rows}
    require(len(score_rows) == len(scores) and set(scores) == set(FROZEN_ENCODER_SCORES) and all(
        count == FROZEN_ENCODER_SCORES[key][0] and math.isclose(value, FROZEN_ENCODER_SCORES[key][1], rel_tol=0., abs_tol=5e-10)
        for key, (count, value) in scores.items()), "frozen_encoder scores do not identify the registered full B=0.3637088628 run")


    # post-fit validation paths are supplied because that file records hashes.
    inputs = {name: Path(config[name]).resolve() for name in ("data_dir", "supervised_dir", "baseline_dir")}
    for name, key in (("scaler_file", "scaler_sha256"), ("input_validation_file", "input_validation_sha256")):
        path = getattr(args, name).expanduser().resolve()
        require(path.is_file() and f.sha256(path) == config[key], f"File does not match frozen_encoder: {path}")
        inputs[name] = path
    print("[PREFLIGHT] Checking frozen frozen_encoder data and source manifest", flush=True)
    ctx = rt.preflight(SimpleNamespace(**inputs, output_dir=out, device=args.device))
    binding = {"SUPERVISED_report_sha256": f.sha256(ctx.supervised_dir / "run_report.json"),
               "source_manifest_sha256": ctx.SUPERVISED_report["source_manifest_sha256"], "index_sha256": ctx.index["sha256"]}
    require(all(config[key] == value for key, value in binding.items()), "frozen_encoder SUPERVISED, source or index is different")
    reference = {}
    validators = {car for car, role in ctx.roles.items() if role == "validation"}
    for task in TASKS:
        job = root / ("candidate_" + task)
        name = f"candidate_{task}/validation/final/validation_report.json"
        saved = evaluator.verify_validation(job, {"path": "validation/final/validation_report.json",
                                                  "sha256": report["files"][name]}, ctx.archives)
        token = b.canonical_hash(dict(config=report["config_sha256"], head=head_sha,
                                      encoder=encoder_sha, task=task, stage="final"))
        require(saved["token"] == token and saved["task"] == task and saved["stage"] == "final"
                and saved["head_sha256"] == head_sha and saved["encoder_sha256"] == encoder_sha
                and saved["strict_original_task_denominator_match"]
                and saved["registered_validation_vehicles"] == len(validators), "frozen_encoder validation lineage differs for " + task)
        tables = {table: r.read_csv(job / "validation" / "final" / ("validation_" + table + ".csv"))
                  for table in ("coverage", "per_vehicle", "summary")}
        require({row["vehicle_id"] for row in tables["coverage"]} == validators, "frozen_encoder development vehicle grid differs")
        summary = [row for row in tables["summary"] if row["scope"] == SCOPE
                   and row["field"] == OVERALL and row["method"] == "neural"]
        require(len(summary) == 1 and all(
            int(summary[0]["vehicles_scored"]) == scores[task, metric][0]
            and float(summary[0][metric + "_vehicle_macro"]) == scores[task, metric][1] for metric in METRICS[task]),
            "frozen_encoder historical score tables disagree for " + task)
        by_car = defaultdict(lambda: ([], []))
        for table, index in (("coverage", 0), ("per_vehicle", 1)):
            for row in tables[table]:
                by_car[row["vehicle_id"]][index].append(row)
        reference[task] = dict(tables, by_car=dict(by_car))
    provenance = dict(directory=str(root), report_sha256=f.sha256(root / (FROZEN_ENCODER_PREFIX + "_run_report.json")),
                      encoder_sha256=encoder_sha, heads_sha256=head_sha, score_sha256=report["files"]["scores.csv"])
    return ctx, reference, provenance


def predict_batch(batch_inputs, task, tabular, neural, ctx, threads):
    """Scorers only receive the permitted input dictionary."""
    predictions = [{} for _ in batch_inputs]
    table = defaultdict(list)
    if tabular:
        for index, inputs in enumerate(batch_inputs):
            predictions[index].update({method: np.zeros(models.output_shape(inputs, task)) for method in tabular})
            for field, (x, offset, positions) in models.tabular_rows(inputs, task).items():
                table[field].append((index, x, offset, positions))
        for field, rows in table.items():
            x = np.concatenate([row[1] for row in rows])
            splits = np.cumsum([len(row[1]) for row in rows][:-1])
            for method, estimators in tabular.items():
                if field not in estimators:
                    # No scored development field may be missing a source fit.
                    continue
                values = models.predict_estimator(method, estimators[field], x, threads)
                require(values.shape == (len(x),) and np.isfinite(values).all(), f"{task}/{method} invalid scores for {field}")
                for (index, _, offset, positions), fitted in zip(rows, np.split(values, splits)):
                    predictions[index][method].ravel()[positions] = offset + fitted
    if neural:
        inputs = train_support_encoder.collate_inputs([{"inputs": value} for value in batch_inputs])
        inputs = n.to_device(inputs, ctx.device)
        with torch.inference_mode():
            for method, model in neural.items():
                values = model(inputs).cpu().numpy()
                for index, sample in enumerate(batch_inputs):
                    entities = sample["x"].shape[1]
                    predictions[index][method] = values[index, :, :entities] if task == "A" else values[index, :entities]
    for inputs, outputs in zip(batch_inputs, predictions):
        for method, prediction in outputs.items():
            require(prediction.shape == models.output_shape(inputs, task) and np.isfinite(prediction).all(),
                    f"{task}/{method} produced invalid predictions")
    return predictions


def evaluate_vehicle(ctx, connection, task, car, tabular, neural, methods, args, reference):
    fields = d.task_fields(car, task, ctx.qualified)
    counters, batch = defaultdict(b.new_counter), []
    index_method = methods[0]

    def consume():
        inputs = [item[0]["inputs"] for item in batch]
        predictions = predict_batch(inputs, task, tabular, neural, ctx, args.threads)
        for (example, statistical, ranking, block), scores in zip(batch, predictions):
            prediction = scores.pop(index_method)
            if task == "C":
                cells = example["layout"]["cell"]
                m.add_ranking(counters, example, prediction, {**statistical, **{k: v[cells] for k, v in scores.items()}}, ranking, block)
            else:
                m.add_regression(counters, example, prediction, {**statistical, **scores}, fields, ctx.scaler, block)
        batch.clear()

    if fields:
        for row, episode in d.window_rows(connection, car):
            if not d.candidate(row, task):
                continue
            ep, local = ctx.archives.bounded(row, episode)
            example = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], ctx.qualified.get(car, {}))
            statistical = m.statistical_predictions(ep, local, ctx.scaler, task, example)
            ranking = None
            if task == "C" and d.real_count(example):
                settings = ctx.settings
                ranking = f.ranking_target(ep, int(local["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                                           settings["future_tolerance_seconds"], settings["min_future_fraction"], settings["min_cell_fraction"])
            batch.append((example, statistical, ranking, int(local["time_block"])))
            if len(batch) == args.eval_batch_size:
                consume()
        if batch:
            consume()
    coverage, originals = m.finalize(counters, car, task, ctx.registered, ctx.scaler)
    evaluator.check_reference(coverage, originals, *reference)
    rows = []
    for row in originals:
        if row["scope"] != SCOPE:
            continue
        if row["method"] != "neural":
            rows.append(row)
            continue
        rows.append(dict(row, method=index_method))
        counter, count = counters[(row["field"], SCOPE)], row["common_windows"]
        for method in methods[1:]:
            score = dict(row, method=method)
            if count and task == "C":
                score.update(ndcg=counter["sum_ndcg"][method] / count, recall=counter["sum_recall"][method] / count)
            elif count:
                mae = counter["sum_abs"][method] / count
                score.update(mae=mae, rmse=math.sqrt(counter["sum_sq"][method] / count),
                             normalized_mae=mae / ctx.scaler["fields"][row["field"]]["scale"])
            rows.append(score)
    for row in coverage:
        for name in ("method_windows", "method_elements"):
            counts = row[name]
            if "neural" in counts:
                value = counts.pop("neural")
                if row["scope"] == "all_real":
                    counts.update(dict.fromkeys(methods, value))
                else:
                    counts[index_method] = value
    return coverage, rows


def evaluate(ctx, connection, task, tabular, neural, methods, args, reference, folder, token):
    if tabular:
        from threadpoolctl import threadpool_limits
        limit = threadpool_limits(limits=args.threads)
    else:
        limit = nullcontext()
    validators = sorted(car for car, role in ctx.roles.items() if role == "validation")
    folder.mkdir(parents=True, exist_ok=True)
    coverage, metrics = [], []
    with limit:
        for number, car in enumerate(validators, 1):
            slug = hashlib.sha256(car.encode()).hexdigest()
            state_path, name = slug + ".json", slug + ".result.json"
            state = fitting.cached_state(folder, state_path, token)
            if state is None:
                rows, values = evaluate_vehicle(ctx, connection, task, car, tabular, neural, methods, args, reference[car])
                result = dict(vehicle_id=car, task=task, coverage=rows, metrics=values)
                f.atomic_json(folder / name, result)
                f.atomic_json(folder / state_path, dict(token=token, files={name: f.sha256(folder / name)}))
            else:
                require(set(state["files"]) == {name}, "Validation checkpoint path changed")
                result = b.read_json(folder / name)
                require(result["vehicle_id"] == car and result["task"] == task, "Validation checkpoint identity changed")
            coverage.extend(result["coverage"])
            metrics.extend(result["metrics"])
            print(f"[{task} VALIDATION] {number}/{len(validators)} {car}", flush=True)
    return coverage, metrics


def paired_output(task, method, current, summary, reference):
    def normalized(rows, label):
        return [dict({key: "" if value is None else value for key, value in row.items()},
                     architecture="external_comparison", stage="final", method="neural")
                for row in rows if row["method"] == label and row["scope"] == SCOPE]

    fields, vehicles, _ = control.paired_tables(
        normalized(reference["per_vehicle"], "neural"), normalized(current, method),
        normalized(reference["summary"], "neural"), normalized(summary, method))
    paired = [dict(vehicle_id=row["vehicle_id"], task=task, metric=row["metric"], method=method,
                   fields_scored=row["qualified_fields"], coral_frozen_encoder=row["P"], baseline=row["R"],
                   coral_benefit=row["P_benefit"]) for row in vehicles]
    totals = []
    for metric in METRICS[task]:
        rows = [row for row in paired if row["metric"] == metric]
        delta = np.array([row["coral_benefit"] for row in rows])
        require(len(rows) and np.isfinite(delta).all(), "Incomplete paired comparison")
        rng = np.random.default_rng(20261117)
        sampled = np.concatenate([delta[rng.integers(len(delta), size=(500, len(delta)))].mean(1) for _ in range(40)])
        lower, upper = np.quantile(sampled, [.025, .975])
        totals.append(dict(task=task, metric=metric, method=method, vehicles_scored=len(rows),
                           coral_frozen_encoder=float(np.mean([row["coral_frozen_encoder"] for row in rows])),
                           baseline=float(np.mean([row["baseline"] for row in rows])),
                           coral_benefit=float(delta.mean()), ci95_lower=float(lower), ci95_upper=float(upper),
                           coral_better_vehicles=int((delta > 1e-12).sum()),
                           baseline_better_vehicles=int((delta < -1e-12).sum()),
                           tied_vehicles=int((np.abs(delta) <= 1e-12).sum()),
                           bootstrap_replicates=len(sampled), interval_scope="paired_vehicle_pointwise_fixed_development_runs"))
    field_rows = [dict(task=task, metric=row["metric"], method=method, vehicle_id=row["vehicle_id"],
                       field=row["field"], common_qualified=row["common_qualified"], coral_frozen_encoder=row["P"],
                       baseline=row["R"], coral_benefit=row["P_benefit"]) for row in fields]
    return field_rows, paired, totals


def library_versions(methods):
    modules = set()
    if set(methods) & set(models.TABULAR):
        modules.update(("sklearn", "joblib", "scipy", "threadpoolctl"))
    modules.update(set(methods) & {"xgboost", "lightgbm", "catboost"})
    versions = {}
    for name in sorted(modules):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as exc:
            raise ValueError(f"Cannot import {name} in the active environment: {exc}") from exc
        versions[name] = module.__version__
    return versions


def legacy_a_source(path, output, config):
    if path is None:
        return None
    root = path.expanduser().resolve()
    require(root != output and root not in output.parents and output not in root.parents,
            "The previous and revised ABC output directories must be separate")
    try:
        old = b.read_json(root / (PREFIX + "_config.json"))
        bindings = (*control.BINDINGS, "numpy")
        code = old["code_sha256"]
        require(old["version"] == LEGACY_VERSION and "A" in old["tasks"]
                and all(old[key] == config[key] for key in bindings)
                and all(code[name] in digests for name, digests in LEGACY_CODE.items())
                and all(code[name] == digest for name, digest in config["code_sha256"].items()
                        if name not in LEGACY_CODE), "Previous A source configuration or feature code differs")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"[A SOURCE TABLE] Rebuilding from frozen inputs. Previous cache unavailable: {exc}", flush=True)
        return None
    return root / "A" / "tabular" / "source", b.canonical_hash(old)


def run(args):
    methods = [method for method in METHODS if method in args.models]
    tasks = [task for task in TASKS if task in args.tasks]
    libraries = library_versions(methods)
    ctx, reference, provenance = authenticate_reference(args)
    torch.set_num_threads(args.threads)
    options = {key: getattr(args, key) for key in ("seed", "threads", "neural_steps", "neural_batch_size",
               "neural_accumulation", "eval_batch_size", "b_max_targets", "svr_max_rows")}
    config = rt.make_config(ctx, SimpleNamespace(steps=args.neural_steps), VERSION,
                            (sys.modules[__name__], models, fitting, evaluator, control, b, d, m, n, f, r, rt, train,
                             train_support_encoder),
                            dict(frozen_encoder=provenance, models=methods, tasks=tasks, baseline_options=options, libraries=libraries,
                                 scope=SCOPE, protocol="point30_remove_L300_H300", fixed_final_selection=True,
                                 a_query_rule="all_original_positions_in_frozen_mask",
                                 a_neural_context="frozen_encoder_right_aligned_patch_end",
                                 training_roles=["source"], evaluation_roles=["validation"], target_used=False))
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS)
            if done is not None:
                print("[COMPLETE] Verified existing comparisons", flush=True)
                return done
            source = d.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                                  ctx.train_settings["example_cache_mib"] * 2**20)
            previous_a = legacy_a_source(args.reuse_a_source_from, out, config) if "A" in tasks else None
            coverage_rows, all_metrics, fit_rows, fields, cars, comparisons, all_scores = [], [], [], [], [], [], []
            uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                for task in tasks:
                    folder = out / task
                    tabular, tabular_fit = fitting.fit_tabular(ctx, source, task, [m for m in methods if m in models.TABULAR],
                                                              folder / "tabular", args, digest,
                                                              previous_a if task == "A" else None)
                    neural, neural_fit = fitting.fit_neural(ctx, source, task, [m for m in methods if m in models.NEURAL],
                                                            folder / "neural", args, digest)
                    fit_rows.extend(tabular_fit + neural_fit)
                    started = time.perf_counter()
                    coverage, metrics = evaluate(ctx, connection, task, tabular, neural, methods, args,
                                                 reference[task]["by_car"], folder / "validation", digest)
                    print(f"[{task} VALIDATION] coverage verified in {time.perf_counter() - started:.1f}s", flush=True)
                    del tabular, neural
                    summary = m.summarize(metrics)
                    coverage_rows.extend(coverage)
                    all_metrics.extend(metrics)
                    old = reference[task]
                    all_metrics.extend(dict(row, method=CORAL) for row in old["per_vehicle"]
                                       if row["method"] == "neural" and row["scope"] == SCOPE)
                    all_scores.extend(dict(row, method=CORAL) for row in old["summary"]
                                      if row["method"] == "neural" and row["scope"] == SCOPE)
                    all_scores.extend(summary)
                    for method in methods:
                        field_scores, car_scores, totals = paired_output(task, method, metrics, summary, old)
                        fields.extend(field_scores)
                        cars.extend(car_scores)
                        comparisons.extend(totals)
            for name, rows in (("scores", all_scores), ("per_vehicle_fields", all_metrics), ("validation_coverage", coverage_rows),
                               ("source_fit", fit_rows), ("paired_fields", fields), ("paired_vehicles", cars),
                               ("comparison_summary", comparisons)):
                train.atomic_csv(out / (name + ".csv"), rows)
            report = dict(status=STATUS, config=config, config_sha256=digest, coral_forward_calls=0,
                          model_task_runs=len(tasks) * len(methods), all_36_methods_tasks=len(tasks) * len(methods) == 36,
                          full_development_cohort=True, final_target_confirmation=False, target_used=False)
            report = rt.write_completed(out, PREFIX, report)
            print(f"[COMPLETE] {len(comparisons)} paired metric rows in {out / 'comparison_summary.csv'}", flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen-encoder-dir", type=Path, required=True, help="Complete, saved seed-17 frozen encoder directory")
    cli.add_argument("--scaler-file", type=Path, required=True, help="Original frozen_encoder source scaler JSON")
    cli.add_argument("--input-validation-file", type=Path, required=True, help="Original frozen_encoder input validation JSON")
    cli.add_argument("--output-dir", type=Path, required=True, help="Independent output directory")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device for the six neural models")
    cli.add_argument("--models", choices=METHODS, nargs="+", default=METHODS)
    cli.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    cli.add_argument("--seed", type=positive, default=17)
    cli.add_argument("--threads", type=positive, default=4)
    cli.add_argument("--neural-steps", type=positive, default=2000)
    cli.add_argument("--neural-batch-size", type=positive, default=4)
    cli.add_argument("--neural-accumulation", type=positive, default=4)
    cli.add_argument("--eval-batch-size", type=positive, default=8)
    cli.add_argument("--b-max-targets", type=positive, default=24, help="Source tabular B targets per window and field")
    cli.add_argument("--svr-max-rows", type=positive, default=8192, help="Source fit row cap per SVR")
    cli.add_argument("--reuse-a-source-from", type=Path, help="Reuse verified A source shards committed by the November 17 ABC release")
    cli.add_argument("--resume", action="store_true", help="Verify and reuse committed artifacts")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
