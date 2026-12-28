#!/usr/bin/env python3
"""Train ridge encoder."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import ridge_encoder as enc
import local_encoder as le
import random_frozen_control as control

f, b, n, st, rt = control.f, control.b, control.n, control.st, control.rt
d, r, train, transfer, br = control.d, control.r, control.train, control.transfer, control.br
require = rt.require
VERSION = "CORAL-ridge-shared-experiment"
STATUS = "complete_ridge_shared_experiment"
PREFIX = "ridge_shared"


def evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
    """Full original evaluation; zero MUST run the actual Ridge-initialized model."""
    out = folder / "validation" / stage
    out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=stage))
    path = out / "validation_report.json"
    if path.exists():
        record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
        saved = transfer.verify_validation(folder, record, ctx.archives)
        require(saved["token"] == token and saved["stage"] == stage and saved["task"] == task, "Completed validation context changed")
        return record
    begin = time.perf_counter()
    metrics, coverage, vehicle_records = [], [], []
    total_available, total_fallback = Counter(), Counter()
    maximum_ridge_error = 0.
    validators = sorted(vehicle for vehicle, role in ctx.roles.items() if role == "validation")
    model.eval()
    for number, vehicle in enumerate(validators, 1):
        slug = hashlib.sha256(vehicle.encode()).hexdigest()
        saved_path, state_path = out / (slug + ".json"), out / (slug + ".state.json")
        if state_path.exists():
            state = b.read_json(state_path)
            require(state["token"] == token and saved_path.is_file() and state["record_sha256"] == f.sha256(saved_path), "Validation vehicle checkpoint changed")
            result = b.read_json(saved_path)
            require(result["vehicle_id"] == vehicle and result["task"] == task, "Validation identity changed")
            for episode in result["archives"]:
                ctx.archives.verify(episode)
        else:
            counters, episodes, pending = defaultdict(b.new_counter), {}, []
            available, fallback = Counter(), Counter()
            fields = d.task_fields(vehicle, task, ctx.qualified)
            car_ridge_error = 0.

            def consume():
                nonlocal pending, car_ridge_error
                examples = [item[0] for item in pending]
                inputs, targets, base = st.collate(examples)
                if stage == "zero":
                    require(all(torch.count_nonzero(value).item() == 0 for value in model.head.parameters()), "Nonzero initial correction")
                with torch.no_grad():
                    prediction = model(n.to_device(inputs, ctx.device), base.to(ctx.device))[task.lower()].cpu().numpy()
                require(np.isfinite(prediction).all(), "Nonfinite prediction; cannot drop task windows")
                for i, (example, statistical, ranking, row) in enumerate(pending):
                    size = example["inputs"]["x"].shape[1]
                    predicted = prediction[i, :, :size] if task == "A" else prediction[i, :size]
                    if stage == "zero" and task == "A":
                        original = r.predict(example, "A", model.ridge_models)
                        error = float(np.max(np.abs(predicted - original)))
                        require(np.allclose(predicted, original, rtol=1e-8, atol=1e-9), "Initial hybrid A does not reproduce original Ridge")
                        car_ridge_error = max(car_ridge_error, error)
                    if task == "C":
                        control.m.add_ranking(counters, example, predicted, statistical, ranking, int(row["time_block"]))
                    else:
                        control.m.add_regression(counters, example, predicted, statistical, fields, ctx.scaler, int(row["time_block"]))
                    if task == "B":
                        if stage == "zero":
                            valid = np.isfinite(statistical["history_mean"])
                            require(np.allclose(predicted[valid], statistical["history_mean"][valid], rtol=1e-6, atol=1e-6), "Initial B does not reproduce legal mean")
                        mask, ids = example["targets"]["b_mask"].numpy(), example["targets"]["field_index"].numpy()
                        ready = example["past_available"].numpy()
                        for field in fields:
                            selected = mask & (ids == n.FIELD_ID[field])
                            available[field] += int((selected & ready).sum())
                            fallback[field] += int((selected & ~ready).sum())
                pending = []

            if fields:
                for row, episode in d.window_rows(connection, vehicle):
                    if not d.candidate(row, task):
                        continue
                    ep, local = ctx.archives.bounded(row, episode)
                    example = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], ctx.qualified.get(vehicle, {}))
                    if task == "B":
                        base, ready = br.protocol_base(ep, local, ctx.scaler)
                    else:
                        base = np.zeros(tuple(example["targets"]["b"].shape), np.float32)
                        ready = np.zeros(base.shape, bool)
                    example["past_base"], example["past_available"] = torch.from_numpy(base), torch.from_numpy(ready)
                    statistical = control.m.statistical_predictions(ep, local, ctx.scaler, task, example)
                    ranking = f.ranking_target(ep, int(local["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"], ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"]) if task == "C" and d.real_count(example) else None
                    pending.append((example, statistical, ranking, local))
                    episodes[episode["file"]] = episode
                    if len(pending) == settings["batch_size"]:
                        consume()
                if pending:
                    consume()
            rows, scores = control.m.finalize(counters, vehicle, task, ctx.registered, ctx.scaler)
            transfer.check_reference(rows, scores, [row for row in references[0] if row["vehicle_id"] == vehicle], [row for row in references[1] if row["vehicle_id"] == vehicle])
            result = dict(vehicle_id=vehicle, task=task, coverage=rows, metrics=scores, archives=list(episodes.values()),
                          base_available_real_elements=dict(available), source_center_fallback_real_elements=dict(fallback),
                          initial_A_maximum_absolute_ridge_difference=car_ridge_error)
            f.atomic_json(saved_path, result)
            f.atomic_json(state_path, dict(token=token, record_sha256=f.sha256(saved_path)))
        coverage.extend(result["coverage"])
        metrics.extend(result["metrics"])
        total_available.update(result["base_available_real_elements"])
        total_fallback.update(result["source_center_fallback_real_elements"])
        maximum_ridge_error = max(maximum_ridge_error, result["initial_A_maximum_absolute_ridge_difference"])
        vehicle_records.append(dict(record=saved_path.name, record_sha256=f.sha256(saved_path), state=state_path.name, state_sha256=f.sha256(state_path)))
        print(f"{folder.name} {stage} validation {number}/{len(validators)} {vehicle}", flush=True)
    summary = control.m.summarize(metrics)
    for name, rows in (("validation_summary.csv", summary), ("validation_per_vehicle.csv", metrics), ("validation_coverage.csv", coverage)):
        train.atomic_csv(out / name, rows)
    report = dict(status="complete_shared_task_validation", task=task, stage=stage, token=token, head_sha256=weight_sha,
                  encoder_sha256=encoder_sha, strict_original_task_denominator_match=True, registered_validation_vehicles=len(validators),
                  score=control.m.selection_score(summary, task), base_available_real_elements=dict(total_available),
                  source_center_fallback_real_elements=dict(total_fallback), vehicle_records=vehicle_records,
                  actual_model_forward_at_zero=True, initial_A_maximum_absolute_ridge_difference=maximum_ridge_error,
                  elapsed_seconds_this_completed_validation_attempt=time.perf_counter() - begin,
                  files={name: f.sha256(out / name) for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv")})
    f.atomic_json(path, report)
    return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))


def transfer_api(models, arm):
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=enc.load_encoder_payload, encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder, task: make_readout(encoder, task, models, arm)))
    return le.make_api(transfer, dict(st=shared, evaluate=evaluate, ARCHITECTURES=enc.ARMS))


def make_readout(encoder, task, models, arm):
    model = enc.FrozenHybridReadout(encoder, task, models, use_neural=arm == "statistics_neural")

    model.ridge_models = models
    return model


def check_inputs(ctx, args):
    pretrain = control.completed_input(args.pretrain_dir, "pretrain", "complete_shared_pretraining")
    previous = control.completed_input(args.transfer_dir, "transfer", transfer.STATUS)
    ridge = control.completed_input(args.ridge_dir, "ridge", "complete_ridge_development")
    for report in (pretrain, previous, ridge):
        control.check_code(report["config"])
        require(report["training_roles"] == ["source"] and not report["target_used"] and not report["source_scaler_refitted"], "Source role/scaler binding changed")
        expected = dict(SUPERVISED_report_sha256=f.sha256(ctx.supervised_dir / "run_report.json"),
                        source_manifest_sha256=ctx.SUPERVISED_report["source_manifest_sha256"],
                        scaler_sha256=f.sha256(ctx.scaler_file), input_validation_sha256=f.sha256(ctx.input_validation_file), index_sha256=ctx.index["sha256"])
        require(all(report["config"][key] == value for key, value in expected.items()), "Input data/source/protocol binding differs")
    require(not pretrain["validation_used"] and not pretrain["supervised_SUPERVISED_initialization"]
            and previous["encoder_frozen"] and previous["pretrain_report_sha256"] == f.sha256(args.pretrain_dir / "pretrain_run_report.json")
            and ridge["feature_scaler_fitted_on_source_only"] and ridge["feature_dimension"] == enc.FEATURE_WIDTH, "Invalid pretraining, transfer or Ridge origin")
    model_path = args.ridge_dir / "ridge_models.json"
    state = b.read_json(args.ridge_dir / "ridge_model_state.json")
    payload = b.read_json(model_path)
    require(state["config_sha256"] == payload["config_sha256"] == ridge["config_sha256"]
            and state["file_sha256"] == ridge["model_sha256"] == f.sha256(model_path)
            and payload["budgets"] == ridge["source_budget_by_task_field"], "Source Ridge coefficients or budgets changed")
    enc.SourceRidge(payload["models"])
    return pretrain, previous, ridge, payload["models"]


def export_encoder(out, pretrain, args, digest):
    jobs = [job for job in pretrain["jobs"] if job["architecture"] == "hierarchical"]
    require(len(jobs) == 1, "Exactly one completed hierarchical shared encoder required")
    info = jobs[0]
    rt.check_files(args.pretrain_dir, {info["encoder_file"]: info["encoder_sha256"]})
    base = torch.load(r.inside(args.pretrain_dir, info["encoder_file"]), map_location="cpu", weights_only=True)
    require(base["encoder_digest"] == info["encoder_digest"] and base["architecture"] == "hierarchical", "Original encoder identity differs")
    payload = enc.export_payload(base)
    folder = out / "shared_encoder"
    folder.mkdir(exist_ok=True)
    path, anchor = folder / "encoder.pt", folder / "state.json"
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["config_sha256"] == digest, "Encoder export context changed")
        rt.check_files(folder, {"encoder.pt": state["encoder_sha256"]})
        saved = torch.load(path, map_location="cpu", weights_only=True)
        enc.load_encoder_payload(saved)
        require(saved["encoder_digest"] == payload["encoder_digest"], "Exported common state differs")
    else:
        require(not list(out.glob("statistics_*_*/state.json")), "Encoder anchor missing after task checkpoints")
        control.p.atomic_torch(path, payload)
        f.atomic_json(anchor, dict(config_sha256=digest, encoder_sha256=f.sha256(path)))
    return dict(encoder_file=path.relative_to(out).as_posix(), encoder_sha256=f.sha256(path), encoder_digest=payload["encoder_digest"]), payload


def compare(out, jobs, args):
    metrics, summary = r.read_csv(out / "transfer_per_vehicle.csv"), r.read_csv(out / "transfer_summary.csv")
    select = lambda rows, arm: [dict(row, architecture="paired_hybrid") for row in rows if row["architecture"] == arm and row["stage"] == "final"]
    fields, cars, paired = control.paired_tables(select(metrics, "statistics_neural"), select(metrics, "statistics_only"),
                                               select(summary, "statistics_neural"), select(summary, "statistics_only"))
    for name, rows in (("neural_increment_fields.csv", fields), ("neural_increment_vehicles.csv", cars), ("neural_increment_summary.csv", paired)):
        train.atomic_csv(out / name, rows)
    # This check includes the original Ridge fitting budget, not just head SGD.
    ridge_coverage = r.read_csv(args.ridge_dir / "ridge_coverage.csv")
    for arm in enc.ARMS:
        covered = [row for row in r.read_csv(out / "transfer_coverage.csv") if row["architecture"] == arm and row["stage"] == "zero" and row["task"] == "A"]
        control.same_coverage(covered, [row for row in ridge_coverage if row["task"] == "A"], ("task", "scope", "field", "vehicle_id"))
    strong = {(row["task"], row["scope"], row["field"]): row for row in r.read_csv(args.ridge_dir / "ridge_summary.csv") if row["task"] == "A" and row["method"] == "ridge"}
    for row in summary:
        if row["task"] == "A" and row["stage"] == "zero" and row["method"] == "neural":
            old = strong[(row["task"], row["scope"], row["field"])]
            for key in ("mae_vehicle_macro", "normalized_mae_vehicle_macro"):
                require((row[key] == "") == (old[key] == "") and (row[key] == "" or
                        math.isclose(float(row[key]), float(old[key]), rel_tol=1e-8, abs_tol=1e-9)), "Zero-stage aggregate does not reproduce Ridge")
    baselines = []
    for folder, name in ((out, "hybrid"), (args.transfer_dir, "original_frozen")):
        for row in r.read_csv(folder / "transfer_summary.csv"):
            if row["stage"] == "final" and (folder == out or row["architecture"] == "hierarchical"):
                baselines.append(dict(row, origin=name))
    baselines.extend(dict(row, origin="source_fitted_ridge", architecture="ridge", stage="final") for row in r.read_csv(args.ridge_dir / "ridge_summary.csv") if row["method"] == "ridge")
    train.atomic_csv(out / "all_task_results.csv", baselines)
    references = {}
    for row in baselines:
        method = {"A": "ridge", "B": "history_mean", "C": "history_relative_bias"}[row["task"]]
        if row["method"] != method:
            continue
        for metric in (("ndcg", "recall") if row["task"] == "C" else ("normalized_mae",)):
            key = (row["task"], row["scope"], row["field"], metric)
            value = None if row[metric + "_vehicle_macro"] == "" else float(row[metric + "_vehicle_macro"])
            if key in references:
                require(references[key] == (method, value), "Strong reference scores differ")
            references[key] = (method, value)
    gaps = []
    for row in summary:
        if row["method"] != "neural" or row["scope"] != "shared_statistical":
            continue
        for metric in (("ndcg", "recall") if row["task"] == "C" else ("normalized_mae",)):
            method, reference = references[(row["task"], row["scope"], row["field"], metric)]
            score = None if row[metric + "_vehicle_macro"] == "" else float(row[metric + "_vehicle_macro"])
            difference = None if score is None or reference is None else score - reference
            gaps.append(dict(architecture=row["architecture"], task=row["task"], stage=row["stage"], scope=row["scope"],
                field=row["field"], metric=metric, score=score, strong_method=method, strong_reference=reference,
                score_minus_reference=difference, candidate_benefit=None if difference is None else (-difference if row["task"] != "C" else difference)))
    train.atomic_csv(out / "strong_reference_comparison.csv", gaps)
    for job in jobs:
        current = r.read_csv(out / (job["architecture"] + "_" + job["task"]) / "training_log.csv")
        old = r.read_csv(args.transfer_dir / ("hierarchical_" + job["task"]) / "training_log.csv")
        require(len(current) == len(old), "Head budget length differs")
        for actual, expected in zip(current, old):
            control.check_budget(actual, expected)
    return paired


def format_report(report, summary, pairs):
    lines = ["RIDGE_SHARED", "config_sha256=" + report["config_sha256"],
             "development; shared uncompressed statistics + one frozen hierarchical encoder; source A Ridge prior",
             "RESULT arm task stage metric value"]
    for row in summary:
        if row["method"] == "neural" and row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            for metric in (("ndcg", "recall") if row["task"] == "C" else ("normalized_mae",)):
                lines.append("RESULT " + " ".join(str(x) for x in (row["architecture"], row["task"], row["stage"], metric, row[metric + "_vehicle_macro"])))
    lines.append("NEURAL_INCREMENT task metric vehicles hybrid statistics_only hybrid_minus_statistics hybrid_better statistics_better tied")
    for row in pairs:
        if row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            lines.append("NEURAL_INCREMENT " + " ".join(str(row[k]) for k in ("task", "metric", "vehicles_scored", "P_macro", "R_macro", "P_minus_R", "P_better", "R_better", "tied")))
    lines += ["initial_A_reproduces_original_Ridge=True", "final_performance_not_guaranteed=True",
              "neural_and_statistics_state_is_not_pure_D64=True", "same_encoder_SHA_for_all_ABC_heads=True", "END_RIDGE_SHARED"]
    return "\n".join(lines) + "\n"


def parser():
    result = transfer.parser()
    result.description = __doc__
    result.add_argument("--transfer-dir", type=Path, required=True)
    result.add_argument("--ridge-dir", type=Path, required=True)
    return result


def run(args):
    for key in ("pretrain_dir", "transfer_dir", "ridge_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    for path in (args.pretrain_dir, args.transfer_dir, args.ridge_dir, Path(__file__).resolve().parent):
        require(args.output_dir != path and path not in args.output_dir.parents and args.output_dir not in path.parents, "Output overlaps immutable input")
    print("Checking authenticated Ridge, shared encoder and source budgets...", flush=True)
    ctx = rt.preflight(args, require_abc=True)
    pretrain, previous, ridge, models = check_inputs(ctx, args)
    require(ctx.train_settings["width"] == 64, "This integration experiment requires the original D64 backbone")
    modules = (sys.modules[__name__], enc, le, control, transfer, st, rt, f, b, n, control.p, d, control.m, train, r, br)
    config = rt.make_config(ctx, args, VERSION, modules, dict(
        pretrain_dir=str(args.pretrain_dir), transfer_dir=str(args.transfer_dir), ridge_dir=str(args.ridge_dir),
        pretrain_report_sha256=f.sha256(args.pretrain_dir / "pretrain_run_report.json"),
        transfer_report_sha256=f.sha256(args.transfer_dir / "transfer_run_report.json"),
        ridge_report_sha256=f.sha256(args.ridge_dir / "ridge_run_report.json"), ridge_models_sha256=ridge["model_sha256"],
        architectures=list(enc.ARMS), tasks=list(transfer.TASKS), neural_backbone="hierarchical",
        encoder_frozen=True, structured_statistic_width_per_channel=enc.FEATURE_WIDTH, state_is_pure_D64=False,
        statistics_arithmetic="float64;trainable_corrections_and_neural_state_float32",
        source_Ridge_fit_budget=ridge["source_budget_by_task_field"], Ridge_refitted=False,
        statistical_normalization="source_A_Ridge_field_mean_and_scale;no_extra_fit",
        training_roles=["source"], evaluation_roles=["validation"], confirmatory_result=False))
    for key in control.RUNTIME:
        require(config[key] == previous["config"][key], "Original/new head runtime or budget differs: " + key)
    for key in ("width", "layers", "heads", "seed"):
        require(pretrain["config"]["settings"][key] == config["settings"][key], "Shared backbone settings differ")
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            report = rt.read_completed(out, PREFIX, digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return report
            f.atomic_json(out / (PREFIX + "_status.json"), dict(status="training_source_hybrid_heads", completion_expected=False))
            encoder_info, payload = export_encoder(out, pretrain, args, digest)
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            coverage, metrics = r.read_csv(ctx.supervised_dir / "validation_coverage.csv"), r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
            jobs, costs = [], []
            try:
                for arm in enc.ARMS:
                    api = transfer_api(models, arm)
                    for task in transfer.TASKS:
                        dataset.bind(task, r.read_csv(args.transfer_dir / ("hierarchical_" + task) / "training_log.csv"), config["settings"])
                        choose = lambda row: row["architecture"] == "hierarchical" and row["task"] == task and row["checkpoint_selection"] == "fixed_final"
                        refs = ([row for row in coverage if choose(row)], [row for row in metrics if choose(row)])
                        info = dict(encoder_info, architecture=arm)
                        job = api.train_job(arm, task, dataset, out, digest, ctx, config["settings"], info, payload, connection, refs)
                        job.update(initialization="immutable_source_Ridge_A_or_history_mean_B_and_zero_trainable_corrections",
                                   readout_variant=arm, same_statistics_both_arms=True)
                        folder = out / (arm + "_" + task)
                        f.atomic_json(folder / "job_report.json", job)
                        state = b.read_json(folder / "state.json")
                        state["job_report_sha256"] = f.sha256(folder / "job_report.json")
                        f.atomic_json(folder / "state.json", state)
                        jobs.append(job)
                        model = make_readout(enc.load_encoder_payload(payload), task, models, arm)
                        costs.append(dict(architecture=arm, task=task,
                            frozen_neural_parameters=sum(p.numel() for p in model.encoder.parameters()),
                            trainable_head_parameters=sum(p.numel() for p in model.head.parameters()),
                            immutable_readout_buffer_elements=sum(p.numel() for p in model.head.buffers()),
                            neural_forward_used=arm == "statistics_neural", statistic_features_per_entity=enc.FEATURE_WIDTH * n.CHANNELS))
            finally:
                connection.close()
            summary = api.aggregate(out, jobs, ctx)
            pairs = compare(out, jobs, args)
            train.atomic_csv(out / "parameter_counts.csv", costs)
            report = dict(status=STATUS, version=VERSION, config=config, config_sha256=digest, jobs=jobs,
                shared_encoder=encoder_info, same_encoder_SHA_for_ABC=True, source_scaler_refitted=False,
                source_Ridge_refitted=False, source_Ridge_prior_budget=ridge["source_budget_by_task_field"],
                matched_original_head_source_sequence_and_supervision=True, encoder_frozen=True,
                initial_A_reproduces_original_Ridge=True, primary_result="fixed_final;zero_retained_as_Ridge_control",
                state_is_pure_D64=False, parameter_or_FLOP_matched_arms=False, parameter_counts=costs,
                training_roles=["source"], evaluation_roles=["validation"], target_used=False,
                confirmatory_result=False, mechanism_established=False, original_results_modified=False,
                full_campaign_resource_measurement_complete=False,
                train_seconds_committed_excluding_validation=sum(job["train_seconds_excluding_validation"] for job in jobs),
                resource_note="Prior Ridge/pretraining costs excluded; interrupted uncommitted time not recoverable; no total GPU-days claim")
            (out / "summary_report.txt").write_text(format_report(report, summary, pairs), encoding="utf-8")
            rt.write_completed(out, PREFIX, report)
            print(format_report(report, summary, pairs), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        parser_.exit(1, f"Ridge integration stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
