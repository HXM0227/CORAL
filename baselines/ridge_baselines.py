#!/usr/bin/env python3
"""Ridge baselines."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
import os
import platform
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n
import training_checks as p
import training_data as d
import task_metrics as m
import train_tasks as train

VERSION = "CORAL-Ridge-baselines"
TASKS = ("A", "B")
DENOMINATORS = ("candidate_windows", "label_windows", "label_time_blocks", "common_windows",
                "common_time_blocks", "label_elements", "common_elements")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # Translate numeric model IDs only when reading archived evaluation tables.
    if path.name in {"per_vehicle_fields.csv", "denominators_per_vehicle_field.csv", "denominators_per_vehicle.csv", "table3_target.csv"}:
        for row in rows:
            method = row.get("method", "")
            model, sep, suffix = method.partition("_")
            if model.startswith("v") and model[1:].isdigit():
                label = {10:"frozen_encoder", 14:"decay_gating", 16:"coral"}.get(int(model[1:]))
                if label:
                    row["method"] = label + sep + suffix
    return rows


def inside(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents: raise ValueError("registered path outside root")
    return path


def features(inputs, query_index=-1):

    if set(inputs) != n.INPUT_KEYS: raise ValueError("ridge features require allowed inputs only")
    complete = inputs["x"].numpy().reshape(*inputs["x"].shape[:2], n.CHANNELS, n.FLAGS)
    stop = query_index if query_index >= 0 else len(complete)-1
    if stop >= len(complete): raise ValueError("feature index out of range")
    raw = complete[:stop+1]
    exists = inputs["entity_exists"].numpy().astype(bool)
    complete_times = inputs["elapsed_seconds"].numpy().astype(float)/300.
    times = complete_times[:stop+1]-complete_times[stop]
    valid_times = inputs["time_exists"].numpy().astype(bool)
    if not valid_times.all() or not len(times) or not np.isfinite(complete_times).all() or complete_times[-1] != 0 or np.any(complete_times > 0) or np.any(np.diff(complete_times) <= 0):
        raise ValueError("ridge requires a complete cutoff history grid")
    visible = raw[..., 1].astype(bool) & exists[None, :, None]
    observed = visible & (raw[..., 2].astype(bool) | raw[..., 8].astype(bool))
    values = np.where(visible, raw[..., 0], 0).astype(float)
    ages = np.where(visible, raw[..., 4], 0).astype(float)
    if not np.isfinite(values).all() or not np.isfinite(ages).all(): raise ValueError("nonfinite input feature")
    count = observed.sum(axis=0); available = count > 0
    mean = np.divide((values*observed).sum(axis=0), count, out=np.zeros(count.shape), where=available)
    variance = np.divide(((values-mean)**2*observed).sum(axis=0), count, out=np.zeros(count.shape), where=available)
    moment_times = times[:, None, None]-ages
    mt = np.divide((moment_times*observed).sum(axis=0), count, out=np.zeros(count.shape), where=available)
    numerator = ((moment_times-mt)*(values-mean)*observed).sum(axis=0)
    denominator = ((moment_times-mt)**2*observed).sum(axis=0)
    slope = np.divide(numerator, denominator, out=np.zeros(count.shape), where=denominator > 1e-12)
    last_index = np.where(visible, np.arange(len(times))[:, None, None], -1).max(axis=0)
    entity, channel = np.indices(count.shape)
    last = np.where(last_index >= 0, values[np.maximum(last_index, 0), entity, channel], 0)
    age = np.where(last_index >= 0, -times[np.maximum(last_index, 0)]+ages[np.maximum(last_index, 0), entity, channel], 0)
    own = np.stack((mean, last, values[-1], visible[-1]), axis=-1).reshape(len(exists), -1)
    types = inputs["entity_type"].numpy()
    context = []
    for kind in range(5):
        group = (types == kind) & exists
        hist_count = (available & group[:, None]).sum(axis=0)
        current_count = (visible[-1] & group[:, None]).sum(axis=0)
        context.extend((np.divide((mean*available*group[:, None]).sum(axis=0), hist_count,
                                  out=np.zeros(n.CHANNELS), where=hist_count > 0),
                        np.divide((values[-1]*group[:, None]).sum(axis=0), current_count,
                                  out=np.zeros(n.CHANNELS), where=current_count > 0),
                        current_count/max(1, int(group.sum()))))
    codes, flags = inputs["category_codes"].numpy()[stop].copy(), inputs["category_flags"].numpy()[stop]
    codes = np.where(flags[:, 0].astype(bool), codes, 0)
    category = np.concatenate([np.r_[(code == np.arange(1, 5)).astype(float), float(code > 4), flag[0], flag[3] if flag[0] else 0.]
                               for code, flag in zip(codes, flags)])
    common = np.r_[np.concatenate(context), category]
    extra = np.stack((np.sqrt(variance), slope, count/len(times), visible.mean(axis=0), age, available), axis=-1)
    output = np.concatenate((np.broadcast_to(own[:, None], (len(exists), n.CHANNELS, own.shape[-1])), extra,
                             np.broadcast_to(np.eye(5)[types, None], (len(exists), n.CHANNELS, 5)),
                             np.broadcast_to(common, (len(exists), n.CHANNELS, len(common)))), axis=-1)
    if not np.isfinite(output).all(): raise ValueError("nonfinite ridge features")
    return output, mean


def input_fields(inputs):

    types = inputs["entity_type"].numpy(); ids = np.full((len(types), n.CHANNELS), -1, int)
    mapping = {n.CELL: ("cell", "cell_relative"), n.PROBE: ("probe",),
               n.PACK: ("pack_voltage", "pack_current", "soc", "temp_max", "temp_min", "cell_spread"),
               n.MOTOR: tuple(f.MOTOR_FIELDS), n.VEHICLE: ("speed",)}
    for kind, fields in mapping.items():
        for channel, field in enumerate(fields): ids[types == kind, channel] = n.FIELD_ID[field]
    return ids


def source_statistics(records, supervised, scaler, settings, qualified):
    stats, budgets = {}, defaultdict(lambda: {"windows": 0, "elements": 0})
    for record in records:
        ep = f.open_episode(inside(supervised, record["cache_file"]))
        vehicle = record["window"]["vehicle_id"]
        for task in TASKS:
            if task not in record["tasks"]: continue
            example = n.make_example(ep, record["window"], scaler, settings, d.TASK_PHASE[task], qualified.get(vehicle, {}))
            if d.real_count(example) != record["real_targets"][task]: raise ValueError("training target count changed")
            y, mask = (example["targets"][name].numpy() for name in (task.lower(), task.lower()+"_mask"))
            if task == "A":
                artificial = example["inputs"]["x"].numpy().reshape(*example["inputs"]["x"].shape[:2], n.CHANNELS, n.FLAGS)[..., 5].astype(bool)
                if (mask & ~artificial).any(): raise ValueError("target outside permitted recovery mask")
            ids = input_fields(example["inputs"])
            field_rows = defaultdict(list)
            times = np.flatnonzero(mask.any(axis=(1, 2))) if task == "A" else [-1]
            for query in times:
                x, base = features(example["inputs"], int(query)); target, selected_mask = (y[query], mask[query]) if task == "A" else (y, mask)
                for field_id in np.unique(ids[selected_mask]):
                    selected = selected_mask & (ids == field_id)
                    field_rows[int(field_id)].append((x[selected], target[selected].astype(float)-base[selected]))
            for field_id, rows in field_rows.items():
                if field_id < 0: raise ValueError("missing target field")
                field = n.FIELDS[field_id]; key = task+"__"+field
                x = np.concatenate([item[0] for item in rows]); residual = np.concatenate([item[1] for item in rows])
                matrix = np.column_stack((x, np.ones(len(x))))
                if not np.isfinite(residual).all(): raise ValueError("nonfinite training label")
                size = matrix.shape[1]
                if key not in stats: stats[key] = (np.zeros((size, size)), np.zeros(size))
                xx, xy = stats[key]; xx += matrix.T@matrix/len(matrix); xy += matrix.T@residual/len(matrix)
                budgets[key]["windows"] += 1; budgets[key]["elements"] += len(matrix)
    if not stats: raise ValueError("no observed training targets for A or B")
    return stats, dict(budgets)


def atomic_npz(path, arrays):
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("wb") as handle: np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def fit_ridge(xx, xy, alpha):

    mu = xx[:-1, -1]/xx[-1, -1]
    variance = np.maximum(0, np.diag(xx)[:-1]/xx[-1, -1]-mu*mu)
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1.)
    covariance = (xx[:-1, :-1]/xx[-1, -1]-np.outer(mu, mu))/np.outer(scale, scale)
    covariance = (covariance+covariance.T)/2
    intercept = xy[-1]/xx[-1, -1]
    cross = (xy[:-1]/xx[-1, -1]-mu*intercept)/scale
    coef = np.linalg.solve(covariance+alpha*np.eye(len(mu)), cross)
    if not np.isfinite(coef).all(): raise ValueError("nonfinite ridge solution")
    return {"mean": mu.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "intercept": float(intercept)}


def merge_statistics(total, budgets, stats, counts):
    for key, (xx, xy) in stats.items():
        if key not in total: total[key] = (np.zeros_like(xx), np.zeros_like(xy))
        total[key][0][:] += xx/counts[key]["windows"]; total[key][1][:] += xy/counts[key]["windows"]
        budgets[key]["vehicles"] += 1
        for name in ("windows", "elements"): budgets[key][name] += counts[key][name]


def predict(example, task, models):
    inputs = example["inputs"]; ids = input_fields(inputs)

    raw = inputs["x"].numpy().reshape(*inputs["x"].shape[:2], n.CHANNELS, n.FLAGS)
    times = np.flatnonzero(raw[..., 5].any(axis=(1, 2))) if task == "A" else [-1]
    output = np.zeros(raw.shape[:3] if task == "A" else raw.shape[1:3])
    for query in times:
        x, base = features(inputs, int(query)); prediction = base.copy()
        for field_id in np.unique(ids):
            key = task+"__"+n.FIELDS[int(field_id)] if field_id >= 0 else ""
            if key not in models: continue
            state = models[key]; selected = ids == field_id
            prediction[selected] += state["intercept"]+((x[selected]-state["mean"])/state["scale"])@state["coef"]
        if task == "A": output[query] = prediction
        else: output = prediction
    if not np.isfinite(output).all(): raise ValueError("nonfinite ridge predictions cannot be discarded")
    return output


def check_supervised(supervised, data, base, scaler_file, validation_file, roles, archives, index):
    report = b.read_json(supervised / "run_report.json"); config = report["config"]
    if report["status"] != "complete_supervised_development" or not report["all_requested_jobs_complete"] or report["target_used"]:
        raise ValueError("training must finish without test vehicles")
    if report["version"] != train.VERSION or b.canonical_hash(config) != report["config_sha256"] or b.read_json(supervised / "training_config.json") != config:
        raise ValueError("training configuration mismatch")
    if set(config["settings"]["models"])-{"flat", "hierarchical"} or set(config["settings"]["tasks"])-{"A", "B", "C"}:
        raise ValueError("unsupported training architecture or task")
    if set(report["files"]) != {"validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv", "training_log.csv"}:
        raise ValueError("incomplete training table registry")
    expected = {"scaler_sha256": f.sha256(scaler_file), "input_validation_sha256": f.sha256(validation_file),
                "qualification_sha256": f.sha256(base / "task_qualification.csv"), "QUALIFICATION_report_sha256": f.sha256(base / "baseline_run_report.json")}
    if any(config[key] != value for key, value in expected.items()) or config["index_sha256"] != index["sha256"] or Path(config["data_dir"]).resolve() != data or Path(config["baseline_dir"]).resolve() != base:
        raise ValueError("training data, scale or eligibility mismatch")
    if b.read_json(supervised / "training_status.json")["status"] != report["status"]: raise ValueError("inconsistent training state")
    for name, digest in report["files"].items():
        if f.sha256(inside(supervised, name)) != digest: raise ValueError("training summary digest changed")
    for module in (train, d, m, n, p):
        if config["code_sha256"].get(Path(module.__file__).name) != f.sha256(Path(module.__file__)):
            raise ValueError("training interface changed")
    manifest = b.read_json(supervised / "source_manifest.json"); state = b.read_json(supervised / "source_manifest_state.json")
    manifest_sha = f.sha256(supervised / "source_manifest.json")
    if manifest_sha != report["source_manifest_sha256"] or state["manifest_sha256"] != manifest_sha or state["config_sha256"] != report["config_sha256"] or manifest["config_sha256"] != report["config_sha256"]:
        raise ValueError("frozen training manifest changed")
    if set(manifest["source_vehicles"]) != {vehicle for vehicle, role in roles.items() if role == "source"}:
        raise ValueError("training role mismatch")
    combined, vehicles = [], []
    for vehicle in sorted(manifest["source_vehicles"]):
        slug = hashlib.sha256(vehicle.encode()).hexdigest(); folder = supervised / "source_cache" / slug
        item, state = b.read_json(folder / "manifest.json"), b.read_json(folder / "state.json")
        if item["vehicle_id"] != vehicle or state["config_sha256"] != report["config_sha256"] or state["manifest_sha256"] != f.sha256(folder / "manifest.json"):
            raise ValueError("vehicle training checkpoint changed")
        combined.extend(item["records"])
        vehicles.append({key: value for key, value in item.items() if key != "records"})
    if combined != manifest["records"] or vehicles != manifest["vehicles"] or len(combined) != manifest["unique_windows"]: raise ValueError("training manifest differs from vehicle manifests")
    if len({item["window"]["window_id"] for item in combined}) != len(combined): raise ValueError("duplicate training window")
    for record in manifest["records"]:
        if roles.get(record["window"]["vehicle_id"]) != "source" or record["episode"]["vehicle_id"] != record["window"]["vehicle_id"]: raise ValueError("non-training data in training cache")
        if f.sha256(inside(supervised, record["cache_file"])) != record["cache_sha256"]: raise ValueError("training window cache digest changed")
        slug = hashlib.sha256(record["window"]["vehicle_id"].encode()).hexdigest()
        if inside(supervised, record["cache_file"]).parent != supervised / "source_cache" / slug: raise ValueError("wrong vehicle directory for training cache")
        archives.verify(record["episode"])
    jobs = {(job["architecture"], job["task"]): job for job in report["jobs"]}
    requested = {(a, t) for a in config["settings"]["models"] for t in config["settings"]["tasks"]}
    if set(jobs) != requested or not all(any((a, t) in jobs for a in config["settings"]["models"]) for t in TASKS): raise ValueError("missing A or B training results")
    if len(jobs) != len(report["jobs"]): raise ValueError("duplicate task report")
    training_sha = b.canonical_hash({"config_sha256": report["config_sha256"], "source_manifest_sha256": manifest_sha})
    for (architecture, task), job in jobs.items():
        folder = supervised / f"{architecture}_{task}"
        if job != b.read_json(folder / "job_report.json") or f.sha256(inside(supervised, f"{architecture}_{task}/"+job["final_checkpoint"])) != job["final_checkpoint_sha256"]:
            raise ValueError("task report or final weight digest changed")
        if job["completed_optimizer_updates"] != config["settings"]["steps"]: raise ValueError("incomplete optimizer steps")
        state = b.read_json(folder / "state.json")
        if state["config_sha256"] != training_sha or state["job_report_sha256"] != f.sha256(folder / "job_report.json") or state["checkpoint_file"] != job["final_checkpoint"] or state["checkpoint_sha256"] != job["final_checkpoint_sha256"] or state["completed_steps"] != config["settings"]["steps"] or state["evaluations"] != job["evaluations"]:
            raise ValueError("completed task checkpoint changed")
        for name, digest in (("neural_checks.json", job["neural_checks_sha256"]), ("training_log.csv", job["training_log_sha256"])):
            if f.sha256(folder / name) != digest: raise ValueError("training audit or log digest changed")
        for step, evaluation in job["evaluations"].items():
            file = inside(supervised, f"{architecture}_{task}/"+evaluation["report_file"])
            validation = b.read_json(file); checkpoint = folder / f"checkpoint_{int(step):06d}.pt"
            token = b.canonical_hash({"training_config": training_sha, "weights": evaluation["checkpoint_sha256"], "task": task, "step": int(step)})
            if f.sha256(file) != evaluation["sha256"] or f.sha256(checkpoint) != evaluation["checkpoint_sha256"] or validation["token"] != token or validation["status"] != "complete_validation":
                raise ValueError("validation report, token or weight digest changed")
            for name, digest in validation["files"].items():
                if f.sha256(inside(supervised, str(file.parent.relative_to(supervised) / name))) != digest: raise ValueError("validation snapshot digest changed")
    return report, manifest


def finalize(counters, vehicle, task, registered, scaler):

    coverage, metrics = m.finalize(counters, vehicle, task, registered, scaler)
    for row in metrics:
        if row["method"] == "neural": row["method"] = "ridge"
    for row in coverage:
        for key in ("method_windows", "method_elements"):
            row[key]["ridge"] = row[key].pop("neural", 0)
    return coverage, metrics


def compare_reference(coverage, metrics, original_coverage, original_metrics, report):

    keys = lambda row: (row["vehicle_id"], row["task"], row["scope"], row["field"])
    current = {keys(row): row for row in coverage}; values = {(keys(row), row["method"]): row for row in metrics}
    pairwise, reference = [], []
    for architecture in report["config"]["settings"]["models"]:
        selected = [row for row in original_coverage if row["architecture"] == architecture and row["checkpoint_selection"] == "fixed_final" and row["task"] in TASKS]
        if len(selected) != len(current) or {keys(row) for row in selected} != set(current): raise ValueError("ridge and neural validation eligibility differ")
        for old in selected:
            now = current[keys(old)]
            if any(int(old[k]) != int(now[k]) for k in DENOMINATORS) or f.truth(old["common_qualified"]) != now["common_qualified"] or f.truth(old["original_label_qualified"]) != now["original_label_qualified"]:
                raise ValueError("ridge and neural denominators differ")
        for old in original_metrics:
            if old["architecture"] != architecture or old["checkpoint_selection"] != "fixed_final" or old["task"] not in TASKS: continue
            if old["method"] != "neural":
                now = values[(keys(old), old["method"])]
                for k in ("mae", "rmse", "normalized_mae"):
                    if bool(old[k]) != (now[k] is not None) or old[k] and not math.isclose(float(old[k]), now[k], rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError("matched baseline changed")
                continue
            copied = dict(old); copied["reference_source"] = "SUPERVISED_fixed_final_verified_equal_denominator"
            reference.append(copied)
            now = values[(keys(old), "ridge")]
            pairwise.append(dict(architecture=architecture, **{k: now[k] for k in ("vehicle_id", "task", "scope", "field", "common_qualified", "common_windows", "common_elements")},
                                 neural_mae=float(old["mae"]) if old["mae"] else None, ridge_mae=now["mae"],
                                 neural_minus_ridge_mae=float(old["mae"])-now["mae"] if old["mae"] else None))
    return reference, pairwise


def run(args):
    if not math.isfinite(args.alpha) or args.alpha <= 0 or args.archive_cache_mib <= 0: raise ValueError("alpha and cache limits must be positive")
    data, base, supervised = (getattr(args, key).expanduser().resolve() for key in ("data_dir", "baseline_dir", "supervised_dir"))
    run_manifest, scaler, roles, _, index, _ = p.validate_baseline(data, base, args.scaler_file, args.input_validation_file)
    qualified, registered = d.load_qualifications(base / "task_qualification.csv", roles)
    archives = d.Archives(data, args.archive_cache_mib*2**20)
    report, manifest = check_supervised(supervised, data, base, args.scaler_file, args.input_validation_file, roles, archives, index)
    original_coverage, original_metrics = read_csv(supervised / "validation_coverage.csv"), read_csv(supervised / "validation_per_vehicle.csv")
    config = {"version": VERSION, "alpha": args.alpha, "supervised_dir": str(supervised), "data_dir": str(data), "baseline_dir": str(base),
              "SUPERVISED_report_sha256": f.sha256(supervised / "run_report.json"), "source_manifest_sha256": report["source_manifest_sha256"],
              "index_sha256": index["sha256"], "scaler_sha256": f.sha256(args.scaler_file), "input_validation_sha256": f.sha256(args.input_validation_file),
              "code_sha256": {Path(module.__file__).name: f.sha256(Path(module.__file__)) for module in (sys.modules[__name__], f, b, n, p, d, m, train)},
              "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__), "pandas": f.pd.__version__,
              "features": "own_channels_mean_last_current_visibility;target_std_slope_observed_fraction_visible_fraction_age_available;type_channel_history_current_mean_visibility;entity_type;category_one_hot_1_to_4_other_visibility_age",
              "history_mean": "raw_original_observations_only;derived_visible_grid_values;no_observation_zero_source_center",
              "A_prefix": "all_SUPERVISED_a_mask_targets_retained;features_and_history_mean_use_prefix_through_each_artificially_hidden_query_time",
              "objective": "vehicle_mean_of_window_mean_of_real_field_target_squared_residual_plus_alpha_L2;source_standardized_features;unpenalized_intercept",
              "feature_scaler_roles": ["source"], "evaluation_roles": ["validation"], "tasks": list(TASKS), "archive_cache_mib": args.archive_cache_mib}
    digest = b.canonical_hash(config); out = args.output_dir.expanduser().resolve()
    if any(out == root or root in out.parents for root in (base, supervised)): raise ValueError("output overlaps frozen training or baseline directory")
    out = f.safe_output(out, data, allow_existing=args.resume)
    with f.prepare_lock(out):
        path = out / "ridge_config.json"
        if path.exists():
            if b.read_json(path) != config: raise ValueError("configuration, dependency or input changed, cannot resume in this directory")
        else:
            if any(v.name != ".prepare.lock" for v in out.iterdir()): raise ValueError("nonempty directory belongs to another ridge run")
            f.atomic_json(path, config)
        started = time.perf_counter(); connection = sqlite3.connect((base / "index.sqlite").as_uri()+"?mode=ro", uri=True); complete_claim = False
        preserve_report = (out / "ridge_run_report.json").exists()
        try:
            completion_path = out / "completion_state.json"; completed_report = None
            complete_claim = completion_path.exists()
            if not complete_claim:
                for name in ("ridge_status.json", "ridge_run_report.json"):
                    if not (out / name).exists(): continue
                    try: status = b.read_json(out / name)
                    except ValueError:
                        complete_claim = True
                        raise ValueError("unreadable ridge report or state, cannot rebuild")
                    complete_claim |= status.get("status") == "complete_ridge_development" or status.get("completion_expected", False)
                    if complete_claim: break
            if complete_claim and not completion_path.exists(): raise ValueError("completed ridge run missing marker, cannot rebuild")
            if completion_path.exists():
                completion = b.read_json(completion_path)
                if completion["config_sha256"] != digest or completion["report_sha256"] != f.sha256(out / "ridge_run_report.json"):
                    raise ValueError("completed ridge report changed")
                for name, sha in completion["files"].items():
                    if f.sha256(inside(out, name)) != sha: raise ValueError("completed ridge output changed")
                completed_report = b.read_json(out / "ridge_run_report.json")
            sources = defaultdict(list)
            for record in manifest["records"]:
                if any(t in record["tasks"] for t in TASKS): sources[record["window"]["vehicle_id"]].append(record)
            total, budgets = {}, defaultdict(lambda: {"vehicles": 0, "windows": 0, "elements": 0})
            folder = out / "source_statistics"; folder.mkdir(exist_ok=True)
            for vehicle, records in sorted(sources.items()):
                slug = hashlib.sha256(vehicle.encode()).hexdigest(); file, state_file = folder / (slug+".npz"), folder / (slug+".json")
                if completed_report is not None and not state_file.exists(): raise ValueError("completed ridge training statistics checkpoint missing")
                if state_file.exists():
                    state = b.read_json(state_file)
                    if state["config_sha256"] != digest or state["vehicle_id"] != vehicle or state["file_sha256"] != f.sha256(file): raise ValueError("ridge training statistics checkpoint changed")
                    with np.load(file, allow_pickle=False) as saved: stats = {key: (saved[key+"__xx"].copy(), saved[key+"__xy"].copy()) for key in state["budgets"]}
                    counts = state["budgets"]
                else:
                    stats, counts = source_statistics(records, supervised, scaler, run_manifest["settings"], qualified)
                    atomic_npz(file, {key+"__"+suffix: value for key, pair in stats.items() for suffix, value in zip(("xx", "xy"), pair)})
                    f.atomic_json(state_file, {"config_sha256": digest, "vehicle_id": vehicle, "file_sha256": f.sha256(file), "budgets": counts})
                merge_statistics(total, budgets, stats, counts)
                print(f"ridge training statistics {vehicle}", flush=True)
            expected_keys = {task+"__"+field for vehicle, role in roles.items() if role == "source" for task in TASKS for field in d.task_fields(vehicle, task, qualified)}
            if set(total) != expected_keys: raise ValueError("missing eligible ridge model")
            validation_keys = {task+"__"+field for vehicle, role in roles.items() if role == "validation" for task in TASKS for field in d.task_fields(vehicle, task, qualified)}
            if not validation_keys.issubset(total): raise ValueError("no trained ridge model for eligible field")
            model_path, model_state = out / "ridge_models.json", out / "ridge_model_state.json"
            if completed_report is not None and not model_state.exists(): raise ValueError("completed ridge model checkpoint missing")
            if model_state.exists():
                state = b.read_json(model_state)
                if state["config_sha256"] != digest or state["file_sha256"] != f.sha256(model_path): raise ValueError("frozen ridge parameters changed")
                payload = b.read_json(model_path)
                if payload["config_sha256"] != digest or payload["budgets"] != dict(budgets): raise ValueError("ridge parameters differ from training budget")
                models = payload["models"]
            else:
                models = {key: fit_ridge(xx, xy, args.alpha) for key, (xx, xy) in total.items()}
                payload = {"config_sha256": digest, "models": models, "budgets": dict(budgets)}
                if model_path.exists() and b.read_json(model_path) != payload: raise ValueError("uncommitted ridge parameters changed")
                f.atomic_json(model_path, payload); f.atomic_json(model_state, {"config_sha256": digest, "file_sha256": f.sha256(model_path)})
            all_coverage, all_metrics = [], []; folder = out / "validation"; folder.mkdir(exist_ok=True)
            for vehicle in sorted(v for v, role in roles.items() if role == "validation"):
                slug = hashlib.sha256(vehicle.encode()).hexdigest(); file, state_file = folder / (slug+".json"), folder / (slug+".state.json")
                if completed_report is not None and not state_file.exists(): raise ValueError("completed ridge validation checkpoint missing")
                if state_file.exists():
                    state = b.read_json(state_file)
                    if state["config_sha256"] != digest or state["file_sha256"] != f.sha256(file): raise ValueError("ridge validation checkpoint changed")
                    result = b.read_json(file)
                    if result["vehicle_id"] != vehicle: raise ValueError("validation checkpoint vehicle mismatch")
                    for episode in result["archives"]: archives.verify(episode)
                else:
                    counters = {task: defaultdict(b.new_counter) for task in TASKS}; seen = {}
                    for row, episode in d.window_rows(connection, vehicle):
                        tasks = [task for task in TASKS if d.task_fields(vehicle, task, qualified) and d.candidate(row, task)]
                        if not tasks: continue
                        ep, local = archives.bounded(row, episode); seen[episode["file"]] = episode
                        for task in tasks:
                            example = n.make_example(ep, local, scaler, run_manifest["settings"], d.TASK_PHASE[task], qualified.get(vehicle, {}))
                            prediction = predict(example, task, models)
                            baseline = m.statistical_predictions(ep, local, scaler, task, example)
                            m.add_regression(counters[task], example, prediction, baseline, d.task_fields(vehicle, task, qualified), scaler, int(row["time_block"]))
                    coverage, metrics = [], []
                    for task in TASKS:
                        c, v = finalize(counters[task], vehicle, task, registered, scaler); coverage.extend(c); metrics.extend(v)
                    result = {"vehicle_id": vehicle, "coverage": coverage, "metrics": metrics, "archives": list(seen.values())}
                    f.atomic_json(file, result); f.atomic_json(state_file, {"config_sha256": digest, "file_sha256": f.sha256(file)})
                all_coverage.extend(result["coverage"]); all_metrics.extend(result["metrics"])
                print(f"ridge validation {vehicle}", flush=True)
            reference, pairwise = compare_reference(all_coverage, all_metrics, original_coverage, original_metrics, report)
            if completed_report is not None:
                f.atomic_json(out / "ridge_status.json", {"status": completed_report["status"]})
                (out / "ridge_failure.json").unlink(missing_ok=True)
                return completed_report
            summary = m.summarize(all_metrics)
            files = {"ridge_summary.csv": summary, "ridge_per_vehicle.csv": all_metrics, "ridge_coverage.csv": all_coverage,
                     "supervised_neural_reference.csv": reference, "ridge_neural_paired.csv": pairwise}
            for name, rows in files.items(): train.atomic_csv(out / name, rows)
            result = {"status": "complete_ridge_development", "version": VERSION, "config": config, "config_sha256": digest,
                      "training_roles": ["source"], "evaluation_roles": ["validation"], "target_used": False,
                      "source_scaler_refitted": False, "feature_scaler_fitted_on_source_only": True, "Ridge_baseline_complete": True,
                      "C_Ridge_performed": False, "pretraining_complete": False, "confirmatory_result": False,
                      "source_budget_by_task_field": dict(budgets), "registered_validation_vehicles": sum(v == "validation" for v in roles.values()),
                      "feature_dimension": len(next(iter(models.values()))["coef"]), "unit_status": report["unit_status"],
                      "source_cell_resolution": report["source_cell_resolution"],
                      "model_sha256": f.sha256(model_path), "strict_SUPERVISED_fixed_final_denominator_match": True,
                      "SUPERVISED_fixed_final_weight_sha256": {f"{j['architecture']}_{j['task']}": j["final_checkpoint_sha256"] for j in report["jobs"] if j["task"] in TASKS},
                      "files": {name: f.sha256(out / name) for name in files}, "elapsed_this_invocation_seconds": time.perf_counter()-started,
                      "note": "Ridge fits residuals to historical means on unique training windows. Both models use the same validation population."}
            f.atomic_json(out / "ridge_run_report.json", result)
            f.atomic_json(completion_path, {"config_sha256": digest, "report_sha256": f.sha256(out / "ridge_run_report.json"), "files": result["files"]})
            f.atomic_json(out / "ridge_status.json", {"status": result["status"]})
            (out / "ridge_failure.json").unlink(missing_ok=True)
            return result
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt, np.linalg.LinAlgError) as exc:
            failure = {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}", "committed_checkpoints_preserved": True,
                       "completion_expected": complete_claim}
            f.atomic_json(out / "ridge_failure.json", failure)
            if not preserve_report and not (out / "completion_state.json").exists() and not complete_claim: f.atomic_json(out / "ridge_run_report.json", failure)
            f.atomic_json(out / "ridge_status.json", failure); raise
        finally: connection.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "output-dir"):
        result.add_argument("--"+name, type=Path, required=True)
    result.add_argument("--alpha", type=float, default=.001)
    result.add_argument("--archive-cache-mib", type=int, default=512)
    result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    cli = parser()
    try: run(cli.parse_args())
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, np.linalg.LinAlgError) as exc:
        cli.exit(1, f"Ridge stopped. Checkpoints retained. {type(exc).__name__}: {exc}\n")
