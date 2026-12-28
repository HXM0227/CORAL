#!/usr/bin/env python3
"""Train tasks."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
import time
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n
import training_checks as p
import training_data as d
import task_metrics as m

VERSION = "CORAL-SUPERVISED-supervised-development"


def atomic_csv(path, rows):
    if not rows: raise ValueError("empty results table")
    temporary = path.with_name(path.name+".tmp")
    serial = [{k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v for k,v in row.items()} for row in rows]
    fields = list(dict.fromkeys(key for row in serial for key in row))
    f.write_csv(temporary, serial, fields); os.replace(temporary, path)


def learning_rate(update, steps, maximum, warmup_fraction):
    warmup = max(1, math.ceil(steps*warmup_fraction)) if warmup_fraction else 0
    if warmup and update <= warmup: return maximum*update/warmup
    progress = (update-warmup)/max(1, steps-warmup)
    return maximum*.5*(1+math.cos(math.pi*min(1., progress)))


def effective_tokens(inputs):
    x = inputs["x"]
    originals = x.reshape(*x.shape[:-1], n.CHANNELS, n.FLAGS)[..., 2].bool().any(dim=-1)
    originals |= inputs["category_flags"][..., 1].bool().any(dim=-1)[:, :, None] & (inputs["entity_type"] == n.VEHICLE)[:, None]
    originals = torch.nn.functional.pad(originals, (0, 0, (-originals.shape[1]) % n.PATCH_POINTS, 0))
    return int(originals.reshape(len(x), -1, n.PATCH_POINTS, originals.shape[2]).any(dim=2).sum())


def evaluate(model, task, step, weight_sha, config_sha, folder, connection, archives, scaler, settings, roles, qualified, registered, args, device):
    out = folder / "validation" / f"step_{step:06d}"; out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash({"training_config": config_sha, "weights": weight_sha, "task": task, "step": step})
    started, all_coverage, all_metrics = time.perf_counter(), [], []
    model.eval()
    validators = sorted(vehicle for vehicle, role in roles.items() if role == "validation")
    with torch.no_grad():
        for number, vehicle in enumerate(validators, 1):
            slug = hashlib.sha256(vehicle.encode()).hexdigest()
            record_path, state_path = out / (slug+".json"), out / (slug+".state.json")
            if state_path.exists():
                state = b.read_json(state_path)
                if state["token"] != token or state["record_sha256"] != f.sha256(record_path): raise ValueError("vehicle validation checkpoint changed")
                result = b.read_json(record_path)
                if result["vehicle_id"] != vehicle: raise ValueError("validation vehicle identity changed")

                for episode in result["archives"]: archives.verify(episode)
            else:
                counters, rejection, files_seen, examples = defaultdict(b.new_counter), Counter(), {}, []
                fields = d.task_fields(vehicle, task, qualified)
                def consume(batch):
                    inputs, _ = n.collate_examples([item[0] for item in batch])
                    outputs = model(n.to_device(inputs, device))
                    if any(not torch.isfinite(value).all() for value in outputs.values()): raise ValueError("nonfinite validation predictions cannot be discarded")
                    key = {"A": "a", "B": "b", "C": "c"}[task]
                    prediction = outputs[key].float().cpu().numpy()
                    for i, (example, ep, row, baseline, ranking) in enumerate(batch):
                        size = example["inputs"]["x"].shape[1]
                        predicted = prediction[i, :, :size] if task == "A" else prediction[i, :size]
                        if task == "C": m.add_ranking(counters, example, predicted, baseline, ranking, int(row["time_block"]))
                        else: m.add_regression(counters, example, predicted, baseline, fields, scaler, int(row["time_block"]))
                if fields:
                    for row, episode in d.window_rows(connection, vehicle):
                        if not d.candidate(row, task): continue
                        ep, local = archives.bounded(row, episode)
                        example = n.make_example(ep, local, scaler, settings, d.TASK_PHASE[task], qualified.get(vehicle, {}))
                        if not d.real_count(example): rejection[example["audit"]["C_status"] if task == "C" else "no_real_target"] += 1
                        baseline = m.statistical_predictions(ep, local, scaler, task, example)
                        ranking = f.ranking_target(ep, int(local["input_end_ns"]), 300, scaler["fields"]["cell"]["resolution"],
                            settings["future_tolerance_seconds"], settings["min_future_fraction"], settings["min_cell_fraction"]) if task == "C" and d.real_count(example) else None
                        files_seen[episode["file"]] = episode
                        examples.append((example, ep, local, baseline, ranking))
                        if len(examples) == args.batch_size: consume(examples); examples = []
                    if examples: consume(examples)
                coverage, metrics = m.finalize(counters, vehicle, task, registered, scaler)
                result = {"vehicle_id": vehicle, "task": task, "role": "validation", "task_rejections": dict(rejection),
                          "coverage": coverage, "metrics": metrics, "archives": list(files_seen.values())}
                f.atomic_json(record_path, result)
                f.atomic_json(state_path, {"token": token, "record_sha256": f.sha256(record_path)})
            all_coverage.extend(result["coverage"]); all_metrics.extend(result["metrics"])
            print(f"{folder.name} validation{step} {number}/{len(validators)} {vehicle}", flush=True)
    summary = m.summarize(all_metrics); score = m.selection_score(summary, task)
    atomic_csv(out / "validation_per_vehicle.csv", all_metrics)
    atomic_csv(out / "validation_coverage.csv", all_coverage)
    atomic_csv(out / "validation_summary.csv", summary)
    report = {"status": "complete_validation", "task": task, "step": step, "token": token, "checkpoint_sha256": weight_sha,
              "selection_score": score, "selection_metric": "vehicle_macro_NDCG" if task == "C" else "variable_type_then_vehicle_macro_normalized_MAE",
              "selection_scope": "all_real", "validation_vehicles_registered": len(validators), "summary": summary,
              "elapsed_this_invocation_seconds": time.perf_counter()-started,
              "coverage": "all_original_task_field_qualified_validation_independent_windows", "target_used": False,
              "files": {name: f.sha256(out / name) for name in ("validation_per_vehicle.csv", "validation_coverage.csv", "validation_summary.csv")}}
    f.atomic_json(out / "validation_report.json", report)
    model.train()
    return report


def train_job(architecture, task, dataset, out, config_sha, connection, archives, scaler, settings, roles, qualified, registered, args, device):
    folder = out / f"{architecture}_{task}"; folder.mkdir(exist_ok=True)
    report_path, status_path = folder / "job_report.json", folder / "state.json"
    torch.manual_seed(args.seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)
    model = n.CoralModel(architecture, args.width, args.layers, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    amp = args.precision == "fp16"; grad_scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256.)
    logs, completed, evaluations, elapsed_previous = [], 0, {}, 0.
    allocated_previous, reserved_previous, best_step, best_score = 0, 0, None, None
    if status_path.exists():
        state = b.read_json(status_path)
        if state["config_sha256"] != config_sha or f.sha256(folder / state["checkpoint_file"]) != state["checkpoint_sha256"]:
            raise ValueError("training checkpoint version or digest changed")
        saved = torch.load(folder / state["checkpoint_file"], map_location=device, weights_only=True)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); grad_scaler.load_state_dict(saved["grad_scaler"])
        torch.set_rng_state(saved["rng_cpu"].cpu())
        if device.type == "cuda": torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        completed, logs, elapsed_previous = saved["completed_steps"], saved["logs"], saved["train_seconds"]
        allocated_previous, reserved_previous = saved["peak_allocated"], saved["peak_reserved"]
        evaluations = state.get("evaluations", {}); best_step, best_score = state.get("best_step"), state.get("best_score")
        for value in evaluations.values():
            path = folder / value["report_file"]
            if f.sha256(path) != value["sha256"]: raise ValueError("validation report digest changed")
            report = b.read_json(path)
            for name, sha in report["files"].items():
                if f.sha256(path.parent / name) != sha: raise ValueError("validation table digest changed")
            checkpoint_file = folder / f"checkpoint_{report['step']:06d}.pt"
            if f.sha256(checkpoint_file) != value["checkpoint_sha256"]: raise ValueError("validation weights changed")
        if completed == args.steps and state.get("job_report_sha256") and report_path.exists():
            if f.sha256(report_path) != state["job_report_sha256"]: raise ValueError("completed task report changed")
            report = b.read_json(report_path)
            if f.sha256(folder / "neural_checks.json") != report["neural_checks_sha256"] or f.sha256(folder / "training_log.csv") != report["training_log_sha256"]:
                raise ValueError("completed task audit or training log changed")
            print(f"Reusing completed task {folder.name}", flush=True)
            return report
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    clock_start, training_seconds = time.perf_counter(), elapsed_previous

    def peaks():
        return (max(allocated_previous, int(torch.cuda.max_memory_allocated(device))), max(reserved_previous, int(torch.cuda.max_memory_reserved(device)))) if device.type == "cuda" else (0, 0)

    def commit(step):
        allocated, reserved = peaks()
        name = f"checkpoint_{step:06d}.pt"
        p.atomic_torch(folder / name, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "grad_scaler": grad_scaler.state_dict(),
            "completed_steps": step, "logs": logs, "train_seconds": training_seconds,
            "peak_allocated": allocated, "peak_reserved": reserved,
            "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        state = {"config_sha256": config_sha, "completed_steps": step, "checkpoint_file": name, "checkpoint_sha256": f.sha256(folder / name),
                 "evaluations": evaluations, "best_step": best_step, "best_score": best_score}
        f.atomic_json(status_path, state)
        atomic_csv(folder / "training_log.csv", logs)

        keep = {name} | {f"checkpoint_{int(value):06d}.pt" for value in evaluations}
        for path in folder.glob("checkpoint_*.pt"):
            if path.name not in keep: path.unlink()
        return state

    def validate_current(step, state):
        nonlocal best_step, best_score, evaluations
        key = str(step)
        if key not in evaluations:
            report = evaluate(model, task, step, state["checkpoint_sha256"], config_sha, folder, connection, archives, scaler, settings, roles, qualified, registered, args, device)
            path = folder / "validation" / f"step_{step:06d}" / "validation_report.json"
            evaluations[key] = {"report_file": path.relative_to(folder).as_posix(), "sha256": f.sha256(path), "checkpoint_sha256": state["checkpoint_sha256"], "score": report["selection_score"]}
            better = best_score is None or (report["selection_score"] > best_score if task == "C" else report["selection_score"] < best_score)
            if better: best_step, best_score = step, report["selection_score"]
            state.update(evaluations=evaluations, best_step=best_step, best_score=best_score)
            f.atomic_json(status_path, state)

    if completed and (completed % args.validate_every == 0 or completed == args.steps): validate_current(completed, b.read_json(status_path))
    for step in range(completed, args.steps):
        lr = learning_rate(step+1, args.steps, args.learning_rate, args.warmup_fraction)
        for group in optimizer.param_groups: group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value, count, tokens, load_seconds, forward_seconds = 0., 0, 0, 0., 0.
        field_budget, vehicle_budget = Counter(), Counter()
        start = time.perf_counter()
        for micro in range(args.accumulation):
            begin = time.perf_counter()
            examples = dataset.sample(task, step*args.accumulation+micro, args.batch_size)
            for example in examples:
                vehicle_budget[example["audit"]["vehicle_id"]] += 1
                if task == "C": field_budget["low_voltage_ranking"] += int(example["targets"]["c_mask"].sum())
                else:
                    key = "a" if task == "A" else "b"; mask = example["targets"][key+"_mask"]
                    ids = example["targets"]["field_index"]
                    if task == "A": ids = ids[None].expand(mask.shape[0], -1, -1)
                    for field_id in torch.unique(ids[mask]): field_budget[n.FIELDS[int(field_id)]] += int((mask & (ids == field_id)).sum())
            inputs, target = n.collate_examples(examples); tokens += effective_tokens(inputs)
            inputs, target = n.to_device(inputs, device), n.to_device(target, device)
            if device.type == "cuda": torch.cuda.synchronize(device)
            load_seconds += time.perf_counter()-begin; begin = time.perf_counter()
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                outputs = model(inputs); loss, targets = n.supervised_loss(outputs, target)
            if loss is None or not torch.isfinite(loss): raise ValueError("missing or nonfinite training loss")
            grad_scaler.scale(loss/args.accumulation).backward()
            loss_value += float(loss.detach())/args.accumulation; count += targets
            if device.type == "cuda": torch.cuda.synchronize(device)
            forward_seconds += time.perf_counter()-begin
        grad_scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip, error_if_nonfinite=True)
        previous_scale = grad_scaler.get_scale(); grad_scaler.step(optimizer); grad_scaler.update()
        if grad_scaler.get_scale() < previous_scale: raise ValueError("mixed precision update skipped")
        if device.type == "cuda": torch.cuda.synchronize(device)
        if any(not torch.isfinite(value).all() for value in model.parameters()): raise ValueError("nonfinite parameters after update")
        training_seconds += time.perf_counter()-start
        logs.append({"step": step+1, "task": task, "loss": loss_value, "learning_rate": lr, "real_supervision_elements": count,
                     "supervision_by_field": dict(field_budget), "source_window_presentations_by_vehicle": dict(vehicle_budget),
                     "effective_entity_patch_tokens": tokens, "gradient_norm_before_clip": float(norm), "load_seconds": load_seconds, "forward_backward_seconds": forward_seconds})
        if (step+1) % args.log_every == 0 or step == 0 or step+1 == args.steps:
            print(f"{folder.name} {step+1}/{args.steps} loss={loss_value:.6f} lr={lr:.8f} labels={count}", flush=True)
        validation_due = (step+1) % args.validate_every == 0 or step+1 == args.steps
        if (step+1) % args.checkpoint_every == 0 or validation_due:
            state = commit(step+1)
            if validation_due: validate_current(step+1, state)
    state = b.read_json(status_path)

    sample_index = next(iter(next(iter(dataset.pools[task].values()))))
    record = dataset.records[sample_index]; ep = f.open_episode(out / record["cache_file"])
    neural_checks = n.check_neural_window(ep, record["window"], scaler, settings, model, device)
    f.atomic_json(folder / "neural_checks.json", {"status": "passed", "source_window_id": record["window"]["window_id"], "checks": neural_checks})
    allocated, reserved = peaks()
    report = {"status": "complete_supervised_development", "architecture": architecture, "task": task, "completed_optimizer_updates": args.steps,
              "parameter_count": sum(value.numel() for value in model.parameters()), "source_vehicles_used": len(dataset.pools[task]),
              "unique_training_windows": sum(len(rows) for rows in dataset.pools[task].values()), "initialization": "fresh_random_not_probe_or_pretraining",
              "train_seconds_excluding_validation": training_seconds, "wall_seconds_this_invocation_including_validation": time.perf_counter()-clock_start,
              "real_supervision_elements_used_including_repeats": sum(row["real_supervision_elements"] for row in logs),
              "effective_entity_patch_tokens_including_repeats": sum(row["effective_entity_patch_tokens"] for row in logs),
              "peak_cuda_allocated_bytes": allocated, "peak_cuda_reserved_bytes": reserved,
              "final_checkpoint": state["checkpoint_file"], "final_checkpoint_sha256": state["checkpoint_sha256"],
              "best_validation_step": best_step, "best_validation_score": best_score, "best_checkpoint": f"checkpoint_{best_step:06d}.pt",
              "best_checkpoint_sha256": evaluations[str(best_step)]["checkpoint_sha256"], "evaluations": evaluations,
              "primary_result": "fixed_final_update_checkpoint", "validation_best_is_secondary": True,
              "pretraining_performed": False, "frozen_shared_encoder_transfer_performed": False, "target_used": False,
              "neural_checks_sha256": f.sha256(folder / "neural_checks.json"), "training_log_sha256": f.sha256(folder / "training_log.csv")}
    f.atomic_json(report_path, report)
    state["job_report_sha256"] = f.sha256(report_path); f.atomic_json(status_path, state)
    return report


def run(args):
    counts = (args.steps, args.batch_size, args.accumulation, args.source_windows_per_vehicle, args.width, args.layers, args.heads,
              args.validate_every, args.checkpoint_every, args.cpu_threads, args.archive_cache_mib, args.example_cache_mib, args.log_every)
    if min(counts) <= 0 or not 0 <= args.warmup_fraction < 1 or args.learning_rate <= 0 or args.weight_decay < 0 or args.gradient_clip <= 0:
        raise ValueError("invalid count, optimizer or warmup settings")
    if len(set(args.models)) != len(args.models) or len(set(args.tasks)) != len(args.tasks): raise ValueError("duplicate model or task")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    if args.precision == "fp16" and device.type != "cuda": raise ValueError("FP16 requires CUDA")
    torch.set_num_threads(args.cpu_threads)
    data, base = args.data_dir.expanduser().resolve(), args.baseline_dir.expanduser().resolve()
    run_manifest, scaler, roles, _, index, protocol = p.validate_baseline(data, base, args.scaler_file, args.input_validation_file)
    qualified, registered = d.load_qualifications(base / "task_qualification.csv", roles)
    config = {"version": VERSION, "data_dir": str(data), "baseline_dir": str(base), "index_sha256": index["sha256"],
        "scaler_sha256": f.sha256(args.scaler_file), "input_validation_sha256": f.sha256(args.input_validation_file),
        "qualification_sha256": f.sha256(base / "task_qualification.csv"), "QUALIFICATION_report_sha256": f.sha256(base / "baseline_run_report.json"),
        "code_sha256": {Path(module.__file__).name: f.sha256(Path(module.__file__)) for module in (sys.modules[__name__], d, m, n, p)},
        "torch": str(torch.__version__), "numpy": np.__version__, "pandas": f.pd.__version__, "python": platform.python_version(),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "cuda_runtime": torch.version.cuda, "training_roles": ["source"], "evaluation_roles": ["validation"],
        "settings": {key: value for key, value in vars(args).items() if key not in {"data_dir", "scaler_file", "input_validation_file", "baseline_dir", "output_dir", "resume", "device"}}}
    digest = b.canonical_hash(config)
    out = args.output_dir.expanduser().resolve()
    if out == base or base in out.parents: raise ValueError("training output overlaps baseline directory")
    out = f.safe_output(out, data, allow_existing=args.resume)
    with f.prepare_lock(out):
        path = out / "training_config.json"
        if path.exists():
            if b.read_json(path) != config: raise ValueError("configuration, code or inputs changed, cannot resume")
        else:
            if any(value.name != ".prepare.lock" for value in out.iterdir()): raise ValueError("nonempty directory belongs to another training run")
            f.atomic_json(path, config)
        connection = sqlite3.connect((base / "index.sqlite").as_uri()+"?mode=ro", uri=True)
        try:
            f.atomic_json(out / "training_status.json", {"status": "preparing_source_windows"})
            archives = d.Archives(data, args.archive_cache_mib*2**20)
            manifest = d.prepare_sources(connection, out, archives, scaler["split"]["source"], qualified, scaler, run_manifest["settings"], args, digest)
            training_sha = b.canonical_hash({"config_sha256": digest, "source_manifest_sha256": f.sha256(out / "source_manifest.json")})
            dataset = d.SourceData(out, manifest, scaler, run_manifest["settings"], qualified, args.example_cache_mib*2**20)
            if any(not dataset.pools[task] for task in args.tasks): raise ValueError("missing eligible training pool")
            f.atomic_json(out / "training_status.json", {"status": "training_and_validation"})
            reports, aggregate_summary, aggregate_metrics, aggregate_coverage, aggregate_logs = [], [], [], [], []
            for task in args.tasks:
                for architecture in args.models:
                    result = train_job(architecture, task, dataset, out, training_sha, connection, archives, scaler, run_manifest["settings"], roles, qualified, registered, args, device)
                    reports.append(result)
                    folder = out / f"{architecture}_{task}"
                    with (folder / "training_log.csv").open(encoding="utf-8-sig", newline="") as handle:
                        for row in csv.DictReader(handle): aggregate_logs.append(dict(architecture=architecture, **row))
                    for label, step in (("fixed_final", args.steps), ("best_validation_secondary", result["best_validation_step"])):
                        location = folder / "validation" / f"step_{step:06d}"
                        for filename, target in (("validation_summary.csv", aggregate_summary), ("validation_per_vehicle.csv", aggregate_metrics), ("validation_coverage.csv", aggregate_coverage)):
                            with (location / filename).open(encoding="utf-8-sig", newline="") as handle:
                                for row in csv.DictReader(handle): target.append(dict(architecture=architecture, checkpoint_selection=label, optimizer_update=step, **row))
            atomic_csv(out / "validation_summary.csv", aggregate_summary)
            atomic_csv(out / "validation_per_vehicle.csv", aggregate_metrics)
            atomic_csv(out / "validation_coverage.csv", aggregate_coverage)
            atomic_csv(out / "training_log.csv", aggregate_logs)
            report = {"status": "complete_supervised_development", "version": VERSION, "config": config, "config_sha256": digest,
                      "source_manifest_sha256": f.sha256(out / "source_manifest.json"), "split_vehicle_counts": dict(Counter(roles.values())),
                      "jobs": reports, "training_roles": ["source"], "evaluation_roles": ["validation"], "target_used": False,
                      "source_scaler_refitted": False, "all_requested_jobs_complete": len(reports)==len(args.tasks)*len(args.models),
                      "source_cell_resolution": scaler["fields"]["cell"]["resolution"],
                      "unit_status": {key: {"unit_candidate": value["unit_candidate"], "unit_verified": value["unit_verified"]} for key,value in protocol["fields"].items()},
                      "Ridge_baseline_complete": False, "pretraining_complete": False, "confirmatory_result": False,
                      "files": {name: f.sha256(out / name) for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv", "training_log.csv")},
                      "note": "Task-specific supervised training uses the final checkpoint and matched statistical baselines."}
            f.atomic_json(out / "run_report.json", report); f.atomic_json(out / "training_status.json", {"status": "complete_supervised_development"})
            if (out / "training_failure.json").exists(): (out / "training_failure.json").unlink()
            print(f"Training and validation complete. {out / 'run_report.json'}", flush=True)
            return report
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            failure = {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}", "committed_checkpoints_preserved": True}
            f.atomic_json(out / "training_failure.json", failure); f.atomic_json(out / "training_status.json", failure); f.atomic_json(out / "run_report.json", failure)
            raise
        finally: connection.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "output-dir"): result.add_argument("--"+name, type=Path, required=True)
    result.add_argument("--models", choices=("flat", "hierarchical"), nargs="+", default=["flat", "hierarchical"])
    result.add_argument("--tasks", choices=("A", "B", "C"), nargs="+", default=["A", "B", "C"])
    result.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    result.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    for name, value in (("steps",1000), ("batch-size",4), ("accumulation",8), ("source-windows-per-vehicle",64), ("width",64), ("layers",2),
                        ("heads",4), ("seed",17), ("validate-every",250), ("checkpoint-every",25), ("archive-cache-mib",512), ("example-cache-mib",128), ("cpu-threads",4), ("log-every",25)):
        result.add_argument("--"+name, type=int, default=value)
    for name, value in (("learning-rate",.0003), ("weight-decay",.01), ("gradient-clip",1.), ("warmup-fraction",.05)):
        result.add_argument("--"+name, type=float, default=value)
    result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    parser_ = parser(); args_ = parser_.parse_args()
    try: run(args_)
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        parser_.exit(1, f"Training stopped. Checkpoints retained. {type(exc).__name__}: {exc}\n")
