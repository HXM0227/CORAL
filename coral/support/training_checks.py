#!/usr/bin/env python3
"""Training checks."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n

VERSION = "CORAL-neural-resource-probe"


def validate_baseline(data, baseline_dir, scaler_file, validation_file):
    run, scaler, inventory, protocol, roles = b.check_inputs(data, scaler_file, validation_file)
    report = b.read_json(baseline_dir / "baseline_run_report.json")
    status = b.read_json(baseline_dir / "baseline_status.json")
    if status["status"] != "complete" or report["status"] != "complete" or report["version"] != b.VERSION:
        raise ValueError("incomplete baseline directory")
    config = report["config"]
    if b.canonical_hash(config) != report["config_sha256"] or b.read_json(baseline_dir / "baseline_config.json") != config:
        raise ValueError("baseline configuration mismatch")
    expected = {"run_manifest_sha256": f.sha256(data / "run_manifest.json"),
                "scaler_sha256": f.sha256(scaler_file), "validation_sha256": f.sha256(validation_file),
                "script_sha256": f.sha256(Path(b.__file__))}
    if any(config[key] != value for key, value in expected.items()): raise ValueError("baseline data, scale or code mismatch")
    if not (baseline_dir / "index_state.json").is_file() or not (baseline_dir / "index.sqlite").is_file():
        raise ValueError("missing completed baseline index")
    print("Checking baseline index and manifest...", flush=True)
    index = b.build_index(data, baseline_dir, inventory, roles, run)
    qualified = defaultdict(lambda: defaultdict(set))
    with (baseline_dir / "task_qualification.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["vehicle_id"] not in roles or roles[row["vehicle_id"]] != row["role"]:
                raise ValueError("vehicle role mismatch in eligibility table")
            ok = int(row["label_windows"]) >= b.MIN_WINDOWS and int(row["label_time_blocks"]) >= b.MIN_BLOCKS
            if f.truth(row["label_qualified"]) != ok: raise ValueError("eligibility and label coverage differ")
            if row["role"] == "source" and ok:
                qualified[row["vehicle_id"]][(row["task"], row["track"])].add(row["field"])
    return run, scaler, roles, dict(qualified), index, protocol


def select_source_windows(connection, sources, vehicle_budget, per_vehicle, seed):

    placeholders = ",".join("?" for _ in sources)
    query = f"""SELECT w.vehicle,MAX(CAST(json_extract(e.row_json,'$.cell_count') AS INTEGER)),
                 MAX(CAST(json_extract(e.row_json,'$.probe_count') AS INTEGER)),
                 MAX(CAST(json_extract(e.row_json,'$.motor_count') AS INTEGER))
                 FROM windows w JOIN episodes e ON w.episode=e.episode_id
                 WHERE w.vehicle IN ({placeholders}) GROUP BY w.vehicle"""
    profiles = list(connection.execute(query, sorted(sources)))
    if not profiles: raise ValueError("no independent training windows")
    ranking = lambda vehicle: hashlib.sha256(f"{seed}:{vehicle}".encode()).hexdigest()
    mandatory = []
    for column in (1, 2, 3):
        maximum = max(int(p[column] or 0) for p in profiles)
        mandatory.append(min((p[0] for p in profiles if int(p[column] or 0) == maximum), key=ranking))
    no_cell = [p[0] for p in profiles if int(p[1] or 0) == 0]
    if no_cell: mandatory.append(min(no_cell, key=ranking))
    selected = list(dict.fromkeys(mandatory))
    if vehicle_budget < len(selected): raise ValueError("insufficient vehicles for structural coverage")
    selected += [v for v in sorted((p[0] for p in profiles), key=ranking) if v not in selected]
    selected = selected[:vehicle_budget]
    descriptors = []
    for vehicle in selected:
        records = [(json.loads(w), json.loads(e)) for w, e in connection.execute(
            "SELECT w.row_json,e.row_json FROM windows w JOIN episodes e ON w.episode=e.episode_id WHERE w.vehicle=? ORDER BY w.span_start", (vehicle,))]
        candidates = [(w, e) for w, e in records if f.truth(w["A_cell"]) or f.truth(w["A_system"]) or
                       f.truth(w["B_cell"]) or w["B_scalar_fields"] or w["B_motor_fields"] or f.truth(w["C_candidate"])]
        if not candidates: continue
        positions = set(np.linspace(0, len(candidates)-1, min(per_vehicle, len(candidates)), dtype=int).tolist())

        for field in ("cell_count", "probe_count", "motor_count"):
            maximum = max(int(e[field] or 0) for _, e in records)
            choices = [i for i, (_, e) in enumerate(candidates) if int(e[field] or 0) == maximum]
            if choices: positions.add(choices[0])
        for i in sorted(positions):
            window, episode = candidates[i]
            descriptors.append({"window": window, "episode": episode, "stress_added": i not in set(np.linspace(0, len(candidates)-1, min(per_vehicle, len(candidates)), dtype=int).tolist())})
    if not descriptors: raise ValueError("selected vehicles have no candidate windows")
    return descriptors, {"source_profiles": [{"vehicle_id": p[0], "cell_count_max": p[1], "probe_count_max": p[2], "motor_count_max": p[3]} for p in profiles],
        "selected_vehicles": selected, "selection_seed": seed, "requested_windows_per_vehicle": per_vehicle,
        "extra_stress_windows": sum(d["stress_added"] for d in descriptors), "uses_model_scores": False}


def prepare_cache(connection, data, out, sources, args, config_sha):
    manifest_path = out / "probe_selection.json"
    state_path = out / "probe_selection_state.json"
    if manifest_path.exists():
        if not state_path.exists():
            if any((out / kind / "state.json").exists() for kind in ("flat", "hierarchical")):
                raise ValueError("missing selection state after training started")

            manifest_path.unlink()
        else:
            state = b.read_json(state_path)
            if state["config_sha256"] != config_sha or state["manifest_sha256"] != f.sha256(manifest_path):
                raise ValueError("window selection modified, cannot resume")
    if manifest_path.exists():
        manifest = b.read_json(manifest_path)
        if manifest["config_sha256"] != config_sha: raise ValueError("window cache configuration mismatch")
        for record in manifest["windows"]:
            if record["window"]["vehicle_id"] not in sources: raise ValueError("non-training vehicle in cache")
            if f.sha256(out / record["cache_file"]) != record["cache_sha256"]: raise ValueError("window cache modified")
        for filename, digest in manifest["archive_sha256"].items():
            if f.sha256(data / filename) != digest: raise ValueError("training archive changed, cannot resume")
        return manifest
    descriptors, selection = select_source_windows(connection, sources, args.vehicles, args.windows_per_vehicle, args.seed)
    cache = out / "window_cache"
    if cache.exists(): shutil.rmtree(cache)
    cache.mkdir()
    by_file = defaultdict(list)
    for descriptor in descriptors: by_file[descriptor["episode"]["file"]].append(descriptor)
    hashes = {}
    for index, (filename, records) in enumerate(sorted(by_file.items()), 1):
        path = (data / filename).resolve()
        if data not in path.parents: raise ValueError("training archive path outside root")
        digest = f.sha256(path)
        if any(r["episode"]["sha256"] != digest for r in records): raise ValueError("training archive version mismatch")
        hashes[filename] = digest
        print(f"Extracting training window {index}/{len(by_file)}. {filename}", flush=True)
        archive = f.open_episode(path)
        for record in records:
            window, episode = record["window"], record["episode"]
            if episode["vehicle_id"] != window["vehicle_id"]: raise ValueError("vehicle mismatch between episode and window")
            ep = f.slice_episode(archive, SimpleNamespace(**episode))
            bounded, local_window = b.bounded_window_episode(ep, window)
            key = hashlib.sha256(window["window_id"].encode()).hexdigest()
            relative = "window_cache/"+key+".npz"
            np.savez_compressed(out / relative, **bounded)
            record.update(window=local_window, cache_file=relative, cache_sha256=f.sha256(out / relative))
            ep, bounded = None, None
        del archive
    manifest = {"scope": "source_only_resource_probe_fixed_windows", "config_sha256": config_sha,
                "selection": selection, "archive_sha256": hashes, "windows": descriptors}
    f.atomic_json(manifest_path, manifest)
    f.atomic_json(state_path, {"config_sha256": config_sha, "manifest_sha256": f.sha256(manifest_path)})
    return manifest


class ProbeWindows:
    def __init__(self, out, manifest, scaler, settings, qualified, input_mode):
        self.out, self.records, self.scaler, self.settings = out, manifest["windows"], scaler, settings
        self.qualified, self.input_mode = qualified, input_mode

    def episode(self, index):
        record = self.records[index]
        return f.open_episode(self.out / record["cache_file"]), record["window"]

    def example(self, index, phase):
        ep, row = self.episode(index)
        return n.make_example(ep, row, self.scaler, self.settings, phase,
                              self.qualified.get(row["vehicle_id"], {}), self.input_mode)

    def pools(self):
        pools = {phase: defaultdict(list) for phase in n.PHASES}
        rejection, supervision = Counter(), Counter()
        for i in range(len(self.records)):
            for phase in n.PHASES:
                example = self.example(i, phase)
                count = sum(int(example["targets"][key].sum()) for key in ("a_mask", "b_mask", "c_mask"))
                if count:
                    pools[phase][example["audit"]["vehicle_id"]].append(i)
                    supervision[phase] += count
                else:
                    reason = example["audit"]["C_status"] if phase == "C" else "no_qualified_real_target"
                    rejection[phase+":"+reason] += 1
        return pools, {"available_real_supervision_elements": dict(supervision), "task_only_rejections": dict(rejection),
                       "selected_unique_windows": len(self.records), "loss_sample_roles": ["source"]}


def atomic_torch(path, data):
    temporary = path.with_name(path.name+".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def train_probe(kind, dataset, pools, out, args, config_sha, device):
    torch.manual_seed(args.seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)
    model = n.CoralModel(kind, args.width, args.layers, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    amp = args.precision == "fp16"
    if amp and device.type != "cuda": raise ValueError("FP16 requires CUDA")
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256.)
    folder = out / kind; folder.mkdir(exist_ok=True)
    state_path, checkpoint = folder / "state.json", folder / "checkpoint.pt"
    logs, completed, elapsed_previous = [], 0, 0.
    previous_allocated, previous_reserved = 0, 0
    if state_path.exists():
        state = b.read_json(state_path)
        if state["config_sha256"] != config_sha or f.sha256(checkpoint) != state["checkpoint_sha256"]:
            raise ValueError("model checkpoint version mismatch")
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["grad_scaler"])
        torch.set_rng_state(saved["rng_cpu"].cpu())
        if device.type == "cuda": torch.cuda.set_rng_state_all([v.cpu() for v in saved["rng_cuda"]])
        completed, logs, elapsed_previous = saved["completed_steps"], saved["logs"], saved["elapsed_seconds"]
        previous_allocated = saved.get("peak_cuda_allocated_bytes", 0)
        previous_reserved = saved.get("peak_cuda_reserved_bytes", 0)
        if completed == args.steps and state.get("report_sha256") and (folder / "model_probe_report.json").is_file():
            report = b.read_json(folder / "model_probe_report.json")
            if state.get("report_sha256") != f.sha256(folder / "model_probe_report.json"):
                raise ValueError("completed report modified")
            print(f"Reusing completed {kind} trial", flush=True)
            return report
    checkpoint_every = 10
    start_time = time.perf_counter()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)

    def commit(step):
        saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "grad_scaler": scaler.state_dict(),
                 "completed_steps": step, "logs": logs, "elapsed_seconds": elapsed_previous+time.perf_counter()-start_time,
                 "peak_cuda_allocated_bytes": max(previous_allocated, int(torch.cuda.max_memory_allocated(device))) if device.type == "cuda" else 0,
                 "peak_cuda_reserved_bytes": max(previous_reserved, int(torch.cuda.max_memory_reserved(device))) if device.type == "cuda" else 0,
                 "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        atomic_torch(checkpoint, saved)
        f.atomic_json(state_path, {"config_sha256": config_sha, "completed_steps": step,
                                  "checkpoint_sha256": f.sha256(checkpoint)})

    try:
        for step in range(completed, args.steps):

            phase = n.PHASES[step % len(n.PHASES)]
            vehicles = sorted(pools[phase])
            if not vehicles: raise ValueError(f"{phase}missing observed supervision")
            optimizer.zero_grad(set_to_none=True)
            loss_value, targets, valid_tokens, load_seconds, train_seconds = 0., 0, 0, 0., 0.
            for micro in range(args.accumulation):
                load_start = time.perf_counter()
                ordinal = (step//len(n.PHASES))*args.accumulation+micro
                vehicle = vehicles[ordinal % len(vehicles)]
                choices = pools[phase][vehicle]
                indices = [choices[((ordinal//len(vehicles))*args.batch_size+j) % len(choices)] for j in range(args.batch_size)]
                examples = [dataset.example(i, phase) for i in indices]
                inputs, label = n.collate_examples(examples)
                originals = inputs["x"].reshape(len(examples), inputs["x"].shape[1], inputs["x"].shape[2], n.CHANNELS, n.FLAGS)[..., 2].bool().any(dim=-1)
                originals |= inputs["category_flags"][..., 1].bool().any(dim=-1)[:, :, None] & (inputs["entity_type"] == n.VEHICLE)[:, None]
                padding = (-originals.shape[1]) % n.PATCH_POINTS
                originals = torch.nn.functional.pad(originals, (0, 0, padding, 0))
                valid_tokens += int(originals.reshape(len(examples), -1, n.PATCH_POINTS, originals.shape[2]).any(dim=2).sum())
                inputs, label = n.to_device(inputs, device), n.to_device(label, device)
                if device.type == "cuda": torch.cuda.synchronize(device)
                load_seconds += time.perf_counter()-load_start
                train_start = time.perf_counter()
                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                    prediction = model(inputs)
                    loss, count = n.supervised_loss(prediction, label)
                if loss is None or not torch.isfinite(loss): raise ValueError("missing or nonfinite loss")
                scaler.scale(loss/args.accumulation).backward()
                loss_value += float(loss.detach())/args.accumulation
                targets += count
                if device.type == "cuda": torch.cuda.synchronize(device)
                train_seconds += time.perf_counter()-train_start
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scale_before = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            if scaler.get_scale() < scale_before: raise ValueError("FP16 update skipped. Retry in a new directory with FP32")
            if device.type == "cuda": torch.cuda.synchronize(device)
            if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError("nonfinite parameters after update")
            logs.append({"step": step+1, "phase": phase, "loss": loss_value, "real_targets": targets,
                         "effective_observed_entity_patch_tokens": valid_tokens, "gradient_norm_before_clip": float(norm),
                         "load_seconds": load_seconds, "forward_backward_seconds": train_seconds})
            print(f"{kind} {step+1}/{args.steps} {phase} loss={loss_value:.6f} targets={targets}", flush=True)
            if (step+1) % checkpoint_every == 0: commit(step+1)
        commit(args.steps)
    except (OSError, ValueError, RuntimeError, MemoryError, KeyboardInterrupt):

        raise
    elapsed = elapsed_previous+time.perf_counter()-start_time
    for phase in n.PHASES:
        group = [x for x in logs if x["phase"] == phase]
        if not group: continue
        print(f"{kind}/{phase} initial loss {group[0]['loss']:.6f} final loss {group[-1]['loss']:.6f} (different batches)", flush=True)
    report = {"status": "complete_resource_probe", "architecture": kind, "parameter_count": sum(p.numel() for p in model.parameters()),
        "completed_optimizer_updates": args.steps, "precision": args.precision, "physical_batch_size": args.batch_size,
        "gradient_accumulation": args.accumulation, "effective_batch_size": args.batch_size*args.accumulation,
        "elapsed_seconds_including_input_loading": elapsed, "optimizer_updates_per_second": args.steps/elapsed,
        "load_seconds": sum(x["load_seconds"] for x in logs), "forward_backward_seconds": sum(x["forward_backward_seconds"] for x in logs),
        "real_supervision_elements_used": sum(x["real_targets"] for x in logs),
        "observed_entity_patch_tokens_used": sum(x["effective_observed_entity_patch_tokens"] for x in logs),
        "peak_cuda_allocated_bytes": max(previous_allocated, int(torch.cuda.max_memory_allocated(device))) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": max(previous_reserved, int(torch.cuda.max_memory_reserved(device))) if device.type == "cuda" else None,
        "phase_losses_first_last": {phase: {"first": next(x["loss"] for x in logs if x["phase"] == phase),
            "last": next(x["loss"] for x in reversed(logs) if x["phase"] == phase)} for phase in n.PHASES if any(x["phase"] == phase for x in logs)},
        "checkpoint_sha256": f.sha256(checkpoint), "checkpoint_is_pretrained_encoder": False,
        "frozen_encoder_multitask_transfer_tested": False, "model_gain_evaluated": False,
        "note": "Synthetic training diagnostics measure resource use and pipeline behavior only."}
    f.write_csv(folder / "training_probe_steps.csv", logs, list(logs[0]))
    f.atomic_json(folder / "model_probe_report.json", report)
    state = b.read_json(state_path)
    state["report_sha256"] = f.sha256(folder / "model_probe_report.json")
    f.atomic_json(state_path, state)
    return report


def run_probe(args):
    if min(args.steps, args.batch_size, args.accumulation, args.vehicles, args.windows_per_vehicle, args.width, args.layers, args.heads) <= 0:
        raise ValueError("counts must be positive")
    if args.steps < len(n.PHASES): raise ValueError("at least four steps required for all task modes")
    if args.cpu_threads <= 0 or len(set(args.models)) != len(args.models): raise ValueError("invalid thread count or model list")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA unavailable. Select --device cpu for CPU checks")
    torch.set_num_threads(args.cpu_threads)
    data, base = args.data_dir.expanduser().resolve(), args.baseline_dir.expanduser().resolve()
    run, scaler, roles, qualified, index, _ = validate_baseline(data, base, args.scaler_file, args.input_validation_file)
    config = {"version": VERSION, "pipeline_version": n.VERSION, "data_dir": str(data), "baseline_dir": str(base),
        "scaler_sha256": f.sha256(args.scaler_file), "input_validation_sha256": f.sha256(args.input_validation_file),
        "QUALIFICATION_report_sha256": f.sha256(base / "baseline_run_report.json"), "index_sha256": index["sha256"],
        "qualification_sha256": f.sha256(base / "task_qualification.csv"),
        "script_sha256": f.sha256(Path(__file__)), "pipeline_sha256": f.sha256(Path(n.__file__)),
        "torch": str(torch.__version__), "python": platform.python_version(), "numpy": np.__version__, "pandas": f.pd.__version__,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "device_total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else None,
        "cuda_runtime": torch.version.cuda, "models": args.models, "input_mode": args.input_mode,
        "steps": args.steps, "batch_size": args.batch_size, "accumulation": args.accumulation,
        "vehicles": args.vehicles, "windows_per_vehicle": args.windows_per_vehicle, "seed": args.seed,
        "width": args.width, "layers": args.layers, "heads": args.heads, "precision": args.precision,
        "cpu_threads": args.cpu_threads, "phases": list(n.PHASES), "output_scope": "source_only_neural_checks_and_resource_probe"}
    digest = b.canonical_hash(config)
    out = args.output_dir.expanduser().resolve()
    if out == base or base in out.parents: raise ValueError("output overlaps baseline directory")
    out = f.safe_output(out, data, allow_existing=args.resume)
    with f.prepare_lock(out):
        config_path = out / "probe_config.json"
        if config_path.exists():
            if b.read_json(config_path) != config: raise ValueError("configuration or inputs changed, cannot resume")
        else:
            if any(p.name != ".prepare.lock" for p in out.iterdir()): raise ValueError("nonempty directory belongs to another run")
            f.atomic_json(config_path, config)
        try:
            f.atomic_json(out / "probe_status.json", {"status": "running"})
            connection = sqlite3.connect((base / "index.sqlite").as_uri()+"?mode=ro", uri=True)
            try:
                manifest = prepare_cache(connection, data, out, set(scaler["split"]["source"]), args, digest)
            finally: connection.close()
            dataset = ProbeWindows(out, manifest, scaler, run["settings"], qualified, args.input_mode)
            selection_sha = f.sha256(out / "probe_selection.json")
            training_sha = b.canonical_hash({"config_sha256": digest, "selection_sha256": selection_sha})
            pools, availability = dataset.pools()
            if any(not pools[phase] for phase in n.PHASES):
                f.atomic_json(out / "sample_task_availability.json", availability)
                raise ValueError("sample lacks eligible targets. Check sample_task_availability")
            f.atomic_json(out / "sample_task_availability.json", availability)
            checked, model_reports = {}, []

            check_indices = {0, len(dataset.records)-1}
            for field in ("cell_count", "probe_count", "motor_count"):
                check_indices.add(max(range(len(dataset.records)), key=lambda i:int(dataset.records[i]["episode"][field] or 0)))
            for kind in args.models:
                torch.manual_seed(args.seed)
                checker = n.CoralModel(kind, args.width, args.layers, args.heads).to(device)
                records = []
                for i in sorted(check_indices):
                    ep, row = dataset.episode(i)
                    print(f"Counterfactual check {kind} / {row['vehicle_id']} / {row['window_id']}", flush=True)
                    records.append({"window_id": row["window_id"], "vehicle_id": row["vehicle_id"],
                        "checks": n.check_neural_window(ep, row, scaler, run["settings"], checker, device, args.input_mode)})
                checked[kind] = {"before_training": records, "after_training": []}
                del checker
                if device.type == "cuda": torch.cuda.empty_cache()
                f.atomic_json(out / "neural_checks.json", {"status": "running", "checked_models": checked, "evaluation_precision": "fp32"})
                model_reports.append(train_probe(kind, dataset, pools, out, args, training_sha, device))
                trained = n.CoralModel(kind, args.width, args.layers, args.heads).to(device)
                saved = torch.load(out / kind / "checkpoint.pt", map_location=device, weights_only=True)
                trained.load_state_dict(saved["model"])
                del saved
                for i in sorted(check_indices):
                    ep, row = dataset.episode(i)
                    print(f"Post-update check {kind} / {row['window_id']}", flush=True)
                    checked[kind]["after_training"].append({"window_id": row["window_id"], "vehicle_id": row["vehicle_id"],
                        "checks": n.check_neural_window(ep, row, scaler, run["settings"], trained, device, args.input_mode)})
                del trained
                if device.type == "cuda": torch.cuda.empty_cache()
            counts = [x["parameter_count"] for x in model_reports]
            if len(set(counts)) != 1: raise ValueError("model parameter counts differ")
            f.atomic_json(out / "neural_checks.json", {"status": "passed", "checked_models": checked,
                "sampled_source_windows_only": True, "evaluation_precision": "fp32", "raw_excel_reparse_checked": False})
            report = {"status": "complete_resource_probe", "version": VERSION, "config": config,
                "config_sha256": digest, "selected_source_vehicles": manifest["selection"]["selected_vehicles"],
                "probe_selection_sha256": selection_sha,
                "selected_unique_source_windows": len(manifest["windows"]), "extra_stress_windows": manifest["selection"]["extra_stress_windows"],
                "task_availability": availability, "neural_counterfactuals_passed": True,
                "parameter_counts_equal": True, "models": model_reports, "target_vehicles_used": False,
                "source_scaler_refitted": False, "neural_pipeline_full_population_validated": False,
                "formal_controlled_comparison_complete": False, "baseline_gain_established": False,
                "note": "Sampled training losses are diagnostics only."}
            f.atomic_json(out / "resource_probe_report.json", report)
            f.atomic_json(out / "probe_status.json", {"status": "complete_resource_probe"})
            failure = out / "probe_failure.json"
            if failure.exists(): failure.unlink()
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, csv.Error, sqlite3.Error, MemoryError, KeyboardInterrupt) as exc:
            failure = {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}", "committed_model_checkpoints_preserved": True}
            f.atomic_json(out / "probe_failure.json", failure); f.atomic_json(out / "probe_status.json", failure)
            f.atomic_json(out / "resource_probe_report.json", failure)
            raise
    print(f"Resource check complete. {out / 'resource_probe_report.json'}", flush=True)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "output-dir"):
        result.add_argument("--"+name, type=Path, required=True)
    result.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    result.add_argument("--models", choices=("flat", "hierarchical"), nargs="+", default=["flat", "hierarchical"])
    result.add_argument("--input-mode", choices=("all", "cell-only"), default="all")
    for name, value in (("steps", 100), ("batch-size", 4), ("accumulation", 8), ("vehicles", 16),
                        ("windows-per-vehicle", 8), ("seed", 17), ("width", 64), ("layers", 2), ("heads", 4), ("cpu-threads", 4)):
        result.add_argument("--"+name, type=int, default=value)
    result.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    result.add_argument("--resume", action="store_true")
    return result


def main():
    p = parser(); args = p.parse_args()
    try: run_probe(args)
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, csv.Error, sqlite3.Error, MemoryError) as exc:
        p.exit(1, f"Run stopped. Checkpoints retained. {type(exc).__name__}: {exc}\n")


if __name__ == "__main__": main()
