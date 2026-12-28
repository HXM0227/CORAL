#!/usr/bin/env python3
"""Shared runtime."""
import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

import platform
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import training_checks as p
import training_data as d
import train_tasks as train
import ridge_baselines as r


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_sources(files):
    for name, digest in files.items():
        path = source_path(name)
        require(path.is_file() and f.sha256(path) == digest, "Missing/changed source SHA: " + str(path))


def check_files(folder, files):
    for name, digest in files.items():
        path = r.inside(folder, name)
        require(path.is_file() and f.sha256(path) == digest, "Missing/changed artifact SHA: " + str(path))


def preflight(args, require_abc=True):
    paths = {key: getattr(args, key).expanduser().resolve() for key in ("data_dir", "baseline_dir", "supervised_dir", "scaler_file", "input_validation_file", "output_dir")}
    data, base, supervised, out = (paths[key] for key in ("data_dir", "baseline_dir", "supervised_dir", "output_dir"))
    protected = [data, base, supervised, paths["scaler_file"].parent, paths["input_validation_file"].parent]
    if getattr(args, "pretrain_dir", None) is not None:
        protected.append(args.pretrain_dir.expanduser().resolve())
    for path in protected:
        require(out != path and path not in out.parents and out not in path.parents, "Output overlaps a protected input directory")
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    run_manifest, scaler, roles, _, index, protocol = p.validate_baseline(data, base, paths["scaler_file"], paths["input_validation_file"])
    qualified, registered = d.load_qualifications(base / "task_qualification.csv", roles)
    archives = d.Archives(data, 512 * 2**20)
    report, source_manifest = r.check_supervised(supervised, data, base, paths["scaler_file"], paths["input_validation_file"], roles, archives, index)
    settings = report["config"]["settings"]
    require(set(settings["models"]) == {"flat", "hierarchical"} and settings["precision"] == "fp32", "Both original architectures and FP32 required")
    if require_abc:
        require(set(settings["tasks"]) == {"A", "B", "C"}, "Completed original A/B/C source manifests and references required")
    torch.set_num_threads(settings["cpu_threads"])
    return SimpleNamespace(**paths, device=device, run_manifest=run_manifest, scaler=scaler, roles=roles, index=index, qualified=qualified,
                           registered=registered, archives=archives, SUPERVISED_report=report, source_manifest=source_manifest,
                           protocol=protocol, settings=run_manifest["settings"], train_settings=settings)


def make_config(ctx, args, version, modules, extra=None):
    keys = ("seed", "batch_size", "accumulation", "width", "layers", "heads", "learning_rate", "weight_decay", "gradient_clip", "warmup_fraction", "checkpoint_every", "log_every", "cpu_threads")
    settings = {key: ctx.train_settings[key] for key in keys}
    settings["steps"] = args.steps
    require(args.steps > 0, "steps must be positive")
    config = {"version": version, "data_dir": str(ctx.data_dir), "baseline_dir": str(ctx.baseline_dir), "supervised_dir": str(ctx.supervised_dir),
              "SUPERVISED_report_sha256": f.sha256(ctx.supervised_dir / "run_report.json"), "source_manifest_sha256": ctx.SUPERVISED_report["source_manifest_sha256"],
              "scaler_sha256": f.sha256(ctx.scaler_file), "input_validation_sha256": f.sha256(ctx.input_validation_file), "index_sha256": ctx.index["sha256"],
              "code_sha256": {Path(module.__file__).name: f.sha256(Path(module.__file__)) for module in modules}, "settings": settings,
              "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "pandas": f.pd.__version__,
              "device": str(ctx.device), "cuda_runtime": torch.version.cuda, "device_name": torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "CPU",
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "precision": "fp32"}
    if extra:
        config.update(extra)
    return config


@contextmanager
def run_directory(ctx, args, config, prefix):
    out = f.safe_output(ctx.output_dir, ctx.data_dir, allow_existing=args.resume)
    with f.prepare_lock(out):
        path = out / (prefix + "_config.json")
        if path.exists():
            require(b.read_json(path) == config, "Config/input/code/dependency changed; cannot resume")
        else:
            require(not any(item.name != ".prepare.lock" for item in out.iterdir()), "Nonempty output is not this stage")
            f.atomic_json(path, config)
        yield out


def completion_expected(out, prefix):
    expected = (out / "completion_state.json").exists() or (out / (prefix + "_run_report.json")).exists()
    path = out / (prefix + "_status.json")
    if path.exists():
        try:
            state = b.read_json(path)
            require(isinstance(state, dict) and type(state.get("completion_expected")) is bool and isinstance(state.get("status"), str), "Invalid status anchor")
            expected |= state["completion_expected"] or state["status"].startswith("complete_")
        except (ValueError, TypeError, KeyError):
            expected = True
    return expected


def read_completed(out, prefix, digest, status, repair_status=True):
    if not completion_expected(out, prefix):
        return None
    marker, path = out / "completion_state.json", out / (prefix + "_run_report.json")
    require(marker.is_file() and path.is_file(), "Completed stage marker/report missing; cannot rebuild")
    state, report = b.read_json(marker), b.read_json(path)
    require(state["config_sha256"] == digest == report["config_sha256"] == b.canonical_hash(report["config"])
            and state["report_sha256"] == f.sha256(path) and state["files"] == report["files"] and report["status"] == status, "Completed stage report/config changed")
    check_files(out, report["files"])
    if repair_status:
        f.atomic_json(out / (prefix + "_status.json"), {"status": status, "completion_expected": True})
        failure = out / (prefix + "_failure.json")
        if failure.exists():
            failure.unlink()
    return report


def write_completed(out, prefix, report):
    excluded = {prefix + "_run_report.json", prefix + "_status.json", prefix + "_failure.json", "completion_state.json", ".prepare.lock"}
    report["files"] = {path.relative_to(out).as_posix(): f.sha256(path) for path in sorted(out.rglob("*"))
                       if path.is_file() and path.name not in excluded and not path.name.endswith(".tmp")}
    path = out / (prefix + "_run_report.json")
    f.atomic_json(path, report)
    f.atomic_json(out / "completion_state.json", {"config_sha256": report["config_sha256"], "report_sha256": f.sha256(path), "files": report["files"]})
    f.atomic_json(out / (prefix + "_status.json"), {"status": report["status"], "completion_expected": True})
    failure = out / (prefix + "_failure.json")
    if failure.exists():
        failure.unlink()
    return report


def fail(out, prefix, exc):
    state = {"status": "failed_or_interrupted", "error": f"{type(exc).__name__}: {exc}",
             "completion_expected": completion_expected(out, prefix), "committed_checkpoints_preserved": True}
    f.atomic_json(out / (prefix + "_failure.json"), state)
    f.atomic_json(out / (prefix + "_status.json"), state)
