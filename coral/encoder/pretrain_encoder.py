#!/usr/bin/env python3
"""Pretrain encoder."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
import random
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
import train_tasks as train
import ridge_baselines as r
import b_readout as q
import shared_runtime as rt
import shared_tasks as st

VERSION = "CORAL-shared-pretraining"
ARCHITECTURES = ("flat", "hierarchical")
STATUS = "complete_shared_pretraining"
require = rt.require


def new_model(architecture, settings, device):
    """Fresh backbone and fresh heads; future starts as protocol history mean."""
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    model = n.CoralModel(architecture, settings["width"], settings["layers"], settings["heads"])
    torch.nn.init.zeros_(model.predict.weight)
    torch.nn.init.zeros_(model.predict.bias)
    return model.to(device)


def checkpoint_metadata(saved, state, architecture, digest, steps):
    require(saved["config_sha256"] == state["config_sha256"] == digest and
            saved["architecture"] == state["architecture"] == architecture and
            saved["completed_steps"] == state["completed_steps"] and
            0 <= saved["completed_steps"] <= steps and
            len(saved["logs"]) == saved["completed_steps"], "Pretraining checkpoint/state metadata changed")
    require(saved["precision"] == "fp32" and saved["training_roles"] == ["source"] and
            saved["supervised_SUPERVISED_weights_loaded"] is False, "Pretraining initialization/scope changed")
    for step, row in enumerate(saved["logs"]):
        objective, ordinal = st.objective_step(step)
        require(row["step"] == step + 1 and row["objective"] == objective and
                row["objective_update_ordinal"] == ordinal and row["real_supervision_elements"] > 0 and
                math.isfinite(row["loss"]), "Pretraining objective sequence/log changed")


def verify_job(folder, digest, steps, device=torch.device("cpu")):
    """Validate committed state before resuming or accepting a completed job."""
    state = b.read_json(folder / "state.json")
    require(folder.name in ARCHITECTURES, "Unexpected pretraining architecture")
    rt.check_files(folder, {state["checkpoint_file"]: state["checkpoint_sha256"]})
    saved = torch.load(r.inside(folder, state["checkpoint_file"]), map_location=device, weights_only=True)
    checkpoint_metadata(saved, state, folder.name, digest, steps)
    if state.get("job_report_sha256"):
        rt.check_files(folder, {"job_report.json": state["job_report_sha256"]})
        report = b.read_json(folder / "job_report.json")
        require(report["status"] == "complete_shared_pretraining_job" and
                report["architecture"] == folder.name and saved["completed_steps"] == steps and
                report["completed_optimizer_updates"] == steps and
                report["checkpoint_file"] == state["checkpoint_file"] and
                report["checkpoint_sha256"] == state["checkpoint_sha256"], "Completed pretraining job changed")
        rt.check_files(folder, report["files"])
        payload = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True)
        require(payload["architecture"] == folder.name and payload["encoder_digest"] == report["encoder_digest"], "Encoder payload identity changed")
        st.load_encoder_payload(payload)
        require(all(name in saved["model"] and torch.equal(value.cpu(), saved["model"][name].cpu())
                    for name, value in payload["encoder_state"].items()), "Exported encoder differs from the committed final checkpoint")
        return report, saved, state
    require(saved["completed_steps"] == steps or not ((folder / "job_report.json").exists() or (folder / "encoder.pt").exists()),
            "Final pretraining artifacts exist before the committed final update")
    return None, saved, state


def _budgets(example, fields, vehicles, caches, order):
    audit, targets = example["audit"], example["targets"]
    vehicle = audit["vehicle_id"]
    vehicles[vehicle] += 1
    cache = audit.get("source_cache", audit.get("cache", audit.get("cache_path", "")))
    require(isinstance(cache, str) and bool(cache), "Source presentation has no original cache reference")
    caches[str(cache)] += 1
    order.append((vehicle, audit["window_id"], str(cache)))
    require(not bool(targets["c_mask"].any()), "C/ranking supervision is forbidden during shared pretraining")
    for task in ("a", "b"):
        mask, ids = targets[task + "_mask"], targets["field_index"]
        if task == "a":
            ids = ids[None].expand(mask.shape[0], -1, -1)
        for field in torch.unique(ids[mask]):
            require(int(field) >= 0, "Real pretraining target has no field semantics")
            fields[n.FIELDS[int(field)]] += int((mask & (ids == field)).sum())


def source_checks(ctx, pool, out, digest):
    """Check actual source inputs/forwards once, with no training or selection."""
    path, state_path = out / "source_checks.json", out / "source_checks_state.json"
    pool_sha = b.canonical_hash(pool)
    if state_path.exists():
        state = b.read_json(state_path)
        require(state["config_sha256"] == digest and state["source_pool_sha256"] == pool_sha,
                "Source check context changed")
        rt.check_files(out, {path.name: state["report_sha256"]})
        return b.read_json(path)
    model = new_model("hierarchical", ctx.train_settings, ctx.device).eval()
    records = {objective: next(record for record in pool["records"] if record["objective"] == objective)
               for objective in st.OBJECTIVES}
    checked, preprocessing, neural = [], None, None
    with torch.no_grad():
        for objective, record in records.items():
            original = ctx.source_manifest["records"][record["record_index"]]
            row = original["window"]
            require(ctx.roles[row["vehicle_id"]] == "source", "Runtime checks must use a source vehicle")
            cache = r.inside(ctx.supervised_dir, original["cache_file"])
            require(cache.is_file() and f.sha256(cache) == original["cache_sha256"], "Runtime source cache SHA changed")
            ep = f.open_episode(cache)
            if preprocessing is None:
                preprocessing = f.check_window_counterfactuals(ep, int(row["input_index_start"]), int(row["input_index_end"]), ctx.scaler)
                neural = n.check_neural_window(ep, row, ctx.scaler, ctx.settings, model, ctx.device)
            example = st.make_pretrain_example(ep, row, ctx.scaler, ctx.settings, objective)
            inputs, _, base = st.collate([example])
            changed = {key: value.copy() for key, value in ep.items()}
            future = ep["raw_time_ns"] > int(row["input_end_ns"])
            for group in f.groups_for(ep):
                changed[group + "_values"][future] = 123456
                changed[group + "_valid"][future] = False
            counter = st.make_pretrain_example(changed, row, ctx.scaler, ctx.settings, objective)
            alternate, _, alternate_base = st.collate([counter])
            n.assert_tensor_inputs_equal(inputs, alternate, "Shared objective future raw values/validity")
            require(torch.equal(base, alternate_base), "Future raw changes altered the past-only base")
            predicted = model(n.to_device(inputs, ctx.device))
            if objective == "future":
                predicted["b"] = predicted["b"] + base.to(ctx.device)
            require(all(bool(torch.isfinite(value).all()) for value in predicted.values()), "Real source objective forward is nonfinite")
            checked.append({"objective": objective, "vehicle_id": row["vehicle_id"], "window_id": row["window_id"],
                            "cache_file": original["cache_file"], "cache_sha256": original["cache_sha256"],
                            "future_input_invariance": True, "past_base_invariance": True, "forward_finite": True})
    report = {"config_sha256": digest, "source_pool_sha256": pool_sha, "training_performed": False,
              "roles": ["source"], "original_preprocessing_checks": preprocessing, "original_neural_checks": neural,
              "objective_checks": checked}
    f.atomic_json(path, report)
    f.atomic_json(state_path, {"config_sha256": digest, "source_pool_sha256": pool_sha, "report_sha256": f.sha256(path)})
    return report


def train_job(architecture, dataset, pool, out, digest, settings, device):
    folder = out / architecture
    folder.mkdir(exist_ok=True)
    model = new_model(architecture, settings, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    completed, logs, seconds, allocated_previous, reserved_previous = 0, [], 0., 0, 0
    if (folder / "state.json").exists():
        report, saved, state = verify_job(folder, digest, settings["steps"], device)
        if report is not None:
            print("Reuse completed shared encoder " + architecture, flush=True)
            return report
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng_cpu"].cpu())
        random.setstate(saved["rng_python"])
        numpy_rng = saved["rng_numpy"]
        np.random.set_state((numpy_rng["algorithm"], np.asarray(numpy_rng["keys"], dtype=np.uint32),
                             numpy_rng["position"], numpy_rng["has_gauss"], numpy_rng["cached_gaussian"]))
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        completed, logs, seconds = saved["completed_steps"], saved["logs"], saved["train_seconds"]
        allocated_previous, reserved_previous = saved["peak_allocated_bytes"], saved["peak_reserved_bytes"]
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)
    else:
        require(not (folder / "job_report.json").exists() and not (folder / "encoder.pt").exists(), "Completed pretraining state is missing; cannot rebuild")
        # Uncommitted step-zero/rolling files may remain after power loss. No
        # completed result may be silently reconstructed in this path.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def peaks():
        if device.type != "cuda":
            return 0, 0
        return max(allocated_previous, int(torch.cuda.max_memory_allocated(device))), max(reserved_previous, int(torch.cuda.max_memory_reserved(device)))

    def commit(step):
        allocated, reserved = peaks()
        name = f"checkpoint_{step:06d}.pt"
        numpy_rng = np.random.get_state()
        p.atomic_torch(folder / name, {"config_sha256": digest, "architecture": architecture, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "completed_steps": step, "logs": logs, "train_seconds": seconds,
            "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved, "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [], "precision": "fp32",
            "rng_python": random.getstate(), "rng_numpy": {"algorithm": numpy_rng[0], "keys": numpy_rng[1].tolist(),
                "position": numpy_rng[2], "has_gauss": numpy_rng[3], "cached_gaussian": numpy_rng[4]},
            "training_roles": ["source"], "supervised_SUPERVISED_weights_loaded": False})
        state = {"config_sha256": digest, "architecture": architecture, "completed_steps": step,
                 "checkpoint_file": name, "checkpoint_sha256": f.sha256(folder / name)}
        f.atomic_json(folder / "state.json", state)
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)
        for path in folder.glob("checkpoint_*.pt"):
            if path.name not in {name, "checkpoint_000000.pt"}:
                path.unlink()
        return state

    state = b.read_json(folder / "state.json") if (folder / "state.json").exists() else commit(0)
    model.train()
    for step in range(completed, settings["steps"]):
        objective, ordinal = st.objective_step(step)
        begin = time.perf_counter()
        lr = train.learning_rate(step + 1, settings["steps"], settings["learning_rate"], settings["warmup_fraction"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value, elements, tokens, load_seconds, forward_seconds, fallback = 0., 0, 0, 0., 0., 0
        fields, vehicles, caches, order = Counter(), Counter(), Counter(), []
        for micro in range(settings["accumulation"]):
            load_begin = time.perf_counter()
            examples = dataset.sample(objective, ordinal * settings["accumulation"] + micro, settings["batch_size"])
            require(len(examples) == settings["batch_size"], "Source microbatch budget changed")
            for example in examples:
                _budgets(example, fields, vehicles, caches, order)
                if objective == "future" and "past_available" in example:
                    fallback += int((example["targets"]["b_mask"] & ~example["past_available"]).sum())
            inputs, targets, base = st.collate(examples)
            tokens += train.effective_tokens(inputs)
            inputs, targets, base = n.to_device(inputs, device), n.to_device(targets, device), base.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            load_seconds += time.perf_counter() - load_begin
            compute_begin = time.perf_counter()
            outputs = model(inputs)
            if objective == "future":
                outputs["b"] = outputs["b"] + base
            loss, count = n.supervised_loss(outputs, targets)
            require(loss is not None and bool(torch.isfinite(loss)) and count > 0, "No finite real source pretraining loss")
            (loss / settings["accumulation"]).backward()
            loss_value += float(loss.detach()) / settings["accumulation"]
            elements += count
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_seconds += time.perf_counter() - compute_begin
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        require(all(bool(torch.isfinite(value).all()) for value in model.parameters()), "Nonfinite pretraining parameter")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        update_seconds = time.perf_counter() - begin
        seconds += update_seconds
        require(elements == sum(fields.values()), "Real point budget does not match field budget")
        allocated, reserved = peaks()
        logs.append({"step": step + 1, "objective": objective, "objective_update_ordinal": ordinal,
            "loss": loss_value, "learning_rate": lr, "real_supervision_elements": elements,
            "supervision_by_field": dict(fields), "source_window_presentations_by_vehicle": dict(vehicles),
            "original_cache_presentations": dict(caches), "source_window_presentations": len(order),
            "sample_signature": b.canonical_hash(order), "source_center_fallback_real_elements": fallback,
            "effective_entity_patch_tokens": tokens, "gradient_norm_before_clip": float(norm),
            "load_seconds": load_seconds, "forward_backward_seconds": forward_seconds, "update_seconds": update_seconds,
            "source_window_presentations_per_second": len(order) / update_seconds,
            "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved})
        if (step + 1) % settings["log_every"] == 0 or step == 0 or step + 1 == settings["steps"]:
            print(f"{architecture} joint pretrain {step+1}/{settings['steps']} {objective} loss={loss_value:.6f} real={elements}", flush=True)
        if (step + 1) % settings["checkpoint_every"] == 0 or step + 1 == settings["steps"]:
            state = commit(step + 1)
    encoder_state = st.encoder_state(model)
    encoder_digest = st.encoder_digest(model)
    payload = {"version": VERSION, "architecture": architecture, "width": settings["width"], "layers": settings["layers"],
               "heads": settings["heads"], "encoder_state": encoder_state, "encoder_digest": encoder_digest}
    p.atomic_torch(folder / "encoder.pt", payload)
    # Re-load independently before publishing the only reusable artifact.
    st.load_encoder_payload(torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True))
    budgets = defaultdict(lambda: {"optimizer_updates": 0, "source_window_presentations": 0, "real_supervision_elements": 0})
    for row in logs:
        item = budgets[row["objective"]]
        item["optimizer_updates"] += 1
        item["source_window_presentations"] += row["source_window_presentations"]
        item["real_supervision_elements"] += row["real_supervision_elements"]
    allocated, reserved = peaks()
    report = {"status": "complete_shared_pretraining_job", "architecture": architecture, "completed_optimizer_updates": settings["steps"],
              "encoder_file": architecture + "/encoder.pt", "encoder_sha256": f.sha256(folder / "encoder.pt"), "encoder_digest": encoder_digest,
              "checkpoint_file": state["checkpoint_file"], "checkpoint_sha256": state["checkpoint_sha256"],
              "encoder_only_export": True, "supervised_SUPERVISED_weights_loaded": False, "initialization": "fresh_backbone_fresh_heads_future_zero_residual",
              "fixed_final_checkpoint": True, "validation_selection": False, "training_roles": ["source"],
              "objective_budgets": dict(budgets), "source_sequence_signature": b.canonical_hash([row["sample_signature"] for row in logs]),
              "train_seconds": seconds, "source_window_presentations_per_second": sum(row["source_window_presentations"] for row in logs) / seconds,
              "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
              "files": {name: f.sha256(folder / name) for name in ("encoder.pt", "training_log.csv")}}
    f.atomic_json(folder / "job_report.json", report)
    state["job_report_sha256"] = f.sha256(folder / "job_report.json")
    f.atomic_json(folder / "state.json", state)
    return report


def paired_source_check(jobs, out):
    signatures = []
    for job in jobs:
        folder = out / job["architecture"]
        rows = r.read_csv(folder / "training_log.csv")
        keys = ("objective", "objective_update_ordinal", "sample_signature", "real_supervision_elements", "supervision_by_field", "source_window_presentations_by_vehicle", "original_cache_presentations", "source_window_presentations")
        signatures.append([[row[key] for key in keys] for row in rows])
    require(len(signatures) == 2 and signatures[0] == signatures[1], "Architectures received unequal source sequences or supervision budgets")


def format_report(report):
    lines = ["PRETRAIN_SUMMARY", "config_sha256=" + report["config_sha256"],
             "source_pool_sha256=" + report["source_pool_sha256"],
             "development source-only joint pretraining; fresh encoders; fixed final; no C/validation/target optimization",
             "architecture updates encoder_sha256 encoder_tensor_digest"]
    for job in report["jobs"]:
        lines.append(" ".join(str(job[key]) for key in ("architecture", "completed_optimizer_updates", "encoder_sha256", "encoder_digest")))
        for objective, budget in sorted(job["objective_budgets"].items()):
            lines.append("budget " + " ".join(str(value) for value in (job["architecture"], objective, budget["optimizer_updates"], budget["source_window_presentations"], budget["real_supervision_elements"])))
    lines += ["source_sequence_and_supervision_budget_matched=True", "END_PRETRAIN_SUMMARY"]
    return "\n".join(lines) + "\n"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "output-dir"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--steps", type=int, default=1000)
    result.add_argument("--resume", action="store_true")
    return result


def run(args):
    ctx = rt.preflight(args, require_abc=True)
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], st, rt, f, b, n, p, d, train, r, q), {
        "architectures": list(ARCHITECTURES), "objectives": list(st.OBJECTIVES), "objective_cycle": [st.objective_step(step)[0] for step in range(5)],
        "objective_step_proportions": {"sensor": .4, "subsystem": .2, "future": .4}, "source_windows_per_vehicle_per_objective": 64,
        "training_roles": ["source"], "evaluation_roles": [], "target_used": False, "C_supervision_used": False,
        "supervised_SUPERVISED_weights_loaded": False, "future_readout": "protocol_history_mean_plus_zero_initialized_residual",
        "primary_result": "fixed_final_update_checkpoint", "confirmatory_result": False})
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, "pretrain") as out:
        try:
            report = rt.read_completed(out, "pretrain", digest, STATUS)
            if report is not None:
                print(format_report(report), end="", flush=True)
                return report
            f.atomic_json(out / "pretrain_status.json", {"status": "training_shared_encoders", "completion_expected": False})
            pool = st.prepare_pool(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, out, digest)
            checks = source_checks(ctx, pool, out, digest)
            dataset = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, pool, ctx.scaler, ctx.settings,
                                      cache_mib=ctx.train_settings["example_cache_mib"])
            jobs = [train_job(architecture, dataset, pool, out, digest, config["settings"], ctx.device) for architecture in ARCHITECTURES]
            paired_source_check(jobs, out)
            report = {"status": STATUS, "version": VERSION, "config": config, "config_sha256": digest,
                      "jobs": jobs, "source_pool_sha256": b.canonical_hash(pool), "source_pool": pool,
                      "source_checks_file": "source_checks.json", "source_checks_sha256": f.sha256(out / "source_checks.json"),
                      "source_sequence_and_supervision_budget_matched": True, "source_scaler_refitted": False,
                      "pretrainingComplete": True, "development_run_only": True, "confirmatory_result": False,
                      "training_roles": ["source"], "evaluation_roles": [], "target_used": False, "validation_used": False,
                      "C_supervision_used": False, "supervised_SUPERVISED_initialization": False, "original_results_modified": False}
            text = format_report(report)
            (out / "summary_report.txt").write_text(text, encoding="utf-8")
            rt.write_completed(out, "pretrain", report)
            print(text, end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, "pretrain", exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error) as exc:
        parser_.exit(1, f"Shared pretraining stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
