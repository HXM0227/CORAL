#!/usr/bin/env python3
"""Evaluate tasks."""


import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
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
import ridge_baselines as r
import b_readout as br
import shared_runtime as rt
import shared_tasks as st

VERSION = "CORAL-shared-frozen-ABC-transfer"
STATUS = "complete_shared_ABC_transfer"
ARCHITECTURES, TASKS = ("flat", "hierarchical"), ("A", "B", "C")
OVERALL = "__variable_type_then_vehicle_macro__"
require = rt.require


class SourceData(d.SourceData):
    def example(self, index, task):
        value = super().example(index, task)
        if "past_base" not in value:
            record = self.records[index]
            if task == "B":
                ep = f.open_episode(r.inside(self.out, record["cache_file"]))
                base, available = br.protocol_base(ep, record["window"], self.scaler)
            else:
                base = np.zeros(tuple(value["targets"]["b"].shape), np.float32)
                available = np.zeros(base.shape, bool)
            value["past_base"], value["past_available"] = torch.from_numpy(base), torch.from_numpy(available)
            self.examples.put((index, task), value)
        return value


def check_reference(coverage, metrics, previous_coverage, previous_metrics):
    key = lambda row: (row["vehicle_id"], row["task"], row["scope"], row["field"])
    old = {key(row): row for row in previous_coverage}
    require(len(old) == len(previous_coverage) == len(coverage) and set(old) == {key(row) for row in coverage}, "Original task coverage grid changed")
    for row in coverage:
        reference = old[key(row)]
        require(all(int(reference[name]) == row[name] for name in r.DENOMINATORS)
                and all(f.truth(reference[name]) == row[name] for name in ("original_label_qualified", "common_qualified")), "Original task denominator changed")
    old_metrics = {(key(row), row["method"]): row for row in previous_metrics}
    for row in metrics:
        if row["method"] == "neural":
            continue
        previous = old_metrics[(key(row), row["method"])]
        for name in ("mae", "rmse", "normalized_mae", "ndcg", "recall"):
            value = float(previous[name]) if previous[name] != "" else None
            require((value is None) == (row[name] is None) and (value is None or math.isclose(value, row[name], rel_tol=1e-9, abs_tol=1e-9)), "Original statistical baseline changed")


def verify_validation(folder, record, archives):
    path = r.inside(folder, record["path"])
    rt.check_files(folder, {record["path"]: record["sha256"]})
    report = b.read_json(path)
    require(report["status"] == "complete_shared_task_validation" and report["stage"] in {"zero", "final"}, "Validation status/stage changed")
    rt.check_files(path.parent, report["files"])
    require(report["registered_validation_vehicles"] == len(report["vehicle_records"]), "Validation vehicle inventory changed")
    for item in report["vehicle_records"]:
        rt.check_files(path.parent, {item["record"]: item["record_sha256"], item["state"]: item["state_sha256"]})
        result = b.read_json(r.inside(path.parent, item["record"]))
        state = b.read_json(r.inside(path.parent, item["state"]))
        require(state["token"] == report["token"] and state["record_sha256"] == item["record_sha256"], "Validation record context changed")
        for episode in result["archives"]:
            archives.verify(episode)
    return report


def evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
    out = folder / "validation" / stage
    out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash({"config": digest, "head": weight_sha, "encoder": encoder_sha, "task": task, "stage": stage})
    path = out / "validation_report.json"
    record = {"path": path.relative_to(folder).as_posix(), "sha256": f.sha256(path)} if path.exists() else None
    if record is not None:
        saved = verify_validation(folder, record, ctx.archives)
        require(saved["token"] == token and saved["stage"] == stage and saved["task"] == task, "Completed validation context changed")
        return record
    metrics, coverage, vehicle_records = [], [], []
    total_available, total_fallback = Counter(), Counter()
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

            def consume():
                nonlocal pending
                examples = [item[0] for item in pending]
                inputs, targets, base = st.collate(examples)
                if stage == "zero":
                    require(all(torch.count_nonzero(value).item() == 0 for value in model.head.parameters()), "Nonzero initial task head")
                    if task == "A":
                        prediction = np.zeros(tuple(targets["a"].shape), np.float32)
                    elif task == "B":
                        prediction = base.numpy()
                    else:
                        prediction = ((inputs["entity_type"] == n.CELL) & inputs["entity_exists"]).float().numpy() * .5
                else:
                    with torch.no_grad():
                        prediction = model(n.to_device(inputs, ctx.device), base.to(ctx.device))[task.lower()].float().cpu().numpy()
                require(np.isfinite(prediction).all(), "Nonfinite prediction; cannot drop task windows")
                for i, (example, statistical, ranking, row) in enumerate(pending):
                    size = example["inputs"]["x"].shape[1]
                    predicted = prediction[i, :, :size] if task == "A" else prediction[i, :size]
                    if task == "C":
                        m.add_ranking(counters, example, predicted, statistical, ranking, int(row["time_block"]))
                    else:
                        m.add_regression(counters, example, predicted, statistical, fields, ctx.scaler, int(row["time_block"]))
                    if task == "B":
                        if stage == "zero":
                            valid = np.isfinite(statistical["history_mean"])
                            require(np.allclose(predicted[valid], statistical["history_mean"][valid], rtol=1e-6, atol=1e-6), "Initial residual does not reproduce legal mean")
                        mask = example["targets"]["b_mask"].numpy()
                        ids = example["targets"]["field_index"].numpy()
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
                        base, ready = np.zeros(tuple(example["targets"]["b"].shape), np.float32), np.zeros(tuple(example["targets"]["b_mask"].shape), bool)
                    example["past_base"], example["past_available"] = torch.from_numpy(base), torch.from_numpy(ready)
                    statistical = m.statistical_predictions(ep, local, ctx.scaler, task, example)
                    ranking = f.ranking_target(ep, int(local["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"], ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"]) if task == "C" and d.real_count(example) else None
                    pending.append((example, statistical, ranking, local))
                    episodes[episode["file"]] = episode
                    if len(pending) == settings["batch_size"]:
                        consume()
                if pending:
                    consume()
            rows, scores = m.finalize(counters, vehicle, task, ctx.registered, ctx.scaler)
            check_reference(rows, scores, [row for row in references[0] if row["vehicle_id"] == vehicle], [row for row in references[1] if row["vehicle_id"] == vehicle])
            result = {"vehicle_id": vehicle, "task": task, "coverage": rows, "metrics": scores, "archives": list(episodes.values()),
                      "base_available_real_elements": dict(available), "source_center_fallback_real_elements": dict(fallback)}
            f.atomic_json(saved_path, result)
            f.atomic_json(state_path, {"token": token, "record_sha256": f.sha256(saved_path)})
        coverage.extend(result["coverage"])
        metrics.extend(result["metrics"])
        total_available.update(result["base_available_real_elements"])
        total_fallback.update(result["source_center_fallback_real_elements"])
        vehicle_records.append({"record": saved_path.name, "record_sha256": f.sha256(saved_path), "state": state_path.name, "state_sha256": f.sha256(state_path)})
        print(f"{folder.name} {stage} validation {number}/{len(validators)} {vehicle}", flush=True)
    summary = m.summarize(metrics)
    for name, rows in (("validation_summary.csv", summary), ("validation_per_vehicle.csv", metrics), ("validation_coverage.csv", coverage)):
        train.atomic_csv(out / name, rows)
    report = {"status": "complete_shared_task_validation", "task": task, "stage": stage, "token": token, "head_sha256": weight_sha, "encoder_sha256": encoder_sha,
              "strict_original_task_denominator_match": True, "registered_validation_vehicles": len(validators), "score": m.selection_score(summary, task),
              "base_available_real_elements": dict(total_available), "source_center_fallback_real_elements": dict(total_fallback), "vehicle_records": vehicle_records,
              "files": {name: f.sha256(out / name) for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv")}}
    f.atomic_json(path, report)
    return {"path": path.relative_to(folder).as_posix(), "sha256": f.sha256(path)}


def verify_job(folder, digest, steps, encoder_info, ctx):
    state = b.read_json(folder / "state.json")
    require(state["config_sha256"] == digest and state["encoder_sha256"] == encoder_info["encoder_sha256"] and folder.name == state["architecture"] + "_" + state["task"], "Task checkpoint identity/config changed")
    rt.check_files(folder, {state["checkpoint_file"]: state["checkpoint_sha256"]})
    saved = torch.load(folder / state["checkpoint_file"], map_location="cpu", weights_only=True)
    require(saved["config_sha256"] == digest and saved["task"] == state["task"] and saved["architecture"] == state["architecture"] and saved["encoder_sha256"] == state["encoder_sha256"]
            and saved["encoder_digest"] == encoder_info["encoder_digest"] and saved["completed_steps"] == state["completed_steps"] and len(saved["logs"]) == state["completed_steps"], "Task checkpoint metadata changed")
    require(set(state["evaluations"]) <= {"zero", "final"}, "Unexpected task evaluation stage")
    for stage, record in state["evaluations"].items():
        report = verify_validation(folder, record, ctx.archives)
        weight = folder / ("head_000000.pt" if stage == "zero" else state["checkpoint_file"])
        require(weight.is_file() and f.sha256(weight) == report["head_sha256"], "Evaluation head changed/missing")
        token = b.canonical_hash({"config": digest, "head": report["head_sha256"], "encoder": encoder_info["encoder_sha256"], "task": state["task"], "stage": stage})
        require(report["token"] == token and report["stage"] == stage and report["encoder_sha256"] == encoder_info["encoder_sha256"], "Evaluation token/encoder changed")
    if state.get("job_report_sha256"):
        rt.check_files(folder, {"job_report.json": state["job_report_sha256"]})
        report = b.read_json(folder / "job_report.json")
        require(state["completed_steps"] == steps and report["evaluations"] == state["evaluations"] and set(state["evaluations"]) == {"zero", "final"}
                and report["encoder_digest_before"] == report["encoder_digest_after"] == encoder_info["encoder_digest"]
                and report["encoder_sha256"] == encoder_info["encoder_sha256"] and report["head_checkpoint_sha256"] == state["checkpoint_sha256"], "Completed task report changed")
        rt.check_files(folder, report["files"])
        return report, saved, state
    return None, saved, state


def train_job(architecture, task, dataset, out, digest, ctx, settings, encoder_info, payload, connection, references):
    folder = out / (architecture + "_" + task)
    folder.mkdir(exist_ok=True)
    completed_report, saved = None, None
    if (folder / "state.json").exists():
        completed_report, saved, state = verify_job(folder, digest, settings["steps"], encoder_info, ctx)
        if completed_report is not None:
            print("Reuse completed frozen task " + folder.name, flush=True)
            return completed_report
    else:
        require(not (folder / "job_report.json").exists() and not list(folder.glob("validation/*/validation_report.json")), "Completed task state missing; cannot rebuild")
    torch.manual_seed(settings["seed"])
    if ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    model = st.FrozenTaskReadout(st.load_encoder_payload(payload, ctx.device), task).to(ctx.device)
    before = st.encoder_digest(model.encoder)
    require(before == encoder_info["encoder_digest"], "Loaded encoder digest differs")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    completed, logs, evaluations, seconds = 0, [], {}, 0.
    if saved is not None:
        model.head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng_cpu"].cpu())
        if ctx.device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        completed, logs, seconds, evaluations = saved["completed_steps"], saved["logs"], saved["train_seconds"], state["evaluations"]
        require(0 <= completed <= settings["steps"], "Invalid saved task step")
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)

    def commit(step):
        require(st.encoder_digest(model.encoder) == before, "Frozen shared encoder changed")
        name = f"head_{step:06d}.pt"
        p.atomic_torch(folder / name, {"config_sha256": digest, "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
            "encoder_digest": before, "head": model.head.state_dict(), "optimizer": optimizer.state_dict(), "completed_steps": step, "logs": logs,
            "train_seconds": seconds, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if ctx.device.type == "cuda" else []})
        state = {"config_sha256": digest, "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
                 "completed_steps": step, "checkpoint_file": name, "checkpoint_sha256": f.sha256(folder / name), "evaluations": evaluations}
        f.atomic_json(folder / "state.json", state)
        if logs:
            train.atomic_csv(folder / "training_log.csv", logs)
        for path in folder.glob("head_*.pt"):
            if path.name not in {name, "head_000000.pt"}:
                path.unlink()
        return state

    state = b.read_json(folder / "state.json") if (folder / "state.json").exists() else commit(0)
    if "zero" not in evaluations:
        require(completed == 0, "Missing initial task evaluation after updates")
        evaluations["zero"] = evaluate(model, task, "zero", state["checkpoint_sha256"], encoder_info["encoder_sha256"], folder, digest, ctx, connection, settings, references)
        state["evaluations"] = evaluations
        f.atomic_json(folder / "state.json", state)
    model.train()
    for step in range(completed, settings["steps"]):
        begin = time.perf_counter()
        lr = train.learning_rate(step + 1, settings["steps"], settings["learning_rate"], settings["warmup_fraction"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value, elements, tokens = 0., 0, 0
        fields, cars, order = Counter(), Counter(), []
        for micro in range(settings["accumulation"]):
            examples = dataset.sample(task, step * settings["accumulation"] + micro, settings["batch_size"])
            for example in examples:
                cars[example["audit"]["vehicle_id"]] += 1
                order.append((example["audit"]["vehicle_id"], example["audit"]["window_id"]))
                if task == "C":
                    fields["low_voltage_ranking"] += int(example["targets"]["c_mask"].sum())
                else:
                    mask, ids = example["targets"][task.lower() + "_mask"], example["targets"]["field_index"]
                    if task == "A":
                        ids = ids[None].expand(mask.shape[0], -1, -1)
                    for field in torch.unique(ids[mask]):
                        fields[n.FIELDS[int(field)]] += int((mask & (ids == field)).sum())
            inputs, target, base = st.collate(examples)
            tokens += train.effective_tokens(inputs)
            output = model(n.to_device(inputs, ctx.device), base.to(ctx.device))
            loss, count = n.supervised_loss(output, n.to_device(target, ctx.device))
            require(loss is not None and bool(torch.isfinite(loss)) and count > 0, "No finite real source task loss")
            (loss / settings["accumulation"]).backward()
            loss_value += float(loss.detach()) / settings["accumulation"]
            elements += count
        norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        require(all(bool(torch.isfinite(value).all()) for value in model.head.parameters()), "Nonfinite task head")
        if ctx.device.type == "cuda":
            torch.cuda.synchronize(ctx.device)
        seconds += time.perf_counter() - begin
        logs.append({"step": step + 1, "task": task, "loss": loss_value, "learning_rate": lr, "real_supervision_elements": elements,
                     "supervision_by_field": dict(fields), "source_window_presentations_by_vehicle": dict(cars), "sample_signature": b.canonical_hash(order),
                     "effective_entity_patch_tokens": tokens, "gradient_norm_before_clip": float(norm)})
        if (step + 1) % settings["log_every"] == 0 or step == 0 or step + 1 == settings["steps"]:
            print(f"{folder.name} frozen head {step+1}/{settings['steps']} loss={loss_value:.6f}", flush=True)
        if (step + 1) % settings["checkpoint_every"] == 0 or step + 1 == settings["steps"]:
            state = commit(step + 1)
    if "final" not in evaluations:
        evaluations["final"] = evaluate(model, task, "final", state["checkpoint_sha256"], encoder_info["encoder_sha256"], folder, digest, ctx, connection, settings, references)
        state["evaluations"] = evaluations
        f.atomic_json(folder / "state.json", state)
    after = st.encoder_digest(model.encoder)
    require(before == after, "Frozen shared encoder changed")
    report = {"status": "complete_shared_task_head", "architecture": architecture, "task": task, "encoder_sha256": encoder_info["encoder_sha256"],
              "encoder_digest_before": before, "encoder_digest_after": after, "encoder_frozen": True, "completed_optimizer_updates": settings["steps"],
              "trainable_parameter_count": sum(value.numel() for value in model.head.parameters()), "head_checkpoint": state["checkpoint_file"], "head_checkpoint_sha256": state["checkpoint_sha256"],
              "unique_source_vehicles": len(dataset.pools[task]), "unique_source_windows": sum(len(rows) for rows in dataset.pools[task].values()),
              "train_seconds_excluding_validation": seconds, "initialization": "fresh_all_zero_head", "evaluations": evaluations,
              "primary_result": "fixed_final_update_checkpoint", "files": {"training_log.csv": f.sha256(folder / "training_log.csv")}}
    f.atomic_json(folder / "job_report.json", report)
    state["job_report_sha256"] = f.sha256(folder / "job_report.json")
    f.atomic_json(folder / "state.json", state)
    return report


def aggregate(out, jobs, ctx):
    summary, metrics, coverage, logs = [], [], [], []
    signatures, encoder_by_arch = defaultdict(list), defaultdict(set)
    for job in jobs:
        folder = out / (job["architecture"] + "_" + job["task"])
        prefix = {"architecture": job["architecture"], "encoder_sha256": job["encoder_sha256"]}
        encoder_by_arch[job["architecture"]].add(job["encoder_sha256"])
        current = r.read_csv(folder / "training_log.csv")
        signatures[job["task"]].append([(row["sample_signature"], row["real_supervision_elements"], row["supervision_by_field"], row["source_window_presentations_by_vehicle"]) for row in current])
        logs.extend(dict(prefix, **row) for row in current)
        for stage, record in job["evaluations"].items():
            verify_validation(folder, record, ctx.archives)
            path = r.inside(folder, record["path"]).parent
            for name, destination in (("validation_summary.csv", summary), ("validation_per_vehicle.csv", metrics), ("validation_coverage.csv", coverage)):
                destination.extend(dict(prefix, stage=stage, **row) for row in r.read_csv(path / name))
    require(set(encoder_by_arch) == set(ARCHITECTURES) and all(len(value) == 1 for value in encoder_by_arch.values()), "Different encoder files used across tasks")
    require(set(signatures) == set(TASKS) and all(len(value) == 2 and value[0] == value[1] for value in signatures.values()), "Task source sequence/budget differs across architectures")
    for name, rows in (("transfer_summary.csv", summary), ("transfer_per_vehicle.csv", metrics), ("transfer_coverage.csv", coverage), ("transfer_training_log.csv", logs)):
        train.atomic_csv(out / name, rows)
    return summary


def format_report(report, summary):
    lines = ["SHARED_TRANSFER_SUMMARY", "config_sha256=" + report["config_sha256"], "pretrain_report_sha256=" + report["pretrain_report_sha256"],
             "development frozen transfer; one encoder SHA per architecture reused for A/B/C; source heads only",
             "architecture task stage vehicles metric value encoder_sha256"]
    for row in summary:
        if row["method"] == "neural" and row["scope"] == "all_real" and row["field"] == OVERALL:
            key = "ndcg_vehicle_macro" if row["task"] == "C" else "normalized_mae_vehicle_macro"
            metric = "NDCG_higher_better" if row["task"] == "C" else "nMAE_lower_better"
            lines.append(" ".join(str(value) for value in (row["architecture"], row["task"], row["stage"], row["vehicles_scored"], metric, row[key], row["encoder_sha256"])))
    lines += ["original_task_denominators_and_statistics_verified=True", "same_encoder_ABC_and_paired_source_budgets_verified=True", "END_SHARED_TRANSFER_SUMMARY"]
    return "\n".join(lines) + "\n"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "pretrain-dir", "output-dir"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--steps", type=int, default=1000)
    result.add_argument("--resume", action="store_true")
    return result


def run(args):
    ctx = rt.preflight(args, require_abc=True)
    source = args.pretrain_dir.expanduser().resolve()
    pretrain_config = b.read_json(source / "pretrain_config.json")
    pretrain = rt.read_completed(source, "pretrain", b.canonical_hash(pretrain_config), "complete_shared_pretraining", repair_status=False)
    require(pretrain is not None and pretrain["training_roles"] == ["source"] and not pretrain["target_used"] and not pretrain["validation_used"] and not pretrain["supervised_SUPERVISED_initialization"], "A complete fresh source-only shared pretraining run is required")
    for key, expected in (("SUPERVISED_report_sha256", f.sha256(ctx.supervised_dir / "run_report.json")), ("source_manifest_sha256", ctx.SUPERVISED_report["source_manifest_sha256"]), ("scaler_sha256", f.sha256(ctx.scaler_file)), ("input_validation_sha256", f.sha256(ctx.input_validation_file)), ("index_sha256", ctx.index["sha256"])):
        require(pretrain_config[key] == expected, "Pretraining data/source binding differs: " + key)
    for name, expected in pretrain_config["code_sha256"].items():
        require(f.sha256(source_path(name)) == expected, "Pretraining dependency code changed: " + name)
    encoders = {job["architecture"]: job for job in pretrain["jobs"]}
    require(len(pretrain["jobs"]) == len(encoders) == 2 and set(encoders) == set(ARCHITECTURES), "Shared encoder inventory changed")
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], st, rt, f, b, n, p, d, m, train, r, br),
                            {"pretrain_dir": str(source), "pretrain_report_sha256": f.sha256(source / "pretrain_run_report.json"),
                             "encoder_sha256": {arch: job["encoder_sha256"] for arch, job in encoders.items()}, "tasks": list(TASKS), "architectures": list(ARCHITECTURES),
                             "training_roles": ["source"], "evaluation_roles": ["validation"], "encoder_frozen": True, "B_readout": "protocol_history_mean_plus_zero_residual", "confirmatory_result": False})
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, "transfer") as out:
        try:
            report = rt.read_completed(out, "transfer", digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return report
            f.atomic_json(out / "transfer_status.json", {"status": "training_frozen_ABC_heads", "completion_expected": False})
            dataset = SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            require(all(dataset.pools[task] for task in TASKS), "An original source A/B/C pool is empty")
            old_coverage, old_metrics = r.read_csv(ctx.supervised_dir / "validation_coverage.csv"), r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
            try:
                jobs = []
                for architecture in ARCHITECTURES:
                    info = encoders[architecture]
                    rt.check_files(source, {info["encoder_file"]: info["encoder_sha256"]})
                    payload = torch.load(r.inside(source, info["encoder_file"]), map_location="cpu", weights_only=True)
                    require(payload["encoder_digest"] == info["encoder_digest"] and payload["architecture"] == architecture, "Encoder identity changed")
                    for task in TASKS:
                        choose = lambda row: row["architecture"] == architecture and row["checkpoint_selection"] == "fixed_final" and row["task"] == task
                        references = ([row for row in old_coverage if choose(row)], [row for row in old_metrics if choose(row)])
                        jobs.append(train_job(architecture, task, dataset, out, digest, ctx, config["settings"], info, payload, connection, references))
            finally:
                connection.close()
            summary = aggregate(out, jobs, ctx)
            report = {"status": STATUS, "version": VERSION, "config": config, "config_sha256": digest, "pretrain_report_sha256": config["pretrain_report_sha256"],
                      "jobs": jobs, "same_encoder_SHA_reused_for_ABC": True, "same_source_sequence_and_supervision_per_task": True,
                      "encoder_frozen": True, "source_scaler_refitted": False, "training_roles": ["source"], "evaluation_roles": ["validation"],
                      "target_used": False, "confirmatory_result": False, "original_results_modified": False,
                      "strict_original_task_denominator_match": True, "matched_end_to_end_S_vs_P_comparison_performed": False}
            (out / "summary_report.txt").write_text(format_report(report, summary), encoding="utf-8")
            rt.write_completed(out, "transfer", report)
            print(format_report(report, summary), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, "transfer", exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        parser_.exit(1, f"Shared transfer stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
