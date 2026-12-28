#!/usr/bin/env python3
"""Random frozen control."""


import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import evaluate_tasks as transfer
import shared_runtime as rt
import shared_tasks as st
import preprocess as f
import statistical_baselines as b
import neural_pipeline as n
import training_checks as p
import training_data as d
import task_metrics as m
import train_tasks as train
import ridge_baselines as r
import b_readout as br

VERSION = "CORAL-random-frozen-control"
STATUS = "complete_random_frozen_control"
ARCHITECTURES, TASKS, OVERALL = transfer.ARCHITECTURES, transfer.TASKS, transfer.OVERALL
require = rt.require
BINDINGS = ("SUPERVISED_report_sha256", "source_manifest_sha256", "scaler_sha256", "input_validation_sha256", "index_sha256")
RUNTIME = ("settings", "python", "torch", "numpy", "pandas", "device", "cuda_runtime", "device_name",
           "tf32_matmul", "tf32_cudnn", "deterministic_algorithms", "precision")
BUDGET_KEYS = ("step", "task", "learning_rate", "sample_signature", "real_supervision_elements",
               "supervision_by_field", "source_window_presentations_by_vehicle", "effective_entity_patch_tokens")


def completed_input(folder, prefix, status):
    config = b.read_json(folder / (prefix + "_config.json"))
    report = rt.read_completed(folder, prefix, b.canonical_hash(config), status, repair_status=False)
    require(report is not None and report["config"] == config, "A complete immutable input run is required: " + prefix)
    return report


def check_code(config):
    for name, expected in config["code_sha256"].items():
        path = source_path(name)
        require(path.is_file() and f.sha256(path) == expected, "Frozen dependency code changed: " + name)


def initial_payload(source, report, architecture):
    """Authenticate and strip a full, original zero-update checkpoint."""
    name = architecture + "/checkpoint_000000.pt"
    require(name in report["files"], "Original step-zero checkpoint missing from completed pretraining manifest")
    rt.check_files(source, {name: report["files"][name]})
    saved = torch.load(r.inside(source, name), map_location="cpu", weights_only=True)
    require(saved["config_sha256"] == report["config_sha256"] and saved["architecture"] == architecture
            and type(saved["completed_steps"]) is int and saved["completed_steps"] == 0 and saved["logs"] == []
            and saved["precision"] == "fp32" and saved["training_roles"] == ["source"]
            and saved["supervised_SUPERVISED_weights_loaded"] is False and not saved["optimizer"]["state"],
            "Original checkpoint is not an authenticated fresh step-zero initialization")
    settings = report["config"]["settings"]
    model = n.CoralModel(architecture, settings["width"], settings["layers"], settings["heads"])
    model.load_state_dict(saved["model"], strict=True)
    require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()), "Nonfinite original initialization")
    return {"version": VERSION, "architecture": architecture, "width": settings["width"], "layers": settings["layers"],
            "heads": settings["heads"], "encoder_state": st.encoder_state(model), "encoder_digest": st.encoder_digest(model),
            "origin": "original_pretraining_step_zero", "original_checkpoint_file": name,
            "original_checkpoint_sha256": report["files"][name], "pretrain_config_sha256": report["config_sha256"]}


def export_initial(out, payload, digest):
    folder = out / "initial_encoders" / payload["architecture"]
    folder.mkdir(parents=True, exist_ok=True)
    path, anchor = folder / "encoder.pt", folder / "export_state.json"
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["config_sha256"] == digest and state["original_checkpoint_sha256"] == payload["original_checkpoint_sha256"], "Initial export context changed")
        rt.check_files(folder, {"encoder.pt": state["encoder_sha256"]})
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        require(all(loaded[key] == payload[key] for key in payload if key != "encoder_state"), "Initial export identity changed")
        st.load_encoder_payload(loaded)
    else:
        require(not any((out / (payload["architecture"] + "_" + task) / "state.json").exists() for task in TASKS),
                "Initial export anchor missing after task checkpoints; cannot rebuild")
        p.atomic_torch(path, payload)
        st.load_encoder_payload(torch.load(path, map_location="cpu", weights_only=True))
        f.atomic_json(anchor, {"config_sha256": digest, "original_checkpoint_sha256": payload["original_checkpoint_sha256"], "encoder_sha256": f.sha256(path)})
    return {"architecture": payload["architecture"], "encoder_file": path.relative_to(out).as_posix(),
            "encoder_sha256": f.sha256(path), "encoder_digest": payload["encoder_digest"],
            "original_checkpoint_file": payload["original_checkpoint_file"], "original_checkpoint_sha256": payload["original_checkpoint_sha256"]}


def budget_value(row, key):
    if key in ("supervision_by_field", "source_window_presentations_by_vehicle"):
        return json.loads(row[key]) if isinstance(row[key], str) else row[key]
    if key in ("step", "real_supervision_elements", "effective_entity_patch_tokens"):
        return int(row[key])
    return float(row[key]) if key == "learning_rate" else row[key]


def check_budget(actual, expected):
    require(all(budget_value(actual, key) == budget_value(expected, key) for key in BUDGET_KEYS),
            "P/R source sequence, supervision, tokens or learning rate differs at step " + str(actual["step"]))


class MatchedSourceData(transfer.SourceData):
    """Refuse a different source batch before the corresponding optimizer update."""
    def bind(self, task, logs, settings):
        self.task, self.logs, self.train_settings = task, logs, settings

    def sample(self, task, ordinal, batch_size):
        settings = self.train_settings
        step, micro = divmod(ordinal, settings["accumulation"])
        require(task == self.task and batch_size == settings["batch_size"] and step < len(self.logs), "Unmatched source sampling request")
        if micro == 0:
            self.order, self.fields, self.cars, self.elements, self.tokens = [], Counter(), Counter(), 0, 0
        examples = super().sample(task, ordinal, batch_size)
        require(len(examples) == batch_size, "Source microbatch size changed")
        for example in examples:
            vehicle, window = example["audit"]["vehicle_id"], example["audit"]["window_id"]
            self.order.append((vehicle, window)); self.cars[vehicle] += 1
            self.elements += d.real_count(example)
            if task == "C":
                self.fields["low_voltage_ranking"] += int(example["targets"]["c_mask"].sum())
            else:
                mask, ids = example["targets"][task.lower() + "_mask"], example["targets"]["field_index"]
                if task == "A":
                    ids = ids[None].expand(mask.shape[0], -1, -1)
                for field in torch.unique(ids[mask]):
                    self.fields[n.FIELDS[int(field)]] += int((mask & (ids == field)).sum())
        self.tokens += train.effective_tokens(st.collate(examples)[0])
        if micro + 1 == settings["accumulation"]:
            check_budget({"step": step + 1, "task": task, "sample_signature": b.canonical_hash(self.order),
                "learning_rate": train.learning_rate(step + 1, settings["steps"], settings["learning_rate"], settings["warmup_fraction"]),
                "real_supervision_elements": self.elements, "supervision_by_field": dict(self.fields),
                "source_window_presentations_by_vehicle": dict(self.cars), "effective_entity_patch_tokens": self.tokens}, self.logs[step])
        return examples


def keyed(rows, keys):
    result = {tuple(row[key] for key in keys): row for row in rows}
    require(len(rows) == len(result), "Duplicate comparison identity")
    return result


def same_coverage(left, right, keys):
    old, new = keyed(left, keys), keyed(right, keys)
    require(set(old) == set(new), "P/R full coverage grid differs")
    for key, row in old.items():
        require(all(int(row[name]) == int(new[key][name]) for name in r.DENOMINATORS)
                and all(f.truth(row[name]) == f.truth(new[key][name]) for name in ("original_label_qualified", "common_qualified")),
                "P/R denominator or qualification differs: " + str(key))
    return old, new


def paired_tables(p_rows, r_rows, p_summary, r_summary):
    keys = ("architecture", "task", "stage", "scope", "field", "vehicle_id", "method")
    old, new = same_coverage(p_rows, r_rows, keys)
    fields, vehicle_fields = [], defaultdict(list)
    for key, left in old.items():
        right = new[key]
        metrics = ("ndcg", "recall") if left["task"] == "C" else ("normalized_mae",)
        for metric in metrics:
            a = None if left[metric] == "" else float(left[metric])
            z = None if right[metric] == "" else float(right[metric])
            require((a is None) == (z is None) and all(value is None or math.isfinite(value) for value in (a, z)), "P/R metric availability differs or is nonfinite")
            if left["method"] != "neural":
                require(a is None or math.isclose(a, z, rel_tol=1e-9, abs_tol=1e-9), "P/R statistical baseline differs")
                continue
            eligible = f.truth(left["common_qualified"])
            require(not eligible or a is not None, "A qualified vehicle field has no score")
            row = {name: left[name] for name in keys if name != "method"}
            difference = a - z if a is not None else None
            row.update(metric=metric, common_qualified=eligible, P=a, R=z, P_minus_R=difference,
                       P_benefit=(-difference if metric == "normalized_mae" else difference) if difference is not None else None)
            fields.append(row)
            if eligible:
                group = tuple(left[name] for name in ("architecture", "task", "stage", "scope", "vehicle_id")) + (metric,)
                vehicle_fields[group].append(row)
    vehicles = []
    for key, rows in sorted(vehicle_fields.items()):
        row = dict(zip(("architecture", "task", "stage", "scope", "vehicle_id", "metric"), key))
        a, z = float(np.mean([x["P"] for x in rows])), float(np.mean([x["R"] for x in rows]))
        row.update(field=OVERALL, common_qualified=True, qualified_fields=len(rows), P=a, R=z, P_minus_R=a-z,
                   P_benefit=z-a if row["metric"] == "normalized_mae" else a-z)
        vehicles.append(row)
    grouped = defaultdict(list)
    for row in fields + vehicles:
        if row["common_qualified"]:
            grouped[tuple(row[name] for name in ("architecture", "task", "stage", "scope", "field", "metric"))].append(row)
    summary = []
    summary_keys = ("architecture", "task", "stage", "scope", "field", "method")
    p_index, r_index = keyed(p_summary, summary_keys), keyed(r_summary, summary_keys)
    require(set(p_index) == set(r_index), "P/R summary grid differs")
    for key, rows in sorted(grouped.items()):
        row = dict(zip(("architecture", "task", "stage", "scope", "field", "metric"), key))
        a, z = float(np.mean([x["P"] for x in rows])), float(np.mean([x["R"] for x in rows]))
        identity = key[:-1] + ("neural",)
        for index, value in ((p_index, a), (r_index, z)):
            source = index[identity]
            require(int(source["vehicles_scored"]) == len(rows) and math.isclose(float(source[row["metric"] + "_vehicle_macro"]), value, rel_tol=1e-12, abs_tol=1e-12), "Stored macro differs from paired vehicles")
        row.update(vehicles_scored=len(rows), P_macro=a, R_macro=z, P_minus_R=a-z,
                   median_vehicle_P_minus_R=float(np.median([x["P_minus_R"] for x in rows])),
                   P_better=sum(x["P_benefit"] > 0 for x in rows), R_better=sum(x["P_benefit"] < 0 for x in rows),
                   tied=sum(x["P_benefit"] == 0 for x in rows))
        summary.append(row)
    require(summary and vehicles, "No qualified matched validation vehicles")
    return fields, vehicles, summary


def compare(out, reference, jobs, p_jobs, settings, ridge):
    budgets = []
    for job in jobs:
        identity = (job["architecture"], job["task"])
        old = p_jobs[identity]
        require(all(job[key] == old[key] for key in ("unique_source_vehicles", "unique_source_windows", "trainable_parameter_count", "initialization", "completed_optimizer_updates")), "P/R source pool, head or update count differs")
        initial_p, initial_r = (torch.load(folder / ("%s_%s" % identity) / "head_000000.pt", map_location="cpu", weights_only=True) for folder in (reference, out))
        require(set(initial_p["head"]) == set(initial_r["head"])
                and all(torch.equal(value, initial_r["head"][key]) and torch.count_nonzero(value).item() == 0 for key, value in initial_p["head"].items())
                and initial_p["optimizer"] == initial_r["optimizer"], "P/R initial task heads or optimizer differ")
        current = r.read_csv(out / ("%s_%s" % identity) / "training_log.csv")
        previous = r.read_csv(reference / ("%s_%s" % identity) / "training_log.csv")
        require(len(current) == len(previous) == settings["steps"], "P/R update inventory differs")
        for actual, expected in zip(current, previous):
            check_budget(actual, expected)
        budgets.append({"architecture": identity[0], "task": identity[1], "updates": len(current),
                        "unique_source_vehicles": job["unique_source_vehicles"], "unique_source_windows": job["unique_source_windows"],
                        "window_presentations": sum(sum(budget_value(row, "source_window_presentations_by_vehicle").values()) for row in current),
                        "real_supervision_elements": sum(int(row["real_supervision_elements"]) for row in current),
                        "matched_sequence_and_budget_sha256": b.canonical_hash([[budget_value(row, key) for key in BUDGET_KEYS] for row in current])})
    coverage_keys = ("architecture", "task", "stage", "scope", "field", "vehicle_id")
    p_coverage = r.read_csv(reference / "transfer_coverage.csv")
    r_coverage = r.read_csv(out / "transfer_coverage.csv")
    old, new = same_coverage(p_coverage, r_coverage, coverage_keys)
    for key in old:
        for name in ("method_windows", "method_elements"):
            require(json.loads(old[key][name]) == json.loads(new[key][name]), "P/R method coverage differs")
    p_metrics, r_metrics = (r.read_csv(folder / "transfer_per_vehicle.csv") for folder in (reference, out))
    p_summary, r_summary = (r.read_csv(folder / "transfer_summary.csv") for folder in (reference, out))
    fields, vehicles, summary = paired_tables(p_metrics, r_metrics, p_summary, r_summary)
    baselines = [dict(row, origin="P_and_R_same_window_statistics") for row in p_summary if row["stage"] == "final" and row["method"] != "neural"]
    if ridge is not None:
        coverage = r.read_csv(ridge / "ridge_coverage.csv")
        for architecture in ARCHITECTURES:
            match = [row for row in p_coverage if row["architecture"] == architecture and row["stage"] == "final" and row["task"] in ("A", "B")]
            same_coverage(match, coverage, ("task", "scope", "field", "vehicle_id"))
        baselines += [dict(row, architecture="shared", stage="final", origin="completed_Ridge_reference") for row in r.read_csv(ridge / "ridge_summary.csv") if row["method"] == "ridge"]
    for name, rows in (("comparison_summary.csv", summary), ("comparison_per_vehicle.csv", vehicles),
                       ("comparison_per_vehicle_field.csv", fields), ("reference_baselines.csv", baselines)):
        train.atomic_csv(out / name, rows)
    f.atomic_json(out / "matched_source_budgets.json", {"per_step_checks_passed": True, "jobs": budgets})
    return summary, budgets


def format_report(report, summary):
    lines = ["RANDOM_FROZEN_CONTROL", "config_sha256=" + report["config_sha256"],
             "P_transfer_report_sha256=" + report["config"]["transfer_report_sha256"],
             "development P=pretrained_frozen R=original_random_frozen; positive P_benefit favors pretraining",
             "architecture task metric vehicles P_macro R_macro P_minus_R median_vehicle_P_minus_R P_better R_better tied"]
    for row in summary:
        if row["stage"] == "final" and row["scope"] == "all_real" and row["field"] == OVERALL:
            lines.append(" ".join(str(row[key]) for key in ("architecture", "task", "metric", "vehicles_scored", "P_macro", "R_macro", "P_minus_R", "median_vehicle_P_minus_R", "P_better", "R_better", "tied")))
    for info in report["initial_encoders"]:
        lines.append("initial_encoder " + " ".join(str(info[key]) for key in ("architecture", "original_checkpoint_sha256", "encoder_sha256", "encoder_digest")))
    lines += ["same_source_sequence_and_real_supervision_budget_verified=True", "full_original_denominators_and_statistics_verified=True",
              "encoder_unchanged_for_all_six_heads=True", "Ridge_reference_included=" + str(report["config"]["ridge_dir"] is not None),
              "random_frozen_is_not_end_to_end_supervised_S=True", "END_RANDOM_FROZEN_CONTROL"]
    return "\n".join(lines) + "\n"


def parser():
    result = transfer.parser()
    result.description = __doc__
    result.add_argument("--transfer-dir", type=Path, required=True, help="Completed original pretrained frozen ABC transfer (P)")
    result.add_argument("--ridge-dir", type=Path, help="Optional completed Ridge reference; no Ridge retraining")
    return result


def run(args):
    reference = args.transfer_dir.expanduser().resolve()
    ridge = args.ridge_dir.expanduser().resolve() if args.ridge_dir is not None else None
    output = args.output_dir.expanduser().resolve()
    for protected in (reference, ridge):
        if protected is not None:
            require(output != protected and protected not in output.parents and output not in protected.parents, "Output overlaps a frozen comparison input")
    ctx = rt.preflight(args, require_abc=True)
    source = args.pretrain_dir.expanduser().resolve()
    pretrain = completed_input(source, "pretrain", "complete_shared_pretraining")
    pretrained = completed_input(reference, "transfer", transfer.STATUS)
    require(pretrain["training_roles"] == ["source"] and not pretrain["target_used"] and not pretrain["validation_used"]
            and not pretrain["supervised_SUPERVISED_initialization"] and pretrained["encoder_frozen"]
            and pretrained["training_roles"] == ["source"] and pretrained["evaluation_roles"] == ["validation"]
            and not pretrained["target_used"] and not pretrained["confirmatory_result"], "Input experiment roles or initialization differ")
    check_code(pretrain["config"]); check_code(pretrained["config"])
    require(pretrained["config"]["pretrain_dir"] == str(source)
            and pretrained["pretrain_report_sha256"] == pretrained["config"]["pretrain_report_sha256"] == f.sha256(source / "pretrain_run_report.json"), "P references a different pretraining run")
    payloads = {arch: initial_payload(source, pretrain, arch) for arch in ARCHITECTURES}
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], transfer, st, rt, f, b, n, p, d, m, train, r, br),
        {"pretrain_dir": str(source), "pretrain_report_sha256": f.sha256(source / "pretrain_run_report.json"),
         "transfer_dir": str(reference), "transfer_report_sha256": f.sha256(reference / "transfer_run_report.json"),
         "initial_checkpoint_sha256": {arch: value["original_checkpoint_sha256"] for arch, value in payloads.items()},
         "initial_encoder_digest": {arch: value["encoder_digest"] for arch, value in payloads.items()},
         "ridge_dir": str(ridge) if ridge is not None else None, "ridge_report_sha256": None,
         "architectures": list(ARCHITECTURES), "tasks": list(TASKS), "encoder_frozen": True,
         "training_roles": ["source"], "evaluation_roles": ["validation"], "confirmatory_result": False,
         "B_readout": "protocol_history_mean_plus_zero_residual", "primary_result": "fixed_final_update_checkpoint"})
    for key in BINDINGS:
        require(pretrain["config"][key] == pretrained["config"][key] == config[key], "P/R data/source binding differs: " + key)
    for key in RUNTIME:
        require(pretrained["config"][key] == config[key], "P/R runtime or training setting differs: " + key)
    require(all(pretrain["config"]["settings"][key] == config["settings"][key] for key in ("width", "layers", "heads", "seed")), "Random and pretrained encoder capacity or seed differs")
    if ridge is not None:
        ridge_report = completed_input(ridge, "ridge", "complete_ridge_development")
        check_code(ridge_report["config"])
        require(ridge_report["training_roles"] == ["source"] and not ridge_report["target_used"] and not ridge_report["source_scaler_refitted"], "Ridge role or scaler differs")
        for key in BINDINGS:
            require(ridge_report["config"][key] == config[key], "Ridge input binding differs: " + key)
        config["ridge_report_sha256"] = f.sha256(ridge / "ridge_run_report.json")
    encoders = {job["architecture"]: job for job in pretrain["jobs"]}
    require(len(pretrain["jobs"]) == len(encoders) == 2 and set(encoders) == set(ARCHITECTURES), "P encoder inventory differs")
    p_jobs = keyed(pretrained["jobs"], ("architecture", "task"))
    require(set(p_jobs) == {(arch, task) for arch in ARCHITECTURES for task in TASKS}, "P six-task inventory differs")
    for (arch, task), job in p_jobs.items():
        verified, _, _ = transfer.verify_job(reference / (arch + "_" + task), pretrained["config_sha256"], args.steps, encoders[arch], ctx)
        require(verified == job, "P job differs from completed report")
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, "control") as out:
        try:
            report = rt.read_completed(out, "control", digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return report
            f.atomic_json(out / "control_status.json", {"status": "training_matched_random_frozen_heads", "completion_expected": False})
            initial_encoders = {arch: export_initial(out, payload, digest) for arch, payload in payloads.items()}
            dataset = MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            old_coverage, old_metrics = r.read_csv(ctx.supervised_dir / "validation_coverage.csv"), r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
            try:
                jobs = []
                for arch in ARCHITECTURES:
                    for task in TASKS:
                        dataset.bind(task, r.read_csv(reference / (arch + "_" + task) / "training_log.csv"), config["settings"])
                        choose = lambda row: row["architecture"] == arch and row["checkpoint_selection"] == "fixed_final" and row["task"] == task
                        references = ([row for row in old_coverage if choose(row)], [row for row in old_metrics if choose(row)])
                        jobs.append(transfer.train_job(arch, task, dataset, out, digest, ctx, config["settings"], initial_encoders[arch], payloads[arch], connection, references))
            finally:
                connection.close()
            transfer.aggregate(out, jobs, ctx)
            summary, budgets = compare(out, reference, jobs, p_jobs, config["settings"], ridge)
            report = {"status": STATUS, "version": VERSION, "config": config, "config_sha256": digest, "jobs": jobs,
                      "initial_encoders": list(initial_encoders.values()), "matched_source_budgets": budgets,
                      "encoder_frozen": True, "training_roles": ["source"], "evaluation_roles": ["validation"],
                      "target_used": False, "confirmatory_result": False, "source_scaler_refitted": False, "original_results_modified": False,
                      "same_encoder_SHA_reused_for_ABC": True, "same_P_R_source_sequence_and_real_supervision": True,
                      "strict_original_task_denominator_match": True, "matched_end_to_end_S_vs_P_comparison_performed": False}
            (out / "summary_report.txt").write_text(format_report(report, summary), encoding="utf-8")
            rt.write_completed(out, "control", report)
            print(format_report(report, summary), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, "control", exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        parser_.exit(1, f"Random frozen control stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
