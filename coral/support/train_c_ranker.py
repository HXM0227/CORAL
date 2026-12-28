#!/usr/bin/env python3
"""Train c ranker."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np

import c_ranker as c
import ridge_encoder as enc
import train_ridge_encoder as prior
import local_encoder as le

control = prior.control
f, b, n, st, rt = prior.f, prior.b, prior.n, prior.st, prior.rt
d, r, train, transfer, m = prior.d, prior.r, prior.train, prior.transfer, control.m
require = rt.require
VERSION = "CORAL-C-structure-experiment"
PREFIX = "c_structure"
STATUS = "complete_C_structure_experiment"


def evaluate(model, task, stage, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
    require(task == "C", "This experiment only evaluates new C heads")
    out = folder / "validation" / stage
    out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=stage))
    path = out / "validation_report.json"
    if path.exists():
        record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
        saved = transfer.verify_validation(folder, record, ctx.archives)
        require(saved["token"] == token and saved["task"] == task and saved["stage"] == stage, "Completed C validation changed")
        return record
    started = time.perf_counter()
    metrics, coverage, vehicle_records = [], [], []
    validators = sorted(vehicle for vehicle, role in ctx.roles.items() if role == "validation")
    model.eval()
    for number, vehicle in enumerate(validators, 1):
        slug = hashlib.sha256(vehicle.encode()).hexdigest()
        file, anchor = out / (slug + ".json"), out / (slug + ".state.json")
        if anchor.exists():
            state = b.read_json(anchor)
            require(state["token"] == token and state["record_sha256"] == f.sha256(file), "C vehicle validation changed")
            result = b.read_json(file)
            require(result["vehicle_id"] == vehicle and result["task"] == "C", "C vehicle identity changed")
            for episode in result["archives"]:
                ctx.archives.verify(episode)
        else:
            counters, episodes, pending = defaultdict(b.new_counter), {}, []
            initial_error, compared_cells, missing_history_cells = 0., 0, 0

            def consume():
                nonlocal pending, initial_error, compared_cells, missing_history_cells
                examples = [item[0] for item in pending]
                inputs, _ = n.collate_examples(examples)
                if stage == "zero":
                    model.head.assert_initial()
                with torch.no_grad():
                    output = model(n.to_device(inputs, ctx.device))
                    prediction = output["c"].cpu().numpy()
                    available = output["prior_available"].cpu().numpy()
                require(np.isfinite(prediction).all(), "Nonfinite C prediction; cannot exclude windows")
                for i, (example, statistical, ranking, row) in enumerate(pending):
                    size = example["inputs"]["x"].shape[1]
                    predicted = prediction[i, :size]
                    positions = example["layout"]["cell"]
                    original = statistical["history_relative_bias"]
                    ready = np.isfinite(original)
                    require(np.array_equal(available[i, positions], ready), "C prior availability differs from original legal history")
                    compared_cells += int(ready.sum())
                    missing_history_cells += int((~ready).sum())
                    if stage == "zero" and ready.any():
                        error = float(np.max(np.abs(predicted[positions][ready] - original[ready])))
                        require(np.allclose(predicted[positions][ready], original[ready], rtol=1e-10, atol=1e-11), "Zero C does not reproduce historical-relative-bias scores")
                        initial_error = max(initial_error, error)
                    m.add_ranking(counters, example, predicted, statistical, ranking, int(row["time_block"]))
                pending = []

            if d.task_fields(vehicle, "C", ctx.qualified):
                for row, episode in d.window_rows(connection, vehicle):
                    if not d.candidate(row, "C"):
                        continue
                    ep, local = ctx.archives.bounded(row, episode)
                    example = n.make_example(ep, local, ctx.scaler, ctx.settings, "C", ctx.qualified.get(vehicle, {}))
                    statistical = m.statistical_predictions(ep, local, ctx.scaler, "C", example)
                    ranking = f.ranking_target(ep, int(local["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"], ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"]) if d.real_count(example) else None
                    pending.append((example, statistical, ranking, local))
                    episodes[episode["file"]] = episode
                    if len(pending) == settings["batch_size"]:
                        consume()
                if pending:
                    consume()
            rows, scores = m.finalize(counters, vehicle, "C", ctx.registered, ctx.scaler)
            transfer.check_reference(rows, scores, [row for row in references[0] if row["vehicle_id"] == vehicle], [row for row in references[1] if row["vehicle_id"] == vehicle])
            result = dict(vehicle_id=vehicle, task="C", coverage=rows, metrics=scores, archives=list(episodes.values()),
                          base_available_real_elements={}, source_center_fallback_real_elements={},
                          initial_maximum_prior_error=initial_error, compared_prior_cells=compared_cells, missing_history_cells=missing_history_cells)
            f.atomic_json(file, result)
            f.atomic_json(anchor, dict(token=token, record_sha256=f.sha256(file)))
        coverage.extend(result["coverage"])
        metrics.extend(result["metrics"])
        vehicle_records.append(dict(record=file.name, record_sha256=f.sha256(file), state=anchor.name, state_sha256=f.sha256(anchor)))
        print(f"{folder.name} {stage} validation {number}/{len(validators)} {vehicle}", flush=True)
    summary = m.summarize(metrics)
    if stage == "zero":
        index = {(row["scope"], row["field"], row["method"]): row for row in summary}
        for key, row in index.items():
            if key[0] == "shared_statistical" and key[2] == "neural":
                reference = index[(key[0], key[1], "history_relative_bias")]
                for metric in ("ndcg", "recall"):
                    a, z = row[metric + "_vehicle_macro"], reference[metric + "_vehicle_macro"]
                    require((a is None) == (z is None) and (a is None or math.isclose(a, z, rel_tol=1e-10, abs_tol=1e-12)), "Zero C ranking differs from strong prior")
    for name, rows in (("validation_summary.csv", summary), ("validation_per_vehicle.csv", metrics), ("validation_coverage.csv", coverage)):
        train.atomic_csv(out / name, rows)
    report = dict(status="complete_shared_task_validation", task="C", stage=stage, token=token, head_sha256=weight_sha,
        encoder_sha256=encoder_sha, strict_original_task_denominator_match=True, registered_validation_vehicles=len(validators),
        score=m.selection_score(summary, "C"), base_available_real_elements={}, source_center_fallback_real_elements={},
        vehicle_records=vehicle_records, elapsed_seconds_this_completed_validation_attempt=time.perf_counter() - started,
        files={name: f.sha256(out / name) for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv")})
    f.atomic_json(path, report)
    return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))


def api(models, arm):
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=enc.load_encoder_payload, encoder_digest=enc.encoder_digest,
        FrozenTaskReadout=lambda encoder, task: c.FrozenCRanker(encoder, models, arm)))
    neural = SimpleNamespace(**dict(vars(n), supervised_loss=c.supervised_loss))
    return le.make_api(transfer, dict(st=shared, n=neural, evaluate=evaluate, ARCHITECTURES=c.ARMS, TASKS=("C",)))


def copy_bound(source, target, expected):
    require(source.is_file() and f.sha256(source) == expected, "Immutable source file changed")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(f.sha256(target) == expected, "Retained artifact changed")
    else:
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, temporary)
        require(f.sha256(temporary) == expected, "Copied artifact SHA mismatch")
        temporary.replace(target)


def retained_inputs(ctx, args, old):
    control.check_code(old["config"])
    require(old["encoder_frozen"] and old["same_encoder_SHA_for_ABC"] and not old["target_used"]
            and old["training_roles"] == ["source"] and old["evaluation_roles"] == ["validation"]
            and not old["source_scaler_refitted"], "A completed source-only Ridge-shared run is required")
    expected = dict(SUPERVISED_report_sha256=f.sha256(ctx.supervised_dir / "run_report.json"), source_manifest_sha256=ctx.SUPERVISED_report["source_manifest_sha256"],
                    scaler_sha256=f.sha256(ctx.scaler_file), input_validation_sha256=f.sha256(ctx.input_validation_file), index_sha256=ctx.index["sha256"])
    require(all(old["config"][key] == value for key, value in expected.items()), "Old/new data or source binding differs")
    info = old["shared_encoder"]
    rt.check_files(args.ridge_shared_dir, {info["encoder_file"]: info["encoder_sha256"]})
    payload = torch.load(r.inside(args.ridge_shared_dir, info["encoder_file"]), map_location="cpu", weights_only=True)
    require(enc.encoder_digest(enc.load_encoder_payload(payload)) == info["encoder_digest"], "Original pure encoder changed")
    jobs = {job["task"]: job for job in old["jobs"] if job["architecture"] == "statistics_neural"}
    require(set(jobs) == {"A", "B", "C"}, "Original A/B/C candidate heads missing")
    heads = {}
    for task, job in jobs.items():
        relative = "statistics_neural_" + task + "/" + job["head_checkpoint"]
        rt.check_files(args.ridge_shared_dir, {relative: job["head_checkpoint_sha256"]})
        head = torch.load(r.inside(args.ridge_shared_dir, relative), map_location="cpu", weights_only=True)
        require(head["config_sha256"] == old["config_sha256"] and head["task"] == task
                and head["architecture"] == "statistics_neural" and head["encoder_sha256"] == info["encoder_sha256"]
                and head["encoder_digest"] == info["encoder_digest"] and head["completed_steps"] == job["completed_optimizer_updates"], "Original task checkpoint binding differs")
        model = enc.FrozenHybridReadout(enc.load_encoder_payload(payload), task, c.models_from_head(head["head"]), True)
        model.head.load_state_dict(head["head"], strict=True)
        require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()), "Nonfinite original head")
        heads[task] = dict(file=relative, sha256=job["head_checkpoint_sha256"], config_sha256=old["config_sha256"], saved=head)
    return info, payload, heads


def retain(out, args, info, heads):
    copy_bound(r.inside(args.ridge_shared_dir, info["encoder_file"]), out / "shared_encoder/encoder.pt", info["encoder_sha256"])
    manifest = dict(encoder=dict(file="shared_encoder/encoder.pt", sha256=info["encoder_sha256"], digest=info["encoder_digest"]), heads={})
    for task in ("A", "B"):
        target = "retained_AB/" + task + "/head.pt"
        copy_bound(r.inside(args.ridge_shared_dir, heads[task]["file"]), out / target, heads[task]["sha256"])
        manifest["heads"][task] = dict(file=target, sha256=heads[task]["sha256"], config_sha256=heads[task]["config_sha256"])
    for filename in ("transfer_summary.csv", "transfer_per_vehicle.csv", "transfer_coverage.csv"):
        copy_bound(args.ridge_shared_dir / filename, out / "reference_tables" / filename, f.sha256(args.ridge_shared_dir / filename))
    return manifest


def comparisons(out, args):
    metrics, summary = r.read_csv(out / "transfer_per_vehicle.csv"), r.read_csv(out / "transfer_summary.csv")
    choose = lambda rows, arm: [dict(row, architecture="paired_C") for row in rows if row["architecture"] == arm and row["stage"] == "final"]
    fields, cars, paired = control.paired_tables(choose(metrics, "prior_contrast"), choose(metrics, "prior_linear"), choose(summary, "prior_contrast"), choose(summary, "prior_linear"))
    for name, rows in (("structure_increment_fields.csv", fields), ("structure_increment_vehicles.csv", cars), ("structure_increment_summary.csv", paired)):
        train.atomic_csv(out / name, rows)
    original = r.read_csv(args.ridge_shared_dir / "transfer_summary.csv")
    all_results = [dict(row, origin="retained_original_AB" if row["task"] in ("A", "B") else "original_C", newly_evaluated=False)
                   for row in original if row["architecture"] == "statistics_neural" and row["stage"] == "final"]
    all_results += [dict(row, origin="new_C", newly_evaluated=True) for row in summary]
    train.atomic_csv(out / "all_task_results.csv", all_results)
    refs = {(row["architecture"], row["stage"], row["scope"], row["field"]): row for row in summary if row["method"] == "history_relative_bias"}
    gaps = []
    for row in summary:
        if row["method"] != "neural" or row["scope"] != "shared_statistical":
            continue
        ref = refs[(row["architecture"], row["stage"], row["scope"], row["field"])]
        for metric in ("ndcg", "recall"):
            a, z = row[metric + "_vehicle_macro"], ref[metric + "_vehicle_macro"]
            gaps.append(dict(architecture=row["architecture"], stage=row["stage"], scope=row["scope"], field=row["field"],
                metric=metric, score=a, strong_reference=z, candidate_benefit=None if a == "" or z == "" else float(a) - float(z)))
    train.atomic_csv(out / "strong_reference_comparison.csv", gaps)
    old_metrics = r.read_csv(args.ridge_shared_dir / "transfer_per_vehicle.csv")
    old_summary = r.read_csv(args.ridge_shared_dir / "transfer_summary.csv")
    a, z = choose(metrics, "prior_contrast"), choose(old_metrics, "statistics_neural")
    z = [row for row in z if row["task"] == "C"]
    z_summary = [row for row in choose(old_summary, "statistics_neural") if row["task"] == "C"]
    old_pair = control.paired_tables(a, z, choose(summary, "prior_contrast"), z_summary)
    for name, rows in zip(("vs_original_C_fields.csv", "vs_original_C_vehicles.csv", "vs_original_C_summary.csv"), old_pair):
        train.atomic_csv(out / name, rows)
    return paired


def format_report(report, summary, paired):
    lines = ["C_STRUCTURE", "config_sha256=" + report["config_sha256"], "source-only C heads; original shared encoder and A/B checkpoint bytes retained"]
    for row in r.read_csv(Path(report["config"]["ridge_shared_dir"]) / "transfer_summary.csv"):
        if row["architecture"] == "statistics_neural" and row["task"] in ("A", "B") and row["stage"] == "final" and row["method"] == "neural" and row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            lines.append("RETAINED " + row["task"] + " normalized_mae " + row["normalized_mae_vehicle_macro"])
    for row in summary:
        if row["method"] == "neural" and row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            for metric in ("ndcg", "recall"):
                lines.append("RESULT " + " ".join(str(x) for x in (row["architecture"], "C", row["stage"], metric, row[metric + "_vehicle_macro"])))
    for row in paired:
        if row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            lines.append("STRUCTURE_INCREMENT " + " ".join(str(row[k]) for k in ("metric", "vehicles_scored", "P_macro", "R_macro", "P_minus_R", "P_better", "R_better", "tied")))
    lines += ["A_B_retrained=False", "shared_encoder_updated=False", "zero_C_reproduces_history_relative_bias=True", "primary_C_fixed_before_validation=prior_contrast", "END_C_STRUCTURE"]
    return "\n".join(lines) + "\n"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "ridge-shared-dir", "output-dir"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--steps", type=int, default=1000)
    result.add_argument("--resume", action="store_true")
    return result


def run(args):
    args.ridge_shared_dir, args.output_dir = args.ridge_shared_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    for path in (args.ridge_shared_dir, Path(__file__).resolve().parent):
        require(args.output_dir != path and path not in args.output_dir.parents and args.output_dir not in path.parents, "Output overlaps retained inputs or code")
    print("Checking completed Ridge-shared run and retaining original A/B...", flush=True)
    old = control.completed_input(args.ridge_shared_dir, "ridge_shared", prior.STATUS)
    for key in ("pretrain_dir", "transfer_dir", "ridge_dir"):
        path = Path(old["config"][key]).expanduser().resolve()
        require(args.output_dir != path and path not in args.output_dir.parents and args.output_dir not in path.parents, "Output overlaps a historical input")
    ctx = rt.preflight(args, require_abc=True)
    info, payload, old_heads = retained_inputs(ctx, args, old)
    models = c.models_from_head(old_heads["C"]["saved"]["head"])
    modules = (sys.modules[__name__], c, enc, prior, le, control, transfer, st, rt, f, b, n, control.p, d, m, train, r, prior.br)
    config = rt.make_config(ctx, args, VERSION, modules, dict(ridge_shared_dir=str(args.ridge_shared_dir),
        original_report_sha256=f.sha256(args.ridge_shared_dir / "ridge_shared_run_report.json"),
        original_config_sha256=old["config_sha256"], encoder_sha256=info["encoder_sha256"],
        retained_AB_sha256={task: old_heads[task]["sha256"] for task in ("A", "B")}, tasks=["C"], architectures=list(c.ARMS),
        primary_C_variant="prior_contrast", hidden_width=c.HIDDEN, encoder_frozen=True, AB_retrained=False,
        loss="original_Huber_on_sigmoid_score_and_unchanged_C_relevance", ranking_output="raw_float64_score;original_tie_rules",
        prior="original_90percent_dense_frame_real_observation_history_relative_bias;missing_input_history_zero_with_flag",
        training_roles=["source"], evaluation_roles=["validation"], confirmatory_result=False))
    for key in control.RUNTIME:
        require(config[key] == old["config"][key], "Old/new C source budget or runtime differs: " + key)
    require(config["settings"]["width"] == 64, "Retained encoder must be D64")
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            report = rt.read_completed(out, PREFIX, digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return report
            f.atomic_json(out / (PREFIX + "_status.json"), dict(status="training_C_only", completion_expected=False))
            manifest = retain(out, args, info, old_heads)
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
            old_logs = r.read_csv(args.ridge_shared_dir / "statistics_neural_C/training_log.csv")
            coverage, metrics = r.read_csv(ctx.supervised_dir / "validation_coverage.csv"), r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
            choose = lambda row: row["architecture"] == "hierarchical" and row["task"] == "C" and row["checkpoint_selection"] == "fixed_final"
            references = ([row for row in coverage if choose(row)], [row for row in metrics if choose(row)])
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
            jobs, costs = [], []
            try:
                for arm in c.ARMS:
                    interface = api(models, arm)
                    dataset.bind("C", old_logs, config["settings"])
                    job = interface.train_job(arm, "C", dataset, out, digest, ctx, config["settings"], dict(info, architecture=arm), payload, connection, references)
                    job.update(initialization="zero_residual_output_and_offset;contrast_hidden_seeded;exact_history_prior", original_AB_retrained=False)
                    folder = out / (arm + "_C")
                    f.atomic_json(folder / "job_report.json", job)
                    state = b.read_json(folder / "state.json")
                    state["job_report_sha256"] = f.sha256(folder / "job_report.json")
                    f.atomic_json(folder / "state.json", state)
                    logs = r.read_csv(folder / "training_log.csv")
                    require(len(logs) == len(old_logs), "C committed source budget differs")
                    for actual, expected in zip(logs, old_logs):
                        control.check_budget(actual, expected)
                    jobs.append(job)
                    costs.append(dict(architecture=arm, trainable_head_parameters=job["trainable_parameter_count"],
                                      head_updates=job["completed_optimizer_updates"], encoder_updates=0, AB_updates=0))
            finally:
                connection.close()
            summary = interface.aggregate(out, jobs, ctx)
            paired = comparisons(out, args)
            candidate = next(job for job in jobs if job["architecture"] == "prior_contrast")
            manifest.update(version=c.VERSION, config_sha256=digest, primary_C_variant="prior_contrast")
            manifest["heads"]["C"] = dict(file="prior_contrast_C/" + candidate["head_checkpoint"],
                sha256=candidate["head_checkpoint_sha256"], config_sha256=digest)
            f.atomic_json(out / "bundle_manifest.json", manifest)
            train.atomic_csv(out / "parameter_counts.csv", costs)
            report = dict(status=STATUS, version=VERSION, config=config, config_sha256=digest, jobs=jobs,
                same_encoder_SHA_for_ABC=True, retained_AB_sha256=config["retained_AB_sha256"], AB_retrained=False,
                source_scaler_refitted=False, source_Ridge_refitted=False, shared_encoder_updated=False,
                primary_C_variant="prior_contrast", primary_result="fixed_final;zero_kept_as_strong_prior_control",
                matched_original_C_source_sequence_and_supervision=True, original_results_modified=False,
                training_roles=["source"], evaluation_roles=["validation"], target_used=False, confirmatory_result=False,
                zero_C_reproduces_history_relative_bias=True, parameter_or_FLOP_matched_arms=False,
                newly_evaluated_tasks=["C"], inherited_original_source_Ridge_budget=old["source_Ridge_prior_budget"],
                full_campaign_resource_measurement_complete=False,
                train_seconds_committed_excluding_validation=sum(job["train_seconds_excluding_validation"] for job in jobs))
            (out / "summary_report.txt").write_text(format_report(report, summary, paired), encoding="utf-8")
            rt.write_completed(out, PREFIX, report)
            print(format_report(report, summary, paired), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


if __name__ == "__main__":
    parser_ = parser()
    try:
        run(parser_.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        parser_.exit(1, f"C-only experiment stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
