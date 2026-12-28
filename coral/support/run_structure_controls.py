#!/usr/bin/env python3
"""Run structure controls."""
import sys
sys.dont_write_bytecode = True

import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import torch

import check_flat_reuse as reuse
import structure_results as results
import run_seed_controls as seeds
import run_temporal_controls as temporal

f, b, r, rt, st, control, enc = reuse.f, reuse.b, reuse.r, reuse.rt, reuse.st, reuse.control, reuse.enc
train, transfer, d, n = control.train, control.transfer, control.d, control.n
bounded_stage = temporal.stage
copy_bound = bounded_stage.previous.old_c.copy_bound
require = rt.require
VERSION, PREFIX, STATUS = results.VERSION, results.PREFIX, results.STATUS


def authenticate(args):
    compatibility = reuse.inspect(args)
    require(compatibility["can_reuse_for_matched_run"], "Reuse compatibility/environment changed; inspect the reuse report")
    ctx = rt.preflight(args, require_abc=True)
    abc = b.read_json(args.temporal_control_dir / "temporal_control_run_report.json")
    current = b.read_json(args.c_seed_controls_dir / "c_seed_controls_run_report.json")
    pretrain = b.read_json(args.pretrain_dir / "pretrain_run_report.json")
    ab = reuse.completed(args.seed_controls_dir, "seed_controls", seeds.STATUS, abc["config"]["inherited_AB_config_sha256"])
    hybrid = reuse.completed(args.ridge_shared_dir, "ridge_shared", seeds.hybrid.STATUS)
    bounded = reuse.completed(args.bounded_dir, "c_bounded", reuse.bounded.STATUS, current["config"]["inherited_bounded_config_sha256"])
    for file, expected in ((args.seed_controls_dir / "seed_controls_run_report.json", abc["config"]["original_AB_report_sha256"]),
                           (args.ridge_shared_dir / "ridge_shared_run_report.json", ab["config"]["original_ridge_report_sha256"]),
                           (args.pretrain_dir / "pretrain_run_report.json", ab["config"]["original_pretrain_report_sha256"]),
                           (args.bounded_dir / "c_bounded_run_report.json", current["config"]["bounded_report_sha256"])):
        require(f.sha256(file) == expected, "Original source run binding changed: " + file.name)
    actual = dict(SUPERVISED_report_sha256=f.sha256(ctx.supervised_dir / "run_report.json"),
                  source_manifest_sha256=ctx.SUPERVISED_report["source_manifest_sha256"], scaler_sha256=f.sha256(ctx.scaler_file),
                  input_validation_sha256=f.sha256(ctx.input_validation_file), index_sha256=ctx.index["sha256"])
    for report in (pretrain, abc, current, ab, hybrid, bounded):
        require(all(report["config"][k] == v for k, v in actual.items()), "Source/data/protocol differs")
    runs, info, heads, initials, logs = [], {}, {}, {}, {}
    for arm in ("P", "R"):
        payload, identity, archive_heads = reuse.current_heads(args.c_seed_controls_dir, current, arm)
        info[arm] = dict(encoder_file=args.c_seed_controls_dir / "seed_17" / arm / "encoder.pt",
                         encoder_sha256=identity["sha256"], encoder_digest=identity["digest"], payload=payload)
        for task in ("A", "B", "C"):
            expected = archive_heads[task]
            root = args.bounded_dir if task == "C" else (args.ridge_shared_dir if arm == "P" else args.seed_controls_dir / "seed_17/R")
            architecture = expected["saved"]["architecture"]
            folder = root / (architecture+"_"+task)
            job, saved, _ = transfer.verify_job(folder, expected["saved"]["config_sha256"],
                abc["config"]["settings"]["steps"], identity_for(info[arm]), ctx)
            require(job is not None and job["head_checkpoint_sha256"] == expected["sha256"], "Original H task incomplete/different")
            reuse.equal_state(saved["head"], expected["saved"]["head"], "Original H head differs from snapshot")
            entry = next(e for e in abc["jobs"] if e["seed"] == 17 and e["arm"] == arm and e["job"]["task"] == task)
            require(job == entry["job"], "Original H job differs from completed ABC control")
            initial = torch.load(folder / "head_000000.pt", map_location="cpu", weights_only=True)
            source_log = r.read_csv(folder / "training_log.csv")
            require(len(source_log) == abc["config"]["settings"]["steps"], "Original task update count differs")
            fingerprint = budget_signature(source_log)
            require(fingerprint == compatibility["source_sequence_budget_sha256"][task], "Original source log fingerprint differs")
            heads[(arm, task)], initials[(arm, task)], logs[(arm, task)] = expected, initial, source_log
            runs.append(dict(backbone="H", arm=arm, root=root, job=job, reused=True))
    for task in ("A", "B", "C"):
        require(initials[("P", task)]["optimizer"] == initials[("R", task)]["optimizer"], "H P/R initial optimizers differ")
        reuse.equal_state(initials[("P", task)]["head"], initials[("R", task)]["head"], "H P/R initial heads differ")
        seeds.source_log_check(logs[("P", task)], logs[("R", task)])
    return ctx, abc, current, pretrain, compatibility, runs, info, heads, initials, logs


def identity_for(info):
    return dict(encoder_sha256=info["encoder_sha256"], encoder_digest=info["encoder_digest"])


def budget_signature(logs):
    return b.canonical_hash([[control.budget_value(row, k) for k in control.BUDGET_KEYS] for row in logs])


def reuse_zero(source, initial, model, task, weight_sha, encoder_sha, folder, digest, ctx):
    require(all(not bool(torch.count_nonzero(p)) for p in model.head.parameters()), "Zero-stage head is not zero")
    saved = torch.load(folder / "head_000000.pt", map_location="cpu", weights_only=True)
    require(saved["optimizer"] == initial["optimizer"], "New head optimizer differs before training")
    reuse.equal_state(saved["head"], initial["head"], "New zero checkpoint differs before training")
    original = source / "validation/zero/validation_report.json"
    reference = transfer.verify_validation(source, dict(path=original.relative_to(source).as_posix(), sha256=f.sha256(original)), ctx.archives)
    require(reference["task"] == task and reference["stage"] == "zero"
            and reference["head_sha256"] == f.sha256(source / "head_000000.pt"), "Original zero-stage binding differs")
    out = folder / "validation/zero"
    out.mkdir(parents=True, exist_ok=True)
    token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage="zero"))
    path = out / "validation_report.json"
    if path.exists():
        record = dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))
        report = transfer.verify_validation(folder, record, ctx.archives)
        require(report["token"] == token and report["zero_result_reused"] is True, "New zero reuse context differs")
        return record
    files = {name: reference["files"][name] for name in ("validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv")}
    for name, sha in files.items():
        copy_bound(original.parent / name, out / name, sha)
    records = []
    for item in reference["vehicle_records"]:
        copy_bound(original.parent / item["record"], out / item["record"], item["record_sha256"])
        state = b.read_json(original.parent / item["state"])
        state["token"] = token
        f.atomic_json(out / item["state"], state)
        records.append(dict(item, state_sha256=f.sha256(out / item["state"])))
    report = dict(reference, token=token, head_sha256=weight_sha, encoder_sha256=encoder_sha, vehicle_records=records, files=files,
        zero_result_reused=True, actual_model_forward_at_zero=False, newly_evaluated=False,
        original_validation_report_sha256=f.sha256(original), elapsed_seconds_this_completed_validation_attempt=0.)
    f.atomic_json(path, report)
    return dict(path=path.relative_to(folder).as_posix(), sha256=f.sha256(path))


def task_api(task, models, budget, source, initial, examples):
    def factory(encoder, requested):
        require(requested == task, "Unexpected new task")
        model = (reuse.bounded.FrozenBoundedCRanker(encoder, models, budget) if task == "C" else
                 seeds.hybrid.make_readout(encoder, task, models, "statistics_neural"))
        reuse.equal_state(model.head.state_dict(), initial["head"], "Fresh head or source normalization differs")
        return model

    def evaluate(model, requested, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        require(requested == task, "Unexpected evaluation task")
        out = folder / "validation" / phase
        out.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=phase))
        if task == "C":
            bounded_stage.previous.probe_record(out / "source_probe.json", model, examples, token)
        else:
            temporal.ab_probe(out / "source_probe.json", model, examples, token)
        if phase == "zero":
            record = reuse_zero(source, initial, model, task, weight_sha, encoder_sha, folder, digest, ctx)
        else:
            require(phase == "final", "Only fixed-final validation allowed")
            original = bounded_stage.previous.old_c.evaluate if task == "C" else seeds.hybrid.evaluate
            record = original(model, task, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references)
        path = folder / record["path"]
        report = b.read_json(path)
        report["files"].update({name: f.sha256(out / name) for name in ("source_probe.json", "source_probe_state.json")})
        f.atomic_json(path, report)
        return dict(path=record["path"], sha256=f.sha256(path))

    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=enc.load_encoder_payload, encoder_digest=enc.encoder_digest, FrozenTaskReadout=factory))
    overrides = dict(st=shared, evaluate=evaluate, TASKS=(task,), ARCHITECTURES=("statistics_neural", "bounded_pretrained", "bounded_random"))
    if task == "C":
        overrides["n"] = SimpleNamespace(**dict(vars(n), supervised_loss=bounded_stage.previous.rank.supervised_loss))
    return seeds.le.make_api(transfer, overrides)


def archive(out, runs, info, digest, budget):
    alignment = []
    for backbone in ("H", "F"):
        for arm in ("P", "R"):
            folder = out / backbone / arm
            folder.mkdir(parents=True, exist_ok=True)
            identity = info[(backbone, arm)]
            copy_bound(identity["encoder_file"], folder / "encoder.pt", identity["encoder_sha256"])
            heads = {}
            for task in ("A", "B", "C"):
                entry = next(e for e in runs if e["backbone"] == backbone and e["arm"] == arm and e["job"]["task"] == task)
                job = entry["job"]
                source = Path(entry["root"]) / (job["architecture"]+"_"+task) / job["head_checkpoint"]
                target = folder / "heads" / task / "head.pt"
                copy_bound(source, target, job["head_checkpoint_sha256"])
                saved = torch.load(source, map_location="cpu", weights_only=True)
                heads[task] = dict(file=target.relative_to(folder).as_posix(), sha256=job["head_checkpoint_sha256"],
                                   config_sha256=saved["config_sha256"], architecture=saved["architecture"])
            manifest = dict(parent_config_sha256=digest, backbone=backbone, arm=arm, training_seed=17, pair_budget=budget,
                encoder=dict(file="encoder.pt", sha256=identity["encoder_sha256"], digest=identity["encoder_digest"]), heads=heads)
            f.atomic_json(folder / "abc_manifest.json", manifest)
            alignment.append(dict(backbone=backbone, arm=arm, encoder_sha256=identity["encoder_sha256"], encoder_digest=identity["encoder_digest"],
                A_head_sha256=heads["A"]["sha256"], B_head_sha256=heads["B"]["sha256"], C_head_sha256=heads["C"]["sha256"],
                ABC_same_encoder=True, source_normalization_identical=True))
    train.atomic_csv(out / "ABC_encoder_alignment.csv", alignment)


def run(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    protected = [Path(__file__).resolve().parent] + [v if v.is_dir() else v.parent for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"]
    require(all(args.output_dir != p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected), "Output overlaps protected inputs/code")
    ctx, abc, current, pretrain, compatible, runs, inherited_info, heads, initials, logs = authenticate(args)
    args.steps = abc["config"]["settings"]["steps"]
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], results, reuse), dict(training_seed=17, tasks=["A", "B", "C"],
        pretrain_dir=str(args.pretrain_dir), c_seed_controls_dir=str(args.c_seed_controls_dir), temporal_control_dir=str(args.temporal_control_dir),
        ridge_shared_dir=str(args.ridge_shared_dir), seed_controls_dir=str(args.seed_controls_dir), bounded_dir=str(args.bounded_dir),
        pretrain_report_sha256=f.sha256(args.pretrain_dir / "pretrain_run_report.json"),
        original_ABC_report_sha256=f.sha256(args.temporal_control_dir / "temporal_control_run_report.json"),
        source_pair_budget=current["source_pair_budget"], old_flat_pretrained_sha256=args.expected_flat_sha,
        new_flat_heads=6, new_pretrain_updates=0, new_H_updates=0, new_S_updates=0,
        source_order="fixed_original_per_task", source_scale_refitted=False, source_Ridge_refitted=False, original_ABC_unchanged=True,
        training_roles=["source"], evaluation_roles=["validation"], confirmatory_result=False,
        bootstrap="20000_vehicle_percentile_seed20261029_conditional_seed17;no_multiple_comparison_correction"))
    config["code_sha256"].update(abc["config"]["code_sha256"])
    for key in control.RUNTIME:
        require(config[key] == abc["config"][key], "Current candidate runtime/budget differs: " + key)
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
            if done is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return done
            f.atomic_json(out / (PREFIX+"_status.json"), dict(status="training_six_flat_heads", completion_expected=False))
            f.atomic_json(out / "reuse_compatibility.json", compatible)
            copy_bound(args.c_seed_controls_dir / "source_scale.json", out / "source_scale.json", current["inherited_source_scale_sha256"])
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                                               ctx.train_settings["example_cache_mib"]*2**20)
            examples = {task: temporal.fixed_examples(dataset, task) for task in ("A", "B", "C")}
            covers, metrics = r.read_csv(ctx.supervised_dir / "validation_coverage.csv"), r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
            references = {task: ([x for x in covers if x["architecture"] == "hierarchical" and x["task"] == task and x["checkpoint_selection"] == "fixed_final"],
                                 [x for x in metrics if x["architecture"] == "hierarchical" and x["task"] == task and x["checkpoint_selection"] == "fixed_final"])
                          for task in ("A", "B", "C")}
            info = {("H", arm): value for arm, value in inherited_info.items()}
            flat_payloads = dict(P=torch.load(args.pretrain_dir / "flat/encoder.pt", map_location="cpu", weights_only=True),
                                 R=control.initial_payload(args.pretrain_dir, pretrain, "flat"))
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro", uri=True)
            try:
                for arm in ("P", "R"):
                    folder = out / "F" / arm
                    identity, payload = seeds.encoder_export(folder, flat_payloads[arm], digest)
                    info[("F", arm)] = dict(identity, encoder_file=folder / "encoder.pt")
                    for task in ("A", "B", "C"):
                        original = next(e for e in runs if e["backbone"] == "H" and e["arm"] == arm and e["job"]["task"] == task)
                        source = Path(original["root"]) / (original["job"]["architecture"]+"_"+task)
                        priors = reuse.ranker.models_from_head(heads[(arm, task)]["saved"]["head"])
                        api = task_api(task, priors, current["source_pair_budget"], source, initials[(arm, task)], examples[task])
                        dataset.bind(task, logs[(arm, task)], config["settings"])
                        architecture = ("bounded_pretrained" if arm == "P" else "bounded_random") if task == "C" else "statistics_neural"
                        job = api.train_job(architecture, task, dataset, folder, digest, ctx, config["settings"], identity, payload, connection, references[task])
                        runs.append(dict(backbone="F", arm=arm, root=folder, job=job, reused=False))
            finally:
                connection.close()
            budgets, ledger, usage, probe_rows = [], [], [], []
            for entry in runs:
                job, task, arm = entry["job"], entry["job"]["task"], entry["arm"]
                folder = Path(entry["root"]) / (job["architecture"]+"_"+task)
                actual = r.read_csv(folder / "training_log.csv")
                seeds.source_log_check(actual, logs[(arm, task)])
                require(job["completed_optimizer_updates"] == args.steps and job["trainable_parameter_count"] == {"A": 4722, "B": 2447, "C": 395}[task], "Head capacity/budget differs")
                budgets.append(dict(backbone=entry["backbone"], arm=arm, task=task, reused=entry["reused"],
                    updates=len(actual), parameters=job["trainable_parameter_count"], source_sequence_budget_sha256=budget_signature(actual)))
                validation_seconds = probe_seconds = 0.
                for phase, record in job["evaluations"].items():
                    report = transfer.verify_validation(folder, record, ctx.archives)
                    if not entry["reused"]:
                        validation_seconds += report["elapsed_seconds_this_completed_validation_attempt"]
                        probe = b.read_json((folder / record["path"]).parent / "source_probe.json")
                        probe_seconds += probe["elapsed_seconds_this_completed_probe"]
                        norm = probe["source_neural_weight_norm"] if task == "C" else probe["temporal_weight_norm"]
                        change = probe["maximum_latent_zero_score_change"] if task == "C" else probe["maximum_latent_zero_output_change"]
                        usage.append(dict(backbone="F", arm=arm, task=task, phase=phase, temporal_weight_norm=norm,
                            maximum_latent_zero_output_change=change, shared_state_dependence_on_fixed_source=norm > 0 and change > 1e-12))
                        probe_rows.extend(dict(row, backbone="F", arm=arm, task=task, phase=phase) for row in probe["rows"])
                ledger.append(dict(backbone=entry["backbone"], arm=arm, task=task, reused=entry["reused"], recorded_updates=len(actual),
                    new_updates=0 if entry["reused"] else len(actual), recorded_train_seconds=job["train_seconds_excluding_validation"],
                    new_train_seconds=0. if entry["reused"] else job["train_seconds_excluding_validation"],
                    new_validation_seconds=validation_seconds, new_source_probe_seconds=probe_seconds))
            for task in ("A", "B", "C"):
                require(len({x["source_sequence_budget_sha256"] for x in budgets if x["task"] == task}) == 1, "H/F P/R source budgets differ")
            for name, rows in (("matched_source_budgets.csv", budgets), ("resource_ledger.csv", ledger), ("source_dependence.csv", usage), ("fixed_source_results.csv", probe_rows)):
                train.atomic_csv(out / name, rows)
            summary = results.aggregate(out, runs, args.temporal_control_dir)
            archive(out, runs, info, digest, current["source_pair_budget"])
            report = dict(status=STATUS, version=VERSION, config=config, config_sha256=digest,
                jobs=[dict(e, root=str(e["root"])) for e in runs], new_flat_head_updates=sum(e["new_updates"] for e in ledger),
                new_pretrain_updates=0, new_H_updates=0, new_S_updates=0, original_ABC_unchanged=True,
                source_pair_budget=current["source_pair_budget"], source_scale_refitted=False, source_Ridge_refitted=False,
                source_sequence_and_supervision_matched=True, training_roles=["source"], evaluation_roles=["validation"],
                target_used=False, confirmatory_result=False, end_to_end_scratch_comparison=False,
                total_historical_GPU_cost_known=False, committed_new_train_seconds=sum(e["new_train_seconds"] for e in ledger),
                completed_new_validation_seconds=sum(e["new_validation_seconds"] for e in ledger),
                new_source_probe_seconds=sum(e["new_source_probe_seconds"] for e in ledger))
            require(report["new_flat_head_updates"] == 6*args.steps, "Unexpected new training budget")
            lines = ["STRUCTURE_CONTROLS", "training_seed=17", f"new_flat_head_updates={report['new_flat_head_updates']}",
                "new_pretrain_H_S_updates=0", "RESULT_COLUMNS task comparison metric vehicles left right benefit_higher_better lower upper"]
            for row in summary:
                if row["scope"] == "shared_statistical":
                    lines.append("RESULT "+" ".join(str(row[k]) for k in ("task", "comparison", "metric", "vehicles_scored", "left_macro", "right_macro", "benefit", "vehicle_interval_lower", "vehicle_interval_upper")))
            lines += ["same_encoder_ABC_and_source_normalization=True", "source_sequence_and_supervision_matched=True",
                      "end_to_end_scratch_comparison=False", "target_used=False", "END_STRUCTURE_CONTROLS"]
            (out / "summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
            rt.write_completed(out, PREFIX, report)
            print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    p = reuse.parser()
    p.description = __doc__
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "ridge-shared-dir", "seed-controls-dir", "bounded-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return p


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error) as exc:
        cli.exit(1, "Structure controls stopped; checkpoints retained: "+str(exc)+"\n")
