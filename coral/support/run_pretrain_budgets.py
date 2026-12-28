#!/usr/bin/env python3
"""Run pretrain budgets."""
import sys
sys.dont_write_bytecode = True
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace
import torch
import run_structure_controls as base
import budget_validation as validation
import budget_results as results

f, b, r, rt, st = base.f, base.b, base.r, base.rt, base.st
control, train, transfer, require = base.control, base.train, base.transfer, base.require
pretrain = base.seeds.pretrain
VERSION, PREFIX, STATUS = "CORAL-pretrain-budget-pilot", "budget", "complete_budget_pilot"
FACTORS = (4, 16)


def model_for(task, payload, head, budget, device):
    encoder = base.enc.load_encoder_payload(payload, device)
    priors = base.reuse.ranker.models_from_head(head)
    model = (base.reuse.bounded.FrozenBoundedCRanker(encoder, priors, budget) if task == "C" else
             base.seeds.hybrid.make_readout(encoder, task, priors, "statistics_neural"))
    model.head.load_state_dict(head, strict=True)
    return model.to(device).eval()


def initial_and_sequence(folder, old_root, settings, old_settings):
    new = torch.load(folder / "hierarchical/checkpoint_000000.pt", map_location="cpu", weights_only=True)
    old = torch.load(old_root / "hierarchical/checkpoint_000000.pt", map_location="cpu", weights_only=True)
    base.reuse.equal_state(new["model"], old["model"], "Budget initial full model differs")
    require(new["optimizer"] == old["optimizer"] and new["completed_steps"] == 0, "Initial optimizer differs")
    actual = r.read_csv(folder / "hierarchical/training_log.csv")
    previous = r.read_csv(old_root / "hierarchical/training_log.csv")
    # Source exposures are identical over their common prefix; the LR schedule
    # deliberately depends on total budget, so it is checked separately.
    keys = ("step", "objective", "objective_update_ordinal", "sample_signature", "real_supervision_elements",
            "supervision_by_field", "source_window_presentations_by_vehicle", "original_cache_presentations",
            "source_window_presentations", "effective_entity_patch_tokens")
    require(len(actual) == settings["steps"] and len(previous) == old_settings["steps"], "Pretraining update inventory differs")
    require(all(all(a[k] == z[k] for k in keys) for a, z in zip(actual, previous)), "Source prefix differs")
    for row in actual:
        expected = train.learning_rate(int(row["step"]), settings["steps"], settings["learning_rate"], settings["warmup_fraction"])
        require(float(row["learning_rate"]) == expected, "Pretraining LR schedule differs")
    return actual


def task_api(task, head, budget, evaluator, zero_source, initial, examples):
    priors = base.reuse.ranker.models_from_head(head)
    def factory(encoder, requested):
        require(requested == task, "Unexpected task")
        model = (base.reuse.bounded.FrozenBoundedCRanker(encoder, priors, budget) if task == "C" else
                 base.seeds.hybrid.make_readout(encoder, task, priors, "statistics_neural"))
        base.reuse.equal_state(model.head.state_dict(), initial["head"], "New head initialization differs")
        return model
    def evaluate(model, requested, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references):
        out = folder / "validation" / phase
        out.mkdir(parents=True, exist_ok=True)
        token = b.canonical_hash(dict(config=digest, head=weight_sha, encoder=encoder_sha, task=task, stage=phase))
        if task == "C":
            base.bounded_stage.previous.probe_record(out / "source_probe.json", model, examples, token)
        else:
            base.temporal.ab_probe(out / "source_probe.json", model, examples, token)
        record = (base.reuse_zero(zero_source, initial, model, task, weight_sha, encoder_sha, folder, digest, ctx)
                  if phase == "zero" else evaluator(model, requested, phase, weight_sha, encoder_sha, folder, digest, ctx, connection, settings, references))
        path = folder / record["path"]
        report = b.read_json(path)
        report["files"].update({name: f.sha256(out / name) for name in ("source_probe.json", "source_probe_state.json")})
        f.atomic_json(path, report)
        return dict(path=record["path"], sha256=f.sha256(path))
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=base.enc.load_encoder_payload,
                                   encoder_digest=base.enc.encoder_digest, FrozenTaskReadout=factory))
    overrides = dict(st=shared, evaluate=evaluate, TASKS=(task,), ARCHITECTURES=("statistics_neural", "bounded_pretrained"))
    if task == "C":
        overrides["n"] = SimpleNamespace(**dict(vars(base.n), supervised_loss=base.bounded_stage.previous.rank.supervised_loss))
    return base.seeds.le.make_api(transfer, overrides)


def archive(folder, identity, jobs, digest, budget):
    heads = {}
    prior = None
    for job in jobs:
        task = job["task"]
        saved_path = folder / (job["architecture"]+"_"+task) / job["head_checkpoint"]
        saved = torch.load(saved_path, map_location="cpu", weights_only=True)
        require(saved["encoder_sha256"] == identity["encoder_sha256"] and saved["encoder_digest"] == identity["encoder_digest"], "ABC encoder mismatch")
        buffers = {k: v for k, v in saved["head"].items() if k.startswith("prior.")}
        if prior is not None:
            base.reuse.equal_state(prior, buffers, "ABC normalization differs")
        prior = buffers
        heads[task] = dict(file=saved_path.relative_to(folder).as_posix(), sha256=f.sha256(saved_path))
    require(set(heads) == {"A", "B", "C"}, "Incomplete ABC archive")
    f.atomic_json(folder / "abc_manifest.json", dict(parent_config_sha256=digest, training_seed=17,
        encoder=identity, heads=heads, source_pair_budget=budget, ABC_same_encoder=True, source_normalization_identical=True))


def run(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    protected = [Path(__file__).resolve().parent] + [v if v.is_dir() else v.parent for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"]
    require(all(args.output_dir != p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected), "Output overlaps inputs/code")
    ctx, abc, current, old, compatible, inherited, info, heads, initials, logs = base.authenticate(args)
    require(old["config"]["settings"]["seed"] == 17, "Only seed17 pilot is supported")
    args.steps = abc["config"]["settings"]["steps"]
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], validation, results, base, base.reuse), dict(
        inputs={k: str(v) for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"},
        pretrain_report_sha256=f.sha256(args.pretrain_dir / "pretrain_run_report.json"),
        original_ABC_report_sha256=f.sha256(args.temporal_control_dir / "temporal_control_run_report.json"),
        factors=[1, 4, 16], pretraining_settings=old["config"]["settings"], training_seed=17,
        source_pool_sha256=old["source_pool_sha256"], pilot_vehicles=args.pilot_vehicles, pilot_windows=args.pilot_windows,
        pilot_min_windows=args.pilot_min_windows, pilot_min_blocks=args.pilot_min_blocks,
        pilot_only=True, source_pair_budget=current["source_pair_budget"], source_scale_refitted=False,
        learning_rate_policy="original_peak_warmup_fraction_cosine_rescaled_to_total_budget",
        training_roles=["source"], evaluation_roles=["validation"], target_used=False, confirmatory_result=False))
    for record in (old, abc):
        for name, sha in record["config"]["code_sha256"].items():
            require(name not in config["code_sha256"] or config["code_sha256"][name] == sha, "Dependency identity conflict")
            config["code_sha256"][name] = sha
    for key in control.RUNTIME:
        require(config[key] == abc["config"][key], "Candidate runtime/settings changed: " + key)
    digest = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        connection = None
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
            if done is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
                return done
            f.atomic_json(out / "budget_status.json", dict(status="running_budget_pilot", completion_expected=False))
            connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro", uri=True)
            plan = validation.selection(ctx, connection, args.pilot_vehicles, args.pilot_windows, args.pilot_min_windows, args.pilot_min_blocks)
            path = out / "pilot_selection.json"
            if path.exists():
                require(b.read_json(path) == plan, "Pilot selection changed")
            else:
                f.atomic_json(path, plan)
            print("Fixed pilot windows by task: " + str({t: sum(map(len, cars.values())) for t, cars in plan["tasks"].items()}), flush=True)
            f.atomic_json(out / "reuse_compatibility.json", compatible)
            dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"]*2**20)
            examples = {t: base.temporal.fixed_examples(dataset, t) for t in ("A", "B", "C")}
            runs, refs, zero_sources = [], {}, {}


            for arm, label in (("P", "P1"), ("R", "R")):
                folder = out / label
                folder.mkdir(exist_ok=True)
                identity = dict(base.identity_for(info[arm]), encoder_file="encoder.pt")
                base.copy_bound(info[arm]["encoder_file"], folder / "encoder.pt", identity["encoder_sha256"])
                jobs = []
                for task in ("A", "B", "C"):
                    entry = next(e for e in inherited if e["arm"] == arm and e["job"]["task"] == task)
                    job = entry["job"]
                    source = Path(entry["root"]) / (job["architecture"]+"_"+task)
                    target = folder / source.name
                    target.mkdir(exist_ok=True)
                    for name in ("head_000000.pt", job["head_checkpoint"]):
                        base.copy_bound(source / name, target / name, f.sha256(source / name))
                    model = model_for(task, info[arm]["payload"], heads[(arm, task)]["saved"]["head"], current["source_pair_budget"], ctx.device)
                    evaluate = validation.evaluator(task, plan, ctx, bootstrap=arm == "P")
                    record = evaluate(model, task, "final", job["head_checkpoint_sha256"], identity["encoder_sha256"], target, digest, ctx, connection, config["settings"], refs.get(task, ([], [])))
                    if arm == "P":
                        refs[task] = validation.references(target, record)
                        model.head.load_state_dict(initials[(arm, task)]["head"], strict=True)
                        validation.evaluator(task, plan, ctx)(model, task, "zero", f.sha256(target / "head_000000.pt"), identity["encoder_sha256"], target, digest, ctx, connection, config["settings"], refs[task])
                        zero_sources[task] = target
                    pilot_job = dict(job, evaluations={"final": record})
                    jobs.append(pilot_job)
                    runs.append(dict(label=label, root=folder, job=pilot_job, reused=True))
                archive(folder, identity, jobs, digest, current["source_pair_budget"])
            pretraining, source_budgets, dependence = [], [], []
            for factor in FACTORS:
                if factor > args.stop_after:
                    break
                folder = out / ("P"+str(factor))
                folder.mkdir(exist_ok=True)
                stage_config = dict(parent_config_sha256=digest, factor=factor)
                stage_digest = b.canonical_hash(stage_config)
                finished = rt.read_completed(folder, "point", stage_digest, "complete_budget_point", repair_status=False)
                if finished is not None:
                    runs.extend(dict(e, root=folder) for e in finished["jobs"])
                    pretraining.append(finished["pretraining"])
                    source_budgets.extend(finished["source_budgets"])
                    dependence.extend(finished["dependence"])
                    continue
                settings = dict(old["config"]["settings"], steps=old["config"]["settings"]["steps"]*factor)
                pre_root = folder / "pretrain"
                pre_root.mkdir(exist_ok=True)
                pre_data = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, old["source_pool"], ctx.scaler, ctx.settings, cache_mib=ctx.train_settings["example_cache_mib"])
                job = pretrain.train_job("hierarchical", pre_data, old["source_pool"], pre_root, stage_digest, settings, ctx.device)
                actual = initial_and_sequence(pre_root, args.pretrain_dir, settings, old["config"]["settings"])
                if factor == 16:
                    shorter = r.read_csv(out / "P4/pretrain/hierarchical/training_log.csv")
                    matched = [dict(row, learning_rate=shorter[i]["learning_rate"]) for i, row in enumerate(actual[:len(shorter)])]
                    base.seeds.source_log_check(matched, shorter, True)
                payload = torch.load(pre_root / "hierarchical/encoder.pt", map_location="cpu", weights_only=True)
                identity, payload = base.seeds.encoder_export(folder, payload, digest)
                new_runs, point_budgets, point_dependence = [], [], []
                for task in ("A", "B", "C"):
                    evaluate = validation.evaluator(task, plan, ctx)
                    api = task_api(task, heads[("P", task)]["saved"]["head"], current["source_pair_budget"], evaluate, zero_sources[task], initials[("P", task)], examples[task])
                    dataset.bind(task, logs[("P", task)], config["settings"])
                    architecture = "bounded_pretrained" if task == "C" else "statistics_neural"
                    head_job = api.train_job(architecture, task, dataset, folder, digest, ctx, config["settings"], identity, payload, connection, refs[task])
                    task_folder = folder / (architecture+"_"+task)
                    head_logs = r.read_csv(task_folder / "training_log.csv")
                    base.seeds.source_log_check(head_logs, logs[("P", task)])
                    require(head_job["completed_optimizer_updates"] == args.steps and head_job["trainable_parameter_count"] == {"A":4722,"B":2447,"C":395}[task], "Matched head capacity/budget differs")
                    point_budgets.append(dict(factor=factor, task=task, updates=args.steps, source_sequence_budget_sha256=base.budget_signature(head_logs)))
                    probe = b.read_json(task_folder / "validation/final/source_probe.json")
                    norm = probe["source_neural_weight_norm"] if task == "C" else probe["temporal_weight_norm"]
                    change = probe["maximum_latent_zero_score_change"] if task == "C" else probe["maximum_latent_zero_output_change"]
                    point_dependence.append(dict(factor=factor, task=task, weight_norm=norm, maximum_latent_zero_output_change=change, depends_on_shared_state=norm > 0 and change > 1e-12))
                    new_runs.append(dict(label="P"+str(factor), root=folder, job=head_job, reused=False))
                archive(folder, identity, [e["job"] for e in new_runs], digest, current["source_pair_budget"])
                pre_record = dict(factor=factor, **job)
                rt.write_completed(folder, "point", dict(status="complete_budget_point", config=stage_config, config_sha256=stage_digest,
                    jobs=[dict(e, root=str(folder)) for e in new_runs], pretraining=pre_record, source_budgets=point_budgets, dependence=point_dependence))
                runs.extend(new_runs)
                pretraining.append(pre_record)
                source_budgets.extend(point_budgets)
                dependence.extend(point_dependence)
            summary = results.aggregate(out, runs)
            train.atomic_csv(out / "matched_source_budgets.csv", source_budgets)
            train.atomic_csv(out / "source_dependence.csv", dependence)
            train.atomic_csv(out / "resource_ledger.csv", [dict(factor=x["factor"], pretrain_updates=x["completed_optimizer_updates"],
                pretrain_seconds=x["train_seconds"], head_updates=3*args.steps,
                head_train_seconds=sum(e["job"]["train_seconds_excluding_validation"] for e in runs if e["label"] == "P"+str(x["factor"]))) for x in pretraining])
            report = dict(status=STATUS if args.stop_after == 16 else "pilot_4x_ready_pending_16x", config=config, config_sha256=digest,
                jobs=[dict(e, root=str(e["root"])) for e in runs], pretraining=pretraining, pilot_only=True,
                new_pretrain_updates=sum(x["completed_optimizer_updates"] for x in pretraining), new_head_updates=len(pretraining)*3*args.steps,
                training_roles=["source"], evaluation_roles=["validation"], target_used=False, confirmatory_result=False,
                selection_sha256=b.canonical_hash(plan), original_results_modified=False)
            lines = ["PRETRAIN_BUDGET_PILOT", "status="+report["status"], "seed=17; pilot_only=True; R_shared_across_budgets=True",
                f'new_pretrain_updates={report["new_pretrain_updates"]}; new_head_updates={report["new_head_updates"]}',
                "RESULT task comparison metric vehicles left right benefit lower upper"]
            for row in summary:
                if row["scope"] == "shared_statistical":
                    lines.append("RESULT "+" ".join(str(row[k]) for k in ("task", "comparison", "metric", "vehicles_scored", "left_macro", "right_macro", "benefit", "vehicle_interval_lower", "vehicle_interval_upper")))
            lines += ["vehicle_intervals_conditional_on_seed17_fixed_pilot;not_full_validation;not_seed_stability", "END_PRETRAIN_BUDGET_PILOT"]
            (out / "summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
            if args.stop_after == 16:
                rt.write_completed(out, PREFIX, report)
            else:
                f.atomic_json(out / "pilot_4x_report.json", report)
                f.atomic_json(out / "budget_status.json", dict(status=report["status"], completion_expected=False))
            print((out / "summary_report.txt").read_text(encoding="utf-8"), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise
        finally:
            if connection is not None:
                connection.close()


def parser():
    cli = base.parser()
    cli.description = __doc__
    cli.add_argument("--pilot-vehicles", type=int, default=12)
    cli.add_argument("--pilot-windows", type=int, default=24)
    cli.add_argument("--pilot-min-windows", type=int, default=8)
    cli.add_argument("--pilot-min-blocks", type=int, default=3)
    cli.add_argument("--stop-after", type=int, choices=(4, 16), default=4,
                     help="4 completes first pilot; 16 resumes the same directory and adds 16x")
    return cli


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, csv.Error, sqlite3.Error) as exc:
        cli.exit(1, "Budget pilot stopped; checkpoints retained: "+str(exc)+"\n")
