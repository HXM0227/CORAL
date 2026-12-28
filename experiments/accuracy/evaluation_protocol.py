"""Register the evaluation split, freeze training artifacts and score the test set."""
import sys
sys.dont_write_bytecode = True

import argparse
import json
import math
import platform
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import refine_shared_encoder
import evaluation_artifacts as art
import paired_scoring as scoring

abc, b, d, f, require = art.abc, art.b, art.d, art.f, art.require
VERSION = "CORAL-evaluation"
REPLAY_ATOL = 1e-6
EXPECTED_POOL_COUNTS = {"source": 374, "validation": 125, "target": 124}
QUALIFICATION_REVIEW_TARGET_SHA = "da396dee1cee9d60f769f7e330d29797f534b1fcae3e649f129b5a61db5248f4"
QUALIFICATION_REVIEW_DOCUMENT_SHA = "cee57cbba05d9136a6b3add5bf5e659f80359f4d914baf26adccf0e96a8767d2"
DIAGNOSTIC_REASONS = ("no_candidate_windows", "task_candidates_below_coverage", "no_registered_task_candidates")
FREEZE, SEAL = "freeze.json", "freeze.sha256"
ATTEMPT, REPORT = "evaluation_started.json", "evaluation_run_report.json"


def split_lists(split):
    require(split["scope"] == "development", "EVALUATION expects the registered development split")
    groups = {role: sorted(split[role]) for role in EXPECTED_POOL_COUNTS}
    all_ids = [car for cars in groups.values() for car in cars]
    require(len(all_ids) == len(set(all_ids)) and all(groups.values()), "Duplicate vehicle or empty split role")
    return groups


def copied_json(path):
    """The local review copies may carry NBSP indentation."""
    text = path.read_text(encoding="utf-8-sig")
    return json.loads(re.sub(r"(?m)^[ \u00a0]+", lambda match: match[0].replace("\u00a0", " "), text))


def registered_records(path, split, role):
    by_car = defaultdict(dict)
    cars = set(split[role])
    rows = art.r.read_csv(path)
    role_rows = [row for row in rows if row["role"] == role or row["vehicle_id"] in cars]
    require({row["vehicle_id"] for row in role_rows} == cars and all(row["role"] == role for row in role_rows),
            f"QUALIFICATION {role} roles differ from the registered split")
    for row in role_rows:
        task, field = row["task"], row["field"]
        if row["track"] != art.TRACK[task]:
            continue
        current = by_car[row["vehicle_id"], task]
        require(field not in current, "Duplicate QUALIFICATION qualification")
        require(f.truth(row["label_qualified"]) ==
                scoring.coverage_ok(int(row["label_windows"]), int(row["label_time_blocks"])),
                "QUALIFICATION qualification disagrees with the frozen window and hour thresholds")
        current[field] = row
    return by_car


def qualification_historical_review(target_sha):
    """The reviewed cohort is identified by its exact vehicle list."""
    if target_sha != QUALIFICATION_REVIEW_TARGET_SHA:
        return {"status": "unverified_for_cohort"}
    return dict(status="documented", review_date="2026-10-13",
                reviewed="initial statistical baseline summaries and trends by development role",
                document="baseline eligibility review",
                document_sha256=QUALIFICATION_REVIEW_DOCUMENT_SHA, evidence_lines=[32, 79])


def diagnostic_coverage(path, split):
    """Count the archived screening reasons without assigning new roles."""
    expected_roles = {car: role for role, cars in split.items() for car in cars}
    observed_roles, seen = {}, set()
    counts = Counter(dict.fromkeys(DIAGNOSTIC_REASONS, 0))
    for row in art.r.read_csv(path):
        car, role = row["vehicle_id"], row["role"]
        require(car not in seen, f"Duplicate vehicle in archived roles: {car}")
        seen.add(car)
        if role == "diagnostic_only":
            reason = row["diagnostic_reason"]
            require(car not in expected_roles and reason in counts,
                    f"Diagnostic role or screening reason differs: {car}")
            counts[reason] += 1
        else:
            observed_roles[car] = role
    require(observed_roles == expected_roles, "Archived roles differ from the registered split")
    return dict(scope="archived_screening_coverage", vehicles=sum(counts.values()),
                by_original_reason=dict(counts), roles_file_sha256=f.sha256(path))


def audit(split, qualification, input_validation=None, baseline_summary=None, supervised_report=None, *,
          scaler_file=None, vehicle_roles_file=None, later_selection_use="unknown", later_selection_note=""):
    """Read only archived role/qualification evidence; never execute a model."""
    targets = set(split["target"])
    by_car = registered_records(qualification, split, "target")
    eligibility_counts = {}
    for task in art.TASKS:
        task_rows = [[*by_car[car, task].values()] for car in sorted(targets)]
        eligibility_counts[task] = {
            "field_rows": sum(map(len, task_rows)),
            "candidate_vehicles": sum(any(int(row["candidate_windows"]) > 0 for row in rows) for rows in task_rows),
            "label_qualified_vehicles": sum(any(f.truth(row["label_qualified"]) for row in rows) for rows in task_rows),
            "statistical_common_qualified_vehicles": sum(any(
                f.truth(row["label_qualified"]) and f.truth(row["common_qualified"]) for row in rows)
                for rows in task_rows),
        }
    checks, prior_scores, supervised = None, None, None
    if input_validation:
        report = copied_json(input_validation)
        samples = [row for row in report["checks"] if row["vehicle_id"] in targets]
        require(all(row["role"] == "target" for row in samples), "Input-validation role differs")
        checks = dict(windows=len(samples), vehicles=len({row["vehicle_id"] for row in samples}),
                      sampling=report["sampling"])
    if baseline_summary:
        prior_scores = sum(row["role"] == "target" and int(row["vehicles_scored"]) > 0
                           for row in art.r.read_csv(baseline_summary))
    if supervised_report:
        report = copied_json(supervised_report)
        supervised = {key: report.get(key) for key in ("status", "training_roles", "evaluation_roles", "target_used")}
    scale_fit = None
    if scaler_file:
        scaler = copied_json(scaler_file)
        fit_vehicles = set(scaler["source_vehicles"])
        scale_fit = dict(vehicles=len(fit_vehicles), matches_registered_source=fit_vehicles == set(split["source"]),
                         target_overlap_vehicles=len(fit_vehicles & targets), fit_pool=scaler["fit_pool"],
                         target_statistics_used=scaler["target_statistics_used"], file_sha256=f.sha256(scaler_file))
    target_sha = b.canonical_hash(split["target"])
    return dict(scope="internal_development_holdout", split_counts={key: len(cars) for key, cars in split.items()},
                cohort_context="same_collection_month_same_population" if target_sha == QUALIFICATION_REVIEW_TARGET_SHA else None,
                target_ids_sha256=target_sha, role_ids_disjoint=True,
                input_validation_target_checks=checks, qualification_qualification=eligibility_counts, qualification_target_scored_summary_rows=prior_scores,
                qualification_historical_review=qualification_historical_review(target_sha), supervised_declared_roles=supervised,
                scaler_fit_records=scale_fit, later_selection_use=later_selection_use,
                later_selection_note=later_selection_note,
                diagnostic_coverage=diagnostic_coverage(vehicle_roles_file, split) if vehicle_roles_file else None)


def runtime(ctx, jobs):
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                pandas=f.pd.__version__, device=str(ctx.device), cuda_runtime=torch.version.cuda,
                device_name=torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "CPU",
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                libraries=art.runtime_dependencies(jobs))


def open_context(request):
    ctx = abc.rt.preflight(SimpleNamespace(**{name: Path(value) for name, value in request["paths"].items()},
                                          device=request["options"]["device"]))
    torch.set_num_threads(request["options"]["threads"])
    split = split_lists(ctx.scaler["split"])
    require({k: len(v) for k, v in split.items()} == EXPECTED_POOL_COUNTS,
            "Expected exactly 374 source, 125 validation and 124 development target vehicles")
    grid = ctx.settings["grid_seconds"]
    require(grid > 0 and 300 % grid == 0, "Expected the original L300/H300 grid")
    return ctx, split, 300 // grid + 1


def check_series_capacities(ctx, cars, jobs):

    requirements = {name: spec["capacities"] for methods in jobs.values() for name, spec in methods.items()
                    if "capacities" in spec}
    marks = ",".join("?" for _ in cars)
    query = f"""
        SELECT w.vehicle, MAX(CAST(json_extract(e.row_json, '$.cell_count') AS INTEGER)),
               MAX(CAST(json_extract(e.row_json, '$.probe_count') AS INTEGER)),
               MAX(CAST(json_extract(e.row_json, '$.motor_count') AS INTEGER))
        FROM windows w JOIN episodes e ON w.episode=e.episode_id
        WHERE w.vehicle IN ({marks}) GROUP BY w.vehicle
    """
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for car, cells, probes, motors in connection.execute(query, cars):
            sizes = (cells or 0, probes or 0, max(1, motors or 1))
            for method, caps in requirements.items():
                require(all(size <= cap for size, cap in zip(sizes, caps)),
                        f"{method} cannot represent {car}'s registered structure {sizes}; frozen caps are {caps}")


def prepare_request(args):
    paths = {key: str(getattr(args, key).expanduser().resolve())
             for key in ("data_dir", "supervised_dir", "baseline_dir", "scaler_file", "input_validation_file", "output_dir")}
    out = Path(paths["output_dir"])
    multiseed = args.multiseed_dir.expanduser().resolve()
    legacy = str(args.abc_dir.expanduser().resolve())
    series = [str(path.expanduser().resolve()) for path in args.series_dir]
    protected = [Path(legacy), *map(Path, series), multiseed]
    require(all(out != path and out not in path.parents and path not in out.parents for path in protected),
            "EVALUATION output overlaps model input directories")
    missing = [path for path in (*paths.values(), legacy, *series, str(multiseed))
               if path != paths["output_dir"] and not Path(path).exists()]
    require(not missing, "Missing EVALUATION inputs:\n" + "\n".join(missing))
    roles_file = args.vehicle_roles_file.expanduser().resolve() if args.vehicle_roles_file else None
    require(roles_file is None or roles_file.is_file(), f"Missing vehicle role table: {roles_file}")
    return dict(paths=paths, legacy=legacy, series=series, multiseed=str(multiseed),
                options=dict(device=args.device, threads=args.threads),
                vehicle_roles_file=str(roles_file) if roles_file else None,
                later_selection_use=args.later_selection_use, later_selection_note=args.later_selection_note)


def read_seal(out):
    path = out / FREEZE
    digest = f.sha256(path)
    require((out / SEAL).read_text(encoding="ascii").strip() == digest,
            "freeze.json differs from its archived SHA256")
    manifest = b.read_json(path)
    require(manifest["plan"]["version"] == VERSION and b.canonical_hash(manifest["plan"]) == manifest["plan_sha256"]
            and manifest["plan"]["request"]["paths"]["output_dir"] == str(out),
            "Freeze version, contents or output directory differs")
    require({"validation_replay", "batches"} <= manifest["plan"].keys(),
            "This freeze predates the revised EVALUATION hierarchy scripts. Run freeze from the revised scripts in an empty output directory.")
    return manifest["plan"], digest


def write_seal(out, digest):
    temporary = out / (SEAL + ".tmp")
    temporary.write_text(digest + "\n", encoding="ascii")
    temporary.replace(out / SEAL)


def check_training_libraries(environment, legacy, modern):
    for archive in (legacy, *modern):
        for name, trained_version in archive["training_libraries"].items():
            current = environment["libraries"].get(name)
            require(current == trained_version,
                    f"{archive['directory']}: {name} training={trained_version}, inference={current}")


def archive_grid(rows, name):
    return {(r["vehicle_id"], r["task"], r["field"]): r for r in rows
            if r["scope"] == abc.SCOPE and r["method"] == name}


def verify_replay(result, archived, car, task, method):
    selected = [row for row in result["field_coverage"] if row["method"] == method and row["label_qualified"]]
    actual_scores = {row["field"]: row for row in result["scores"] if row["method"] == method}
    checked, largest = 0, 0.
    for row in selected:
        field = row["field"]
        expected = archived[car, task, field]
        for current, original in (("label_windows", "label_windows"), ("label_elements", "label_elements"),
                                  ("label_time_blocks", "label_time_blocks"), ("paired_windows", "common_windows"),
                                  ("paired_elements", "common_elements"), ("paired_time_blocks", "common_time_blocks")):
            require(row[current] == int(expected[original]),
                    f"Validation replay denominator differs: {car}/{task}/{method}/{field}/{current}")
        require(row["paired_qualified"] == f.truth(expected["common_qualified"]),
                f"Validation replay qualification differs: {car}/{task}/{method}/{field}")
        if not row["paired_qualified"]:
            continue
        checked += 1
        metrics = ("ndcg", "recall") if task == "C" else ("normalized_mae",)
        for metric in metrics:
            error = abs(actual_scores[field][metric] - float(expected[metric]))
            require(error <= REPLAY_ATOL,
                    f"Validation replay exceeds {REPLAY_ATOL:g}: {car}/{task}/{method}/{field}/{metric} {error:.9g}")
            largest = max(largest, error)
    require(checked > 0, f"No qualified validation replay scores: {car}/{task}/{method}")
    return dict(vehicle_id=car, task=task, method=method, checked_fields=checked, max_abs_metric_error=largest)


def replay_validation(ctx, split, jobs, decay_gating, archived_decay_gating, tables, primary, steps, options):

    qualification = registered_records(ctx.baseline_dir / "task_qualification.csv", split, "validation")
    archived = {name: archive_grid(rows, "neural") for name, rows in archived_decay_gating.items()}
    for names, table in tables:
        by_method = defaultdict(list)
        for row in art.r.read_csv(Path(table)):
            if (row["task"], row["method"]) in names:
                by_method[row["method"]].append(row)
        archived.update({name: archive_grid(rows, name) for name, rows in by_method.items()})
    tensor_hashes, replay = {}, []
    uri = (ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro"
    from threadpoolctl import threadpool_limits

    with closing(sqlite3.connect(uri, uri=True)) as connection, threadpool_limits(limits=options["threads"]):
        for seed, spec in decay_gating.items():
            bundle = art.restore_decay_gating(spec, ctx.device)
            tensor_hashes[seed] = {task: refine_shared_encoder.tensor_digest(model.state_dict())
                                   for task, model in bundle.items()}
            del bundle
        for task in art.TASKS:
            methods = tuple(dict.fromkeys((primary[task], *art.SERIES_METHODS[task], *art.SEED_MODELS)))
            eligible = []
            for car in split["validation"]:
                rows = [row for (vehicle, kind, _), row in archived[art.SEED_MODELS[0]].items()
                        if vehicle == car and kind == task and f.truth(row["common_qualified"])]
                fields = [row["field"] for row in rows if all(
                    (car, task, row["field"]) in archived[name] and
                    f.truth(archived[name][car, task, row["field"]]["common_qualified"]) for name in methods)]
                if fields:
                    windows = sum(int(archived[methods[0]][car, task, field]["common_windows"]) for field in fields)
                    eligible.append((len(fields), windows, car))
            require(eligible, f"No common archived validation replay vehicle for {task}")
            _, _, car = max(eligible)
            # An independent replay per method reproduces the archived statistical intersection.
            for name in methods:
                print(f"[replay validation] {car} {task}/{name}", flush=True)
                if name in decay_gating:
                    model = art.restore_decay_gating(decay_gating[name], ctx.device)
                    seeds, tabular, neural = {name: model[task]}, {}, {}
                    batch = options["decay_gating_batch_size"]
                else:
                    seeds = {}
                    tabular, neural = art.restore_baselines({name: jobs[task][name]}, task, ctx, steps)
                    batch = jobs[task][name]["batch_size"]
                result = scoring.score_vehicle(ctx, connection, car, task, seeds, tabular, neural,
                                               dict(threads=options["threads"], batch_size=batch),
                                               qualification[car, task], role="validation")
                row = verify_replay(result, archived[name], car, task, name)
                replay.append(dict(row, batch_size=batch))
                del seeds, tabular, neural
                if name in decay_gating:
                    del model
    require(len({b.canonical_hash(v) for v in tensor_hashes.values()}) == len(art.SEEDS),
            "The three decay_gating seed exports restore identical task tensors")
    return tensor_hashes, replay


def freeze(args):
    request = prepare_request(args)
    out = Path(request["paths"]["output_dir"])
    if (out / SEAL).is_file():
        plan, digest = read_seal(out)
        require(plan["request"] == request, "EVALUATION directory already contains a different frozen protocol")
        print(f"[frozen] {out / FREEZE}\nSHA256 {digest}")
        return plan
    ctx, split, steps = open_context(request)
    anchors = art.context_bindings(ctx)
    files = art.FileBindings()
    for module in (sys.modules[__name__], art, scoring, scoring.b_readout, refine_shared_encoder, abc, b, d, f, abc.n, abc.m, abc.r,
                   abc.rt, abc.train, abc.models, abc.evaluator, abc.train_support_encoder,
                   art.decay_gating_archive, art.experiment, art.evaluate_calibration):
        files.bind(module.__file__)
    for path in (ctx.data_dir / "run_manifest.json", ctx.scaler_file, ctx.input_validation_file,
                 ctx.baseline_dir / "baseline_run_report.json", ctx.baseline_dir / "task_qualification.csv",
                 ctx.baseline_dir / "baseline_summary.csv", ctx.supervised_dir / "run_report.json"):
        files.bind(path)
    grid = art.validation_grid(ctx)
    require(grid and all(ctx.roles[car] == "validation" for car, _, _ in grid),
            "The SUPERVISED validation reference includes a non-validation vehicle")
    jobs, table, legacy = art.legacy_jobs(request["legacy"], anchors, files)
    legacy_pairs = [(task, name) for task in art.TASKS for name in jobs[task]]
    values = art.validation_scores(table, legacy_pairs, grid)
    tables = [(legacy_pairs, table)]
    modern_keys, modern = set(), []
    for directory in request["series"]:
        items, table, provenance = art.series_jobs(directory, anchors, files)
        values.update(art.validation_scores(table, items, grid))
        for (task, name), spec in items.items():
            require(name not in jobs[task], f"Duplicate frozen baseline {task}/{name}")
            jobs[task][name] = spec
            modern_keys.add((task, name))
        modern.append(provenance)
        tables.append((items, table))
    needed = {(task, name) for task, names in art.SERIES_METHODS.items() for name in names}
    require(needed <= modern_keys, f"SERIES is missing mandatory validation fits: {sorted(needed - modern_keys)}")
    check_series_capacities(ctx, split["target"], jobs)
    require("random_forest" in jobs["A"], "A primary comparison requires the frozen Random Forest")
    primary = {"A": "random_forest"}
    for task in ("B", "C"):
        primary[task] = min(jobs[task], key=lambda name: (values[task, name] * (1 if task == "B" else -1), name))
    decay_gating, archived_decay_gating = art.decay_gating_jobs(request["multiseed"], anchors, files)
    decay_gating_config = decay_gating[art.SEED_MODELS[0]]["config"]
    require(ctx.device.type == torch.device(decay_gating_config["device"]).type,
            "EVALUATION validation replay requires the archived decay_gating device type")
    decay_gating_batch = decay_gating_config["inference_batch_size"]
    method_batches = {name: spec["batch_size"] for methods in jobs.values() for name, spec in methods.items()}
    method_batches.update(dict.fromkeys(art.SEED_MODELS, decay_gating_batch))
    outer_batch = math.lcm(*method_batches.values())
    batch_plan = dict(batch_size=outer_batch, method_batches=method_batches, decay_gating_batch_size=decay_gating_batch)
    for path in (decay_gating_config.get("seed17_dir"), decay_gating_config.get("parent_dir"), decay_gating_config.get("frozen_encoder", {}).get("directory")):
        if path:
            art.experiment.separate_output(out, [path])

    roles_file = Path(files.bind(request["vehicle_roles_file"])) if request["vehicle_roles_file"] else None
    audited = audit(split, ctx.baseline_dir/"task_qualification.csv", ctx.input_validation_file,
                    ctx.baseline_dir/"baseline_summary.csv", ctx.supervised_dir/"run_report.json",
                    scaler_file=ctx.scaler_file, vehicle_roles_file=roles_file,
                    later_selection_use=request["later_selection_use"], later_selection_note=request["later_selection_note"])
    sources = ctx.source_manifest["source_vehicles"]
    audited["freeze_checks"] = dict(supervised_source_manifest_vehicles=len(sources),
                                    supervised_source_manifest_target_overlap=len(set(sources) & set(split["target"])),
                                    frozen_model_run_target_use_flags_checked=True,
                                    evaluation_primary_selection_role="validation")

    environment = runtime(ctx, jobs)
    check_training_libraries(environment, legacy, modern)
    for task in art.TASKS:
        art.restore_baselines(jobs[task], task, ctx, steps)
    tensor_hashes, replay = replay_validation(ctx, split, jobs, decay_gating, archived_decay_gating, tables, primary, steps,
                                             dict(request["options"], **batch_plan))
    for name, hashes in tensor_hashes.items():
        decay_gating[name]["task_tensor_sha256"] = hashes
    plan = dict(version=VERSION, request=request, split=split, development_audit=audited, context_sha256=anchors,
                validation_replay=dict(atol=REPLAY_ATOL, rows=replay), batches=batch_plan,
                protocol=dict(input_seconds=300, horizon_seconds=300, steps=steps, independent_windows_only=True,
                              masks_and_tracks=art.TRACK, coverage_scope=abc.SCOPE,
                              primary_scope="decay_gating_three_seeds_primary_reference_and_registered_statistics",
                              min_windows=b.MIN_WINDOWS, min_hour_blocks=b.MIN_BLOCKS,
                              paired_unit="vehicle", seed_aggregation="mean_per_vehicle_after_matching_ABC",
                              bootstrap_replicates=scoring.BOOTSTRAP_REPLICATES, bootstrap_seed=scoring.BOOTSTRAP_SEED,
                              sign_test="exact_two_sided", sign_tie_absolute_tolerance=scoring.TIE_ATOL,
                              p_adjust="Holm_across_A_B_C", rank_recall="descriptive"),
                decay_gating=decay_gating, baseline_jobs=jobs, legacy_run=legacy, series_runs=modern, runtime=environment, files=files.files,
                primary_references=primary,
                validation_reference_scores={task: {name: values[task, name] for name in jobs[task]} for task in art.TASKS})
    f.safe_output(out, ctx.data_dir, allow_existing=True)
    with f.prepare_lock(out):
        if (out / SEAL).exists():
            require(read_seal(out)[0] == plan, "Another protocol was frozen in this directory")
        else:
            require({p.name for p in out.iterdir()} <= {".prepare.lock", FREEZE, SEAL+".tmp"},
                    "EVALUATION requires a new result directory")
            digest = b.canonical_hash(plan)
            payload = dict(plan=plan, plan_sha256=digest, frozen_at_utc=datetime.now(timezone.utc).isoformat())
            if (out / FREEZE).exists():
                require(b.read_json(out / FREEZE)["plan"] == plan, "Interrupted freeze used a different protocol")
            else:
                f.atomic_json(out / FREEZE, payload)
            write_seal(out, f.sha256(out / FREEZE))
    print(f"[frozen] {out / FREEZE}\nSHA256 {f.sha256(out / FREEZE)}", flush=True)
    return plan


def vehicle_result(folder, digest, ctx, car, task, compute):
    name = b.canonical_hash([car, task])
    path = folder / (name + ".json")
    if path.exists():
        saved = b.read_json(path)
        key = saved["key"]
        require(key == [digest, car, task] and b.canonical_hash(saved["result"]) == saved["result_sha256"],
                f"Changed target checkpoint: {car}/{task}")
        result = saved["result"]
        for file, sha in result["archives"].items():
            ctx.archives.verify({"file": file, "sha256": sha})
        return result
    result = compute()
    f.atomic_json(path, dict(key=[digest, car, task], result=result, result_sha256=b.canonical_hash(result)))
    return result


def score(args):
    out = args.output_dir.expanduser().resolve()
    require((out / FREEZE).is_file() and (out / SEAL).is_file(), f"Freeze EVALUATION before scoring: {out}")
    with f.prepare_lock(out):
        plan, digest = read_seal(out)
        if (out / REPORT).exists():
            finished = b.read_json(out / REPORT)
            require(finished["status"] == "complete_evaluation_target" and finished["freeze_sha256"] == digest
                    and b.read_json(out / ATTEMPT)["freeze_sha256"] == digest, "Completed EVALUATION record changed")
            abc.rt.check_files(out, finished["files"])
            print(f"[complete] Verified saved EVALUATION tables in {out}", flush=True)
            return finished
        if (out / ATTEMPT).exists():
            require(args.resume and b.read_json(out / ATTEMPT)["freeze_sha256"] == digest,
                    "EVALUATION has already started. Resume only with the same sealed protocol and --resume.")
        for name, sha in plan["files"].items():
            path = Path(name)
            require(path.is_file() and f.sha256(path) == sha, f"Frozen input changed: {path}")
        request = plan["request"]
        ctx, split, steps = open_context(request)
        jobs = plan["baseline_jobs"]
        require(split == plan["split"] and steps == plan["protocol"]["steps"]
                and art.context_bindings(ctx) == plan["context_sha256"] and runtime(ctx, jobs) == plan["runtime"],
                "Data, split or runtime changed after freezing")
        registration = registered_records(ctx.baseline_dir / "task_qualification.csv", split, "target")
        bundles = {}
        for name, spec in plan["decay_gating"].items():
            bundle = art.restore_decay_gating(spec, ctx.device)
            require({task: refine_shared_encoder.tensor_digest(model.state_dict()) for task, model in bundle.items()} ==
                    spec["task_tensor_sha256"], f"Restored decay_gating tensors differ: {name}")
            bundles[name] = bundle
        if not (out / ATTEMPT).exists():
            f.atomic_json(out / ATTEMPT, dict(freeze_sha256=digest, started_at_utc=datetime.now(timezone.utc).isoformat()))

        from threadpoolctl import threadpool_limits
        uri = (ctx.baseline_dir/"index.sqlite").as_uri() + "?mode=ro"
        summary_rows, field_coverage, vehicle_coverage, primary_fields = [], [], [], []
        options = dict(request["options"], **plan["batches"])
        try:
            with closing(sqlite3.connect(uri, uri=True)) as connection, threadpool_limits(limits=request["options"]["threads"]):
                for task in art.TASKS:
                    folder = out / "checkpoints" / task
                    folder.mkdir(parents=True, exist_ok=True)
                    tabular, neural = art.restore_baselines(jobs[task], task, ctx, steps)
                    decay_gating = {name: bundles[name][task] for name in art.SEED_MODELS}
                    for i, car in enumerate(split["target"], 1):
                        result = vehicle_result(folder, digest, ctx, car, task, lambda: scoring.score_vehicle(
                            ctx, connection, car, task, decay_gating, tabular, neural, options, registration[car, task],
                            primary=plan["primary_references"][task]))
                        summary_rows.extend(result["scores"])
                        field_coverage.extend(result["field_coverage"])
                        vehicle_coverage.extend(result["vehicle_coverage"])
                        primary_fields.extend(result["primary_fields"])
                        print(f"[EVALUATION {task}] {i}/{len(split['target'])} {car}", flush=True)
                    del tabular, neural
            tables = scoring.tables(summary_rows, field_coverage, vehicle_coverage, primary_fields, plan)
            audited = plan["development_audit"]
            for row in tables["table3_target"]:
                row["cohort_context"] = audited["cohort_context"]
                row["qualification_historical_review_status"] = audited["qualification_historical_review"]["status"]
                row["later_selection_use"] = audited["later_selection_use"]
            published = {}
            for name, rows in tables.items():
                path = out / (name + ".csv")
                if rows:
                    abc.train.atomic_csv(path, rows)
                else:
                    require(name == "paired_per_vehicle", f"Empty EVALUATION table: {name}")
                    f.write_csv(path, [], ["task", "metric", "reference", "vehicle_id", "decay_gating", "baseline", "decay_gating_benefit"])
                published[path.name] = f.sha256(path)
            report = dict(status="complete_evaluation_target", version=VERSION, freeze_sha256=digest, files=published,
                          scope=audited["scope"], cohort_context=audited["cohort_context"],
                          target_vehicles=len(split["target"]),
                          qualification_historical_review=audited["qualification_historical_review"],
                          later_selection_use=audited["later_selection_use"],
                          scored_vehicles={row["task"]: row["vehicles"] for row in tables["paired_primary"]},
                          validation_replay_rows=len(plan["validation_replay"]["rows"]),
                          optimizer_updates=0, completed_at_utc=datetime.now(timezone.utc).isoformat())
            f.atomic_json(out / REPORT, report)
            (out / "evaluation_failure.json").unlink(missing_ok=True)
        except (Exception, KeyboardInterrupt) as exc:
            f.atomic_json(out / "evaluation_failure.json", dict(freeze_sha256=digest, error=f"{type(exc).__name__}: {exc}"))
            raise
    print(f"[complete] {out / 'table3_target.csv'}", flush=True)
    return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    check = sub.add_parser("audit", help="Summarize archived evidence without running a model")
    check.add_argument("--split-file", type=Path, required=True)
    check.add_argument("--qualification-file", type=Path, required=True)
    for name in ("input-validation-file", "baseline-summary", "supervised-report", "scaler-file", "output-file"):
        check.add_argument("--" + name, type=Path)
    seal = sub.add_parser("freeze", help="Select validation reference methods and hash data, code and model artifacts")
    for name in ("data-dir", "baseline-dir", "supervised-dir", "scaler-file", "input-validation-file", "output-dir", "abc-dir"):
        seal.add_argument("--" + name, type=Path, required=True)
    seal.add_argument("--series-dir", type=Path, required=True, action="append", help="Completed SERIES directory; repeat for split runs")
    seal.add_argument("--multiseed-dir", type=Path, required=True, help="Completed decay_gating_multiseed root")
    seal.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    seal.add_argument("--threads", type=abc.positive, default=4)
    for cmd in (check, seal):
        cmd.add_argument("--vehicle-roles-file", type=Path, help="Archived role table for diagnostic coverage counts")
        cmd.add_argument("--later-selection-use", "--prior-selection-use", choices=("unknown", "no", "yes"),
                         default="unknown", help="Whether the viewed QUALIFICATION results influenced later selection")
        cmd.add_argument("--later-selection-note", "--prior-selection-note", default="")
    run = sub.add_parser("score", help="Run or resume the target scoring for the sealed protocol")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    return cli


def main():
    args = parser().parse_args()
    if args.command == "audit":
        result = audit(split_lists(copied_json(args.split_file)), args.qualification_file, args.input_validation_file,
                       args.baseline_summary, args.supervised_report, scaler_file=args.scaler_file,
                       vehicle_roles_file=args.vehicle_roles_file, later_selection_use=args.later_selection_use,
                       later_selection_note=args.later_selection_note)
        if args.output_file:
            require(not args.output_file.exists(), f"Audit output exists: {args.output_file}")
            f.atomic_json(args.output_file, result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "freeze":
        freeze(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
