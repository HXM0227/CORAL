"""Prepare experiments."""
import sys
sys.dont_write_bytecode = True

import argparse
import gzip
import hashlib
import json
import math
import os
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import training_data as d
import task_metrics as metrics
import neural_pipeline as n
import training_checks as probe
import experiment_inputs as io
import training_budget as budget

f, b, require = io.f, io.b, io.require
BUDGETS = (10, 50, 100)


def structure(ep_info):
    return dict(configuration=ep_info["configuration_id"], pack_group=ep_info["pack_group"],
                cells=int(ep_info["cell_count"]), probes=int(ep_info["probe_count"]),
                motors=int(ep_info["motor_count"] or 0), motor_ids=ep_info.get("motor_ids", ""),
                index_mapping_verified=f.truth(ep_info["index_mapping_verified"]))


def cell_epochs(path, cars):
    """Include short episodes without indexed windows when detecting a change of cell layout."""
    changes = {c: [] for c in cars}
    last, previous_end = {}, {}
    for row in io.csv_rows(path):
        car = row["vehicle_id"]
        if car not in changes:
            continue
        start, end = int(row["start_ns"]), int(row["end_ns"])
        require(end >= start and (car not in previous_end or start >= previous_end[car]), "Unordered or overlapping episodes: " + car)
        previous_end[car] = end
        key = (row["configuration_id"], row["pack_group"], int(row["cell_count"]), f.truth(row["index_mapping_verified"]))
        if last.get(car) != key:
            changes[car].append(start)
            last[car] = key
    return changes


def audit_rows(ep, row, seen_events, seen_sheet):
    """Conservatively count all rows in the bounded input-through-label span, including carries."""
    times, events = ep["raw_time_ns"], ep["raw_row"]
    require(len(times) > 0 and int(times.min()) >= int(row["span_start_ns"])
            and int(times.max()) <= int(row["span_end_ns"]), "Raw row exceeds the registered window")
    event_keys = set(map(int, events))
    require(len(event_keys) == len(events) and not seen_events.intersection(event_keys), "Reused vehicle event row")
    seen_events.update(event_keys)
    physical = set()
    sheet_names = ep.get("source_sheet_names", np.array([""]))
    for key, values in ep.items():
        if not (key.startswith("raw_") and key.endswith("_source_row")):
            continue
        sheets = ep[key[:-3] + "sheet"]
        for index in np.unique(sheets[values > 0]):
            require(0 <= index < len(sheet_names), "Unknown provenance sheet")
            numbers = np.unique(values[(sheets == index) & (values > 0)])
            physical.update((str(sheet_names[index]), int(number)) for number in numbers)
    if not any(k.endswith("_source_row") for k in ep):
        physical = {("", number) for number in event_keys}
    require(not seen_sheet.intersection(physical), "Reused physical worksheet/row across windows")
    seen_sheet.update(physical)
    signature = b.canonical_hash([sorted(event_keys), sorted(physical)])
    return len(events), len(physical), signature


def field_counts(mask, field_ids):
    ids, counts = np.unique(np.broadcast_to(field_ids, mask.shape)[mask], return_counts=True)
    require(all(0 <= k < len(n.FIELDS) for k in ids), "Invalid labelled field")
    return {n.FIELDS[k]: int(count) for k, count in zip(ids, counts)}


def task_data(ep, row, task, ctx, car):
    if not d.candidate(row, task):
        return None
    # Support qualification uses only this window's realised labels and the source scale.

    fields = None if ctx.stage == "calibration" else ctx.qualified.get(car, {})
    ex = n.make_example(ep, row, ctx.scaler, ctx.settings, d.TASK_PHASE[task], fields)
    mask = ex["targets"][task.lower() + "_mask"].numpy()
    if not mask.any():
        return dict(labels=0, reason=ex["audit"]["C_status"] if task == "C" else "no_genuine_target")
    if ctx.stage == "budget":
        tokens = io.rt.train.effective_tokens({k: value.unsqueeze(0) for k, value in ex["inputs"].items()})
        return dict(labels=int(mask.sum()), tokens=tokens)
    statistical = metrics.statistical_predictions(ep, row, ctx.scaler, task, ex)
    if task == "C":
        available = all(len(val) and np.isfinite(val).all() for val in statistical.values())
        counts = {"low_voltage_ranking": int(mask.sum())}
        common = counts if available else {}
        prior = statistical["history_relative_bias"]
        return dict(labels=int(mask.sum()), fields=counts, common=common,
                    prior_ready=bool(len(prior) and np.isfinite(prior).all()))
    else:
        ids = ex["targets"]["field_index"].numpy()
        counts = field_counts(mask, ids)
        finite = mask.copy()
        for val in statistical.values():
            finite &= np.isfinite(val)
        common = field_counts(finite, ids)
    return dict(labels=int(mask.sum()), fields=counts, common=common)


def scan_car(ctx, db, car, epochs):
    require(ctx.roles[car] == ("validation" if ctx.stage == "calibration" else "source"), "Disallowed vehicle role")
    rows = sorted(d.window_rows(db, car), key=lambda pair: int(pair[0]["span_start_ns"]))
    require(len(rows) == ctx.index["vehicle_windows"].get(car, 0), "Incomplete vehicle index")
    windows, archives, previous_end = [], {}, None
    seen_events, seen_sheet, reject = set(), set(), Counter()
    candidate = Counter()
    for row, info in rows:
        start, end = int(row["span_start_ns"]), int(row["span_end_ns"])
        require((previous_end is None or start > previous_end)
                and start <= int(row["input_start_ns"]) <= int(row["input_end_ns"]) <= end
                and end == int(row["label_end_ns"]) and int(info["start_ns"]) <= start and end <= int(info["end_ns"])
                and row["vehicle_id"] == info["vehicle_id"] == car and row["episode_id"] == info["episode_id"]
                and int(row["input_seconds"]) == int(row["horizon_seconds"]) == 300 and f.truth(row["independent_window"]),
                "Invalid independent L300/H300 episode/window: " + row["window_id"])
        previous_end = end
        ep, local = ctx.archives.bounded(row, info)
        counts, physical, digest = audit_rows(ep, local, seen_events, seen_sheet)
        archives[info["file"]] = info["sha256"]
        times = ep["raw_time_ns"]
        visible_time = (times >= int(row["input_start_ns"])) & (times <= int(row["input_end_ns"]))
        legal = np.zeros(len(times), bool)
        for group in f.groups_for(ep):
            legal |= ep[group + "_valid"].any(axis=1)
        past = times[visible_time & legal]
        gaps = np.diff(np.unique(past))
        obs_seconds = float(gaps[gaps <= ctx.settings["grid_seconds"] * 10**9].sum() / 1e9)
        modes = []
        for col in range(len(f.CATEGORY_NAMES)):
            obs = ep["category_values"][visible_time & ep["category_valid"][:, col], col]
            modes.append(int(obs[-1]) if len(obs) else None)
        w = dict(window_id=row["window_id"], episode_id=row["episode_id"], time_block=int(row["time_block"]),
                 span_start_ns=start, span_end_ns=end, input_start_ns=int(row["input_start_ns"]), input_end_ns=int(row["input_end_ns"]),
                 structure=structure(info), mode=modes, raw_rows=counts, physical_rows=physical,
                 input_observed_seconds=obs_seconds, row_sha256=digest, tasks={}, rejected={})
        if epochs is not None:
            w["cell_epoch"] = bisect_right(epochs, w["input_end_ns"]) - 1
            require(w["cell_epoch"] >= 0, "Window precedes its first episode")
        for task in io.TASKS:
            result = task_data(ep, local, task, ctx, car)
            if result is not None:
                candidate[task] += 1
                if result["labels"]:
                    w["tasks"][task] = result
                else:
                    reject[task + "/" + result["reason"]] += 1
                    w["rejected"][task] = result["reason"]
        # A query with no eligible labels still belongs to the service timeline.
        windows.append(w)
    profile = dict(vehicle_id=car, role=ctx.roles[car], indexed_windows=len(windows),
                   candidate_windows=dict(candidate), rejection_reasons=dict(reject),
                   label_windows={t: sum(t in w["tasks"] for w in windows) for t in io.TASKS},
                   original_event_rows=len(seen_events), physical_sheet_rows=len(seen_sheet), row_intersections=0)
    if ctx.stage == "budget":
        profile["reserved"] = budget.assign_windows(windows)
        if windows:
            first = windows[0]
            layout, modes = first["structure"], first["mode"]
            mode = modes[f.CATEGORY_NAMES.index("run_mode")]
            profile["stratum"] = json.dumps([layout["cells"], layout["probes"], layout["motors"], mode])
        else:
            profile["stratum"] = "no_indexed_window"
    return dict(profile=profile, archives=archives, windows=windows,
                first_operating_data_ns=epochs[0] if epochs else None)


def car_files(folder, car):
    slug = hashlib.sha256(car.encode("utf8")).hexdigest()
    return folder / (slug + ".json.gz"), folder / (slug + ".state.json")


def read_car(folder, car):
    path, _ = car_files(folder, car)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def checkpoint(folder, ctx, car, token, compute):
    path, marker = car_files(folder, car)
    if marker.exists():
        state = b.read_json(marker)
        require(state["vehicle_id"] == car and state["config_sha256"] == token and f.sha256(path) == state["sha256"],
                "Changed vehicle checkpoint: " + car)
        saved = read_car(folder, car)
        require(saved["profile"] == state["profile"] and saved["archives"] == state["archives"]
                and saved["profile"]["vehicle_id"] == car and saved["profile"]["role"] == ctx.roles[car],
                "Vehicle checkpoint contents differ: " + car)
        for name, expected in state["archives"].items():
            ctx.archives.verify(dict(file=name, sha256=expected))
        return state["profile"]
    payload = compute()
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, path)
    f.atomic_json(marker, dict(vehicle_id=car, config_sha256=token, sha256=f.sha256(path),
                              profile=payload["profile"], archives=payload["archives"]))
    return payload["profile"]


def calibration_vehicle(car, result, task, allowed):
    windows = result["windows"]
    support = [i for i, w in enumerate(windows) if task in w["tasks"]][:max(BUDGETS)]
    ordinal = {i: j for j, i in enumerate(support, 1)}
    first = result["first_operating_data_ns"]
    coverage, manifest = [], []
    for i, w in enumerate(windows):
        data = w["tasks"].get(task, {})
        candidate = task in w["tasks"] or task in w["rejected"]
        manifest.append(dict(vehicle_id=car, task=task, window_id=w["window_id"], episode_id=w["episode_id"],
                   span_start_ns=w["span_start_ns"], input_start_ns=w["input_start_ns"], input_end_ns=w["input_end_ns"],
                   span_end_ns=w["span_end_ns"], time_block=w["time_block"], structure=w["structure"],
                   cell_epoch=w["cell_epoch"], row_sha256=w["row_sha256"], physical_rows=w["physical_rows"],
                   candidate=candidate, label_status="ok" if data else w["rejected"].get(task, "not_candidate"),
                   historical_prior_ready=data.get("prior_ready"),
                   support_ordinal=ordinal.get(i), label_fields=data.get("fields", {}), shared_fields=data.get("common", {}),
                   z0_from_arrival=True, query_after_50=len(support) >= 50 and i > support[49],
                   query_after_100=len(support) >= 100 and i > support[99]))
    # Each cohort defines its own time origin. The four arms of the curve share the last one.
    for name, delay, arms in (("arrival", 0, (0,)), ("primary_F50", 50, (0, 50)), ("common_curve", 100, (0, 10, 50, 100))):
        reached = len(support) >= delay
        at = support[delay-1] if delay and reached else -1
        query = windows[at+1:] if reached else []
        if query and delay:
            f.assert_support_before_query([(windows[i]["span_start_ns"], windows[i]["span_end_ns"]) for i in support[:delay]],
                                         query[0]["span_start_ns"])
        scored = Counter()
        blocks = defaultdict(set)
        label_windows = common_windows = 0
        for w in query:
            info = w["tasks"].get(task, {})
            label_windows += bool(set(info.get("fields", {})) & allowed)
            keys = set(info.get("common", {})) & allowed
            common_windows += bool(keys)
            scored.update(keys)
            for field in keys:
                blocks[field].add(w["time_block"])
        qualified = sorted(k for k in scored if scored[k] >= b.MIN_WINDOWS and len(blocks[k]) >= b.MIN_BLOCKS)
        for arm in arms:
            acquired = support[:arm]
            ready = len(acquired) == arm
            fields = sorted({key for i in acquired for key in windows[i]["tasks"][task]["fields"]})
            if arm and task == "C" and not any(windows[i]["tasks"][task]["prior_ready"] for i in acquired):
                fields = []
            end = windows[acquired[-1]]["span_end_ns"] if arm and ready else None
            ready_by = (windows[acquired[-1]]["input_end_ns"] if task == "A" else end) if end is not None else None
            earliest_epoch = windows[acquired[0]]["cell_epoch"] if acquired else None
            changed = sum(w["cell_epoch"] != earliest_epoch for w in query) if task == "C" and arm and ready else 0
            adapted = partial = fallback = 0
            for w in query:
                supported = set(w["tasks"].get(task, {}).get("common", {})) & set(qualified)
                if not supported or not arm:
                    continue
                usable = supported.intersection(fields)
                if task == "C" and w["cell_epoch"] != earliest_epoch:
                    usable.clear()
                if usable == supported:
                    adapted += 1
                elif usable:
                    partial += 1
                else:
                    fallback += 1
            reason = ("insufficient_support" if not reached else "no_later_query" if not query else
                      "no_qualified_query_field" if not qualified else "ok")
            coverage.append(dict(vehicle_id=car, task=task, cohort=name, arm="F"+str(arm) if arm else "Z0",
                support_available=min(len(support), arm), support_ready=ready, support_cutoff_ns=end,
                support_labels_ready_by_ns=ready_by,
                cohort_cutoff_ns=windows[at]["span_end_ns"] if delay and reached else None,
                first_query_span_ns=query[0]["span_start_ns"] if query else None,
                first_query_cutoff_ns=query[0]["input_end_ns"] if query else None,
                wait_for_support_seconds=(ready_by-first)/1e9 if ready_by is not None else (0 if not arm else None),
                wait_for_first_query_seconds=(query[0]["input_end_ns"]-first)/1e9 if query else None,
                indexed_windows=len(windows), pre_budget_z0_windows=(acquired[-1]+1 if ready else len(windows)) if arm else 0,
                query_windows=len(query), candidate_query_windows=sum(task in w["tasks"] or task in w["rejected"] for w in query),
                label_query_windows=label_windows, shared_query_windows=common_windows,
                score_qualified=bool(qualified), qualified_query_fields=qualified, support_fields=fields,
                fields_requiring_z0=sorted(set(qualified)-set(fields)) if arm else [], changed_layout_z0_windows=changed,
                calibration_ready_scored_windows=adapted, partial_z0_scored_windows=partial, full_z0_scored_windows=fallback,
                status=reason))
    return manifest, coverage


def publish_calibration(out, ctx, cars, load, reference):
    coverage = []
    def manifest():
        for car in cars:
            result = load(car)
            for task in io.TASKS:
                allowed = d.task_fields(car, task, ctx.qualified)
                rows, counts = calibration_vehicle(car, result, task, allowed)
                for field in allowed:
                    old = reference[car, task, field]
                    labelled = [r for r in rows if field in r["label_fields"]]
                    shared = [r for r in rows if field in r["shared_fields"]]
                    for prefix, cases, column in (("label", labelled, "label_fields"), ("common", shared, "shared_fields")):
                        require((len(cases), len({r["time_block"] for r in cases}), sum(r[column][field] for r in cases))
                                == tuple(int(old[prefix + suffix]) for suffix in ("_windows", "_time_blocks", "_elements")),
                                f"Z0 manifest does not reproduce seed17 {prefix} coverage: {car}/{task}/{field}")
                coverage.extend(counts)
                yield from rows
    columns = ("vehicle_id task window_id episode_id span_start_ns input_start_ns input_end_ns span_end_ns time_block structure "
               "cell_epoch row_sha256 physical_rows candidate label_status historical_prior_ready support_ordinal label_fields shared_fields z0_from_arrival query_after_50 query_after_100").split()
    io.write_rows(out / "support_query_windows.csv", manifest(), columns)
    io.rt.train.atomic_csv(out / "support_query_coverage.csv", coverage)
    summaries = []
    for key in sorted({(r["task"], r["cohort"], r["arm"]) for r in coverage}):
        group = [r for r in coverage if (r["task"], r["cohort"], r["arm"]) == key]
        summaries.append(dict(task=key[0], cohort=key[1], arm=key[2], registered_cars=len(group),
                              vehicles_with_query=sum(r["query_windows"] > 0 for r in group),
                              score_qualified_cars=sum(r["score_qualified"] for r in group),
                              query_windows=sum(r["query_windows"] for r in group),
                              shared_query_windows=sum(r["shared_query_windows"] for r in group),
                              changed_layout_z0_windows=sum(r["changed_layout_z0_windows"] for r in group),
                              statuses=dict(Counter(r["status"] for r in group))))
    io.rt.train.atomic_csv(out / "cohort_summary.csv", summaries)
    return dict(cohorts=summaries, z0_shared_denominators_recomputed=True, model_predictions_evaluated=False)


def run(args):
    root, out = args.multiseed_dir.resolve(), args.output_dir.resolve()
    top = io.decay_gating_inputs(root)
    c, paths = top["config"], io.data_bindings(top["config"])
    io.separate_output(out, [root, c["seed17_dir"], c["parent_dir"], c["frozen_encoder"]["directory"], paths.base, paths.data, paths.raw_dir,
                             c["supervised_dir"], paths.scaler_path.parent, paths.validation.parent])
    stage, role = args.stage, "validation" if args.stage == "calibration" else "source"
    require(args.pilot_vehicles >= 0, "Pilot size must be nonnegative")
    seconds = getattr(args, "seconds_per_abc_step", None)
    timing_source = getattr(args, "timing_source", None)
    require((seconds is None and timing_source is None) or (seconds is not None and math.isfinite(seconds)
            and seconds > 0 and timing_source and timing_source.strip()), "Supply a positive measured step time and its provenance together")
    run_manifest, scaler, roles, _, index, _ = probe.validate_baseline(paths.data, paths.base, paths.scaler_path, paths.validation)
    require(index["sha256"] == c["index_sha256"] and roles == paths.roles, "Different window index or role list")
    qualified, _ = d.load_qualifications(paths.base / "task_qualification.csv", roles)
    ctx = SimpleNamespace(stage=stage, roles=roles, scaler=scaler, settings=run_manifest["settings"],
                          qualified=qualified, index=index, archives=d.Archives(paths.data, 512 * 2**20))
    cars = sorted(paths.split[role])
    if args.pilot_vehicles:
        cars = sorted(cars, key=lambda car: budget.stable("experiment_pilot", role, car))[:args.pilot_vehicles]
    require(cars, "Empty role pool")
    config = io.configuration(root, c, stage, [sys.modules[__name__], budget])
    config.update(vehicles=cars, role=role, pilot_vehicles=args.pilot_vehicles, independent_windows=True,
                  locked_K=[10,50,100,200] if stage == "budget" else [], support_budgets=list(BUDGETS) if stage == "calibration" else [],
                  measured_seconds_per_abc_step=seconds, timing_source=timing_source,
                  original_settings_sha256=b.canonical_hash(ctx.settings), qualification_sha256=paths.historical["qualification_sha256"])
    timeline, reference = {}, {}
    if stage == "calibration":
        pair = Path(c["seed17_dir"])
        require(f.sha256(pair / "fixed_width_pair_run_report.json") == c["seed17_report_sha256"], "Seed17 report changed")
        report = io.report_at(pair, "fixed_width_pair", "complete_full_source_fixed_width_pair")
        table = io.artifact(pair, report, "scored_fields.csv")
        reference = io.control.keyed([r for r in io.csv_rows(table) if r["arm"] == "fixed_width" and r["method"] == "neural"
                                      and r["scope"] == "shared_statistical"], ("vehicle_id","task","field"))
        config["seed17_reference_sha256"] = report["files"]["scored_fields.csv"]
        timeline = cell_epochs(paths.data / "episodes.csv", set(cars))
    torch.set_num_threads(1)
    with io.run_folder(args, config, paths.data) as (folder, done):
        shards = folder / "vehicles"
        shards.mkdir(exist_ok=True)
        token, profiles = b.canonical_hash(config), {}
        with closing(sqlite3.connect((paths.base / "index.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            for i, car in enumerate(cars, 1):
                profiles[car] = checkpoint(shards, ctx, car, token, lambda: scan_car(ctx, db, car, timeline.get(car)))
                if not done:
                    print(f"[{stage} {i}/{len(cars)}] {car} genuine windows {profiles[car]['label_windows']}", flush=True)
        if not done:
            io.rt.train.atomic_csv(folder / "vehicle_inventory.csv", list(profiles.values()))
            def load(car):
                return read_car(shards, car)
            lines = [f"CORAL decay_gating | {stage} | {role} | cars={len(cars)} | pilot={bool(args.pilot_vehicles)} | optimizer_updates=0"]
            if stage == "calibration":
                detail = publish_calibration(folder, ctx, cars, load, reference)
                cols = "task cohort arm registered_cars vehicles_with_query score_qualified_cars shared_query_windows".split()
                lines.append(" ".join(cols))
                for r in detail["cohorts"]:
                    if (r["cohort"],r["arm"]) in (("arrival","Z0"),("primary_F50","F50"),("common_curve","F100")):
                        lines.append(" ".join(str(r[k]) for k in cols))
            elif args.pilot_vehicles:
                detail = dict(pilot_only=True, planned_training_runs=0)
                lines.append("Source pilot inventory complete. Full-role quota selection is separate.")
            else:
                detail = budget.publish(folder, profiles, load, seconds, timing_source)
                lines.extend(f"{k}={json.dumps(detail[k], ensure_ascii=False)}" for k in (
                    "included_K","omitted_K","common_unique_windows_per_task","distinct_ABC_windows_per_arm",
                    "primary_draw_pairs","planned_training_runs","estimated_training_gpu_hours"))
            io.write_brief(folder, lines)
            io.finish(folder, config, optimizer_updates=0, summary=detail)
        print((folder / "summary_report.txt").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("calibration", "budget"):
        cmd = sub.add_parser(name, help="validation support/query" if name == "calibration" else "source acquisition budget")
        cmd.add_argument("--multiseed-dir", type=Path, required=True)
        cmd.add_argument("--output-dir", type=Path, required=True)
        cmd.add_argument("--pilot-vehicles", type=int, default=0, help="0 = whole role; a positive cap marks a separate pilot")
        cmd.add_argument("--resume", action="store_true")
        if name == "budget":
            cmd.add_argument("--seconds-per-abc-step", type=float, help="Optional measured end-to-end training time for one matched ABC update")
            cmd.add_argument("--timing-source", help="Run/log and device used for the supplied timing")
    run(parser.parse_args())
