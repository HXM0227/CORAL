"""Evaluate calibration."""
import sys
import sampling_keys as sampling
sys.dont_write_bytecode = True

import argparse
import json
import sqlite3
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

import readout_calibration as cal
import freeze_encoder_results as freeze
import prepare_experiments as prep
import train_encoder_seeds as legacy

io, v, d, n = prep.io, legacy.v, prep.d, prep.n
require = io.require
BATCH, SUPPORT = 32, 50
SOURCE_CARS, SOURCE_CANDIDATES = 24, 256


def load_model(config, record, device):
    parent = Path(config["parent_dir"])
    parent_report = io.report_at(parent, v.PREFIX, v.STATUS)
    require(parent_report["exports"]["full"] == config["parent_export"] and
            parent_report["config"]["frozen_encoder"] == config["frozen_encoder"], "Changed fixed_width/frozen_encoder ancestry")
    bundle = v.load_bundle(Path(config["parent_dir"]), device)
    branch = bundle["A"].encoder.branch
    heads = torch.nn.ModuleDict({t: m.head for t, m in bundle.items()})
    for name, module, digest in (("encoder", branch, record["encoder_sha256"]), ("heads", heads, record["heads_sha256"])):
        path = Path(record["branch_directory"]) / (name + ".pt")
        require(io.f.sha256(path) == digest, "Changed seed export: " + str(path))
        module.load_state_dict(torch.load(path, map_location=device, weights_only=True)["state"], strict=True)
    for model in bundle.values():
        require(model.encoder is bundle["A"].encoder, "Different shared encoders")
        model.requires_grad_(False).eval()
    return bundle


def examples(ctx, chunk, task):
    exs, refs = [], []
    for row, episode in chunk:
        ep, local = ctx.archives.bounded(row, episode)
        ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task])
        ex["past_base"] = (torch.from_numpy(v.bc.hybrid.br.protocol_base(ep, local, ctx.scaler)[0])
                           if task == "B" else torch.zeros_like(ex["targets"]["b"]))
        ref = prep.metrics.statistical_predictions(ep, local, ctx.scaler, task, ex)
        rank = None
        if task == "C" and d.real_count(ex):
            rank = io.f.ranking_target(ep, int(row["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                    ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"])
        exs.append(ex)
        refs.append((ref, rank))
    return exs, refs


@torch.inference_mode()
def forward(model, exs, task, device, replay=False):
    inputs, _, base = v.frozen_encoder.st.collate(exs)
    inputs, base = n.to_device(inputs, device), base.to(device)
    result = model(inputs, base)
    if replay:
        positions = v.net.query_positions(inputs, task)
        latent, state = model.encoder(inputs, positions)
        parent = v.net.parent_output(model.parent, inputs, base, latent)
        offset = model.parent.head.offset if task == "C" else None
        reference = model.head(state, inputs, positions, parent, offset)
        require(torch.equal(result[task.lower()], reference[task.lower()]), "Zero-budget frozen forward mismatch")
    predicted = result[task.lower()].cpu().numpy()
    availability = result["prior_available"].cpu().numpy() if task == "C" else None
    for i, ex in enumerate(exs):
        size = ex["inputs"]["x"].shape[1]
        pred = predicted[i, :, :size] if task == "A" else predicted[i, :size]
        require(np.isfinite(pred).all(), "Nonfinite decay_gating prediction: " + ex["audit"]["window_id"])
        yield pred, None if availability is None else availability[i, ex["layout"]["cell"]]


def observation(task, ex, pred, ready, ref, rank, epoch):
    key = task.lower()
    truth, mask = (ex["targets"][key + suffix].numpy() for suffix in ("", "_mask"))
    if not mask.any():
        return None
    if task == "C":
        cells = ex["layout"]["cell"]
        history, current = ref["history_relative_bias"], ref["current_low_voltage"]
        require(np.array_equal(ready, np.isfinite(history)) and rank["eligible"] and
                np.array_equal(mask[cells], rank["eligible_cells"]), "C prior or label disagrees with frozen protocol")
        hist_ok, cur_ok = bool(ready.all()), bool(np.isfinite(current).all())
        return dict(pred=pred[cells], history=history, current=cal.current_like_prior(current, history) if hist_ok and cur_ok else current,
                    epoch=epoch, prior_ready=hist_ok, current_ready=cur_ok, rank=rank,
                    common=all(np.isfinite(x).all() for x in ref.values()))
    ids = np.broadcast_to(ex["targets"]["field_index"].numpy(), truth.shape)
    finite = np.logical_and.reduce([np.isfinite(x) for x in ref.values()])
    fields = {}
    for fid in np.unique(ids[mask]):
        take = mask & (ids == fid)
        fields[n.FIELDS[fid]] = (truth[take], pred[take], ref["history_mean"][take], finite[take])
    return dict(fields=fields)


def stream(ctx, model, car, task, pool, replay=False):
    for start in range(0, len(pool), BATCH):
        chunk = pool[start:start + BATCH]
        exs, refs = examples(ctx, chunk, task)
        for (row, _), ex, (ref, rank), (pred, ready) in zip(chunk, exs, refs, forward(model, exs, task, ctx.device, replay)):
            epoch = bisect_right(ctx.epochs[car], int(row["input_end_ns"])) - 1
            require(epoch >= 0 and ex["audit"]["vehicle_id"] == car, "Unknown epoch or vehicle")
            yield row, observation(task, ex, pred, ready, ref, rank, epoch)


def windows(db, ctx, car, role):
    require(ctx.roles[car] == role, "Disallowed CALIBRATION role: " + car)
    rows = list(d.window_rows(db, car))
    chronological = sorted(rows, key=lambda pair: int(pair[0]["span_start_ns"]))
    last = None
    for r, ep in chronological:
        start, end = int(r["span_start_ns"]), int(r["span_end_ns"])
        require(r["vehicle_id"] == ep["vehicle_id"] == car and r["episode_id"] == ep["episode_id"]
                and int(r["input_seconds"]) == int(r["horizon_seconds"]) == 300 and io.f.truth(r["independent_window"])
                and start <= int(r["input_start_ns"]) <= int(r["input_end_ns"]) <= end == int(r["label_end_ns"])
                and (last is None or last < start), "Broken chronological bound for " + r["window_id"])
        last = end
    return rows, chronological


def source_task(ctx, model, car, task, chronological):
    grid = cal.CAPS if task == "C" else cal.STRENGTHS
    allowed = d.task_fields(car, task, ctx.qualified)
    pool = [item for item in chronological if d.candidate(item[0], task)][:SOURCE_CANDIDATES]
    # Establish the support boundary before forming any network batches. The
    # final 18 support examples never share a forward call with later queries.
    selected = []
    for row, episode in pool:
        ep, local = ctx.archives.bounded(row, episode)
        ex = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task])
        if d.real_count(ex):
            selected.append((row, episode))
            if len(selected) == SUPPORT:
                break
    ids = [r["window_id"] for r, _ in selected]
    cutoff = int(selected[-1][0]["span_end_ns"]) if len(selected) == SUPPORT else None
    panels = {g: cal.Scores() for g in grid}
    if cutoff is not None:
        support = [w for _, w in stream(ctx, model, car, task, selected)]
        require(all(w is not None for w in support), "Source support label changed")
        fits = {g: cal.fit_support(task, support, g) for g in grid}
        after = [item for item in pool if int(item[0]["span_start_ns"]) > cutoff]
        for row, w in stream(ctx, model, car, task, after):
            if w is not None:
                for g, fit in fits.items():
                    panels[g].add(cal.window_scores(task, w, fit, allowed), int(row["time_block"]))
    result = []
    for g, p in panels.items():
        fields = p.fields()
        if fields:
            scores = p.macro(fields)
            result.append(dict(setting=g, model=float(scores[1, 0]), history=float(scores[2, 0]),
                               fields=sorted(fields), query_field_windows=sum(p.counts[f] for f in fields)))
    return dict(scores=result, support_ids=ids, support_cutoff_ns=cutoff, candidate_windows=len(pool))


def locked_settings(records):
    locked, table = {}, []
    for task in io.TASKS:
        grid = cal.CAPS if task == "C" else cal.STRENGTHS
        arms = {}
        for arm in ("model", "history"):
            avgs = {}
            for g in grid:
                scores = [r[arm] for rec in records if rec["task"] == task for r in rec["scores"] if r["setting"] == g]
                require(len(scores) >= 2, "Fewer than two score-qualified pseudo-cars for " + task)
                avgs[g] = mean(scores)
                table.append(dict(task=task, arm=arm, setting=g, vehicles=len(scores), value=avgs[g]))
            arms[arm] = (max if task == "C" else min)(avgs, key=avgs.get)
        locked[task] = arms
    return locked, table


def saved(out, key, token, compute):
    path = out / (io.b.canonical_hash(key) + ".json")
    if path.exists():
        item = io.b.read_json(path)
        data = item["data"]
        require(data["key"] == key and data["config_sha256"] == token and
                io.b.canonical_hash(data) == item["sha256"], "Changed CALIBRATION checkpoint: " + str(key))
        return data["result"]
    result = compute()
    data = dict(key=key, config_sha256=token, result=result)
    io.f.atomic_json(path, dict(data=data, sha256=io.b.canonical_hash(data)))
    return result


def score_validation(ctx, model, car, task, rows, manifest, coverage, archived, setting):
    allowed = d.task_fields(car, task, ctx.qualified)
    qualified = set(json.loads(coverage["qualified_query_fields"]))
    require(qualified <= allowed, "Manifest contains unregistered score field")
    by_id = {r["window_id"]: r for r in manifest}
    require(len(rows) == len(manifest) == len(by_id) and all(r["window_id"] in by_id for r, _ in rows),
            "CALIBRATION manifest/index window identity mismatch")
    for r, ep in rows:
        m = by_id[r["window_id"]]
        require(m["episode_id"] == ep["episode_id"] and int(m["time_block"]) == int(r["time_block"])
                and all(str(r[k]) == str(m[k]) for k in ("span_start_ns","input_start_ns","input_end_ns","span_end_ns"))
                and io.f.truth(m["candidate"]) == d.candidate(r, task)
                and int(m["cell_epoch"]) == bisect_right(ctx.epochs[car], int(r["input_end_ns"])) - 1,
                "Window bindings differ: " + r["window_id"])
    pool = [pair for pair in rows if d.candidate(pair[0], task)]
    ids = [m["window_id"] for m in manifest if m["support_ordinal"] and int(m["support_ordinal"]) <= SUPPORT]
    require(len(ids) == int(coverage["support_available"]) and
            [int(by_id[k]["support_ordinal"]) for k in ids] == list(range(1, len(ids) + 1)), "Support order differs")
    cutoff = int(by_id[ids[-1]]["span_end_ns"]) if len(ids) == SUPPORT else None
    require((str(cutoff) if cutoff is not None else "") == coverage["support_cutoff_ns"], "Wrong support cutoff")
    for m in manifest:
        require(io.f.truth(m["query_after_50"]) == (cutoff is not None and int(m["span_start_ns"]) > cutoff),
                "Support and query timeline changed")
    candidates = {r["window_id"]:(r, ep) for r, ep in pool}
    support_pool = [candidates[k] for k in ids] if cutoff is not None else []
    support = [w for _, w in stream(ctx, model, car, task, support_pool)]
    require(all(w is not None for w in support), "Missing genuine support")
    start = time.perf_counter()
    fit = cal.fit_support(task, support, setting["model"])
    if setting["history"] != setting["model"]:
        fit["history"] = cal.fit_support(task, support, setting["history"])["history"]
    fitting_seconds = time.perf_counter() - start
    arrival, query = cal.Scores(), cal.Scores()
    empty = cal.fit_support(task, [], 0)
    actual = Counter()
    for r, w in stream(ctx, model, car, task, pool, replay=True):
        m = by_id[r["window_id"]]
        require((w is not None) == (m["label_status"] == "ok"), "Label presence differs on " + r["window_id"])
        if w is None:
            continue
        if task == "C":
            counts = {cal.RANK: int(w["rank"]["eligible_cells"].sum())} if w["common"] else {}
        else:
            counts = {f: int(a[3].sum()) for f, a in w["fields"].items() if a[3].any()}
        require(counts == json.loads(m["shared_fields"]), "Per-window common denominator changed: " + r["window_id"])
        block = int(r["time_block"])
        arrival.add(cal.window_scores(task, w, empty, allowed), block)
        if io.f.truth(m["query_after_50"]):
            values = cal.window_scores(task, w, fit, allowed)
            query.add(values, block)
            actual["shared_windows"] += bool(values)
            flags = [values[f][1] for f in qualified.intersection(values)]
            if flags:
                actual["adaptable" if all(flags) else "partial_fallback" if any(flags) else "full_fallback"] += 1
    keys = ("ndcg", "recall") if task == "C" else ("normalized_mae",)
    require(query.fields() == qualified and actual["shared_windows"] == int(coverage["shared_query_windows"]),
            "F50 score denominator differs: " + car + "/" + task)
    require(arrival.fields() == {a["field"] for a in archived if io.f.truth(a["common_qualified"])},
            "Arrival score qualifications differ: " + car + "/" + task)
    errors = []
    for a in archived:
        field = a["field"]
        if field in allowed:
            require(arrival.counts[field] == int(a["common_windows"]) and len(arrival.blocks[field]) == int(a["common_time_blocks"]),
                    "Archived arrival windows or blocks differ")
        if field in arrival.fields():
            for i, k in enumerate(keys):
                delta = abs(float(a[k]) - arrival.field_mean(field)[0, i])
                require(delta <= 1e-6, f"Archived {car}/{task}/{field}/{k} Z0 differs by {delta}")
                errors.append(float(delta))
    field_rows, scores = [], []
    for field in sorted(qualified):
        for i, k in enumerate(keys):
            z, adapted, prior = map(float, query.field_mean(field)[:, i])
            field_rows.append(dict(field=field, metric=k, z0=z, f50=adapted, history_f50=prior,
                                   windows=query.counts[field], blocks=len(query.blocks[field]), fallback=query.fallback[field]))
    if qualified:
        for i, k in enumerate(keys):
            z, adapted, prior = map(float, query.macro(qualified)[:, i])
            scores.append(dict(metric=k, z0=z, f50=adapted, history_f50=prior,
                               benefit=(adapted-z if task == "C" else z-adapted)))
    return dict(fields=field_rows, scores=scores, fit=fit, support_ids=ids, status=coverage["status"],
                support_cutoff_ns=cutoff, first_query_span_ns=coverage["first_query_span_ns"],
                wait_for_support_seconds=coverage["wait_for_support_seconds"],
                wait_for_first_query_seconds=coverage["wait_for_first_query_seconds"],
                fitting_seconds=fitting_seconds, replay_windows=len(pool),
                max_arrival_score_error=max(errors, default=None), **{k:actual[k] for k in
                ("shared_windows","adaptable","partial_fallback","full_fallback")})


def publish(out, records, groups):
    panels, costs, details, car_means = [], [], [], []
    for r in records:
        key = {k:r[k] for k in ("seed","vehicle_id","task")}
        details.extend(dict(key, **f) for f in r["fields"])
        panels.extend(dict(key, **s) for s in r["scores"])
        costs.append({k:v for k,v in r.items() if k not in ("fields","scores","support_ids")})
    services = []
    for seed in io.SEEDS:
        for task in io.TASKS:
            cars = [r for r in records if r["task"] == task and r["seed"] == seed]
            waits = [float(r["wait_for_support_seconds"]) for r in cars if r["wait_for_support_seconds"] != ""]
            services.append(dict(seed=seed, task=task, registered_cars=len(cars),
                support_ready_cars=len(waits), score_qualified_cars=sum(bool(r["scores"]) for r in cars),
                support_wait_median_seconds=float(np.median(waits)) if waits else None,
                support_wait_p90_seconds=float(np.quantile(waits,.9)) if waits else None,
                **{k:sum(r[k] for r in cars) for k in ("shared_windows","adaptable","partial_fallback","full_fallback","replay_windows")},
                calibration_fit_seconds=sum(r["fitting_seconds"] for r in cars)))
    summary = []
    for task, metric in (*freeze.PRIMARY, ("C","recall")):
        selected = sorted((r for r in panels if (r["task"], r["metric"]) == (task,metric)), key=lambda r:r["vehicle_id"])
        per_car = []
        for car, group in groupby(selected, key=lambda r:r["vehicle_id"]):
            rows = list(group)
            require(sorted(r["seed"] for r in rows) == list(io.SEEDS), "Missing seed for paired score")
            item = dict(task=task, metric=metric, vehicle_id=car,
                        **{k:mean(r[k] for r in rows) for k in ("benefit","z0","f50","history_f50")},
                        new_seed_benefit=mean(r["benefit"] for r in rows if r["seed"] != 17))
            per_car.append(item)
        require(per_car, "No qualified F50 vehicles for " + task)
        car_means.extend(per_car)
        sensitivity = freeze.paired_stats([dict(r, benefit=r["new_seed_benefit"]) for r in per_car], groups)
        summary.append(dict(task=task, metric=metric, **freeze.paired_stats(per_car, groups),
            **{k:mean(r[k] for r in per_car) for k in ("z0","f50","history_f50")},
            benefit_p10=float(np.quantile([r["benefit"] for r in per_car], .1)), holm_p=None,
            seed29_43_benefit=sensitivity["mean_benefit"], seed29_43_ci95_low=sensitivity["ci95_low"],
            seed29_43_ci95_high=sensitivity["ci95_high"]))
    freeze.adjust_holm(summary)
    for name, rows in (("field_scores",details),("service_and_calibration",costs),("paired_per_seed",panels),
                       ("paired_vehicles",car_means),("service_summary",services),("paired_summary",summary)):
        io.rt.train.atomic_csv(out / (name+".csv"), rows)
    cols = "task metric vehicles z0 f50 mean_benefit ci95_low ci95_high wins losses ties holm_p".split()
    io.write_brief(out, ["CORAL decay_gating | CALIBRATION validation | first 50 labelled windows | seeds 17,29,43 | batch=32",
                         " ".join(cols), *[" ".join(str(r[k]) if r[k] is not None else "NA" for k in cols) for r in summary]])


def run(args):
    root, prep_dir, sealed, out = [p.resolve() for p in (args.multiseed_dir, args.calibration_dir, args.freeze_dir, args.output_dir)]
    top = io.decay_gating_inputs(root)
    c = top["config"]
    paths = io.data_bindings(c)
    io.separate_output(out, [root, prep_dir, sealed, c["parent_dir"], c["seed17_dir"], c["frozen_encoder"]["directory"],
                       paths.data, paths.raw_dir, paths.base, c["supervised_dir"], paths.validation.parent, paths.scaler_path.parent])
    val = sorted(paths.split["validation"])
    src = sorted(paths.split["source"], key=lambda car: prep.budget.stable(sampling.CALIBRATION_ORDER, car))[:SOURCE_CARS]
    digest = io.f.sha256(root / "decay_gating_seeds_run_report.json")
    pr = io.report_at(prep_dir, "calibration", "complete_calibration")
    fr = io.report_at(sealed, "freeze_decay_gating", "complete_freeze_decay_gating")
    for report in (pr, fr):
        require(report["config"]["decay_gating_report_sha256"] == digest and report["config"]["multiseed_dir"] == str(root),
                "Phase II inputs belong to another decay_gating run")
        io.control.check_code(report["config"])
    require(pr["config"]["role"] == "validation" and pr["config"]["vehicles"] == val and not pr["config"]["pilot_vehicles"],
            "Full validation manifest required")
    manifest = io.artifact(prep_dir, pr, "support_query_windows.csv")
    coverage = {(r["vehicle_id"], r["task"]):r for r in io.csv_rows(io.artifact(prep_dir, pr, "support_query_coverage.csv"))
                if r["cohort"] == "primary_F50" and r["arm"] == "F50"}
    frozen = io.b.read_json(io.artifact(sealed, fr, "freeze_manifest.json"))
    require(frozen["source_vehicles"] == sorted(paths.split["source"]) and frozen["validation_vehicles"] == val
            and frozen["index_sha256"] == c["index_sha256"] == io.f.sha256(paths.base/"index.sqlite")
            and {r["seed"] for r in frozen["models"]} == set(io.SEEDS), "Frozen input identity differs")
    records = {r["seed"]: r for r in frozen["models"]}
    archived = defaultdict(list)
    for seed, record in records.items():
        require(all(record[k] == top["exports"][str(seed)][k] for k in ("encoder_sha256","heads_sha256")),
                "Freeze manifest weights differ from the original seed export")
    for r in io.csv_rows(io.artifact(sealed, fr, "decay_gating_fields.csv")):
        archived[int(r["seed"]), r["vehicle_id"], r["task"]].append(r)
    require(io.f.sha256(paths.data / "episodes.csv") == paths.prepared["episode_manifest_sha256"], "Episode manifest changed")
    qualified, _ = d.load_qualifications(paths.base/"task_qualification.csv", paths.roles)
    ctx = SimpleNamespace(qualified=qualified, roles=paths.roles, device=c["device"], scaler=paths.scaler,
                          settings=paths.prepared["settings"], archives=d.Archives(paths.data, 512*2**20),
                          epochs=prep.cell_epochs(paths.data/"episodes.csv", set(src+val)))
    require(ctx.device != "cuda" or torch.cuda.is_available(), "Archived CUDA device is unavailable")
    config = io.configuration(root, c, "calibration_f50", [sys.modules[__name__], cal, freeze, prep, prep.budget])
    config.update(source_vehicles=src, source_candidate_cap=SOURCE_CANDIDATES, tuning_seed=17, regression_grid=list(cal.STRENGTHS),
                  rank_caps=list(cal.CAPS), rank_weights=list(cal.ALPHAS), support=SUPPORT, batch=BATCH, device=ctx.device,
                  prep_report=io.f.sha256(prep_dir/"calibration_run_report.json"), freeze_report=io.f.sha256(sealed/"freeze_decay_gating_run_report.json"),
                  manifest_sha256=pr["files"][manifest.name], model_exports=top["exports"])
    torch.set_num_threads(c["settings"]["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = c["tf32_matmul"]
    torch.backends.cudnn.allow_tf32 = c["tf32_cudnn"]
    torch.use_deterministic_algorithms(c["deterministic_algorithms"])
    config["runtime"] = dict(device_name=torch.cuda.get_device_name(ctx.device) if torch.device(ctx.device).type == "cuda" else "CPU",
                             cuda_runtime=torch.version.cuda, cpu_threads=torch.get_num_threads(),
                             tf32_matmul=c["tf32_matmul"], tf32_cudnn=c["tf32_cudnn"],
                             deterministic_algorithms=c["deterministic_algorithms"])
    token = io.b.canonical_hash(config)
    groups = {r["vehicle_id"]: ("pack",r["pack_group"]) for r in io.csv_rows(paths.data/"metadata_used.csv")
              if r["vehicle_id"] in val and r["pack_group"].strip()}
    with io.run_folder(args, config, paths.data) as (folder, done):
        if not done:
            shards = folder/"checkpoints"
            shards.mkdir(exist_ok=True)
            results = []
            with closing(sqlite3.connect((paths.base/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
                bundle = load_model(c, records[17], ctx.device)
                tune = []
                for i, car in enumerate(src, 1):
                    _, chronological = windows(db, ctx, car, "source")
                    for _, ep in chronological:
                        ctx.archives.verify(ep)
                    for t in io.TASKS:
                        rec = saved(shards, ["source",car,t], token, lambda:source_task(ctx,bundle[t],car,t,chronological))
                        tune.append(dict(rec, vehicle_id=car, task=t))
                    print(f"[source {i}/{len(src)}] {car}", flush=True)
                lock, comparison = locked_settings(tune)
                io.f.atomic_json(folder/"source_lock.json", dict(settings=lock, seed=17, vehicles=src, source_scores=comparison))
                lock_sha = io.f.sha256(folder/"source_lock.json")
                for seed in io.SEEDS:
                    if seed != 17:
                        del bundle
                        bundle = load_model(c, records[seed], ctx.device)
                    seen = []
                    for car, rows in groupby(io.csv_rows(manifest), key=lambda r:r["vehicle_id"]):
                        indexed, _ = windows(db, ctx, car, "validation")
                        for _, ep in indexed:
                            ctx.archives.verify(ep)
                        seen.append(car)
                        by_task = {t:list(g) for t,g in groupby(rows, key=lambda r:r["task"])}
                        for t in io.TASKS:
                            rec = saved(shards, [seed,car,t,lock_sha], token,
                                lambda:score_validation(ctx,bundle[t],car,t,indexed,by_task[t],coverage[car,t],
                                                        archived[seed,car,t],lock[t]))
                            results.append(dict(rec, seed=seed, vehicle_id=car, task=t))
                        print(f"[CALIBRATION seed {seed} {len(seen)}/{len(val)}] {car}", flush=True)
                    require(seen == val, "Validation manifest cohort incomplete")
            publish(folder, results, groups)
            io.finish(folder, config, optimizer_updates=0, calibrated_support_windows=SUPPORT, source_lock_sha256=lock_sha)
        print((folder/"summary_report.txt").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("multiseed-dir", "calibration-dir", "freeze-dir", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
