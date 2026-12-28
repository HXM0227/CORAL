"""Freeze encoder results."""
import sys
sys.dont_write_bytecode = True

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

import experiment_inputs as io
import fit_fixed_width as v
import ridge_encoder

require = io.require
BASELINES = {"A": "random_forest", "B": "mlp", "C": "transformer"}
PRIMARY = (("A", "normalized_mae"), ("B", "normalized_mae"), ("C", "ndcg"))
RESAMPLES, RANDOM_SEED, TIE = 20000, 20261124, 1e-12


def report_files(root, run, names):
    for name in names:
        io.artifact(root, run, name)
    return {name: run["files"][name] for name in names}


def model_lineage(root, top, seed):
    c = top["config"]
    if seed == 17:
        directory, subdir = Path(c["seed17_dir"]).resolve(), "fixed_width/"
        run = io.report_at(directory, "fixed_width_pair", "complete_full_source_fixed_width_pair")
        old = run["config"]
        require(io.f.sha256(directory / "fixed_width_pair_run_report.json") == c["seed17_report_sha256"]
                and old["version"] == "CORAL-full-source-fixed_width-pair-b32-1"
                and old["adaptation_seed"] == 17 and old["widths_by_arm"]["fixed_width"] == [12]
                and run["updates_per_arm"] == 16000 and old["inference_batch_size"] == 32
                and all(old[k] == c[k] for k in (*io.control.BINDINGS, "inventory", "frozen_encoder", "settings", "parent_dir", "parent_export")),
                "Seed 17 is not the selected fixed-width run")
        export = run["exports"]["fixed_width"]
        identity = dict(variant="fixed_width", encoder_version=old["encoder_versions"]["fixed_width"], parent_encoder_version="fixed_width",
                        parent=c["parent_export"], config_sha256=run["config_sha256"])
        logs = ("training_log.csv", "source_coverage.csv")
        prefix = "fixed_width_pair"
    else:
        directory, subdir = root / f"seed{seed}", ""
        run = io.report_at(directory, "decay_gating", "complete_decay_gating_seed")
        require(run["config"] == dict(c, adaptation_seed=seed, settings=dict(c["settings"], seed=seed)),
                "New seed uses a different parent, data, runtime or recipe")
        io.artifact(root, top, f"seed{seed}/decay_gating_run_report.json")
        export = {k: run[k] for k in ("encoder_sha256", "heads_sha256")}
        identity = dict(variant="fixed12", encoder_version="decay_gating", parent_encoder_version="fixed_width",
                        parent_export=c["parent_export"], adaptation_seed=seed, config_sha256=run["config_sha256"])
        logs = ("fit/training_log.csv", "fit/source_coverage.csv")
        prefix = "decay_gating"
    require(export == top["exports"][str(seed)], "Seed weights differ from the multiseed record")
    enc = io.artifact(directory, run, subdir + "encoder.pt", export["encoder_sha256"])
    heads = io.artifact(directory, run, subdir + "heads.pt", export["heads_sha256"])
    branch = torch.load(enc, map_location="cpu", weights_only=True)
    tasks = torch.load(heads, map_location="cpu", weights_only=True)
    require(branch["identity"] == identity and bool(branch["state"])
            and tasks["identity"] == dict(identity, encoder_sha256=export["encoder_sha256"])
            and {key.split(".")[0] for key in tasks["state"]} == set(io.TASKS),
            "ABC head payload does not bind the selected encoder")
    head_hashes = {task: v.frozen_encoder.tensor_digest({k: t for k, t in tasks["state"].items() if k.startswith(task + ".")})
                   for task in io.TASKS}
    files = report_files(directory, run, (*logs, "scored_fields.csv"))
    steps = [int(r["step"]) for r in io.csv_rows(directory / logs[0])]
    require(steps == list(range(1, 16001)), "Training steps incomplete")
    cars = set(c["inventory"]["source_vehicles"])
    presentations = defaultdict(int)
    for r in io.csv_rows(directory / logs[1]):
        require(r["vehicle_id"] in cars and int(r["distinct_windows"]) > 0, "Invalid source coverage")
        if seed != 17:
            require(int(r["source_window_pool"]) == int(r["distinct_windows"]), "Incomplete source coverage")
        presentations[r["task"]] += int(r["presentations_per_arm" if seed == 17 else "presentations_per_variant"])
    require(presentations == dict.fromkeys(io.TASKS, 16000 * 32), "Source presentations differ from decay_gating")
    record = dict(seed=seed, directory=str(directory), branch_directory=str(enc.parent),
                  report_sha256=io.f.sha256(directory / (prefix + "_run_report.json")), **export,
                  abc_head_tensor_sha256=head_hashes, files=files)
    rows = [r for r in io.csv_rows(directory / "scored_fields.csv") if seed != 17 or r["arm"] == "fixed_width"]
    return record, rows, run


def sign_p(positive, negative):
    n = positive + negative
    if not n:
        return 1.
    return min(1., 2 * sum(math.comb(n, j) for j in range(min(positive, negative) + 1)) / (2 ** n))


def paired_stats(rows, groups):
    benefit = np.array([r["benefit"] for r in rows])
    by_unit = defaultdict(list)
    for row in rows:
        by_unit[groups.get(row["vehicle_id"], ("vehicle", row["vehicle_id"]))].append(row["benefit"])
    units = list(by_unit.values())
    totals = np.array([sum(x) for x in units])
    counts = np.array([len(x) for x in units])
    unit_means = totals / counts
    rng = np.random.default_rng(RANDOM_SEED)
    sampled = []
    if len(units) >= 2:
        for _ in range(RESAMPLES // 500):
            take = rng.integers(0, len(units), size=(500, len(units)))
            sampled.extend(totals[take].sum(1) / counts[take].sum(1))
    low, high = np.percentile(sampled, [2.5, 97.5]) if sampled else (None, None)
    wins, losses = int((benefit > TIE).sum()), int((benefit < -TIE).sum())
    return dict(vehicles=len(rows), resampling_units=len(units), mean_benefit=float(benefit.mean()),
                median_benefit=float(np.median(benefit)), ci95_low=low, ci95_high=high,
                wins=wins, losses=losses, ties=len(rows)-wins-losses,
                sign_p=sign_p(int((unit_means > TIE).sum()), int((unit_means < -TIE).sum())))


def adjust_holm(summary):
    primary = sorted((r for r in summary if (r["task"], r["metric"]) in PRIMARY), key=lambda r: r["sign_p"])
    require(len(primary) == len(PRIMARY), "Incomplete primary comparison family")
    adjusted = 0.
    for i, row in enumerate(primary):
        adjusted = max(adjusted, min(1., (len(primary) - i) * row["sign_p"]))
        row["holm_p"] = adjusted


def compare(cars, runs, external, pack_groups):
    paired, fields = [], []
    for task, method in BASELINES.items():
        base = v.table(external, cars, task, method)
        for seed, rows in runs.items():
            model = v.table(rows, cars, task, "neural")
            _, vehicles = v.pair(model, base, "decay_gating_vs_" + method)
            fields.extend(dict(r, seed=seed, baseline_method=method) for r in model[0])
            for r in vehicles:
                paired.append(dict(task=task, metric=r["metric"], vehicle_id=r["vehicle_id"], seed=seed,
                                   baseline_method=method, qualified_fields=r["qualified_fields"],
                                   decay_gating=r["P"], baseline=r["R"], benefit=r["P_benefit"]))
    means, summaries = [], []
    for task, metric in (*PRIMARY, ("C", "recall")):
        selected = [r for r in paired if (r["task"], r["metric"]) == (task, metric)]
        by_car = defaultdict(dict)
        for r in selected:
            by_car[r["vehicle_id"]][r["seed"]] = r
        for car, seeds in sorted(by_car.items()):
            require(set(seeds) == set(io.SEEDS) and len({r["baseline"] for r in seeds.values()}) == 1,
                    "Incomplete paired vehicle")
            scores = [seeds[s]["decay_gating"] for s in io.SEEDS]
            gains = [seeds[s]["benefit"] for s in io.SEEDS]
            means.append(dict(task=task, metric=metric, vehicle_id=car, baseline_method=BASELINES[task],
                              baseline=seeds[17]["baseline"], seed17=scores[0], seed29=scores[1], seed43=scores[2],
                              decay_gating=mean(scores), benefit=mean(gains), new_seed_benefit=mean(gains[1:])))
        panel = [r for r in means if (r["task"], r["metric"]) == (task, metric)]
        scores = [mean(r[f"seed{s}"] for r in panel) for s in io.SEEDS]
        sensitivity = paired_stats([dict(r, benefit=r["new_seed_benefit"]) for r in panel], pack_groups)
        summaries.append(dict(task=task, metric=metric, baseline_method=BASELINES[task], baseline=mean(r["baseline"] for r in panel),
                              decay_gating=mean(scores), seed_sd=stdev(scores), seed29_43=mean(scores[1:]),
                              seed29_43_benefit=sensitivity["mean_benefit"], seed29_43_ci95_low=sensitivity["ci95_low"],
                              seed29_43_ci95_high=sensitivity["ci95_high"], holm_p=None,
                              **paired_stats(panel, pack_groups)))
    adjust_holm(summaries)
    return fields, paired, means, summaries


def verify_macros(paired, summaries, per_seed, stored, external, original):
    def close(actual, saved):
        return math.isclose(actual, float(saved), rel_tol=0, abs_tol=1e-12)
    keys = ("task", "metric")
    indexed = io.control.keyed(stored, keys)
    ext = io.control.keyed(external, ("task", "metric", "method"))
    pair17 = io.control.keyed(original, keys)
    reported = {(r["task"], r["metric"], int(r["seed"])): r for r in per_seed}
    require(len(per_seed) == len(reported) == 12 and len(indexed) == 4, "Incomplete seed summaries")
    for r in summaries:
        t, m = r["task"], r["metric"]
        prev, ref, first = indexed[t,m], ext[t,m,BASELINES[t]], pair17[t,m]
        require(int(prev["vehicles"]) == int(ref["vehicles_scored"]) == int(first["vehicles_scored"]) == r["vehicles"]
                and close(r["decay_gating"], prev["mean"]) and close(r["seed_sd"], prev["seed_sd"])
                and close(r["seed29_43"], prev["new_seeds_mean"]) and close(r["baseline"], ref["baseline"]),
                f"Archived macro or denominator differs: {t}/{m}")
        for seed in io.SEEDS:
            panel = [x["decay_gating"] for x in paired if (x["task"], x["metric"], x["seed"]) == (t,m,seed)]
            item = reported[t,m,seed]
            require(len(panel) == r["vehicles"] == int(item["vehicles"]) and close(mean(panel), item["value"])
                    and close(mean(panel), prev[f"seed{seed}"]) and (seed != 17 or close(mean(panel), first["fixed_width"])),
                    f"Archived result differs: {seed}/{t}/{m}")


def run(args):
    root, ext_dir, out = (p.resolve() for p in (args.multiseed_dir, args.comparison_dir, args.output_dir))
    top = io.decay_gating_inputs(root)
    c, paths = top["config"], io.data_bindings(top["config"])
    parent, frozen_encoder = Path(c["parent_dir"]).resolve(), Path(c["frozen_encoder"]["directory"]).resolve()
    io.separate_output(out, [root, ext_dir, parent, frozen_encoder, c["seed17_dir"], paths.data, paths.base, paths.raw_dir,
                             c["supervised_dir"], paths.scaler_path.parent, paths.validation.parent])
    require(io.f.sha256(paths.base / "index.sqlite") == c["index_sha256"], "Frozen window index changed")
    par = io.report_at(parent, v.PREFIX, v.STATUS)
    require(par["exports"]["full"] == c["parent_export"] and par["config"]["frozen_encoder"] == c["frozen_encoder"]
            and c["parent_export"]["same_encoder_object_for_ABC"], "Wrong fixed_width parent")
    io.artifact(parent, par, "full/shared_encoder.pt", c["parent_export"]["encoder_sha256"])
    io.artifact(parent, par, "full/task_heads.pt", c["parent_export"]["heads_sha256"])
    ancestor = io.report_at(frozen_encoder, v.comparison.FROZEN_ENCODER_PREFIX, v.comparison.FROZEN_ENCODER_STATUS)
    require(io.f.sha256(frozen_encoder / "shared_refine_run_report.json") == c["frozen_encoder"]["report_sha256"], "Wrong frozen_encoder parent")
    io.artifact(frozen_encoder, ancestor, "shared_encoder.pt", c["frozen_encoder"]["encoder_sha256"])
    io.artifact(frozen_encoder, ancestor, "frozen_heads.pt", c["frozen_encoder"]["heads_sha256"])
    lineage = io.b.read_json(io.artifact(frozen_encoder, ancestor, "abc_lineage.json"))
    require(lineage["source_statistics_unchanged"] and lineage["same_encoder_object_for_ABC"], "Wrong shared frozen_encoder lineage")
    ext = io.report_at(ext_dir, v.comparison.PREFIX, v.comparison.STATUS)
    ec = ext["config"]
    require(ext["full_development_cohort"] and ec["version"] == v.comparison.VERSION and ec["frozen_encoder"] == c["frozen_encoder"]
            and all(c[k] == ec[k] for k in io.control.BINDINGS) and ec["scope"] == c["evaluation_scope"]
            and ec["a_query_rule"] == "all_original_positions_in_frozen_mask"
            and ec["training_roles"] == ["source"] and ec["evaluation_roles"] == ["validation"]
            and ec["baseline_options"]["seed"] == 17, "Incompatible external comparison")
    cars = set(paths.split["validation"])
    ext_files = report_files(ext_dir, ext, ("comparison_summary.csv", "per_vehicle_fields.csv"))
    external = [r for r in io.csv_rows(ext_dir / "per_vehicle_fields.csv") if r["method"] == BASELINES.get(r["task"])]
    top_files = report_files(root, top, ("per_seed.csv", "multiseed_summary.csv"))
    models, rows = [], {}
    for seed in io.SEEDS:
        model, rows[seed], run_report = model_lineage(root, top, seed)
        models.append(model)
        if seed == 17:
            original = run_report["comparisons"]
            require(run_report["config"]["parent_report_sha256"] == io.f.sha256(parent / (v.PREFIX + "_run_report.json")),
                    "Seed 17 parent report changed")
    for table in [external, *rows.values()]:
        require({r["vehicle_id"] for r in table} == cars and all(r["role"] == "validation" for r in table),
                "Development cohort differs from the frozen roles")
    config = io.configuration(root, c, "freeze_decay_gating", [sys.modules[__name__], ridge_encoder])
    config.update(comparison_dir=str(ext_dir), comparison_report_sha256=io.f.sha256(ext_dir / (v.comparison.PREFIX + "_run_report.json")),
                  external_files=ext_files, archived_tables=top_files, models=models, resamples=RESAMPLES,
                  bootstrap_seed=RANDOM_SEED, sign_tie_absolute_tolerance=TIE, primary=list(map(list, PRIMARY)))
    with io.run_folder(args, config, paths.data) as (folder, done):
        if not done:
            groups = {r["vehicle_id"]: ("pack", r["pack_group"]) for r in io.csv_rows(paths.data / "metadata_used.csv")
                      if r["vehicle_id"] in cars and r["pack_group"].strip()}
            fields, paired, means, summary = compare(cars, rows, external, groups)
            stored = list(io.csv_rows(root / "multiseed_summary.csv"))
            verify_macros(paired, summary, list(io.csv_rows(root / "per_seed.csv")), stored,
                          list(io.csv_rows(ext_dir / "comparison_summary.csv")), original)
            verify_macros(paired, summary, list(io.csv_rows(root / "per_seed.csv")), top["summary"],
                          list(io.csv_rows(ext_dir / "comparison_summary.csv")), original)
            for name, values in (("per_seed", list(io.csv_rows(root / "per_seed.csv"))), ("multiseed_summary", stored),
                                 ("decay_gating_fields", fields), ("reference_fields", external), ("paired_per_seed", paired),
                                 ("paired_vehicles", means), ("paired_summary", summary)):
                io.rt.train.atomic_csv(folder / (name + ".csv"), values)
            io.f.atomic_json(folder / "freeze_manifest.json", dict(models=models, fixed_width_parent=c["parent_export"],
                frozen_encoder=c["frozen_encoder"], frozen_encoder_shared_lineage=lineage, split_sha256=io.b.canonical_hash(paths.split),
                statistical_branch=dict(implementation="ridge_encoder.statistics", version=ridge_encoder.VERSION,
                    feature_width=ridge_encoder.FEATURE_WIDTH, code_sha256=config["code_sha256"]["ridge_encoder.py"],
                    source_scaler_sha256=c["scaler_sha256"]),
                validation_vehicles=sorted(cars), source_vehicles=sorted(paths.split["source"]),
                scaler_file=str(paths.scaler_path), scaler_sha256=c["scaler_sha256"], protocol_sha256=paths.scaler["protocol_sha256"],
                input_validation_sha256=c["input_validation_sha256"], evaluation_index=str(paths.base / "index.sqlite"),
                window_manifest_sha256=paths.prepared["window_manifest_sha256"], episode_manifest_sha256=paths.prepared["episode_manifest_sha256"],
                field_dictionary=list(v.n.FIELDS), evaluation_scope=c["evaluation_scope"], parent_dir=str(parent), seed17_dir=c["seed17_dir"],
                metadata_sha256=paths.scaler["metadata_sha256"], index_sha256=c["index_sha256"],
                qualification_sha256=paths.historical["qualification_sha256"], original_code_sha256=c["code_sha256"],
                original_runtime={k: c[k] for k in io.control.RUNTIME}, external_files=ext_files))
            lines = ["CORAL decay_gating | archived development comparison | seeds 17,29,43",
                     "task metric baseline_method vehicles decay_gating baseline mean_benefit ci95_low ci95_high wins losses ties holm_p"]
            keys = lines[1].split()
            for row in summary:
                lines.append(" ".join("NA" if row[k] is None else str(row[k]) for k in keys))
            io.write_brief(folder, lines)
            io.finish(folder, config, source_report=top["config_sha256"], evaluation="archived_vehicle_fields", optimizer_updates=0)
        print((folder / "summary_report.txt").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
