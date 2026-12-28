"""Train encoder seeds."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import math
import random
import sqlite3
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import train_pair_batch32 as previous

v, metrics = previous.v, previous.ev.metrics
SEEDS = (17, 29, 43)
PREFIX, STATUS = "decay_gating_seeds", "complete_decay_gating_abc_seeds"


@torch.inference_mode()
def score_vehicle(model, ctx, car, task, windows, refs):
    fields = previous.p.d.task_fields(car, task, ctx.qualified)
    pool = [(row, info) for row, info in windows if previous.p.d.candidate(row, task)] if fields else []
    counters = defaultdict(v.b.new_counter)
    archives = {}
    for start in range(0, len(pool), 32):
        chunk = pool[start:start+32]
        examples, metadata = [], []
        for row, info in chunk:
            archives[info["file"]] = info
            ep, local = ctx.archives.bounded(row, info)
            ex = v.n.make_example(ep, local, ctx.scaler, ctx.settings, previous.p.d.TASK_PHASE[task], ctx.qualified[car])
            ex["past_base"] = (torch.from_numpy(v.bc.hybrid.br.protocol_base(ep, local, ctx.scaler)[0])
                               if task == "B" else torch.zeros_like(ex["targets"]["b"]))
            baseline = metrics.statistical_predictions(ep, local, ctx.scaler, task, ex)
            rank = None
            if task == "C" and previous.p.d.real_count(ex):
                rank = v.f.ranking_target(ep, int(row["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                    ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"])
            examples.append(ex)
            metadata.append((baseline, rank, int(row["time_block"])))
        inputs, _, base = v.frozen_encoder.st.collate(examples)
        outputs = model(v.n.to_device(inputs, ctx.device), base.to(ctx.device))
        predictions = outputs[task.lower()].cpu().numpy()
        for i, (ex, (baseline, rank, block)) in enumerate(zip(examples, metadata)):
            size = ex["inputs"]["x"].shape[1]
            pred = predictions[i, :, :size] if task == "A" else predictions[i, :size]
            v.require(np.isfinite(pred).all(), "Nonfinite decay_gating prediction")
            if task == "C":
                ready = outputs["prior_available"][i, ex["layout"]["cell"]].cpu().numpy()
                v.require(np.array_equal(ready, np.isfinite(baseline["history_relative_bias"])), "C prior mismatch")
                metrics.add_ranking(counters, ex, pred, baseline, rank, block)
            else:
                metrics.add_regression(counters, ex, pred, baseline, fields, ctx.scaler, block)
    coverage, rows = metrics.finalize(counters, car, task, ctx.registered, ctx.scaler)
    v.frozen_encoder.transfer.check_reference(coverage, rows, *refs)
    return dict(cost=dict(vehicle_id=car, task=task), archives=list(archives.values()),
                scores=[r for r in rows if r["method"] == "neural" and r["scope"] == v.comparison.SCOPE])


def fit_seed(seed, root, out, ctx, cfg, data, refs, resume):
    config = dict(cfg, adaptation_seed=seed, settings=dict(cfg["settings"], seed=seed))
    token = v.b.canonical_hash(config)
    work = SimpleNamespace(**(vars(ctx) | {"output_dir":out}))
    with v.rt.run_directory(work, SimpleNamespace(resume=resume), config, "decay_gating") as folder:
        done = v.rt.read_completed(folder, "decay_gating", token, "complete_decay_gating_seed")
        if done:
            return done
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        bundle = v.load_bundle(root, str(ctx.device))
        parent = {t: m.parent for t,m in bundle.items()}
        part = nn.ModuleDict(dict(branch=bundle["A"].encoder.branch, heads=nn.ModuleDict({t:m.head for t,m in bundle.items()})))
        part.requires_grad_(True)
        v.require(all(m.encoder is bundle["A"].encoder for m in bundle.values()), "ABC encoder mismatch")
        v.fit(parent, nn.ModuleDict({"full":part}), data, ctx, config, folder)
        v.require(all(int(r["distinct_windows"]) == int(r["source_window_pool"])
                      for r in v.r.read_csv(folder/"fit/source_coverage.csv")), "Incomplete source coverage")
        part.requires_grad_(False).eval()
        identity = dict(encoder_version="decay_gating", variant="fixed12", parent_encoder_version="fixed_width",
                        parent_export=config["parent_export"], adaptation_seed=seed, config_sha256=token)
        encoder = v.export_module(part.branch, folder/"encoder.pt", identity)
        heads = v.export_module(part.heads, folder/"heads.pt", dict(identity, encoder_sha256=encoder))
        validation = folder/"validation"
        validation.mkdir(exist_ok=True)
        rows = []
        with closing(sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
            for car in sorted(ctx.pilot["validation_vehicles"]):
                v.require(ctx.roles[car] == "validation", "Unexpected evaluation role")
                windows = list(previous.p.d.window_rows(db, car))
                for t in v.TASKS:
                    ref = tuple(refs[t, k, car] for k in ("coverage","per_vehicle"))
                    result = previous.ev.vehicle_record(validation, token, car, t, ctx,
                        lambda: score_vehicle(bundle[t], ctx, car, t, windows, ref))
                    rows.extend(result["scores"])
                print(f"[decay_gating seed {seed}] evaluated {car}", flush=True)
        v.train.atomic_csv(folder/"scored_fields.csv", rows)
        return v.rt.write_completed(folder, "decay_gating", dict(status="complete_decay_gating_seed", config=config,
            config_sha256=token, encoder_sha256=encoder, heads_sha256=heads, target_used=False))


def seed_scores(rows, reference, cars, seed):
    results = []
    for task in v.TASKS:
        table = v.table(rows, cars, task, "neural")
        _, carscores = v.pair(table, reference[task], "decay_gating_vs_seed17")
        by_metric = defaultdict(list)
        for row in carscores:
            by_metric[row["metric"]].append(row["P"])
        for metric, values in by_metric.items():
            results.append(dict(seed=seed, task=task, metric=metric, vehicles=len(values), value=mean(values)))
    v.require({(r["task"],r["metric"]) for r in results} == set(v.comparison.FROZEN_ENCODER_SCORES), "Incomplete ABC metrics")
    return results


def run(args):
    source, out = args.seed17_dir.resolve(), args.output_dir.resolve()
    ref = v.control.completed_input(source, previous.pair.PREFIX, previous.pair.STATUS)
    old = ref["config"]
    v.control.check_code(old)
    v.require(old["version"] == "CORAL-full-source-fixed_width-pair-b32-1" and old["adaptation_seed"] == 17
              and old["inference_batch_size"] == old["settings"]["batch_size"] == 32
              and ref["updates_per_arm"] == old["settings"]["steps"] == 16000
              and old["widths_by_arm"]["fixed_width"] == [12] and ref["target_used"] is False, "Wrong seed17 run")
    root = Path(old["parent_dir"]).resolve()
    for path in (source,root):
        v.require(path != out and path not in out.parents and out not in path.parents, "Output overlaps input")
    v.rt.check_files(root,{v.PREFIX+"_run_report.json":old["parent_report_sha256"]})
    parent = v.control.completed_input(root, v.PREFIX, v.STATUS)
    v.require(parent["exports"]["full"] == old["parent_export"], "Parent weights changed")
    opts = SimpleNamespace(frozen_encoder_dir=Path(old["frozen_encoder"]["directory"]), scaler_file=Path(old["scaler_file"]),
        input_validation_file=Path(old["input_validation_file"]), comparison_dir=None, output_dir=out,
        device=old["device"], source_vehicles=0, validation_vehicles=0, seed=17, steps=16000,
        learning_rate=old["learning_rate"], checkpoint_every=old["checkpoint_every"], full_only=True)
    ctx, config, records, _ = v.prepare(opts)
    keys = set(v.control.BINDINGS + v.control.RUNTIME) - {"settings"}
    keys.update(("inventory","frozen_encoder","optimizer","learning_rate","weight_decay","warmup_fraction","selection",
                 "B_teacher_L1_weight","C_relevance_MSE_weight","loss_weights_ABC","field_rules"))
    v.require(all(config[k] == old[k] for k in keys) and ctx.pilot["all_source_vehicles_selected"]
              and config["full_development_validation"], "Seed17 protocol or runtime changed")
    config.update(version="CORAL-decay_gating-multiseed-1", encoder_version="decay_gating", parent_encoder_version="fixed_width",
        variants=["fixed12"], primary_variant="fixed12", parent_dir=str(root), parent_export=old["parent_export"],
        seed17_dir=str(source), seed17_report_sha256=v.f.sha256(source/(previous.pair.PREFIX+"_run_report.json")),
        settings=old["settings"], seeds=list(SEEDS), inference_batch_size=32)
    config["code_sha256"].update(old["code_sha256"])
    config["code_sha256"][Path(__file__).name] = v.f.sha256(Path(__file__))
    token = v.b.canonical_hash(config)
    with v.rt.run_directory(ctx, args, config, PREFIX) as folder:
        if v.rt.read_completed(folder, PREFIX, token, STATUS):
            print((folder/"summary_report.txt").read_text(encoding="utf-8"))
            return
        try:
            cars = set(ctx.pilot["validation_vehicles"])
            rows = [r for r in v.r.read_csv(source/"scored_fields.csv") if r["arm"] == "fixed_width"]
            reference = {t:v.table(rows,cars,t,"neural") for t in v.TASKS}
            scores = seed_scores(rows, reference, cars, 17)
            original = {(r["task"],r["metric"]):r for r in ref["comparisons"]}
            for r in scores:
                saved = original[r["task"],r["metric"]]
                v.require(math.isclose(r["value"],saved["fixed_width"],abs_tol=1e-12,rel_tol=0)
                          and r["vehicles"] == saved["vehicles_scored"], "Reused seed17 score mismatch")
            exports = {"17":ref["exports"]["fixed_width"]}
            refs = defaultdict(list)
            for t in v.TASKS:
                for name in ("coverage","per_vehicle"):
                    for row in records[t][name]:
                        refs[t,name,row["vehicle_id"]].append(row)
            data = v.pilot.PilotSourceData(ctx)
            for seed in SEEDS[1:]:
                print(f"[decay_gating] full-source adaptation seed {seed}",flush=True)
                stage = folder/f"seed{seed}"
                report = fit_seed(seed,root,stage,ctx,config,data,refs,args.resume)
                exports[str(seed)] = {k:report[k] for k in ("encoder_sha256","heads_sha256")}
                scores.extend(seed_scores(v.r.read_csv(stage/"scored_fields.csv"), reference, cars, seed))
                v.train.atomic_csv(folder/"per_seed.csv",scores)
            summary = []
            for task,metric in sorted(original):
                points = [r for r in scores if (r["task"],r["metric"]) == (task,metric)]
                values = [r["value"] for r in points]
                summary.append(dict(task=task,metric=metric,vehicles=points[0]["vehicles"],
                    seed17=values[0],seed29=values[1],seed43=values[2],mean=mean(values),
                    seed_sd=stdev(values),new_seeds_mean=mean(values[1:])))
            v.train.atomic_csv(folder/"multiseed_summary.csv",summary)
            lines = ["CORAL decay_gating | fixed12 | adaptation seeds 17,29,43 | full development", " ".join(summary[0])]
            lines.extend(" ".join(map(str,row.values())) for row in summary)
            (folder/"summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
            v.rt.write_completed(folder,PREFIX,dict(status=STATUS,config=config,config_sha256=token,
                exports=exports,seed17_reused=True,target_used=False,summary=summary))
            print("\n".join(lines), flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            v.rt.fail(folder,PREFIX,exc)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed17-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    run(parser.parse_args())
