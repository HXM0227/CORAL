#!/usr/bin/env python3
"""Evaluate capacity ac."""


import sys
sys.dont_write_bytecode = True

import argparse
import contextlib
import json
import sqlite3
from pathlib import Path

import evaluate_capacity_b as capacity_eval
import train_expanded_encoder as v

bc, f, b, r, rt, control, require = v.bc, v.f, v.b, v.r, v.rt, v.control, v.require
PREFIX, STATUS = "capacity_control_full_AC", "complete_capacity_control_full_development_AC"
VERSION = "CORAL-capacity_control-full-AC-evaluation"
EVAL_TASKS = ("A", "C")


def evaluate_tasks(model, phase, ctx, connection, out, config, encoder_sha, tasks):
    coverage_all = r.read_csv(ctx.supervised_dir / "validation_coverage.csv")
    metrics_all = r.read_csv(ctx.supervised_dir / "validation_per_vehicle.csv")
    head_sha = v.heads_digest(model)
    expected_cars = {row["vehicle_id"] for row in config["validation_inventory"]}
    tables = {}
    for task in tasks:
        folder = out / f"{phase}_{task}"
        folder.mkdir(exist_ok=True)
        selected = lambda row, t=task: (
            row["architecture"] == "hierarchical"
            and row["task"] == t
            and row["checkpoint_selection"] == "fixed_final"
        )
        references = ([row for row in coverage_all if selected(row)],
                      [row for row in metrics_all if selected(row)])
        evaluator = bc.ceval.evaluate if task == "C" else bc.hybrid.evaluate
        print(f"[capacity_control_full_AC] Evaluating {phase}/{task} on all {len(expected_cars)} validation EVs ...", flush=True)
        record = evaluator(
            model[task], task, "final", head_sha, encoder_sha,
            folder, b.canonical_hash(config), ctx, connection, ctx.train_settings, references,
        )
        checked = v.transfer.verify_validation(folder, record, ctx.archives)
        visited = [b.read_json(folder / "validation/final" / item["record"])["vehicle_id"]
                   for item in checked["vehicle_records"]]
        require(len(visited) == len(set(visited)) and set(visited) == expected_cars,
                f"Evaluation did not cover all {len(expected_cars)} registered validation vehicles on {task}")
        result = folder / "validation/final"
        tables[task] = {name: r.read_csv(result / f"validation_{name}.csv")
                        for name in ("summary", "per_vehicle", "coverage")}
    return tables


def run(args):
    root, ctx, base_cfg, candidate, _ = capacity_eval.authenticate(args)
    config = dict(base_cfg)
    config.update(
        version=VERSION,
        evaluated_tasks=list(EVAL_TASKS),
        target_used=False,
    )
    config["code_sha256"][Path(__file__).name] = f.sha256(Path(__file__))
    digest = b.canonical_hash(config)

    print(f"FULL A & C (expanded_encoder read-only): {len(config['validation_inventory'])} validation EVs; target_used=False", flush=True)
    before = {t: v.tensor_digest(candidate[t].state_dict()) for t in EVAL_TASKS}

    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS)
            if done is not None:
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="")
                return done

            with contextlib.closing(sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)) as conn:
                tables = evaluate_tasks(candidate, "candidate", ctx, conn, out, config,
                                        config["candidate_encoder_sha256"], EVAL_TASKS)

            for t in EVAL_TASKS:
                require(v.tensor_digest(candidate[t].state_dict()) == before[t], f"Evaluation mutated expanded_encoder/{t}")

            scores = []
            for task in EVAL_TASKS:
                for row in tables[task]["summary"]:
                    if row["scope"] == "shared_statistical" and row["field"] == v.transfer.OVERALL and row["method"] == "neural":
                        for metric in (("ndcg", "recall") if task == "C" else ("normalized_mae",)):
                            scores.append(dict(
                                model="expanded_encoder", task=task, metric=metric,
                                vehicles=int(row["vehicles_scored"]), value=float(row[metric + "_vehicle_macro"]),
                            ))
            v.train.atomic_csv(out / "capacity_control_ac_scores.csv", scores)

            lines = [
                "CAPACITY_CONTROL_FULL_DEVELOPMENT_AC",
                f"status={STATUS}",
                "encoder_version=expanded_encoder;evaluated_tasks=A,C;target_used=False;updates=0",
                "MODEL task metric vehicles value",
            ]
            for s in scores:
                lines.append(f"expanded_encoder {s['task']} {s['metric']} {s['vehicles']} {s['value']:.6f}")
            lines.append("END_CAPACITY_CONTROL_FULL_DEVELOPMENT_AC")
            text = "\n".join(lines) + "\n"
            (out / "summary_report.txt").write_text(text, encoding="utf-8")

            report = dict(
                status=STATUS, config=config, config_sha256=digest,
                target_used=False, evaluation_only=True, scores=scores,
            )
            rt.write_completed(out, PREFIX, report)
            print(text, flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True,
                     help="Completed train_expanded_encoder.py output directory on remote machine")
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="New evaluation-only output directory")
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
