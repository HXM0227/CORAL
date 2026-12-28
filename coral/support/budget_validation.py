#!/usr/bin/env python3
"""Budget validation."""
import sys
sys.dont_write_bytecode = True
from types import SimpleNamespace
import numpy as np
import run_structure_controls as base

f, b, r, d, rt = base.f, base.b, base.r, base.d, base.rt
require = rt.require
SELECTION_SEED = 20261112


def selection(ctx, connection, vehicles, windows, minimum_windows=8, minimum_blocks=3):
    require(vehicles > 0 and windows >= minimum_windows > 0 and minimum_blocks > 0, "Invalid pilot limits/qualification")
    result = dict(version=1, selection_seed=SELECTION_SEED, vehicle_limit=vehicles, window_limit=windows, minimum_windows=minimum_windows, minimum_blocks=minimum_blocks, tasks={})
    for task in ("A", "B", "C"):
        eligible = [v for v, role in ctx.roles.items() if role == "validation" and d.task_fields(v, task, ctx.qualified)]
        chosen = sorted(eligible, key=lambda v: b.canonical_hash([SELECTION_SEED, task, v]))[:vehicles]
        require(chosen, "No eligible pilot vehicles for " + task)
        entries = {}
        for car in chosen:
            candidates = [(row, ep) for row, ep in d.window_rows(connection, car) if d.candidate(row, task)]
            candidates.sort(key=lambda item: (int(item[0]["input_end_ns"]), item[0]["window_id"]))
            indices = np.linspace(0, len(candidates)-1, min(windows, len(candidates)), dtype=int)
            entries[car] = [dict(window=row, episode=ep) for row, ep in (candidates[i] for i in indices)]
        result["tasks"][task] = entries
    return result


def evaluator(task, plan, ctx, bootstrap=False):
    """Clone existing metric implementation; restrict inputs, retain task masks.

    The first old-P evaluation establishes this pilot's denominator/reference.
    All subsequent evaluations check against that exact reference. No full-run
    denominator or old full-run score is substituted for a pilot score.
    """
    selected = plan["tasks"][task]
    reduced = SimpleNamespace(**dict(vars(ctx), roles={v: "validation" for v in selected}))
    data = SimpleNamespace(**dict(vars(d), window_rows=lambda connection, car: (
        (item["window"], item["episode"]) for item in selected[car])))
    def reference(coverage, metrics, old_coverage, old_metrics):
        if bootstrap:
            require(not old_coverage and not old_metrics, "Pilot reference must be bootstrapped only once")
        else:
            base.transfer.check_reference(coverage, metrics, old_coverage, old_metrics)
    transfer = SimpleNamespace(**dict(vars(base.transfer), check_reference=reference))
    module = base.bounded_stage.previous.old_c if task == "C" else base.seeds.hybrid
    pilot_b = SimpleNamespace(**dict(vars(b), MIN_WINDOWS=plan["minimum_windows"], MIN_BLOCKS=plan["minimum_blocks"]))
    metrics = base.seeds.le.make_api(base.control.m, dict(b=pilot_b))
    pilot_control = SimpleNamespace(**dict(vars(base.control), m=metrics))
    api = base.seeds.le.make_api(module, dict(d=data, transfer=transfer, m=metrics, control=pilot_control))
    def evaluate(model, requested, phase, weight_sha, encoder_sha, folder, digest, ignored_ctx, connection, settings, references):
        require(requested == task, "Pilot task mismatch")
        record = api.evaluate(model, task, phase, weight_sha, encoder_sha, folder, digest, reduced, connection, settings, references)
        path = folder / record["path"]
        report = b.read_json(path)
        report.update(strict_original_task_denominator_match=False, pilot_only=True,
                      fixed_pilot_denominator_match=not bootstrap, selection_sha256=b.canonical_hash(plan),
                      selection_establishes_reference=bootstrap)
        f.atomic_json(path, report)
        return dict(path=record["path"], sha256=f.sha256(path))
    return evaluate


def references(folder, record):
    parent = (folder / record["path"]).parent
    return r.read_csv(parent / "validation_coverage.csv"), r.read_csv(parent / "validation_per_vehicle.csv")
