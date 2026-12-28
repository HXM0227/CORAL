#!/usr/bin/env python3
"""Evaluate readouts."""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import sampling_keys as sampling
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import refine_shared_encoder as frozen_encoder
import train_expanded_encoder as pilot

bc, b, f, r, rt, n = frozen_encoder.bc, frozen_encoder.b, frozen_encoder.f, frozen_encoder.r, frozen_encoder.rt, frozen_encoder.n
control, train, require = frozen_encoder.control, frozen_encoder.train, frozen_encoder.require
VERSION = "CORAL-frozen_encoder-matched-readouts"
PREFIX, STATUS = "frozen_encoder_readouts", "complete_frozen_encoder_matched_readout_pilot"
ARMS, TASKS = ("state", "change"), ("A", "B")


class FieldCorrection(nn.Module):
    """One bias-free vector per semantic field, shared across its entities."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(len(n.FIELDS), width))

    def forward(self, latent, inputs, task, arm):
        require(task in TASKS and arm in ARMS, "Unknown task or readout")
        times = inputs["time_exists"]
        length = times.shape[1]
        pad = (-length) % n.PATCH_POINTS
        counts = F.pad(times, (pad, 0)).reshape(*latent.shape[:2], n.PATCH_POINTS).sum(-1)
        mass = counts.to(latent.dtype)[:, :, None, None]
        feature = latent
        if arm == "change":
            # Exclusive prefix. Partial patches carry their number of real grid

            past_mass = F.pad(mass[:, :-1].cumsum(1), (0, 0, 0, 0, 1, 0))
            past_sum = F.pad((latent * mass)[:, :-1].cumsum(1), (0, 0, 0, 0, 1, 0))
            feature = torch.where(past_mass > 0, latent - past_sum / past_mass.clamp_min(1), 0.)
        if task == "B":
            feature, counts = feature[:, -1:], counts[:, -1:]
        per_field = torch.tanh(F.linear(torch.tanh(feature), self.weight))
        ids = frozen_encoder.enc.field_ids(inputs)
        index = ids.clamp_min(0)[:, None].expand(-1, feature.shape[1], -1, -1)
        supported = (ids >= 0) & inputs["entity_exists"][..., None]
        valid = supported[:, None] & (counts > 0)[:, :, None, None]
        patch = torch.where(valid, per_field.gather(-1, index), 0.)
        if task == "B":
            return patch[:, 0]
        point = patch.repeat_interleave(n.PATCH_POINTS, dim=1)[:, pad:]
        flags = inputs["x"].unflatten(-1, (n.CHANNELS, n.FLAGS))
        requested = flags[..., 5].bool() & flags[..., 7].bool() & times[:, :, None, None]
        return torch.where(requested, point, 0.)


@torch.no_grad()
def frozen_prediction(model, inputs, base):

    captured = []
    hook = model.encoder.neural.register_forward_hook(
        lambda _module, _args, state: captured.append(state["encoded"]))
    try:
        prediction = model(inputs, base)[model.task.lower()]
    finally:
        hook.remove()
    require(len(captured) == 1, "Expected one shared frozen_encoder encoder forward")
    return prediction, captured[0]


class ResidualReadout(nn.Module):
    def __init__(self, original, correction, arm):
        super().__init__()
        self.original, self.correction = original, correction
        self.task, self.arm = original.task, arm

    @property
    def encoder(self):
        return self.original.encoder

    def forward(self, inputs, base=None):
        prediction, latent = frozen_prediction(self.original, inputs, base)
        return {self.task.lower(): prediction + self.correction(latent, inputs, self.task, self.arm)}


def new_heads(bundle):
    encoder = bundle["A"].encoder
    require(all(model.encoder is encoder for model in bundle.values()), "ABC encoders differ")
    heads = nn.ModuleDict({task: nn.ModuleDict({arm: FieldCorrection(encoder.width) for arm in ARMS})
                           for task in TASKS})
    return heads.to(next(encoder.parameters()).device)


def authenticate(args):
    root, out = args.frozen_encoder_dir.resolve(), args.output_dir.resolve()
    for protected in (root, Path(__file__).resolve().parent):
        require(out != protected and out not in protected.parents and protected not in out.parents,
                "Output overlaps frozen_encoder or the code directory")
    require(min(args.steps, args.checkpoint_every, args.source_vehicles, args.validation_vehicles) > 0
            and args.seed >= 0 and math.isfinite(args.learning_rate) and args.learning_rate > 0, "Invalid pilot settings")
    parent = control.completed_input(root, frozen_encoder.PREFIX, frozen_encoder.STATUS)
    old = parent["config"]
    control.check_code(old)
    lineage = b.read_json(root / "abc_lineage.json")
    require(old["version"] == frozen_encoder.VERSION and old["tasks"] == list(frozen_encoder.TASKS)
            and old["training_roles"] == ["source"] and old["evaluation_roles"] == ["validation"]
            and parent["target_used"] is False and parent["new_encoder_adapter_updates"] > 0
            and parent["new_head_updates"] == 0 and lineage["same_encoder_object_for_ABC"]
            and lineage["source_statistics_unchanged"] and lineage["A_reevaluated"]
            and lineage["encoder_sha256"] == parent["files"]["shared_encoder.pt"]
            and lineage["frozen_heads_sha256"] == parent["files"]["frozen_heads.pt"]
            and lineage["head_tensor_digest"] == parent["head_digest"], "Expected a completed shared frozen_encoder ABC model")
    paths = {key: Path(old[key]) for key in ("data_dir", "baseline_dir", "supervised_dir")}
    ctx = rt.preflight(SimpleNamespace(**paths, scaler_file=args.scaler_file, input_validation_file=args.input_validation_file,
                                       output_dir=out, device=old["device"]))
    current = rt.make_config(ctx, SimpleNamespace(steps=old["settings"]["steps"]), VERSION, ())
    require(all(current[key] == old[key] for key in control.BINDINGS + control.RUNTIME), "frozen_encoder protocol or runtime changed")
    ctx = pilot.select_pilot(ctx, args.source_vehicles, args.validation_vehicles)
    config = rt.make_config(ctx, args, VERSION, (sys.modules[__name__], frozen_encoder, pilot), dict(
        encoder_version="frozen_encoder", variant="frozen_frozen_encoder_matched_readouts", frozen_encoder_dir=str(root),
        frozen_encoder_report_sha256=f.sha256(root / (frozen_encoder.PREFIX + "_run_report.json")), encoder_sha256=lineage["encoder_sha256"],
        original_heads_sha256=lineage["frozen_heads_sha256"], pilot=ctx.pilot, head_training_seed=args.seed,
        frozen_encoder_adaptation_seed=old["refinement"]["seed"], frozen_encoder_adaptation_steps=parent["new_encoder_adapter_updates"],
        head_learning_rate=args.learning_rate, head_training=dict(optimizer="AdamW", weight_decay=0.,
            warmup_fraction=.05, schedule="cosine_fixed_final", objective="mean_over_windows_of_mean_per_field_MAE",
            max_abs_correction_in_source_scale=1.), checkpoint_every=args.checkpoint_every, arms=list(ARMS),
        trained_tasks=list(TASKS), evaluated_tasks=list(frozen_encoder.TASKS), training_roles=["source"],
        evaluation_roles=["validation"], target_used=False, new_encoder_updates=0, selection="fixed_final"))
    for name, sha in old["code_sha256"].items():
        require(config["code_sha256"].get(name, sha) == sha, "Frozen dependency conflict")
        config["code_sha256"][name] = sha
    return root, parent, ctx, config


def fit_heads(bundle, heads, ctx, dataset, out, config):
    folder = out / "fit"
    folder.mkdir(exist_ok=True)
    token = b.canonical_hash(config)
    marker = folder / "state.json"
    settings = config["settings"]
    steps, accumulation, batch = (settings[k] for k in ("steps", "accumulation", "batch_size"))
    schedule = pilot.SourceSchedule(dataset, ctx.roles, config["head_training_seed"])
    optimizer = torch.optim.AdamW(heads.parameters(), lr=config["head_learning_rate"], weight_decay=0.)
    logs = []
    exposure = {task: Counter() for task in TASKS}
    if marker.exists():
        state = b.read_json(marker)
        require(state["token"] == token, "Readout checkpoint belongs to a different run")
        rt.check_files(folder, {state["checkpoint"]: state["sha256"]})
        saved = torch.load(folder / state["checkpoint"], map_location=ctx.device, weights_only=True)
        logs = saved["logs"]
        require(saved["token"] == token and len(logs) == state["step"] <= steps
                and [row["step"] for row in logs] == list(range(1, len(logs) + 1)), "Readout checkpoint step mismatch")
        heads.load_state_dict(saved["heads"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        exposure = {task: Counter(saved["exposure"][task]) for task in TASKS}
        train.atomic_csv(folder / "training_log.csv", logs)
    for step in range(len(logs) + 1, steps + 1):
        lr = train.learning_rate(step, steps, config["head_learning_rate"], .05)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        row = dict(step=step, learning_rate=lr)
        for task in TASKS:
            key = task.lower()
            ids, elements = [], 0
            losses = dict.fromkeys(ARMS, 0.)
            for micro in range(accumulation):
                indices = schedule.indices(task, (step - 1) * accumulation + micro, batch)
                exposure[task].update(indices)
                examples = [dataset.example(i, task) for i in indices]
                ids.extend((ex["audit"]["vehicle_id"], ex["audit"]["window_id"]) for ex in examples)
                inputs, targets, base = frozen_encoder.st.collate(examples)
                inputs, targets = n.to_device(inputs, ctx.device), n.to_device(targets, ctx.device)
                original, latent = frozen_prediction(bundle[task], inputs, base.to(ctx.device))
                elements += int(targets[key + "_mask"].sum())
                for arm in ARMS:
                    pred = original + heads[task][arm](latent, inputs, task, arm)
                    if step == 1:
                        require(torch.equal(pred, original), "Zero readout changed frozen_encoder predictions")
                    loss = pilot.field_error(pred, targets[key], targets, key)
                    require(bool(torch.isfinite(loss)), "Nonfinite source loss")
                    (loss / accumulation).backward()
                    losses[arm] += float(loss.detach()) / accumulation
            row.update({task + "_" + arm + "_mae": value for arm, value in losses.items()})
            row.update({task + "_sequence_sha256": b.canonical_hash(ids), task + "_real_elements": elements,
                        task + "_window_presentations": len(ids)})
        for task in TASKS:
            for head in heads[task].values():
                nn.utils.clip_grad_norm_(head.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        logs.append(row)
        if step % config["checkpoint_every"] == 0 or step == steps:
            name = f"readouts_{step:06d}.pt"
            frozen_encoder.m.fusion.p.atomic_torch(folder / name, dict(token=token, logs=logs, heads=heads.state_dict(),
                optimizer=optimizer.state_dict(), exposure={task: dict(count) for task, count in exposure.items()}))
            state = dict(token=token, step=step, checkpoint=name, sha256=f.sha256(folder / name))
            f.atomic_json(marker, state)
            train.atomic_csv(folder / "training_log.csv", logs)
        if step == 1 or step % settings["log_every"] == 0 or step == steps:
            print(f"[SOURCE] {step}/{steps}  A change MAE={row['A_change_mae']:.5f}  B change MAE={row['B_change_mae']:.5f}", flush=True)
    coverage = []
    for task in TASKS:
        for car, indices in sorted(dataset.pools[task].items()):
            coverage.append(dict(task=task, vehicle_id=car, source_window_pool=len(indices),
                unique_windows_presented=sum(i in exposure[task] for i in indices),
                presentations_per_arm=sum(exposure[task][i] for i in indices)))
        require(sum(row["presentations_per_arm"] for row in coverage if row["task"] == task)
                == steps * batch * accumulation, "Unaccounted source windows")
    train.atomic_csv(folder / "source_coverage.csv", coverage)
    return b.read_json(marker)


def historical_tables(root, parent, phase, task, cars):
    """Re-aggregate authenticated vehicle records over this exact pilot only."""
    rel = f"{phase}_{task}/validation/final/"
    folder = root / rel
    report = b.read_json(folder / "validation_report.json")
    encoder_sha = parent["files"]["shared_encoder.pt"] if phase == "candidate" else parent["config"]["parent_encoder_sha256"]
    token = b.canonical_hash(dict(config=parent["config_sha256"], head=parent["files"]["frozen_heads.pt"],
                                  encoder=encoder_sha, task=task, stage="final"))
    require(rel + "validation_report.json" in parent["files"] and report["token"] == token
            and report["strict_original_task_denominator_match"], "Historical validation lineage changed")
    metrics, coverage = [], []
    registered = {entry["record"]: entry for entry in report["vehicle_records"]}
    for car in cars:
        name = hashlib.sha256(car.encode()).hexdigest() + ".json"
        require(registered[name]["record_sha256"] == parent["files"][rel + name], "Unbound historical car")
        saved = b.read_json(folder / name)
        require(saved["vehicle_id"] == car and saved["task"] == task, "Historical car/task mismatch")
        coverage.extend(saved["coverage"])
        metrics.extend(saved["metrics"])
    summary = control.m.summarize(metrics)
    # paired_tables accepts serialized missing metrics; summarize needs typed metrics.
    serialized = [{k: "" if value is None else value for k, value in row.items()} for row in metrics]
    return dict(per_vehicle=serialized, coverage=coverage, summary=summary)


def evaluate(model, task, label, head_sha, config, ctx, connection, out, reference):
    folder = out / (label + "_" + task)
    evaluator = bc.ceval.evaluate if task == "C" else bc.hybrid.evaluate
    record = evaluator(model, task, "final", head_sha, config["encoder_sha256"], folder,
                       b.canonical_hash(config), ctx, connection, ctx.train_settings, reference)
    report = frozen_encoder.transfer.verify_validation(folder, record, ctx.archives)
    path = folder / "validation/final"
    cars = [b.read_json(path / item["record"])["vehicle_id"] for item in report["vehicle_records"]]
    require(sorted(cars) == sorted(ctx.pilot["validation_vehicles"]), "Evaluation population changed")
    return {key: r.read_csv(path / ("validation_" + key + ".csv")) for key in ("coverage", "per_vehicle", "summary")}


def paired(left, right, label, method="neural"):
    control.same_coverage(left["coverage"], right["coverage"], ("task", "scope", "field", "vehicle_id"))
    choose = bc.base.results.choose
    inputs = [choose(table[key], arm, "shared_statistical") for key in ("per_vehicle", "summary")
              for table, arm in ((left, "neural"), (right, method))]
    fields, cars, _ = control.paired_tables(*inputs)
    return [dict(row, comparison=label) for row in fields], [dict(row, comparison=label) for row in cars]


def boundary_membership(scores, k):
    """Top-k inclusion probabilities under the evaluator's uniform tie rule."""
    ordered = scores.sort(descending=True).values
    cutoff = ordered[k - 1]
    above, tied = scores > cutoff, scores == cutoff
    probabilities = above.double() + tied.double() * ((k - above.sum()).double() / tied.sum())
    gap = float(cutoff - ordered[k]) if k < len(scores) else None
    return probabilities, gap


@torch.no_grad()
def audit_c_boundary(model, dataset, device, out):
    rows = []
    budget = float(model.head.pair_budget)
    for car, pool in sorted(dataset.pools["C"].items()):
        def order(i):
            window_id = dataset.records[i]["window"]["window_id"]
            return hashlib.sha256((sampling.RANKING + window_id).encode()).digest()
        for index in sorted(pool, key=order)[:4]:
            example = dataset.example(index, "C")
            inputs, targets, _ = frozen_encoder.st.collate([example])
            inputs = n.to_device(inputs, device)
            score = model(inputs)["c"][0]
            prior, available = bc.bounded.c.history_prior(inputs)
            # Eligibility is applied only after inference, for this source diagnostic.
            mask = targets["c_mask"][0].to(device)
            count = int(mask.sum())
            require(count > 0, "Source C window lacks eligible cells")
            k = math.ceil(.1 * count)
            row = dict(vehicle_id=car, window_id=example["audit"]["window_id"], eligible_cells=count, k=k,
                       eligible_with_prior=int(available[0][mask].sum()), pair_budget=budget,
                       status="incomplete_history_prior", prior_boundary_gap=None,
                       membership_locked_by_bound=None, moved_inclusion_mass=None)
            if row["eligible_with_prior"] == count:
                prior_prob, gap = boundary_membership(prior[0][mask], k)
                actual_prob, _ = boundary_membership(score[mask], k)
                mass = float((actual_prob - prior_prob).clamp_min(0).sum())
                rounding = 8 * torch.finfo(prior.dtype).eps * max(1., budget, float(prior[0][mask].abs().max()))
                locked = gap is None or gap > budget + rounding
                require(not locked or mass <= 1e-12, "Bounded C head changed a locked top-k boundary")
                row.update(status="compared", prior_boundary_gap=gap, membership_locked_by_bound=locked,
                           moved_inclusion_mass=mass)
            rows.append(row)
    train.atomic_csv(out / "C_source_boundary.csv", rows)


def evaluate_pilot(root, parent, bundle, heads, ctx, config, out):
    fields, cars = [], []
    with closing(sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)) as connection:
        for task in frozen_encoder.TASKS:
            baseline = historical_tables(root, parent, "candidate", task, ctx.pilot["validation_vehicles"])

            reference = tuple([row for row in r.read_csv(ctx.supervised_dir / name) if row["architecture"] == "hierarchical"
                               and row["task"] == task and row["checkpoint_selection"] == "fixed_final"]
                              for name in ("validation_coverage.csv", "validation_per_vehicle.csv"))
            if task == "C":
                actual = evaluate(bundle[task], task, "frozen", config["original_heads_sha256"], config, ctx, connection, out, reference)
                comparisons = [(actual, baseline, "frozen_C_vs_frozen_encoder", "neural"),
                               (actual, baseline, "frozen_C_vs_prior", "history_relative_bias")]
            else:
                arms = {}
                for arm in ARMS:
                    head = heads[task][arm]
                    identity = b.canonical_hash([config["original_heads_sha256"], arm, frozen_encoder.tensor_digest(head.state_dict())])
                    arms[arm] = evaluate(ResidualReadout(bundle[task], head, arm), task, arm, identity,
                                         config, ctx, connection, out, reference)
                comparisons = [(arms[arm], baseline, arm + "_vs_frozen_encoder", "neural") for arm in ARMS]
                comparisons.append((arms["change"], arms["state"], "change_vs_state", "neural"))
                if task == "A":
                    old = historical_tables(root, parent, "parent", task, ctx.pilot["validation_vehicles"])
                    comparisons.append((arms["change"], old, "change_vs_preprocessing", "neural"))
                else:
                    comparisons.append((arms["change"], baseline, "change_vs_history", "history_mean"))
            for left, right, label, method in comparisons:
                new_fields, new_cars = paired(left, right, label, method)
                if label == "frozen_C_vs_frozen_encoder":
                    require(all(abs(row["P_minus_R"]) <= 1e-12 for row in new_fields if row["common_qualified"]),
                            "Frozen C scores differ from frozen_encoder on identical vehicles")
                fields.extend(new_fields)
                cars.extend(new_cars)
    summary = bc.base.results.intervals(cars)
    for row in summary:
        row.pop("training_seed")
        row["interval_scope"] = "pointwise_paired_vehicles_fixed_pilot_and_fitted_heads"
    for name, rows in (("comparison_fields", fields), ("comparison_per_vehicle", cars), ("comparison_summary", summary)):
        train.atomic_csv(out / (name + ".csv"), rows)
    return summary


def run(args):
    with frozen_encoder.m.cp.checking("Verify trained frozen_encoder ABC and original data protocol"):
        root, parent, ctx, config = authenticate(args)
    token = b.canonical_hash(config)
    with rt.run_directory(ctx, args, config, PREFIX) as out:
        try:
            completed = rt.read_completed(out, PREFIX, token, STATUS)
            if completed is not None:
                print("Verified completed pilot:", out, flush=True)
                return completed
            with frozen_encoder.m.cp.checking("Load the frozen shared frozen_encoder model"):
                bundle = frozen_encoder.load_bundle(root, str(ctx.device))
            encoder = bundle["A"].encoder
            before = frozen_encoder.tensor_digest(encoder.state_dict())
            heads = new_heads(bundle)
            dataset = pilot.PilotSourceData(ctx)
            checkpoint = fit_heads(bundle, heads, ctx, dataset, out, config)
            summary = evaluate_pilot(root, parent, bundle, heads, ctx, config, out)
            audit_c_boundary(bundle["C"], dataset, ctx.device, out)
            probes = []
            for task in frozen_encoder.TASKS:
                model = bundle[task] if task == "C" else ResidualReadout(bundle[task], heads[task]["change"], "change")
                require(model.encoder is encoder, "Candidate tasks lost shared encoder identity")
                probes.append(bc.source_probe(model, task, bc.base.temporal.fixed_examples(dataset, task)))
            require(frozen_encoder.tensor_digest(encoder.state_dict()) == before and frozen_encoder.heads_digest(bundle) == parent["head_digest"],
                    "The frozen_encoder encoder or original heads changed")
            f.atomic_json(out / "source_dependence.json", probes)
            report = dict(status=STATUS, config=config, config_sha256=token, checkpoint=checkpoint,
                          encoder_tensor_sha256=before, original_head_tensor_sha256=parent["head_digest"],
                          new_encoder_updates=0, new_C_head_updates=0, head_updates_per_task_per_arm=args.steps,
                          parameters_per_task_per_arm=heads["A"]["change"].weight.numel(), target_used=False,
                          same_encoder_object_for_ABC=True, pilot_only=True, automatic_promotion=False, comparisons=summary)
            rt.write_completed(out, PREFIX, report)
            for row in summary:
                print(row["task"], row["comparison"], row["metric"], row["vehicles_scored"], f"benefit={row['benefit']:.8f}")
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def load_bundle(directory, device="cpu", arm="change"):

    require(arm in ARMS, "Unknown fitted arm")
    directory = Path(directory).resolve()
    report = control.completed_input(directory, PREFIX, STATUS)
    config = report["config"]
    control.check_code(config)
    root = Path(config["frozen_encoder_dir"])
    rt.check_files(root, {frozen_encoder.PREFIX + "_run_report.json": config["frozen_encoder_report_sha256"],
                          "shared_encoder.pt": config["encoder_sha256"], "frozen_heads.pt": config["original_heads_sha256"]})
    bundle = frozen_encoder.load_bundle(root, device)
    heads = new_heads(bundle)
    state = report["checkpoint"]
    rt.check_files(directory / "fit", {state["checkpoint"]: state["sha256"]})
    saved = torch.load(directory / "fit" / state["checkpoint"], map_location=device, weights_only=True)
    require(saved["token"] == report["config_sha256"] and state["step"] == config["settings"]["steps"],
            "Fitted readout provenance changed")
    heads.load_state_dict(saved["heads"], strict=True)
    for task in TASKS:
        bundle[task] = ResidualReadout(bundle[task], heads[task][arm], arm).requires_grad_(False).eval()
    return bundle


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen-encoder-dir", type=Path, required=True, help="Completed frozen encoder seed directory")
    cli.add_argument("--scaler-file", type=Path, required=True)
    cli.add_argument("--input-validation-file", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--source-vehicles", type=int, default=24)
    cli.add_argument("--validation-vehicles", type=int, default=12)
    cli.add_argument("--steps", type=int, default=256, help="Source updates per task per readout arm")
    cli.add_argument("--seed", type=int, default=17, help="Source sampling seed")
    cli.add_argument("--learning-rate", type=float, default=3e-4)
    cli.add_argument("--checkpoint-every", type=int, default=32)
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
