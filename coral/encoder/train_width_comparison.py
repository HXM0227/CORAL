"""Train width comparison."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import torch
from torch import nn

import evaluate_adaptive_width as evaluation

p = evaluation.pilot
v = p.v
ARMS = evaluation.ARMS
PREFIX, STATUS = "fixed_width_pair", "complete_full_source_fixed_width_pair"


def initialize(origin):

    parts = nn.ModuleDict()
    bundles = {}
    parents = {t: m.parent for t, m in origin.items()}
    for arm in ARMS:
        part = nn.ModuleDict(dict(branch=deepcopy(origin["A"].encoder.branch),
                                  heads=nn.ModuleDict({t: deepcopy(m.head) for t, m in origin.items()})))
        part.requires_grad_(True)
        parts[arm] = part
        bundles[arm] = v.net.make_bundle(parents, part)
    branch = parts["adaptive_width"].branch
    rules = p.net.WidthRules(branch)
    # Keep one set of gate weights for training, ordinary export and sliced inference.
    branch.local_gate, branch.context_gate = rules.local, rules.context
    branch.threshold, branch.rule_output = rules.threshold, rules.output
    v.require(v.frozen_encoder.tensor_digest(parts["fixed_width"].state_dict()) == v.frozen_encoder.tensor_digest(parts["adaptive_width"].state_dict()),
              "Arm initialization differs")
    return parts, bundles, rules


def coverage_steps(pools, batch):
    return max(len(cars) * max(math.ceil(len(ids)/batch) for ids in cars.values()) for cars in pools.values())


def update_task(parts, rules, parents, task, examples, device):
    inputs, targets, base = v.frozen_encoder.st.collate(examples)
    inputs, targets = v.n.to_device(inputs, device), v.n.to_device(targets, device)
    parent = parents[task].parent
    positions = v.net.query_positions(inputs, task)
    latent, history = v.net.prepare_history(parent.encoder, inputs, positions)
    old = v.net.parent_output(parent, inputs, base.to(device), latent)
    offset = parent.head.offset if task == "C" else None
    full = parts["fixed_width"]
    prediction = full.heads[task](full.branch(history), inputs, positions, old, offset)
    loss = v.fit_loss(prediction, old, targets, task)
    v.require(bool(torch.isfinite(loss)), "Nonfinite fixed-width loss")
    (loss/len(v.TASKS)).backward()
    fixed_loss = float(loss.detach())

    zero = parts["adaptive_width"]
    branch = zero.branch
    # This path must retain gradients through the trained temporal projections.
    anchor = branch.parent_project(history.query_state.asinh())
    temporal = (anchor + branch.pool_history(history, anchor)).unsqueeze(-2)
    valid = history.exists[..., None] & (history.fields >= 0)
    losses = []
    for width in p.net.WIDTHS:
        state = branch.norm(temporal + rules(history, width)) * valid[:, None, :, :, None]
        pred = zero.heads[task](state, inputs, positions, old, offset)
        losses.append(v.fit_loss(pred, old, targets, task))
    loss = torch.stack(losses).mean()
    v.require(bool(torch.isfinite(loss)), "Nonfinite nested-width loss")
    (loss/len(v.TASKS)).backward()
    return fixed_loss, float(loss.detach())


def fit(parts, rules, origin, data, ctx, cfg, out):
    token = v.b.canonical_hash(cfg)
    settings = cfg["settings"]
    steps, batch = settings["steps"], settings["batch_size"]
    schedule = v.pilot.SourceSchedule(data, ctx.roles, cfg["adaptation_seed"])
    opt = torch.optim.AdamW(parts.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    counts = {t: Counter() for t in v.TASKS}
    logs, previous = [], None
    marker = out/"fit_state.json"
    if marker.exists():
        state = v.b.read_json(marker)
        previous = state["file"]
        v.rt.check_files(out, {previous: state["sha256"]})
        saved = torch.load(out/previous, map_location=ctx.device, weights_only=True)
        logs = saved["logs"]
        v.require(saved["token"] == token and len(logs) == state["step"] <= steps, "Changed fit state")
        parts.load_state_dict(saved["parts"])
        opt.load_state_dict(saved["optimizer"])
        counts = {t: Counter(saved["counts"][t]) for t in v.TASKS}
    for step in range(len(logs)+1, steps+1):
        lr = v.train.learning_rate(step, steps, cfg["learning_rate"], cfg["warmup_fraction"])
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        log = dict(step=step, lr=lr)
        for task in v.TASKS:
            ids = schedule.indices(task, step-1, batch)
            examples = [data.example(i, task) for i in ids]
            counts[task].update(ids)
            log[task+"_indices"] = ids
            log["fixed_width_"+task], log["adaptive_width_"+task] = update_task(parts, rules, origin, task, examples, ctx.device)
        for arm in ARMS:
            nn.utils.clip_grad_norm_(parts[arm].parameters(), settings["gradient_clip"], error_if_nonfinite=True)
        opt.step()
        logs.append(log)
        if step % cfg["checkpoint_every"] == 0 or step == steps:
            name = f"fit_{step:06}.pt"
            v.probe.atomic_torch(out/name, dict(parts=parts.state_dict(), optimizer=opt.state_dict(), logs=logs, token=token,
                                                counts={t: dict(c) for t,c in counts.items()}))
            v.f.atomic_json(marker, dict(step=step, file=name, sha256=v.f.sha256(out/name)))
            if previous and previous != name:
                (out/previous).unlink(missing_ok=True)
            previous = name
            print(f"[source ABC] {step}/{steps}", flush=True)
    coverage = []
    for task in v.TASKS:
        for car, pool in sorted(data.pools[task].items()):
            v.require(all(counts[task][i] > 0 for i in pool), "Unseen source window in "+task+"/"+car)
            coverage.append(dict(task=task, vehicle_id=car, distinct_windows=len(pool),
                                 presentations_per_arm=sum(counts[task][i] for i in pool)))
        v.require(sum(counts[task].values()) == steps*batch, "Source training budget differs")
    v.train.atomic_csv(out/"source_coverage.csv", coverage)
    v.train.atomic_csv(out/"training_log.csv", logs)


def calibrate(bundles, rules, data, ctx, out, token):
    path, marker = out/"routers.pt", out/"router_state.json"
    if marker.exists():
        state = v.b.read_json(marker)
        v.require(state["token"] == token, "Router lineage changed")
        v.rt.check_files(out, {path.name:state["sha256"], "source_routing.csv":state["audit_sha256"]})
        return torch.load(path, map_location="cpu", weights_only=True)
    limit = max(len(pool) for cars in data.pools.values() for pool in cars.values())
    routers, audit = p.calibrate(bundles["adaptive_width"], rules, data, ctx, SimpleNamespace(windows=limit))
    v.require(len(audit) == sum(len(pool) for cars in data.pools.values() for pool in cars.values()), "Incomplete calibration")
    v.train.atomic_csv(out/"source_routing.csv", audit)
    v.probe.atomic_torch(path, routers)
    v.f.atomic_json(marker, dict(token=token, sha256=v.f.sha256(path), audit_sha256=v.f.sha256(out/"source_routing.csv")))
    return routers


class CandidatePath:
    """Dispatch the earlier paired evaluator's task key to the independently fitted candidate."""
    def __init__(self, bundles, rules, routers):
        self.tasks = bundles["adaptive_width"]
        self.encoder = p.net.SharedWidthEncoder(self.tasks["A"].encoder, rules, routers)
        self.decide = self.encoder.decide

    def __call__(self, reference, inputs, base, width):
        return self.encoder(self.tasks[reference.task], inputs, base, width)


def evaluate(ctx, bundles, rules, routers, records, cfg, out):
    candidate = CandidatePath(bundles, rules, routers)
    pairs = {t: SimpleNamespace(model=bundles["fixed_width"][t], encoder=candidate) for t in v.TASKS}
    refs = defaultdict(list)
    for t in v.TASKS:
        for name in ("coverage","per_vehicle"):
            for row in records[t][name]:
                refs[t, name, row["vehicle_id"]].append(row)
    folder = out/"validation"
    folder.mkdir(exist_ok=True)
    cars = ctx.pilot["validation_vehicles"]
    rows, costs, times = [], [], defaultdict(list)
    token = v.b.canonical_hash(cfg)
    with closing(sqlite3.connect((ctx.baseline_dir/"index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for i, car in enumerate(cars, 1):
            v.require(ctx.roles[car] == "validation", "Development role changed")
            windows = list(p.d.window_rows(db, car))
            for task in v.TASKS:
                ref = tuple(refs[task,k,car] for k in ("coverage","per_vehicle"))
                result = evaluation.vehicle_record(folder, token, car, task, ctx, lambda: evaluation.score_vehicle(
                    pairs[task], ctx, car, task, windows, ref))
                rows.extend(result["scores"])
                costs.append(result["cost"])
                for arm in ARMS:
                    times[task,arm].extend(result["timings"][arm])
            print(f"[validation] {i}/{len(cars)} {car}", flush=True)
    summary = evaluation.summarize(out, rows, costs, set(cars), cfg["adaptation_seed"], times)
    path = out/"summary_report.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = f"Full-source training | {cfg['settings']['steps']} new ABC updates per arm | full development"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def run(args):
    root, out = args.run_dir.resolve(), args.output_dir.resolve()
    v.require(out != root and root not in out.parents and out not in root.parents, "Output overlaps trained fixed_width")
    v.require(min(args.min_steps, args.batch_size, args.checkpoint_every) > 0, "Invalid training budget")
    fitted = v.control.completed_input(root, v.PREFIX, v.STATUS)
    old = fitted["config"]
    v.control.check_code(old)
    prep = SimpleNamespace(frozen_encoder_dir=Path(old["frozen_encoder"]["directory"]), scaler_file=Path(old["scaler_file"]),
        input_validation_file=Path(old["input_validation_file"]), comparison_dir=None, output_dir=out, device=old["device"],
        source_vehicles=0, validation_vehicles=0, seed=17, steps=args.min_steps, learning_rate=.0003,
        checkpoint_every=args.checkpoint_every, full_only=True)
    ctx, cfg, records, _ = v.prepare(prep)
    v.require(cfg["frozen_encoder"] == old["frozen_encoder"] and all(cfg[k] == old[k] for k in v.control.BINDINGS)
              and ctx.pilot["all_source_vehicles_selected"] and cfg["full_development_validation"], "Full cohort lineage changed")
    data = v.pilot.PilotSourceData(ctx)
    steps = max(args.min_steps, coverage_steps(data.pools, args.batch_size))
    cfg["settings"].update(steps=steps, batch_size=args.batch_size, accumulation=1, seed=17, learning_rate=.0003,
                           weight_decay=cfg["weight_decay"], warmup_fraction=cfg["warmup_fraction"], checkpoint_every=args.checkpoint_every)
    cfg.update(version="CORAL-full-source-fixed_width-pair-1", encoder_versions={"fixed_width":"fixed_width","adaptive_width":"decay_gating"},
        encoder_version="paired", parent_encoder_version="fixed_width", parent_dir=str(root), parent_export=fitted["exports"]["full"],
        parent_report_sha256=v.f.sha256(root/(v.PREFIX+"_run_report.json")), variants=list(ARMS), primary_variant="adaptive_width",
        trainable="independent_fixed_width_branch_and_ABC_residual_heads", widths_by_arm={"fixed_width":[12],"adaptive_width":[4,8,12]},
        min_steps=args.min_steps, router_fit_role="source_all_task_windows")
    for module in (p, p.net, evaluation, sys.modules[__name__]):
        path = Path(module.__file__)
        cfg["code_sha256"][path.name] = v.f.sha256(path)
    token = v.b.canonical_hash(cfg)
    with v.rt.run_directory(ctx, args, cfg, PREFIX) as out:
        try:
            if not v.rt.read_completed(out, PREFIX, token, STATUS):
                print(f"[full source] {len(ctx.pilot['source_vehicles'])} vehicles, {steps} updates per arm", flush=True)
                origin = v.load_bundle(root, str(ctx.device))
                parts, bundles, rules = initialize(origin)
                fit(parts, rules, origin, data, ctx, cfg, out)
                exports = {}
                for arm in ARMS:
                    folder = out/arm
                    folder.mkdir(exist_ok=True)
                    identity = dict(variant=arm, encoder_version=cfg["encoder_versions"][arm], parent_encoder_version="fixed_width",
                                    parent=cfg["parent_export"], config_sha256=token)
                    enc_sha = v.export_module(parts[arm].branch, folder/"encoder.pt", identity)
                    heads_sha = v.export_module(parts[arm].heads, folder/"heads.pt", dict(identity, encoder_sha256=enc_sha))
                    exports[arm] = dict(encoder_sha256=enc_sha, heads_sha256=heads_sha)
                for part in parts.values():
                    part.requires_grad_(False).eval()
                routers = calibrate(bundles, rules, data, ctx, out, token)
                exports["adaptive_width"]["routers_sha256"] = v.f.sha256(out/"routers.pt")
                summary = evaluate(ctx, bundles, rules, routers, records, cfg, out)
                v.rt.write_completed(out, PREFIX, dict(status=STATUS, config=cfg, config_sha256=token, exports=exports,
                    comparisons=summary, target_used=False, updates_per_arm=steps, updates_per_residual_head=steps))
            print((out/"summary_report.txt").read_text(encoding="utf-8"))
        except (Exception, KeyboardInterrupt) as exc:
            v.rt.fail(out, PREFIX, exc)
            raise


def load_pair(directory, device="cpu"):
    """Restore both trained ABC bundles, including the frozen deployment router."""
    root = Path(directory).resolve()
    report = v.control.completed_input(root, PREFIX, STATUS)
    cfg = report["config"]
    v.control.check_code(cfg)
    parent = Path(cfg["parent_dir"])
    v.rt.check_files(parent, {v.PREFIX+"_run_report.json": cfg["parent_report_sha256"]})
    parts, bundles, rules = initialize(v.load_bundle(parent, device))
    for arm in ARMS:
        identity = dict(variant=arm, encoder_version=cfg["encoder_versions"][arm], parent_encoder_version="fixed_width",
                        parent=cfg["parent_export"], config_sha256=report["config_sha256"])
        bound = report["exports"][arm]
        for name, module, metadata, sha in (
                ("encoder.pt", parts[arm].branch, identity, bound["encoder_sha256"]),
                ("heads.pt", parts[arm].heads, dict(identity, encoder_sha256=bound["encoder_sha256"]), bound["heads_sha256"])):
            v.require(report["files"][arm+"/"+name] == sha, "Export binding changed")
            saved = torch.load(root/arm/name, map_location=device, weights_only=True)
            v.require(saved["identity"] == metadata, "Wrong trained arm identity")
            module.load_state_dict(saved["state"])
    v.require(report["files"]["routers.pt"] == report["exports"]["adaptive_width"]["routers_sha256"], "Router export changed")
    routers = torch.load(root/"routers.pt", map_location="cpu", weights_only=True)
    zero = bundles["adaptive_width"]
    encoder = p.net.SharedWidthEncoder(zero["A"].encoder, rules, routers)
    bundles["adaptive_width"] = {t: p.net.RoutedTask(model, encoder) for t, model in zero.items()}
    for models in bundles.values():
        for model in models.values():
            model.requires_grad_(False).eval()
    return bundles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed fixed_width pilot training directory containing full")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-steps", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=2, help="Same windows per task and optimizer step in both arms")
    parser.add_argument("--checkpoint-every", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
