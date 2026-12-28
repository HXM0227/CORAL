#!/usr/bin/env python3
"""Train support encoder."""


import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import math
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import support_encoder as enc
import train_local_encoder as prior
import local_encoder as le
import pretrain_encoder as pre
import diagnose_shared as diag
import random_frozen_control as control

f, b, n, st, rt = control.f, control.b, control.n, control.st, control.rt
d, r, train, transfer = control.d, control.r, control.train, control.transfer
require = rt.require
VERSION = "CORAL-source-support-experiment"
STATUS = "complete_support_encoder_experiment"
PREFIX = "shared_hierarchy"
CALIBRATION_RULE = "exact_replayed_source_inputs_positive_d_median_clipped_positive_total_support_median_over_D"


def update_input_digest(digest, inputs):
    for key in sorted(n.INPUT_KEYS):
        value = inputs[key].detach().cpu().contiguous()
        descriptor = repr((key, str(value.dtype), tuple(value.shape))).encode()
        digest.update(len(descriptor).to_bytes(8, "big")); digest.update(descriptor)
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(raw).to_bytes(8, "big")); digest.update(raw)


def collate_inputs(examples):
    """Same input padding as n.collate_examples; never reads target mappings."""
    require(bool(examples) and all(set(e["inputs"]) == n.INPUT_KEYS for e in examples), "Invalid input-only calibration batch")
    sizes = [e["inputs"]["x"].shape for e in examples]
    require(len({shape[0] for shape in sizes}) == 1, "Source input grids differ within batch")
    B, T, E = len(examples), sizes[0][0], max(shape[1] for shape in sizes)
    inputs = dict(x=torch.zeros(B, T, E, 63), entity_type=torch.full((B, E), -1, dtype=torch.long),
                  entity_exists=torch.zeros(B, E, dtype=torch.bool), category_codes=torch.zeros(B, T, 3, dtype=torch.long),
                  category_flags=torch.zeros(B, T, 3, 4), elapsed_seconds=torch.zeros(B, T), time_exists=torch.zeros(B, T, dtype=torch.bool))
    for i, example in enumerate(examples):
        for key, tensor in example["inputs"].items():
            if key == "x": inputs[key][i, :, :sizes[i][1]] = tensor
            elif key in ("entity_type", "entity_exists"): inputs[key][i, :sizes[i][1]] = tensor
            else: inputs[key][i] = tensor
    return inputs


def exact_disk_median(path, count):
    """In-place mapped selection: exact multiset median without a RAM copy."""
    require(count > 0 and path.stat().st_size == count * 8, "Calibration spool size/count mismatch")
    values = np.memmap(path, mode="r+", dtype="<f8", shape=(count,))
    low, high = (count - 1) // 2, count // 2
    values.partition((low, high))
    result = float(values[low] / 2. + values[high] / 2.)
    values.flush(); del values
    require(math.isfinite(result) and result > 0, "Invalid exact calibration median")
    return result


def replay(dataset, settings, source_roles):
    for step in range(settings["steps"]):
        objective, ordinal = st.objective_step(step)
        for micro in range(settings["accumulation"]):
            examples = dataset.sample(objective, ordinal * settings["accumulation"] + micro, settings["batch_size"])
            require(all(source_roles[e["audit"]["vehicle_id"]] == "source" for e in examples), "Calibration cannot access a non-source vehicle")
            # Target tensors are neither read nor passed to the estimator.
            yield collate_inputs(examples)


def calibrate(ctx, dataset, settings, old, out, input_digest):
    """Two input-only passes over the exact original presentation/mask sequence.

    Exact positive multisets are spooled to disk; no reservoir, quantile sketch,
    score search, new raw-data scan or optimizer update is used. An interrupted
    uncommitted calibration restarts; a committed one must verify unchanged.
    """
    folder = (out / "calibration").resolve(); folder.mkdir(exist_ok=True)
    path, anchor = folder / "calibration.json", folder / "state.json"
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["input_config_sha256"] == input_digest, "Calibration input binding changed")
        rt.check_files(folder, {path.name: state["report_sha256"]})
        result = b.read_json(path)
        require(result["rule"] == CALIBRATION_RULE and result["source_pool_sha256"] == old["source_pool_sha256"]
                and result["input_config_sha256"] == input_digest and result["roles"] == ["source"]
                and result["first_pass_input_sha256"] == result["second_pass_input_sha256"], "Frozen calibration report changed")
        require(all(math.isfinite(result[k]) and result[k] > 0 for k in ("tau_seconds", "prior_strength")), "Invalid committed calibration values")
        # Power loss after the calibration commit but before scratch cleanup
        # must reuse the committed values without retaining huge spool files.
        if (folder / "uncommitted_spool").exists():
            shutil.rmtree(folder / "uncommitted_spool")
        return result
    require(not rt.completion_expected(out, PREFIX) and not (out / (PREFIX + "_config.json")).exists(),
            "Calibration state missing after resolved config/training; cannot refit")
    scratch = folder / "uncommitted_spool"
    restarted_uncommitted = scratch.exists()
    if restarted_uncommitted:
        shutil.rmtree(scratch)
    scratch.mkdir()
    grid = float(ctx.settings["grid_seconds"])
    histories = {int(rec["window"]["input_seconds"]) for rec in ctx.source_manifest["records"]}
    require(histories == {300} and 0 < grid <= 300, "Expected unchanged L300 protocol and valid actual grid interval")
    history = 300.
    begin = time.perf_counter()
    counts, fingerprints = [], []
    tau = None
    presentations = 0
    for pass_number in (0, 1):
        dataset.bind(r.read_csv(ctx.pretrain_dir / "hierarchical/training_log.csv"), settings)
        fp = hashlib.sha256(); count = 0; batches = 0
        spool = scratch / ("ages.bin" if pass_number == 0 else "support.bin")
        with spool.open("wb") as stream, torch.no_grad():
            for inputs in replay(dataset, settings, ctx.roles):
                update_input_digest(fp, inputs); batches += 1
                clean = enc.sanitize(inputs)
                for vehicle in range(clean.B):
                    obs = enc.observations(clean, vehicle, tau, features=False)
                    if pass_number == 0:
                        arrays = [item["d"][item["eligible"] & (item["d"] > 0)].cpu().numpy() for item in obs]
                        values = np.concatenate(arrays) if arrays else np.empty(0)
                    else:
                        values = enc.support_totals(obs, clean.kinds[vehicle], clean.exists[vehicle]).cpu().numpy().reshape(-1)
                        require(np.isfinite(values).all(), "Nonfinite source exposure; calibration failed")
                        values = values[values > 0]
                    require(np.isfinite(values).all(), "Nonfinite source input age; calibration failed")
                    stream.write(np.asarray(values, dtype="<f8").tobytes()); count += len(values)
                if batches % max(1, settings["log_every"] * settings["accumulation"]) == 0:
                    print(f"Source calibration pass {pass_number + 1}/2 batch {batches} values={count}", flush=True)
        counts.append(count); fingerprints.append(fp.hexdigest())
        if pass_number == 0:
            tau = float(np.clip(exact_disk_median(spool, count), grid, history)) if count else grid
            presentations = batches * settings["batch_size"]
        else:
            require(count > 0, "No positive source support; calibration/input integrity failure")
            strength = exact_disk_median(spool, count) / settings["width"]
    require(fingerprints[0] == fingerprints[1], "Source input/mask replay differs between calibration passes")
    result = dict(rule=CALIBRATION_RULE, input_config_sha256=input_digest, source_pool_sha256=old["source_pool_sha256"],
                  roles=["source"], labels_read_by_estimator=False, optimizer_updates=0, source_scaler_refitted=False,
                  tau_seconds=tau, prior_strength=strength, age_conversion_seconds=enc.AGE_SECONDS,
                  actual_grid_seconds=grid, lookback_seconds=history, positive_age_elements=counts[0],
                  positive_receiver_totals=counts[1], source_presentations_per_pass=presentations,
                  first_pass_input_sha256=fingerprints[0], second_pass_input_sha256=fingerprints[1],
                  seconds=time.perf_counter() - begin, measurement_complete=not restarted_uncommitted,
                  earlier_uncommitted_calibration_time_unknown=restarted_uncommitted,
                  median="exact_disk_mapped_in_place_partition",
                  weighting="original presentation multiplicity; each qualified time/entity/field for age; each existing patch/receiver for support")
    f.atomic_json(path, result)
    f.atomic_json(anchor, dict(input_config_sha256=input_digest, report_sha256=f.sha256(path)))
    shutil.rmtree(scratch)
    return result


def aggregate_transfer(out, jobs, ctx):
    summary, metrics, coverage, logs = [], [], [], []
    sequences, encoders = defaultdict(list), defaultdict(set)
    for job in jobs:
        folder = out / (job["architecture"] + "_" + job["task"])
        prefix = dict(architecture=job["architecture"], encoder_sha256=job["encoder_sha256"])
        encoders[job["architecture"]].add(job["encoder_sha256"])
        current = r.read_csv(folder / "training_log.csv")
        sequences[job["task"]].append([[row[k] for k in control.BUDGET_KEYS] for row in current])
        logs.extend(dict(prefix, **row) for row in current)
        for stage, record in job["evaluations"].items():
            transfer.verify_validation(folder, record, ctx.archives)
            path = r.inside(folder, record["path"]).parent
            for name, destination in (("validation_summary.csv", summary), ("validation_per_vehicle.csv", metrics), ("validation_coverage.csv", coverage)):
                destination.extend(dict(prefix, stage=stage, **row) for row in r.read_csv(path / name))
    require(set(encoders) == set(enc.VARIANTS) and all(len(s) == 1 for s in encoders.values()), "ABC must reuse one encoder per arm")
    require(set(sequences) == set(transfer.TASKS) and all(len(s) == len(enc.VARIANTS) and all(v == s[0] for v in s) for s in sequences.values()),
            "Three-arm frozen-head source budgets differ")
    for name, rows in (("transfer_summary.csv", summary), ("transfer_per_vehicle.csv", metrics), ("transfer_coverage.csv", coverage), ("transfer_training_log.csv", logs)):
        train.atomic_csv(out / name, rows)
    return summary


def apis(calibration, evaluation=None):
    shared = SimpleNamespace(**dict(vars(st), load_encoder_payload=enc.load_encoder_payload))
    optimizer_namespace = SimpleNamespace(**dict(vars(torch.optim), AdamW=enc.ProjectedAdamW))
    torch_namespace = SimpleNamespace(**dict(vars(torch), optim=optimizer_namespace))
    def factory(variant, settings, device):
        return enc.new_model(variant, dict(settings, tau_seconds=calibration["tau_seconds"], prior_strength=calibration["prior_strength"]), device)
    pre_api = le.make_api(pre, dict(st=shared, torch=torch_namespace, new_model=factory, ARCHITECTURES=enc.VARIANTS, VERSION=VERSION))
    changes = dict(st=shared, ARCHITECTURES=enc.VARIANTS, VERSION=VERSION, aggregate=aggregate_transfer)
    if evaluation is not None:
        changes["evaluate"] = evaluation
    return pre_api, le.make_api(transfer, changes)


def measure(out, key, phase, digest, device, callback, reset_peak=True):
    """Persist observed wall/peak cost across controlled interruptions.

    After an abrupt process death the missing interval is marked incomplete,
    never presented as a complete campaign timing or peak measurement.
    """
    folder = (out / "resources").resolve(); folder.mkdir(exist_ok=True)
    path, anchor = folder / (key + ".json"), folder / (key + ".state.json")
    previous = dict(seconds=0., peak_allocated_bytes=0, peak_reserved_bytes=0, measurement_complete=True, status="new")
    if anchor.exists():
        state = b.read_json(anchor)
        require(state["config_sha256"] == digest, "Resource record binding changed")
        rt.check_files(folder, {path.name: state["sha256"]})
        previous = b.read_json(path)
        require(previous["config_sha256"] == digest and previous["key"] == key, "Resource record identity changed")
        if previous["status"] == "complete":
            return callback()
    def save(value):
        f.atomic_json(path, value)
        f.atomic_json(anchor, dict(config_sha256=digest, sha256=f.sha256(path)))
    current = dict(previous, config_sha256=digest, key=key, phase=phase, status="running",
                   measurement_complete=previous["measurement_complete"] and previous["status"] != "running",
                   peak_scope="stage" if reset_peak else "parent_stage_cumulative")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if reset_peak:
            torch.cuda.reset_peak_memory_stats(device)
    save(current)
    begin = time.perf_counter()
    try:
        result = callback()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        current["status"] = "complete"
        return result
    except BaseException:
        current["status"] = "interrupted"
        raise
    finally:
        current["seconds"] += time.perf_counter() - begin
        if device.type == "cuda":
            current["peak_allocated_bytes"] = max(current["peak_allocated_bytes"], int(torch.cuda.max_memory_allocated(device)))
            current["peak_reserved_bytes"] = max(current["peak_reserved_bytes"], int(torch.cuda.max_memory_reserved(device)))
        save(current)


def model_costs(settings, calibration, pretrain_dir, old):
    original = control.initial_payload(pretrain_dir, old, "hierarchical")["encoder_state"]
    baseline = pre.new_model("hierarchical", settings, torch.device("cpu"))
    base_count = sum(p.numel() for p in baseline.parameters())
    results, first = [], None
    for variant in enc.VARIANTS:
        model = enc.new_model(variant, dict(settings, tau_seconds=calibration["tau_seconds"], prior_strength=calibration["prior_strength"]), "cpu")
        state = st.encoder_state(model)
        common = set(original) & set(state)
        require(all(torch.equal(original[k], state[k]) for k in common), "Unchanged backbone initialization differs from original step zero")
        if variant != "relation_bias":
            if first is not None:
                require(set(first) == set(model.state_dict()) and all(torch.equal(value, model.state_dict()[k]) for k, value in first.items()), "Candidate/control initial tensors differ")
            first = {k: v.clone() for k, v in model.state_dict().items()}
        total = sum(p.numel() for p in model.parameters())
        # The frozen layout has one Vehicle per sample. Its own speed/category
        # sender groups are always excluded from all-other; enumerate these
        # dormant coefficients rather than reporting every tensor as active.
        dormant = sum(feature_dim + 1 + settings["width"] for (kind, _, _), feature_dim in zip(enc.SLOTS, enc.FEATURE_DIMS)
                      if kind == n.VEHICLE) if variant != "relation_bias" else 0
        results.append(dict(architecture=variant, output_width=model.width, total_parameters=total,
                            encoder_parameters=sum(v.numel() for _, v in model.named_parameters() if not _.startswith(st.HEAD_PREFIXES)),
                            baseline_total_parameters=base_count, extra_parameters_vs_baseline=total - base_count,
                            removed_encoder_parameters=sum(original[k].numel() for k in set(original) - set(state)),
                            new_encoder_parameters=sum(v.numel() for k, v in model.named_parameters() if k not in original and not k.startswith(st.HEAD_PREFIXES)),
                            structurally_inactive_relation_coefficients=dormant,
                            structurally_active_parameters_including_heads=total - dormant,
                            active_count_scope="structural upper bound; dataset coverage and observed gradients not implied",
                            common_original_initial_tensors_match=True, shared_spatial_sites=2, sender_slots=len(enc.SLOTS),
                            numeric_feature_width=60, categorical_feature_width=1590, solver="equivalent_R13_Cholesky" if variant != "relation_bias" else "native_self_attention"))
    require(results[0]["total_parameters"] == results[1]["total_parameters"], "Candidate/control parameter counts differ")
    return results


def run_pretraining(ctx, args, out, digest, config, old, api, dataset):
    root = out / "pretrain"; root.mkdir(exist_ok=True)
    logs = r.read_csv(args.pretrain_dir / "hierarchical/training_log.csv")
    prior.compare_logs(logs, r.read_csv(args.pretrain_dir / "flat/training_log.csv"),
                       ("objective", "sample_signature", "real_supervision_elements", "supervision_by_field", "source_window_presentations_by_vehicle", "effective_entity_patch_tokens"))
    jobs = []
    for variant in enc.VARIANTS:
        checks = root / "source_checks" / variant; checks.mkdir(parents=True, exist_ok=True)
        factory = lambda unused, settings, device, variant=variant: api.new_model(variant, settings, device)
        check_api = le.make_api(pre, dict(new_model=factory))
        measure(out, "source_checks_" + variant, "source_checks", digest, ctx.device,
                lambda: check_api.source_checks(ctx, old["source_pool"], checks, digest))
        dataset.bind(logs, config["settings"])
        job = measure(out, "pretrain_" + variant, "pretraining", digest, ctx.device,
                      lambda: api.train_job(variant, dataset, old["source_pool"], root, digest, config["settings"], ctx.device))
        jobs.append(job)
        prior.compare_logs(r.read_csv(root / variant / "training_log.csv"), logs,
                           ("objective", "objective_update_ordinal", "sample_signature", "real_supervision_elements", "supervision_by_field", "source_window_presentations_by_vehicle", "original_cache_presentations", "source_window_presentations", "effective_entity_patch_tokens"))
    return jobs


def run_transfer(ctx, args, out, digest, config, jobs, api):
    root = out / "transfer"; root.mkdir(exist_ok=True)
    dataset = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
    connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
    results = []
    try:
        for info in jobs:
            variant = info["architecture"]
            payload = torch.load(r.inside(out / "pretrain", info["encoder_file"]), map_location="cpu", weights_only=True)
            for task in transfer.TASKS:
                logs = r.read_csv(args.transfer_dir / ("hierarchical_" + task) / "training_log.csv")
                dataset.bind(task, logs, config["head_settings"])
                results.append(measure(out, "head_" + variant + "_" + task, "head", digest, ctx.device,
                    lambda: api.train_job(variant, task, dataset, root, digest, ctx, config["head_settings"], info, payload, connection, prior.fixed_references(ctx, task))))
                prior.compare_logs(r.read_csv(root / (variant + "_" + task) / "training_log.csv"), logs, control.BUDGET_KEYS)
    finally:
        connection.close()
    api.aggregate(root, results, ctx)
    return results


def comparisons(out, reference):
    current_rows, current_summary = r.read_csv(out / "transfer_per_vehicle.csv"), r.read_csv(out / "transfer_summary.csv")
    old_rows, old_summary = r.read_csv(reference / "transfer_per_vehicle.csv"), r.read_csv(reference / "transfer_summary.csv")
    tables = [[], [], []]
    for against in ("support_permuted", "relation_bias", "flat", "hierarchical"):
        rows, summary = (current_rows, current_summary) if against in enc.VARIANTS else (old_rows, old_summary)
        choose = lambda values, architecture: [dict(row, architecture="paired_structure") for row in values if row["architecture"] == architecture and row["stage"] == "final"]
        pair = control.paired_tables(choose(current_rows, "support_fusion"), choose(rows, against), choose(current_summary, "support_fusion"), choose(summary, against))
        for destination, values in zip(tables, pair):
            for row in values:
                row.pop("architecture")
                benefit = row.get("P_benefit")
                if benefit is None and row["P_minus_R"] is not None:
                    benefit = (-1 if row["metric"] == "normalized_mae" else 1) * row["P_minus_R"]
                destination.append(dict(row, candidate="support_fusion", reference=against, candidate_benefit=benefit))
    for name, rows in zip(("structure_comparison_fields.csv", "structure_comparison_vehicles.csv", "structure_comparison_summary.csv"), tables):
        train.atomic_csv(out / name, rows)
    return tables[-1]


def support_audit(ctx, args, out, digest, diagnostic, calibration):
    """Fixed old diagnostic windows; descriptive inputs, never task evidence."""
    folder = out / "mechanism"; folder.mkdir(exist_ok=True)
    anchor = folder / "state.json"
    if anchor.exists():
        saved = b.read_json(anchor)
        require(saved["config_sha256"] == digest, "Support audit binding changed")
        rt.check_files(folder, saved["files"])
        return saved["summary"]
    selected = b.read_json(args.diagnostic_dir / "diagnostic_selection.json")
    connection = sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        require(selected == diag.selection(ctx, connection, diagnostic["config"]["windows_per_vehicle"]), "Fixed diagnostic input selection changed")
    finally:
        connection.close()
    dataset = transfer.SourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified, ctx.train_settings["example_cache_mib"] * 2**20)
    rows, categories, fields = [], [], []
    priority = torch.from_numpy(np.stack([np.random.default_rng(config_seed(ctx) + a).permutation(len(enc.SLOTS)) for a in range(5)]))
    with torch.no_grad():
        for item in selected:
            example = diag.get_example(ctx, dataset, item)
            inputs = collate_inputs([example]); clean = enc.sanitize(inputs)
            obs = enc.observations(clean, 0, calibration["tau_seconds"], features=False)
            for field in obs:
                slot = field["slot"]
                kind, channel, name = enc.SLOTS[slot]
                age = field["d"][field["eligible"]]
                positive = field["q"][field["q"] > 0]
                values = torch.empty(0)
                original, carried = 0, 0
                if channel < 7:
                    raw = clean.numeric[0, :, field["indices"], channel]
                    visible = raw[..., 1].bool() & raw[..., 7].bool()
                    values = raw[..., 0][visible]
                    original = int((raw[..., 2].bool() & visible).sum())
                    carried = int((raw[..., 3].bool() & visible).sum())
                    stats = ctx.scaler["fields"].get(name)
                    if stats and stats["available"]:
                        values = values.double() * stats["scale"] + stats["center"]
                    else:
                        values = torch.empty(0)
                else:
                    flag = clean.flags[0, :, channel - 7]
                    visible = flag[..., 0].bool()
                    original = int((flag[..., 1].bool() & visible).sum()) * len(field["indices"])
                    carried = int((flag[..., 2].bool() & visible).sum()) * len(field["indices"])
                fields.append(dict(role=item["role"], vehicle_id=item["vehicle_id"], task=item["task"], window_id=item["window"]["window_id"],
                                   sender_type=kind, field=name, qualified_positions=int(field["eligible"].sum()),
                                   original_visible_positions=original, carried_visible_positions=carried,
                                   age_approx_seconds_min=None if not len(age) else float(age.min()),
                                   age_approx_seconds_median=None if not len(age) else float(torch.quantile(age, .5)),
                                   age_approx_seconds_max=None if not len(age) else float(age.max()),
                                   positive_entity_patch_supports=len(positive), support_sum=float(positive.sum()),
                                   support_min=None if not len(positive) else float(positive.min()),
                                   support_max=None if not len(positive) else float(positive.max()),
                                   permitted_physical_value_min=None if not len(values) else float(values.min()),
                                   permitted_physical_value_max=None if not len(values) else float(values.max()),
                                   amplitude_or_error_filter_applied=False))
            for a in range(5):
                receivers = torch.where(clean.exists[0] & (clean.kinds[0] == a))[0]
                if not len(receivers):
                    continue
                support = []
                for field in obs:
                    q = field["q"][:, None].expand(-1, len(receivers), -1)
                    q = torch.where(receivers[:, None] != field["indices"][None], q, 0.)
                    support.append(q.sum(-1))
                S = torch.stack(support, -1)
                changed = enc.permute_support(S, priority[a])
                require(torch.allclose(S.sum(-1), changed.sum(-1), rtol=1e-12, atol=1e-12)
                        and torch.equal(S > 0, changed > 0), "Support allocation audit changed eligibility/total")
                for patch in range(clean.patches):
                    current = S[patch]; total = current.sum(-1)
                    positive = (current > 0).sum(-1)
                    moved = (current != changed[patch]).any(-1)
                    visible = clean.numeric[0, :, receivers, :, 1].bool().any(-1)
                    padded = torch.nn.functional.pad(visible, (0, 0, clean.padding, 0)).reshape(clean.patches, 6, len(receivers))
                    receiver_visible = padded[patch].any(0)
                    if a == n.VEHICLE:
                        flags = torch.nn.functional.pad(clean.flags[0, ..., 0].bool().any(-1), (clean.padding, 0)).reshape(clean.patches, 6)
                        receiver_visible |= flags[patch].any()
                    rows.append(dict(role=item["role"], vehicle_id=item["vehicle_id"], task=item["task"], window_id=item["window"]["window_id"],
                                     patch=patch, receiver_type=a, receivers=len(receivers), zero_support=int((total == 0).sum()),
                                     missing_receivers=int((~receiver_visible).sum()), positive_group_mean=float(positive.double().mean()),
                                     allocation_changed_receivers=int(moved.sum()), nonintervenable_receivers=int((~moved).sum()),
                                     total_support_mean=float(total.mean()), total_support_min=float(total.min()), total_support_max=float(total.max()),
                                     field_support_sums={enc.SLOTS[k][2]: float(current[:, k].sum()) for k in range(len(enc.SLOTS))}))
            for c in range(3):
                values, count = torch.unique(clean.codes[0, :, c][clean.flags[0, :, c, 0].bool()], return_counts=True)
                for code, number in zip(values.tolist(), count.tolist()):
                    categories.append(dict(role=item["role"], vehicle_id=item["vehicle_id"], task=item["task"], window_id=item["window"]["window_id"],
                                           category=c, encoded_code=code, visible_positions=number))
    train.atomic_csv(folder / "support_audit.csv", rows)
    train.atomic_csv(folder / "category_state_counts.csv", categories)
    train.atomic_csv(folder / "observation_qualification.csv", fields)
    f.atomic_json(folder / "selection.json", selected)
    summary = dict(windows=len(selected), rows=len(rows), selection_sha256=b.canonical_hash(selected),
                   allocation_changed_receivers=sum(row["allocation_changed_receivers"] for row in rows),
                   nonintervenable_receivers=sum(row["nonintervenable_receivers"] for row in rows),
                   scope="fixed_original_diagnostic_inputs_only_not_full_task_stratified_performance",
                   labels_used=False, probe_training_performed=False, mechanism_established=False)
    f.atomic_json(anchor, dict(config_sha256=digest, summary=summary,
                   files={name: f.sha256(folder / name) for name in ("support_audit.csv", "category_state_counts.csv", "observation_qualification.csv", "selection.json")}))
    return summary


def config_seed(ctx):
    return ctx.train_settings["seed"]


def resource_summary(out, calibration, jobs, heads, device):
    records = [b.read_json(path) for path in sorted((out / "resources").glob("*.json")) if not path.name.endswith(".state.json")]
    parent = [row for row in records if row["phase"] != "evaluation"]
    seconds = calibration["seconds"] + sum(row["seconds"] for row in parent)
    all_complete = calibration["measurement_complete"] and all(row["measurement_complete"] and row["status"] == "complete" for row in records)
    rows = []
    for job in jobs:
        rows.append(dict(phase="pretraining", architecture=job["architecture"], task="", updates=job["completed_optimizer_updates"],
                         train_seconds=job["train_seconds"], seconds_per_update=job["train_seconds"] / job["completed_optimizer_updates"],
                         peak_allocated_bytes=job["peak_allocated_bytes"], peak_reserved_bytes=job["peak_reserved_bytes"]))
    for job in heads:
        record = next(row for row in records if row["key"] == "head_" + job["architecture"] + "_" + job["task"])
        rows.append(dict(phase="head", architecture=job["architecture"], task=job["task"], updates=job["completed_optimizer_updates"],
                         train_seconds=job["train_seconds_excluding_validation"], seconds_per_update=job["train_seconds_excluding_validation"] / job["completed_optimizer_updates"],
                         peak_allocated_bytes=record["peak_allocated_bytes"], peak_reserved_bytes=record["peak_reserved_bytes"]))
    train.atomic_csv(out / "resource_costs.csv", rows)
    return dict(device=str(device), measured_device_stage_seconds=seconds, measurement_complete=all_complete,
                measured_campaign_gpu_days=seconds / 86400 if device.type == "cuda" and all_complete else None,
                observed_campaign_device_days=seconds / 86400, evaluation_seconds=sum(row["seconds"] for row in records if row["phase"] == "evaluation"),
                calibration_seconds=calibration["seconds"], optimizer_updates=sum(row["updates"] for row in rows),
                scope="calibration plus measured source-check/pretrain/head/audit stages; head includes evaluation/IO; evaluation not double counted; setup excluded",
                abrupt_process_death_may_leave_missing_intervals=not all_complete)


def format_report(report, summary, results):
    lines = ["SHARED_ENCODER_HIERARCHY", "config_sha256=" + report["config_sha256"],
             "source-only calibrated D64; three arms; one fixed encoder per ABC; development results",
             "CALIBRATION tau_seconds=" + str(report["calibration"]["tau_seconds"]) + " lambda=" + str(report["calibration"]["prior_strength"])]
    for row in summary:
        if row["scope"] == "all_real" and row["field"] == transfer.OVERALL:
            lines.append("COMPARISON " + " ".join(str(row[k]) for k in ("reference", "task", "metric", "vehicles_scored", "P_macro", "R_macro", "candidate_benefit", "P_better", "R_better", "tied")))
    for row in results:
        if row["architecture"] in enc.VARIANTS and row["scope"] == "shared_statistical" and row["field"] == transfer.OVERALL:
            lines.append("RESULT " + " ".join(str(row[k]) for k in ("architecture", "task", "metric", "score", "strong_reference_method", "strong_reference")))
    for row in report["model_costs"]:
        lines.append("PARAMETERS " + " ".join(str(row[k]) for k in ("architecture", "total_parameters", "new_encoder_parameters", "removed_encoder_parameters")))
    lines.extend(("RESOURCE " + str(report["resources"]), "mechanism_established=False", "END_SHARED_ENCODER_HIERARCHY"))
    return "\n".join(lines) + "\n"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "pretrain-dir", "transfer-dir", "diagnostic-dir", "output-dir"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    result.add_argument("--resume", action="store_true")
    return result


def run(args):
    for key in ("pretrain_dir", "transfer_dir", "diagnostic_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    for path in (args.pretrain_dir, args.transfer_dir, args.diagnostic_dir):
        require(args.output_dir != path and path not in args.output_dir.parents and args.output_dir not in path.parents, "Output overlaps immutable references")
    old = control.completed_input(args.pretrain_dir, "pretrain", pre.STATUS)
    previous = control.completed_input(args.transfer_dir, "transfer", transfer.STATUS)
    diagnostic = control.completed_input(args.diagnostic_dir, "diagnostic", diag.STATUS)
    random_dir = Path(diagnostic["config"]["control_dir"]).expanduser().resolve()
    require(args.output_dir != random_dir and random_dir not in args.output_dir.parents and args.output_dir not in random_dir.parents, "Output overlaps random-control reference")
    args.steps = old["config"]["settings"]["steps"]
    ctx = rt.preflight(args); ctx.pretrain_dir = args.pretrain_dir
    require(ctx.train_settings["width"] == 64, "New shared encoder requires the unchanged D64 reference experiment")
    for value in (old, previous, diagnostic):
        control.check_code(value["config"])
        require(value["training_roles"] == ["source"] and not value["target_used"], "Reference role boundary differs")
        for key, expected in (("SUPERVISED_report_sha256", f.sha256(ctx.supervised_dir / "run_report.json")), ("source_manifest_sha256", ctx.SUPERVISED_report["source_manifest_sha256"]),
                              ("scaler_sha256", f.sha256(ctx.scaler_file)), ("input_validation_sha256", f.sha256(ctx.input_validation_file)), ("index_sha256", ctx.index["sha256"])):
            require(value["config"][key] == expected, "Reference data binding differs: " + key)
    require(not old["validation_used"] and not old["C_supervision_used"] and not old["supervised_SUPERVISED_initialization"], "Original source-only pretraining provenance differs")
    require(previous["pretrain_report_sha256"] == f.sha256(args.pretrain_dir / "pretrain_run_report.json")
            and diagnostic["config"]["input_report_sha256"]["pretrain_dir"] == f.sha256(args.pretrain_dir / "pretrain_run_report.json")
            and diagnostic["config"]["input_report_sha256"]["transfer_dir"] == f.sha256(args.transfer_dir / "transfer_run_report.json"), "Reference linkage differs")
    require(b.canonical_hash(old["source_pool"]) == old["source_pool_sha256"], "Original source pool changed")
    modules = (sys.modules[__name__], enc, prior, le, pre, diag, control, transfer, st, rt, f, b, n, control.p, d, control.m, train, r, control.br)
    base = rt.make_config(ctx, args, VERSION, modules, dict(pretrain_dir=str(args.pretrain_dir), transfer_dir=str(args.transfer_dir), diagnostic_dir=str(args.diagnostic_dir),
        report_sha256={key: f.sha256(getattr(args, key) / name) for key, name in (("pretrain_dir", "pretrain_run_report.json"), ("transfer_dir", "transfer_run_report.json"), ("diagnostic_dir", "diagnostic_run_report.json"))},
        variants=list(enc.VARIANTS), head_settings=previous["config"]["settings"], source_pool_sha256=old["source_pool_sha256"],
        calibration_rule=CALIBRATION_RULE, receiver_chunk=enc.RECEIVER_CHUNK, sender_slots=[list(s) for s in enc.SLOTS], feature_dims=list(enc.FEATURE_DIMS),
        graph="all-other current-patch same-vehicle; raw-field sender keys/contents", spatial_sites=2, spatial_parameter_sharing="tied_both_sites",
        prior="incoming full-D64 token", solve="equivalent_R13_Cholesky_fp32", age_decay_arithmetic="float64", support_permutation="seeded_positive_group_priority_cycle_robustness",
        unit_direction_constraint="ProjectedAdamW_snapshot_project_zero_fallback_nonfinite_fail", candidate="support_fusion", ablation="support_permuted", direct_reference="relation_bias",
        training_roles=["source"], evaluation_roles=["validation"], target_used=False, confirmatory_result=False,
        mechanism_diagnostic_config=diagnostic["config_sha256"]))
    require(base["settings"] == old["config"]["settings"], "Original pretraining settings differ")
    for key in control.RUNTIME:
        if key != "settings":
            require(base[key] == old["config"][key] == previous["config"][key], "Reference/new runtime differs: " + key)
    with rt.run_directory(ctx, args, base, PREFIX + "_input") as out:
        try:
            dataset = prior.MatchedPretrainData(ctx.supervised_dir, ctx.source_manifest, old["source_pool"], ctx.scaler, ctx.settings, cache_mib=ctx.train_settings["example_cache_mib"])
            calibration = calibrate(ctx, dataset, base["settings"], old, out, b.canonical_hash(base))
            config = dict(base, calibration=dict(file="calibration/calibration.json", sha256=f.sha256(out / "calibration/calibration.json"),
                                                 tau_seconds=calibration["tau_seconds"], prior_strength=calibration["prior_strength"]))
            config_path = out / (PREFIX + "_config.json")
            if config_path.exists():
                require(b.read_json(config_path) == config, "Resolved calibration/config changed; cannot resume")
            else:
                f.atomic_json(config_path, config)
            digest = b.canonical_hash(config)
            report = rt.read_completed(out, PREFIX, digest, STATUS)
            if report is not None:
                print((out / "summary_report.txt").read_text(), end="", flush=True)
                return report
            f.atomic_json(out / (PREFIX + "_status.json"), dict(status="calibrated_source_pretraining_then_frozen_ABC", completion_expected=False))
            costs = model_costs(base["settings"], calibration, args.pretrain_dir, old)
            train.atomic_csv(out / "model_costs.csv", costs)
            def timed_evaluation(*values):
                folder, stage = values[5], values[2]
                key = "evaluation_" + folder.name + "_" + stage
                return measure(out, key, "evaluation", digest, ctx.device, lambda: transfer.evaluate(*values), reset_peak=False)
            pre_api, head_api = apis(calibration, timed_evaluation)
            jobs = run_pretraining(ctx, args, out, digest, config, old, pre_api, dataset)
            heads = run_transfer(ctx, args, out, digest, config, jobs, head_api)
            summary = comparisons(out / "transfer", args.transfer_dir)
            results = prior.full_results(out / "transfer", args.transfer_dir, args.diagnostic_dir)
            mechanism = measure(out, "support_audit", "support_audit", digest, ctx.device,
                                lambda: support_audit(ctx, args, out, digest, diagnostic, calibration))
            resources = resource_summary(out, calibration, jobs, heads, ctx.device)
            report = dict(status=STATUS, version=VERSION, config=config, config_sha256=digest, calibration=calibration,
                          pretraining_jobs=jobs, transfer_jobs=heads, model_costs=costs, resources=resources, mechanism_audit=mechanism,
                          training_roles=["source"], evaluation_roles=["validation"], target_used=False, source_scaler_refitted=False,
                          original_results_modified=False, same_encoder_SHA_reused_for_ABC=True, matched_original_source_budgets=True,
                          full_original_task_denominator_match=True, confirmatory_result=False, mechanism_established=False,
                          comparison_scope="three-arm development test; candidate/control equal parameters; direct and historical references costed separately")
            (out / "summary_report.txt").write_text(format_report(report, summary, results), encoding="utf-8")
            rt.write_completed(out, PREFIX, report)
            print((out / "summary_report.txt").read_text(), end="", flush=True)
            return report
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError, sqlite3.Error, csv.Error) as exc:
        cli.exit(2, f"Shared encoder hierarchy stopped; committed checkpoints preserved: {type(exc).__name__}: {exc}\n")
