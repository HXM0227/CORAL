"""Compute vehicle-level scores and paired statistical tests."""
import sys
sys.dont_write_bytecode = True

import math
from collections import Counter, defaultdict

import numpy as np
import torch

import b_readout
import evaluation_artifacts as art

abc, b, d, f, require = art.abc, art.b, art.d, art.f, art.require
m, n = abc.m, abc.n
BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, TIE_ATOL = 20_000, 20261124, 1e-12
C_FIELD = "low_voltage_ranking"
METRICS = ("mae", "rmse", "normalized_mae", "ndcg", "recall")


def predict_tabular(inputs, task, models, threads):
    if not models:
        return [{} for _ in inputs]
    result = [{name: np.full(abc.models.output_shape(sample, task), np.nan) for name in models}
              for sample in inputs]
    rows = defaultdict(list)
    for i, sample in enumerate(inputs):
        for field, (data, offset, positions) in abc.models.tabular_rows(sample, task).items():
            rows[field].append((i, data, offset, positions))
    for field, records in rows.items():
        matrix = np.concatenate([row[1] for row in records])
        splits = np.cumsum([len(row[1]) for row in records[:-1]])
        for name, fitted in models.items():
            if field not in fitted:
                continue
            pred = np.asarray(abc.models.predict_estimator(name, fitted[field], matrix, threads))
            require(pred.shape == (len(matrix),), f"Wrong shape for {task}/{name}/{field}")
            for (i, _, offset, positions), values in zip(records, np.split(pred, splits)):
                result[i][name].ravel()[positions] = values + offset
    return result


@torch.inference_mode()
def predict_batch(examples, task, decay_gating, tabular, neural, ctx, threads):
    inputs = [example["inputs"] for example in examples]
    rows = predict_tabular(inputs, task, tabular, threads)
    batch = n.to_device(abc.train_support_encoder.collate_inputs(examples), ctx.device)
    # All readouts see only allowed history and the source-scaled B history mean.
    base = batch["x"].new_zeros((*batch["entity_exists"].shape, n.CHANNELS))
    if task == "B" and decay_gating:
        for i, example in enumerate(examples):
            past = example["past_base"]
            base[i, :len(past)] = torch.from_numpy(past).to(ctx.device)
    key = task.lower()
    expected_shape = (len(inputs), *abc.models.output_shape({"x": batch["x"][0]}, task))
    for name, model in {**neural, **decay_gating}.items():
        decay_gating_output = model(batch, base) if name in decay_gating else None
        value = decay_gating_output[key] if decay_gating_output is not None else model(batch)
        require(value.shape == expected_shape, f"Wrong output shape: {task}/{name}")
        values = value.cpu().numpy()
        for i, sample in enumerate(inputs):
            entities = sample["x"].shape[1]
            rows[i][name] = values[i, :, :entities] if task == "A" else values[i, :entities]
            if task == "C" and decay_gating_output is not None and "prior_available" in decay_gating_output:
                cells = examples[i]["layout"]["cell"]
                actual = decay_gating_output["prior_available"][i, cells].cpu().numpy()
                expected = np.isfinite(examples[i]["statistical"]["history_relative_bias"])
                require(np.array_equal(actual, expected), f"Changed C prior availability: {name}")
    return rows


def add_ranking(counter, labels, scores, ranking, block):
    require(ranking["eligible"] and np.array_equal(labels, ranking["eligible_cells"]),
            "C labels differ from the frozen ranking mask")
    counter["candidate"] += 1
    counter["labels"] += 1
    counter["label_blocks"].add(block)
    elements = int(labels.sum())
    counter["label_elements"] += elements
    ready = {name: bool(len(values) and np.isfinite(values).all()) for name, values in scores.items()}
    for name, ok in ready.items():
        counter["method_windows"][name] += int(ok)
        counter["method_elements"][name] += elements if ok else 0
    if all(ready.values()):
        counter["common"] += 1
        counter["common_blocks"].add(block)
        counter["common_elements"] += elements
        for name, values in scores.items():
            ndcg, recall = b.tie_aware_ranking(values, ranking["relevance"], labels,
                                              ranking["relevant_set"], ranking["k"])
            counter["sum_ndcg"][name] += ndcg
            counter["sum_recall"][name] += recall


def coverage_ok(windows, blocks):
    return windows >= b.MIN_WINDOWS and blocks >= b.MIN_BLOCKS


def field_score(counter, name, task, field, scaler):
    values = dict.fromkeys(METRICS)
    common = counter["common"]
    if common and task == "C":
        values.update(ndcg=counter["sum_ndcg"][name]/common, recall=counter["sum_recall"][name]/common)
    elif common:
        mae = counter["sum_abs"][name]/common
        values.update(mae=mae, rmse=math.sqrt(counter["sum_sq"][name]/common),
                      normalized_mae=mae/scaler["fields"][field]["scale"])
    return values


def mean_seeds(scores):
    return {key: (float(np.mean([scores[seed][key] for seed in art.SEED_MODELS]))
                  if scores[art.SEED_MODELS[0]][key] is not None else None) for key in METRICS}


def score_vehicle(ctx, connection, car, task, decay_gating, tabular, neural, options, registration, *,
                  role="target", primary=None):
    require(role in ("validation", "target") and ctx.roles[car] == role, "EVALUATION vehicle role differs")
    fields = sorted(field for field, row in registration.items() if f.truth(row["label_qualified"]))
    statistics = art.statistical_methods(task)
    names = (*decay_gating, *tabular, *neural, *statistics)
    aggregate = set(decay_gating) == set(art.SEED_MODELS)
    methods = (*names, "decay_gating") if aggregate else names
    counters = {field: b.new_counter() for field in fields}
    primary_counters = {field: b.new_counter() for field in fields} if primary else {}
    pair_scope = (*art.SEED_MODELS, primary, *statistics) if primary else ()
    output_blocks, used_archives = defaultdict(set), {}
    task_counts, batch = Counter(), []
    label_key = task.lower()

    def consume():
        # Match the original evaluation batch boundaries for each archived method.
        # The outer batch is a multiple of each frozen inner batch size.
        prediction_rows = [{} for _ in batch]
        inference_groups = defaultdict(lambda: ({}, {}, {}))
        for models, slot in ((decay_gating, 0), (tabular, 1), (neural, 2)):
            for name, model in models.items():
                size = options.get("method_batches", {}).get(name, options["batch_size"])
                inference_groups[size][slot][name] = model
        for size, group in inference_groups.items():
            for offset in range(0, len(batch), size):
                for i, preds in enumerate(predict_batch(
                        batch[offset:offset+size], task, *group, ctx, options["threads"]), offset):
                    prediction_rows[i].update(preds)
        for example, predictions in zip(batch, prediction_rows):
            labels = example["targets"][label_key + "_mask"].numpy()
            if not labels.any():
                continue
            truth = example["targets"][label_key].numpy()
            field_indices = example["targets"]["field_index"].numpy()
            block = example["time_block"]
            stats = example["statistical"]
            outputs = {name: predictions[name] if name in predictions else stats[name] for name in names}
            window_success, window_paired = set(), False
            for field, counter in counters.items():
                old_common = counter["common"]
                old = counter["method_windows"].copy()
                if task == "C":
                    cells = example["layout"]["cell"]
                    field_labels = labels[cells]
                    field_outputs = {name: (predictions[name][cells] if name in predictions else stats[name])
                                     for name in names}
                    add_ranking(counter, field_labels, field_outputs, example["ranking"], block)
                    if primary:
                        add_ranking(primary_counters[field], field_labels, {name: field_outputs[name] for name in pair_scope},
                                    example["ranking"], block)
                    seed_elements = int(field_labels.sum()) if aggregate and all(
                        counter["method_windows"][seed] > old[seed] for seed in art.SEED_MODELS) else 0
                else:
                    field_labels = labels & (field_indices == n.FIELD_ID[field])
                    scale = ctx.scaler["fields"][field]["scale"]
                    b.record_regression(counter, outputs, truth, field_labels, scale, block)
                    if primary:
                        b.record_regression(primary_counters[field], {name: outputs[name] for name in pair_scope},
                                            truth, field_labels, scale, block)
                    seed_elements = 0
                    if aggregate:
                        seed_mask = field_labels.copy()
                        for name in art.SEED_MODELS:
                            seed_mask &= np.isfinite(outputs[name])
                        seed_elements = int(seed_mask.sum())
                if aggregate:
                    counter["method_windows"]["decay_gating"] += int(seed_elements > 0)
                    counter["method_elements"]["decay_gating"] += seed_elements
                for name in methods:
                    if counter["method_windows"][name] > old[name]:
                        output_blocks[field, name].add(block)
                        window_success.add(name)
                window_paired |= counter["common"] > old_common
            task_counts.update("success_" + name for name in window_success)
            task_counts["paired"] += int(window_paired)
        batch.clear()

    for row, info in d.window_rows(connection, car):
        if not d.candidate(row, task):
            continue
        task_counts["candidate"] += 1
        if not fields:
            continue
        ep, local = ctx.archives.bounded(row, info)
        used_archives[info["file"]] = info["sha256"]
        example = n.make_example(ep, local, ctx.scaler, ctx.settings, d.TASK_PHASE[task], ctx.qualified[car])
        ready = bool(example["targets"][label_key + "_mask"].any())
        task_counts["label"] += int(ready)
        example["time_block"] = int(local["time_block"])
        example["statistical"] = m.statistical_predictions(ep, local, ctx.scaler, task, example)
        if task == "B" and decay_gating:
            example["past_base"] = b_readout.protocol_base(ep, local, ctx.scaler)[0]
        elif task == "C" and ready:
            settings = ctx.settings
            example["ranking"] = f.ranking_target(ep, int(local["input_end_ns"]), 300,
                                                   ctx.scaler["fields"]["cell"]["resolution"],
                                                   settings["future_tolerance_seconds"],
                                                   settings["min_future_fraction"], settings["min_cell_fraction"])
        batch.append(example)
        if len(batch) == options["batch_size"]:
            consume()
    if batch:
        consume()

    field_rows, coverage, primary_rows = [], [], []
    for field, original in sorted(registration.items()):
        counter = counters.get(field, b.new_counter())
        qualified = field in counters
        if qualified:
            require((counter["labels"], len(counter["label_blocks"])) ==
                    (int(original["label_windows"]), int(original["label_time_blocks"])),
                    f"Rebuilt labels differ from QUALIFICATION: {car}/{task}/{field}")
            if task != "C":
                require(counter["label_elements"] == int(original["label_elements"]),
                        f"Rebuilt target element count differs from QUALIFICATION: {car}/{task}/{field}")
        common = counter["common"]
        common_ok = qualified and coverage_ok(common, len(counter["common_blocks"]))
        scores = {name: field_score(counter, name, task, field, ctx.scaler) for name in names}
        if aggregate:
            scores["decay_gating"] = mean_seeds(scores)
        for name, values in scores.items():
            count = counter["method_windows"][name]
            blocks = len(output_blocks[field, name])
            field_rows.append(dict(vehicle_id=car, role=role, task=task, track=art.TRACK[task],
                                   scope=abc.SCOPE, field=field, method=name, common_windows=common,
                                   common_elements=counter["common_elements"], common_qualified=common_ok, **values))
            coverage.append(dict(vehicle_id=car, task=task, field=field, method=name,
                                 candidate_windows=int(original["candidate_windows"]),
                                 qualification_label_windows=int(original["label_windows"]), label_qualified=qualified,
                                 label_windows=counter["labels"], label_elements=counter["label_elements"],
                                 label_time_blocks=len(counter["label_blocks"]),
                                 output_windows=count, output_elements=counter["method_elements"][name],
                                 output_time_blocks=blocks, output_qualified=qualified and coverage_ok(count, blocks),
                                 paired_windows=common, paired_elements=counter["common_elements"],
                                 paired_time_blocks=len(counter["common_blocks"]), paired_qualified=common_ok))
        if primary and qualified:
            paired = primary_counters[field]
            metric = art.PRIMARY_METRIC[task]
            scoped = {name: field_score(paired, name, task, field, ctx.scaler) for name in (*art.SEED_MODELS, primary)}
            primary_rows.append(dict(vehicle_id=car, task=task, field=field, metric=metric, reference=primary,
                                     common_windows=paired["common"], common_elements=paired["common_elements"],
                                     common_time_blocks=len(paired["common_blocks"]),
                                     common_qualified=coverage_ok(paired["common"], len(paired["common_blocks"])),
                                     decay_gating=mean_seeds(scoped)[metric], baseline=scoped[primary][metric]))
    by_method = defaultdict(list)
    for row in coverage:
        by_method[row["method"]].append(row)
    task_rows = []
    for name in methods:
        rows = by_method[name]
        task_rows.append(dict(vehicle_id=car, task=task, method=name, candidate_windows=task_counts["candidate"],
                              label_qualified=bool(fields), label_windows=task_counts["label"],
                              label_elements=sum(row["label_elements"] for row in rows),
                              output_windows=task_counts["success_" + name],
                              output_elements=sum(row["output_elements"] for row in rows),
                              output_qualified=any(row["output_qualified"] for row in rows),
                              paired_windows=task_counts["paired"],
                              paired_elements=sum(row["paired_elements"] for row in rows),
                              paired_qualified=any(row["paired_qualified"] for row in rows)))
    return dict(scores=field_rows, field_coverage=coverage, vehicle_coverage=task_rows,
                primary_fields=primary_rows, archives=used_archives)


def paired_statistics(delta):
    if not len(delta):
        return dict(benefit=None, median_benefit=None, ci95_lower=None, ci95_upper=None, wins=0, losses=0, ties=0, p_sign=None)
    require(np.isfinite(delta).all(), "Nonfinite vehicle difference")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicates = np.concatenate([delta[rng.integers(len(delta), size=(500, len(delta)))].mean(1)
                                 for _ in range(BOOTSTRAP_REPLICATES // 500)])
    lo, hi = np.quantile(replicates, [.025, .975])
    wins, losses = int((delta > TIE_ATOL).sum()), int((delta < -TIE_ATOL).sum())
    non_ties = wins + losses
    probability = min(1., 2 * sum(math.comb(non_ties, i) for i in range(min(wins, losses)+1)) / 2**non_ties)
    return dict(benefit=float(delta.mean()), median_benefit=float(np.median(delta)), ci95_lower=float(lo), ci95_upper=float(hi),
                wins=wins, losses=losses, ties=len(delta)-non_ties, p_sign=probability)


def apply_holm(rows):
    ordered = sorted(rows, key=lambda row: (row["p_sign"] if row["p_sign"] is not None else 1., row["task"]))
    running = 0.
    for i, row in enumerate(ordered):
        p = row["p_sign"]
        running = max(running, min(1., (len(rows)-i) * (p if p is not None else 1.)))
        row["p_holm"] = running if p is not None else None


def tables(score_rows, field_coverage, vehicle_coverage, primary_fields, plan):
    macro = {(row["task"], row["method"]): row for row in m.summarize(score_rows) if row["field"] == abc.OVERALL}
    scores_by_vehicle = defaultdict(list)
    for row in primary_fields:
        if row["common_qualified"]:
            scores_by_vehicle[row["task"], row["vehicle_id"]].append(row)

    counts = defaultdict(Counter)
    for row in vehicle_coverage:
        group = counts[row["task"], row["method"]]
        group["pool_vehicles"] += 1
        group["candidate_vehicles"] += int(row["candidate_windows"] > 0)
        for stage in ("label", "output", "paired"):
            key = stage + "_qualified"
            group[key + "_vehicles"] += int(row[key])
        for key in ("candidate_windows", "label_windows", "label_elements", "output_windows",
                    "output_elements", "paired_windows", "paired_elements"):
            group[key] += row[key]

    main, seeds, paired, pairs, denominators = [], [], [], [], []
    for task in art.TASKS:
        reference = plan["primary_references"][task]
        metric = art.PRIMARY_METRIC[task]
        for name in ("decay_gating", *art.SEED_MODELS, *plan["baseline_jobs"][task], *art.statistical_methods(task)):
            summary = macro.get((task, name), {})
            denominators.append(dict(task=task, method=name, **counts[task, name]))
            row = dict(task=task, method=name, comparison_scope="all_methods_common", primary_metric=metric,
                       score=summary.get(metric+"_vehicle_macro"), recall=summary.get("recall_vehicle_macro"),
                       vehicles_scored=summary.get("vehicles_scored", 0), primary_reference=name == reference,
                       seed_std=None, scope="internal_development_holdout")
            if name == "decay_gating" and row["vehicles_scored"]:
                seed_scores = [macro[task, s][metric+"_vehicle_macro"] for s in art.SEED_MODELS]
                row["seed_std"] = float(np.std(seed_scores, ddof=1))
            (seeds if name in art.SEED_MODELS else main).append(row)
        task_pairs = []
        for car in plan["split"]["target"]:
            rows = scores_by_vehicle[task, car]
            if not rows:
                continue
            left = float(np.mean([r["decay_gating"] for r in rows]))
            right = float(np.mean([r["baseline"] for r in rows]))
            delta = right-left if task in ("A", "B") else left-right
            task_pairs.append(dict(task=task, metric=metric, reference=reference, vehicle_id=car,
                                   decay_gating=left, baseline=right, decay_gating_benefit=delta,
                                   fields_scored=len(rows), common_field_windows=sum(r["common_windows"] for r in rows)))
        require(task_pairs, f"No eligible primary paired vehicles for {task}")
        pairs.extend(task_pairs)
        paired.append(dict(task=task, metric=metric, reference=reference, vehicles=len(task_pairs),
                           bootstrap_replicates=BOOTSTRAP_REPLICATES if task_pairs else 0,
                           **paired_statistics(np.array([row["decay_gating_benefit"] for row in task_pairs]))))
    apply_holm(paired)
    return {"table3_target": main, "denominators_target": denominators,
            "seed_scores_target": seeds, "paired_primary": paired, "paired_per_vehicle": pairs,
            "per_vehicle_fields": score_rows, "paired_primary_fields": primary_fields, "denominators_per_vehicle": vehicle_coverage,
            "denominators_per_vehicle_field": field_coverage}
