#!/usr/bin/env python3
"""Abc baseline training."""
import sys
sys.dont_write_bytecode = True

import hashlib
import os
import time
from collections import Counter, defaultdict
from shutil import copyfile

import numpy as np
import torch

import abc_baseline_models as models
import statistical_baselines as b
import training_data as d
import train_tasks as train
import neural_pipeline as n
import preprocess as f
import training_checks as p
import ridge_baselines as ridge
from shared_runtime import check_files, require


def cached_state(folder, name, token):
    path = folder / name
    if not path.exists():
        return None
    state = b.read_json(path)
    require(state["token"] == token, "Artifact configuration changed: " + str(path))
    check_files(folder, state["files"])
    return state


def source_fields(example, task, limit, seed):
    target = example["targets"]
    label, mask = (target[key].numpy() for key in (task.lower(), task.lower() + "_mask"))
    orig_count = int(mask.sum())
    label, mask = label.ravel(), mask.ravel()
    rng = np.random.default_rng(int(b.canonical_hash([seed, example["audit"]["window_id"]])[:16], 16))
    output, matched = {}, 0
    for field, (x, offset, positions) in models.tabular_rows(example["inputs"], task).items():
        selected = np.flatnonzero(mask[positions])
        matched += len(selected)
        if task == "B" and len(selected) > limit:
            selected = np.sort(rng.choice(selected, size=limit, replace=False))
        if len(selected):
            y = label[positions[selected]] - offset[selected]
            output[field] = (x[selected], y.astype(np.float32))
    require(matched == orig_count and matched > 0, "Frozen source labels disagree with legal field positions")
    return output


def reuse_a_shard(previous, folder, state_path, name, token, car, indices, source):
    previous_folder, previous_token = previous
    try:
        state = cached_state(previous_folder, state_path, previous_token)
        if state is None:
            return None
        expected_rows = sum(source.records[index]["real_targets"]["A"] for index in indices)
        require(state["task"] == "A" and state["vehicle_id"] == car and state["task_windows"] == len(indices)
                and set(state["files"]) == {name} and sum(row["rows"] for row in state["counts"].values()) == expected_rows,
                "Previous source shard differs from the frozen source windows or labels")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"[A SOURCE TABLE] Rebuilding {car} from frozen inputs. Previous shard unavailable: {exc}", flush=True)
        return None
    destination = folder / name
    temporary = destination.with_suffix(".npz.tmp")
    try:
        copyfile(previous_folder / name, temporary)
        require(f.sha256(temporary) == state["files"][name], "Previous source shard changed during copy")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    state = dict(state, token=token, reused_from={"directory": str(previous_folder), "config_sha256": previous_token})
    f.atomic_json(folder / state_path, state)
    return state


def source_shards(ctx, source, task, folder, args, token, previous_a=None):
    cars = sorted(source.pools[task])
    require(cars and all(ctx.roles[car] == "source" for car in cars), "Training requires frozen source vehicles")
    folder.mkdir(parents=True, exist_ok=True)
    shards = defaultdict(list)
    reused = 0
    for number, car in enumerate(cars, 1):
        slug = hashlib.sha256(car.encode()).hexdigest()
        state_path = slug + ".json"
        name = slug + ".npz"
        state = cached_state(folder, state_path, token)
        indices = source.pools[task][car]
        if state is None and task == "A" and previous_a is not None:
            state = reuse_a_shard(previous_a, folder, state_path, name, token, car, indices, source)
        if state is None:
            per_field = defaultdict(list)
            for index in indices:
                example = source.example(index, task)
                require(example["audit"]["vehicle_id"] == car, "Source vehicle identity changed")
                for field, pair in source_fields(example, task, args.b_max_targets, args.seed).items():
                    per_field[field].append(pair)
            arrays, counts = {}, {}
            for field, parts in per_field.items():
                x, y = zip(*parts)
                sizes = np.array([len(part) for part in y], dtype=np.int32)
                arrays[field + "_x"] = np.concatenate(x)
                arrays[field + "_y"] = np.concatenate(y)
                arrays[field + "_sizes"] = sizes
                counts[field] = {"windows": len(sizes), "rows": int(sizes.sum())}
            ridge.atomic_npz(folder / name, arrays)
            state = dict(token=token, task=task, vehicle_id=car, task_windows=len(indices),
                         counts=counts, files={name: f.sha256(folder / name)})
            f.atomic_json(folder / state_path, state)
        require(state["task"] == task and state["vehicle_id"] == car and state["task_windows"] == len(indices)
                and set(state["files"]) == {name}, "Source shard identity changed")
        for field in sorted(state["counts"]):
            shards[field].append(folder / name)
        reused += "reused_from" in state
        if number == len(cars) or number % 10 == 0:
            print(f"[{task} SOURCE TABLE] {number}/{len(cars)} vehicles", flush=True)
    if reused:
        print(f"[A SOURCE TABLE] Reused verified source shards for {reused} vehicles", flush=True)
    return shards


def fit_tabular(ctx, source, task, methods, folder, args, token, previous_a=None):
    import joblib
    from threadpoolctl import threadpool_limits

    if not methods:
        return {}, []
    shards = source_shards(ctx, source, task, folder / "source", args, token, previous_a)
    required_fields = set().union(*(d.task_fields(car, task, ctx.qualified)
                                    for car in ctx.roles if ctx.roles[car] == "validation"))
    require(required_fields <= set(shards), f"{task}: no source fit for {sorted(required_fields - set(shards))}")
    trained, records = {method: {} for method in methods}, []
    for field, files in sorted(shards.items()):
        root = folder / field
        root.mkdir(exist_ok=True)
        states = {method: cached_state(root, method + ".json", token) for method in methods}
        pending = [method for method, state in states.items() if state is None]
        fit_data = {}
        if pending:
            parts = []
            for path in files:
                with np.load(path, allow_pickle=False) as archive:
                    parts.append(tuple(archive[field + suffix] for suffix in ("_x", "_y", "_sizes")))
            if "svr" in pending:
                fit_data["svr"] = models.make_fit_data(parts, args.seed, args.svr_max_rows)
            if any(method != "svr" for method in pending):
                fit_data["full"] = models.make_fit_data(parts, args.seed)
            del parts
        for method in methods:
            model_path = root / (method + ".joblib")
            state = states[method]
            if state is None:
                data = fit_data["svr" if method == "svr" else "full"]
                print(f"[{task} FIT] {method}/{field}, {len(data.y):,} rows", flush=True)
                start = time.perf_counter()
                with threadpool_limits(limits=args.threads):
                    estimator, details = models.fit_estimator(method, task, data, args.seed, args.threads)
                seconds = time.perf_counter() - start
                tmp = model_path.with_suffix(".tmp")
                joblib.dump(estimator, tmp)
                os.replace(tmp, model_path)
                record = dict(method=method, task=task, field=field, source_vehicles=data.vehicles,
                              window_groups=len(data.groups), target_rows=len(data.y), input_features=data.x.shape[1],
                              train_seconds=seconds, details=details)
                state = dict(token=token, record=record, files={model_path.name: f.sha256(model_path)})
                f.atomic_json(root / (method + ".json"), state)
            else:
                require(set(state["files"]) == {model_path.name}, "Estimator checkpoint path changed")
                estimator = joblib.load(model_path)
            record = state["record"]
            require((record["method"], record["task"], record["field"]) == (method, task, field),
                    "Estimator checkpoint identity changed")
            trained[method][field] = estimator
            records.append(record)
        if pending:
            del data
    return trained, records


def source_schedule(ctx, source, task, args):
    cars = sorted(source.pools[task])
    require(cars and all(ctx.roles[car] == "source" for car in cars), "Neural fit requires frozen source vehicles")
    microbatches = args.neural_steps * args.neural_accumulation
    require(microbatches >= len(cars), f"{task}: neural fit budget cannot visit all {len(cars)} eligible source vehicles")
    rng = np.random.default_rng(args.seed)
    queues = {car: rng.permutation(source.pools[task][car]).tolist() for car in cars}
    schedule, presented = [], Counter()
    for ordinal in range(microbatches):
        car = cars[ordinal % len(cars)]
        indices = queues[car]
        start = (ordinal // len(cars)) * args.neural_batch_size
        batch = [indices[(start + i) % len(indices)] for i in range(args.neural_batch_size)]
        schedule.append(batch)
        presented.update(batch)
    usage = [dict(vehicle_id=car, available_windows=len(queues[car]),
                  presented_windows=sum(presented[i] for i in queues[car]),
                  unique_presented_windows=sum(i in presented for i in queues[car])) for car in cars]
    counts = sum(source.records[i]["real_targets"][task] * k for i, k in presented.items())
    return schedule, usage, counts


def fit_neural(ctx, source, task, methods, folder, args, token):
    if not methods:
        return {}, []
    schedule, usage, target_count = source_schedule(ctx, source, task, args)
    signature = b.canonical_hash(schedule)
    timesteps = len(source.example(schedule[0][0], task)["inputs"]["elapsed_seconds"])
    folder.mkdir(parents=True, exist_ok=True)
    train.atomic_csv(folder / "source_usage.csv", usage)
    trained, records = {}, []
    for method in methods:
        root = folder / method
        root.mkdir(exist_ok=True)
        torch.manual_seed(args.seed)
        model = models.SequenceModel(method, task, timesteps).to(ctx.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=models.LEARNING_RATE, weight_decay=1e-4)
        state = cached_state(root, "state.json", token)
        completed, train_seconds = 0, 0.
        if state is not None:
            completed = state["step"]
            name = f"step_{completed:06d}.pt"
            require(0 < completed <= args.neural_steps and set(state["files"]) == {name}
                    and state["task"] == task and state["method"] == method and state["schedule_sha256"] == signature,
                    "Neural checkpoint identity or schedule changed")
            saved = torch.load(root / name, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            train_seconds = state["train_seconds"]
        started = time.perf_counter()
        model.train()
        for index in range(completed, args.neural_steps):
            optimizer.zero_grad(set_to_none=True)
            step = index + 1
            optimizer.param_groups[0]["lr"] = train.learning_rate(step, args.neural_steps, models.LEARNING_RATE, .05)
            begin = index * args.neural_accumulation
            for group in schedule[begin:begin + args.neural_accumulation]:
                examples = [source.example(record, task) for record in group]
                inputs, targets = n.collate_examples(examples)
                prediction = model(n.to_device(inputs, ctx.device))
                loss = models.supervised_loss(prediction, n.to_device(targets, ctx.device), task)
                require(bool(torch.isfinite(loss)), "Nonfinite source neural loss")
                (loss / args.neural_accumulation).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 100 == 0 or step == args.neural_steps:
                name = f"step_{step:06d}.pt"
                path = root / name
                p.atomic_torch(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict()})
                state = dict(token=token, task=task, method=method, step=step, schedule_sha256=signature,
                             train_seconds=train_seconds + time.perf_counter() - started,
                             files={name: f.sha256(path)}, last_microbatch_loss=float(loss.detach()))
                f.atomic_json(root / "state.json", state)
                for previous in root.glob("step_*.pt"):
                    if previous != path:
                        previous.unlink()
                print(f"[{task} FIT] {method} {step}/{args.neural_steps}", flush=True)
        trained[method] = model.eval()
        records.append(dict(method=method, task=task, field="task_head", source_vehicles=len(usage),
                            window_groups=sum(row["unique_presented_windows"] for row in usage),
                            window_presentations=len(schedule) * args.neural_batch_size, target_presentations=target_count,
                            updates=args.neural_steps, parameters=sum(parameter.numel() for parameter in model.parameters()),
                            train_seconds=state["train_seconds"], schedule_sha256=signature,
                            details={"objective": "relevance_mse" if task == "C" else "window_field_balanced_mae"}))
    return trained, records
