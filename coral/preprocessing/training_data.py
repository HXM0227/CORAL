#!/usr/bin/env python3
"""Training data."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import shutil
from collections import OrderedDict, defaultdict, Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import preprocess as f
import statistical_baselines as b
import neural_pipeline as n

VERSION = "CORAL-SUPERVISED-data"
TASK_PHASE = {"A": "point30_remove", "B": "B", "C": "C"}


def load_qualifications(path, roles):
    qualified, registered, seen = defaultdict(lambda: defaultdict(set)), defaultdict(dict), set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            vehicle = row["vehicle_id"]
            if roles.get(vehicle) != row["role"]: raise ValueError("eligibility table role mismatch")
            key = (vehicle, row["task"], row["track"], row["field"])
            if key in seen: raise ValueError("duplicate task field in eligibility table")
            seen.add(key)
            ok = int(row["label_windows"]) >= b.MIN_WINDOWS and int(row["label_time_blocks"]) >= b.MIN_BLOCKS
            if f.truth(row["label_qualified"]) != ok: raise ValueError("eligibility flags and coverage differ")
            registered[vehicle][(row["task"], row["track"], row["field"])] = ok
            if ok: qualified[vehicle][(row["task"], row["track"])].add(row["field"])
    if set(registered) != set(roles): raise ValueError("missing registered vehicle in eligibility table")
    return dict(qualified), dict(registered)


def task_fields(vehicle, task, qualified):
    track = "point30_remove" if task == "A" else "H300"
    return qualified.get(vehicle, {}).get((task, track), set())


def candidate(row, task):
    if task == "A": return f.truth(row["A_cell"]) or f.truth(row["A_system"])
    if task == "B": return f.truth(row["B_cell"]) or bool(row["B_scalar_fields"] or row.get("B_motor_fields", ""))
    return f.truth(row["C_candidate"])


def window_rows(connection, vehicle):
    for row, episode in connection.execute("SELECT w.row_json,e.row_json FROM windows w JOIN episodes e ON w.episode=e.episode_id WHERE w.vehicle=? ORDER BY w.episode,w.span_start", (vehicle,)):
        yield json.loads(row), json.loads(episode)


def bytes_used(value):
    if isinstance(value, np.ndarray): return value.nbytes
    if isinstance(value, torch.Tensor): return value.numel()*value.element_size()
    if isinstance(value, dict): return sum(bytes_used(v) for v in value.values())
    if isinstance(value, (list, tuple)): return sum(bytes_used(v) for v in value)
    return 0


class ByteLRU:
    def __init__(self, limit): self.limit, self.used, self.values = limit, 0, OrderedDict()

    def get(self, key):
        if key not in self.values: return None
        value, size = self.values.pop(key); self.values[key] = (value, size)
        return value

    def put(self, key, value):
        size = bytes_used(value)
        if size > self.limit: return value
        if key in self.values: self.used -= self.values.pop(key)[1]
        while self.used+size > self.limit and self.values:
            _, (_, previous) = self.values.popitem(last=False); self.used -= previous
        self.values[key] = (value, size); self.used += size
        return value


class Archives:
    def __init__(self, data, limit):
        self.data, self.cache, self.verified = data, ByteLRU(limit), {}

    def verify(self, episode):
        path = (self.data / episode["file"]).resolve()
        if self.data not in path.parents: raise ValueError("structural archive path outside root")
        expected = episode["sha256"]
        if path not in self.verified:
            if f.sha256(path) != expected: raise ValueError("structural archive digest changed")
            self.verified[path] = expected
        if self.verified[path] != expected: raise ValueError("conflicting archive versions")
        return path

    def get(self, episode):
        path = self.verify(episode)
        value = self.cache.get(path)
        return value if value is not None else self.cache.put(path, f.open_episode(path))

    def bounded(self, row, episode):
        if row["vehicle_id"] != episode["vehicle_id"]: raise ValueError("episode and window vehicles differ")
        return b.bounded_window_episode(f.slice_episode(self.get(episode), SimpleNamespace(**episode)), row)


def real_count(example):
    return sum(int(example["targets"][key].sum()) for key in ("a_mask", "b_mask", "c_mask"))


def prepare_sources(connection, out, archives, sources, qualified, scaler, settings, args, config_sha):

    root = out / "source_cache"; root.mkdir(exist_ok=True)
    all_records, vehicles = [], []
    for number, vehicle in enumerate(sorted(sources), 1):
        slug = hashlib.sha256(vehicle.encode()).hexdigest()
        final, partial = root / slug, root / (slug+".partial")
        if final.exists():
            state = b.read_json(final / "state.json")
            manifest = b.read_json(final / "manifest.json")
            if state["config_sha256"] != config_sha or state["manifest_sha256"] != f.sha256(final / "manifest.json"):
                raise ValueError("training window selection checkpoint changed")
            for record in manifest["records"]:
                if f.sha256(out / record["cache_file"]) != record["cache_sha256"]: raise ValueError("training window cache changed")
                archives.verify(record["episode"])
        else:
            if partial.exists(): shutil.rmtree(partial)
            partial.mkdir()
            available = {task for task in args.tasks if task_fields(vehicle, task, qualified)}
            counts, rejections, records = Counter(), Counter(), []
            rows = list(window_rows(connection, vehicle)) if available else []
            rows.sort(key=lambda pair: hashlib.sha256(f"{args.seed}:{vehicle}:{pair[0]['window_id']}".encode()).hexdigest())
            for row, episode in rows:
                tasks = [task for task in sorted(available) if counts[task] < args.source_windows_per_vehicle and candidate(row, task)]
                if not tasks: continue
                ep, local = archives.bounded(row, episode)
                ready, targets = [], {}
                for task in tasks:
                    example = n.make_example(ep, local, scaler, settings, TASK_PHASE[task], qualified.get(vehicle, {}))
                    count = real_count(example)
                    if count: ready.append(task); targets[task] = count; counts[task] += 1
                    else: rejections[task+":"+example["audit"]["C_status"] if task == "C" else task+":no_real_target"] += 1
                if ready:
                    name = hashlib.sha256(row["window_id"].encode()).hexdigest()+".npz"
                    np.savez_compressed(partial / name, **ep)
                    records.append({"window": local, "episode": episode, "tasks": ready, "real_targets": targets,
                        "cache_file": f"source_cache/{slug}/{name}", "cache_sha256": f.sha256(partial / name)})
                if all(counts[task] >= args.source_windows_per_vehicle for task in available): break
            if any(counts[task] == 0 for task in available):
                raise ValueError(f"{vehicle}eligible field lacks observed training windows")
            manifest = {"vehicle_id": vehicle, "available_tasks": sorted(available), "selected_windows_by_task": dict(counts),
                        "task_rejections": dict(rejections), "records": records}
            f.dump_json(partial / "manifest.json", manifest)
            f.dump_json(partial / "state.json", {"config_sha256": config_sha, "manifest_sha256": f.sha256(partial / "manifest.json")})
            partial.rename(final)
        if manifest["vehicle_id"] != vehicle: raise ValueError("training checkpoint vehicle mismatch")
        all_records.extend(manifest["records"])
        vehicles.append({key: value for key, value in manifest.items() if key != "records"})
        print(f"Selecting training windows {number}/{len(sources)} {vehicle} {manifest['selected_windows_by_task']}", flush=True)
    manifest = {"config_sha256": config_sha, "source_vehicles": sorted(sources), "selection": "fixed_hash_order_real_targets_only_per_vehicle_per_task_cap",
                "vehicles": vehicles, "records": all_records, "unique_windows": len(all_records)}
    path, state_path = out / "source_manifest.json", out / "source_manifest_state.json"
    if state_path.exists():
        state = b.read_json(state_path)
        if not path.is_file() or state["manifest_sha256"] != f.sha256(path) or b.read_json(path) != manifest:
            raise ValueError("frozen training manifest changed")
    else:
        f.atomic_json(path, manifest)
        f.atomic_json(state_path, {"config_sha256": config_sha, "manifest_sha256": f.sha256(path)})
    return manifest


class SourceData:
    def __init__(self, out, manifest, scaler, settings, qualified, limit):
        self.out, self.records, self.scaler, self.settings, self.qualified = out, manifest["records"], scaler, settings, qualified
        self.examples, self.verified, self.pools = ByteLRU(limit), set(), defaultdict(lambda: defaultdict(list))
        for index, record in enumerate(self.records):
            for task in record["tasks"]: self.pools[task][record["window"]["vehicle_id"]].append(index)

    def example(self, index, task):
        key = (index, task)
        value = self.examples.get(key)
        if value is not None: return value
        record = self.records[index]; path = self.out / record["cache_file"]
        if path not in self.verified:
            if f.sha256(path) != record["cache_sha256"]: raise ValueError("window cache digest mismatch")
            self.verified.add(path)
        ep = f.open_episode(path)
        value = n.make_example(ep, record["window"], self.scaler, self.settings, TASK_PHASE[task], self.qualified.get(record["window"]["vehicle_id"], {}))
        if real_count(value) != record["real_targets"][task]: raise ValueError("cached target count changed")
        return self.examples.put(key, value)

    def sample(self, task, ordinal, batch_size):
        vehicles = sorted(self.pools[task])
        if not vehicles: raise ValueError(f"{task}no eligible training pool")
        vehicle = vehicles[ordinal % len(vehicles)]; choices = self.pools[task][vehicle]
        indices = [choices[((ordinal//len(vehicles))*batch_size+j) % len(choices)] for j in range(batch_size)]
        return [self.example(index, task) for index in indices]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--describe", action="store_true", required=True); parser.parse_args()
    print(json.dumps({"version": VERSION, "training_roles": ["source"], "validation_roles": ["validation"],
        "tasks": TASK_PHASE, "sampling": "vehicle_equal_weight_then_fixed_hash_window_cycle", "paths": "provided_by_SUPERVISED_entry_arguments"}, ensure_ascii=False, indent=2))
