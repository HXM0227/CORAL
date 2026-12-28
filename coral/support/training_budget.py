"""Training budget."""
import sys
sys.dont_write_bytecode = True

import hashlib
from collections import Counter, defaultdict

import experiment_inputs as io

DRAWS = (20261125, 20261126, 20261127)


def stable(seed, *parts):
    return hashlib.sha256(repr((seed, *parts)).encode("utf-8")).digest()


def assign_windows(windows):
    """Reserve each physical window for one task before drawing vehicles or choosing quotas."""
    usable = [w for w in windows if w["tasks"]]
    usable.sort(key=lambda w: (len(w["tasks"]), stable("reserve", w["window_id"])))
    counts = Counter()
    for w in usable:
        task = min(w["tasks"], key=lambda t: (counts[t], stable("task", w["window_id"], t)))
        w["reserved_task"] = task
        counts[task] += 1
    return {t: counts[t] for t in io.TASKS}


def stratified_order(strata, seed):
    pools = defaultdict(list)
    for car, group in strata.items():
        pools[group].append(car)
    for cars in pools.values():
        cars.sort(key=lambda car: stable(seed, "car", car))
    sizes = {g: len(cars) for g, cars in pools.items()}
    used = Counter()
    order = []
    for i in range(1, len(strata) + 1):
        # Draw the stratum furthest below its proportional representation in this prefix.
        group = max((g for g in pools if used[g] < sizes[g]),
                    key=lambda g: (i * sizes[g] - used[g] * len(strata), stable(seed, "stratum", g)))
        order.append(pools[group][used[group]])
        used[group] += 1
    return order


def quota_bounds(counts):
    """Largest quota permitting equal counts per contributing car, up to one remainder."""
    positive = [value for value in counts if value > 0]
    if not positive:
        return 0, 0
    floor = min(positive)
    return len(positive), len(positive) * floor + sum(n > floor for n in positive)


def balanced_quota(capacity, budget, draw, task):
    cars = [c for c, n in capacity.items() if n > 0]
    lower, upper = quota_bounds(capacity.values())
    io.require(0 < lower <= budget <= upper, "Infeasible balanced budget")
    floor, extra = divmod(budget, len(cars))

    candidates = sorted((c for c in cars if capacity[c] > floor), key=lambda c: stable(draw, task, c))
    bonus = set(candidates[:extra])
    result = {c: floor + int(c in bonus) for c in cars}
    io.require(sum(result.values()) == budget and all(0 < n <= capacity[c] for c, n in result.items()),
               "Per-car quota mismatch")
    return result


def design(profiles, sizes=(10, 50, 100, 200), endpoints=(10, 100)):
    strata = {c: p["stratum"] for c, p in profiles.items()}
    total = len(profiles)
    orders = {draw: stratified_order(strata, draw) for draw in DRAWS}
    ks = sorted(set((*sizes, total)))
    sets, bounds, reasons = {}, {}, {}
    for k in ks:
        if k > total:
            reasons[k] = "K_exceeds_source_pool"
            continue
        draws = DRAWS[:1] if k == total else DRAWS
        sets[k] = {draw: order[:k] for draw, order in orders.items() if draw in draws}
        if len({frozenset(group) for group in sets[k].values()}) != len(draws):
            reasons[k] = "fewer_than_three_distinct_draws"
            continue
        bounds[k] = {}
        for task in io.TASKS:
            ranges = [quota_bounds(profiles[c]["reserved"][task] for c in group) for group in sets[k].values()]
            bounds[k][task] = (max(lo for lo, _ in ranges), min(hi for _, hi in ranges))
            if any(lo == 0 for lo, _ in ranges):
                reasons[k] = "no_contributing_vehicle_in_a_task_draw"
            elif bounds[k][task][0] > bounds[k][task][1]:
                reasons[k] = "no_common_balanced_quota_across_draws"
    def intersection(grid):
        return {t: (max(bounds[k][t][0] for k in grid), min(bounds[k][t][1] for k in grid)) for t in io.TASKS}
    def feasible(grid):
        return all(0 < lo <= hi for lo, hi in intersection(grid).values())
    included = []
    if all(k in bounds and k not in reasons and len(sets[k]) == len(DRAWS) for k in endpoints) and feasible(endpoints):
        included = list(endpoints)
        for k in [k for k in ks if k not in endpoints]:
            if k in bounds and k not in reasons:
                if feasible([*included, k]):
                    included.append(k)
                else:
                    reasons[k] = "conflicts_with_primary_common_budget"
    for k in ks:
        if k not in included and k not in reasons:
            reasons[k] = "primary_endpoints_not_jointly_feasible"
    budgets = {t: hi for t, (_, hi) in intersection(included).items()} if included else {}
    return orders, sets, bounds, included, reasons, budgets


def publish(out, profiles, load_vehicle, seconds_per_step=None, timing_source=None):
    orders, sets, bounds, included, reasons, budgets = design(profiles)
    members, capacity_rows = [], []
    jobs = defaultdict(list)
    series, resources = [], {}
    for k, draws in sets.items():
        for draw, cars in draws.items():
            for rank, car in enumerate(cars, 1):
                members.append(dict(k=k, draw=draw, vehicle_id=car, prefix_rank=rank, stratum=profiles[car]["stratum"]))
            for task in io.TASKS:
                caps = {c: profiles[c]["reserved"][task] for c in cars}
                lo, hi = quota_bounds(caps.values())
                capacity_rows.append(dict(k=k, draw=draw, task=task, task_capable_cars=sum(profiles[c]["label_windows"][task] > 0 for c in cars),
                    contributing_cars=lo, reserved_windows=sum(caps.values()), min_balanced_W=lo, max_balanced_W=hi,
                    locked_W=budgets.get(task) if k in included else None, status=reasons.get(k, "locked")))
                if k in included:
                    resources[k, draw, task] = Counter()
                    for car, n in balanced_quota(caps, budgets[task], draw, task).items():
                        jobs[car].append((k, draw, task, n))
    for k, reason in reasons.items():
        if k not in sets:
            capacity_rows.extend(dict(k=k, draw=None, task=t, status=reason) for t in io.TASKS)
    io.write_rows(out / "source_permutations.csv", (dict(draw=d, rank=i, vehicle_id=c, stratum=profiles[c]["stratum"])
                  for d, order in orders.items() for i, c in enumerate(order, 1)), ("draw", "rank", "vehicle_id", "stratum"))
    io.write_rows(out / "source_sets.csv", members, ("k", "draw", "vehicle_id", "prefix_rank", "stratum"))
    io.write_rows(out / "quota_feasibility.csv", capacity_rows, ("k", "draw", "task", "task_capable_cars", "contributing_cars",
                  "reserved_windows", "min_balanced_W", "max_balanced_W", "locked_W", "status"))

    def selections():
        for car in sorted(jobs):
            pool = defaultdict(list)
            for w in load_vehicle(car)["windows"]:
                if "reserved_task" in w:
                    pool[w["reserved_task"]].append(w)
            for k, draw, t, n in jobs[car]:
                ordered = sorted(pool[t], key=lambda w: stable(draw, t, w["window_id"]))
                io.require(n <= len(ordered), "Locked source windows unavailable")
                totals = resources[k, draw, t]
                totals["cars"] += 1
                for w in ordered[:n]:
                    info = w["tasks"][t]
                    totals.update(windows=1, tokens=info["tokens"], elements=info["labels"],
                                  raw_rows=w["raw_rows"], input_observed_seconds=w["input_observed_seconds"])
                    yield dict(k=k, draw=draw, task=t, vehicle_id=car, window_id=w["window_id"], episode_id=w["episode_id"],
                               span_start_ns=w["span_start_ns"], span_end_ns=w["span_end_ns"], time_block=w["time_block"],
                               structure=w["structure"], mode=w["mode"], tokens=info["tokens"], label_elements=info["labels"],
                               raw_rows=w["raw_rows"], input_observed_seconds=w["input_observed_seconds"], row_sha256=w["row_sha256"])

    io.write_rows(out / "source_windows.csv", selections(), ("k", "draw", "task", "vehicle_id", "window_id", "episode_id",
                  "span_start_ns", "span_end_ns", "time_block", "structure", "mode", "tokens", "label_elements",
                  "raw_rows", "input_observed_seconds", "row_sha256"))
    for (k, draw, task), values in sorted(resources.items()):
        base = resources[10, draw, task]
        io.require(values["windows"] == budgets[task], "Selected windows differ from locked W")
        token_delta = values["tokens"] / base["tokens"] - 1 if base["tokens"] else None
        label_delta = values["elements"] / base["elements"] - 1
        series.append(dict(k=k, draw=draw, task=task, **values, tokens_relative_to_K10=token_delta,
                           elements_relative_to_K10=label_delta, within_5_percent=token_delta is not None and
                           abs(token_delta) <= .05 + 1e-12 and abs(label_delta) <= .05 + 1e-12))
    io.write_rows(out / "matched_resources.csv", series, ("k", "draw", "task", "cars", "windows", "tokens", "elements",
                  "raw_rows", "input_observed_seconds", "tokens_relative_to_K10", "elements_relative_to_K10", "within_5_percent"))
    arms = sum(len(sets[k]) for k in included)
    result = dict(common_unique_windows_per_task=budgets, included_K=sorted(included), omitted_K={str(k): v for k,v in reasons.items()},
                  primary_endpoints=[10, 100], primary_draw_pairs=3 if included else 0, full_pool_K=len(profiles),
                  distinct_ABC_windows_per_arm=sum(budgets.values()), cross_task_reused_windows_per_arm=0,
                  planned_training_runs=arms, planned_steps_per_run=16000, measured_ABC_step_seconds=seconds_per_step,
                  timing_source=timing_source, estimated_training_gpu_hours=arms * 16000 * seconds_per_step / 3600 if seconds_per_step else None)
    io.f.atomic_json(out / "budget_plan.json", result)
    return result
