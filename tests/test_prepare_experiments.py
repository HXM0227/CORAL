"""Test prepare experiments."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io as streams
import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import validate_inputs as stream
import prepare_experiments as p
from experiment_inputs import b, f, rt


def sealed(root, prefix, status, config, **data):
    root.mkdir(parents=True, exist_ok=True)
    f.atomic_json(root / (prefix + "_config.json"), config)
    return rt.write_completed(root, prefix, dict(config=config, config_sha256=b.canonical_hash(config),
                              status=status, target_used=False, **data))


def config(data, base, supervised, scaler, validation, pair, parent, old, split):
    return dict(version="CORAL-decay_gating-multiseed-1", encoder_version="decay_gating", variants=["fixed12"],
        seeds=[17,29,43], settings=dict(steps=16000, batch_size=32, seed=17), inference_batch_size=32,
        inventory=dict(all_source_vehicles_selected=True, source_vehicles=split["source"], validation_vehicles=split["validation"]),
        full_development_validation=True, training_roles=["source"], evaluation_roles=["validation"],
        selection="fixed_final", evaluation_scope="shared_statistical", frozen_encoder=old, parent_dir=str(parent), seed17_dir=str(pair),
        data_dir=str(data), baseline_dir=str(base), supervised_dir=str(supervised), scaler_file=str(scaler), input_validation_file=str(validation),
        SUPERVISED_report_sha256=f.sha256(supervised / "run_report.json"), source_manifest_sha256=f.sha256(supervised / "source_manifest.json"),
        scaler_sha256=f.sha256(scaler), input_validation_sha256=f.sha256(validation), index_sha256=f.sha256(base / "index.sqlite"),
        code_sha256={})


def snapshot_metrics(ctx, car, db):
    rows = list(p.d.window_rows(db, car))
    output = []
    for task in p.io.TASKS:
        counters = defaultdict(b.new_counter)
        fields = p.d.task_fields(car, task, ctx.qualified)
        for row, info in rows:
            if not fields or not p.d.candidate(row, task):
                continue
            ep, row = ctx.archives.bounded(row, info)
            ex = p.n.make_example(ep, row, ctx.scaler, ctx.settings, p.d.TASK_PHASE[task], ctx.qualified[car])
            base = p.metrics.statistical_predictions(ep, row, ctx.scaler, task, ex)
            out = np.zeros_like(ex["targets"][task.lower()].numpy())
            if task != "C":
                p.metrics.add_regression(counters, ex, out, base, fields, ctx.scaler, int(row["time_block"]))
            else:
                rank = f.ranking_target(ep, int(row["input_end_ns"]), 300, ctx.scaler["fields"]["cell"]["resolution"],
                                        ctx.settings["future_tolerance_seconds"], ctx.settings["min_future_fraction"], ctx.settings["min_cell_fraction"])
                p.metrics.add_ranking(counters, ex, out, base, rank, int(row["time_block"]))
        _, scores = p.metrics.finalize(counters, car, task, ctx.registered, ctx.scaler)
        output.extend(dict(r, arm="fixed_width") for r in scores if r["method"] == "neural" and r["scope"] == "shared_statistical")
    return output


class DevelopmentInventory(unittest.TestCase):
    def test_cpu_entry_points_original_masks_roles_and_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(streams.StringIO()):
            root = Path(temp).resolve()
            raw = root / "raw"
            raw.mkdir()
            cars = ["1 (1)", "1 (2)", "1 (3)"]
            split = dict(scope="development", source=cars[:1], validation=cars[1:2], target=cars[2:])
            f.atomic_json(root / "split.json", split)
            clock = pd.date_range("2023-11-01", periods=4501, freq="10s")
            records = []
            for i, t in enumerate(clock):
                records.append({"timestamp": str(t), "total_voltage": None if i % 7 == 1 else 320 + i * .01,
                    "total_current": i % 5, "SOC": 60 - (i % 500) * .01, "vehicle_speed": i % 23, "vehicle_status": 1, "charging_status": 3,
                    "operating_mode": 1, "motor_speed": 10 + i % 400, "motor_torque": 2 + (i % 50) * .01,
                    "maximum_temperature": None if i % 7 == 2 else 30, "minimum_temperature": 29,
                    "cell_volt_string": ",".join(str(3.2 + c * .01 + (i % 60) * .001) for c in range(4)),
                    "temp_string": "29,30", "highest_alarm_level": 2})
            frame = pd.DataFrame(records)
            for i, car in enumerate(cars):
                frame.assign(SOC=frame["SOC"] + i).to_csv(raw / (car + ".csv"), encoding="utf-8-sig", index=False)
            data, base, supervised, pair, multi = (root / s for s in ("prepared", "baseline", "supervised", "pair", "multiseed"))
            scaler = root / "scaler/source_scaler.json"
            valid = root / "validation/input_validation.json"
            f.prepare(f.parser().parse_args(["prepare", "--input-dir", str(raw), "--output-dir", str(data), "--input-format", "csv"]))
            f.fit(f.parser().parse_args(["fit", "--data-dir", str(data), "--split-file", str(root / "split.json"), "--output-dir", str(scaler.parent)]))
            stream.validate(data, scaler, valid.parent)
            b.run_baselines(data, scaler, valid, base, True)
            run, scale, roles, _, _, _ = p.probe.validate_baseline(data, base, scaler, valid)
            q, reg = p.d.load_qualifications(base / "task_qualification.csv", roles)
            ctx = SimpleNamespace(settings=run["settings"], scaler=scale, registered=reg, qualified=q, archives=p.d.Archives(data, 2**27))
            with closing(sqlite3.connect((base / "index.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
                benchmark = snapshot_metrics(ctx, cars[1], db)
            pair.mkdir()
            rt.train.atomic_csv(pair / "scored_fields.csv", benchmark)
            sealed(pair, "fixed_width_pair", "complete_full_source_fixed_width_pair", {})
            supervised.mkdir()
            h = {k:f.sha256(file) for k,file in dict(qualification_sha256=base/"task_qualification.csv",
                 QUALIFICATION_report_sha256=base/"baseline_run_report.json", scaler_sha256=scaler, input_validation_sha256=valid,
                 index_sha256=base/"index.sqlite").items()}
            f.atomic_json(supervised / "run_report.json", dict(config=h))
            f.atomic_json(supervised / "source_manifest.json", {"fixture": True})
            c = config(data, base, supervised, scaler, valid, pair, root/"parent", dict(directory=str(root/"frozen_encoder")), split)
            c["seed17_report_sha256"] = f.sha256(pair / "fixed_width_pair_run_report.json")
            sealed(multi, "decay_gating_seeds", "complete_decay_gating_abc_seeds", c, seed17_reused=True, exports=dict.fromkeys(("17","29","43"), {}))
            for stage, car in (("calibration", cars[1]), ("budget", cars[0])):
                dest = root / stage
                args = SimpleNamespace(stage=stage, multiseed_dir=multi, output_dir=dest, resume=True, pilot_vehicles=0)
                bounded = p.d.Archives.bounded
                def permitted(archives, row, info):
                    self.assertEqual(row["vehicle_id"], car)
                    return bounded(archives, row, info)
                original_checkpoint = p.checkpoint
                def interrupt_after_commit(*items):
                    original_checkpoint(*items)
                    raise KeyboardInterrupt("test an interrupted run after the first commit")
                with patch.object(p.d.Archives, "bounded", permitted), patch.object(p, "checkpoint", side_effect=interrupt_after_commit):
                    with self.assertRaises(KeyboardInterrupt):
                        p.run(args)
                self.assertFalse((dest/"completion_state.json").exists())
                with patch.object(p, "scan_car", side_effect=AssertionError("Unexpected recomputation")):
                    p.run(args)
                    p.run(args)
                result = b.read_json(dest / (stage + "_run_report.json"))
                self.assertFalse(result["target_used"])
                profile, = list(p.io.csv_rows(dest / "vehicle_inventory.csv"))
                self.assertEqual(profile["vehicle_id"], car)
                self.assertTrue(all(v > 50 for v in json.loads(profile["label_windows"]).values()))
                if stage == "calibration":
                    summaries = list(p.io.csv_rows(dest / "support_query_coverage.csv"))
                    self.assertEqual(len(summaries), 21)
                    for row in summaries:
                        if row["arm"] == "F50" and row["cohort"] == "primary_F50":
                            self.assertGreater(int(row["first_query_span_ns"]), int(row["support_cutoff_ns"]))
                    self.assertEqual(sum(int(r["score_qualified_cars"]) for r in result["summary"]["cohorts"]
                                         if r["cohort"] == "arrival"), 3)
                else:
                    self.assertEqual(result["summary"]["primary_draw_pairs"], 0)
                shard, _ = p.car_files(dest / "vehicles", car)
                with shard.open("ab") as stream_out:
                    stream_out.write(b"edited")
                with self.assertRaises(ValueError):
                    p.run(args)


class ProtocolTests(unittest.TestCase):
    def test_row_and_sheet_collision_include_earlier_carries(self):
        events, physical = set(), set()
        row = {"span_start_ns": 1, "span_end_ns": 12}
        ep = dict(raw_time_ns=np.array([1, 3]), raw_row=np.array([10, 11]), source_sheet_names=np.array(["sheet"]),
                  raw_cell_source_row=np.array([12,14]), raw_cell_source_sheet=np.array([0,0]))
        p.audit_rows(ep, row, events, physical)
        with self.assertRaisesRegex(ValueError, "event row"):
            p.audit_rows(ep, row, events, physical)
        with self.assertRaisesRegex(ValueError, "worksheet/row"):
            p.audit_rows(dict(ep, raw_row=np.array([20,21])), row, events, physical)

    def test_common_curve_primary_and_persistent_cell_change(self):
        windows = []
        for i in range(160):
            value = {"fields":{"low_voltage_ranking":5}, "common":{"low_voltage_ranking":5}, "prior_ready":True}
            windows.append(dict(window_id=str(i), episode_id=str(i), time_block=i//4, span_start_ns=10*i,
                input_start_ns=10*i, input_end_ns=10*i+2, span_end_ns=10*i+5, structure={}, cell_epoch=int(i>=120),
                row_sha256="", physical_rows=1, tasks={"C":value}, rejected={}))
        rows, coverage = p.calibration_vehicle("v", dict(windows=windows, first_operating_data_ns=0), "C", {"low_voltage_ranking"})
        self.assertEqual(sum(r["query_after_50"] for r in rows), 110)
        self.assertEqual(sum(r["query_after_100"] for r in rows), 60)
        self.assertEqual([r["support_ordinal"] for r in rows[:100]], list(range(1,101)))
        curve = [r for r in coverage if r["cohort"]=="common_curve"]
        self.assertEqual({r["first_query_span_ns"] for r in curve}, {1000})
        self.assertEqual(curve[-1]["full_z0_scored_windows"], 40)
        self.assertEqual(curve[-1]["calibration_ready_scored_windows"], 20)
        small = p.calibration_vehicle("v", dict(windows=windows[:96], first_operating_data_ns=0), "C", {"low_voltage_ranking"})[1]
        self.assertTrue(next(r for r in small if r["cohort"]=="primary_F50" and r["arm"]=="F50")["score_qualified"])
        self.assertEqual(small[-1]["status"], "insufficient_support")
        windows[49]["span_end_ns"] = windows[50]["span_start_ns"]
        with self.assertRaises(ValueError):
            p.calibration_vehicle("v", dict(windows=windows, first_operating_data_ns=0), "C", {"low_voltage_ranking"})

    def test_equal_budget_distinct_nested_draws_and_full_pool_once(self):
        profiles, records = {}, {}
        for i in range(210):
            car = str(i)
            windows = [dict(window_id=f"{i}.{j}", episode_id=car, span_start_ns=j*20,span_end_ns=j*20+10, time_block=j//5,
                tasks={t:dict(labels=1+j%4,tokens=1+i%3) for t in p.io.TASKS}, row_sha256="x",
                structure={}, mode="[]", raw_rows=2,input_observed_seconds=5.) for j in range(76)]
            profiles[car] = dict(stratum=str(i%3), reserved=p.budget.assign_windows(windows), label_windows=dict.fromkeys(p.io.TASKS,len(windows)))
            records[car] = dict(windows=windows)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = p.budget.publish(out, profiles, records.__getitem__, 2.0, "timing fixture")
            self.assertEqual(result["included_K"], [10,50,100,200,210])
            self.assertEqual(result["planned_training_runs"], 13)
            selected = defaultdict(set)
            tasks = Counter()
            for r in p.io.csv_rows(out / "source_windows.csv"):
                group = int(r["k"]), int(r["draw"])
                self.assertNotIn(r["window_id"], selected[group])
                selected[group].add(r["window_id"])
                tasks[group[0],group[1],r["task"]] += 1
            for counts in selected.values():
                self.assertEqual(len(counts), sum(result["common_unique_windows_per_task"].values()))
            for (_, _, task), count in tasks.items():
                self.assertEqual(count, result["common_unique_windows_per_task"][task])
            orders, sets, *_ = p.budget.design(profiles)
            self.assertEqual(orders, p.budget.design(dict(reversed(profiles.items())))[0])
            self.assertEqual(len({frozenset(x) for x in sets[10].values()}), 3)
            for draw in p.budget.DRAWS:
                self.assertEqual(sets[10][draw], sets[100][draw][:10])
        self.assertEqual(p.budget.quota_bounds([0,2,4,4]), (3,8))
        self.assertEqual(p.budget.balanced_quota(dict(a=2,b=4,c=4),8,17,"A"), dict(a=2,b=3,c=3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
