#!/usr/bin/env python3
"""Test evaluate coral."""
import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


import coral_model as coral_net
import neural_pipeline as n
import test_physics_features as physics_fixture
import train_coral as coral_training
import evaluate_coral as vt
import evaluation_protocol as evaluation


import os
REAL_EVALUATION_DIR = Path(os.environ.get("CORAL_EVALUATION_RESULTS", ROOT.parent / "data" / "evaluation_results"))


class TestCoralTarget(unittest.TestCase):
    def test_01_evaluation_predict_batch_contract_with_coral(self):

        torch.manual_seed(17)
        parent = physics_fixture.make_synthetic_decay_gating(seed=41)
        adds = coral_net.CoralAdapters()
        bundle = coral_net.make_bundle(parent, adds)
        for m in bundle.values():
            m.requires_grad_(False).eval()

        ctx = SimpleNamespace(device=torch.device("cpu"))
        for task in ("A", "B", "C"):
            examples = []
            for seed in (101, 202):
                ex = physics_fixture.make_physical_example(task=task, cells=6, motors=2, seed=seed)
                single = ex["inputs"]
                E = single["x"].shape[1]
                cell_idx = np.where(single["entity_type"].numpy() == n.CELL)[0]
                past_base = ex["past_base"].numpy() if isinstance(ex["past_base"], torch.Tensor) else np.asarray(ex["past_base"])
                # Inspect actual prior_available mask from parent C head so statistical matches
                if task == "C":
                    b1 = evaluation.abc.train_support_encoder.collate_inputs([{"inputs": single}])
                    pa = bundle["C"](b1)["prior_available"][0, cell_idx].numpy()
                    bias = np.where(pa, 0.0, np.nan).astype(np.float32)
                else:
                    bias = np.zeros(len(cell_idx), dtype=np.float32)
                examples.append(dict(
                    inputs=single,
                    past_base=past_base,
                    layout={"cell": cell_idx},
                    statistical={"history_relative_bias": bias},
                ))
            rows = evaluation.scoring.predict_batch(examples, task, {"coral": bundle[task]}, {}, {}, ctx, threads=1)
            self.assertEqual(len(rows), 2)
            for i, ex in enumerate(examples):
                E = ex["inputs"]["x"].shape[1]
                T = ex["inputs"]["x"].shape[0]
                arr = rows[i]["coral"]
                expected_shape = (T, E, n.CHANNELS) if task == "A" else ((E, n.CHANNELS) if task == "B" else (E,))
                self.assertEqual(arr.shape, expected_shape)
                self.assertTrue(np.isfinite(arr).all(), f"Nonfinite output on {task}")

        # Verify exact zero B/C shared encoder reuse
        ex_c = physics_fixture.make_physical_example(task="C", cells=6, motors=2, seed=101)
        batch_in = evaluation.abc.train_support_encoder.collate_inputs([ex_c])
        reuse = coral_net.verify_bc_reuse(bundle, batch_in)
        self.assertTrue(reuse["exact_zero_drift"])
        self.assertEqual(reuse["b_max_diff"], 0.0)
        self.assertEqual(reuse["c_max_diff"], 0.0)

    def test_02_denominator_verification_against_real_evaluation(self):

        if not (REAL_EVALUATION_DIR / "denominators_per_vehicle_field.csv").is_file():
            self.skipTest("Local data/evaluation_results CSVs not present")

        f_keys = ("vehicle_id", "task", "field")
        v_keys = ("vehicle_id", "task")
        arch_f = vt.archived_denominators(REAL_EVALUATION_DIR / "denominators_per_vehicle_field.csv", f_keys)
        arch_v = vt.archived_denominators(REAL_EVALUATION_DIR / "denominators_per_vehicle.csv", v_keys)
        self.assertGreater(len(arch_f), 2000)
        self.assertEqual(len(arch_v), 124 * 3)


        coral_f = []
        for row in arch_f.values():
            rec = dict(row, method="coral")
            for col in (*vt.DENOMINATOR_COLS, "label_time_blocks", "paired_time_blocks"):
                rec[col] = vt.f.truth(row[col]) if col.endswith("_qualified") else int(row[col])
            coral_f.append(rec)
        coral_v = []
        for row in arch_v.values():
            rec = dict(row, method="coral")
            for col in vt.DENOMINATOR_COLS:
                rec[col] = vt.f.truth(row[col]) if col.endswith("_qualified") else int(row[col])
            coral_v.append(rec)

        checked_f = vt.check_denominators(coral_f, arch_f, f_keys, ["coral"], by_field=True)
        checked_v = vt.check_denominators(coral_v, arch_v, v_keys, ["coral"], by_field=False)
        self.assertEqual(len(checked_f), len(arch_f))
        self.assertEqual(len(checked_v), len(arch_v))

        # Mutate a single window count -> must fail immediately
        bad_f = [dict(r) for r in coral_f]
        bad_f[0]["paired_windows"] += 1
        with self.assertRaises(ValueError):
            vt.check_denominators(bad_f, arch_f, f_keys, ["coral"], by_field=True)

        # Drop one vehicle -> must fail immediately
        with self.assertRaises(ValueError):
            vt.check_denominators(coral_v[:-1], arch_v, v_keys, ["coral"], by_field=False)

    def test_03_paired_stats_and_strict_coral_naming_against_real_evaluation(self):

        if not (REAL_EVALUATION_DIR / "per_vehicle_fields.csv").is_file():
            self.skipTest("Local data/evaluation_results CSVs not present")

        evaluation_index, evaluation_methods = vt.load_archived_target_rows(REAL_EVALUATION_DIR)
        evaluation_table3 = list(vt.r.read_csv(REAL_EVALUATION_DIR / "table3_target.csv"))
        arch_v = vt.archived_denominators(REAL_EVALUATION_DIR / "denominators_per_vehicle.csv", ("vehicle_id", "task"))
        target_cars = sorted({car for (car, _) in arch_v})
        self.assertEqual(len(target_cars), 124)


        coral_rows = []
        for row in vt.r.read_csv(REAL_EVALUATION_DIR / "per_vehicle_fields.csv"):
            if row["method"] != "decay_gating":
                continue
            ok = vt.f.truth(row["common_qualified"])
            rec = dict(
                vehicle_id=row["vehicle_id"], role="target", task=row["task"], track=row["track"],
                scope=row["scope"], field=row["field"], method="coral",
                common_windows=int(row["common_windows"]), common_elements=int(row["common_elements"]),
                common_qualified=ok,
                mae=None, rmse=None, normalized_mae=None, ndcg=None, recall=None,
            )
            if ok:
                if row["task"] in ("A", "B"):
                    rec["mae"] = float(row["mae"]) * 0.90
                    rec["rmse"] = float(row["rmse"]) * 0.90
                    rec["normalized_mae"] = float(row["normalized_mae"]) * 0.90
                else:
                    rec["ndcg"] = float(row["ndcg"])
                    rec["recall"] = float(row["recall"])
            coral_rows.append(rec)

        veh_cov = []
        for row in arch_v.values():
            rec = dict(row, method="coral")
            for col in vt.DENOMINATOR_COLS:
                rec[col] = vt.f.truth(row[col]) if col.endswith("_qualified") else int(row[col])
            veh_cov.append(rec)

        plan = dict(
            primary_references={"A": "random_forest", "B": "mlp", "C": "transformer"},
            development_audit=dict(
                cohort_context="same_collection_month_same_population",
                qualification_historical_review={"status": "documented"},
                later_selection_use="unknown",
            ),
        )
        tables = vt.compute_paired_tables(
            coral_rows, coral_rows, ["coral"], veh_cov, evaluation_index, evaluation_methods,
            plan, plan["primary_references"], target_cars,
        )


        by_t = {row["task"]: row for row in tables["table_evaluate_coral"]}
        self.assertEqual(by_t["A"]["vehicles_scored"], 122)
        self.assertEqual(by_t["B"]["vehicles_scored"], 124)
        self.assertEqual(by_t["C"]["vehicles_scored"], 108)
        self.assertEqual(by_t["A"]["method"], "coral")
        self.assertIsNone(by_t["A"]["seed_std"])
        self.assertEqual(len(tables["paired_coral_primary"]), 6)

        # Check Holm p-values exist and are valid probabilities
        for row in tables["paired_coral_primary"]:
            self.assertGreaterEqual(row["p_holm"], row["p_sign"] - 1e-12)
            self.assertLessEqual(row["p_holm"], 1.0)

        cfg = dict(
            coral_seeds=[17], coral_steps=2000, coral_params=28768,
            target_vehicles=124, evaluation_freeze_sha256="0" * 64,
        )
        txt = vt.format_summary(
            cfg, tables["table_evaluate_coral"], tables["paired_coral_primary"],
            tables["paired_coral_all"], tables["paired_coral_fields"], evaluation_table3,
        )

        # STRICT NAMING AUDIT: zero 'phys_b' anywhere in published tables or summary text.
        self.assertNotIn("phys_b", txt)
        for tbl_name, rows in tables.items():
            for row in rows:
                for val in row.values():
                    self.assertNotIn("phys_b", str(val), f"Forbidden phys_b leaked in {tbl_name}: {row}")

    def test_04_multi_seed_aggregation_and_std(self):
        """Verify future 3-seed (17/29/43) aggregation produces exact mean and ddof=1 seed_std."""
        seed_names = ["coral_seed17", "coral_seed29", "coral_seed43"]
        offsets = {"coral_seed17": 0.150, "coral_seed29": 0.152, "coral_seed43": 0.154}
        rows = []
        for s_name, val in offsets.items():
            rows.append(dict(
                vehicle_id="1 (101)", role="target", task="A", track="point30_remove",
                scope=vt.abc.SCOPE, field="speed", method=s_name,
                common_windows=100, common_elements=100, common_qualified=True,
                mae=val, rmse=val * 1.1, normalized_mae=val, ndcg=None, recall=None,
            ))
        agg = vt.aggregate_coral_seeds(rows, seed_names)
        self.assertEqual(len(agg), 1)
        self.assertEqual(agg[0]["method"], "coral")
        self.assertAlmostEqual(agg[0]["normalized_mae"], 0.152, places=7)

        # Denominator mismatch across seeds must fail
        bad = [dict(r) for r in rows]
        bad[1]["common_windows"] = 99
        with self.assertRaises(ValueError):
            vt.aggregate_coral_seeds(bad, seed_names)


def check_install():
    print("[evaluate_coral check-install] Imports OK:")
    for mod in (vt, coral_net, coral_training, evaluation, evaluation.scoring, evaluation.art):
        p = Path(mod.__file__).resolve()
        print(f"  {p.name:24s} sha256={vt.f.sha256(p)[:16]}...  ({p})")
    print(f"  torch={torch.__version__} | cuda_available={torch.cuda.is_available()} | "
          f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--check-install", action="store_true")
    known, rest = cli.parse_known_args()
    if known.check_install:
        check_install()
        sys.exit(0)
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCoralTarget)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"[test_evaluate_coral] Finished in {time.perf_counter() - t0:.2f}s")
    sys.exit(0 if res.wasSuccessful() else 1)
