"""Test freeze encoder results."""
import sys
sys.dont_write_bytecode = True

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import torch

import freeze_encoder_results as stage
from test_prepare_experiments import config, sealed

b, f, train = stage.io.b, stage.io.f, stage.io.rt.train


def tables(validation, method, delta=0.):
    rows = []
    for t in stage.io.TASKS:
        for i, car in enumerate(validation):
            for j, field in enumerate(("speed", "soc") if t != "C" else ("low_voltage_ranking",)):
                score = .31 + i*.04 + j*.01 + delta
                rows.append(dict(vehicle_id=car, task=t, role="validation", track="point30_remove" if t=="A" else "H300",
                    method=method[t], field=field, scope="shared_statistical", original_label_qualified=True,
                    common_qualified=True, candidate_windows=52, label_windows=50, common_windows=45, label_time_blocks=4,
                    common_time_blocks=4, label_elements=120, common_elements=100, mae=score if t!="C" else None,
                    rmse=score if t!="C" else None, normalized_mae=score if t!="C" else None,
                    ndcg=score if t=="C" else None, recall=score*.8 if t=="C" else None))
    return rows


def weights(root, name, state, identity):
    root.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=state, identity=identity), root / name)
    return f.sha256(root / name)


def build(root):
    data, base, supervised, mult, ext, parent, ancestor, pair = (root/s for s in ("data", "base", "supervised", "mult", "ext", "parent", "ancestor", "pair"))
    src, validation = ["s"], ["validation_a","validation_b","validation_c"]
    split = dict(scope="development", source=src, validation=validation, target=["reserved"])
    scaler, validation_file = root/"scaler/source_scaler.json", root/"validation/input_validation.json"
    for folder in (data,base,supervised,ext,ancestor,scaler.parent,validation_file.parent):
        folder.mkdir()
    protocol = data/"protocol_used.json"
    f.atomic_json(protocol, {"synthetic_protocol": True})
    f.write_csv(data/"metadata_used.csv", [dict(vehicle_id=c, pack_group="") for c in src+validation+split["target"]], ["vehicle_id","pack_group"])
    f.atomic_json(scaler, dict(split=split, metadata_sha256=f.sha256(data/"metadata_used.csv"), protocol_sha256=f.sha256(protocol),
                              target_statistics_used=False))
    f.atomic_json(validation_file, {})
    (base/"index.sqlite").write_bytes(b"synthetic index identity")
    (base/"task_qualification.csv").write_text("synthetic", encoding="utf-8")
    f.atomic_json(data/"run_manifest.json", dict(settings=dict(input_dir=str(root/"raw")),window_manifest_sha256="fixture",episode_manifest_sha256="fixture"))
    f.atomic_json(base/"baseline_run_report.json", dict(config=dict(run_manifest_sha256=f.sha256(data/"run_manifest.json"))))
    h = {k:f.sha256(path) for k,path in dict(qualification_sha256=base/"task_qualification.csv", QUALIFICATION_report_sha256=base/"baseline_run_report.json",
            scaler_sha256=scaler,input_validation_sha256=validation_file,index_sha256=base/"index.sqlite").items()}
    f.atomic_json(supervised/"run_report.json",dict(config=h))
    f.atomic_json(supervised/"source_manifest.json",{})
    (ancestor/"shared_encoder.pt").write_bytes(b"archived composite encoder")
    (ancestor/"frozen_heads.pt").write_bytes(b"archived heads")
    f.atomic_json(ancestor/"abc_lineage.json", dict(source_statistics_unchanged=True, same_encoder_object_for_ABC=True))
    frozen_encoder = sealed(ancestor, "shared_refine", stage.v.comparison.FROZEN_ENCODER_STATUS, {})
    old = dict(directory=str(ancestor), report_sha256=f.sha256(ancestor/"shared_refine_run_report.json"),
               encoder_sha256=frozen_encoder["files"]["shared_encoder.pt"], heads_sha256=frozen_encoder["files"]["frozen_heads.pt"])
    enc_state = {"weight": torch.ones(1)}
    head_state = {t+".weight": torch.ones(1) for t in stage.io.TASKS}
    pre = dict(encoder_sha256=weights(parent/"full","shared_encoder.pt",enc_state,{}),
               heads_sha256=weights(parent/"full","task_heads.pt",head_state,{}), same_encoder_object_for_ABC=True)
    sealed(parent, stage.v.PREFIX, stage.v.STATUS, dict(frozen_encoder=old), exports={"full":pre})
    c = config(data,base,supervised,scaler,validation_file,pair,parent,old,split)
    c.update(parent_export=pre, adaptation_seed=17)
    for k in stage.io.control.RUNTIME:
        c.setdefault(k, "synthetic")
    metric_keys = (*stage.PRIMARY, ("C","recall"))
    baseline_rows = tables(validation, stage.BASELINES, delta=.02)
    train.atomic_csv(ext/"per_vehicle_fields.csv",baseline_rows)
    def macro(rows, t, m):
        return mean([r[m] for r in rows if r["task"] == t])
    train.atomic_csv(ext/"comparison_summary.csv",[dict(task=t,metric=m,method=stage.BASELINES[t],baseline=macro(baseline_rows,t,m),
                      vehicles_scored=len(validation)) for t,m in metric_keys])
    ec = {k:c[k] for k in stage.io.control.BINDINGS}
    ec.update(version=stage.v.comparison.VERSION,frozen_encoder=old,scope="shared_statistical", a_query_rule="all_original_positions_in_frozen_mask",
              training_roles=["source"],evaluation_roles=["validation"],baseline_options=dict(seed=17))
    sealed(ext, stage.v.comparison.PREFIX,stage.v.comparison.STATUS,ec,full_development_cohort=True)
    runs, per_seed, exports = {}, [], {}
    for s in stage.io.SEEDS:
        rows = tables(validation, dict.fromkeys(stage.io.TASKS,"neural"), delta=s*.00001)
        runs[s] = rows
        for t,m in metric_keys:
            per_seed.append(dict(seed=s,task=t,metric=m,vehicles=len(validation),value=macro(rows,t,m)))
        if s == 17:
            fold, layer, logs = pair, pair/"fixed_width", pair
            cfg = dict(c,version="CORAL-full-source-fixed_width-pair-b32-1",widths_by_arm={"fixed_width":[12]},encoder_versions={"fixed_width":"fixed_width"},
                       parent_report_sha256=f.sha256(parent/(stage.v.PREFIX+"_run_report.json")))
            ident = dict(variant="fixed_width", encoder_version="fixed_width", parent_encoder_version="fixed_width", parent=pre, config_sha256=b.canonical_hash(cfg))
        else:
            fold = mult/f"seed{s}"
            layer, logs = fold, fold/"fit"
            cfg = dict(c, adaptation_seed=s, settings=dict(c["settings"], seed=s))
            ident = dict(encoder_version="decay_gating",variant="fixed12",parent_encoder_version="fixed_width",parent_export=pre,
                         adaptation_seed=s,config_sha256=b.canonical_hash(cfg))
        enc = weights(layer,"encoder.pt",enc_state,ident)
        heads = weights(layer,"heads.pt",head_state,dict(ident,encoder_sha256=enc))
        export = exports[str(s)] = dict(encoder_sha256=enc,heads_sha256=heads)
        logs.mkdir(parents=True, exist_ok=True)
        stage.io.write_rows(logs/"training_log.csv",(dict(step=i) for i in range(1,16001)),["step"])
        counts = [dict(task=t,vehicle_id="s",distinct_windows=2,source_window_pool=2,
                       presentations_per_arm=512000,presentations_per_variant=512000) for t in stage.io.TASKS]
        train.atomic_csv(logs/"source_coverage.csv",counts)
        if s == 17:
            train.atomic_csv(fold/"scored_fields.csv", [dict(r, arm=arm) for arm in ("fixed_width","adaptive_width") for r in rows])
            comps = [dict(task=t,metric=m,vehicles_scored=len(validation),fixed_width=macro(rows,t,m)) for t,m in metric_keys]
            sealed(fold,"fixed_width_pair","complete_full_source_fixed_width_pair",cfg,updates_per_arm=16000,exports={"fixed_width":export},comparisons=comps)
            c["seed17_report_sha256"] = f.sha256(fold/"fixed_width_pair_run_report.json")
        else:
            train.atomic_csv(fold/"scored_fields.csv",rows)
            sealed(fold,"decay_gating","complete_decay_gating_seed",cfg,**export)
    summary = []
    for t,m in metric_keys:
        values = [macro(runs[s],t,m) for s in stage.io.SEEDS]
        summary.append(dict(task=t,metric=m,vehicles=len(validation),seed17=values[0],seed29=values[1],seed43=values[2],
                            mean=mean(values),seed_sd=stdev(values),new_seeds_mean=mean(values[1:])))
    train.atomic_csv(mult/"per_seed.csv", per_seed)
    train.atomic_csv(mult/"multiseed_summary.csv",summary)
    sealed(mult,"decay_gating_seeds","complete_decay_gating_abc_seeds",c,exports=exports,summary=summary,seed17_reused=True)
    return SimpleNamespace(multiseed_dir=mult, comparison_dir=ext, output_dir=root/"freeze", resume=True)


class FreezeTests(unittest.TestCase):
    def test_archived_seed17_and_both_continuations(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args = build(Path(temp).resolve())
            stage.run(args)
            stage.run(args)
            output = list(stage.io.csv_rows(args.output_dir/"paired_summary.csv"))
            self.assertEqual(len(output), 4)
            self.assertTrue(all(int(r["vehicles"])==3 for r in output))
            self.assertEqual([int(r["wins"]) for r in output if r["task"]=="A"], [3])
            self.assertTrue(all(float(r["mean_benefit"])<0 for r in output if r["task"]=="C"))
            self.assertEqual(sum(r["holm_p"]!="" for r in output),3)
            (args.multiseed_dir/"seed29/heads.pt").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                stage.run(args)

    def test_paired_denominators_and_cluster_unit(self):
        cars = ["c1","c2","c3"]
        def strings(rows):
            return [{k:("" if v is None else str(v)) for k,v in r.items()} for r in rows]
        baseline = strings(tables(cars,stage.BASELINES))
        seeds = {s:strings(tables(cars,dict.fromkeys(stage.io.TASKS,"neural"),.004)) for s in stage.io.SEEDS}
        _, _, _, summary = stage.compare(set(cars), seeds, baseline, {"c1":"pack","c2":"pack"})
        self.assertTrue(all(r["resampling_units"] == 2 for r in summary))
        self.assertEqual(stage.sign_p(10,0), 2/1024)
        seeds[29][0]["common_elements"]="999"
        with self.assertRaisesRegex(ValueError,"denominator"):
            stage.compare(set(cars), seeds, baseline, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
