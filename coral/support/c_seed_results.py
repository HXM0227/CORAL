#!/usr/bin/env python3
"""C seed results."""
import sys
sys.dont_write_bytecode = True

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import train_c_bounded as stage

b,r,rt,train,control = stage.b,stage.r,stage.rt,stage.train,stage.control
require = rt.require
VERSION = "CORAL-C-seed-controls"
PREFIX,STATUS = "c_seed_controls","complete_C_multiseed_controls"
SEEDS = (17,29,43)


def final_tables(entry):
    folder=Path(entry["root"])/(entry["job"]["architecture"]+"_"+entry["job"]["task"])
    parent=r.inside(folder,entry["job"]["evaluations"]["final"]["path"]).parent
    return {name:[dict(row,architecture=entry["job"]["architecture"],encoder_sha256=entry["job"]["encoder_sha256"],stage="final")
                  for row in r.read_csv(parent/("validation_"+name+".csv"))] for name in ("per_vehicle","summary","coverage")}


def choose(rows,method="neural",scope=None):
    return [dict(row,architecture="paired_C",method="neural") for row in rows
            if row["method"]==method and (scope is None or row["scope"]==scope)]


def aggregate(out,runs):
    require({(entry["seed"],entry["arm"]) for entry in runs}=={(seed,arm) for seed in SEEDS for arm in ("P","R")}
            and len(runs)==6,"Incomplete C seed/arm grid")
    tables={};raw={name:[] for name in ("per_vehicle","summary","coverage")}
    for entry in runs:
        data=final_tables(entry);tables[(entry["seed"],entry["arm"])]=data
        for name,rows in data.items():raw[name].extend(dict(row,training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"],source_root=str(entry["root"])) for row in rows)
    baseline=tables[(17,"P")]
    history_keys=("task","scope","field","vehicle_id","method")
    expected={tuple(row[key] for key in history_keys):tuple(row[key] for key in ("ndcg","recall")) for row in baseline["per_vehicle"] if row["method"]=="history_relative_bias"}
    for data in tables.values():
        control.same_coverage(baseline["coverage"],data["coverage"],("task","scope","field","vehicle_id"))
        actual={tuple(row[key] for key in history_keys):tuple(row[key] for key in ("ndcg","recall")) for row in data["per_vehicle"] if row["method"]=="history_relative_bias"}
        require(actual==expected,"History reference changed across C seeds/arms")
    fields,vehicles,per_seed=[],[],[]
    for seed in SEEDS:
        p,q=tables[(seed,"P")],tables[(seed,"R")]
        control.same_coverage(p["coverage"],q["coverage"],("task","scope","field","vehicle_id"))
        for comparison,left,right,method in (("P_vs_R",p,q,"neural"),("P_vs_history_prior",p,p,"history_relative_bias"),("R_vs_history_prior",q,q,"history_relative_bias")):
            scope="shared_statistical" if method!="neural" else None
            paired=control.paired_tables(choose(left["per_vehicle"],scope=scope),choose(right["per_vehicle"],method,scope),
                                        choose(left["summary"],scope=scope),choose(right["summary"],method,scope))
            for target,rows in zip((fields,vehicles,per_seed),paired):target.extend(dict(row,training_seed=seed,comparison=comparison) for row in rows)
    for name,rows in raw.items():train.atomic_csv(out/("results_"+name+".csv"),rows)
    for name,rows in (("comparison_fields.csv",fields),("comparison_per_vehicle.csv",vehicles),("comparison_per_seed.csv",per_seed)):
        train.atomic_csv(out/name,rows)
    # The deterministic history reference is archived once, not counted as runs.
    history=tables[(17,"P")]
    for name in ("per_vehicle","summary"):
        train.atomic_csv(out/("history_reference_"+name+".csv"),[row for row in history[name] if row["method"]=="history_relative_bias"])
    grouped=defaultdict(list)
    for row in vehicles:grouped[tuple(row[key] for key in ("comparison","task","scope","vehicle_id","metric"))].append(row)
    averages=[]
    for identity,rows in sorted(grouped.items()):
        require(len(rows)==3 and {row["training_seed"] for row in rows}==set(SEEDS),"Unequal C seed coverage")
        averages.append(dict(zip(("comparison","task","scope","vehicle_id","metric"),identity),training_seeds=3,
            candidate=float(np.mean([row["P"] for row in rows])),reference=float(np.mean([row["R"] for row in rows])),
            benefit=float(np.mean([row["P_benefit"] for row in rows])),seed_benefit_std=float(np.std([row["P_benefit"] for row in rows],ddof=1))))
    train.atomic_csv(out/"comparison_seed_mean_per_vehicle.csv",averages)
    grouped=defaultdict(list)
    for row in averages:grouped[tuple(row[key] for key in ("comparison","task","scope","metric"))].append(row)
    summary=[]
    for identity,rows in sorted(grouped.items()):
        delta=np.asarray([row["benefit"] for row in rows]);rng=np.random.default_rng(20261029);sampled=[]
        for _ in range(40):sampled.extend(delta[rng.integers(0,len(delta),(500,len(delta)))].mean(1))
        lower,upper=np.quantile(sampled,[.025,.975])
        seed_rows=[row for row in per_seed if row["field"]==stage.transfer.OVERALL and tuple(row[key] for key in ("comparison","task","scope","metric"))==identity]
        require(len(seed_rows)==3,"Missing C seed macros")
        values=[row["P_minus_R"] for row in seed_rows]
        require(math.isclose(float(delta.mean()),float(np.mean(values)),rel_tol=1e-10,abs_tol=1e-12),"Vehicle/seed means differ")
        summary.append(dict(zip(("comparison","task","scope","metric"),identity),training_seeds=3,vehicles_scored=len(rows),
            candidate_macro=float(np.mean([row["candidate"] for row in rows])),reference_macro=float(np.mean([row["reference"] for row in rows])),
            benefit=float(delta.mean()),seed_macro_benefit_std=float(np.std(values,ddof=1)),minimum_seed_benefit=min(values),maximum_seed_benefit=max(values),
            positive_seeds=sum(value>0 for value in values),negative_seeds=sum(value<0 for value in values),
            better_vehicles=int((delta>0).sum()),worse_vehicles=int((delta<0).sum()),tied_vehicles=int((delta==0).sum()),
            vehicle_interval_lower=float(lower),vehicle_interval_upper=float(upper),bootstrap_replicates=20000,
            interval_scope="pointwise_vehicle_only_after_fixed_17_29_43_seed_mean_exploratory"))
    train.atomic_csv(out/"multiseed_comparison.csv",summary)
    return summary


def archive_ABC(out,runs,ab_index,lineage,budget,digest):
    alignment,summary=[],[]
    for entry in runs:
        seed,arm=entry["seed"],entry["arm"];folder=out/("seed_"+str(seed))/arm;folder.mkdir(parents=True,exist_ok=True)
        identity=lineage[(seed,arm)];encoder=identity["actual_encoder_file"]
        stage.previous.old_c.copy_bound(encoder,folder/"encoder.pt",identity["encoder_sha256"])
        heads={}
        for task in ("A","B","C"):
            source=ab_index[(seed,arm,task)] if task!="C" else entry
            job=source["job"];job_folder=Path(source["root"])/(job["architecture"]+"_"+task)
            file=job_folder/job["head_checkpoint"]
            target=folder/"heads"/task/"head.pt"
            stage.previous.old_c.copy_bound(file,target,job["head_checkpoint_sha256"])
            saved=torch.load(file,map_location="cpu",weights_only=True)
            heads[task]=dict(file=target.relative_to(folder).as_posix(),sha256=job["head_checkpoint_sha256"],config_sha256=saved["config_sha256"],architecture=saved["architecture"])
            for row in final_tables(source)["summary"]:
                summary.append(dict(row,training_seed=seed,arm=arm,provenance="inherited_AB" if task!="C" else "C_reused_seed17" if entry["reused"] else "C_new_seed_head",
                                    encoder_sha256=identity["encoder_sha256"],head_sha256=job["head_checkpoint_sha256"]))
        manifest=dict(parent_config_sha256=digest,training_seed=seed,arm=arm,pair_budget=budget,encoder=dict(file="encoder.pt",sha256=identity["encoder_sha256"],digest=identity["encoder_digest"]),heads=heads)
        stage.f.atomic_json(folder/"abc_manifest.json",manifest)
        alignment.append(dict(training_seed=seed,arm=arm,encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"],
                              A_head_sha256=heads["A"]["sha256"],B_head_sha256=heads["B"]["sha256"],C_head_sha256=heads["C"]["sha256"],
                              C_reused=entry["reused"],ABC_same_encoder=True,source_normalization_identical=True,manifest=(folder/"abc_manifest.json").relative_to(out).as_posix()))
    train.atomic_csv(out/"ABC_encoder_alignment.csv",alignment);train.atomic_csv(out/"ABC_per_seed_summary.csv",summary)


def load_seed_bundle(out,seed,arm="P",device="cpu"):
    out=Path(out).resolve();require(seed in SEEDS and arm in ("P","R"),"Unknown seed/arm")
    config=b.read_json(out/(PREFIX+"_config.json"));report=rt.read_completed(out,PREFIX,b.canonical_hash(config),STATUS,repair_status=False)
    require(report is not None,"C seed stage incomplete")
    rt.check_sources(config["code_sha256"])
    scale=b.read_json(out/"source_scale.json")
    require(scale["config_sha256"]==report["inherited_C_config_sha256"] and scale["pair_budget"]==report["source_pair_budget"]
            and stage.f.sha256(out/"source_scale.json")==report["inherited_source_scale_sha256"],"Inherited source scale differs")
    folder=out/("seed_"+str(seed))/arm;manifest=b.read_json(folder/"abc_manifest.json")
    require(manifest["parent_config_sha256"]==report["config_sha256"] and manifest["training_seed"]==seed and manifest["arm"]==arm
            and manifest["pair_budget"]==report["source_pair_budget"],"ABC seed manifest differs")
    info=manifest["encoder"];rt.check_files(folder,{info["file"]:info["sha256"]})
    encoder=stage.enc.load_encoder_payload(torch.load(folder/info["file"],map_location="cpu",weights_only=True),device)
    require(stage.enc.encoder_digest(encoder)==info["digest"],"ABC encoder tensors differ")
    models={};prior=None
    for task in ("A","B","C"):
        head=manifest["heads"][task];rt.check_files(folder,{head["file"]:head["sha256"]})
        saved=torch.load(folder/head["file"],map_location="cpu",weights_only=True)
        require(saved["task"]==task and saved["architecture"]==head["architecture"] and saved["config_sha256"]==head["config_sha256"]
                and saved["encoder_sha256"]==info["sha256"] and saved["encoder_digest"]==info["digest"] and saved["completed_steps"]==config["settings"]["steps"],"ABC checkpoint binding differs")
        buffers={key:value for key,value in saved["head"].items() if key.startswith("prior.")}
        if prior is None:prior=buffers
        else:require(prior.keys()==buffers.keys() and all(torch.equal(value,buffers[key]) for key,value in prior.items()),"ABC source normalization differs")
        source=stage.c.models_from_head(saved["head"])
        if task=="C":
            require(saved["architecture"]==stage.ARMS[0 if arm=="P" else 1] and float(saved["head"]["pair_budget"])==manifest["pair_budget"],"C method/scale differs")
            model=stage.bounded.FrozenBoundedCRanker(encoder,source,manifest["pair_budget"])
        else:
            require(saved["architecture"]=="statistics_neural","Unexpected AB branch")
            model=stage.enc.FrozenHybridReadout(encoder,task,source,True)
        model.head.load_state_dict(saved["head"],strict=True)
        require(all(bool(torch.isfinite(value).all()) for value in model.head.state_dict().values()),"Nonfinite ABC state")
        models[task]=model
    return stage.c.RetainedABC(encoder,models["A"],models["B"],models["C"]).to(device).requires_grad_(False).eval()
