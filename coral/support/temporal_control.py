#!/usr/bin/env python3
"""Temporal control."""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import c_temporal_control as c_control

stage=c_control.results.stage
enc,b,r,rt,train,control=stage.enc,stage.b,stage.r,stage.rt,stage.train,stage.control
require=rt.require
VERSION="CORAL-ABC-temporal-control"
PREFIX,STATUS,ARM="temporal_control","complete_ABC_temporal_control","statistics_only"
SEEDS,TASKS=c_control.SEEDS,("A","B","C")
COMPARISONS=(("P_vs_S","P","S"),("R_vs_S","R","S"),("S_vs_strong","S","strong"),
             ("P_vs_strong","P","strong"),("R_vs_strong","R","strong"),("P_vs_R","P","R"))


class MaskedLinear(nn.Linear):
    def forward(self,value):
        # Preserve the bias path. Only state-dependent coefficients lose input.
        return super().forward(torch.zeros_like(value))


class StatisticsReadout(enc.FrozenHybridReadout):
    def __init__(self,encoder,task,models):
        require(task in ("A","B"),"AB statistics control requires A or B")
        super().__init__(encoder,task,models,True)
        original=self.head.neural
        masked=MaskedLinear(original.in_features,original.out_features,bias=True).to(original.weight.device)
        masked.load_state_dict(original.state_dict())
        self.head.neural=masked
        self.ridge_models=models


def capacity(task,width):
    if task=="C":
        allocated=2*enc.FEATURE_WIDTH+width+1;masked=width
    else:
        outputs=stage.n.CHANNELS*(stage.n.PATCH_POINTS if task=="A" else 1)
        allocated=len(stage.n.FIELDS)*(enc.FEATURE_WIDTH+1)+(width+1)*outputs;masked=width*outputs
    return dict(allocated_parameters=allocated,masked_parameters=masked,retained_path_parameters=allocated-masked)


def assert_masked(state,task,width):
    if task=="C":
        start=2*enc.FEATURE_WIDTH;value=state["output.weight"][:,start:start+width]
    else:value=state["neural.weight"]
    require(not bool(torch.count_nonzero(value)),"Statistics control has nonzero temporal weights: "+task)


def choose(rows,method="neural",scope=None):
    return [dict(row,architecture="paired_ABC",stage="final",method="neural") for row in rows
            if row["method"]==method and (scope is None or row["scope"]==scope)]


def aggregate(out,runs,ridge_dir):
    require(len(runs)==27 and {(e["seed"],e["arm"],e["job"]["task"]) for e in runs}==
            {(s,a,t) for s in SEEDS for a in ("P","R","S") for t in TASKS},"Incomplete ABC control grid")
    tables={};raw={k:[] for k in ("per_vehicle","summary","coverage")}
    for entry in runs:
        data=c_control.results.final_tables(entry);task=entry["job"]["task"]
        tables[(entry["seed"],entry["arm"],task)]=data
        for name,rows in data.items():raw[name].extend(dict(row,training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"]) for row in rows)
    ridge={k:r.read_csv(ridge_dir/("ridge_"+k+".csv")) for k in ("per_vehicle","summary")}
    fields,vehicles,per_seed=[],[],[]
    for task in TASKS:
        baseline=tables[(17,"P",task)]
        if task=="A":strong={k:[row for row in rows if row["task"]==task] for k,rows in ridge.items()};method="ridge"
        else:strong=baseline;method="history_mean" if task=="B" else "history_relative_bias"
        for name in ("per_vehicle","summary"):
            train.atomic_csv(out/(task+"_strong_reference_"+name+".csv"),[row for row in strong[name] if row["method"]==method])
        for seed in SEEDS:
            for arm in ("P","R","S"):
                control.same_coverage(baseline["coverage"],tables[(seed,arm,task)]["coverage"],("task","scope","field","vehicle_id"))
            for label,left,right in COMPARISONS:
                p=tables[(seed,left,task)];q=strong if right=="strong" else tables[(seed,right,task)]
                scope="shared_statistical" if right=="strong" else None
                paired=control.paired_tables(choose(p["per_vehicle"],scope=scope),choose(q["per_vehicle"],method if right=="strong" else "neural",scope),
                    choose(p["summary"],scope=scope),choose(q["summary"],method if right=="strong" else "neural",scope))
                for destination,rows in zip((fields,vehicles,per_seed),paired):destination.extend(dict(row,training_seed=seed,comparison=label) for row in rows)
    for name,rows in raw.items():train.atomic_csv(out/("results_"+name+".csv"),rows)
    for name,rows in (("comparison_fields.csv",fields),("comparison_per_vehicle.csv",vehicles),("comparison_per_seed.csv",per_seed)):
        train.atomic_csv(out/name,rows)
    grouped=defaultdict(list);keys=("comparison","task","scope","vehicle_id","metric")
    for row in vehicles:grouped[tuple(row[k] for k in keys)].append(row)
    averages=[]
    for identity,rows in sorted(grouped.items()):
        require(len(rows)==3 and {row["training_seed"] for row in rows}==set(SEEDS),"Unequal ABC seed coverage")
        averages.append(dict(zip(keys,identity),training_seeds=3,candidate=float(np.mean([row["P"] for row in rows])),
            reference=float(np.mean([row["R"] for row in rows])),difference=float(np.mean([row["P_minus_R"] for row in rows])),
            benefit=float(np.mean([row["P_benefit"] for row in rows]))))
    train.atomic_csv(out/"comparison_seed_mean_per_vehicle.csv",averages)
    grouped=defaultdict(list);keys=("comparison","task","scope","metric");summary=[]
    for row in averages:grouped[tuple(row[k] for k in keys)].append(row)
    for identity,rows in sorted(grouped.items()):
        delta=np.asarray([row["benefit"] for row in rows]);rng=np.random.default_rng(20261029);sampled=[]
        for _ in range(40):sampled.extend(delta[rng.integers(0,len(delta),(500,len(delta)))].mean(1))
        lower,upper=np.quantile(sampled,[.025,.975])
        seed_rows=[row for row in per_seed if row["field"]==stage.transfer.OVERALL and tuple(row[k] for k in keys)==identity]
        require(len(seed_rows)==3,"Missing ABC seed macro")
        values=[(-row["P_minus_R"] if row["metric"]=="normalized_mae" else row["P_minus_R"]) for row in seed_rows]
        require(np.isclose(delta.mean(),np.mean(values),rtol=1e-10,atol=1e-12),"ABC vehicle/seed mean differs")
        summary.append(dict(zip(keys,identity),training_seeds=3,vehicles_scored=len(rows),
            candidate_macro=float(np.mean([row["candidate"] for row in rows])),reference_macro=float(np.mean([row["reference"] for row in rows])),
            difference=float(np.mean([row["difference"] for row in rows])),benefit=float(delta.mean()),
            benefit_direction="reference_minus_candidate" if identity[-1]=="normalized_mae" else "candidate_minus_reference",
            seed_macro_benefit_std=float(np.std(values,ddof=1)),minimum_seed_benefit=min(values),maximum_seed_benefit=max(values),
            positive_seeds=sum(v>0 for v in values),negative_seeds=sum(v<0 for v in values),better_vehicles=int((delta>0).sum()),
            worse_vehicles=int((delta<0).sum()),tied_vehicles=int((delta==0).sum()),vehicle_interval_lower=float(lower),vehicle_interval_upper=float(upper),
            bootstrap_replicates=20000,bootstrap_seed=20261029,interval_scope="pointwise_vehicle_only_after_fixed_seed_mean_development"))
    train.atomic_csv(out/"multiseed_comparison.csv",summary)
    return summary


def archive_controls(out,runs,lineage,budget,digest):
    alignment=[]
    for seed in SEEDS:
        folder=out/("seed_"+str(seed));identity=lineage[(seed,"P")];heads={}
        stage.previous.old_c.copy_bound(identity["actual_encoder_file"],folder/"encoder.pt",identity["encoder_sha256"])
        for task in TASKS:
            entry=next(e for e in runs if e["seed"]==seed and e["arm"]=="S" and e["job"]["task"]==task);job=entry["job"]
            source=Path(entry["root"])/(job["architecture"]+"_"+task)/job["head_checkpoint"]
            file=folder/"controls"/task/"head.pt";stage.previous.old_c.copy_bound(source,file,job["head_checkpoint_sha256"])
            saved=torch.load(source,map_location="cpu",weights_only=True)
            heads[task]=dict(file=file.relative_to(folder).as_posix(),sha256=job["head_checkpoint_sha256"],config_sha256=saved["config_sha256"],architecture=saved["architecture"])
        manifest=dict(parent_config_sha256=digest,training_seed=seed,pair_budget=budget,encoder=dict(file="encoder.pt",sha256=identity["encoder_sha256"],digest=identity["encoder_digest"]),heads=heads)
        stage.f.atomic_json(folder/"control_manifest.json",manifest)
        alignment.append(dict(training_seed=seed,arm="S",encoder_sha256=identity["encoder_sha256"],encoder_digest=identity["encoder_digest"],
            A_head_sha256=heads["A"]["sha256"],B_head_sha256=heads["B"]["sha256"],C_head_sha256=heads["C"]["sha256"],
            ABC_same_encoder=True,source_normalization_identical=True,temporal_state_used=False))
    train.atomic_csv(out/"control_encoder_alignment.csv",alignment)


def load_controls(out,seed,device="cpu"):
    out=Path(out).resolve();require(seed in SEEDS,"Unknown existing seed")
    config=b.read_json(out/(PREFIX+"_config.json"));report=rt.read_completed(out,PREFIX,b.canonical_hash(config),STATUS,repair_status=False)
    require(report is not None,"ABC controls incomplete");rt.check_sources(config["code_sha256"])
    folder=out/("seed_"+str(seed));manifest=b.read_json(folder/"control_manifest.json");info=manifest["encoder"]
    require(manifest["parent_config_sha256"]==report["config_sha256"] and manifest["training_seed"]==seed and manifest["pair_budget"]==report["source_pair_budget"],"Control manifest changed")
    rt.check_files(folder,{info["file"]:info["sha256"]})
    encoder=enc.load_encoder_payload(torch.load(folder/info["file"],map_location="cpu",weights_only=True),device)
    require(enc.encoder_digest(encoder)==info["digest"],"Control encoder tensor changed")
    loaded={};normalization=None
    for task in TASKS:
        head=manifest["heads"][task];rt.check_files(folder,{head["file"]:head["sha256"]})
        saved=torch.load(folder/head["file"],map_location="cpu",weights_only=True)
        require(saved["task"]==task and saved["architecture"]==head["architecture"]==ARM and saved["config_sha256"]==head["config_sha256"]
                and saved["encoder_sha256"]==info["sha256"] and saved["encoder_digest"]==info["digest"] and saved["completed_steps"]==config["settings"]["steps"],"ABC control checkpoint binding changed")
        buffers={k:v for k,v in saved["head"].items() if k.startswith("prior.")}
        if normalization is None:normalization=buffers
        else:require(buffers.keys()==normalization.keys() and all(torch.equal(v,buffers[k]) for k,v in normalization.items()),"ABC normalization differs")
        priors=stage.c.models_from_head(saved["head"])
        if task=="C":
            require(float(saved["head"]["pair_budget"])==report["source_pair_budget"],"C scale changed")
            model=c_control.FrozenStatisticsCRanker(encoder,priors,report["source_pair_budget"])
        else:model=StatisticsReadout(encoder,task,priors)
        model.head.load_state_dict(saved["head"],strict=True);assert_masked(saved["head"],task,encoder.width)
        require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()),"Nonfinite ABC control head")
        loaded[task]=model
    return stage.c.RetainedABC(encoder,loaded["A"],loaded["B"],loaded["C"]).to(device).requires_grad_(False).eval()
