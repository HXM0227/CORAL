#!/usr/bin/env python3
"""C temporal control."""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import c_bounded as bounded
import c_seed_results as results

enc,rt,b,r,train,control = bounded.enc,bounded.rt,results.b,results.r,results.train,results.control
require=rt.require
VERSION="CORAL-C-temporal-control"
PREFIX,STATUS,ARM="c_temporal_control","complete_C_temporal_control","statistics_only"
SEEDS=results.SEEDS
COMPARISONS=(("P_vs_S","P","S","neural"),("R_vs_S","R","S","neural"),
             ("S_vs_history_prior","S","S","history_relative_bias"),
             ("P_vs_history_prior","P","P","history_relative_bias"),
             ("R_vs_history_prior","R","R","history_relative_bias"),("P_vs_R","P","R","neural"))


class StatisticsHead(bounded.BoundedHead):
    def correction(self, features, cells):
        start=2*enc.FEATURE_WIDTH;end=start+self.neural_width
        # Keep the original parameter layout, initialization and optimizer.
        # These columns have exactly zero input and gradient for every query.
        masked=torch.cat((features[..., :start],torch.zeros_like(features[..., start:end]),features[..., end:]),-1)
        return super().correction(masked,cells)


class FrozenStatisticsCRanker(bounded.FrozenBoundedCRanker):
    def __init__(self,encoder,models,pair_budget):
        super().__init__(encoder,models,pair_budget)
        self.head=StatisticsHead(encoder.width,models,pair_budget).to(next(encoder.parameters()).device)


def assert_masked_head(head):
    start=2*enc.FEATURE_WIDTH;end=start+head.neural_width
    require(not bool(torch.count_nonzero(head.output.weight[:,start:end])),"Masked temporal weights changed")


def aggregate(out,runs):
    require(len(runs)==9 and {(e["seed"],e["arm"]) for e in runs}=={(s,a) for s in SEEDS for a in ("P","R","S")},"Incomplete attribution grid")
    tables={};raw={name:[] for name in ("per_vehicle","summary","coverage")}
    for entry in runs:
        data=results.final_tables(entry);tables[(entry["seed"],entry["arm"])]=data
        for name,rows in data.items():raw[name].extend(dict(row,training_seed=entry["seed"],arm=entry["arm"],reused=entry["reused"]) for row in rows)
    baseline=tables[(17,"P")]
    def history(data):
        return {tuple(row[k] for k in ("task","scope","field","vehicle_id")):tuple(row[k] for k in ("ndcg","recall"))
                for row in data["per_vehicle"] if row["method"]=="history_relative_bias"}
    fields,vehicles,per_seed=[],[],[]
    for data in tables.values():
        control.same_coverage(baseline["coverage"],data["coverage"],("task","scope","field","vehicle_id"))
        require(history(data)==history(baseline),"Attribution history reference changed")
    for seed in SEEDS:
        for label,left,right,method in COMPARISONS:
            p,q=tables[(seed,left)],tables[(seed,right)]
            scope="shared_statistical" if method!="neural" else None
            pair=control.paired_tables(results.choose(p["per_vehicle"],scope=scope),results.choose(q["per_vehicle"],method,scope),
                results.choose(p["summary"],scope=scope),results.choose(q["summary"],method,scope))
            for target,rows in zip((fields,vehicles,per_seed),pair):target.extend(dict(row,training_seed=seed,comparison=label) for row in rows)
    for name,rows in raw.items():train.atomic_csv(out/("results_"+name+".csv"),rows)
    for name,rows in (("comparison_fields.csv",fields),("comparison_per_vehicle.csv",vehicles),("comparison_per_seed.csv",per_seed)):
        train.atomic_csv(out/name,rows)
    grouped=defaultdict(list)
    keys=("comparison","task","scope","vehicle_id","metric")
    for row in vehicles:grouped[tuple(row[k] for k in keys)].append(row)
    averages=[]
    for identity,rows in sorted(grouped.items()):
        require(len(rows)==3 and {row["training_seed"] for row in rows}==set(SEEDS),"Unequal matched seed coverage")
        averages.append(dict(zip(keys,identity),training_seeds=3,candidate=float(np.mean([row["P"] for row in rows])),
            reference=float(np.mean([row["R"] for row in rows])),benefit=float(np.mean([row["P_benefit"] for row in rows]))))
    train.atomic_csv(out/"comparison_seed_mean_per_vehicle.csv",averages)
    grouped=defaultdict(list);summary=[];keys=("comparison","task","scope","metric")
    for row in averages:grouped[tuple(row[k] for k in keys)].append(row)
    for identity,rows in sorted(grouped.items()):
        delta=np.asarray([row["benefit"] for row in rows]);rng=np.random.default_rng(20261029);sampled=[]
        for _ in range(40):sampled.extend(delta[rng.integers(0,len(delta),(500,len(delta)))].mean(1))
        lower,upper=np.quantile(sampled,[.025,.975])
        seed_rows=[row for row in per_seed if row["field"]==results.stage.transfer.OVERALL and tuple(row[k] for k in keys)==identity]
        require(len(seed_rows)==3,"Missing matched seed macros")
        values=[row["P_minus_R"] for row in seed_rows]
        require(np.isclose(delta.mean(),np.mean(values),rtol=1e-10,atol=1e-12),"Vehicle/seed means differ")
        summary.append(dict(zip(keys,identity),training_seeds=3,vehicles_scored=len(rows),
            candidate_macro=float(np.mean([row["candidate"] for row in rows])),reference_macro=float(np.mean([row["reference"] for row in rows])),
            benefit=float(delta.mean()),seed_macro_benefit_std=float(np.std(values,ddof=1)),minimum_seed_benefit=min(values),maximum_seed_benefit=max(values),
            positive_seeds=sum(v>0 for v in values),negative_seeds=sum(v<0 for v in values),better_vehicles=int((delta>0).sum()),
            worse_vehicles=int((delta<0).sum()),tied_vehicles=int((delta==0).sum()),vehicle_interval_lower=float(lower),vehicle_interval_upper=float(upper),
            bootstrap_replicates=20000,interval_scope="pointwise_vehicle_only_after_fixed_17_29_43_seed_mean_exploratory"))
    train.atomic_csv(out/"multiseed_comparison.csv",summary)
    return summary


def load_control(out,seed,device="cpu"):
    out=Path(out).resolve();require(seed in SEEDS,"Unknown existing seed")
    config=b.read_json(out/(PREFIX+"_config.json"));report=rt.read_completed(out,PREFIX,b.canonical_hash(config),STATUS,repair_status=False)
    require(report is not None,"Attribution control incomplete")
    rt.check_sources(config["code_sha256"])
    entry=next(e for e in report["jobs"] if e["seed"]==seed and e["arm"]=="S")
    folder=out/("seed_"+str(seed));job=entry["job"]
    encoder=enc.load_encoder_payload(torch.load(folder/"encoder.pt",map_location="cpu",weights_only=True),device)
    require(enc.encoder_digest(encoder)==job["encoder_digest_before"]==job["encoder_digest_after"],"Control encoder changed")
    saved=torch.load(folder/(ARM+"_C")/job["head_checkpoint"],map_location="cpu",weights_only=True)
    require(saved["architecture"]==ARM and saved["task"]=="C" and saved["config_sha256"]==report["config_sha256"]
            and saved["encoder_sha256"]==job["encoder_sha256"] and saved["encoder_digest"]==job["encoder_digest_before"]
            and saved["completed_steps"]==config["settings"]["steps"] and float(saved["head"]["pair_budget"])==report["source_pair_budget"],"Control checkpoint binding differs")
    model=FrozenStatisticsCRanker(encoder,bounded.c.models_from_head(saved["head"]),report["source_pair_budget"])
    model.head.load_state_dict(saved["head"],strict=True);assert_masked_head(model.head)
    require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()),"Nonfinite control head")
    return model.requires_grad_(False).eval()
