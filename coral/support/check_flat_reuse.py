#!/usr/bin/env python3
"""Check flat reuse."""


import sys
sys.dont_write_bytecode = True

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

import pretrain_encoder as pretrain
import random_frozen_control as control
import ridge_encoder as enc
import c_ranker as ranker
import c_bounded as bounded

f, b, r, rt, st = control.f, control.b, control.r, control.rt, control.st
require = rt.require
VERSION = "CORAL-flat-reuse-check"


def runtime():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, pandas=f.pd.__version__)


def completed(root, prefix, status, expected=None):
    config = b.read_json(root / (prefix + "_config.json"))
    digest = b.canonical_hash(config)
    require(expected is None or digest == expected, "Unexpected configuration: " + prefix)
    report = rt.read_completed(root, prefix, digest, status, repair_status=False)
    require(report is not None and report["config"] == config, "Incomplete input: " + prefix)
    control.check_code(config)
    require(report["training_roles"] == ["source"] and report["target_used"] is False
            and report["confirmatory_result"] is False, "Input role/confirmation differs: " + prefix)
    return report


def registered(root, report, name, expected=None):
    require(name in report["files"], "Artifact absent from completed inventory: " + name)
    if expected is not None:
        require(report["files"][name] == expected, "Artifact binding differs: " + name)
    rt.check_files(root, {name: report["files"][name]})
    return r.inside(root, name)


def equal_state(left, right, message):
    require(left.keys() == right.keys() and all(
        left[k].shape == right[k].shape and left[k].dtype == right[k].dtype
        and torch.equal(left[k].cpu(), right[k].cpu()) for k in left), message)


def pure_encoders(root, report, expected_flat_sha):
    settings = report["config"]["settings"]
    jobs = {job["architecture"]: job for job in report["jobs"]}
    require(len(report["jobs"]) == 2 and set(jobs) == {"flat", "hierarchical"},
            "Both original pretraining architectures required")
    require(jobs["flat"]["encoder_sha256"] == expected_flat_sha, "Not the registered old flat encoder")
    require(report["source_sequence_and_supervision_budget_matched"] is True
            and report["validation_used"] is False and report["C_supervision_used"] is False
            and report["source_scaler_refitted"] is False
            and report["supervised_SUPERVISED_initialization"] is False, "Original pretraining protocol differs")
    payloads, info = {}, []
    for architecture, job in jobs.items():
        verified, saved, _ = pretrain.verify_job(root / architecture, report["config_sha256"], settings["steps"])
        require(verified == job and saved["completed_steps"] == settings["steps"],
                "Job differs from original fixed-final pretraining record")
        require(job["fixed_final_checkpoint"] is True and job["validation_selection"] is False,
                "Validation-selected pretraining is forbidden")
        file = registered(root, report, job["encoder_file"], job["encoder_sha256"])
        payload = torch.load(file, map_location="cpu", weights_only=True)
        require(payload["architecture"] == architecture, "Encoder architecture differs")
        for k in ("width", "layers", "heads"):
            require(payload[k] == settings[k], "Encoder capacity differs: " + k)
        st.load_encoder_payload(payload)
        zero = control.initial_payload(root, report, architecture)
        payloads[(architecture, "P")] = payload
        payloads[(architecture, "R")] = zero
        info.append(dict(architecture=architecture, pretrained_sha256=job["encoder_sha256"],
                         pretrained_digest=payload["encoder_digest"],
                         original_zero_sha256=zero["original_checkpoint_sha256"],
                         original_zero_digest=zero["encoder_digest"],
                         completed_updates=job["completed_optimizer_updates"]))
    pretrain.paired_source_check(report["jobs"], root)
    equal_state(payloads[("flat", "R")]["encoder_state"],
                payloads[("hierarchical", "R")]["encoder_state"],
                "Original flat/hierarchical initial backbone tensors differ")
    require(jobs["flat"]["objective_budgets"] == jobs["hierarchical"]["objective_budgets"],
            "Original pretraining objective budgets differ")
    return payloads, info


def current_heads(root, report, arm):
    prefix = "seed_17/" + arm + "/"
    path = registered(root, report, prefix + "abc_manifest.json")
    manifest = b.read_json(path)
    require(manifest["parent_config_sha256"] == report["config_sha256"]
            and manifest["training_seed"] == 17 and manifest["arm"] == arm
            and manifest["pair_budget"] == report["source_pair_budget"], "Current ABC manifest differs")
    einfo = manifest["encoder"]
    file = registered(root, report, prefix + einfo["file"], einfo["sha256"])
    payload = torch.load(file, map_location="cpu", weights_only=True)
    require(enc.encoder_digest(enc.load_encoder_payload(payload)) == einfo["digest"],
            "Current encoder tensors differ")
    heads = {}
    for task in ("A", "B", "C"):
        h = manifest["heads"][task]
        file = registered(root, report, prefix + h["file"], h["sha256"])
        saved = torch.load(file, map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["config_sha256"] == h["config_sha256"]
                and saved["architecture"] == h["architecture"]
                and saved["encoder_sha256"] == einfo["sha256"]
                and saved["encoder_digest"] == einfo["digest"]
                and saved["completed_steps"] == report["config"]["settings"]["steps"],
                "Current head checkpoint binding differs: " + task)
        require(all(bool(torch.isfinite(v).all()) for v in saved["head"].values()),
                "Current head contains nonfinite tensors")
        expected_arch = ("bounded_pretrained" if arm == "P" else "bounded_random") if task == "C" else "statistics_neural"
        require(saved["architecture"] == expected_arch, "Wrong current task branch: " + task)
        if task == "C":
            require(float(saved["head"]["pair_budget"]) == report["source_pair_budget"], "C scale differs")
        heads[task] = dict(saved=saved, sha256=h["sha256"])
    return payload, einfo, heads


def inspect(args):
    print("Authenticate complete old pretraining and current ABC inventories (read-only)...", flush=True)
    old = completed(args.pretrain_dir, "pretrain", "complete_shared_pretraining", args.expected_pretrain_config)
    abc = completed(args.temporal_control_dir, "temporal_control", "complete_ABC_temporal_control", args.expected_temporal_config)
    current = completed(args.c_seed_controls_dir, "c_seed_controls", "complete_C_multiseed_controls", abc["config"]["inherited_C_seed_config_sha256"])
    require(f.sha256(args.c_seed_controls_dir / "c_seed_controls_run_report.json") == abc["config"]["original_C_report_sha256"],
            "Current C report differs from the audited ABC control input")
    require(current["inherited_AB_config_sha256"] == abc["config"]["inherited_AB_config_sha256"]
            and abc["shared_encoder_updated"] is False and abc["original_ABC_unchanged"] is True,
            "Current ABC ancestry differs")
    for key in control.BINDINGS:
        require(old["config"][key] == current["config"][key] == abc["config"][key],
                "Source/data/protocol binding differs: " + key)
    require(old["config"]["settings"] == current["config"]["settings"] == abc["config"]["settings"],
            "Source training settings differ")
    require(old["config"]["settings"]["seed"] == 17, "This check is only for the original seed17 pair")
    require(current["source_pair_budget"] == abc["source_pair_budget"] and current["source_scale_refitted"] is False,
            "Source C budget differs")
    scale_path = registered(args.c_seed_controls_dir, current, "source_scale.json", current["inherited_source_scale_sha256"])
    scale = b.read_json(scale_path)
    require(scale["config_sha256"] == current["inherited_C_config_sha256"]
            and scale["pair_budget"] == current["source_pair_budget"], "Inherited C scale binding differs")
    print("Verify old flat/hierarchical final and original step-zero tensor payloads...", flush=True)
    payloads, identities = pure_encoders(args.pretrain_dir, old, args.expected_flat_sha)
    buffers = None
    prototypes, head_info = {}, []
    for arm in ("P", "R"):
        payload, einfo, heads = current_heads(args.c_seed_controls_dir, current, arm)
        require(payload["base_payload"]["architecture"] == "hierarchical", "Current neural backbone is not the old hierarchical model")
        equal_state(payload["base_payload"]["encoder_state"], payloads[("hierarchical", arm)]["encoder_state"],
                    "Current hierarchical backbone no longer matches original pretraining")
        # Both alternatives use the same unmodified statistical implementation.
        wrappers = {arch: enc.load_encoder_payload(enc.export_payload(payloads[(arch, arm)]))
                    for arch in ("flat", "hierarchical")}
        require(enc.encoder_digest(wrappers["hierarchical"]) == einfo["digest"], "Current statistical wrapper differs")
        require(sum(p.numel() for p in wrappers["flat"].parameters()) ==
                sum(p.numel() for p in wrappers["hierarchical"].parameters()), "Backbone parameter counts differ")
        for task, h in heads.items():
            saved = h["saved"]
            prior = {k: v for k, v in saved["head"].items() if k.startswith("prior.")}
            require(bool(prior), "No source normalization in current head")
            if buffers is None:
                buffers = prior
            else:
                equal_state(buffers, prior, "ABC P/R source normalization or coefficients differ")
            entry = next(e for e in abc["jobs"] if e["seed"] == 17 and e["arm"] == arm and e["job"]["task"] == task)
            require(entry["job"]["encoder_sha256"] == einfo["sha256"] and
                    entry["job"]["head_checkpoint_sha256"] == h["sha256"], "ABC controls inherited another head")
            models = ranker.models_from_head(saved["head"])
            for arch, encoder in wrappers.items():
                model = (bounded.FrozenBoundedCRanker(encoder, models, current["source_pair_budget"])
                         if task == "C" else enc.FrozenHybridReadout(encoder, task, models, True))
                initial = model.head.state_dict()
                require(initial.keys() == saved["head"].keys() and all(initial[k].shape == saved["head"][k].shape
                        and initial[k].dtype == saved["head"][k].dtype for k in initial), "Current head schema is incompatible")
                equal_state(prior, {k: v for k, v in initial.items() if k.startswith("prior.")}, "New head source buffers differ")
                require(all(not bool(torch.count_nonzero(p)) for p in model.head.parameters()), "New correction head is not zero initialized")
                require(all(not p.requires_grad for p in encoder.parameters()), "New wrapper did not freeze the encoder")
                prototypes[(arch, arm, task)] = initial
                head_info.append(dict(architecture=arch, arm=arm, task=task,
                    parameters=sum(p.numel() for p in model.head.parameters()),
                    source_buffers_identical=True, initial_correction_zero=True))
    for task in ("A", "B", "C"):
        for arch in ("flat", "hierarchical"):
            for arm in ("P", "R"):
                equal_state(prototypes[("hierarchical", "P", task)], prototypes[(arch, arm, task)],
                            "Matched head initialization differs")
    budgets = r.read_csv(args.temporal_control_dir / "matched_source_budgets.csv")
    source_budgets = {}
    for task in ("A", "B", "C"):
        rows = [row for row in budgets if row["task"] == task]
        require(len(rows) == 9 and len({(row["training_seed"], row["arm"]) for row in rows}) == 9
                and {int(row["updates"]) for row in rows} == {old["config"]["settings"]["steps"]}
                and len({row["source_sequence_budget_sha256"] for row in rows}) == 1, "Current source sequence budget differs")
        source_budgets[task] = rows[0]["source_sequence_budget_sha256"]
    differences = []
    for key, actual in runtime().items():
        for label, config in (("pretrain", old["config"]), ("current_ABC", abc["config"])):
            if actual != config[key]:
                differences.append(dict(input=label, component=key, recorded=config[key], actual=actual))
    return dict(version=VERSION, status="compatible" if not differences else "compatible_artifacts_runtime_mismatch",
        seed=17, artifact_compatibility_passed=True, can_reuse_for_matched_run=not differences,
        runtime_differences=differences, original_encoder_identities=identities, matched_head_interfaces=head_info,
        source_sequence_budget_sha256=source_budgets, source_pair_budget=current["source_pair_budget"],
        original_pretrain_config_sha256=old["config_sha256"], current_C_config_sha256=current["config_sha256"],
        current_ABC_config_sha256=abc["config_sha256"], input_registered_files_checked=sum(len(x["files"]) for x in (old, current, abc)),
        new_optimizer_updates=0, real_data_forward_calls=0, target_used=False,
        planned_seed17_flat_head_updates=6*old["config"]["settings"]["steps"],
        planned_seed17_pretraining_updates=0,
        limits=["Compatibility is not evidence of hierarchical superiority or model performance.",
                "Raw data, source archives, task-window masks and device-specific numerical behavior require the later training preflight.",
                "Do not load hierarchical learned head weights into flat and inherit their scores."])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pretrain-dir", "c-seed-controls-dir", "temporal-control-dir", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--expected-pretrain-config", required=True)
    p.add_argument("--expected-flat-sha", required=True)
    p.add_argument("--expected-temporal-config", required=True)
    p.add_argument("--resume", action="store_true", help="Recheck inputs using the same audit request in its existing directory")
    return p


def run(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    protected = [args.pretrain_dir, args.c_seed_controls_dir, args.temporal_control_dir, Path(__file__).resolve().parent]
    require(all(args.output_dir != p and args.output_dir not in p.parents and p not in args.output_dir.parents for p in protected),
            "Output overlaps an input or code directory")
    request = dict(version=VERSION, inputs={k: str(getattr(args, k)) for k in ("pretrain_dir", "c_seed_controls_dir", "temporal_control_dir")},
                   expected_pretrain_config=args.expected_pretrain_config, expected_flat_sha=args.expected_flat_sha,
                   expected_temporal_config=args.expected_temporal_config, code_sha256=f.sha256(Path(__file__)), runtime=runtime())
    out = f.safe_output(args.output_dir, allow_existing=args.resume)
    with f.prepare_lock(out):
        path = out / "flat_reuse_config.json"
        if path.exists():
            require(b.read_json(path) == request, "Audit paths/pins/code/dependencies changed; use a new output directory")
        else:
            require(not any(p.name != ".prepare.lock" for p in out.iterdir()), "Nonempty output is not this audit")
            f.atomic_json(path, request)
        try:
            result = inspect(args)
            result["request_sha256"] = b.canonical_hash(request)
            f.atomic_json(out / "flat_reuse_report.json", result)
            f.atomic_json(out / "flat_reuse_status.json", dict(status=result["status"], report_sha256=f.sha256(out / "flat_reuse_report.json")))
            summary = "\n".join(["FLAT_REUSE_CHECK", "status="+result["status"],
                "artifact_compatibility_passed=True", "can_reuse_for_matched_run="+str(result["can_reuse_for_matched_run"]),
                "old_flat_pretrained_sha256="+args.expected_flat_sha,
                "new_optimizer_updates=0", "real_data_forward_calls=0", "END_FLAT_REUSE_CHECK"]) + "\n"
            (out / "summary_report.txt").write_text(summary, encoding="utf-8")
            failure = out / "flat_reuse_failure.json"
            if failure.exists():
                failure.unlink()
            print(summary, end="", flush=True)
            return result
        except Exception as exc:
            f.atomic_json(out / "flat_reuse_failure.json", dict(status="failed", reason=f"{type(exc).__name__}: {exc}",
                          can_reuse_for_matched_run=False, input_files_modified=False))
            f.atomic_json(out / "flat_reuse_status.json", dict(status="failed", previous_report_is_not_current=True))
            raise


if __name__ == "__main__":
    result = run(parser().parse_args())
    if not result["can_reuse_for_matched_run"]:
        raise SystemExit(2)
