#!/usr/bin/env python3
"""Freeze candidate."""


import sys
sys.dont_write_bytecode = True

import argparse
import json
import math
from pathlib import Path
from coral_paths import source_path

import torch
from torch import nn

import train_c_ranker as campaign

f, b, r, rt = campaign.f, campaign.b, campaign.r, campaign.rt
enc, c, control, m = campaign.enc, campaign.c, campaign.control, campaign.m
require = rt.require
VERSION = "CORAL-candidate-freeze"
OVERALL = "__variable_type_then_vehicle_macro__"


class HistoryPriorReadout(nn.Module):
    """No learned C weights and no neural forward; encoder reference is shared."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, inputs, base=None):
        score, available = c.history_prior(inputs)
        return {"c": score, "prior_available": available}


def verify(folder):
    folder = Path(folder).resolve()
    manifest = b.read_json(folder / "candidate_manifest.json")
    state = b.read_json(folder / "freeze_completion.json")
    require(state["manifest_sha256"] == f.sha256(folder / "candidate_manifest.json")
            and state["identity"] == manifest["identity"] == b.read_json(folder / "freeze_state.json")["identity"]
            and manifest["version"] == VERSION and manifest["status"] == "complete_candidate_freeze",
            "Candidate completion/manifest changed")
    rt.check_files(folder, manifest["files"])
    for record in [manifest["encoder"], manifest["heads"]["A"], manifest["heads"]["B"]]:
        require(manifest["files"].get(record["file"]) == record["sha256"], "Selected weight SHA differs from inventory")
    return manifest


def load_candidate(folder, device="cpu"):
    """Use per-task permitted inputs; this loader does not construct task masks."""
    folder = Path(folder).resolve()
    manifest = verify(folder)
    rt.check_sources(manifest["code_sha256"])
    info = manifest["encoder"]
    payload = torch.load(r.inside(folder, info["file"]), map_location="cpu", weights_only=True)
    encoder = enc.load_encoder_payload(payload, device)
    require(enc.encoder_digest(encoder) == info["digest"], "Candidate encoder tensor digest changed")
    heads = {}
    for task in ("A", "B"):
        head = manifest["heads"][task]
        saved = torch.load(r.inside(folder, head["file"]), map_location="cpu", weights_only=True)
        require(saved["task"] == task and saved["architecture"] == "statistics_neural"
                and saved["config_sha256"] == head["config_sha256"]
                and saved["completed_steps"] == head["completed_steps"]
                and saved["encoder_sha256"] == info["sha256"]
                and saved["encoder_digest"] == info["digest"], "A/B checkpoint binding changed")
        model = enc.FrozenHybridReadout(encoder, task, c.models_from_head(saved["head"]), True)
        model.head.load_state_dict(saved["head"], strict=True)
        require(all(bool(torch.isfinite(v).all()) for v in model.head.state_dict().values()), "Nonfinite retained head")
        heads[task] = model
    require(manifest["heads"]["C"]["branch"] == "history_relative_bias"
            and manifest["heads"]["C"]["checkpoint"] is None
            and manifest["heads"]["C"]["uses_shared_state"] is False, "Unexpected C selection")
    return c.RetainedABC(encoder, heads["A"], heads["B"], HistoryPriorReadout(encoder)).to(device).requires_grad_(False).eval()


def selected_tables(old_root, c_root):
    """Keep every registered row, including unqualified rows and empty scores."""
    selected = {}
    for name in ("transfer_per_vehicle.csv", "transfer_coverage.csv", "transfer_summary.csv"):
        rows = []
        for root, tasks, arm, stage in ((old_root, ("A", "B"), "statistics_neural", "final"),
                                        (c_root, ("C",), "prior_linear", "zero")):
            for row in r.read_csv(root / name):
                if row["task"] not in tasks or row["architecture"] != arm or row["stage"] != stage:
                    continue
                if "method" in row and row["method"] != "neural":
                    continue
                rows.append(dict(row, source_architecture=arm, source_stage=stage,
                    source_method=row.get("method", ""), architecture="frozen_candidate", stage="frozen_selection",
                    **({"method": "candidate"} if "method" in row else {}),
                    branch="history_relative_bias" if row["task"] == "C" else "statistics_neural_final",
                    newly_evaluated=False))
        require({row["task"] for row in rows} == {"A", "B", "C"}, "Missing complete ABC table: " + name)
        selected[name] = rows
    vehicle_keys = [(row["task"], row["vehicle_id"], row["track"], row["field"], row["scope"])
                    for row in selected["transfer_per_vehicle.csv"]]
    require(len(vehicle_keys) == len(set(vehicle_keys)), "Duplicate candidate vehicle/field rows")
    # Recompute the exact original variable-type then vehicle aggregation.
    typed = []
    for row in selected["transfer_per_vehicle.csv"]:
        item = dict(row)
        for key in ("common_qualified", "original_label_qualified"):
            require(item[key] in ("True", "False"), "Invalid qualification flag")
            item[key] = item[key] == "True"
        for key in ("common_windows", "common_elements"):
            item[key] = int(item[key])
        for key in ("mae", "rmse", "normalized_mae", "ndcg", "recall"):
            item[key] = None if item[key] == "" else float(item[key])
            require(item[key] is None or math.isfinite(item[key]), "Nonfinite inherited metric")
        typed.append(item)
    actual = {(row["task"], row["scope"], row["field"]): row for row in m.summarize(typed)}
    expected = {(row["task"], row["scope"], row["field"]): row for row in selected["transfer_summary.csv"]}
    require(len(expected) == len(selected["transfer_summary.csv"]) and actual.keys() == expected.keys(), "Summary keys differ")
    for key, row in actual.items():
        other = expected[key]
        require(row["vehicles_scored"] == int(other["vehicles_scored"]), "Inherited vehicle denominator differs")
        for metric in ("normalized_mae", "ndcg", "recall"):
            x, y = row[metric + "_vehicle_macro"], other[metric + "_vehicle_macro"]
            require((x is None and y == "") or (x is not None and y != "" and math.isclose(x, float(y), rel_tol=1e-10, abs_tol=1e-12)), "Inherited macro differs")
    return selected


def assert_C_anchor(root, encoder_info, digest):
    """Verify zero-head identity and paired full C rows, not just a printed flag."""
    saved = torch.load(root / "prior_linear_C/head_000000.pt", map_location="cpu", weights_only=True)
    require(saved["completed_steps"] == 0 and saved["task"] == "C" and saved["architecture"] == "prior_linear"
            and saved["config_sha256"] == digest and saved["encoder_sha256"] == encoder_info["encoder_sha256"]
            and saved["encoder_digest"] == encoder_info["encoder_digest"], "C zero checkpoint binding changed")
    require(bool((saved["head"]["output.weight"] == 0).all()) and float(saved["head"]["offset"]) == 0., "C zero residual changed")
    rows = [row for row in r.read_csv(root / "transfer_per_vehicle.csv")
            if row["architecture"] == "prior_linear" and row["stage"] == "zero" and row["scope"] == "shared_statistical"]
    key = lambda row: (row["vehicle_id"], row["task"], row["track"], row["field"], row["scope"])
    predicted = {key(row): row for row in rows if row["method"] == "neural"}
    reference = {key(row): row for row in rows if row["method"] == "history_relative_bias"}
    require(predicted and predicted.keys() == reference.keys(), "C reference coverage differs")
    for identity, row in predicted.items():
        require(all(row[k] == reference[identity][k] for k in ("original_label_qualified", "common_qualified", "common_windows", "common_elements", "ndcg", "recall")), "C zero/prior paired rows differ")


def budget(folder, job, phase, selected):
    rows = r.read_csv(folder / (job["architecture"] + "_" + job["task"]) / "training_log.csv")
    steps = job["completed_optimizer_updates"]
    require([int(row["step"]) for row in rows] == list(range(1, steps + 1)), "Incomplete source update log")
    return dict(phase=phase, architecture=job["architecture"], task=job["task"], selected_for_candidate=selected,
        completed_optimizer_updates=steps, encoder_updates=0,
        real_supervision_elements=sum(int(row["real_supervision_elements"]) for row in rows),
        effective_entity_patch_tokens=sum(int(row["effective_entity_patch_tokens"]) for row in rows),
        source_window_presentations=sum(sum(json.loads(row["source_window_presentations_by_vehicle"]).values()) for row in rows),
        train_seconds_excluding_validation=job["train_seconds_excluding_validation"])


def create(args):
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    out, code = args.output_dir, Path(__file__).resolve().parent
    protected = [value if value.is_dir() else value.parent for key, value in vars(args).items()
                 if isinstance(value, Path) and key != "output_dir"] + [code]
    require(all(out != path and out not in path.parents and path not in out.parents for path in protected), "Output overlaps protected input/code")
    # Existing preflights authenticate data/source provenance; no optimizer or

    args.device = "cpu"
    print("Checking completed data, source manifests, immutable runs and checkpoints...", flush=True)
    old = control.completed_input(args.ridge_shared_dir, "ridge_shared", campaign.prior.STATUS)
    current = control.completed_input(args.c_structure_dir, "c_structure", campaign.STATUS)
    require(old["config_sha256"] == args.expected_ridge_config and current["config_sha256"] == args.expected_c_config,
            "Completed run is not the explicitly selected configuration")
    ctx = rt.preflight(args, require_abc=True)
    pretrain, previous, ridge, _ = campaign.prior.check_inputs(ctx, args)
    info, _, heads = campaign.retained_inputs(ctx, args, old)
    for label, root in (("pretrain", args.pretrain_dir), ("transfer", args.transfer_dir), ("ridge", args.ridge_dir)):
        require(old["config"][label + "_report_sha256"] == f.sha256(root / (label + "_run_report.json")), "Original upstream run reference differs")
    origin = next(job for job in pretrain["jobs"] if job["architecture"] == "hierarchical")
    base = torch.load(r.inside(args.pretrain_dir, origin["encoder_file"]), map_location="cpu", weights_only=True)
    require(enc.encoder_digest(enc.load_encoder_payload(enc.export_payload(base))) == info["encoder_digest"], "Frozen encoder is not the cited pretrained state")
    require(current["config"]["original_report_sha256"] == f.sha256(args.ridge_shared_dir / "ridge_shared_run_report.json")
            and current["config"]["original_config_sha256"] == old["config_sha256"]
            and current["config"]["encoder_sha256"] == info["encoder_sha256"]
            and current["retained_AB_sha256"] == {t: heads[t]["sha256"] for t in ("A", "B")}
            and all(current["config"][k] == old["config"][k] for k in control.BINDINGS + control.RUNTIME), "C/AB provenance differs")
    old_bundle = b.read_json(args.c_structure_dir / "bundle_manifest.json")
    require(old_bundle["primary_C_variant"] == current["primary_C_variant"] == "prior_contrast"
            and old_bundle["encoder"]["sha256"] == info["encoder_sha256"], "Original C bundle identity differs")
    for task in ("A", "B"):
        record = old_bundle["heads"][task]
        require(record["sha256"] == heads[task]["sha256"] and f.sha256(r.inside(args.c_structure_dir, record["file"])) == heads[task]["sha256"], "Retained A/B bytes differ")
    assert_C_anchor(args.c_structure_dir, info, current["config_sha256"])
    tables = selected_tables(args.ridge_shared_dir, args.c_structure_dir)
    costs = [budget(root, job, phase, phase == "ridge_shared" and job["architecture"] == "statistics_neural" and job["task"] in ("A", "B"))
             for root, report, phase in ((args.ridge_shared_dir, old, "ridge_shared"), (args.c_structure_dir, current, "c_structure")) for job in report["jobs"]]
    costs.append(dict(phase="selected_C_history_prior", architecture="deterministic_history_prior", task="C", selected_for_candidate=True,
        completed_optimizer_updates=0, encoder_updates=0, real_supervision_elements=0, effective_entity_patch_tokens=0,
        source_window_presentations=0, train_seconds_excluding_validation=0))
    plan = {}

    def add(source, destination, expected=None):
        require(source.is_file(), "Missing evidence: " + str(source))
        value = dict(source=str(source), sha256=f.sha256(source))
        require(expected is None or value["sha256"] == expected, "Evidence SHA changed: " + str(source))
        require(destination not in plan or plan[destination] == value, "Conflicting evidence destination")
        plan[destination] = value

    # Preserve BOTH full experiments, including rejected heads and all per-car

    for label, root, report, prefix in (("ridge_shared", args.ridge_shared_dir, old, "ridge_shared"),
                                       ("c_structure", args.c_structure_dir, current, "c_structure")):
        for name, sha in report["files"].items():
            add(r.inside(root, name), "evidence/" + label + "/" + name, sha)
        for name in (prefix + "_run_report.json", "completion_state.json"):
            add(root / name, "evidence/" + label + "/" + name)
    code_hashes = {}
    for report in (ctx.SUPERVISED_report, pretrain, previous, ridge, old, current):
        for name, sha in report["config"]["code_sha256"].items():
            require(name not in code_hashes or code_hashes[name] == sha, "Historical code versions conflict: " + name)
            code_hashes[name] = sha
    code_hashes[Path(__file__).name] = f.sha256(Path(__file__))
    for name, sha in code_hashes.items():
        add(source_path(name), "code/" + name, sha)
    for label, root, report in (("pretrain", args.pretrain_dir, pretrain), ("transfer", args.transfer_dir, previous), ("ridge", args.ridge_dir, ridge)):
        add(root / (label + "_run_report.json"), "provenance/" + label + "/" + label + "_run_report.json")
        add(root / "completion_state.json", "provenance/" + label + "/completion_state.json")
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".csv", ".txt"} and not path.name.endswith("_failure.json"):
                relative = path.relative_to(root).as_posix()
                add(path, "provenance/" + label + "/" + relative, report["files"].get(relative))
    for name in ("run_report.json", "training_config.json", "source_manifest.json", "source_manifest_state.json", "training_log.csv", "validation_summary.csv", "validation_per_vehicle.csv", "validation_coverage.csv"):
        add(args.supervised_dir / name, "provenance/supervised/" + name)
    add(args.scaler_file, "protocol/source_scaler.json", old["config"]["scaler_sha256"])
    add(args.input_validation_file, "protocol/input_validation.json", old["config"]["input_validation_sha256"])
    for name in ("run_manifest.json", "prepare_status.json", "protocol_used.json", "metadata_used.csv", "source_inventory.json"):
        add(args.data_dir / name, "protocol/preprocess/" + name)
    for name in ("baseline_run_report.json", "task_qualification.csv", "index_state.json"):
        add(args.baseline_dir / name, "protocol/baseline/" + name)
    add(r.inside(args.ridge_shared_dir, info["encoder_file"]), "model/encoder.pt", info["encoder_sha256"])
    frozen_heads = {}
    for task in ("A", "B"):
        add(r.inside(args.ridge_shared_dir, heads[task]["file"]), "model/" + task + "/head.pt", heads[task]["sha256"])
        frozen_heads[task] = dict(file="model/" + task + "/head.pt", sha256=heads[task]["sha256"], config_sha256=heads[task]["config_sha256"],
            completed_steps=heads[task]["saved"]["completed_steps"], branch="statistics_neural_final", uses_shared_state=True)
    frozen_heads["C"] = dict(branch="history_relative_bias", checkpoint=None, completed_steps=0, uses_shared_state=False,
        implementation="code/c_ranker.py:history_prior", zero_checkpoint_evidence="evidence/c_structure/prior_linear_C/head_000000.pt")
    identity = b.canonical_hash(dict(version=VERSION, plan=plan, selection=frozen_heads))
    out.mkdir(parents=True, exist_ok=True)
    with f.prepare_lock(out):
        state_path = out / "freeze_state.json"
        if state_path.exists():
            require(args.resume and b.read_json(state_path)["identity"] == identity, "Freeze inputs changed or --resume missing")
            if (out / "freeze_completion.json").exists():
                return verify(out)
        else:
            require(not any(path.name != ".prepare.lock" for path in out.iterdir()), "Nonempty output is not this freeze")
            f.atomic_json(state_path, dict(version=VERSION, identity=identity, plan=plan))
        print(f"Copying/verifying {len(plan)} evidence files; no training or evaluation...", flush=True)
        for destination, record in plan.items():
            campaign.copy_bound(Path(record["source"]), r.inside(out, destination), record["sha256"])
        for original, rows in tables.items():
            campaign.train.atomic_csv(out / original.replace("transfer_", "candidate_"), rows)
        campaign.train.atomic_csv(out / "training_budgets.csv", costs)
        manifest = dict(version=VERSION, status="complete_candidate_freeze", identity=identity,
            selection="new_exploratory_selection_after_development;original_C_primary_prior_contrast_final_unchanged",
            encoder=dict(file="model/encoder.pt", sha256=info["encoder_sha256"], digest=info["encoder_digest"],
                         state="frozen_hierarchical_D64_plus_uncompressed_statistics"), heads=frozen_heads, code_sha256=code_hashes,
            input_protocol=dict(permitted_keys=sorted(campaign.n.INPUT_KEYS), settings=ctx.settings,
                fields=list(campaign.n.FIELDS), channels=campaign.n.CHANNELS, flags=campaign.n.FLAGS,
                split=ctx.scaler["split"], training_settings=old["config"]["settings"],
                source_Ridge_budget=old["source_Ridge_prior_budget"], pretraining_settings=pretrain["config"]["settings"],
                pretraining_jobs=pretrain["jobs"], feature_normalization="source_A_Ridge_field_mean_and_scale"),
            new_optimizer_updates=0, new_evaluation=False, confirmatory_result=False,
            C_learned_representation_gain_claimed=False, raw_data_or_tensor_cache_copied=False,
            full_historical_GPU_cost_known=False, source_runs={"ridge_shared": old["config_sha256"], "c_structure": current["config_sha256"]})
        manifest["files"] = {path.relative_to(out).as_posix(): f.sha256(path) for path in sorted(out.rglob("*"))
            if path.is_file() and path.name not in {"candidate_manifest.json", "freeze_completion.json", ".prepare.lock"} and not path.name.endswith(".tmp")}
        f.atomic_json(out / "candidate_manifest.json", manifest)
        f.atomic_json(out / "freeze_completion.json", dict(manifest_sha256=f.sha256(out / "candidate_manifest.json"), identity=identity))
        verify(out)
        return manifest


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    modes = result.add_subparsers(dest="mode", required=True)
    create_parser = modes.add_parser("create", help="Read-only source checks and resumable evidence copy")
    for name in ("data-dir", "scaler-file", "input-validation-file", "baseline-dir", "supervised-dir", "pretrain-dir", "transfer-dir", "ridge-dir", "ridge-shared-dir", "c-structure-dir", "output-dir"):
        create_parser.add_argument("--" + name, type=Path, required=True)
    create_parser.add_argument("--resume", action="store_true")
    create_parser.add_argument("--expected-ridge-config", required=True, help="SHA256 of the explicitly selected Ridge-shared configuration")
    create_parser.add_argument("--expected-c-config", required=True, help="SHA256 of the original completed C experiment configuration")
    modes.add_parser("verify", help="Verify copied evidence without the original input directories").add_argument("--candidate-dir", type=Path, required=True)
    return result


if __name__ == "__main__":
    cli = parser()
    try:
        args = cli.parse_args()
        result = create(args) if args.mode == "create" else verify(args.candidate_dir)
        print("CANDIDATE_FREEZE_ROBUSTNESS\nstatus=" + result["status"] + "\nencoder_sha256=" + result["encoder"]["sha256"])
        for task in ("A", "B"):
            print(task + "_head_sha256=" + result["heads"][task]["sha256"])
        print("C_branch=history_relative_bias;C_checkpoint=none;new_updates=0\nEND_CANDIDATE_FREEZE")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError) as exc:
        cli.exit(1, f"Candidate freeze stopped; original inputs preserved: {type(exc).__name__}: {exc}\n")
