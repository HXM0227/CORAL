"""Experiment inputs."""
import sys
sys.dont_write_bytecode = True

import csv
import json
import os
import platform
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import random_frozen_control as control
import shared_runtime as rt

b, f, require = rt.b, rt.f, rt.require
TASKS = ("A", "B", "C")
SEEDS = (17, 29, 43)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_rows(path, rows, columns):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
                             if isinstance(value, (dict, list)) else value for k, value in row.items()})
    os.replace(temporary, path)


def write_brief(out, lines):
    path = out / "summary_report.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def report_at(root, prefix, status):
    """Verify the completed run, then callers hash each consumed artifact separately."""
    report_file = root / (prefix + "_run_report.json")
    marker = b.read_json(root / "completion_state.json")
    report = b.read_json(report_file)
    config = b.read_json(root / (prefix + "_config.json"))
    require(f.sha256(report_file) == marker["report_sha256"]
            and report["status"] == status and report["target_used"] is False
            and report["config"] == config and marker["files"] == report["files"]
            and marker["config_sha256"] == b.canonical_hash(config) == report["config_sha256"],
            "Completed run identity differs: " + str(root))
    return report


def artifact(root, report, name, expected=None):
    digest = report["files"][name]
    require(expected is None or digest == expected, "Conflicting SHA for " + name)
    rt.check_files(root, {name: digest})
    return root / name


def decay_gating_inputs(root):
    report = report_at(root, "decay_gating_seeds", "complete_decay_gating_abc_seeds")
    c = report["config"]
    require(c["version"] == "CORAL-decay_gating-multiseed-1" and c["encoder_version"] == "decay_gating"
            and c["variants"] == ["fixed12"] and c["seeds"] == list(SEEDS)
            and c["settings"]["steps"] == 16000
            and c["inference_batch_size"] == c["settings"]["batch_size"] == 32
            and c["inventory"]["all_source_vehicles_selected"] and c["full_development_validation"]
            and c["training_roles"] == ["source"] and c["evaluation_roles"] == ["validation"]
            and c["evaluation_scope"] == "shared_statistical" and c["selection"] == "fixed_final"
            and report["seed17_reused"] and set(report["exports"]) == {str(s) for s in SEEDS},
            "Expected the completed fixed12 decay_gating development experiment")
    control.check_code(c)
    return report


def data_bindings(c):
    data, base, supervised = (Path(c[k]).resolve() for k in ("data_dir", "baseline_dir", "supervised_dir"))
    scaler_path, validation = (Path(c[k]).resolve() for k in ("scaler_file", "input_validation_file"))
    rt.check_files(supervised, {"run_report.json": c["SUPERVISED_report_sha256"],
                         "source_manifest.json": c["source_manifest_sha256"]})
    historical = b.read_json(supervised / "run_report.json")["config"]
    rt.check_files(base, {"task_qualification.csv": historical["qualification_sha256"],
                          "baseline_run_report.json": historical["QUALIFICATION_report_sha256"]})
    qualification = b.read_json(base / "baseline_run_report.json")
    rt.check_files(data, {"run_manifest.json": qualification["config"]["run_manifest_sha256"]})
    prepared = b.read_json(data / "run_manifest.json")
    require(f.sha256(scaler_path) == historical["scaler_sha256"] == c["scaler_sha256"]
            and f.sha256(validation) == historical["input_validation_sha256"] == c["input_validation_sha256"]
            and historical["index_sha256"] == c["index_sha256"], "Frozen SUPERVISED input binding changed")
    scaler = b.read_json(scaler_path)
    split = scaler["split"]
    roles = {car: role for role in ("source", "validation", "target") for car in split[role]}
    require(split["scope"] == "development" and len(roles) == sum(len(split[r]) for r in ("source", "validation", "target"))
            and all(set(split[role]) == set(c["inventory"][role + "_vehicles"]) for role in ("source", "validation"))
            and scaler["target_statistics_used"] is False, "Role lists differ from decay_gating")
    rt.check_files(data, {"metadata_used.csv": scaler["metadata_sha256"], "protocol_used.json": scaler["protocol_sha256"]})
    return SimpleNamespace(data=data, base=base, scaler_path=scaler_path, validation=validation,
                           raw_dir=Path(prepared["settings"]["input_dir"]), prepared=prepared,
                           scaler=scaler, roles=roles, split=split, historical=historical)


def separate_output(out, inputs):
    for path in inputs:
        path = Path(path).resolve()
        require(out != path and out not in path.parents and path not in out.parents,
                "Output overlaps a protected input: " + str(path))


def configuration(root, c, stage, modules):
    return dict(stage=stage, multiseed_dir=str(root), decay_gating_report_sha256=f.sha256(root / "decay_gating_seeds_run_report.json"),
                frozen_inputs={k: c[k] for k in control.BINDINGS},
                code_sha256={p.name: f.sha256(p) for p in [Path(__file__), *(Path(m.__file__) for m in modules)]},
                python=platform.python_version(), numpy=rt.np.__version__, torch=str(rt.torch.__version__),
                pandas=f.pd.__version__, scope="development", target_used=False)


@contextmanager
def run_folder(args, config, data):
    stage = config["stage"]
    ctx = SimpleNamespace(output_dir=args.output_dir.resolve(), data_dir=data)
    with rt.run_directory(ctx, args, config, stage) as out:
        try:
            done = rt.read_completed(out, stage, b.canonical_hash(config), "complete_" + stage)
            yield out, done
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, stage, exc)
            raise


def finish(out, config, **extra):
    stage = config["stage"]
    rt.write_completed(out, stage, dict(status="complete_" + stage, config=config,
                       config_sha256=b.canonical_hash(config), target_used=False, **extra))
