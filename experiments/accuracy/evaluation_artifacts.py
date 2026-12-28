"""Evaluation artifacts."""
import sys
from coral_paths import source_path
sys.dont_write_bytecode = True

import math
from importlib.metadata import version
from pathlib import Path

import torch

import compare_abc as abc
import freeze_encoder_results as decay_gating_archive
import experiment_inputs as experiment
import evaluate_calibration
import series_baselines as series
import series_models

b, d, f, r, require = abc.b, abc.d, abc.f, abc.r, abc.require
TASKS = ("A", "B", "C")
TRACK = {"A": "point30_remove", "B": "H300", "C": "H300"}
SEEDS = (17, 29, 43)
SEED_MODELS = tuple(f"decay_gating_seed{seed}" for seed in SEEDS)
SERIES_METHODS = {
    "A": series_models.IMPUTERS,
    "B": series_models.FORECASTERS,
    "C": ("patchtst_voltage_rank", "itransformer_voltage_rank"),
}
PRIMARY_METRIC = {"A": "normalized_mae", "B": "normalized_mae", "C": "ndcg"}


def statistical_methods(task):
    if task == "C":
        return b.RANK_METHODS
    return b.REGRESSION_METHODS[:-1] if task == "A" else b.REGRESSION_METHODS


class FileBindings:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        require(path.is_file(), f"Missing frozen file: {path}")
        if key not in self.files:
            self.files[key] = f.sha256(path)
        require(expected is None or self.files[key] == expected, f"Frozen SHA differs: {path}")
        return key

    def signed(self, root, report, relative):
        require(relative in report["files"], f"{relative} is absent from the completion manifest: {root}")
        return self.bind(r.inside(root, relative), report["files"][relative])

    def completed(self, directory, prefix=None, status=None):
        root = Path(directory).resolve()
        marker_path = Path(self.bind(root / "completion_state.json"))
        marker = b.read_json(marker_path)
        if prefix is None:
            reports = [p for p in root.glob("*_run_report.json") if f.sha256(p) == marker["report_sha256"]]
            require(len(reports) == 1, f"Expected one report registered by the decay_gating completion marker: {root}")
            prefix = reports[0].name.removesuffix("_run_report.json")
        path = Path(self.bind(root / f"{prefix}_run_report.json", marker["report_sha256"]))
        report = b.read_json(path)
        config = b.read_json(Path(self.bind(root / f"{prefix}_config.json")))
        require(report["config"] == config and b.canonical_hash(config) == report["config_sha256"]
                == marker["config_sha256"] and report["files"] == marker["files"],
                f"Completion metadata differs: {root}")
        require(report["status"].startswith("complete_") and (status is None or report["status"] == status),
                f"Expected a completed training or validation run: {root}")
        return root, report

    def code(self, config):
        root = Path(abc.__file__).resolve().parent
        local = {Path(module.__file__).name: Path(module.__file__) for module in (series, series_models)}
        for name, digest in config["code_sha256"].items():
            require(Path(name).name == name and name.endswith(".py"), f"Invalid code dependency: {name}")
            self.bind(source_path(name), digest)


def context_bindings(ctx):
    return {
        "SUPERVISED_report_sha256": f.sha256(ctx.supervised_dir / "run_report.json"),
        "source_manifest_sha256": ctx.SUPERVISED_report["source_manifest_sha256"],
        "scaler_sha256": f.sha256(ctx.scaler_file),
        "input_validation_sha256": f.sha256(ctx.input_validation_file),
        "index_sha256": ctx.index["sha256"],
    }


def development_only(report, expected):
    cfg = report["config"]
    require(all(cfg.get(key) == val for key, val in expected.items()),
            "Run uses a different SUPERVISED source manifest, scale, input validation or window index")
    require(cfg.get("target_used") is False and report.get("target_used") is False,
            "Run must record target_used=false")
    require(cfg.get("training_roles", ["source"]) in ([], ["source"])
            and cfg.get("evaluation_roles", ["validation"]) == ["validation"],
            "Model training or selection roles differ")


def legacy_jobs(directory, expected, files):
    root, report = files.completed(directory, abc.PREFIX, abc.STATUS)
    cfg = report["config"]
    development_only(report, expected)
    files.code(cfg)
    require(cfg["version"] == abc.VERSION and set(cfg["models"]) == set(abc.METHODS)
            and cfg["tasks"] == list(TASKS) and cfg["scope"] == abc.SCOPE
            and cfg["protocol"] == "point30_remove_L300_H300"
            and cfg["fixed_final_selection"] and report["full_development_cohort"],
            "The complete baseline grid is required")
    recipe_rows = r.read_csv(Path(files.signed(root, report, "source_fit.csv")))
    table = files.signed(root, report, "per_vehicle_fields.csv")
    jobs = {task: {} for task in TASKS}
    batch_size = cfg["baseline_options"]["eval_batch_size"]
    for task in TASKS:
        for name in abc.METHODS:
            rows = [row for row in recipe_rows if row["task"] == task and row["method"] == name]
            require(rows, f"Missing source fits: {task}/{name}")
            if name in abc.models.TABULAR:
                weights = {}
                for row in rows:
                    field = row["field"]
                    require(field not in weights, f"Duplicate source fit: {task}/{name}/{field}")
                    prefix = f"{task}/tabular/{field}/{name}"
                    path = files.signed(root, report, prefix + ".joblib")
                    state = b.read_json(Path(files.signed(root, report, prefix + ".json")))
                    require(state["files"] == {Path(path).name: files.files[path]}
                            and state["token"] == report["config_sha256"]
                            and (state["record"]["task"], state["record"]["method"], state["record"]["field"])
                            == (task, name, field), f"Changed tabular fit lineage: {task}/{name}/{field}")
                    weights[field] = path
                jobs[task][name] = dict(kind="tabular", weights=weights, batch_size=batch_size)
            else:
                prefix = f"{task}/neural/{name}"
                state = b.read_json(Path(files.signed(root, report, prefix + "/state.json")))
                step = cfg["baseline_options"]["neural_steps"]
                checkpoint = f"step_{step:06d}.pt"
                path = files.signed(root, report, f"{prefix}/{checkpoint}")
                require(state["files"] == {checkpoint: files.files[path]} and state["step"] == step
                        and state["token"] == report["config_sha256"]
                        and (state["task"], state["method"]) == (task, name),
                        f"Changed neural fit lineage: {task}/{name}")
                jobs[task][name] = dict(kind="legacy_neural", checkpoint=path, method=name, batch_size=batch_size)
    return jobs, table, dict(directory=str(root), hyperparameters=cfg["baseline_options"],
                             training_libraries=cfg["libraries"], source_fit_table=str(root / "source_fit.csv"),
                             config_sha256=report["config_sha256"])


def series_jobs(directory, expected, files):
    root, report = files.completed(directory, series.PREFIX, series.STATUS)
    cfg = report["config"]
    files.code(cfg)
    development_only(report, expected)
    require(cfg["version"] == "CORAL-series-baselines" and cfg["validation_scope"] == abc.SCOPE
            and cfg["source_protocol"] == "SUPERVISED" and cfg["c_rule"] == "negative_B_cell_voltage_at_H300",
            f"Unexpected SERIES evaluation protocol: {root}")
    selection = b.read_json(Path(files.signed(root, report, "frozen_models.json")))
    require(selection["config_sha256"] == report["config_sha256"], "Changed SERIES selection file")
    opts = cfg["options"]
    checkpoints = {row["method"]: row for row in selection["checkpoints"]}
    require(len(checkpoints) == len(selection["checkpoints"]) and set(checkpoints) == set(opts["models"]),
            "SERIES selected model grid does not match the run configuration")
    models, expected_evals = {}, {}
    for method, row in checkpoints.items():
        task = "A" if method in SERIES_METHODS["A"] else "B"
        expected_evals[task, method] = row["sha256"]
        caps = [opts[k] for k in ("max_cells", "max_probes", "max_motors")]
        if method == series.OPTIONAL:
            require(row["train_task"] == "external_zero_shot" and row["updates"] == 0
                    and cfg["external_weights"] and row["sha256"] == b.canonical_hash(cfg["external_weights"]),
                    "Invalid SERIES zero-shot lineage")
            for name, digest in cfg["external_weights"].items():
                files.bind(r.inside(Path(row["checkpoint"]).resolve(), name), digest)
            models[task, method] = dict(kind="bolt", checkpoint=row["checkpoint"], capacities=caps,
                                        provenance=cfg["external_pretraining"], batch_size=opts["eval_batch_size"])
            continue
        require(method in series.REQUIRED and row["train_task"] == task, "Unexpected SERIES fitting task")
        folder = f"{method}/trial_{row['trial']}/fit"
        filename = f"step_{row['updates']}.pt"
        require(Path(row["checkpoint"]).as_posix() == f"{folder}/{filename}", f"Wrong SERIES checkpoint: {method}")
        path = files.signed(root, report, f"{folder}/{filename}")
        state = b.read_json(Path(files.signed(root, report, folder + "/state.json")))
        require(files.files[path] == row["sha256"] and state["files"] == {filename: row["sha256"]}
                and state["step"] == row["updates"] and state["token"]
                == b.canonical_hash([report["config_sha256"], method, row["trial"]]),
                f"SERIES winning trial does not match its checkpoint: {method}")
        spec = dict(kind="series", method=method, checkpoint=path, width=row["width"], capacities=caps,
                    batch_size=opts["eval_batch_size"])
        models[task, method] = spec
        if method in ("patchtst", "itransformer"):
            rank = method + "_voltage_rank"
            expected_evals["C", rank] = row["sha256"]
            models["C", rank] = spec
    evaluations = selection["evaluations"]
    require(len(evaluations) == len(expected_evals) and
            {(row["task"], row["method"]): row["model_sha256"] for row in evaluations} == expected_evals,
            f"Incomplete SERIES validation or B/C linkage: {root}")
    table = files.signed(root, report, "per_vehicle_fields.csv")
    return models, table, dict(directory=str(root), selected=selection, options=opts,
                               config_sha256=report["config_sha256"], training_libraries=cfg["libraries"])


def validation_grid(ctx):
    """Frozen validation coverage, with vehicle/field rows kept even when unqualified."""
    path = ctx.supervised_dir / "validation_per_vehicle.csv"
    return {(row["vehicle_id"], row["task"], row["field"]): row for row in r.read_csv(path)
            if row["architecture"] == "hierarchical" and row["checkpoint_selection"] == "fixed_final"
            and row["scope"] == abc.SCOPE and row["method"] == "neural"}


def validation_scores(table, pairs, expected_grid):
    """Verify coverage and recompute scores using the original field-to-vehicle pooling."""
    per_pair = {pair: [] for pair in pairs}
    for row in r.read_csv(Path(table)):
        pair = row["task"], row["method"]
        if row["scope"] == abc.SCOPE and pair in per_pair:
            per_pair[pair].append(row)
    values = {}
    for (task, method), rows in per_pair.items():
        keys = [(row["vehicle_id"], task, row["field"]) for row in rows]
        require(len(keys) == len(set(keys)) and set(keys) == {key for key in expected_grid if key[1] == task},
                f"Validation vehicle/field grid differs for {task}/{method}")
        for key, row in zip(keys, rows):
            original = expected_grid[key]
            require(all(int(row[col]) == int(original[col]) for col in r.DENOMINATORS)
                    and all(f.truth(row[col]) == f.truth(original[col])
                            for col in ("original_label_qualified", "common_qualified")),
                    f"Validation denominator differs for {task}/{method}/{row['vehicle_id']}/{row['field']}")
        numerical = [dict(row, common_qualified=f.truth(row["common_qualified"]),
                          common_windows=int(row["common_windows"]), common_elements=int(row["common_elements"]),
                          **{key: float(row[key]) if row[key] else None
                             for key in ("normalized_mae", "mae", "rmse", "ndcg", "recall")})
                     for row in rows]
        overall = next((row for row in abc.m.summarize(numerical) if row["field"] == abc.OVERALL), None)
        require(overall is not None, f"Validation has no qualified score for {task}/{method}")
        score = overall[PRIMARY_METRIC[task] + "_vehicle_macro"]
        require(score is not None and math.isfinite(score), f"Invalid validation score for {task}/{method}")
        values[task, method] = score
    return values


def decay_gating_jobs(directory, expected, files):

    root, top = files.completed(directory, "decay_gating_seeds", "complete_decay_gating_abc_seeds")
    require(top == experiment.decay_gating_inputs(root), "Changed decay_gating multiseed report")
    config = top["config"]
    development_only(top, expected)
    files.code(config)
    items, references = {}, {}
    for seed in SEEDS:
        record, rows, run = decay_gating_archive.model_lineage(root, top, seed)
        prefix = "fixed_width_pair" if seed == 17 else "decay_gating"
        directory, child = files.completed(record["directory"], prefix, run["status"])
        require(child == run, f"decay_gating seed {seed} report changed")
        for name in record["files"]:
            files.signed(directory, child, name)
        for name in ("encoder", "heads"):
            files.bind(Path(record["branch_directory"]) / (name + ".pt"), record[name + "_sha256"])
        key = f"decay_gating_seed{seed}"
        items[key] = dict(record=record, config=config)
        references[key] = rows
    return items, references


def restore_decay_gating(spec, device):
    return evaluate_calibration.load_model(spec["config"], spec["record"], str(device))


def runtime_dependencies(jobs):
    packages = set(abc.library_versions(abc.METHODS))
    kinds = {job["kind"] for methods in jobs.values() for job in methods.values()}
    if "series" in kinds:
        packages.add("pypots")
    if "bolt" in kinds:
        packages.update(("chronos-forecasting", "transformers", "safetensors"))
    return {package: version("scikit-learn" if package == "sklearn" else package) for package in sorted(packages)}


def restore_baselines(jobs, task, ctx, steps):
    import joblib

    tabular, neural = {}, {}
    for name, spec in jobs.items():
        kind = spec["kind"]
        if kind == "tabular":
            tabular[name] = {field: joblib.load(path) for field, path in spec["weights"].items()}
        elif kind == "bolt":
            model = series_models.BoltForecast(Path(spec["checkpoint"]), ctx.device,
                                           series_models.Interface(*spec["capacities"]))
            neural[name] = model.eval()
        else:
            if kind == "series":
                interface = series_models.Interface(*spec["capacities"])
                model = series_models.SeriesModel(spec["method"], steps, interface, spec["width"])
            else:
                model = abc.models.SequenceModel(spec["method"], task, steps)
            saved = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            if kind == "series" and task == "C":
                model = series_models.RankVoltage(model)
            neural[name] = model.to(ctx.device).requires_grad_(False).eval()
    return tabular, neural
