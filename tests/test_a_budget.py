#!/usr/bin/env python3
"""Test a budget."""


import sys
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import io
import re
import sqlite3
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import train_component_hierarchy as parent

base, hierarchy, budget, validation = parent.base, parent.hierarchy, parent.budget, parent.validation
f, b, r, rt, st = parent.f, parent.b, parent.r, parent.rt, parent.st
train, transfer, control, require = parent.train, parent.transfer, parent.control, parent.require
VERSION, PREFIX, STATUS = "CORAL-H2res-A-budget", "a_budget", "complete_A_budget_pilot"
LABEL = "H2res_P_long"


@contextlib.contextmanager
def checking(message):
    """Unknown-duration checks have a heartbeat, never a fabricated percentage."""
    stop = threading.Event()
    print("[CHECK] " + message + " (verifying; percentage unavailable)", flush=True)
    def heartbeat():
        while not stop.wait(15):
            print("[CHECK] " + message + " ... still verifying", flush=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


class Progress:
    """Counts work units, not elapsed-time fraction. Observes existing log output."""
    def __init__(self, pretrain, head, vehicles, stream=None):
        self.stream = stream or sys.stdout
        self.limits = dict(pretrain=pretrain, head=head, validation=vehicles, finalize=1)
        self.done = dict.fromkeys(self.limits, 0)
        self.pending = ""

    def update(self, phase, count, detail=""):
        require(0 <= count <= self.limits[phase], "Progress outside planned work")
        self.done[phase] = max(self.done[phase], count)
        total, done = sum(self.limits.values()), sum(self.done.values())
        fraction = done / total
        filled = int(fraction * 24)
        # Never round incomplete work up to 100%.
        percent = 100. if done == total else min(99.99, fraction * 100)
        line = (f"GLOBAL [{'#'*filled}{'-'*(24-filled)}] {percent:6.2f}% {done}/{total} | "
                f"{phase} {100*self.done[phase]/self.limits[phase]:6.2f}% "
                f"{self.done[phase]}/{self.limits[phase]} {detail}")
        self.stream.write(line + "\n")
        self.stream.flush()

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            phase = ("pretrain" if "joint pretrain " in line else "head" if "frozen head " in line
                     else "validation" if " final validation " in line else None)
            match = re.search(r" (\d+)/(\d+)(?: |$)", line)
            if phase and match:
                require(int(match[2]) == self.limits[phase], "Logged stage size changed")
                self.update(phase, int(match[1]), line[match.end():])
            elif line:
                self.stream.write(line + "\n")
                self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()


def parent_run(args):
    root = args.hierarchy_dir.resolve()
    cfg = b.read_json(root / "component_hierarchy_config.json")
    control.check_code(cfg)
    report = rt.read_completed(root, parent.PREFIX, b.canonical_hash(cfg), parent.STATUS, repair_status=False)
    require(report is not None and report["config"] == cfg, "A completed hierarchy run is required")
    inputs = {k: Path(value).resolve() for k, value in cfg["inputs"].items()}
    out = args.output_dir.resolve()
    protected = [root, Path(__file__).resolve().parent] + [p if p.is_dir() else p.parent for p in inputs.values()]
    require(all(out != p and out not in p.parents and p not in out.parents for p in protected), "Output overlaps code/input")
    inherited = SimpleNamespace(**dict(inputs, output_dir=out, resume=args.resume,
        device=args.device or cfg["device"], steps=cfg["settings"]["steps"]))
    ctx = rt.preflight(inherited)
    old = b.read_json(inherited.pretrain_dir / "pretrain_run_report.json")
    require(f.sha256(inherited.pretrain_dir / "pretrain_run_report.json") == cfg["original_pretrain_report_sha256"],
            "Original pretraining report changed")
    require(old["config"]["settings"] == cfg["pretraining_settings"] and
            b.canonical_hash(old["source_pool"]) == old["source_pool_sha256"] == cfg["source_pool_sha256"], "Source pool/settings changed")
    require(cfg["settings"]["seed"] == old["config"]["settings"]["seed"] == 17 and cfg["settings"]["width"] == 64,
            "Expected seed17/D64")
    plan = b.read_json(root / "pilot_selection.json")
    require(b.canonical_hash(plan) == cfg["selection_sha256"], "Pilot selection changed")
    require(plan["tasks"]["A"] and all(ctx.roles[v] == "validation" for v in plan["tasks"]["A"]), "Invalid A pilot roles")
    # Recompute selection from the original read-only index. No model forwards.
    with contextlib.closing(sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro", uri=True)) as connection:
        expected = validation.selection(ctx, connection, plan["vehicle_limit"], plan["window_limit"], plan["minimum_windows"], plan["minimum_blocks"])
    require(expected == plan, "Original fixed pilot selection differs")
    entries = {}
    for label, folder in (("H2res_P", root / "H2res/P"), ("H2_R", root / "H2abs/R"),
                          ("H1_P", inherited.typed_dir / "hierarchical/P")):
        entry = next(e for e in report["jobs"] if e["label"] == label and e["job"]["task"] == "A")
        job = entry["job"]
        task_folder = folder / "statistics_neural_A"
        require(job["architecture"] == "statistics_neural" and f.sha256(task_folder / job["head_checkpoint"]) == job["head_checkpoint_sha256"],
                "Reference A checkpoint changed")
        checked = transfer.verify_validation(task_folder, job["evaluations"]["final"], ctx.archives)
        require(checked["selection_sha256"] == cfg["selection_sha256"] and checked["pilot_only"] and
                checked["head_sha256"] == job["head_checkpoint_sha256"] and checked["encoder_sha256"] == job["encoder_sha256"],
                "Reference evaluation binding differs")
        entries[label] = dict(entry, root=folder, reused=True)
    return root, cfg, report, inherited, ctx, old, plan, entries


def restore_progress(out, digest, progress, pre_api, pre_steps, ctx, plan):
    pre_folder, head_folder = out / "pretrain/hierarchical", out / "P/statistics_neural_A"
    if (pre_folder / "state.json").exists():
        _, saved, _ = pre_api.verify_job(pre_folder, digest, pre_steps, ctx.device)
        progress.update("pretrain", saved["completed_steps"], "verified checkpoint")
    if (head_folder / "state.json").exists():
        require(progress.done["pretrain"] == pre_steps, "A checkpoint exists before completed pretraining")
        anchor = b.read_json(out / "P/encoder_state.json")
        require(anchor["config_sha256"] == digest, "Encoder export binding changed")
        rt.check_files(out / "P", {"encoder.pt": anchor["encoder_sha256"]})
        _, saved, state = transfer.verify_job(head_folder, digest, progress.limits["head"], anchor, ctx)
        progress.update("head", saved["completed_steps"], "verified checkpoint")
        token = b.canonical_hash(dict(config=digest, head=state["checkpoint_sha256"], encoder=anchor["encoder_sha256"], task="A", stage="final"))
        complete = 0
        for car in plan["tasks"]["A"]:
            path = head_folder / "validation/final" / (hashlib.sha256(car.encode()).hexdigest()+".state.json")
            if not path.exists():
                continue
            state = b.read_json(path)
            record_path = path.with_name(path.name.replace(".state.json", ".json"))
            require(state["token"] == token and state["record_sha256"] == f.sha256(record_path), "Validation resume record changed")
            record = b.read_json(record_path)
            require(record["vehicle_id"] == car and record["task"] == "A", "Validation resume identity changed")
            for episode in record["archives"]:
                ctx.archives.verify(episode)
            complete += 1
        progress.update("validation", complete, "verified vehicle checkpoints")


def aggregate(out, entries, zero_folder):
    tables = {label: base.results.inherited.final_tables(e) for label, e in entries.items()}
    tables["strong"] = {name: r.read_csv(zero_folder / ("validation_"+name+".csv")) for name in ("per_vehicle", "summary", "coverage")}
    fields, cars = [], []
    for label, data in tables.items():
        if label == LABEL:
            continue
        base.control.same_coverage(tables[LABEL]["coverage"], data["coverage"], ("task", "scope", "field", "vehicle_id"))
        scope = "shared_statistical" if label == "strong" else None
        paired = control.paired_tables(base.results.choose(tables[LABEL]["per_vehicle"], scope=scope),
            base.results.choose(data["per_vehicle"], scope=scope), base.results.choose(tables[LABEL]["summary"], scope=scope),
            base.results.choose(data["summary"], scope=scope))
        fields.extend(dict(row, comparison=LABEL+"_vs_"+label) for row in paired[0])
        cars.extend(dict(row, comparison=LABEL+"_vs_"+label) for row in paired[1])
    summary = base.results.intervals(cars)
    for row in summary:
        row.update(pilot_only=True, interval_scope="pointwise_vehicle_only_conditional_seed17_fixed_pilot")
    for name in ("per_vehicle", "summary", "coverage"):
        train.atomic_csv(out / ("results_"+name+".csv"), [dict(row, label=label) for label, data in tables.items() for row in data[name]])
    for name, rows in (("comparison_fields", fields), ("comparison_per_vehicle", cars), ("comparison_summary", summary)):
        train.atomic_csv(out / (name+".csv"), rows)
    return summary


def run(args):
    require(args.pretrain_steps > 0, "pretrain-steps must be positive")
    with checking("Authenticate completed hierarchy, frozen inputs and A references"):
        root, oldcfg, oldreport, inherited, ctx, old, plan, entries = parent_run(args)
        require(args.pretrain_steps > oldcfg["pretraining_settings"]["steps"], "New pretraining budget must exceed hierarchy's original budget")
        pre_settings = dict(oldcfg["pretraining_settings"], steps=args.pretrain_steps)
        config = rt.make_config(ctx, inherited, VERSION, (sys.modules[__name__], parent, hierarchy, budget, validation, base), dict(
            parent_hierarchy_dir=str(root), parent_config_sha256=b.canonical_hash(oldcfg),
            parent_report_sha256=f.sha256(root / "component_hierarchy_run_report.json"), selection_sha256=b.canonical_hash(plan),
            pretraining_settings=pre_settings, source_pool_sha256=old["source_pool_sha256"],
            model="H2res", pretraining_initialization="fresh_identical_hierarchy_zero_step",
            learning_rate_schedule="same_cosine_rule_rescaled_to_total_budget_not_1000_step_continuation",
            tasks=["A"], pilot_only=True, target_used=False, confirmatory_result=False))
        for key in control.BINDINGS + control.RUNTIME:
            require(config[key] == oldcfg[key], "Data/runtime/head protocol changed: " + key)
        for name, sha in oldcfg["code_sha256"].items():
            require(name not in config["code_sha256"] or config["code_sha256"][name] == sha, "Frozen dependency conflict")
            config["code_sha256"][name] = sha
        digest = b.canonical_hash(config)
    progress = Progress(args.pretrain_steps, inherited.steps, len(plan["tasks"]["A"]))
    with rt.run_directory(ctx, inherited, config, PREFIX) as out:
        try:
            done = rt.read_completed(out, PREFIX, digest, STATUS, repair_status=False)
            if done is not None:
                progress.done = dict(progress.limits)
                progress.update("finalize", 1, "verified completed run; no training")
                print((out / "summary_report.txt").read_text(encoding="utf-8"), end="")
                return done
            f.atomic_json(out / (PREFIX+"_status.json"), dict(status="running_A_budget", completion_expected=False))
            f.atomic_json(out / "pilot_selection.json", plan)
            variant = hierarchy.VARIANTS["H2res"]
            pre_api, wrapper = variant.pretrain_api(), variant.wrapper_api()
            with checking("Verify resumable checkpoints"):
                restore_progress(out, digest, progress, pre_api, args.pretrain_steps, ctx, plan)
            pre_root = out / "pretrain"
            pre_root.mkdir(exist_ok=True)
            with checking("Source counterfactual checks; no optimization"):
                pre_api.source_checks(ctx, old["source_pool"], pre_root, digest)
            progress.update("pretrain", progress.done["pretrain"], "joint objectives; A-only downstream")
            dataset = st.PretrainData(ctx.supervised_dir, ctx.source_manifest, old["source_pool"], ctx.scaler, ctx.settings,
                                      cache_mib=ctx.train_settings["example_cache_mib"])
            with contextlib.redirect_stdout(progress):
                pre_job = pre_api.train_job("hierarchical", dataset, old["source_pool"], pre_root, digest, pre_settings, ctx.device)
            progress.update("pretrain", args.pretrain_steps, "encoder exported")
            budget.initial_and_sequence(pre_root, root / "H2res/pretrain", pre_settings, oldcfg["pretraining_settings"])
            del dataset
            payload = torch.load(pre_root / "hierarchical/encoder.pt", map_location="cpu", weights_only=True)
            exporters = base.seeds.le.make_api(base.seeds, dict(enc=wrapper))
            identity, payload = exporters.encoder_export(out / "P", payload, digest)
            source_folder = root / "H2res/P/statistics_neural_A"
            original_job = entries["H2res_P"]["job"]
            initial = torch.load(source_folder / "head_000000.pt", map_location="cpu", weights_only=True)
            saved = torch.load(source_folder / original_job["head_checkpoint"], map_location="cpu", weights_only=True)
            old_logs = r.read_csv(source_folder / "training_log.csv")
            require(len(old_logs) == inherited.steps, "Original A head budget differs")
            matched = control.MatchedSourceData(ctx.supervised_dir, ctx.source_manifest, ctx.scaler, ctx.settings, ctx.qualified,
                                               ctx.train_settings["example_cache_mib"] * 2**20)
            examples = base.temporal.fixed_examples(matched, "A")
            helpers = base.seeds.le.make_api(budget, dict(base=SimpleNamespace(**dict(vars(base), enc=wrapper))))
            api = helpers.task_api("A", saved["head"], oldcfg["source_pair_budget"], validation.evaluator("A", plan, ctx),
                                   source_folder, initial, examples)
            matched.bind("A", old_logs, config["settings"])
            refs = validation.references(source_folder, original_job["evaluations"]["final"])
            progress.update("head", progress.done["head"], "frozen encoder; same original A budget")
            with contextlib.closing(sqlite3.connect((ctx.baseline_dir / "index.sqlite").as_uri()+"?mode=ro", uri=True)) as connection:
                with contextlib.redirect_stdout(progress):
                    job = api.train_job("statistics_neural", "A", matched, out / "P", digest, ctx, config["settings"], identity, payload, connection, refs)
            task_folder = out / "P/statistics_neural_A"
            base.seeds.source_log_check(r.read_csv(task_folder / "training_log.csv"), old_logs)
            require(job["completed_optimizer_updates"] == inherited.steps and job["trainable_parameter_count"] == parent.HEAD_PARAMETERS["A"], "A budget/capacity changed")
            evaluated = transfer.verify_validation(task_folder, job["evaluations"]["final"], ctx.archives)
            progress.update("head", inherited.steps)
            progress.update("validation", progress.limits["validation"], "A pilot verified; aggregating")
            entries[LABEL] = dict(label=LABEL, root=out / "P", job=job, reused=False)
            summary = aggregate(out, entries, source_folder / "validation/zero")
            probe = b.read_json(task_folder / "validation/final/source_probe.json")
            dependence = dict(task="A", weight_norm=probe["temporal_weight_norm"], maximum_latent_zero_output_change=probe["maximum_latent_zero_output_change"],
                              depends_on_shared_state=probe["temporal_weight_norm"] > 0 and probe["maximum_latent_zero_output_change"] > 1e-12)
            train.atomic_csv(out / "source_dependence.csv", [dependence])
            train.atomic_csv(out / "pretraining.csv", [dict(point="H2res", **{k: pre_job[k] for k in ("completed_optimizer_updates", "train_seconds", "encoder_sha256", "encoder_digest")})])
            train.atomic_csv(out / "resource_ledger.csv", [dict(task="A", updates=inherited.steps, train_seconds=job["train_seconds_excluding_validation"],
                final_validation_seconds=evaluated["elapsed_seconds_this_completed_validation_attempt"])])
            report = dict(status=STATUS, config=config, config_sha256=digest, jobs=[dict(e, root=str(e["root"])) for e in entries.values()],
                new_pretrain_updates=pre_job["completed_optimizer_updates"], new_head_updates=job["completed_optimizer_updates"],
                training_roles=["source"], evaluation_roles=["validation"], target_used=False, pilot_only=True, tasks=["A"],
                pretraining_source_prefix_verified=True, identical_zero_initialization_verified=True, A_head_source_budget_verified=True,
                original_results_modified=False, confirmatory_result=False)
            lines = ["H2RES_A_BUDGET", "status="+STATUS, "seed=17;pilot_only=True;tasks=A;fresh_pretraining=True",
                     f"new_pretrain_updates={report['new_pretrain_updates']};new_head_updates={report['new_head_updates']}",
                     "RESULT task comparison metric vehicles left right benefit lower upper"]
            for row in summary:
                if row["scope"] == "shared_statistical":
                    lines.append("RESULT " + " ".join(str(row[k]) for k in ("task", "comparison", "metric", "vehicles_scored", "left_macro", "right_macro", "benefit", "vehicle_interval_lower", "vehicle_interval_upper")))
            lines += ["vehicle_intervals_conditional_on_seed17_fixed_pilot;not_full_validation;not_ABC_result", "END_H2RES_A_BUDGET"]
            (out / "summary_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
            rt.write_completed(out, PREFIX, report)
            progress.update("finalize", 1, "report and artifact hashes committed")
            print("\n".join(lines), flush=True)
            return report
        except (Exception, KeyboardInterrupt) as exc:
            rt.fail(out, PREFIX, exc)
            raise


def self_test():
    """Full synthetic A-only run and recovery; all artifacts use TemporaryDirectory."""
    from unittest.mock import patch
    import test_train_component_hierarchy as fixture
    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            fixture.ComponentHierarchyCampaignTests.setUpClass()
            cls.addClassCleanup(fixture.ComponentHierarchyCampaignTests.doClassCleanups)
            cls.root = fixture.ComponentHierarchyCampaignTests.root
            cls.before = {p: f.sha256(p) for p in cls.root.rglob("*") if p.is_file()}
            cls.calls = []
            original, verify = validation.evaluator, base.d.Archives.verify
            def guard(task, *a, **kw):
                cls.calls.append(task)
                if task != "A":
                    raise AssertionError("Only A may be evaluated")
                return original(task, *a, **kw)
            def archive_guard(archives, episode):
                if episode["vehicle_id"] == "1 (3)":
                    raise AssertionError("Target access")
                return verify(archives, episode)
            with patch.object(validation, "evaluator", new=guard), patch.object(base.d.Archives, "verify", new=archive_guard), contextlib.redirect_stdout(io.StringIO()):
                cls.report = run(cls.args("a_long"))

        @classmethod
        def args(cls, name):
            return SimpleNamespace(hierarchy_dir=cls.root / "hierarchy", output_dir=cls.root / name, pretrain_steps=8, device="cpu", resume=True)

        def test_A_only_budget_and_immutable_parents(self):
            self.assertEqual(self.calls, ["A"])
            self.assertEqual((self.report["new_pretrain_updates"], self.report["new_head_updates"]), (8, 2))
            for p, sha in self.before.items():
                self.assertEqual(f.sha256(p), sha, str(p))
            self.assertFalse(list((self.root / "a_long").rglob("statistics_neural_B")))
            self.assertFalse(list((self.root / "a_long").rglob("bounded_pretrained_C")))
            rows = r.read_csv(self.root / "a_long/comparison_summary.csv")
            self.assertEqual({x["comparison"] for x in rows}, {LABEL+"_vs_"+s for s in ("H2res_P", "H2_R", "H1_P", "strong")})

        def test_finished_resume_and_changed_budget_rejection(self):
            with patch.object(torch.optim, "AdamW", side_effect=AssertionError("No optimizer")), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(self.args("a_long"))["files"], self.report["files"])
            args = self.args("a_long"); args.pretrain_steps = 9
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Config/input/code"):
                run(args)

        def test_pretrain_head_and_validation_resume_exact(self):
            for phase in ("pretrain", "head", "validation"):
                hit = []
                atomic = f.atomic_json
                def interrupt(path, value):
                    atomic(path, value)
                    path = Path(path)
                    wanted = ((path.name == "state.json" and path.parent.name == "hierarchical" and value.get("completed_steps") == 1) if phase == "pretrain" else
                              (path.name == "state.json" and path.parent.name == "statistics_neural_A" and value.get("completed_steps") == 1) if phase == "head" else
                              (path.name.endswith(".state.json") and path.parent.name == "final"))
                    if wanted and not hit:
                        hit.append(path); raise KeyboardInterrupt()
                args = self.args("a_interrupt_"+phase)
                with patch.object(f, "atomic_json", new=interrupt), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                    run(args)
                self.assertTrue(hit)
                with contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                for relative, key in (("pretrain/hierarchical/encoder.pt", "encoder_state"), ("P/statistics_neural_A/head_000002.pt", "head")):
                    left = torch.load(self.root / "a_long" / relative, weights_only=True)[key]
                    right = torch.load(args.output_dir / relative, weights_only=True)[key]
                    base.reuse.equal_state(left, right, "Resume differs")

        def test_tampered_reference_rejected(self):
            p = self.root / "hierarchy/H2res/P/statistics_neural_A/head_000002.pt"
            raw = p.read_bytes()
            try:
                p.write_bytes(raw+b" ")
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "SHA"):
                    run(self.args("tampered"))
            finally:
                p.write_bytes(raw)

        def test_progress_never_finishes_before_commit(self):
            stream = io.StringIO(); progress = Progress(16000, 1000, 12, stream)
            progress.update("pretrain", 16000)
            progress.write("statistics_neural_A frozen head 1000/1000 loss=0.1\n")
            progress.update("validation", 12)
            self.assertNotIn("100.00% 17013/17013", stream.getvalue())
            progress.update("finalize", 1)
            self.assertIn("100.00% 17013/17013", stream.getvalue())
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true", help="Synthetic tests only; no real data needed")
    cli.add_argument("--hierarchy-dir", type=Path, help="Completed original component_hierarchy pilot directory")
    cli.add_argument("--output-dir", type=Path, help="New separate output directory")
    cli.add_argument("--pretrain-steps", type=int, default=16000)
    cli.add_argument("--device", choices=("cpu", "cuda"), help="Must match original hierarchy runtime; default inherits it")
    cli.add_argument("--resume", action="store_true")
    return cli


if __name__ == "__main__":
    cli = parser(); args = cli.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if args.hierarchy_dir is None or args.output_dir is None:
        cli.error("--hierarchy-dir and --output-dir are required unless --self-test")
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        cli.exit(1, "A-only budget test stopped; checkpoints retained: " + str(exc) + "\n")
