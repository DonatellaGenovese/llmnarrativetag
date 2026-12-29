"""Exercise both reporting modes on small offline runs in the production format."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from evaluation import judge
from narrative import blocks_report
from narrative.generator import NarrativeGenerator, load_glossary
from narrative.select_top_jets import METHOD, artefacts_digest


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        repo = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((repo / "narrative/configs/narrative_top.yaml").read_text())
        cfg["outputs"]["narratives"] = str(self.root)
        cfg["llm"]["max_attempts"] = 2
        # A non-default seed ensures validation follows the run config.
        self.seed = cfg["llm"]["seed"] = 13
        cfg["generators"] = [dict(name=m, model=m, backend="offline") for m in ("alpha", "beta")]
        self.config = self.root / "cfg.yaml"
        self.config.write_text(yaml.safe_dump(cfg))
        glossary = load_glossary(repo / cfg["glossary"]["path"])
        self.prompt = NarrativeGenerator(repo / cfg["prompt"]["path"], glossary, None)
        self.rows = [(6, 40, "full"), (3, 80, "caveat"), (9, 30, "abstain")]
        self.sample = dict(
            method=METHOD, n=3, n_unique=3, jets=[6, 3, 9], n_narratable=2,
            regimes_at_selection=dict(full=1, caveat=1, abstain=1),
            diagnostics=[dict(row=i, jet_id=j, regime=r, decision="top") for i, j, r in self.rows],
            artefacts_sha256=artefacts_digest((i, r, self.art(j)) for i, j, r in self.rows))
        self.sample_path = self.root / "trial_jets.json"
        self.sample_path.write_text(json.dumps(self.sample))
        self.alpha = self.root / "trial_alpha.jsonl"
        self.beta = self.root / "trial_beta.jsonl"
        self.records = [self.record("beta", *row) for row in self.rows]
        self.write(self.alpha, [self.record("alpha", *row) for row in reversed(self.rows)])
        self.write(self.beta, self.records)

    @staticmethod
    def art(jet):
        return dict(jet_id=jet, decision="top", features=[])

    def record(self, model, i, jet, regime):
        art = self.art(jet)
        r = dict(row=i, jet_id=jet, artefact=art, regime=regime, meta=dict(regime=regime),
                 prompt_id=self.prompt.prompt_id, attempts=[], narrative=None, status="abstained")
        if regime == "abstain":
            return r
        r.update(prompt_hash=self.prompt.prompt_hash(art, caveat=regime == "caveat"),
                 retry_mode="refine", refine_id=self.prompt.refine_id,
                 status="failed_verification", request_errors=[{"attempt": 0, "error": "timeout"}])
        for k in range(2):
            text = "[DEC]qcd[/DEC]"
            if regime == "full" and k == 1:
                text = "[DEC]top[/DEC]"
                r.update(status="ok", narrative=text)
            seed = self.seed + k
            r["attempts"].append(dict(attempt=k, seed=seed, completion=dict(
                text=text, model=model, backend="offline", seed=seed)))
        return r

    @staticmethod
    def write(path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    def report(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        argv = ["blocks_report", "--config", str(self.config), "--blocks", "trial", *args]
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr), patch("sys.argv", argv):
            blocks_report.main()
        return self.stdout.getvalue()

    def blocked(self, reason, *args):
        with self.assertRaisesRegex(SystemExit, reason):
            self.report("--strict", *args)
        self.assertEqual(self.stdout.getvalue(), "")

    def test_strict_keeps_failed_verification_and_recovered_requests(self):
        for view, rate in [("first", "0.00"), ("final", "0.50")]:
            output = self.report("--strict", "--attempt", view)
            self.assertIn("3 unique jets", output)
            self.assertIn("2 eligible per generator", output)
            self.assertNotIn("McNemar", output)
            self.assertNotIn("95% CI", output)
            row = next(line for line in output.splitlines() if line.strip().startswith("beta"))
            self.assertEqual(row.split()[6], rate)
            self.assertEqual(row.split()[-1], "2")
        self.assertIn("1/2", output)

    def test_save_uses_unrounded_rates_and_separate_preview(self):
        for view, expected in [("first", "0.0000"), ("final", "0.5000")]:
            self.report("--strict", "--attempt", view, "--save")
            path = self.root / f"trial_report_{view}.txt"
            saved = path.read_text()
            row = next(line for line in saved.splitlines() if line.strip().startswith("beta"))
            self.assertEqual(row.split()[6], expected)
            self.assertNotIn("McNemar", saved)
            self.assertNotIn("95% CI", saved)
        self.assertIn("2.0000", saved)
        self.write(self.beta, self.records + [self.record("beta", 12, 100, "caveat")])
        terminal = self.report("--save")
        preview = (self.root / "trial_preview_final.txt").read_text()
        self.assertIn("0.33 ", terminal)
        self.assertNotIn("0.3333", terminal)
        self.assertIn("0.3333", preview)
        self.assertEqual(path.read_text(), saved)
        self.blocked("unexpected", "--save")
        self.assertEqual(path.read_text(), saved)

    def test_top_three_uses_exact_final_then_first_then_attempts(self):
        # 470/471 and 471/471 both display as 1.00. The final count wins.
        delivered = {"slow": [2] * 470, "fast": [2] * 469 + [1],
                     "faster": [1] * 470, "all": [5] * 471}
        self.assertEqual(blocks_report.top_three(delivered), "TOP 3  all, faster, fast")
        delivered["slow"] = [3] * 469 + [1]
        self.assertEqual(blocks_report.top_three(delivered), "TOP 3  all, faster, fast")
        delivered["slow"] = list(delivered["fast"])
        self.assertIn("tie at cutoff", blocks_report.top_three(delivered))

    def test_only_strict_final_report_selects_generators(self):
        cfg = yaml.safe_load(self.config.read_text())
        cfg["generators"].append(dict(name="gamma", model="gamma", backend="offline"))
        self.config.write_text(yaml.safe_dump(cfg))
        self.write(self.root / "trial_gamma.jsonl", [self.record("gamma", *row) for row in self.rows])
        self.assertNotIn("TOP 3", self.report("--strict", "--attempt", "first"))
        self.assertNotIn("TOP 3", self.report("--attempt", "final"))
        self.assertIn("TOP 3  alpha, beta, gamma", self.report("--strict", "--save"))
        self.assertIn("TOP 3  alpha, beta, gamma", (self.root / "trial_report_final.txt").read_text())

    def test_judge_follows_fresh_ranking_before_pairing(self):
        cfg = yaml.safe_load(self.config.read_text())
        cfg["generators"].extend(dict(name=m, model=m, backend="offline")
                                 for m in ("gamma", "delta", "epsilon"))
        self.config.write_text(yaml.safe_dump(cfg))

        def finish(model, delivered):
            rows = [self.record(model, *row) for row in self.rows]
            for r in rows[:2]:
                ok = r["jet_id"] in delivered
                r["status"] = "ok" if ok else "failed_verification"
                r["narrative"] = "[DEC]top[/DEC]" if ok else None
                if ok:
                    r["attempts"] = r["attempts"][:1]
                r["attempts"][-1]["completion"]["text"] = r["narrative"] or "[DEC]qcd[/DEC]"
            self.write(self.root / f"trial_{model}.jsonl", rows)

        finish("gamma", {40, 80})
        finish("delta", set())
        finish("epsilon", set())
        self.assertIn("TOP 3  gamma, alpha, beta", self.report("--strict", "--save"))
        args = ["judge", "--from-runs", "trial", "--config", str(self.config), "--dry-run"]
        output = io.StringIO()
        with patch("sys.argv", args), patch.object(judge, "judge_one") as call, redirect_stdout(output):
            judge.main()
            call.assert_not_called()
        self.assertIn("selected generators: gamma, alpha, beta", output.getvalue())
        self.assertIn("common jets: 1 x 3 generators", output.getvalue())
        self.assertIn("Judges: muse-spark-1.3", output.getvalue())

        def prepare():
            with redirect_stdout(io.StringIO()):
                return judge.prepare_runs(self.config, "trial", None, {"id": "judge-v3"})

        first, cohort = prepare()
        self.assertEqual(set(first), {"gamma-40", "alpha-40", "beta-40"})
        # A stale saved report must not mask a tie or a change in the top three.
        finish("delta", {40})
        with self.assertRaisesRegex(ValueError, "tie at cutoff"):
            prepare()
        finish("beta", set())
        second, updated = prepare()
        self.assertEqual(set(second), {"gamma-40", "alpha-40", "delta-40"})
        self.assertNotEqual(cohort, updated)
        # Even the fifth generator must be present and fully verified.
        bad = [self.record("epsilon", *row) for row in self.rows]
        bad[0]["attempts"][0]["completion"]["text"] = bad[0]["narrative"]
        self.write(self.root / "trial_epsilon.jsonl", bad)
        with self.assertRaisesRegex(ValueError, "fresh verification"):
            prepare()
        (self.root / "trial_epsilon.jsonl").rename(self.root / "unfinished")
        with self.assertRaisesRegex(ValueError, "missing final file"):
            prepare()

    def test_truncation_counts_and_reverification(self):
        # A legacy record can pass every tag check and still be incomplete.
        first = self.records[0]["attempts"][0]["completion"]
        first.update(text=self.records[0]["narrative"], finish_reason="length")
        last = self.records[1]["attempts"][-1]["completion"]
        last.update(text=self.records[0]["narrative"], finish_reason="MAX_TOKENS")
        self.write(self.beta, self.records)
        for view in ("first", "final"):
            output = self.report("--strict", "--attempt", view)
            self.assertIn("trial / beta  truncated attempts=2/4, affected jets=2/2, first=1/2, last=1/2",
                          output)
        self.assertEqual(blocks_report.attempts_to_pass(self.beta, {}), {40: 2, 80: 0})
        self.assertFalse(blocks_report.score_file(self.beta, {}, "first")[40]["TOTAL"])
        self.assertFalse(blocks_report.score_file(self.beta, {})[80]["TOTAL"])
        self.records[0]["attempts"][-1]["completion"]["finish_reason"] = "length"
        self.write(self.beta, self.records)
        self.blocked("truncated attempt")

    def test_incomplete_files_and_preview_checkpoints(self):
        self.beta.rename(self.root / "unfinished")
        self.blocked("missing final file")
        partial = self.root / "trial_beta.jsonl.resume"
        partial.mkdir()
        (partial / "jet-6.json").write_text(json.dumps(self.records[0]))
        (partial / "jet-3.json").write_text(json.dumps({"jet_id": 80, "status": "pending"}))
        output = self.report()
        self.assertIn("PRELIMINARY", output)
        self.assertIn("scored 1 of 2", self.stderr.getvalue())
        row = next(line for line in output.splitlines() if line.strip().startswith("beta"))
        self.assertEqual(row.split()[-1], "1")
        self.blocked("missing final file")

    def test_duplicate_missing_unexpected_and_corrupt_rows(self):
        self.write(self.beta, self.records + self.records[:1])
        self.blocked("duplicate jet")
        self.write(self.beta, self.records[:-1])
        self.blocked("1 missing")
        self.write(self.beta, [dict(self.records[0], jet_id=77), *self.records[1:]])
        self.blocked("1 unexpected")
        self.beta.write_text("{")
        self.blocked("invalid record")

    def test_technical_error_and_inconsistent_attempts(self):
        self.records[0]["status"] = "error"
        self.write(self.beta, self.records)
        self.blocked("unresolved status")
        self.records[0]["status"] = "ok"
        self.records[0]["attempts"][0]["completion"]["text"] = self.records[0]["narrative"]
        self.write(self.beta, self.records)
        self.blocked("fresh verification")

    def test_input_mismatches(self):
        for change, reason in [
            (dict(prompt_id="top-v17"), "expected prompt"),
            (dict(prompt_hash="broken"), "prompt hash"),
            (dict(row=9), "row, ID"),
            (dict(regime="caveat"), "expected regime"),
            (dict(status="abstained"), "inconsistent delivery"),
        ]:
            with self.subTest(change=change):
                self.write(self.beta, [dict(self.records[0], **change), *self.records[1:]])
                self.blocked(reason)
        self.records[2]["artefact"]["other_class"] = "qcd"
        self.write(self.beta, self.records)
        self.blocked("artefacts differ")

    def test_invalid_budget_and_wrong_generator(self):
        self.blocked("full configured generator list", "--models", "alpha")
        self.records[1]["attempts"].pop()
        self.write(self.beta, self.records)
        self.blocked("verification failure")
        self.write(self.beta, [self.record("alpha", *row) for row in self.rows])
        self.blocked("generator or backend")

    def test_seed_validation_for_initial_and_refined_attempts(self):
        for field in ("attempt", "completion", "both"):
            for value in (None, 42, "14", 14.0):
                with self.subTest(field=field, value=value):
                    records = [self.record("beta", *row) for row in self.rows]
                    attempt = records[1]["attempts"][1]
                    for target, obj in (("attempt", attempt), ("completion", attempt["completion"])):
                        if field in (target, "both"):
                            if value is None:
                                obj.pop("seed")
                            else:
                                obj["seed"] = value
                    self.write(self.beta, records)
                    self.blocked("jet 80, attempt 1: expected .* seed 14")

        self.records[0]["attempts"][0]["seed"] = 14
        self.write(self.beta, self.records)
        self.blocked("expected attempt seed 13", "--attempt", "first")
        self.assertIn("PRELIMINARY", self.report())
        self.assertIn("expected attempt seed 13", self.stderr.getvalue())

    def test_invalid_or_missing_sample(self):
        self.sample["n_narratable"] = 3
        self.sample_path.write_text(json.dumps(self.sample))
        self.blocked("regime counts")
        self.sample_path.rename(self.root / "missing")
        self.blocked("missing trial_jets")

