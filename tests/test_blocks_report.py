"""Exercise both reporting modes on small offline runs in the production format."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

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
            r["attempts"].append(dict(attempt=k, completion=dict(text=text, model=model, backend="offline")))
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
            self.assertIn("n=2", output)
            row = next(line for line in output.splitlines() if line.strip().startswith("beta"))
            self.assertEqual(row.split()[6], rate)
            self.assertEqual(row.split()[-1], "2")
        self.assertIn("1/2", output)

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
        self.assertIn("n=1", output)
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

    def test_invalid_or_missing_sample(self):
        self.sample["n_narratable"] = 3
        self.sample_path.write_text(json.dumps(self.sample))
        self.blocked("regime counts")
        self.sample_path.rename(self.root / "missing")
        self.blocked("missing trial_jets")

