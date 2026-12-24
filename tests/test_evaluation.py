"""Offline integration of blinded items, judge logs, reports and human ratings."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from evaluation import agreement, judge, judge_report, ratings
from narrative import make_annotation_set


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "blind"
        self.results = self.directory / "results"
        self.log = self.root / "votes.jsonl"
        cfg = yaml.safe_load(judge.DEFAULT_CONFIG.read_text())
        cfg["outputs"]["narratives"] = str(self.root)
        cfg["generators"] = [{"name": "new-generator"}, {"name": "other"}]
        self.cfg = self.root / "cfg.yaml"
        self.cfg.write_text(yaml.safe_dump(cfg))
        for model in cfg["generators"]:
            path = self.root / f"demo_{model['name']}.jsonl"
            text = "[DEC]qcd[/DEC]"
            with path.open("w") as fh:
                for i in range(3):
                    rec = dict(jet_id=i, regime="full", status="ok", narrative=text,
                               prompt_id="top-v18", artefact={"decision": "qcd"},
                               attempts=[dict(attempt=0, completion={"text": text})])
                    fh.write(json.dumps(rec) + "\n")
        mock = patch.object(judge, "judge_one", side_effect=self.fake_vote)
        self.calls = mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def fake_vote(text, name, prompt, tokens):
        score = 2 if name == "zai-glm-5-3" else 3
        return {"text": json.dumps({d: {"score": score} for d in prompt["dimensions"]}), "seconds": 0}

    def cli(self, module, *args):
        buf = io.StringIO()
        with patch("sys.argv", [module.__name__, *map(str, args)]), redirect_stdout(buf), \
                redirect_stderr(io.StringIO()):
            module.main()
        return buf.getvalue()

    def vote(self, *args):
        return self.cli(judge, "--config", self.cfg, "--from-runs", "demo", "--out", self.log, *args)

    def blind(self, directory):
        self.cli(make_annotation_set, "--block", "demo", "--config", self.cfg, "--per-model", 2,
                 "--out", directory)

    def export(self):
        self.cli(judge_report, "--input", self.log, "--set", self.directory)

    def human(self, name, score="2"):
        src = self.directory / "scoring_sheet.csv"
        with src.open() as fh:
            header, *rows = csv.reader(fh)
        path = self.results / f"annotator_{name}.csv"
        with path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for row in reversed(rows):
                writer.writerow([row[0], "2", score, "3", "", ""])
        return path

    def test_blind_reproducible_paired_sample(self):
        self.blind(self.directory)
        self.blind(self.root / "second")
        self.assertEqual((self.directory / "KEY.csv").read_bytes(),
                         (self.root / "second" / "KEY.csv").read_bytes())
        key = ratings.read_key(self.directory)
        self.assertEqual(len(key), 4)
        self.assertEqual(len({r["jet_id"] for r in key.values()}), 2)
        for nid in key:
            self.assertEqual((self.directory / "items" / f"{nid}.txt").read_text(), "qcd\n")
        with self.assertRaises(SystemExit):
            self.blind(self.directory)
        self.calls.assert_not_called()

    def test_report_and_agreement_per_judge(self):
        self.vote("--repeat", 2)
        self.blind(self.directory)
        output = self.cli(judge_report, "--input", self.log, "--by-model", "--rep", 1, "--latex")
        self.assertIn("new-generator", output)
        self.assertIn("Physical Soundness", output)
        self.export()
        votes = ratings.read_table(self.results / "judge_scores.csv")
        self.assertEqual(len(votes), 4)
        for row in votes.values():
            self.assertEqual(row["zai-glm-5-3_phys"], "2")
            self.assertEqual(row["muse-spark-1.3_phys"], "3")
        self.human("A")
        self.human("B", "1")
        out = self.cli(agreement, "--set", self.directory, "--latex")
        self.assertEqual(out.count("RATERS —"), 2)
        self.assertIn("4x2 rating pairs", out)
        self.assertIn("new-generator", out)
        self.assertIn("human–human", out)
        self.assertNotIn("Int. Consistency", out)
        with self.assertRaises(SystemExit):
            self.export()

    def test_sheet_integrity(self):
        self.vote()
        self.blind(self.directory)
        self.export()
        for score in ["", "4", "-1", "2.5"]:
            self.human("A", score)
            with self.assertRaisesRegex(ValueError, "integer"):
                agreement.load(self.directory, self.results)
        path = self.human("A")
        lines = path.read_text().splitlines()
        for rows, reason in [(lines[:-1], "IDs differ"), (lines + [lines[-1]], "duplicate ID")]:
            path.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, reason):
                agreement.load(self.directory, self.results)
        self.human("A")
        with self.assertRaisesRegex(ValueError, "unknown judge"):
            agreement.load(self.directory, self.results, "wrong")
        next((self.directory / "items").glob("*.txt")).write_text("different text")
        with self.assertRaisesRegex(ValueError, "text differs"):
            agreement.load(self.directory, self.results)

    def test_no_partial_or_mixed_reports(self):
        self.vote()
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        for invalid, reason in [
            (rows[:-1], "missing verdicts"), (rows[:-2], "incomplete sweep"),
            (rows + rows[:1], "duplicate verdict"),
            ([dict(rows[0], cohort="other"), *rows[1:]], "mixed"),
            ([dict(rows[0], delivered=False), *rows[1:]], "verified final"),
        ]:
            self.log.write_text("".join(json.dumps(r) + "\n" for r in invalid))
            with self.assertRaisesRegex(ValueError, reason):
                judge_report.read_verdicts(self.log)

    def test_resume_torn_tail_and_retry(self):
        self.vote()
        original = self.log.read_bytes()
        rows = original.splitlines(keepends=True)
        self.calls.reset_mock()
        self.log.write_bytes(b"".join(rows[:-1]) + rows[-1][:15])
        self.vote("--dry-run")
        self.assertTrue(self.log.read_bytes().endswith(rows[-1][:15]))
        self.vote()
        self.assertEqual(self.calls.call_count, 1)
        self.assertEqual(self.log.read_bytes(), original)
        self.assertEqual(next(self.root.glob("*.partial")).read_bytes(), rows[-1][:15])
        self.log.write_bytes(b"".join(rows[:-1]).rstrip())
        self.vote()
        self.assertEqual(self.log.read_bytes(), original)
        self.log.write_bytes(b"{\n" + original)
        with self.assertRaises(SystemExit):
            self.vote()
        self.assertEqual(self.calls.call_count, 2)

    def test_failed_calls_can_be_retried(self):
        self.calls.side_effect = TimeoutError("offline")
        with self.assertRaises(SystemExit):
            self.vote()
        with self.assertRaisesRegex(ValueError, "missing verdicts"):
            judge_report.read_verdicts(self.log)
        self.calls.side_effect = self.fake_vote
        self.vote()
        votes, *_ = judge_report.read_verdicts(self.log)
        self.assertEqual([len(v) for v in votes.values()], [6, 6])

    def test_legacy_and_invalid_verdicts(self):
        self.assertIsNone(agreement.kappa([3, 3], [3, 3], quadratic=True))
        self.assertEqual(agreement.agree([0, 1, 2], [1, 2, 3])["neg_rec"], 50)
        self.assertIn("internal_consistency", ratings.dimensions("judge-v1"))
        for score in [True, -1, 4, "2", None]:
            with self.assertRaises(ValueError):
                judge.parse_verdict(json.dumps({d: {"score": score} for d in judge.DIMENSIONS}))
