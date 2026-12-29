"""Offline integration of blinded items, judge logs, reports and human ratings."""
import csv
import io
import json
import tempfile
import unittest
from collections import Counter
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
        self.stderr = io.StringIO()
        with patch("sys.argv", [module.__name__, *map(str, args)]), redirect_stdout(buf), \
                redirect_stderr(self.stderr):
            module.main()
        return buf.getvalue()

    def vote(self, *args):
        return self.cli(judge, "--config", self.cfg, "--from-runs", "demo",
                        "--models", "new-generator", "other", "--out", self.log, *args)

    def blind(self, directory):
        self.cli(make_annotation_set, "--block", "demo", "--config", self.cfg, "--per-model", 2,
                 "--models", "new-generator", "other", "--out", directory)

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

    def test_balanced_blind_sheets_for_two_or_three_annotators(self):
        models = ("alpha", "beta", "gamma")
        meta = {f"{m}-{j}": dict(model=m, jet_id=j, text=f"Text {j}", decision="qcd",
                                 regime="full") for m in models for j in range(20)}
        second = self.root / "two"
        with patch.object(make_annotation_set, "prepare_runs", return_value=(meta, "demo")):
            for n, directory in [(3, self.directory), (2, second)]:
                self.cli(make_annotation_set, "--block", "demo", "--per-model", 15,
                         "--annotators", n, "--seed", 11, "--out", directory)
                self.assertEqual(len(list(directory.glob("scoring_sheet*.csv"))), n)
        key = ratings.read_key(self.directory)
        self.assertEqual(key, ratings.read_key(second))
        jets = {r["jet_id"] for r in key.values()}
        self.assertEqual(len(jets), 15)
        positions = {nid: set() for nid in key}
        for i in range(1, 4):
            path = self.directory / f"scoring_sheet_{i}.csv"
            if i <= 2:
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            rows = ratings.read_table(path)
            self.assertEqual(set(rows), set(key))
            self.assertEqual(len(rows), 45)
            self.assertTrue(all(not v for row in rows.values() for k, v in row.items() if k != "id"))
            order = [key[nid]["jet_id"] for nid in rows]
            self.assertTrue(all(a != b for a, b in zip(order, order[1:])))
            for b in range(3):
                block = list(rows)[15*b:15*(b+1)]
                self.assertEqual({key[nid]["jet_id"] for nid in block}, jets)
                self.assertEqual(Counter(key[nid]["model"] for nid in block), {m: 5 for m in models})
                for nid in block:
                    positions[nid].add(b)
        self.assertTrue(all(pos == {0, 1, 2} for pos in positions.values()))
        self.calls.assert_not_called()

    def test_invalid_annotator_count(self):
        with self.assertRaises(SystemExit):
            self.cli(make_annotation_set, "--block", "demo", "--annotators", 0,
                     "--out", self.directory)
        self.assertIn("--annotators must be positive", self.stderr.getvalue())
        self.assertFalse(self.directory.exists())

    def test_report_and_agreement_per_judge(self):
        self.vote("--repeat", 2, "--judges", "muse-spark-1.3", "zai-glm-5-3")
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
        self.assertIn("κ_bin", out)
        self.assertIn(r"Physical Soundness & 8 & 50.00 & 100.00 & 100.00\% (4/4) & 0.00\% (0/4) & 50.00 & 0.00", out)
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

    def test_summary_warns_on_mixed_settings_and_preserves_precision(self):
        self.vote("--judges", "muse-spark-1.3", "zai-glm-5-3", "--repeat", 2)
        records = [json.loads(line) for line in self.log.read_text().splitlines()]
        for r in records:
            r.update(served_model=r["judge"], seed=42 + r["rep"], temperature=0,
                     reasoning_effort="minimal" if r["judge"] == "muse-spark-1.3" else "low")
        # A failed request and other judges/repetitions must not affect warnings.
        failed = dict(records[0], truncated=True, seed=99)
        self.log.write_text("".join(json.dumps(r) + "\n" for r in [failed, *records]))
        args = ("--input", self.log, "--by-model", "--latex")
        self.cli(judge_report, *args)
        self.assertEqual(self.stderr.getvalue(), "")
        records[0].update(served_model="new-version", seed=7, temperature=0.2,
                          reasoning_effort="high")
        records[0]["verdict"]["physical_soundness"]["score"] = 2
        self.log.write_text("".join(json.dumps(r) + "\n" for r in records))
        out = self.root / "summary"
        terminal = self.cli(judge_report, *args, "--out", out)
        warnings = self.stderr.getvalue()
        for field in ("served_model", "seed", "temperature", "reasoning_effort"):
            self.assertIn(f"WARNING: muse-spark-1.3, repetition 0: multiple {field}", warnings)
        self.assertNotIn("WARNING: zai-glm-5-3", warnings)
        self.assertIn("2.67 ± 0.58", terminal)
        self.assertIn(r"2.67 $\pm$ 0.58", terminal)
        path = out / "judge_by_model.csv"
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["judge"] for r in rows}, {"muse-spark-1.3", "zai-glm-5-3"})
        self.assertTrue(all(r["rep"] == "0" and r["n"] == "3" for r in rows))
        self.assertEqual(rows[0]["physical_soundness_mean"], "2.6667")
        self.assertEqual(rows[0]["physical_soundness_sd"], "0.5774")
        self.assertEqual(rows[0]["overall_satisfaction_sd"], "0.0000")
        original = path.read_bytes()
        with self.assertRaises(SystemExit):
            self.cli(judge_report, *args, "--out", out)
        self.assertEqual(path.read_bytes(), original)

    def test_single_jet_summary_has_no_sample_deviation(self):
        self.vote("--jets", 1)
        output = self.cli(judge_report, "--input", self.log, "--by-model", "--out", self.root)
        self.assertIn("3.00 ± n/a", output)
        with (self.root / "judge_by_model.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["linguistic_realization_mean"], "3.0000")
            self.assertEqual(r["linguistic_realization_sd"], "")

    def test_no_partial_or_mixed_reports(self):
        self.vote("--judges", "muse-spark-1.3", "zai-glm-5-3")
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
        self.assertEqual(set(votes), {"muse-spark-1.3"})
        self.assertEqual(len(votes["muse-spark-1.3"]), 6)

    def test_binary_agreement_uses_individual_human_ratings(self):
        # 3 shared positives, 2 shared negatives, 2 missed positives and 1 missed negative.
        s = agreement.agree([2, 3, 2, 3, 2, 0, 1, 0], [3, 2, 2, 1, 0, 1, 0, 3])
        self.assertEqual((s["pos_h"], s["pos_o"]), (62.5, 50))
        self.assertEqual((s["pos_hits"], s["pos_n"], s["pos_rec"]), (3, 5, 60))
        self.assertEqual((s["neg_hits"], s["neg_n"]), (2, 3))
        self.assertAlmostEqual(s["neg_rec"], 100 * 2 / 3)
        self.assertEqual(s["agr"], 62.5)
        self.assertEqual(s["kappa_bin"], 0.25)
        self.assertEqual(s["exact"], 12.5)
        self.assertEqual(agreement.recall_cell(s, "neg"), "66.67% (2/3)")

    def test_binary_agreement_missing_classes(self):
        for scores, missing in [([2, 3], "neg"), ([0, 1], "pos")]:
            s = agreement.agree(scores, scores)
            self.assertEqual(s["agr"], 100)
            self.assertIsNone(s[missing + "_rec"])
            self.assertEqual(agreement.recall_cell(s, missing), "n/a")
            self.assertIsNone(s["kappa_bin"])
            self.assertEqual(s["kw"], 1)
        s = agreement.agree([1, 2, 3], [3, 3, 3])
        self.assertEqual(s["neg_rec"], 0)
        self.assertEqual(s["pos_rec"], 100)
        self.assertEqual(s["kappa_bin"], 0)
        with self.assertRaises(ValueError):
            agreement.agree([1, 2], [1])

    def test_legacy_and_invalid_verdicts(self):
        self.assertIsNone(agreement.kappa([3, 3], [3, 3], quadratic=True))
        self.assertEqual(agreement.agree([0, 1, 2], [1, 2, 3])["neg_rec"], 50)
        self.assertIn("internal_consistency", ratings.dimensions("judge-v1"))
        for score in [True, -1, 4, "2", None]:
            with self.assertRaises(ValueError):
                judge.parse_verdict(json.dumps({d: {"score": score} for d in judge.DIMENSIONS}))
