"""Offline checks for final-only, paired judgment of generator runs."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from evaluation import judge


class JudgeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        repo = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((repo / "narrative/configs/narrative_top.yaml").read_text())
        cfg["outputs"]["narratives"] = str(self.root)
        cfg["generators"] = [{"name": "a"}, {"name": "b"}]
        self.cfg = self.root / "cfg.yaml"
        self.cfg.write_text(yaml.safe_dump(cfg))
        self.output = self.root / "out.jsonl"
        self.a = self.root / "trial_a.jsonl"
        self.b = self.root / "trial_b.jsonl"
        self.write(self.a, [self.row(1, retry=True), self.row(2), self.row(3), self.row(4)])
        self.write(self.b, [self.row(4, status="abstained"), self.row(3, text="qcd"),
                            self.row(2, status="failed_verification"), self.row(1)])

    @staticmethod
    def row(jet, text="[DEC]qcd[/DEC]", status="ok", retry=False):
        attempts = []
        if retry:
            attempts.append(dict(attempt=0, completion={"text": "first draft"}))
        if status != "abstained":
            attempts.append(dict(attempt=len(attempts), completion={"text": text}))
        return dict(jet_id=jet, regime="abstain" if status == "abstained" else "full",
                    status=status, prompt_id="top-v18", artefact={"decision": "qcd"},
                    attempts=attempts, narrative=text if status == "ok" else None)

    @staticmethod
    def write(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def invoke(self, *args):
        argv = ["judge", "--config", str(self.cfg), "--from-runs", "trial",
                "--judges", "zai-glm-5-3", "--out", str(self.output), *args]
        out = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(out), redirect_stderr(io.StringIO()):
            judge.main()
        return out.getvalue()

    def test_intersection_after_delivery_and_verification(self):
        items = judge.load_from_runs(self.root, "trial", ["a", "b"])
        self.assertEqual(set(items), {"a-1", "b-1"})
        self.assertEqual(items["a-1"]["attempt"], 1)
        self.assertEqual(items["b-1"]["attempt"], 0)
        self.assertEqual([r["text"] for r in items.values()], ["qcd", "qcd"])
        self.assertEqual(len(judge.load_from_runs(self.root, "trial", ["a"])), 4)

    @patch.object(judge, "judge_one")
    def test_dry_run_and_rejected_options(self, call):
        self.assertIn("common jets: 1 x 2 generators", self.invoke("--dry-run", "--jets", "1"))
        for args in [("--only", "a-1"), ("--attempt", "first"), ("--include-rejected",),
                     ("--jets", "2"), ("--models", "a", "a"), ("--models", "a", "missing")]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.invoke(*args)
        self.write(self.b, [self.row(10)])
        with self.assertRaises(SystemExit):
            self.invoke()
        call.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_duplicate_unresolved_or_inconsistent_delivery(self):
        for rows, reason in [
            ([self.row(1), self.row(1)], "duplicate jet"),
            ([self.row(1, status="error")], "unresolved status"),
            ([dict(self.row(1), narrative="other")], "inconsistent delivery"),
            ([dict(self.row(1), attempts=self.row(1)["attempts"] + [{"error": "timeout"}])],
             "missing final completion"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.write(self.b, rows)
                judge.load_from_runs(self.root, "trial", ["a", "b"])

    @patch.object(judge, "judge_one")
    def test_default_rubric_paired_resume_and_selection_isolation(self, call):
        verdict = {d: {"score": 2} for d in
                   ("linguistic_realization", "physical_soundness", "overall_satisfaction")}
        call.return_value = {"text": json.dumps(verdict), "seconds": 0}
        self.invoke()
        self.assertEqual([c.args[0] for c in call.call_args_list], ["qcd", "qcd"])
        rows = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual({r["model"] for r in rows}, {"a", "b"})
        for row in rows:
            self.assertEqual(row["prompt_id"], "judge-v3")
            self.assertEqual(row["verdict"], verdict)
            self.assertEqual(row["view"], "final")
        self.invoke("--models", "b", "a")
        with self.assertRaises(SystemExit):
            self.invoke("--models", "a")
        self.assertEqual(call.call_count, 2)

    @patch.object(judge, "judge_one")
    def test_explicit_historical_rubric(self, call):
        v2 = Path(judge.__file__).with_name("judge_prompt.yaml")
        verdict = {d: {"score": 2} for d in judge.LEGACY_DIMENSIONS}
        call.return_value = {"text": json.dumps(verdict), "seconds": 0}
        self.invoke("--prompt", str(v2))
        self.assertEqual(call.call_args.args[2]["id"], "judge-v2")
