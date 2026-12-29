"""Exercise interrupted runs without live API clients or trained models."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from narrative.checkpoints import atomic_write, locked_run
from narrative.llm_client import Completion
from narrative.orchestrator import Orchestrator, summarise

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "narrative/configs/narrative_top.yaml"


def response(text="[DEC]top[/DEC] [B]1[/B] [G]1[/G]", seed=42):
    return Completion(text, "offline", "stub", seed, 0.0)


class Builder:
    def build(self, df, index):
        return {"artefact": {"jet_id": 100 + index, "decision": "top", "features": [],
                             "intercept": 1, "score_reconstructed": 1},
                "meta": {"regime": df.iloc[index]["regime"]}}

    def abstention_reason(self, meta):
        return "disagreement"


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "resume.jsonl"
        self.df = pd.DataFrame({"regime": ["full", "caveat", "abstain", "full"]})
        reader = patch("pandas.read_parquet", return_value=self.df)
        reader.start()
        self.addCleanup(reader.stop)

    def engine(self, replies):
        client = Mock()
        client.generate.side_effect = replies
        with patch("narrative.orchestrator.ReferenceStats.load"), \
             patch("narrative.orchestrator.ArtefactBuilder", return_value=Builder()), \
             patch("narrative.orchestrator.LLMClient.from_config", return_value=client):
            return Orchestrator(REPO, CONFIG, model="offline")

    def generate(self, engine, rows, workers=1):
        with redirect_stdout(io.StringIO()):
            return engine.run(rows, self.out, workers=workers)

    def test_truncated_valid_text_requires_rewrite_even_after_resume(self):
        cut = response()
        cut.finish_reason = "length"
        first = self.engine([cut, KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            self.generate(first, [0])
        complete = response(seed=43)
        complete.finish_reason = "STOP"
        second = self.engine([complete])
        record = self.generate(second, [0])[0]
        self.assertEqual(second.generator.client.generate.call_args, first.generator.client.generate.call_args)
        a, b = record["attempts"]
        self.assertTrue(a["completion"]["truncated"])
        self.assertFalse(a["ok"])
        self.assertEqual(a["violations"], [])
        self.assertIn("output token limit", b["feedback"]["failures"][0])
        self.assertFalse(b["completion"]["truncated"])
        self.assertTrue(b["ok"])
        self.assertEqual(record["status"], "ok")
        self.assertIn("truncated attempts=1/2, affected jets=1/1, first=1/1, last=0/1",
                      summarise([record]))

    def test_repeated_truncation_exhausts_existing_budget(self):
        replies = [response(seed=42+i) for i in range(5)]
        for reply in replies:
            reply.finish_reason = "MAX_TOKENS"
        record = self.generate(self.engine(replies), [0])[0]
        self.assertEqual(record["status"], "failed_verification")
        self.assertIsNone(record["narrative"])
        self.assertEqual(len(record["attempts"]), 5)
        self.assertTrue(all(not a["ok"] for a in record["attempts"]))

    def test_cannot_restore_truncated_delivery(self):
        record = self.generate(self.engine([response()]), [0])[0]
        record["attempts"][0]["completion"]["finish_reason"] = "MAX_TOKENS"
        path = self.out.with_name(self.out.name + ".resume") / "jet-0.json"
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "inconsistent status"):
            self.generate(self.engine([]), [0])

    def test_resume_only_missing_and_technical_failures(self):
        rows = [2, 0, 3, 1]
        first = self.engine([response(), *[response("wrong") for _ in range(5)], TimeoutError()])
        with self.assertRaisesRegex(RuntimeError, "1 jet"):
            self.generate(first, rows)
        self.assertFalse(self.out.exists())
        second = self.engine([response()])
        records = self.generate(second, rows, workers=3)
        second.generator.client.generate.assert_called_once()
        self.assertEqual([r["row"] for r in records], rows)
        self.assertEqual([r["status"] for r in records],
                         ["abstained", "ok", "failed_verification", "ok"])
        self.assertEqual(len(records[2]["attempts"]), 5)
        self.assertEqual(len(records[3]["attempts"]), 1)
        self.assertIn("TimeoutError", records[3]["request_errors"][0]["error"])
        self.assertEqual([json.loads(s) for s in self.out.read_text().splitlines()], records)
        self.assertEqual(self.generate(second, rows), records)
        second.generator.client.generate.assert_called_once()

    def test_later_worker_is_durable_when_first_jet_is_interrupted(self):
        saved = threading.Event()

        def write(path, text):
            atomic_write(path, text)
            if path.name == "jet-1.json":
                saved.set()

        def reply(system, prompt, **kwargs):
            if '"jet_id": 100' in prompt:
                saved.wait(timeout=5)
                raise KeyboardInterrupt()
            return response()

        with patch("narrative.orchestrator.atomic_write", side_effect=write):
            with self.assertRaises(KeyboardInterrupt):
                self.generate(self.engine(reply), [0, 1], workers=2)
        self.assertTrue(saved.is_set())
        second = self.engine([response()])
        records = self.generate(second, [0, 1])
        second.generator.client.generate.assert_called_once()
        self.assertIn('"jet_id": 100', second.generator.client.generate.call_args.args[1])
        self.assertEqual([r["row"] for r in records], [0, 1])

    def test_interrupted_refinement_restores_exact_request(self):
        replies = [response("bad"), response("[DEC]qcd[/DEC]", 43)]
        first = self.engine([*replies, KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            self.generate(first, [1])
        self.assertFalse(self.out.exists())
        expected_call = first.generator.client.generate.call_args
        # A failed retry must not consume the interrupted refinement slot.
        second = self.engine([TimeoutError()])
        with self.assertRaises(RuntimeError):
            self.generate(second, [1])
        last = self.engine([response(seed=44)])
        rec = self.generate(last, [1])[0]
        self.assertEqual(last.generator.client.generate.call_args_list, [expected_call])
        self.assertEqual([a["seed"] for a in rec["attempts"]], [42, 43, 44])
        self.assertEqual(rec["attempts"][-1]["kind"], "refine")
        self.assertEqual(rec["request_errors"][0]["attempt"], 2)
        self.assertEqual(rec["status"], "ok")

    def test_resume_rejects_changed_run_before_any_request(self):
        with self.assertRaises(RuntimeError):
            self.generate(self.engine([TimeoutError(), response()]), [0, 1])
        engine = self.engine([])
        with self.assertRaisesRegex(ValueError, "sample"):
            self.generate(engine, [1, 0])
        engine.cfg["llm"]["temperature"] = 0.8
        with self.assertRaisesRegex(ValueError, "settings"):
            self.generate(engine, [0, 1])
        engine.generator.client.generate.assert_not_called()
        engine = self.engine([])
        engine.generator.refine_template += " changed"
        with self.assertRaisesRegex(ValueError, "refinement"):
            self.generate(engine, [0, 1])
        engine.generator.client.generate.assert_not_called()

    def test_lock_duplicate_rows_and_legacy_results(self):
        engine = self.engine([])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.generate(engine, [0, 0])
        self.out.write_text("legacy data")
        with self.assertRaisesRegex(ValueError, "no resume manifest"):
            self.generate(engine, [0])
        self.assertEqual(self.out.read_text(), "legacy data")
        engine.generator.client.generate.assert_not_called()
        path = self.out.with_name("locked.jsonl")
        with locked_run(path, {}):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with locked_run(path, {}):
                    self.fail("concurrent writer acquired the lock")

    def test_duplicate_checkpoint_blocks_resume(self):
        with self.assertRaises(RuntimeError):
            self.generate(self.engine([TimeoutError(), response()]), [0, 1])
        state = self.out.with_name(self.out.name + ".resume")
        (state / "jet-7.json").write_bytes((state / "jet-1.json").read_bytes())
        engine = self.engine([])
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
            self.generate(engine, [0, 1])
        engine.generator.client.generate.assert_not_called()

