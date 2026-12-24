"""Regression tests for the type of each numeric tag occurrence."""
import unittest

from narrative.verifier import verify


class NumericTagTest(unittest.TestCase):
    def test_word_in_repeated_numeric_tag_fails_in_either_order(self):
        valid = "[Z]4.99[/Z]"
        invalid = "[Z]incorrect[/Z]"
        for text in (valid + invalid, invalid + valid):
            with self.subTest(text=text):
                report = verify(text, {"score_tagger": 4.99})
                self.assertFalse(report.ok)
                self.assertEqual([(v.kind, v.tag) for v in report.violations],
                                 [("malformed_tag", "Z")])

    def test_word_alone_does_not_satisfy_required_number(self):
        report = verify("[Z]incorrect[/Z]", {"score_tagger": 4.99})
        self.assertEqual({v.kind for v in report.violations}, {"malformed_tag", "missing_tag"})

    def test_feature_tags_are_checked_even_without_completeness(self):
        art = {"decision": "top", "other_class": "qcd",
               "features": [{"i": "01", "name": "m", "value": 170, "phi": -1, "rarity": 8}]}
        for tag in ("V01", "I01", "R01"):
            with self.subTest(tag=tag):
                report = verify(f"[{tag}]not-a-number[/{tag}]", art, require_complete=False)
                self.assertEqual([(v.kind, v.tag) for v in report.violations],
                                 [("malformed_tag", tag)])

    def test_valid_repeats_and_readings_still_pass(self):
        report = verify("[Z]4.99[/Z] [Z]4.990[/Z] [GP]49[/GP] [GQ]worse[/GQ]",
                        {"score_tagger": 4.99, "recon_pct": 49})
        self.assertTrue(report.ok, report.violations)

    def test_wrong_numbers_and_unknown_words_keep_their_categories(self):
        report = verify("[Z]5.99[/Z] [Unknown]text[/Unknown]", {"score_tagger": 4.99})
        self.assertEqual([v.kind for v in report.violations], ["wrong_value", "unknown_tag"])


class DecisionTagTest(unittest.TestCase):
    def test_decision_is_versioned(self):
        art = {"decision": "top"}
        for version in (None, "top-v16", "top-v17"):
            self.assertTrue(verify("Assigned to top", art, prompt_id=version).ok)
        report = verify("Assigned to top", art, prompt_id="top-v18")
        self.assertEqual([(v.kind, v.tag) for v in report.violations], [("missing_tag", "DEC")])

    def test_check_every_occurrence_and_correct_with_teacher_class(self):
        from narrative.feedback import failure_lines

        for decision, other in (("top", "qcd"), ("qcd", "top")):
            art = {"decision": decision, "other_class": other}
            correct = f"[DEC]{decision}[/DEC]"
            self.assertTrue(verify(correct, art, prompt_id="top-v18").ok)
            wrong = verify(f"{correct} [DEC]{other}[/DEC]", art, prompt_id="top-v18")
            self.assertEqual([(v.kind, v.tag) for v in wrong.violations], [("wrong_reading", "DEC")])
            self.assertIn(correct, failure_lines(wrong.violations)[0])

    def test_reports_and_judges_use_the_recorded_contract(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from evaluation.judge import load_from_runs
        from narrative.blocks_report import attempts_to_pass, score_file

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample_model.jsonl"
            def record(jet, version, text):
                return json.dumps(dict(jet_id=jet, regime="full", status="ok", prompt_id=version,
                                       artefact={"decision": "qcd"},
                                       attempts=[{"attempt": 0, "completion": {"text": text}}]))
            path.write_text("\n".join([record(1, "top-v17", "qcd"),
                                       record(2, "top-v18", "qcd"),
                                       record(3, "top-v18", "[DEC]qcd[/DEC]")]))
            self.assertEqual(attempts_to_pass(path, {}), {1: 1, 2: 0, 3: 1})
            scores = score_file(path, {})
            self.assertEqual([scores[i]["TOTAL"] for i in (1, 2, 3)], [True, False, True])
            self.assertFalse(scores[2]["Comp"])
            accepted = load_from_runs(path.parent, "sample", ["model"], True)
            self.assertEqual(set(accepted), {"model-1", "model-3"})
            self.assertEqual(accepted["model-3"]["text"], "qcd")
