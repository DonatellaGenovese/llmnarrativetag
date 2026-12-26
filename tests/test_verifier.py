"""Regression tests for the type of each numeric tag occurrence."""
import unittest

from narrative.verifier import verify


class NumericTagTest(unittest.TestCase):
    def test_equivalent_decimal_spellings_pass(self):
        art = {"decision": "qcd", "score_pct": 45, "score_tagger": 2.34}
        for value in ("2.34", "2.340", "+2.34", "02.3400"):
            with self.subTest(value=value):
                text = f"[DEC]qcd[/DEC] [ZP]45.0[/ZP] [Z]{value}[/Z]"
                report = verify(text, art, prompt_id="top-v20")
                self.assertTrue(report.ok, report.violations)

    def test_decimal_comparison_has_zero_tolerance(self):
        for value in ("2.3", "2.35", "-2.34", "2.34000000000000001"):
            with self.subTest(value=value):
                report = verify(f"[Z]{value}[/Z]", {"score_tagger": 2.34})
                self.assertEqual([v.kind for v in report.violations], ["wrong_value"])

    def test_feedback_preserves_json_numbers_for_missing_and_wrong_tags(self):
        from narrative.feedback import failure_lines

        art = {"score_pct": 45, "score_tagger": 9.0}
        for text in ("", "[ZP]46[/ZP] [Z]8[/Z]"):
            with self.subTest(text=text):
                lines = failure_lines(verify(text, art).violations)
                self.assertEqual(len(lines), 2)
                feedback = " ".join(lines)
                self.assertIn("[ZP]45[/ZP]", feedback)
                self.assertIn("[Z]9.0[/Z]", feedback)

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


class ObservableNameTest(unittest.TestCase):
    art = {"features": [{"name": "tau21", "phi": 1}, {"name": "tau32", "phi": -1}],
           "decision": "top", "other_class": "qcd"}

    def test_explicit_spellings_also_work_next_to_punctuation(self):
        for name in ("tau21", "tau2/tau1", "tau2/1", "tau2_1",
                     "tau32", "tau3/tau2", "tau3/2", "tau3_2"):
            with self.subTest(name=name):
                report = verify(f"The ratio ({name}) is low.", self.art, require_complete=False)
                self.assertTrue(report.ok, report.violations)

    def test_punctuation_and_bare_numbers_cannot_hide_behind_names(self):
        for text in ("tau3.2", "tau3.1", "tau3+2", "tau3*2", "tau3-2", "tau3/1",
                     "tau3/20", "xtau3/2", "tau3/2x", "tau2/1 = 0.3", "tau32 175GeV"):
            with self.subTest(text=text):
                report = verify(text, self.art, require_complete=False)
                self.assertEqual([v.kind for v in report.violations], ["untagged_number"])

    def test_aliases_require_the_corresponding_observable(self):
        glossary = {"tau21": {}}
        self.assertTrue(verify("tau2/1", {}, glossary).ok)
        self.assertFalse(verify("tau3/2", {}, glossary).ok)

    def test_glossary_formula_requires_its_operators(self):
        glossary = {"C3_double_b1": {"meaning": "C3 uses e4*e2/e3^2."}}
        self.assertTrue(verify("C3_double_b1 (C3) uses e4*e2/e3^2.", {}, glossary).ok)
        self.assertFalse(verify("C3 uses e4+e2/e3^2.", {}, glossary).ok)


class ClosingTagTest(unittest.TestCase):
    def test_mismatch_only_fails_format_and_total(self):
        from narrative.blocks_report import _score_records
        from narrative.feedback import failure_lines

        art = {"score_pct": 72, "decision": "top"}
        text = "[DEC]top[/DEC] [ZP]72[/Z]"
        report = verify(text, art, prompt_id="top-v19")
        self.assertEqual([(v.kind, v.tag) for v in report.violations], [("malformed_tag", "ZP")])
        self.assertEqual(report.tags_found, report.tags_required)
        lines = failure_lines(report.violations)
        self.assertEqual(len(lines), 1)
        self.assertIn("[/ZP]", lines[0])

        record = dict(jet_id=1, artefact=art, prompt_id="top-v19", status="failed",
                      attempts=[{"completion": {"text": text}}])
        scores, delivery = _score_records([record], {}, "final", check_delivery=True)
        self.assertEqual(scores[1], dict(Faith=True, Comp=True, Form=False,
                                         NoBare=True, Read=True, TOTAL=False))
        self.assertEqual(delivery[1], 0)

    def test_opener_identifies_each_value_even_when_repeated(self):
        art = {"score_pct": 72, "decision": "qcd"}
        valid = "[ZP]72[/ZP] [DEC]qcd[/DEC]"
        for extra, kinds in [
            ("[ZP]72[/]", ["malformed_tag"]),
            ("[ZP]71[/Z]", ["malformed_tag", "wrong_value"]),
            ("[DEC]qcd[/D]", ["malformed_tag"]),
            ("[DEC]top[/D]", ["malformed_tag", "wrong_reading"]),
        ]:
            with self.subTest(extra=extra):
                report = verify(valid + extra, art, prompt_id="top-v19")
                self.assertCountEqual([v.kind for v in report.violations], kinds)

    def test_wrong_closer_does_not_supply_missing_field_or_hide_bare_number(self):
        art = {"score_tagger": 3.0, "score_pct": 72}
        report = verify("[ZP]72[/Z] and 3.0", art)
        self.assertCountEqual([(v.kind, v.tag) for v in report.violations],
                              [("malformed_tag", "ZP"), ("missing_tag", "Z"),
                               ("untagged_number", None)])

    def test_mismatched_index_and_word_still_count_as_present(self):
        art = {"decision": "top", "other_class": "qcd",
               "features": [{"i": "01", "name": "m", "phi": -1, "rarity": 8}]}
        text = "[I01]-1[/I0] [R01]8[/R01] [Q01]unusual[/Q01] [D01]qcd[/D10]"
        report = verify(text, art)
        self.assertCountEqual([(v.kind, v.tag) for v in report.violations],
                              [("malformed_tag", "I01"), ("malformed_tag", "D01")])


class ResidualBracketTest(unittest.TestCase):
    def test_stray_brackets_fail_format_on_otherwise_valid_text(self):
        art = {"decision": "top", "score_tagger": 9.0}
        valid = "[DEC]top[/DEC] [Z]9.0[/Z]"
        self.assertTrue(verify(valid, art, prompt_id="top-v20").ok)
        for extra in ("[pT estimate]", "[ DEC ]top[/ DEC ]", "[[Z]9.0[/Z]]",
                      "[/]", "[DEC", "[]", "[", "]", "[pT]", "[V04]"):
            with self.subTest(extra=extra):
                report = verify(valid + " " + extra, art, prompt_id="top-v20")
                self.assertFalse(report.ok)
                self.assertEqual({v.kind for v in report.violations}, {"malformed_tag"})

    def test_bracketed_phrase_produces_one_diagnostic(self):
        report = verify("[high mass]", {})
        self.assertEqual([v.kind for v in report.violations], ["malformed_tag"])
        self.assertIn("[high mass]", report.violations[0].detail)

    def test_bracketed_measurement_still_counts_as_bare(self):
        report = verify("[mass 172 GeV]", {})
        self.assertCountEqual([v.kind for v in report.violations],
                              ["malformed_tag", "untagged_number"])


class ZeroDirectionTest(unittest.TestCase):
    def test_sign_boundary_for_both_classes(self):
        from narrative.verifier import direction_word

        for decision, other in (("top", "qcd"), ("qcd", "top")):
            for phi, expected in ((-0.01, other), (-0.0, decision), (0.0, decision), (0.01, decision)):
                with self.subTest(decision=decision, phi=phi):
                    self.assertEqual(direction_word(phi, decision, other), expected)

    def test_zero_preserves_required_and_optional_direction_tags(self):
        for decision, other in (("top", "qcd"), ("qcd", "top")):
            features = [{"name": f"obs{i}", "i": f"{i:02d}", "phi": 0.0, "rarity": 8}
                        for i in range(1, 7)]
            art = {"decision": decision, "other_class": other, "features": features}
            text = f"[DEC]{decision}[/DEC]" + "".join(
                f"[I{i}]0[/I{i}][D{i}]{decision}[/D{i}][R{i}]8[/R{i}][Q{i}]unusual[/Q{i}]"
                for i in ("01", "02", "03", "04", "05")
            ) + "[I06]0[/I06]"
            for sample, errors in [
                (text, []),
                (text + f"[D06]{decision}[/D06]", []),
                (text + f"[D06]{other}[/D06]", [("wrong_reading", "D06")]),
                (text.replace(f"[D05]{decision}[/D05]", ""), [("missing_tag", "D05")]),
            ]:
                with self.subTest(decision=decision, sample=sample):
                    report = verify(sample, art, prompt_id="top-v21")
                    self.assertEqual([(v.kind, v.tag) for v in report.violations], errors)


class WordCaseTest(unittest.TestCase):
    art = {"decision": "qcd", "other_class": "top", "recon_pct": 50,
           "features": [{"i": "01", "name": "m", "phi": -1, "rarity": 2, "pct": 2}]}
    valid = ("QCD jet [DEC]qcd[/DEC] [GP]50[/GP] [GQ]better[/GQ] [I01]-1[/I01] "
             "[D01]top[/D01] [R01]2[/R01] [Q01]extreme[/Q01] [S01]low[/S01]")

    def test_each_tag_and_repeated_occurrence_requires_lowercase(self):
        from narrative.feedback import failure_lines

        for tag, word in [("DEC", "QCD"), ("GQ", "Better"), ("D01", "TOP"),
                          ("Q01", "ExTrEmE"), ("S01", "Low")]:
            with self.subTest(tag=tag):
                text = self.valid + f" [{tag}]{word}[/{tag}]"
                report = verify(text, self.art, prompt_id="top-v20")
                self.assertEqual([(v.kind, v.tag) for v in report.violations], [("wrong_case", tag)])
                line, = failure_lines(report.violations)
                self.assertIn("FORMAT ERROR", line)
                self.assertIn(f"[{tag}]{word.lower()}[/{tag}]", line)

    def test_case_and_reading_are_scored_independently(self):
        from narrative.blocks_report import _score_records
        from narrative.feedback import failure_lines

        for word, form, read in [("extreme", True, True), ("Extreme", False, True),
                                 ("unusual", True, False), ("Unusual", False, False)]:
            with self.subTest(word=word):
                text = self.valid.replace("extreme", word)
                record = dict(jet_id=1, artefact=self.art, prompt_id="top-v20",
                              attempts=[{"completion": {"text": text}}])
                scores, _ = _score_records([record], {}, "final")
                self.assertEqual(scores[1], dict(Faith=True, Comp=True, NoBare=True,
                                                 Form=form, Read=read, TOTAL=form and read))
                report = verify(text, self.art, prompt_id="top-v20")
                for line in failure_lines(report.violations):
                    self.assertIn("[Q01]extreme[/Q01]", line)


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
