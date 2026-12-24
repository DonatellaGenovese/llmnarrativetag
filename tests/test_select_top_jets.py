"""Tests for the shared, uniform evaluation sample."""
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from narrative.select_top_jets import draw_rows, make_sample


class UniformSampleTest(unittest.TestCase):
    def setUp(self):
        self.obs = pd.DataFrame({"a": np.arange(600), "b": 1.0}, index=np.arange(100, 700))
        self.obs.iloc[10, 0] = np.nan
        self.obs.iloc[24, 1] = np.nan

    def test_draw_matches_uniform_choice_on_complete_rows(self):
        rows, size = draw_rows(self.obs, 500, 3)
        pool = np.delete(np.arange(600), [10, 24])
        self.assertEqual(size, 598)
        self.assertEqual(rows, sorted(np.random.default_rng(3).choice(pool, 500, replace=False)))
        self.assertEqual(len(set(rows)), 500)
        self.assertEqual(rows, draw_rows(self.obs, 500, 3)[0])
        self.assertNotEqual(rows, draw_rows(self.obs, 500, 4)[0])
        with self.assertRaises(ValueError):
            draw_rows(self.obs, 599, 3)

    def test_diagnostics_and_abstention_do_not_change_sample(self):
        df = self.obs.assign(jet_id=np.arange(1000, 1600), label=0, t=1)
        builder = Mock(obs=["a", "b"])

        abstain_all = False

        def build(frame, i):
            return {"artefact": {"jet_id": int(frame.jet_id.iat[i]),
                                 "decision": "top" if frame.t.iat[i] > 0 else "qcd"},
                    "meta": {"regime": "abstain" if abstain_all else ("full", "caveat", "abstain")[i % 3]}}

        builder.build.side_effect = build
        doc = make_sample(df, builder, 500, 3)
        self.assertEqual(builder.build.call_count, 500)
        self.assertEqual(doc["correct"], 500)
        self.assertEqual(doc["n_unique"], 500)
        self.assertEqual([d["jet_id"] for d in doc["diagnostics"]], [i+1000 for i in doc["jets"]])
        regimes = doc["regimes_at_selection"]
        self.assertTrue(all(regimes.values()))
        self.assertEqual(doc["n_narratable"], 500 - regimes["abstain"])
        abstain_all = True
        other = make_sample(df.assign(label=np.arange(600) % 2, t=-1), builder, 500, 3)
        self.assertEqual(other["jets"], doc["jets"])
        self.assertEqual(other["n_narratable"], 0)
        self.assertEqual(other["predictions"], {"qcd": 500})

    def test_nonfinite_values_are_ineligible_before_imputation(self):
        obs = pd.DataFrame({"m": [np.nan, np.inf, 100., -np.inf]})
        self.assertEqual(draw_rows(obs, 1, 3), ([2], 1))

    def test_duplicate_ids_fail_before_assessment(self):
        builder = Mock(obs=["a", "b"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            make_sample(self.obs.assign(jet_id=42), builder, 500, 3)
        builder.build.assert_not_called()

