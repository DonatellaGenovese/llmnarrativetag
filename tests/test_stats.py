"""Reference statistics are built on the validation split and used frozen for
test artefacts (narrative.stats, narrative.artefact).

    python -m unittest tests.test_stats        # or: pytest tests/

The integration tests at the end need the real feature tables, surrogate and
config, and are skipped when they are not on disk.
"""

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from narrative.stats import (N_GRID, ReferenceStats, _grid, _pct_below, build_stats, decisions,
                             reference_dataset)

REPO = Path(__file__).resolve().parents[1]
OBS = ["m", "tau32"]


class LinearModel:
    """Stands in for the EBM: predict() and intercept_ are all build_stats uses."""

    intercept_ = 0.5

    def predict(self, x):
        return self.intercept_ + 0.01 * x["m"].to_numpy() - 2.0 * x["tau32"].to_numpy()

    def eval_terms(self, x):
        return np.column_stack((0.01 * x["m"], -2.0 * x["tau32"]))


def table(n, seed, shift):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "jet_id": np.arange(n),
        "t": rng.normal(0.0, 4.0, n) + shift,
        "m": rng.normal(120.0 + 10 * shift, 40.0, n),
        "tau32": rng.uniform(0.2, 0.9, n),
    })


class TestReferenceSplit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        # Val and test drawn differently, so that a grid built on the wrong one
        # is visibly wrong.
        cls.val, cls.test = table(20000, 1, 0.0), table(20000, 2, 3.0)
        cls.val.to_parquet(d / "features_val.parquet")
        cls.test.to_parquet(d / "features_test.parquet")
        joblib.dump({"ebm": LinearModel(), "obs": OBS, "raw_medians": {"m": 123.0, "tau32": 0.4},
                     "clip": {"t_clip_lo": -10.0, "t_clip_hi": 10.0}},
                    d / "ebm.joblib")
        cls.cfg = {"inputs": {"features": "features_test.parquet", "model": "ebm.joblib",
                              "reference": "features_val.parquet"}}
        cls.d = d
        cls.stats = build_stats(reference_dataset(cls.cfg, d), d / "ebm.joblib")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_metadata_names_the_validation_split(self):
        self.assertEqual(self.stats.split, "val")
        self.assertTrue(self.stats.source.endswith("features_val.parquet"))
        self.assertEqual(self.stats.n, len(self.val))

    def test_grids_are_the_validation_distributions(self):
        v = self.val
        t_clip = np.clip(v["t"].to_numpy(), -10.0, 10.0)
        dec = decisions(v["t"].to_numpy())  # the tagger's decision, not a label
        for c in ("top", "qcd"):
            np.testing.assert_array_equal(self.stats.score_grid[c], _grid(np.abs(t_clip[dec == c])))
            for name in OBS:
                np.testing.assert_array_equal(self.stats.obs_grid[f"{name}|{c}"],
                                              _grid(v[name].to_numpy()[dec == c]))
        g = LinearModel().predict(v[OBS])
        np.testing.assert_array_equal(self.stats.resid_grid, _grid(np.abs(t_clip - g)))
        self.assertEqual(self.stats.n_by_class["top"], int((dec == "top").sum()))

    def test_imputation_shared_by_stats_gate_and_terms(self):
        from narrative.artefact import ArtefactBuilder
        from narrative.gate_top import _predict
        from surrogate.train_surrogates_top import prepare_raw_X

        model = self.d / "ebm.joblib"
        data = pd.DataFrame({"jet_id": [20, 21, 22, 23], "t": [1., 2., -1., -2.],
                             "tau32": [np.inf, 0.6, 0.5, 0.3],
                             "m": [np.nan, 101., 111., 120.]})
        original = data.copy()
        train = pd.DataFrame({"m": [122., np.nan, 124.], "tau32": [0.2, 0.4, 0.6]})
        _, medians = prepare_raw_X(train, OBS)
        self.assertEqual(medians, joblib.load(model)["raw_medians"])
        x, _ = prepare_raw_X(data, OBS, medians)
        np.testing.assert_array_equal(x[0], [123., 0.4])
        expected = LinearModel().predict(pd.DataFrame(x, columns=OBS))
        np.testing.assert_array_equal(_predict(model, data), expected)

        data.to_parquet(self.d / "incomplete.parquet")
        stats = build_stats(self.d / "incomplete.parquet", model)
        np.testing.assert_array_equal(stats.resid_grid, _grid(np.abs(data["t"] - expected)))
        # Only the single measured top-class value belongs to each feature grid.
        np.testing.assert_array_equal(stats.obs_grid["m|top"], 101.)
        np.testing.assert_array_equal(stats.obs_grid["tau32|top"], 0.6)

        cfg = yaml.safe_load(CFG.read_text())
        cfg["abstention"].pop("gate", None)
        builder = ArtefactBuilder(model, stats, cfg)
        rec = builder.build(data, 0)
        self.assertEqual(rec["meta"]["imputed_observables"], OBS)
        self.assertEqual(rec["meta"]["g_hat"], round(expected[0], 4))
        self.assertEqual([(f["value"], f["phi"]) for f in rec["artefact"]["features"]],
                         [(123., 1.23), (0.4, -0.8)])
        self.assertNotIn("imputed_observables", builder.build(data, 1)["meta"])
        pd.testing.assert_frame_equal(data, original)

    def test_missing_training_median_is_not_learned_from_validation(self):
        from surrogate.preprocessing import impute_observables
        for medians in ({}, {"m": np.nan}):
            with self.assertRaisesRegex(ValueError, "training median for m"):
                impute_observables(pd.DataFrame({"m": [np.nan, 55.]}), ["m"], medians)

    def test_not_the_test_distribution(self):
        dec = decisions(self.test["t"].to_numpy())
        wrong = _grid(self.test["m"].to_numpy()[dec == "qcd"])
        self.assertFalse(np.allclose(self.stats.obs_grid["m|qcd"], wrong))

    def test_frozen_roundtrip(self):
        out = self.stats.save(self.d / "stats")
        back = ReferenceStats.load(out)
        self.assertEqual(back.split, "val")
        self.assertEqual(json.loads((out / "meta.json").read_text())["split"], "val")
        for k, v in self.stats.obs_grid.items():
            np.testing.assert_array_equal(back.obs_grid[k], v)

    def test_test_percentiles_match_the_validation_sample(self):
        # A test jet's percentile is its position in the validation sample of
        # the class, to the grid's resolution (100 / N_GRID).
        dec = decisions(self.val["t"].to_numpy())
        ref = np.sort(self.val["m"].to_numpy()[dec == "qcd"])
        for value in self.test["m"].to_numpy()[:200]:
            got = self.stats.obs_percentile("m", "qcd", float(value))
            want = 100.0 * np.searchsorted(ref, value, side="right") / len(ref)
            self.assertLess(abs(got - want), 2 * 100.0 / N_GRID + 100.0 / len(ref))

    def test_reference_must_be_set_and_distinct(self):
        with self.assertRaises(ValueError):
            reference_dataset({"inputs": {"features": "features_test.parquet"}}, self.d)
        with self.assertRaises(ValueError):
            reference_dataset({"inputs": {"features": "features_test.parquet",
                                          "reference": "./features_test.parquet"}}, self.d)

    def test_old_stats_without_split_read_as_test(self):
        out = self.stats.save(self.d / "old")
        meta = json.loads((out / "meta.json").read_text())
        meta.pop("split")
        (out / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(ReferenceStats.load(out).split, "test")


CFG = REPO / "narrative/configs/narrative_top.yaml"


def _real():
    try:
        cfg = yaml.safe_load(CFG.read_text())
        return all((REPO / p).exists() for p in (cfg["inputs"]["features"], cfg["inputs"]["reference"],
                                                  cfg["inputs"]["model"], cfg["outputs"]["stats"]))
    except Exception:
        return False


@unittest.skipUnless(_real(), "feature tables, surrogate or reference stats not on disk")
class TestRealPipeline(unittest.TestCase):
    """The configured pipeline: test artefacts against the frozen val stats."""

    @classmethod
    def setUpClass(cls):
        from narrative.artefact import ArtefactBuilder
        cls.cfg = yaml.safe_load(CFG.read_text())
        cls.stats = ReferenceStats.load(REPO / cls.cfg["outputs"]["stats"])
        cls.builder = ArtefactBuilder(REPO / cls.cfg["inputs"]["model"], cls.stats, cls.cfg)
        cls.test = pd.read_parquet(REPO / cls.cfg["inputs"]["features"])

    def test_configured_stats_are_validation(self):
        self.assertEqual(self.stats.split, "val")
        self.assertEqual(Path(self.stats.source).resolve(),
                         (REPO / self.cfg["inputs"]["reference"]).resolve())
        self.assertNotEqual(Path(self.stats.source).resolve(),
                            (REPO / self.cfg["inputs"]["features"]).resolve())

    def test_artefacts_are_test_jets_read_against_val(self):
        floor = 10.0 ** (-self.builder.r_pct)
        for row in range(0, 400000, 40000):
            rec = self.builder.build(self.test, row)
            a, meta = rec["artefact"], rec["meta"]
            self.assertEqual(a["jet_id"], int(self.test["jet_id"].iloc[row]))  # a test jet
            self.assertEqual(meta["stats_split"], "val")
            for f in a["features"]:
                pct = self.stats.obs_percentile(f["name"], a["other_class"], float(self.test[f["name"]].iloc[row]))
                pct = min(max(pct, floor), 100.0 - floor)
                self.assertEqual(f["pct"], round(pct, self.builder.r_pct))


if __name__ == "__main__":
    unittest.main()
