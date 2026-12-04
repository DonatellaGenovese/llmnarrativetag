"""Tests of the top-tagging gate calibration (narrative.gate_top).

    python -m unittest tests.test_gate_top        # or: pytest tests/
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from narrative.gate_top import (REGIME_ABSTAIN, REGIME_CAVEAT, REGIME_FULL, TopGate, agree,
                                calibrate_caveat_pp, rank_pct, reference, regimes, shares)


def synthetic(n=20000, seed=0):
    """Correlated tagger and surrogate scores, a few percent of sign flips."""
    rng = np.random.default_rng(seed)
    t = rng.normal(0.0, 3.0, n)
    g = 0.9 * t + rng.normal(0.0, 0.8, n)
    return reference(t, g)


class TestCalibration(unittest.TestCase):

    def test_threshold_is_inverted_cdf_quantile_of_agreeing_jets(self):
        t, g, _, _, rt, rg = synthetic()
        keep = agree(t, g)
        diff = np.abs(rt - rg)[keep]
        for target in (0.1, 0.2, 0.3, 0.4):
            x = calibrate_caveat_pp(t, g, rt, rg, target)
            self.assertEqual(x, float(np.quantile(diff, 1 - target, method="inverted_cdf")))
            self.assertIn(x, set(diff.tolist()))  # an observed discrepancy

    def test_abstained_jets_do_not_move_the_threshold(self):
        t, g, _, _, rt, rg = synthetic()
        x = calibrate_caveat_pp(t, g, rt, rg, 0.3)
        # Give every abstained jet an extreme rank difference: X must not change.
        rg2 = rg.copy()
        rg2[~agree(t, g)] = np.where(rt[~agree(t, g)] > 50, 0.0, 100.0)
        self.assertEqual(x, calibrate_caveat_pp(t, g, rt, rg2, 0.3))

    def test_warning_rate_constraint_and_minimality(self):
        t, g, _, _, rt, rg = synthetic()
        diff = np.abs(rt - rg)[agree(t, g)]
        for target in (0.05, 0.1, 0.2, 0.3, 0.4, 0.75):
            x = calibrate_caveat_pp(t, g, rt, rg, target)
            reg = regimes(t, g, rt, rg, x)
            self.assertLessEqual(shares(reg)["caveat_of_kept"], target)
            # The next observed value below X would break the constraint.
            below = diff[diff < x]
            if below.size:
                reg_lo = regimes(t, g, rt, rg, below.max())
                self.assertGreater(shares(reg_lo)["caveat_of_kept"], target)

    def test_tied_discrepancies(self):
        # 10 agreeing jets; rank differences 1, 2, 2, 2, 2, 2, 3, 4, 5, 6.
        d = np.array([1, 2, 2, 2, 2, 2, 3, 4, 5, 6], dtype=float)
        t = np.ones(10)
        g = np.ones(10)
        rt, rg = np.full(10, 50.0), 50.0 + d
        # Target 0.5: 1 - 0.5 = 0.5 -> 5th sorted value = 2. Caveat = d > 2 -> 4/10.
        x = calibrate_caveat_pp(t, g, rt, rg, 0.5)
        self.assertEqual(x, 2.0)
        self.assertAlmostEqual(shares(regimes(t, g, rt, rg, x))["caveat_of_kept"], 0.4)
        # Target 0.8: 0.2 -> 2nd sorted value = 2 again; the tie keeps caveat at 0.4, not 0.8.
        x = calibrate_caveat_pp(t, g, rt, rg, 0.8)
        self.assertEqual(x, 2.0)
        self.assertAlmostEqual(shares(regimes(t, g, rt, rg, x))["caveat_of_kept"], 0.4)
        # Target 0.9: 0.1 -> 1st sorted value = 1 -> caveat 9/10.
        self.assertEqual(calibrate_caveat_pp(t, g, rt, rg, 0.9), 1.0)
        # Target 0: the maximum, so nothing is a caveat.
        x = calibrate_caveat_pp(t, g, rt, rg, 0.0)
        self.assertEqual(x, 6.0)
        self.assertEqual(shares(regimes(t, g, rt, rg, x))["caveat_of_kept"], 0.0)

    def test_invalid_target(self):
        t, g, _, _, rt, rg = synthetic(200)
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                calibrate_caveat_pp(t, g, rt, rg, bad)

    def test_no_agreeing_jet(self):
        t = np.array([1.0, 2.0, -1.0])
        g = np.array([-1.0, -2.0, 1.0])
        with self.assertRaises(ValueError):
            calibrate_caveat_pp(t, g, np.zeros(3), np.zeros(3), 0.3)


class TestAbstention(unittest.TestCase):

    def test_abstain_iff_decisions_differ_whatever_the_threshold(self):
        t, g, _, _, rt, rg = synthetic()
        differ = (t > 0) != (g > 0)
        self.assertTrue(differ.any())
        for x in (0.0, 5.0, 1e9):
            reg = regimes(t, g, rt, rg, x)
            np.testing.assert_array_equal(reg == REGIME_ABSTAIN, differ)
            # Caveat and full only among agreeing jets, split by the strict >.
            caveat = ~differ & (np.abs(rt - rg) > x)
            np.testing.assert_array_equal(reg == REGIME_CAVEAT, caveat)
            np.testing.assert_array_equal(reg == REGIME_FULL, ~differ & ~caveat)

    def test_threshold_equal_to_discrepancy_is_full(self):
        reg = regimes([1.0], [1.0], [50.0], [57.5], 7.5)
        self.assertEqual(reg[0], REGIME_FULL)
        reg = regimes([1.0], [1.0], [50.0], [57.6], 7.5)
        self.assertEqual(reg[0], REGIME_CAVEAT)


class TestTopGateCompatibility(unittest.TestCase):

    def test_gate_json_loads(self):
        t, g, srt_t, srt_g, rt, rg = synthetic(5000)
        x = calibrate_caveat_pp(t, g, rt, rg, 0.3)
        with tempfile.TemporaryDirectory() as d:
            np.savez_compressed(Path(d) / "gate_reference.npz", t=srt_t, g=srt_g)
            (Path(d) / "gate.json").write_text(json.dumps({
                "caveat_pp": x, "target_caveat": 0.3, "method": "empirical_quantile",
                "quantile_prob": 0.7, "quantile_method": "inverted_cdf"}))
            gate = TopGate(Path(d))
            self.assertEqual(gate.caveat_pp, x)
            for i in range(0, 5000, 499):
                out = gate(float(t[i]), float(g[i]))
                want = regimes([t[i]], [g[i]], rank_pct([t[i]], srt_t), rank_pct([g[i]], srt_g), x)[0]
                self.assertEqual(out["regime"], want)


if __name__ == "__main__":
    unittest.main()
