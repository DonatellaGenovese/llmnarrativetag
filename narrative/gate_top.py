"""Abstention gate for the top-tagging narratives, on decisions and ranks.

Replaces the residual gate |t_clip - g_hat| < 1 / < 2 (logit units). That gate
depends on the teacher's logit scale: its thresholds were set on an earlier
teacher (69.5% full, 7.1% abstain) and on the seed-42 teacher they give 50%
full, 29% caveat, 21% abstain. It also abstains on jets both models are sure
of: 48% of its abstentions have |t| >= 5, where t = 8 against g_hat = 5.5 is a
2.5-logit residual between two confident, agreeing verdicts.

This gate:

  abstain   the surrogate takes the other decision: sign(g_hat) != sign(t).
            The phi would explain a decision the surrogate does not take.
  caveat    same decision, but the surrogate places the jet far from where the
            tagger does: |rank(t) - rank(g_hat)| > X percentile points, each
            ranked against its own predictions on the reference jets
            (quantile matching).
  full      otherwise.

Ranks do not move when the logit scale stretches, so neither does the gate.

X is calibrated on the reference (the official val split, which the surrogate
is not fitted on; the narratives are written for test jets), and applied
unchanged to test. It is the empirical quantile, at probability
1 - target_caveat, of |rank(t) - rank(g_hat)| over the reference jets on which
tagger and surrogate take the same decision (the abstained jets have no say in
it), with the inverted-CDF convention: the smallest observed rank difference d
such that at least a share 1 - target_caveat of those jets have a difference
<= d. Since caveat means a difference strictly above X, the caveat share of the
non-abstained reference jets is then at most target_caveat; ties at X keep it
below. --target-caveat defaults to 0.20 (chosen 2026-12-04 from the
sensitivity table of narrative.gate_sensitivity, val -> test: one narrated jet
in five carries a caveat, and the jets it marks have a mean |t - g_hat| about
three times that of the full ones). A new teacher needs only a rerun of this.

Up to 2026-12 X was the smallest of a fixed grid of candidates
(2, 3, 5, 7.5, 10, 15, 20, 30 points) meeting the constraint at 0.30; it chose
7.5. That gate is kept in narrative/outputs/top/gate_grid_7.5/.

    python -m narrative.gate_top                 # calibrate, write gate.json + gate_reference.npz
    python -m narrative.gate_top --target-caveat 0.30 --out <dir>
    python -m narrative.gate_sensitivity         # several targets, val -> test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from surrogate.preprocessing import impute_observables

REGIME_FULL, REGIME_CAVEAT, REGIME_ABSTAIN = "full", "caveat", "abstain"
QUANTILE_METHOD = "inverted_cdf"


def rank_pct(x, ref_sorted: np.ndarray) -> np.ndarray:
    """Percentage of reference values at or below x."""
    return 100.0 * np.searchsorted(ref_sorted, np.asarray(x, dtype=np.float64), side="right") / len(ref_sorted)


def agree(t, g) -> np.ndarray:
    """Tagger and surrogate take the same decision (the complement of abstain)."""
    return (np.asarray(t) > 0) == (np.asarray(g) > 0)


def regimes(t, g, rank_t, rank_g, caveat_pp: float) -> np.ndarray:
    t, g = np.asarray(t), np.asarray(g)
    out = np.full(len(t), REGIME_FULL, dtype=object)
    out[np.abs(np.asarray(rank_t) - np.asarray(rank_g)) > caveat_pp] = REGIME_CAVEAT
    out[~agree(t, g)] = REGIME_ABSTAIN
    return out


def calibrate_caveat_pp(t, g, rank_t, rank_g, target_caveat: float) -> float:
    """X: the inverted-CDF quantile at 1 - target_caveat of |rank_t - rank_g|
    over the jets on which tagger and surrogate agree.

    Raises ValueError for a target outside [0, 1] or not finite, and when no
    jet agrees (there is then nothing to calibrate on)."""
    target_caveat = float(target_caveat)
    if not np.isfinite(target_caveat) or not 0.0 <= target_caveat <= 1.0:
        raise ValueError(f"target_caveat must lie in [0, 1], got {target_caveat}")
    keep = agree(t, g)
    if not keep.any():
        raise ValueError("no reference jet on which tagger and surrogate agree: "
                         "the caveat threshold cannot be calibrated")
    diff = np.abs(np.asarray(rank_t, dtype=np.float64) - np.asarray(rank_g, dtype=np.float64))[keep]
    return float(np.quantile(diff, 1.0 - target_caveat, method=QUANTILE_METHOD))


def shares(reg: np.ndarray) -> dict:
    out = {k: float(np.mean(reg == k)) for k in (REGIME_FULL, REGIME_CAVEAT, REGIME_ABSTAIN)}
    kept = reg != REGIME_ABSTAIN
    out["caveat_of_kept"] = float(np.mean(reg[kept] == REGIME_CAVEAT)) if kept.any() else float("nan")
    return out


def reference(t_ref: np.ndarray, g_ref: np.ndarray):
    """Finite reference jets, the two sorted reference distributions and each
    jet's rank in its own distribution."""
    ok = np.isfinite(t_ref) & np.isfinite(g_ref)
    t_ref, g_ref = t_ref[ok], g_ref[ok]
    srt_t, srt_g = np.sort(t_ref), np.sort(g_ref)
    return t_ref, g_ref, srt_t, srt_g, rank_pct(t_ref, srt_t), rank_pct(g_ref, srt_g)


def load_scores(config: Path, repo: Path):
    """(t, g_hat) on the reference (val) and on test, from the narrative config."""
    cfg = yaml.safe_load(Path(config).read_text())
    model = repo / cfg["inputs"]["model"]
    ref = pd.read_parquet(repo / cfg["abstention"]["reference"])
    test = pd.read_parquet(repo / cfg["inputs"]["features"])
    return (cfg, ref["t"].to_numpy(np.float64), _predict(model, ref),
            test["t"].to_numpy(np.float64), _predict(model, test))


class TopGate:
    """Load a calibrated gate and place jets. `t` is the raw teacher logit."""

    def __init__(self, gate_dir: Path):
        gate_dir = Path(gate_dir)
        self.cfg = json.loads((gate_dir / "gate.json").read_text())
        ref = np.load(gate_dir / "gate_reference.npz")
        self.ref_t, self.ref_g = ref["t"], ref["g"]
        self.caveat_pp = float(self.cfg["caveat_pp"])

    def __call__(self, t: float, g: float) -> dict:
        rt, rg = float(rank_pct([t], self.ref_t)[0]), float(rank_pct([g], self.ref_g)[0])
        reg = str(regimes([t], [g], [rt], [rg], self.caveat_pp)[0])
        return {"regime": reg, "rank_t": rt, "rank_g": rg, "rank_diff": abs(rt - rg)}


def _predict(model: Path, df: pd.DataFrame) -> np.ndarray:
    bundle = joblib.load(model)
    x = impute_observables(df, bundle["obs"], bundle["raw_medians"])
    return np.asarray(bundle["ebm"].predict(x), dtype=np.float64)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=repo / "narrative/configs/narrative_top.yaml")
    p.add_argument("--target-caveat", type=float, default=0.20,
                   help="Max caveat share among the non-abstained reference jets")
    p.add_argument("--out", type=Path, default=None,
                   help="Directory for gate.json and gate_reference.npz "
                        "(default: abstention.gate in the config, the gate the pipeline loads)")
    a = p.parse_args()

    cfg, t_ref, g_ref, t_te, g_te = load_scores(a.config, repo)
    gcfg = cfg["abstention"]
    out_dir = a.out or repo / gcfg["gate"]

    t_ref, g_ref, srt_t, srt_g, rt, rg = reference(t_ref, g_ref)
    x = calibrate_caveat_pp(t_ref, g_ref, rt, rg, a.target_caveat)
    reg_ref = regimes(t_ref, g_ref, rt, rg, x)
    reg_te = regimes(t_te, g_te, rank_pct(t_te, srt_t), rank_pct(g_te, srt_g), x)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "gate_reference.npz", t=srt_t, g=srt_g)
    summary = {
        # Read by TopGate: the threshold in percentile points.
        "caveat_pp": x,
        "target_caveat": a.target_caveat,
        "method": "empirical_quantile",
        "quantile_prob": 1.0 - a.target_caveat,
        "quantile_method": QUANTILE_METHOD,
        "calibrated_on": str(gcfg["reference"]),
        "model": str(cfg["inputs"]["model"]),
        "n_reference": int(len(t_ref)),
        "n_reference_agree": int(agree(t_ref, g_ref).sum()),
        "reference": shares(reg_ref),
        "test": shares(reg_te),
    }
    (out_dir / "gate.json").write_text(json.dumps(summary, indent=2))

    r, s = summary["reference"], summary["test"]
    print(f"X = {x:.4f} pct points: inverted-CDF quantile at {1 - a.target_caveat:.2f} of |rank diff| "
          f"over {summary['n_reference_agree']} agreeing reference jets (of {summary['n_reference']})")
    for name, v in (("reference", r), ("test", s)):
        print(f"  {name:<9}: full {v['full']:.3f}  caveat {v['caveat']:.3f}  abstain {v['abstain']:.3f}"
              f"   caveat of kept {v['caveat_of_kept']:.3f}")
    print(f"wrote {out_dir}/gate.json, gate_reference.npz")


if __name__ == "__main__":
    main()
