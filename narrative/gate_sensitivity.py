"""Sensitivity of the top-tagging gate to its target caveat rate.

For each target, X is calibrated on the reference (val) exactly as
narrative.gate_top does, then applied unchanged to test. Nothing is chosen on
test: the table only shows what each target would deliver there.

Per target: the calibrated X; the shares of full / caveat / abstain on test;
the caveat share among the non-abstained jets, on val (the constraint) and on
test; and the mean absolute difference between tagger and surrogate scores for
the jets of each non-abstained regime, on the raw logit t and on t clipped to
the surrogate's training range (the target the EBM was fitted to).

Reads the config, the surrogate and the feature tables; writes nothing to the
gate the pipeline loads.

    python -m narrative.gate_sensitivity
    python -m narrative.gate_sensitivity --targets 0.1 0.2 0.3 0.4 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .gate_top import (REGIME_ABSTAIN, REGIME_CAVEAT, REGIME_FULL, calibrate_caveat_pp,
                       load_scores, rank_pct, reference, regimes, shares)


def mae_by_regime(t: np.ndarray, g: np.ndarray, reg: np.ndarray) -> dict:
    return {k: (float(np.mean(np.abs(t[reg == k] - g[reg == k]))) if (reg == k).any() else float("nan"))
            for k in (REGIME_FULL, REGIME_CAVEAT)}


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=repo / "narrative/configs/narrative_top.yaml")
    p.add_argument("--targets", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
    p.add_argument("--out", type=Path, default=repo / "narrative/outputs/top/gate_sensitivity")
    a = p.parse_args()

    cfg, t_ref, g_ref, t_te, g_te = load_scores(a.config, repo)
    t_ref, g_ref, srt_t, srt_g, rt, rg = reference(t_ref, g_ref)
    rt_te, rg_te = rank_pct(t_te, srt_t), rank_pct(g_te, srt_g)
    clip = json.loads((repo / Path(cfg["inputs"]["model"]).parent / "metrics.json").read_text())["clip"]
    t_te_clip = np.clip(t_te, clip["t_clip_lo"], clip["t_clip_hi"])

    rows = []
    for target in a.targets:
        x = calibrate_caveat_pp(t_ref, g_ref, rt, rg, target)
        reg_ref = regimes(t_ref, g_ref, rt, rg, x)
        reg_te = regimes(t_te, g_te, rt_te, rg_te, x)
        rows.append({
            "target_caveat": target,
            "caveat_pp": x,
            "val": shares(reg_ref),
            "test": shares(reg_te),
            "test_mae_raw": mae_by_regime(t_te, g_te, reg_te),
            "test_mae_clipped": mae_by_regime(t_te_clip, g_te, reg_te),
        })

    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"config": str(a.config), "model": cfg["inputs"]["model"],
               "calibrated_on": cfg["abstention"]["reference"], "evaluated_on": cfg["inputs"]["features"],
               "n_val": int(len(t_ref)), "n_test": int(len(t_te)), "clip": clip, "rows": rows}
    (a.out / "gate_sensitivity.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"Gate sensitivity: X calibrated on val (n={len(t_ref)}), applied to test (n={len(t_te)}).",
        "caveat/kept = caveat share among non-abstained jets. MAE = mean |t - g_hat| on test,",
        "raw logit and logit clipped to the surrogate's training range.",
        "",
        f"{'target':>6} {'X (pp)':>8} | {'test full':>9} {'caveat':>7} {'abstain':>7} | "
        f"{'caveat/kept val':>15} {'test':>6} | {'MAE full':>8} {'caveat':>7} | {'clip full':>9} {'caveat':>7}",
    ]
    for r in rows:
        s, v, m, mc = r["test"], r["val"], r["test_mae_raw"], r["test_mae_clipped"]
        lines.append(
            f"{r['target_caveat']:>6.2f} {r['caveat_pp']:>8.3f} | {s[REGIME_FULL]:>9.3f} {s[REGIME_CAVEAT]:>7.3f} "
            f"{s[REGIME_ABSTAIN]:>7.3f} | {v['caveat_of_kept']:>15.3f} {s['caveat_of_kept']:>6.3f} | "
            f"{m[REGIME_FULL]:>8.3f} {m[REGIME_CAVEAT]:>7.3f} | {mc[REGIME_FULL]:>9.3f} {mc[REGIME_CAVEAT]:>7.3f}")
    text = "\n".join(lines)
    (a.out / "gate_sensitivity.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {a.out}/gate_sensitivity.json, gate_sensitivity.txt")


if __name__ == "__main__":
    main()
