"""Export one real top-tagging artefact as the paper's illustrative example.

Uses the pipeline as configured (narrative/configs/narrative_top.yaml): the
fitted surrogate, the reference statistics frozen from the validation split,
and the calibrated gate. Nothing is retrained and no narrative is generated.

Selection, deterministic and written to selection.json:

  pool       the `top_correct` stratum of the top500 sample (top500_jets.json):
             test jets the tagger calls top and that are top. Taking it from
             the sample means the final run will narrate the same jet, so the
             paper can show its artefact and its narrative side by side.
  filters    regime `full` (tagger and surrogate agree, no caveat);
             every number finite;
             among the five leading observables, at least one contribution
             of each sign, and at least one rarity <= 10 (an unusual value)
             and one > 10 (a typical one);
             not an extreme case: score_pct and recon_pct within [25, 75]
             (the tagger's confidence and the reconstruction are typical of
             top decisions) and no rarity below 0.1;
  choice     the candidate closest to the median on both, i.e. the smallest
             |score_pct - 50| + |recon_pct - 50|; ties by jet_id.

With --clear the example is a textbook case instead of a mixed one: the three
leading observables all push towards the decision (the mixed-sign,
rarity-diversity and rarity-floor filters are dropped: a jet that plainly
looks like its class sits far out in the other class; the rest stay). With --cell qcd_correct
it is a QCD jet the tagger calls QCD.

    python scripts/export_artefact_example.py [--out figures/artefact_example]
    python scripts/export_artefact_example.py --clear --out figures/artefact_example_top
    python scripts/export_artefact_example.py --clear --cell qcd_correct --out figures/artefact_example_qcd
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from narrative.artefact import ArtefactBuilder, additivity_error  # noqa: E402
from narrative.stats import ReferenceStats  # noqa: E402

LEAD = 5


def finite(obj) -> bool:
    if isinstance(obj, dict):
        return all(finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


def reasons(rec: dict, clear: bool = False) -> list:
    """Why a record fails the filters; empty if it passes."""
    a, m = rec["artefact"], rec["meta"]
    lead = a["features"][:LEAD]
    out = []
    if m["regime"] != "full":
        out.append(f"regime {m['regime']}")
    if not finite(a) or not finite(m):
        out.append("non-finite value")
    if clear:
        if not all(f["phi"] > 0 for f in a["features"][:3]):
            out.append("a leading-three contribution against the decision")
    else:
        if not (any(f["phi"] > 0 for f in lead) and any(f["phi"] < 0 for f in lead)):
            out.append("leading contributions all one sign")
        if not (any(f["rarity"] <= 10 for f in lead) and any(f["rarity"] > 10 for f in lead)):
            out.append("leading rarities not diverse")
    if not (25 <= a["score_pct"] <= 75 and 25 <= a["recon_pct"] <= 75):
        out.append("score_pct or recon_pct outside [25, 75]")
    # Not for a clear case: a jet that plainly looks like its class sits far
    # out in the other class's distribution, and that is the point.
    if not clear and any(f["rarity"] < 0.1 for f in a["features"]):
        out.append("a rarity below 0.1")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "narrative/configs/narrative_top.yaml")
    p.add_argument("--sample", type=Path, default=REPO / "narrative/outputs/top/narratives/top500_jets.json")
    p.add_argument("--out", type=Path, default=REPO / "figures/artefact_example")
    p.add_argument("--cell", choices=["top_correct", "qcd_correct"], default="top_correct")
    p.add_argument("--clear", action="store_true", help="Textbook case: leading three all towards the decision")
    a = p.parse_args()
    want = "top" if a.cell == "top_correct" else "qcd"

    cfg = yaml.safe_load(a.config.read_text())
    stats = ReferenceStats.load(REPO / cfg["outputs"]["stats"])
    if stats.split != "val":
        raise SystemExit(f"reference statistics are on split {stats.split!r}, not val: "
                         "run `python -m narrative.stats` first")
    builder = ArtefactBuilder(REPO / cfg["inputs"]["model"], stats, cfg)
    test = pd.read_parquet(REPO / cfg["inputs"]["features"])

    sample = json.loads(a.sample.read_text())
    pool = [s for s in sample["strata"].values() if s["cell"] == a.cell]
    recs, rejected = {}, {}
    for s in pool:
        rec = builder.build(test, int(s["row"]))
        if rec["artefact"]["decision"] != want:
            raise SystemExit(f"row {s['row']}: the sample says {want}, the pipeline does not")
        why = reasons(rec, a.clear)
        if why:
            for w in why:
                rejected[w] = rejected.get(w, 0) + 1
        else:
            recs[int(s["row"])] = rec
    if not recs:
        raise SystemExit("no candidate passes the filters")

    def typicality(item):
        row, rec = item
        art = rec["artefact"]
        return (abs(art["score_pct"] - 50) + abs(art["recon_pct"] - 50), art["jet_id"])

    row, rec = min(recs.items(), key=typicality)
    art, meta = rec["artefact"], rec["meta"]
    err = additivity_error(rec)
    tol = (len(art["features"]) + 1) * 0.5 * 10 ** -builder.r_phi + 0.5 * 10 ** -builder.r_score
    if abs(err) > tol:
        raise SystemExit(f"additivity error {err:.4f} exceeds the rounding bound {tol:.4f}")

    out = a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    # Exactly the text the prompt carries (narrative.generator renders it so).
    (out / "artefact.json").write_text(json.dumps(art, indent=2) + "\n")

    metadata = {
        "jet_id": art["jet_id"],
        "test_row": row,
        "split": "test",
        "truth": want,
        "teacher_logit_t": meta["t_raw"],
        "teacher_logit_clipped": meta["t_clipped"],
        "surrogate_score_g_hat": meta["g_hat"],
        "rank_t": meta["rank_t"],
        "rank_g": meta["rank_g"],
        "rank_diff_pct_points": meta["rank_diff"],
        "caveat_threshold_pct_points": meta["caveat_pp"],
        "regime": meta["regime"],
        "residual_t_clip_minus_g_hat": meta["residual"],
        "additivity": {
            "intercept_plus_sum_phi": round(art["intercept"] + sum(f["phi"] for f in art["features"]), 4),
            "score_reconstructed": art["score_reconstructed"],
            "error": round(err, 4),
            "rounding_bound": round(tol, 4),
        },
        "reference_stats_source": meta["stats_source"],
        "reference_stats_split": meta["stats_split"],
        "model": meta["model"],
        "gate": cfg["abstention"]["gate"],
        "config": str(a.config.relative_to(REPO)),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    (out / "selection.json").write_text(json.dumps({
        "procedure": __doc__.split("Selection, deterministic and written to selection.json:")[1]
                            .split("    python scripts")[0].strip(),
        "mode": "clear (leading three towards the decision)" if a.clear else "mixed (default)",
        "pool": f"{a.cell} stratum of {a.sample.relative_to(REPO)}",
        "pool_size": len(pool),
        "candidates": len(recs),
        "rejections_by_reason": rejected,
        "chosen_jet_id": art["jet_id"],
        "chosen_score_pct": art["score_pct"],
        "chosen_recon_pct": art["recon_pct"],
    }, indent=2) + "\n")

    other = art["other_class"].upper() if art["other_class"] == "qcd" else art["other_class"]
    rows = [(f["name"], f["value"], f["phi"], f["pct"], f["rarity"]) for f in art["features"]]
    head = ["observable", "value", "contribution", f"percentile in {other}", "rarity"]
    with (out / "table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += [f"| {n} | {v} | {ph:+.2f} | {pc} | {r} |" for n, v, ph, pc, r in rows]
    md += ["", f"intercept {art['intercept']:+.2f}; sum {art['intercept'] + sum(r[2] for r in rows):+.2f} "
               f"= score_reconstructed {art['score_reconstructed']:+.2f} (rounding)"]
    (out / "table.md").write_text("\n".join(md) + "\n")
    tex = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Observable & Value & $\varphi_k$ & Percentile in " + other + r" & Rarity \\", r"\midrule"]
    tex += [f"\\texttt{{{n.replace('_', chr(92) + '_')}}} & {v} & ${ph:+.2f}$ & {pc} & {r} \\\\"
            for n, v, ph, pc, r in rows]
    tex += [r"\midrule", f"Intercept & & ${art['intercept']:+.2f}$ & & \\\\",
            f"Sum ($\\hat g$) & & ${art['score_reconstructed']:+.2f}$ & & \\\\", r"\bottomrule", r"\end{tabular}"]
    (out / "table.tex").write_text("\n".join(tex) + "\n")

    print(f"pool {len(pool)}, candidates {len(recs)}, rejected by reason {rejected}")
    print(f"chosen jet_id {art['jet_id']} (row {row}): score_pct {art['score_pct']}, recon_pct "
          f"{art['recon_pct']}, rank_diff {meta['rank_diff']} <= {meta['caveat_pp']:.2f}, regime {meta['regime']}")
    print(f"additivity error {err:+.4f} (bound {tol:.4f})")
    print("\n".join(md))
    print(f"wrote {out}/: artefact.json metadata.json selection.json table.csv table.md table.tex")


if __name__ == "__main__":
    main()
