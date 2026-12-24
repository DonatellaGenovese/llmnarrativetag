"""Draw the shared uniform TopLandscape test sample and assess fidelity offline.

Only rows with all configured observables present are eligible. Prior experiments
do not affect eligibility. The orchestrator reads row positions from "jets".
Labels and decisions are recorded separately for diagnostics after the draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TRUTH = {0: "top", 1: "qcd"}
METHOD = "uniform_without_replacement"


def draw_rows(observables, n, seed):
    """Sample row positions independently of labels, scores and the gate."""
    values = observables.to_numpy(dtype=np.float64, na_value=np.nan)
    pool = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not 0 < n <= len(pool):
        raise ValueError(f"requested {n} jets from {len(pool)} eligible rows")
    rows = np.random.default_rng(seed).choice(pool, size=n, replace=False)
    return sorted(rows.tolist()), len(pool)


def artefacts_digest(ordered):
    """Fingerprint (row, regime, artefact) triples in the frozen draw order."""
    digest = hashlib.sha256()
    for payload in ordered:
        digest.update(json.dumps(payload, sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def make_sample(df, builder, n, seed):
    rows, eligible = draw_rows(df[builder.obs], n, seed)
    ids = df["jet_id"].iloc[rows]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("selected rows must identify distinct jets")

    diagnostics = []
    ordered = []
    for i in rows:
        record = builder.build(df, i)
        art = record["artefact"]
        regime = record["meta"]["regime"]
        # Fingerprint the actual inputs to generation, including abstentions.
        ordered.append((i, regime, art))
        diagnostics.append(dict(row=i, jet_id=art["jet_id"], decision=art["decision"],
                                truth=TRUTH[df["label"].iat[i]], regime=regime))

    correct = sum(d["decision"] == d["truth"] for d in diagnostics)
    counts = Counter(d["regime"] for d in diagnostics)
    return {
        "method": METHOD, "seed": seed, "n": n, "n_rows": len(df),
        "eligibility": "All listed observables present", "observables": builder.obs,
        "n_eligible": eligible, "n_unique": int(ids.nunique()),
        "jets": rows, "artefacts_sha256": artefacts_digest(ordered),
        "predictions": dict(Counter(d["decision"] for d in diagnostics)),
        "correct": correct, "incorrect": n - correct,
        "regimes_at_selection": {r: counts[r] for r in ("full", "caveat", "abstain")},
        "n_narratable": counts["full"] + counts["caveat"],
        "diagnostics": diagnostics,
    }


def reference_hashes(cfg):
    files = {
        "stats": (cfg["outputs"]["stats"], ("meta.json", "grids.npz")),
        "gate": (cfg["abstention"]["gate"], ("gate.json", "gate_reference.npz")),
    }
    return {name: hashlib.sha256((REPO / directory / name).read_bytes()).hexdigest()
            for directory, names in files.values() for name in names}


def main():
    from .artefact import load_builder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=REPO / "narrative/configs/narrative_top.yaml")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", type=Path, help="Reproduce a saved draw and verify its inputs offline")
    a = p.parse_args()
    saved = None
    if a.check:
        saved = json.loads(a.check.read_text())
        a.n, a.seed = saved["n"], saved["seed"]

    builder, cfg, df = load_builder(REPO, a.config)
    doc = make_sample(df, builder, a.n, a.seed)
    doc["source"] = {**cfg["inputs"], "gate": cfg["abstention"]["gate"],
                     "stats": cfg["outputs"]["stats"]}
    doc["reference_sha256"] = reference_hashes(cfg)
    if saved is not None:
        if doc != saved:
            raise SystemExit(f"{a.check} differs from regenerated sample or pipeline inputs")
        print(f"Verified {a.check}")
    else:
        out = a.out or REPO / cfg["outputs"]["narratives"] / f"uniform{a.n}_jets.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print(f"Wrote {out}")

    print(f"seed {a.seed}, eligible {doc['n_eligible']}/{len(df)}, "
          f"sampled {a.n}, unique {doc['n_unique']}")
    print(f"teacher {doc['predictions']}, correct {doc['correct']}, incorrect {doc['incorrect']}")
    for regime, count in doc["regimes_at_selection"].items():
        print(f"{regime}: {count} ({count / a.n:.2%})")
    print(f"Eligible for generation: {doc['n_narratable']}")


if __name__ == "__main__":
    main()
