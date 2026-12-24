"""Build a blinded human evaluation set from the same paired finals as judge-v3.

Give annotators only items/, scoring_sheet.csv and judge_rubrics.md. Keep
KEY.csv private. Select whole jets uniformly, then shuffle the narratives.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import yaml

from evaluation.judge import DEFAULT_CONFIG, DEFAULT_PROMPT, prepare_runs
from evaluation.ratings import COLUMNS, DIMENSIONS, text_digest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--block", "--blocks", required=True, help="One experiment block")
    p.add_argument("--models", nargs="+", help="Same selection as the judge sweep")
    p.add_argument("--jets", type=int, nargs="+", help="Only if the judge sweep used --jets")
    p.add_argument("--per-model", type=int, help="Number of common jets (default all)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, required=True, help="Fresh annotation directory")
    args = p.parse_args()
    prompt = yaml.safe_load(DEFAULT_PROMPT.read_text())
    try:
        meta, cohort = prepare_runs(args.config, args.block, args.models, prompt, args.jets)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        p.error(str(exc))
    rng = random.Random(args.seed)
    jets = sorted({r["jet_id"] for r in meta.values()})
    count = len(jets) if args.per_model is None else args.per_model
    if not 1 <= count <= len(jets):
        p.error(f"--per-model must be in 1..{len(jets)}")
    selected = set(rng.sample(jets, count))
    chosen = sorted(k for k, r in meta.items() if r["jet_id"] in selected)
    rng.shuffle(chosen)
    # A sheet from another draw must not match just because it has the same size.
    prefix = text_digest(json.dumps([cohort, chosen]))[:10]
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error(f"choose an empty directory to preserve previous annotations: {out}")
    (out / "items").mkdir(parents=True)
    shutil.copyfile(DEFAULT_PROMPT.with_name("judge_rubrics.md"), out / "judge_rubrics.md")
    with (out / "KEY.csv").open("x", newline="") as key, \
            (out / "scoring_sheet.csv").open("x", newline="") as sheet:
        private = csv.writer(key)
        private.writerow(["id", "model", "block", "jet_id", "decision", "regime", "words",
                          "source_id", "prompt_id", "cohort", "seed", "text_sha256"])
        public = csv.writer(sheet)
        public.writerow(["id", *(COLUMNS[d][1] for d in DIMENSIONS), "evidence_span", "notes"])
        for i, source in enumerate(chosen, 1):
            nid = f"N{prefix}-{i:03d}"
            r = meta[source]
            text = r["text"]
            (out / "items" / f"{nid}.txt").write_text(text + "\n")
            private.writerow([nid, r["model"], args.block, r["jet_id"], r["decision"], r["regime"],
                              len(text.split()), source, prompt["id"], cohort, args.seed, text_digest(text)])
            public.writerow([nid, "", "", "", "", ""])
    print(f"{count} jets, {len(chosen)} blinded narratives in {out}")
    print("Share items/, scoring_sheet.csv and judge_rubrics.md. Keep KEY.csv private.")


if __name__ == "__main__":
    main()
