"""Build a blinded human evaluation set from the same paired finals as judge-v3.

Give each annotator only items/, their own scoring sheet and judge_rubrics.md.
Keep KEY.csv private. Present narratives in the order of the assigned sheet.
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
from evaluation.annotation_plan import export_plan
from evaluation.ratings import COLUMNS, DIMENSIONS, text_digest


def presentation_orders(ids, annotators, rng):
    """Rotate balanced blocks across raters, shuffling jets within each block."""
    jets = sorted({jet for jet, _ in ids})
    models = sorted({model for _, model in ids})
    rng.shuffle(jets)
    rng.shuffle(models)
    # Stagger the model cycle by jet so each block has equal counts
    # (within one if the number of jets is not divisible by the model count).
    width = len(models)
    blocks = [
        [(jet, models[(i + b) % width]) for i, jet in enumerate(jets)]
        for b in range(width)
    ]
    for rater in range(annotators):
        order = []
        for b in range(width):
            block = blocks[(b + rater) % width].copy()
            rng.shuffle(block)
            if order and len(block) > 1 and order[-1][0] == block[0][0]:
                j = rng.randrange(1, len(block))
                block[0], block[j] = block[j], block[0]
            order.extend(block)
        yield [ids[pair] for pair in order]


def write_set(out, entries, orders, block, prompt_id, cohort, seed):
    (out / "items").mkdir(parents=True)
    shutil.copyfile(DEFAULT_PROMPT.with_name("judge_rubrics.md"), out / "judge_rubrics.md")
    with (out / "KEY.csv").open("x", newline="") as key:
        private = csv.writer(key)
        private.writerow(["id", "model", "block", "jet_id", "decision", "regime", "words",
                          "source_id", "prompt_id", "cohort", "seed", "text_sha256"])
        for nid, source, r in entries:
            text = r["text"]
            (out / "items" / f"{nid}.txt").write_text(text + "\n")
            private.writerow([nid, r["model"], block, r["jet_id"], r["decision"], r["regime"],
                              len(text.split()), source, prompt_id, cohort, seed, text_digest(text)])
    for i, order in enumerate(orders, 1):
        name = "scoring_sheet.csv" if len(orders) == 1 else f"scoring_sheet_{i}.csv"
        with (out / name).open("x", newline="") as sheet:
            public = csv.writer(sheet)
            public.writerow(["id", *(COLUMNS[d][1] for d in DIMENSIONS), "evidence_span", "notes"])
            for nid in order:
                public.writerow([nid, "", "", "", "", ""])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--block", "--blocks", required=True, help="One experiment block")
    p.add_argument("--models", nargs="+", help="Override the automatic top three as in the judge sweep")
    p.add_argument("--jets", type=int, nargs="+", help="Only if the judge sweep used --jets")
    p.add_argument("--per-model", type=int, help="Number of common jets (default all)")
    p.add_argument("--initial-jets", type=int, help="Only show this many jets initially, reserving the rest")
    p.add_argument("--annotators", type=int, default=1, help="Number of scoring sheets (default 1)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, required=True, help="Fresh annotation directory")
    args = p.parse_args()
    if args.annotators < 1:
        p.error("--annotators must be positive")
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
    initial = count if args.initial_jets is None else args.initial_jets
    if args.initial_jets is not None and not 2 <= initial <= count - 2:
        p.error("each phase needs at least two jets to avoid consecutive repeats")
    draw = rng.sample(jets, count)
    selected = set(draw)
    first = set(draw[:initial])
    chosen = sorted(k for k, r in meta.items() if r["jet_id"] in selected)
    rng.shuffle(chosen)
    # A sheet from another draw must not match just because it has the same size.
    prefix = text_digest(json.dumps([cohort, chosen]))[:10]
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error(f"choose an empty directory to preserve previous annotations: {out}")
    ids = {}
    entries = []
    for i, source in enumerate(chosen, 1):
        nid = f"N{prefix}-{i:03d}"
        r = meta[source]
        ids[r["jet_id"], r["model"]] = nid
        entries.append((nid, source, r))

    def phase(jet_ids, generator):
        pairs = {pair: nid for pair, nid in ids.items() if pair[0] in jet_ids}
        return list(presentation_orders(pairs, args.annotators, generator))

    orders = phase(first, rng)
    provenance = (args.block, prompt["id"], cohort, args.seed)
    if initial < count:
        initial_entries = [entry for entry in entries if entry[2]["jet_id"] in first]
        write_set(out / "initial", initial_entries, orders, *provenance)
        # A separate stream keeps earlier assignments stable if a rater is added.
        extra = phase(selected - first, random.Random(f"{args.seed}:reserve"))
        orders = [a + b for a, b in zip(orders, extra)]
    write_set(out, entries, orders, *provenance)
    export_plan(out)
    print(f"{count} jets, {len(chosen)} blinded narratives in {out}")
    print(f"Google Sheets imports in {out / 'app'} ({initial} jets initially). Keep KEY.csv private.")


if __name__ == "__main__":
    main()
