"""Report one judgment file, keeping judges and repetitions separate.

Use --by-model for the entire sweep. Otherwise join its votes to a blinded
annotation set by model and jet, checking provenance before writing either CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from evaluation.ratings import COLUMNS, dimensions, read_key, validate_scores

ROOT = Path(__file__).resolve().parent


def read_verdicts(path: Path, judge=None, rep=0):
    """Reject mixed experiments, duplicate votes and incomplete comparisons."""
    votes = defaultdict(dict)
    expected = set()
    seen = set()
    signatures = set()
    rows = {}
    with path.open() as fh:
        for i, line in enumerate(fh, 1):
            r = json.loads(line)
            if judge and r["judge"] != judge:
                continue
            if r.get("rep", 0) != rep:
                continue
            prompt = r["prompt_id"]
            cohort = r.get("cohort")
            signatures.add((prompt, cohort, r.get("block"), r.get("view"), r.get("n_items")))
            if len(signatures) != 1:
                raise ValueError(f"{path}:{i}: mixed prompts, cohorts or views")
            if cohort or prompt == "judge-v3":
                if r.get("view") != "final" or r.get("delivered") is not True or r["status"] != "ok":
                    raise ValueError(f"{path}:{i}: expected a verified final narrative")
            pair = (r["model"], str(r["jet_id"]))
            identity = (r["id"], r.get("text_sha256"), r["decision"], r["regime"])
            if rows.setdefault(pair, identity) != identity:
                raise ValueError(f"inconsistent narrative for {pair}")
            expected.add(pair)
            seen.add(r["judge"])
            if "verdict" not in r:
                if "error" not in r:
                    raise ValueError(f"{path}:{i}: missing verdict")
                continue
            validate_scores(r["verdict"], dimensions(prompt))
            group = votes[r["judge"]]
            if pair in group:
                raise ValueError(f"duplicate verdict for {r['judge']} {pair}, repetition {rep}")
            group[pair] = r
    if not signatures:
        raise ValueError(f"{path}: no judgments for this judge and repetition")
    prompt, cohort, block, view, count = signatures.pop()
    if count is not None and len(expected) != count:
        raise ValueError(f"incomplete sweep: {len(expected)} of {count} narratives")
    if len({v[0] for v in rows.values()}) != len(rows):
        raise ValueError("one narrative ID names multiple model/jet pairs")
    for name in sorted(seen):
        if set(votes[name]) != expected:
            raise ValueError(f"{name}: {len(expected) - len(votes[name])} missing verdicts")
    if cohort or prompt == "judge-v3":
        if len(expected) != len({m for m, _ in expected}) * len({j for _, j in expected}):
            raise ValueError("incomplete generator groups across jets")
    return dict(votes), prompt, cohort, block


def by_model(verdicts, dims, latex):
    scores = defaultdict(lambda: {d: [] for d in dims})
    for (model, jet), r in verdicts.items():
        for d in dims:
            scores[model][d].append(r["verdict"][d]["score"])
    print(f"{'Model':<25} {'N':>5}  " + "  ".join(f"{COLUMNS[d][2]:<19}" for d in dims))
    body = []
    for model, cols in sorted(scores.items()):
        n = len(cols[dims[0]])
        cells = [f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if n > 1 else f"{v[0]:.2f} ± n/a"
                 for v in cols.values()]
        print(f"{model:<25} {n:>5}  " + "  ".join(f"{c:<19}" for c in cells))
        body.append(" & ".join([model, str(n), *cells]).replace("±", r"$\pm$") + r" \\")
    if latex:
        print("\n% LaTeX body")
        print("\n".join(body))


def export(directory, out, votes, prompt, cohort, block, rep):
    key = read_key(directory)
    dims = dimensions(prompt)
    names = sorted(votes)
    scores, reasons = [], []
    for nid, k in key.items():
        pair = k["model"], k["jet_id"]
        if k.get("cohort") != cohort or (block and block != k["block"]):
            raise ValueError(f"{nid}: annotation and judgment samples differ")
        if k.get("prompt_id", prompt) != prompt or (prompt == "judge-v3" and not cohort):
            raise ValueError(f"{nid}: incompatible annotation rubric or missing provenance")
        row = [nid, *pair, k["decision"], k["regime"], k.get("words", ""),
               k["block"], prompt, cohort or "", rep]
        for name in names:
            r = votes[name].get(pair)
            if not r or r["decision"] != k["decision"] or r["regime"] != k["regime"]:
                raise ValueError(f"{nid}: unmatched annotation for {name}")
            if cohort and (r["id"] != k["source_id"] or r["text_sha256"] != k["text_sha256"]):
                raise ValueError(f"{nid}: annotation text or source differs from judgment")
            values = []
            for d in dims:
                v = r["verdict"][d]
                values.append(v["score"])
                reasons.append([nid, pair[0], name, rep, COLUMNS[d][0], v["score"],
                                v.get("reason", ""), v.get("evidence", "")])
            row.extend([*values, sum(v < 3 for v in values)])
        scores.append(row)
    out.mkdir(parents=True, exist_ok=True)
    score_path, reason_path = out / "judge_scores.csv", out / "judge_reasons.csv"
    if score_path.exists() or reason_path.exists():
        raise ValueError(f"{out}: report already exists, choose another --out")
    with score_path.open("x", newline="") as fh, reason_path.open("x", newline="") as rh:
        writer = csv.writer(fh)
        cols = [COLUMNS[d][0] for d in dims] + ["n_below_3"]
        writer.writerow(["id", "model", "jet_id", "decision", "regime", "words",
                         "block", "prompt_id", "cohort", "rep",
                         *(f"{name}_{col}" for name in names for col in cols)])
        writer.writerows(scores)
        writer = csv.writer(rh)
        writer.writerow(["id", "model", "judge", "rep", "dimension", "score", "reason", "evidence"])
        writer.writerows(reasons)
    print(f"{len(scores)} items, {len(names)} judges in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Judgment JSONL, including multi-judge files")
    source.add_argument("--block", help="Resolve a unique final v3 run or historical block")
    p.add_argument("--judge", help="Restrict to one judge (default all)")
    p.add_argument("--rep", type=int, default=0, help="One repetition, zero-based")
    p.add_argument("--set", type=Path, default=ROOT / "annotation_set")
    p.add_argument("--out", type=Path, help="Fresh CSV destination (default SET/results)")
    p.add_argument("--by-model", action="store_true")
    p.add_argument("--latex", action="store_true")
    args = p.parse_args()
    path = args.input
    if path is None:
        block = args.block or "v16"
        results = ROOT / "results"
        paths = list(results.glob(f"judgments_{block}_final_judge-v3_*.jsonl"))
        if len(paths) > 1:
            p.error("multiple cohorts for this block, specify --input")
        path = paths[0] if paths else results / f"judgments_{block}_{args.judge or 'claude-sonnet-5'}.jsonl"
    try:
        votes, prompt, cohort, block = read_verdicts(path, args.judge, args.rep)
        print(f"{path.name} | {prompt} | repetition {args.rep}")
        if args.by_model:
            for name, records in sorted(votes.items()):
                print(f"\n{name} | {len(records)} narratives")
                by_model(records, dimensions(prompt), args.latex)
        else:
            export(args.set, args.out or args.set / "results", votes, prompt, cohort,
                   block or args.block, args.rep)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
