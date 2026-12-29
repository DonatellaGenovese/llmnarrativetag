"""Report one judgment file, keeping judges and repetitions separate.

Use --by-model for the entire sweep. Otherwise join its votes to a blinded
annotation set by model and jet, checking provenance before writing either CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from evaluation.ratings import COLUMNS, dimensions, read_key, truncated_judgment, validate_scores

ROOT = Path(__file__).resolve().parent
JUDGE_SETTINGS = (
    "judge_backend", "requested_model", "served_model", "model_version",
    "system_fingerprint", "seed_parameter", "seed", "temperature", "top_p",
    "max_tokens", "reasoning_effort",
)


def warn_on_setting_changes(votes, rep):
    """Compare only reported values in accepted votes for the same judge."""
    for judge, group in sorted(votes.items()):
        observed = defaultdict(set)
        for record in group.values():
            for field in JUDGE_SETTINGS:
                value = record.get(field)
                if field == "reasoning_effort" and value is None:
                    # Older logs only recorded "thinking": "effort=low".
                    thinking = record.get("thinking") or ""
                    if isinstance(thinking, str) and thinking.startswith("effort="):
                        value = thinking.removeprefix("effort=")
                if isinstance(value, (str, int, float)):
                    observed[field].add(value)
        for field, values in observed.items():
            if len(values) > 1:
                print(f"WARNING: {judge}, repetition {rep}: multiple {field} values "
                      f"({', '.join(sorted(map(str, values)))})", file=sys.stderr)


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
            if truncated_judgment(r):
                continue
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
    warn_on_setting_changes(votes, rep)
    return dict(votes), prompt, cohort, block


def by_model(verdicts, dims, latex):
    scores = defaultdict(lambda: {d: [] for d in dims})
    for (model, jet), r in verdicts.items():
        for d in dims:
            scores[model][d].append(r["verdict"][d]["score"])
    print(f"{'Model':<25} {'N':>5}  " + "  ".join(f"{COLUMNS[d][2]:<19}" for d in dims))
    body = []
    summary = []
    for model, cols in sorted(scores.items()):
        n = len(cols[dims[0]])
        stats = [(st.mean(v), st.stdev(v) if n > 1 else None) for v in cols.values()]
        cells = [f"{mean:.2f} ± {sd:.2f}" if sd is not None else f"{mean:.2f} ± n/a"
                 for mean, sd in stats]
        summary.append([model, n, *(f"{v:.4f}" if v is not None else ""
                                    for pair in stats for v in pair)])
        print(f"{model:<25} {n:>5}  " + "  ".join(f"{c:<19}" for c in cells))
        body.append(" & ".join([model, str(n), *cells]).replace("±", r"$\pm$") + r" \\")
    if latex:
        print("\n% LaTeX body")
        print("\n".join(body))
    return summary


def export_summary(out, dims, rows):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "judge_by_model.csv"
    with path.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["block", "prompt_id", "cohort", "judge", "rep", "model", "n",
                         *(f"{d}_{stat}" for d in dims for stat in ("mean", "sd"))])
        writer.writerows(rows)
    print(f"Saved {path}")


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
    p.add_argument("--out", type=Path, help="CSV directory (default SET/results for annotations)")
    p.add_argument("--by-model", action="store_true",
                   help="Summarise the full sweep. Add --out DIR to save judge_by_model.csv")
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
            dims = dimensions(prompt)
            summary = []
            for name, records in sorted(votes.items()):
                print(f"\n{name} | {len(records)} narratives")
                rows = by_model(records, dims, args.latex)
                summary.extend([block or args.block, prompt, cohort, name, args.rep, *row]
                               for row in rows)
            if args.out:
                export_summary(args.out, dims, summary)
        else:
            export(args.set, args.out or args.set / "results", votes, prompt, cohort,
                   block or args.block, args.rep)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
