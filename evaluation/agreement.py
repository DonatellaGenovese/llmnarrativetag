"""Compare each judge with human ratings on the same blinded items.

Each human–judge pair contributes a rating per dimension. Binary agreement,
class recalls and unweighted Cohen's kappa use 0–1 vs 2–3. Exact agreement,
agreement within one point and quadratic weighted kappa use the original scores.
"""

from __future__ import annotations

import argparse
import statistics as st
from itertools import combinations
from pathlib import Path
from typing import List, Optional, Sequence

from evaluation.ratings import COLUMNS, check_ids, dimensions, read_key, read_table

POSITIVE = 2  # a rating of 2 or 3 is "positive"; 0 or 1 is "negative"


def kappa(a: Sequence[int], b: Sequence[int], quadratic: bool = False) -> Optional[float]:
    """Cohen's kappa, weighted or not. None when it is undefined.

    Undefined means the expected disagreement is zero — which happens here for
    real, not as an edge case: when both raters give 3 to every item there is
    nothing for chance correction to correct, and a kappa of 0 would read as
    "no better than chance" for a pair of raters that agreed perfectly.
    """
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    k, n = len(cats), len(a)
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    rows = [sum(r) for r in obs]
    cols = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    span = cats[-1] - cats[0]
    if quadratic:
        w = [[((cats[i] - cats[j]) / span) ** 2 for j in range(k)] for i in range(k)]
    else:
        w = [[0 if i == j else 1 for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * rows[i] * cols[j] / n for i in range(k) for j in range(k))
    return None if den == 0 else 1 - num / den


def agree(human: List[int], other: List[int]) -> dict:
    """Use the first rater as the reference for each class denominator."""
    n = len(human)
    if not n or n != len(other):
        raise ValueError("expected nonempty paired ratings of equal length")
    hb = [int(x >= POSITIVE) for x in human]
    ob = [int(x >= POSITIVE) for x in other]
    pos_n = sum(hb)
    neg_n = n - pos_n
    pos_hits = sum(h == j == 1 for h, j in zip(hb, ob))
    neg_hits = sum(h == j == 0 for h, j in zip(hb, ob))
    return {
        "n": n,
        "pos_h": 100 * pos_n / n,
        "pos_o": 100 * sum(ob) / n,
        "pos_n": pos_n,
        "pos_hits": pos_hits,
        "pos_rec": 100 * pos_hits / pos_n if pos_n else None,
        "neg_n": neg_n,
        "neg_hits": neg_hits,
        "neg_rec": 100 * neg_hits / neg_n if neg_n else None,
        "agr": 100 * (pos_hits + neg_hits) / n,
        "kappa_bin": kappa(hb, ob),
        "exact": 100 * sum(x == y for x, y in zip(human, other)) / n,
        "within1": 100 * sum(abs(x - y) <= 1 for x, y in zip(human, other)) / n,
        "kw": kappa(human, other, quadratic=True),
        "delta": st.mean(o - h for h, o in zip(human, other)),
    }


def check_ratings(rows, columns, name):
    for nid, row in rows.items():
        for col in columns:
            if row.get(col) not in {"0", "1", "2", "3"}:
                raise ValueError(f"{name}: {nid} needs an integer in 0..3 for {col}")


def load(annotation_set: Path, results: Path, judge=None):
    key = read_key(annotation_set)
    scores = read_table(results / "judge_scores.csv")
    check_ids(scores, key, "judge_scores.csv")
    first = next(iter(scores.values()))
    prompt = first.get("prompt_id", "judge-v1")
    dims = [COLUMNS[d] for d in dimensions(prompt)]
    for nid, r in scores.items():
        k = key[nid]
        if (r.get("prompt_id", "judge-v1") != prompt or r.get("rep") != first.get("rep")
                or k.get("prompt_id", prompt) != prompt or r.get("cohort", "") != k.get("cohort", "")
                or r.get("block", k["block"]) != k["block"]
                or any(r[c] != k[c] for c in ("model", "jet_id", "decision", "regime"))):
            raise ValueError(f"{nid}: different sample, repetition or rubric")
    if prompt == "judge-v3" and not first.get("cohort"):
        raise ValueError("judge-v3 needs a matched annotation cohort")
    # The archived v16 scores have unprefixed columns from a single known judge.
    prefixes = {field.removesuffix("_ling"): field.removesuffix("ling")
                for field in first if field.endswith("_ling")}
    if not prefixes and "ling" in first and "prompt_id" not in first:
        prefixes = {"claude-sonnet-5": ""}
    if not prefixes or (judge and judge not in prefixes):
        raise ValueError(f"unknown judge {judge!r}, available judges: {sorted(prefixes)}")
    judges = {}
    for name in sorted(prefixes):
        if judge and judge != name:
            continue
        cols = {d: prefixes[name] + d for d, _, _ in dims}
        check_ratings(scores, cols.values(), name)
        judges[name] = cols
    humans = {}
    for path in sorted(results.glob("annotator_*.csv")):
        rows = read_table(path)
        check_ids(rows, key, path.name)
        check_ratings(rows, [c for _, c, _ in dims], path.name)
        humans[path.stem] = rows
    if not humans:
        raise ValueError(f"no annotator_*.csv in {results}")
    return scores, key, humans, dims, judges


def mean_sd(values):
    sd = f"{st.stdev(values):.2f}" if len(values) > 1 else "n/a"
    return f"{st.mean(values):.2f} ± {sd}"


def fmt(v: Optional[float], nd: int = 2, dagger: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}" + ("†" if dagger else "")


def recall_cell(stats, group):
    value = stats[group + "_rec"]
    if value is None:
        return "n/a"
    return f"{value:.2f}% ({stats[group + '_hits']}/{stats[group + '_n']})"


def main() -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", type=Path, help="Blinded item directory with KEY.csv")
    p.add_argument("--results", type=Path, help="Directory with annotator sheets and judge scores")
    p.add_argument("--judge", help="Restrict to one judge (default all)")
    p.add_argument("--latex", action="store_true", help="Emit LaTeX table bodies too")
    args = p.parse_args()
    directory = args.set or root / "annotation_set"
    results = args.results or (directory / "results" if args.set else root / "results")
    try:
        scores, key, humans, dims, judges = load(directory, results, args.judge)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    for judge, cols in judges.items():
        report(scores, key, humans, dims, judge, cols, args.latex)


def report(scores, key, humans, dims, judge, cols, latex):
    ids = sorted(scores)
    names = sorted(humans)
    jcol = lambda i, d: int(scores[i][cols[d]])

    # ---------------------------------------------------------------- raters
    print(f"RATERS — mean ± SD over the same {len(ids)} narratives  (judge: {judge})")
    print(f"  {'Rater':<22}{'N':>4}  " + "".join(f"{lab:<18}" for _, _, lab in dims))
    rater_rows = []
    for lab, get in (
        *[(f"Annotator {chr(65 + k)}", (lambda n: lambda i, d, c: int(humans[n][i][c]))(n))
          for k, n in enumerate(names)],
        ("Human mean", lambda i, d, c: st.mean(int(humans[n][i][c]) for n in names)),
        (f"LLM judge", lambda i, d, c: jcol(i, d)),
    ):
        cells = []
        for d, col, _ in dims:
            v = [get(i, d, col) for i in ids]
            cells.append(mean_sd(v))
        rater_rows.append((lab, cells))
        print(f"  {lab:<22}{len(ids):>4}  " + "".join(f"{c:<18}" for c in cells))

    # ------------------------------------------------------------- agreement
    # Pairs, not averages: each annotator against the judge on each item.
    print(f"\nAGREEMENT — judge vs the {len(names)} annotators, "
          f"{len(ids)}x{len(names)} rating pairs per dimension")
    print("Binary split: 0–1 negative, 2–3 positive. Recall uses the first rater as reference.")
    def header(first, second):
        print(f"  {'Comparison':<30}{'n':>5}{'%pos '+first:>9}{'%pos '+second:>9}"
              f"{'Pos. recall':>20}{'Neg. recall':>20}{'Agr %':>8}{'κ_bin':>8}"
              f"{'Exact %':>9}{'±1 %':>8}{'κ_w':>8}{'Δ':>7}")

    header("H", "J")
    agr_rows = []

    def line(lab: str, human: List[int], other: List[int]) -> None:
        s = agree(human, other)
        dag = s["neg_n"] < 3
        pr, nr = recall_cell(s, "pos"), recall_cell(s, "neg")
        agr_rows.append((lab, s, dag, pr, nr))
        print(f"  {lab:<30}{s['n']:>5}{s['pos_h']:>9.2f}{s['pos_o']:>9.2f}"
              f"{pr:>20}{nr:>20}{s['agr']:>8.2f}{fmt(s['kappa_bin']):>8}"
              f"{s['exact']:>9.2f}{s['within1']:>8.2f}{fmt(s['kw'], 2, dag):>8}{s['delta']:>+7.2f}")

    pooled_h, pooled_j = [], []
    for d, col, lab in dims:
        h = [int(humans[n][i][col]) for i in ids for n in names]
        j = [jcol(i, d) for i in ids for _ in names]
        pooled_h += h
        pooled_j += j
        line(lab, h, j)
    line("ALL (3 dimensions pooled)", pooled_h, pooled_j)

    # Each human pair provides a separate reference comparison.
    for left, right in combinations(names, 2):
        print(f"Human pair: A = {left}, B = {right}")
        header("A", "B")
        ph, pj = [], []
        for d, col, lab in dims:
            a = [int(humans[left][i][col]) for i in ids]
            b = [int(humans[right][i][col]) for i in ids]
            ph += a
            pj += b
            line(f"human–human · {lab}", a, b)
        line("human–human · ALL (ceiling)", ph, pj)
    print("† Fewer than three negative ratings from the first rater.")

    # -------------------------------------------------------------- by model
    print("\nBY GENERATOR — human scores over the annotated narratives")
    print(f"  {'Model':<24}{'N':>3}  " + "".join(f"{lab:<18}" for _, _, lab in dims))
    model_rows = []
    for m in sorted({k["model"] for k in key.values()}):
        sub = [i for i in ids if key[i]["model"] == m]
        if not sub:
            continue
        cells = []
        for d, col, _ in dims:
            v = [int(humans[n][i][col]) for i in sub for n in names]
            cells.append(mean_sd(v))
        model_rows.append((m, len(sub), cells))
        print(f"  {m:<24}{len(sub):>3}  " + "".join(f"{c:<18}" for c in cells))

    # --------------------------------------------------------- divergences
    print("\nRATING PAIRS DIVERGING BY 2 OR MORE")
    big = [(i, lab, n, int(humans[n][i][col]), jcol(i, d))
           for i in ids for d, col, lab in dims for n in names
           if abs(jcol(i, d) - int(humans[n][i][col])) >= 2]
    for i, lab, n, h, j in big:
        print(f"  {i}  {lab:<20}{key[i]['model']:<24}human({n})={h}  judge={j}")
    print(f"  {len(big)} of {len(ids)*len(dims)*len(names)} pairs "
          f"({100*len(big)/(len(ids)*len(dims)*len(names)):.0f}%)")

    if latex:
        # Built outside the f-strings: Python 3.10 rejects a backslash inside an
        # f-string expression, and every one of these substitutions needs one.
        pm = lambda cells: " & ".join("$" + c.replace("±", r"\pm") + "$" for c in cells)
        print("\n% ---- raters ----")
        for lab, cells in rater_rows:
            print(f"{lab} & {len(ids)} & " + pm(cells) + r" \\")
        print("\n% ---- agreement ----")
        print("% comparison, n, positive H, positive J, positive recall, negative recall, "
              "binary agreement, binary kappa, exact, within one, weighted kappa, delta")
        for lab, s, dag, pr, nr in agr_rows:
            kw = fmt(s["kw"], 2).replace("n/a", "--")
            if dag and s["kw"] is not None:
                kw += r"$^\dagger$"
            recalls = f"{pr} & {nr}".replace("%", r"\%").replace("n/a", "--")
            kb = fmt(s["kappa_bin"]).replace("n/a", "--")
            print(f"{lab} & {s['n']} & {s['pos_h']:.2f} & {s['pos_o']:.2f} & {recalls} & "
                  f"{s['agr']:.2f} & {kb} & {s['exact']:.2f} & {s['within1']:.2f} & "
                  f"{kw} & {s['delta']:+.2f}" + r" \\")
        print("\n% ---- by generator ----")
        for m, n, cells in model_rows:
            print(f"{m} & {n} & " + pm(cells) + r" \\")


if __name__ == "__main__":
    main()
