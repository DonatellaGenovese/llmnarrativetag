"""Pool the per-block runs into one table, and show the spread across blocks.

Every narrative is re-verified here rather than read from the `violations` field
the run recorded. The recorded field is whatever the verifier was on disk during
that run, and blocks generated weeks apart must be scored under one contract or
the pooled rate is not a rate of anything.

Two views of the same data, answering two different questions:

  pooled      one rate per model over all blocks, with a Wilson interval.
              This is the estimate.
  per block   the same rate computed inside each block of 100 jets. This is not
              a better estimate — disjoint blocks pooled are one larger sample —
              but it answers "is 100 enough?" by showing rather than arguing.

Blocks scatter by design: at a true rate of 0.96 with ~93 narrated jets per
block, the block-to-block standard deviation is 2 points, so blocks landing
between 0.91 and 1.00 is what agreement looks like, not disagreement.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Dict, List

import yaml

from .generator import NarrativeGenerator, load_glossary
from .report_validation import read_records, read_sample, validate_run
from .task import load_task
from .verifier import verify

# Filled from the config's `generators` (or --models) in main().
MODELS: List[str] = []
FAMILIES = {
    "Faith": ("wrong_value",),
    "Comp": ("missing_tag",),
    "Form": ("malformed_tag", "unknown_tag", "wrong_case"),
    "NoBare": ("untagged_number",),
    "Read": ("wrong_reading",),
}
# The task module the config names (narrative.task), None for top tagging. Its
# REPORT_FAMILIES are added to FAMILIES in main().
TASK: list = [None]


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pick_attempt(record: dict, which: str = "final"):
    """The attempt a report reads: `first`, what the model wrote unaided, or
    `final`, the last one made, which under the retry loop is the delivered
    narrative when one passed (the loop stops there) and the last rewrite when
    none did. With max_attempts 1 the two are the same. None if no attempt
    produced text."""
    atts = [a for a in record.get("attempts") or [] if "completion" in a]
    if not atts:
        return None
    if which == "first":
        return atts[0] if record["attempts"][0] is atts[0] else None
    return atts[-1]


def _score_records(records, glossary, which, *, check_delivery=False):
    """Derive scores and attempts-to-delivery from the same snapshot."""
    scores, delivery = {}, {}
    for r in records:
        jet = r["jet_id"]
        attempts = r.get("attempts") or []
        if not attempts:
            continue
        selected = pick_attempt(r, which)
        if selected is None:
            continue
        delivery[jet] = 0
        for k, att in enumerate(attempts, start=1):
            if "completion" not in att:
                continue
            rep = verify(att["completion"]["text"], r["artefact"], glossary=glossary,
                         task=TASK[0], prompt_id=r.get("prompt_id"))
            if rep.ok and not delivery[jet]:
                delivery[jet] = k
            if att is selected:
                kinds = {v.kind for v in rep.violations}
                scores[jet] = {f: not (kinds & set(ks)) for f, ks in FAMILIES.items()}
                scores[jet]["TOTAL"] = rep.ok
        if check_delivery:
            expected = len(attempts) if r["status"] == "ok" else 0
            if delivery[jet] != expected:
                raise ValueError(f"jet {jet}: delivery disagrees with fresh verification")
    return scores, delivery


def score_file(path: Path, glossary: dict, which: str = "final") -> Dict[int, dict]:
    """Per-jet family verdicts for one run, from a fresh verification."""
    records = map(json.loads, path.read_text().splitlines())
    return _score_records(records, glossary, which)[0]


def attempts_to_pass(path: Path, glossary: dict) -> Dict[int, int]:
    """First passing attempt per narrated jet, or zero if none passed."""
    records = map(json.loads, path.read_text().splitlines())
    return _score_records(records, glossary, "final")[1]


def collect_runs(args, cfg, repo, glossary, run_dirs):
    """Check all requested blocks before printing any scientific result."""
    configured = {g["name"]: g for g in cfg["generators"]}
    issues = []
    if not configured or len(configured) != len(cfg["generators"]):
        raise SystemExit("Expected distinct generator names in the configuration")
    if len(set(args.blocks)) != len(args.blocks) or len(set(MODELS)) != len(MODELS):
        raise SystemExit("Repeated block or model name")
    if set(MODELS) != set(configured):
        issues.append("model selection differs from the full configured generator list")
    data, delivery = defaultdict(dict), defaultdict(dict)
    seen_ids = set()
    reference = None
    prompt = None
    summaries = []
    for blk in args.blocks:
        sample = None
        sample_name = f"{blk}_jets.json"
        locations = [repo / cfg["outputs"]["narratives"], *run_dirs]
        path = next((d / sample_name for d in locations if (d / sample_name).is_file()), None)
        if path is None:
            issues.append(f"{blk}: missing {sample_name}, cannot validate jet membership")
        else:
            try:
                sample = read_sample(path)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(f"{sample_name}: {exc}")
        if args.strict and sample is None:
            continue
        if sample:
            if prompt is None:
                prompt = NarrativeGenerator(repo / cfg["prompt"]["path"], glossary, None)
            ids = {d["jet_id"] for d in sample["diagnostics"]}
            if ids & seen_ids:
                issues.append(f"{blk}: {len(ids & seen_ids)} jets shared with earlier blocks")
            seen_ids.update(ids)
            if reference is not None and reference != sample.get("reference_sha256"):
                issues.append(f"{blk}: different reference distributions or gate")
            reference = sample.get("reference_sha256")
            counts = sample["regimes_at_selection"]
            summaries.append(f"{blk}: {sample['n']} unique jets, "
                             f"{counts.get('full', 0)} full, {counts.get('caveat', 0)} caveat, "
                             f"{counts.get('abstain', 0)} abstained, "
                             f"{sample['n_narratable']} eligible per generator")

        for model in MODELS:
            filename = f"{blk}_{model}.jsonl"
            candidates = [d / filename for d in run_dirs if (d / filename).is_file()]
            if len(candidates) > 1:
                issues.append(f"{filename}: multiple matching runs")
            path = candidates[0] if candidates else run_dirs[0] / filename
            try:
                records = read_records(path, args.strict, issues)
                if not records:
                    if path.is_file():
                        issues.append(f"{filename}: no usable records")
                    continue
                if sample and model in configured:
                    try:
                        validate_run(records, sample, configured[model], prompt, cfg["llm"])
                    except (KeyError, TypeError, ValueError) as exc:
                        issues.append(f"{filename}: {exc}")
                        if args.strict:
                            continue
                scores, attempts = _score_records(records, glossary, args.attempt,
                                                  check_delivery=args.strict)
                if sample and len(scores) != sample["n_narratable"]:
                    issues.append(f"{filename}: scored {len(scores)} of "
                                  f"{sample['n_narratable']} eligible jets")
                data[model][blk] = scores
                delivery[model][blk] = attempts
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(f"{filename}: {exc}")
    if args.strict and issues:
        raise SystemExit("Strict report blocked:\n  " + "\n  ".join(issues))
    for issue in issues:
        print(f"WARNING: {issue}", file=sys.stderr)
    if args.strict:
        print(f"Validated {len(configured)} generators")
        for summary in summaries:
            print(summary)
    elif summaries:
        print("PRELIMINARY REPORT")
    return data, delivery


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=repo / "narrative/configs/narrative_top.yaml")
    p.add_argument("--blocks", nargs="+", default=["v16"],
                   help="File prefixes to pool; v16 is the 100-jet sample the paper reports")
    # The extra blocks b1-b5 are kept outside git, in extra_blocks/, so pooling
    # them with v16 means reading two directories. First match wins.
    p.add_argument("--runs", type=Path, nargs="+", default=None,
                   help="Directories to search for <block>_<model>.jsonl "
                        "(default: the narratives dir from the config)")
    p.add_argument("--models", nargs="+", default=None,
                   help="Run names to report (default: `generators` in the config). "
                        "The published v16: gemini-3.5-flash deepseek-v4-flash "
                        "gemini-3.5-flash-lite gpt-oss-120b")
    p.add_argument("--attempt", choices=["first", "final"], default="final",
                   help="first: the model unaided (the published v16 contract); "
                        "final: the delivered narrative after the retry loop")
    p.add_argument("--strict", action="store_true",
                   help="Require a complete uniform sample and matching final runs for all "
                        "configured generators before printing metrics")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    MODELS[:] = args.models or [g["name"] for g in cfg["generators"]]
    TASK[0] = load_task(cfg)
    FAMILIES.update(getattr(TASK[0], "REPORT_FAMILIES", {}))
    glossary = load_glossary(repo / cfg["glossary"]["path"], require_reviewed=True)
    run_dirs = args.runs or [repo / cfg["outputs"]["narratives"]]

    data, delivery = collect_runs(args, cfg, repo, glossary, run_dirs)

    present = [b for b in args.blocks if any(data[m].get(b) for m in MODELS)]
    if not present:
        print("No completed narrative attempts available.")
        return
    print(f"blocks pooled: {', '.join(present)}   attempt: {args.attempt}\n")

    print("POOLED")
    head = "".join(f"{f:>8}" for f in list(FAMILIES) + ["TOTAL"])
    print(f"  {'model':<24}{head}{'95% CI':>16}{'n':>6}")
    pooled: Dict[str, dict] = {}
    for model in MODELS:
        merged = {}
        for blk, jets in data[model].items():
            merged.update({(blk, j): v for j, v in jets.items()})
        if not merged:
            continue
        pooled[model] = merged
        n = len(merged)
        row = "".join(
            f"{sum(v[f] for v in merged.values()) / n:>8.2f}" for f in list(FAMILIES) + ["TOTAL"]
        )
        k = sum(v["TOTAL"] for v in merged.values())
        lo, hi = wilson(k, n)
        print(f"  {model:<24}{row}   [{lo:.2f}, {hi:.2f}]{n:>6}")

    print("\nTOTAL PER BLOCK  (spread here is sampling noise, not disagreement)")
    print(f"  {'model':<24}" + "".join(f"{b:>8}" for b in present) + f"{'sd':>8}")
    for model in MODELS:
        if model not in pooled:
            continue
        rates = []
        cells = ""
        for blk in present:
            jets = data[model].get(blk)
            if not jets:
                cells += f"{'--':>8}"
                continue
            r = sum(v["TOTAL"] for v in jets.values()) / len(jets)
            rates.append(r)
            cells += f"{r:>8.2f}"
        sd = (
            math.sqrt(sum((x - sum(rates) / len(rates)) ** 2 for x in rates) / (len(rates) - 1))
            if len(rates) > 1
            else float("nan")
        )
        print(f"  {model:<24}{cells}{sd:>8.3f}")

    print("\nPAIRED COMPARISONS ON TOTAL  (exact McNemar over the shared jets)")
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            if a not in pooled or b not in pooled:
                continue
            keys = sorted(set(pooled[a]) & set(pooled[b]))
            if not keys:
                print(f"  {a} vs {b}: no shared jets")
                continue
            x = sum(1 for k in keys if pooled[a][k]["TOTAL"] and not pooled[b][k]["TOTAL"])
            y = sum(1 for k in keys if not pooled[a][k]["TOTAL"] and pooled[b][k]["TOTAL"])
            pv = mcnemar(x, y)
            verdict = "significant" if pv < 0.05 else "not significant"
            print(f"  {a:<24} vs {b:<24}{x:>4}/{y:<4} n={len(keys):<4} p={pv:.4f}  {verdict}")

    # The cost of the refine loop: how many attempts a delivered narrative took.
    # Only under --attempt final, so the first-attempt report stays as it was.
    if args.attempt != "final":
        return
    max_att = int((cfg.get("llm") or {}).get("max_attempts", 5))
    print(f"\nATTEMPTS TO DELIVERY  (first attempt that passes, re-verified; "
          f"mean over the jets delivered within {max_att})")
    hist_head = "".join(f"{k:>5}" for k in range(1, max_att + 1))
    print(f"  {'model':<24}{'mean':>6}{'sd':>6}{'deliv':>7}{hist_head}{'fail':>6}")
    for model in MODELS:
        ks = [k for blk in present for k in delivery[model].get(blk, {}).values()]
        if not ks:
            continue
        ok = [k for k in ks if k > 0]
        mean = sum(ok) / len(ok) if ok else float("nan")
        sd = (math.sqrt(sum((k - mean) ** 2 for k in ok) / (len(ok) - 1))
              if len(ok) > 1 else float("nan"))
        hist = "".join(f"{sum(1 for k in ok if k == i):>5}" for i in range(1, max_att + 1))
        print(f"  {model:<24}{mean:>6.2f}{sd:>6.2f}{len(ok):>4}/{len(ks):<3}{hist}"
              f"{sum(1 for k in ks if k == 0):>6}")


if __name__ == "__main__":
    main()
