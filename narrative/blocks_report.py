"""Re-verify narratives under one contract and report pooled and per-block rates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import yaml

from .checkpoints import atomic_write
from .generator import NarrativeGenerator, load_glossary
from .report_validation import read_records, read_sample, validate_run
from .task import load_task
from .truncation import is_truncated, truncation_summary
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


def _score_records(records, glossary, which, *, check_delivery=False, task=None):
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
                         task=task, prompt_id=r.get("prompt_id"))
            passed = rep.ok and not is_truncated(att["completion"])
            if passed and not delivery[jet]:
                delivery[jet] = k
            if att is selected:
                kinds = {v.kind for v in rep.violations}
                scores[jet] = {f: not (kinds & set(ks)) for f, ks in FAMILIES.items()}
                scores[jet]["TOTAL"] = passed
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


def verified_deliveries(records, glossary, task=None):
    """Reproduce the strict final report's attempts per delivered narrative."""
    _, attempts = _score_records(records, glossary, "final", check_delivery=True, task=task)
    return [k for k in attempts.values() if k > 0]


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
    truncations = []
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
                                                  check_delivery=args.strict, task=TASK[0])
                if sample and len(scores) != sample["n_narratable"]:
                    issues.append(f"{filename}: scored {len(scores)} of "
                                  f"{sample['n_narratable']} eligible jets")
                data[model][blk] = scores
                delivery[model][blk] = attempts
                truncations.append(f"  {blk} / {model}  {truncation_summary(records)}")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(f"{filename}: {exc}")
    if args.strict and issues:
        raise SystemExit("Strict report blocked:\n  " + "\n  ".join(issues))
    for issue in issues:
        print(f"WARNING: {issue}", file=sys.stderr)
    header = ([f"Validated {len(configured)} generators", *summaries] if args.strict
              else ["PRELIMINARY REPORT"])
    if truncations:
        header.extend(["OUTPUT LIMITS (all attempts, including rewrites)", *truncations])
    return data, delivery, header


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=repo / "narrative/configs/narrative_top.yaml")
    p.add_argument("--blocks", nargs="+", default=["v16"], help="File prefixes to pool")
    p.add_argument("--runs", type=Path, nargs="+", default=None,
                   help="Directories to search for <block>_<model>.jsonl "
                        "(default: the narratives dir from the config)")
    p.add_argument("--models", nargs="+", default=None,
                   help="Run names to report (default: `generators` in the config)")
    p.add_argument("--attempt", choices=["first", "final"], default="final",
                   help="Report the first attempt or the last attempt made")
    p.add_argument("--save", action="store_true",
                   help="Save a four-decimal text report in the first runs directory")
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

    data, delivery, header = collect_runs(args, cfg, repo, glossary, run_dirs)

    present = [b for b in args.blocks if any(data[m].get(b) for m in MODELS)]
    if not present:
        print("No completed narrative attempts available.")
        return

    def render(digits):
        return "\n".join([*header, *report_lines(data, delivery, present, args, cfg, digits)]) + "\n"

    print(render(2), end="")
    if args.save:
        kind = "report" if args.strict else "preview"
        filename = f"{'_'.join(args.blocks)}_{kind}_{args.attempt}.txt"
        atomic_write(run_dirs[0] / filename, render(4))


def select_top_three(delivered):
    """Use exact counts on the same eligible jets in validated final reports."""
    if len(delivered) < 3:
        raise ValueError("Automatic selection requires at least three generators")
    # Once delivery counts tie, the lower sum also gives the lower mean.
    keys = {model: (-len(ks), -ks.count(1), sum(ks)) for model, ks in delivered.items()}
    ranked = sorted(keys, key=keys.get)
    if len(ranked) > 3 and keys[ranked[2]] == keys[ranked[3]]:
        tied = [m for m in ranked if keys[m] == keys[ranked[2]]]
        raise ValueError("TOP 3 unresolved, tie at cutoff among " + ", ".join(tied))
    return ranked[:3]


def top_three(delivered):
    try:
        return "TOP 3  " + ", ".join(select_top_three(delivered))
    except ValueError as exc:
        return str(exc)


def report_lines(data, delivery, present, args, cfg, digits):
    """Format the same verified snapshot for the terminal and the saved report."""
    models = [m for m in MODELS if any(data[m].values())]
    yield f"blocks pooled: {', '.join(present)}   attempt: {args.attempt}\n"
    yield "POOLED"
    fields = [*FAMILIES, "TOTAL"]
    yield f"  {'model':<24}" + "".join(f"{f:>8}" for f in fields) + f"{'n':>6}"
    for model in models:
        rows = [v for jets in data[model].values() for v in jets.values()]
        n = len(rows)
        rates = [sum(v[f] for v in rows) / n for f in fields]
        row = "".join(f"{r:>8.{digits}f}" for r in rates)
        yield f"  {model:<24}{row}{n:>6}"

    yield "\nTOTAL PER BLOCK"
    yield f"  {'model':<24}" + "".join(f"{b:>12}" for b in present) + f"{'sd':>8}"
    for model in models:
        rates = []
        cells = ""
        for blk in present:
            jets = data[model].get(blk)
            if not jets:
                cells += f"{'--':>12}"
                continue
            r = sum(v["TOTAL"] for v in jets.values()) / len(jets)
            rates.append(r)
            cells += f"{r:>12.{digits}f}"
        sd = (
            math.sqrt(sum((x - sum(rates) / len(rates)) ** 2 for x in rates) / (len(rates) - 1))
            if len(rates) > 1
            else float("nan")
        )
        yield f"  {model:<24}{cells}{sd:>8.{digits}f}"

    if args.attempt != "final":
        return
    max_att = int((cfg.get("llm") or {}).get("max_attempts", 5))
    yield f"\nATTEMPTS TO DELIVERY  (mean over the jets delivered within {max_att} attempts)"
    hist_head = "".join(f"{k:>5}" for k in range(1, max_att + 1))
    yield f"  {'model':<24}{'mean':>8}{'sd':>8}{'deliv':>9}{hist_head}{'fail':>6}"
    delivered = {}
    for model in models:
        ks = [k for blk in present for k in delivery[model].get(blk, {}).values()]
        ok = [k for k in ks if k > 0]
        delivered[model] = ok
        mean = sum(ok) / len(ok) if ok else float("nan")
        sd = (math.sqrt(sum((k - mean) ** 2 for k in ok) / (len(ok) - 1))
              if len(ok) > 1 else float("nan"))
        hist = "".join(f"{ok.count(i):>5}" for i in range(1, max_att + 1))
        yield (f"  {model:<24}{mean:>8.{digits}f}{sd:>8.{digits}f}{len(ok):>5}/{len(ks):<3}{hist}"
               f"{len(ks) - len(ok):>6}")

    if args.strict and len(models) >= 3:
        yield "\n" + top_three(delivered)


if __name__ == "__main__":
    main()
