"""Cross-check report inputs against the frozen uniform test sample."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .select_top_jets import METHOD, artefacts_digest
from .truncation import is_truncated


def read_sample(path: Path) -> dict:
    sample = json.loads(path.read_text())
    if not isinstance(sample, dict) or sample.get("method") != METHOD:
        raise ValueError("expected a uniform sample with per-jet diagnostics")
    diagnostics = sample["diagnostics"]
    rows = [d["row"] for d in diagnostics]
    ids = {d["jet_id"] for d in diagnostics}
    n = sample["n"]
    if (not n or rows != sample["jets"] or len(rows) != n or len(set(rows)) != n
            or len(ids) != n or sample["n_unique"] != n):
        raise ValueError("inconsistent sample size, rows or unique jet IDs")
    counts = Counter(d["regime"] for d in diagnostics)
    if (set(counts) - {"full", "caveat", "abstain"}
            or counts != Counter(sample["regimes_at_selection"])
            or sample["n_narratable"] != n - counts["abstain"]):
        raise ValueError("inconsistent sample regime counts")
    if not sample.get("artefacts_sha256"):
        raise ValueError("missing artefact digest")
    return sample


def read_records(path: Path, strict: bool, issues: list[str]) -> list[dict]:
    """Only previews may use completed checkpoints from an unfinished run."""
    partial = not path.is_file()
    if partial:
        issues.append(f"{path.name}: missing final file")
        if strict:
            return []
        directory = path.with_name(path.name + ".resume")
        lines = (p.read_text() for p in directory.glob("jet-*.json"))
    else:
        lines = path.read_text().splitlines()

    records = {}
    for number, line in enumerate(lines, 1):
        try:
            r = json.loads(line)
            jet = r["jet_id"]
            if jet in records:
                issues.append(f"{path.name}: duplicate jet {jet}")
                continue
            if partial and r["status"] in ("pending", "error"):
                continue
            if r["status"] not in ("ok", "failed_verification", "abstained"):
                issues.append(f"{path.name}: jet {jet} has unresolved status {r['status']}")
                continue
            records[jet] = r
        except (ValueError, KeyError, TypeError) as exc:
            issues.append(f"{path.name}: invalid record {number} ({exc})")
    return list(records.values())


def validate_run(records, sample, model, prompt, llm):
    """Match by ID, hashing artefacts in sample order even for shuffled files."""
    base_seed = llm.get("seed") or 0
    by_id = {r["jet_id"]: r for r in records}
    expected = {d["jet_id"] for d in sample["diagnostics"]}
    if set(by_id) != expected or len(records) != len(expected):
        raise ValueError(f"expected {len(expected)} distinct jets, got {len(by_id)} "
                         f"({len(expected - by_id.keys())} missing, "
                         f"{len(by_id.keys() - expected)} unexpected)")
    ordered = []
    for d in sample["diagnostics"]:
        jet = d["jet_id"]
        r = by_id[jet]
        art = r["artefact"]
        regime = d["regime"]
        if r["row"] != d["row"] or art["jet_id"] != jet or art["decision"] != d["decision"]:
            raise ValueError(f"jet {jet}: sample row, ID or decision mismatch")
        if r["regime"] != regime or r["meta"]["regime"] != regime:
            raise ValueError(f"jet {jet}: expected regime {regime}")
        if r["prompt_id"] != prompt.prompt_id:
            raise ValueError(f"jet {jet}: expected prompt {prompt.prompt_id}")
        ordered.append((r["row"], regime, art))
        attempts = r["attempts"]
        if not isinstance(attempts, list):
            raise ValueError(f"jet {jet}: invalid attempts")
        if regime == "abstain":
            if r["status"] != "abstained" or attempts or r["narrative"] is not None:
                raise ValueError(f"jet {jet}: inconsistent abstention")
            continue
        if r["prompt_hash"] != prompt.prompt_hash(art, caveat=regime == "caveat"):
            raise ValueError(f"jet {jet}: prompt hash mismatch")
        if (r["retry_mode"] != llm.get("retry_mode", "resample")
                or (r["retry_mode"] == "refine" and r["refine_id"] != prompt.refine_id)):
            raise ValueError(f"jet {jet}: refinement configuration mismatch")
        if not 1 <= len(attempts) <= llm["max_attempts"]:
            raise ValueError(f"jet {jet}: invalid attempt count")
        for i, attempt in enumerate(attempts):
            if attempt["attempt"] != i or "error" in attempt or "completion" not in attempt:
                raise ValueError(f"jet {jet}: invalid or unresolved attempt {i}")
            completion = attempt["completion"]
            if is_truncated(completion) and (attempt.get("ok") or
                                             (i == len(attempts) - 1 and r["status"] == "ok")):
                raise ValueError(f"jet {jet}: truncated attempt {i} marked as accepted")
            if not isinstance(completion["text"], str):
                raise ValueError(f"jet {jet}: missing response text")
            if completion["model"] != model["model"] or completion["backend"] != model["backend"]:
                raise ValueError(f"jet {jet}: generator or backend mismatch")
            # Validate the requested seed at both stages. Technical retries
            # reuse the same index and never advance the refinement sequence.
            expected_seed = base_seed + i
            for source, record in (("attempt", attempt), ("completion", completion)):
                seed = record.get("seed")
                if type(seed) is not int or seed != expected_seed:
                    raise ValueError(f"jet {jet}, attempt {i}: expected {source} seed "
                                     f"{expected_seed}, got {seed!r}")
        if r["status"] == "failed_verification":
            if len(attempts) != llm["max_attempts"] or r["narrative"] is not None:
                raise ValueError(f"jet {jet}: inconsistent verification failure")
        elif r["status"] != "ok" or r["narrative"] != attempts[-1]["completion"]["text"]:
            raise ValueError(f"jet {jet}: inconsistent delivery")
    if artefacts_digest(ordered) != sample["artefacts_sha256"]:
        raise ValueError("artefacts differ from the frozen sample")

