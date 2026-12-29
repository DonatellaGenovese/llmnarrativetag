"""Shared names and validation for judge and human ratings."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

DIMENSIONS = ("linguistic_realization", "physical_soundness", "overall_satisfaction")
LEGACY_DIMENSIONS = ("linguistic_realization", "internal_consistency", "overall_satisfaction")
# CSV abbreviation, human sheet header, table label
COLUMNS = {
    "linguistic_realization": ("ling", "Linguistic-Realization", "Ling. Realization"),
    "physical_soundness": ("phys", "Physical-Soundness", "Physical Soundness"),
    "internal_consistency": ("inte", "Internal-Consistency", "Int. Consistency"),
    "overall_satisfaction": ("over", "Overall-Satisfaction", "Overall Sat."),
}


def dimensions(prompt_id: str):
    if prompt_id == "judge-v3":
        return DIMENSIONS
    if prompt_id in ("judge-v1", "judge-v2"):
        return LEGACY_DIMENSIONS
    raise ValueError(f"unsupported judge prompt {prompt_id!r}")


def truncated_judgment(record: dict) -> bool:
    """Include older logs where the provider's stop reason is the only signal."""
    reason = record.get("stop") or record.get("finish_reason")
    return record.get("truncated") is True or str(reason).lower() in {
        "length", "model_length", "max_tokens", "model_context_window_exceeded",
    }


def validate_scores(verdict: dict, dims) -> None:
    for d in dims:
        field = verdict.get(d) if isinstance(verdict, dict) else None
        score = field.get("score") if isinstance(field, dict) else None
        if type(score) is not int or not 0 <= score <= 3:
            raise ValueError(f"{d}: expected an integer score in 0..3, got {score!r}")


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_table(path: Path) -> dict:
    """Read by blinded ID without silently losing duplicate rows or columns."""
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if "id" not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing id column or duplicate headers")
        for r in reader:
            if not r["id"] or r["id"] in rows or None in r:
                raise ValueError(f"{path}: invalid or duplicate ID at row {reader.line_num}")
            rows[r["id"]] = r
    if not rows:
        raise ValueError(f"{path}: empty table")
    return rows


def check_ids(rows, expected, name):
    if set(rows) != set(expected):
        raise ValueError(f"{name}: item IDs differ from KEY.csv "
                         f"({len(set(expected) - set(rows))} missing, "
                         f"{len(set(rows) - set(expected))} unexpected)")


def read_key(directory: Path) -> dict:
    rows = read_table(directory / "KEY.csv")
    if len({(r["model"], r["jet_id"]) for r in rows.values()}) != len(rows):
        raise ValueError("KEY.csv contains duplicate model/jet pairs")
    if len({(r["block"], r.get("cohort"), r.get("prompt_id")) for r in rows.values()}) != 1:
        raise ValueError("KEY.csv combines different samples or rubrics")
    first = next(iter(rows.values()))
    if "cohort" in first:
        if not first["cohort"] or first["prompt_id"] != "judge-v3":
            raise ValueError("invalid annotation cohort or rubric")
        if len({r["model"] for r in rows.values()}) * len({r["jet_id"] for r in rows.values()}) != len(rows):
            raise ValueError("KEY.csv contains incomplete generator groups")
        for nid, r in rows.items():
            text = (directory / "items" / f"{nid}.txt").read_text().strip()
            if text_digest(text) != r["text_sha256"]:
                raise ValueError(f"{nid}: annotation text differs from KEY.csv")
    return rows
