"""Validate a Google Sheets Responses CSV against the frozen annotation plan."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from evaluation.annotation_plan import compact, read_plan
from evaluation.ratings import COLUMNS, DIMENSIONS, text_digest


def import_ratings(directory, source, study_id, participants=None, out=None):
    """Validate all responses before exporting one file per selected participant."""
    root = directory.parent if directory.name == "initial" and (directory.parent / "KEY.csv").is_file() else directory
    items, initial, orders, digest = read_plan(root)
    count = initial if directory != root else len(items)
    expected_hash = text_digest(compact(["study", study_id, digest]))
    by_person = {}
    required = {"study_id", "dataset_hash", "rubric_version", "annotator_id", "narrative_id", "order_index"}
    required.update(d + "_score" for d in DIMENSIONS)
    with source.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("missing or duplicate Responses columns")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"malformed row at line {reader.line_num}")
            if (r["study_id"], r["dataset_hash"], r["rubric_version"]) != (study_id, expected_hash, "judge-v3"):
                raise ValueError(f"wrong study, dataset or rubric at line {reader.line_num}")
            aid, nid = r["annotator_id"], r["narrative_id"]
            if not re.fullmatch(r"A[0-9]{3,}", aid) or int(aid[1:]) < 1:
                raise ValueError(f"invalid annotator ID {aid!r}")
            order = orders[(int(aid[1:]) - 1) % len(orders)]
            rows = by_person.setdefault(aid, {})
            if nid in rows:
                raise ValueError(f"{aid}: duplicate ID {nid}")
            if nid not in order or r["order_index"] != str(order.index(nid) + 1):
                raise ValueError(f"{aid}: unknown ID or wrong order for {nid}")
            scores = [r[d + "_score"] for d in DIMENSIONS]
            if any(s not in {"0", "1", "2", "3"} for s in scores):
                raise ValueError(f"{aid}: scores must be integers in 0..3")
            # Retain dimension-specific comments without exposing browser tokens.
            def details(field):
                values = {d: r[d + field] for d in DIMENSIONS if r.get(d + field)}
                return json.dumps(values, ensure_ascii=False) if values else ""
            rows[nid] = [nid, *scores, details("_evidence"), details("_reason")]

    selected = sorted(by_person) if participants is None else participants
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("expected distinct participants with responses")
    target = out or directory / "results"
    files = {}
    for aid in selected:
        rows = by_person.get(aid, {})
        if len(rows) != count:
            raise ValueError(f"{aid}: expected {count} responses, found {len(rows)}")
        order = orders[(int(aid[1:]) - 1) % len(orders)][:count]
        if set(rows) != set(order):
            raise ValueError(f"{aid}: wrong set of narrative IDs")
        files[target / f"annotator_{aid}.csv"] = [rows[nid] for nid in order]
    if target.exists() and any(target.glob("annotator_*.csv")):
        raise ValueError(f"{target} already contains human ratings, use a fresh directory")
    target.mkdir(parents=True, exist_ok=True)
    for path, rows in files.items():
        with path.open("x", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", *(COLUMNS[d][1] for d in DIMENSIONS), "evidence_span", "notes"])
            writer.writerows(rows)
    return len(files), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=Path, required=True, help="Initial or full annotation directory")
    parser.add_argument("--input", type=Path, required=True, help="Responses CSV")
    parser.add_argument("--study-id", required=True, help="Study ID in the Config sheet")
    parser.add_argument("--annotators", nargs="+", help="Participant IDs to include (default all respondents)")
    parser.add_argument("--out", type=Path, help="Defaults to SET/results")
    args = parser.parse_args()
    try:
        n, count = import_ratings(args.set, args.input, args.study_id, args.annotators, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Imported {count} narratives per annotator for {n} annotators.")


if __name__ == "__main__":
    main()
