"""Exchange only blinded texts and fixed presentation orders with Apps Script."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.ratings import check_ids, read_key, read_table, text_digest


def compact(data):
    # Same representation as JSON.stringify for the lists of strings and integers below.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def read_plan(directory: Path):
    key = read_key(directory)
    items = [[nid, (directory / "items" / f"{nid}.txt").read_text().strip()] for nid in sorted(key)]
    initial = directory / "initial"
    first = read_key(initial) if initial.is_dir() else key
    if any(key.get(nid) != row for nid, row in first.items()):
        raise ValueError("initial set differs from full key")
    sheets = list(directory.glob("scoring_sheet*.csv"))
    if not sheets:
        raise ValueError("missing scoring sheets")
    orders = []
    for i in range(1, len(sheets) + 1):
        name = "scoring_sheet.csv" if len(sheets) == 1 else f"scoring_sheet_{i}.csv"
        order = list(read_table(directory / name))
        check_ids(order, key, name)
        if initial.is_dir():
            prefix = list(read_table(initial / name))
            check_ids(prefix, first, name)
            if order[:len(first)] != prefix:
                raise ValueError(f"{name}: initial order differs from full order")
        orders.append(order)
    digest = text_digest(compact(["judge-v3", items, len(first), orders]))
    return items, len(first), orders, digest


def export_plan(directory: Path):
    items, count, orders, digest = read_plan(directory)
    app = directory / "app"
    app.mkdir()
    with (app / "Narratives.csv").open("x", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["narrative_id", "narrative_text"])
        writer.writerows(items)
    with (app / "Orders.csv").open("x", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["slot", "initial_count", "assigned_order_json", "plan_hash"])
        for i, order in enumerate(orders, 1):
            writer.writerow([i, count, compact(order), digest])
