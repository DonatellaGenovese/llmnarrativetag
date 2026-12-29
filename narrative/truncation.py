"""Output limits are a delivery constraint, separate from tag verification."""
from __future__ import annotations


def is_truncated(completion: dict) -> bool:
    """Also recognise historical completions that only recorded finish_reason."""
    reason = str(completion.get("finish_reason") or "").rsplit(".", 1)[-1].lower()
    return completion.get("truncated") is True or reason in {"length", "max_tokens"}


def truncation_summary(records) -> str:
    """Count all returned completions, including intermediate rewrites."""
    jets = affected = first = last = total = truncated = 0
    for r in records:
        flags = [is_truncated(a["completion"]) for a in r["attempts"] if "completion" in a]
        if not flags:
            continue
        jets += 1
        affected += any(flags)
        first += flags[0]
        last += flags[-1]
        total += len(flags)
        truncated += sum(flags)
    return (f"truncated attempts={truncated}/{total}, affected jets={affected}/{jets}, "
            f"first={first}/{jets}, last={last}/{jets}")
