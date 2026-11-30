"""Anomaly detection as a task of the narrative core (see narrative.task).

Named by `task: anomaly.narrative.task` in anomaly/configs/narrative_anomaly.yaml.
What it adds to the top-tagging core:

  * the artefact: AnomalyArtefactBuilder (IAD detector, rarity bands, gate on
    rarities);
  * tags: [AR], the detector rarity; [DEC], the decision; [A] and [AS], the
    detector's and the surrogate's band;
  * [D<i>] read on the sign of phi alone, with the two words the artefact
    declares: contributions are not oriented towards the decision here;
  * Ident: no particle, process or signal named (`verifier.banned_terms` in the
    config), with its correction line and its report column.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from narrative.verifier import Violation

# The detector rarity: % of background reference jets scoring higher than this one.
SCALAR_TAGS = {"AR": "detector_rarity"}

# Tag -> {written form: canonical word}. Up to prompt ad-v2 [DEC] asked for the
# single word "background"; narratives written under it stay valid.
WORD_ALIASES: Dict[str, Dict[str, str]] = {"DEC": {"background": "background-like"}}

FEEDBACK = {
    "identity_claim": (
        "IDENTITY",
        "describe how the jet differs from the background reference without naming "
        "any particle, process or signal; do not use that word at all, even in its "
        "everyday sense",
    ),
}

REPORT_FAMILIES = {"Ident": ("identity_claim",)}

# Set from the config by configure(), which narrative.task.load_task calls.
BANNED_TERMS: List[str] = []


def configure(cfg: dict) -> None:
    BANNED_TERMS[:] = list((cfg.get("verifier") or {}).get("banned_terms") or [])


def make_builder(repo: Path, cfg: dict):
    from .artefact import AnomalyArtefactBuilder
    return AnomalyArtefactBuilder(repo, cfg)


def direction_word(phi: float, words: Dict[str, str]) -> str:
    """Contributions are not oriented, so the word depends on the sign alone,
    with the two words the artefact declares."""
    return words["positive"] if phi >= 0 else words["negative"]


def decision_word(decision: str, words: Dict[str, str]) -> str:
    """The decision as [DEC] must carry it: the artefact's own word,
    `anomalous` or `background-like` (prompt ad-v3: copy `decision`)."""
    return words["positive"] if decision == "anomalous" else f"{words['negative']}-like"


def required_reading_tags(artefact: dict) -> List[str]:
    """The decision and the two bands are always required."""
    out: List[str] = []
    if "direction_words" in artefact:
        out.append("DEC")
    if "detector_band" in artefact:
        out.append("A")
    if "surrogate_band" in artefact:
        out.append("AS")
    return out


def expected_words(artefact: dict) -> Dict[str, str]:
    """The words travel in the artefact; the bands are words the artefact
    already holds, computed by the builder from the rarities."""
    out: Dict[str, str] = {}
    words = artefact.get("direction_words")
    if words:
        out["DEC"] = decision_word(artefact.get("decision"), words)
    if "detector_band" in artefact:
        out["A"] = artefact["detector_band"]
    if "surrogate_band" in artefact:
        out["AS"] = artefact["surrogate_band"]
    if words:
        for position, f in enumerate(artefact.get("features", []), start=1):
            out[f"D{f.get('i', position)}"] = direction_word(float(f["phi"]), words)
    return out


def extra_checks(narrative: str, artefact: dict) -> List[Violation]:
    """Identity claims. The detector never learns what the signal is, so the
    narrative may say how the jet differs from the background but not what
    produced it. Each term is a whole-word, case-insensitive regular expression."""
    out: List[Violation] = []
    for term in BANNED_TERMS:
        for m in re.finditer(rf"(?<![A-Za-z0-9_])(?:{term})(?![A-Za-z0-9_])", narrative, re.I):
            out.append(Violation(
                "identity_claim",
                f"names {m.group(0)!r}: the detector does not know what produced the jet",
            ))
            break
    return out
