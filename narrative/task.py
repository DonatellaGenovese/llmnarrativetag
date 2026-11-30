"""Task extensions: how a use case other than top tagging plugs into the core.

The core (artefact builder, verifier, feedback, report) is written for top
tagging and needs nothing else. A config may name a task module instead,

    task: some.package.task

and that module adapts the core to its own artefact. Every attribute is
optional; what is missing falls back to the top-tagging behaviour.

    make_builder(repo, cfg)            the artefact builder (object with the
                                       same interface as narrative.artefact.ArtefactBuilder)
    SCALAR_TAGS: {tag: artefact key}   numeric tags beyond the core ones
    WORD_ALIASES: {tag: {written: canonical}}
    expected_words(artefact) -> {tag: word}
                                       word tags beyond, or overriding, the core ones
    required_reading_tags(artefact) -> [tag]
                                       word tags that must appear, beyond the core ones
    configure(cfg)                     called once with the config, e.g. to read
                                       settings its checks need
    extra_checks(narrative, artefact) -> [Violation]
                                       checks of its own, run after the core ones
    FEEDBACK: {kind: (category, fix)}  correction lines for those checks' violations
    REPORT_FAMILIES: {column: (kind, ...)}
                                       report columns for those checks

The core never imports a task module by name: it is loaded from the config,
so the core runs unchanged when no task module is installed.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional

TOP = (None, "", "top")


def load_task(cfg: dict) -> Optional[ModuleType]:
    """The task module the config names, or None for top tagging."""
    name = cfg.get("task")
    if name in TOP:
        return None
    module = importlib.import_module(name)
    # The checks of a task may read their own config (e.g. a list of banned
    # words); it is handed over once, here.
    if hasattr(module, "configure"):
        module.configure(cfg)
    return module
