"""Per-jet checkpoints for interrupted generation on a shared filesystem."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .truncation import is_truncated


def fingerprint(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def atomic_write(path: Path, text: str):
    """A killed worker can leave a temporary file, never a partial checkpoint."""
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


@contextmanager
def locked_run(output: Path, signature: dict):
    """Refuse concurrent writers and changes to a run's inputs."""
    directory = output.with_name(output.name + ".resume")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {output}") from exc
        manifest = directory / "manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            changed = [key for key in signature.keys() | previous.keys()
                       if signature.get(key) != previous.get(key)]
            if changed:
                raise ValueError(f"{output}: changed {', '.join(sorted(changed))}. "
                                 "Use a new block or output path.")
        elif output.exists() or any(directory.glob("jet-*.json")):
            raise ValueError(f"{output}: no resume manifest. Preserving existing results. "
                             "Use a new block or output path.")
        else:
            atomic_write(manifest, json.dumps(signature, indent=2))
        yield directory


def restore(directory: Path, initial: list[dict], max_attempts: int) -> list[dict]:
    """Validate all checkpoints before the first request, retaining sample order."""
    rows = {r["row"]: r for r in initial}
    for path in directory.glob("jet-*.json"):
        saved = json.loads(path.read_text())
        row = saved["row"]
        if row not in rows or path.name != f"jet-{row}.json":
            raise ValueError(f"Unexpected or duplicate checkpoint: {path}")
        for key in ("jet_id", "regime", "artefact", "prompt_id", "prompt_hash"):
            if saved.get(key) != rows[row].get(key):
                raise ValueError(f"{path}: inconsistent {key}")
        attempts = saved["attempts"]
        if [a["attempt"] for a in attempts] != list(range(len(attempts))):
            raise ValueError(f"{path}: inconsistent attempt numbers")
        if saved["regime"] == "abstain":
            valid = saved["status"] == "abstained" and not attempts
        elif saved["status"] == "ok":
            valid = (0 < len(attempts) <= max_attempts and attempts[-1]["ok"]
                     and not is_truncated(attempts[-1]["completion"])
                     and saved["narrative"] == attempts[-1]["completion"]["text"])
        elif saved["status"] == "failed_verification":
            valid = len(attempts) == max_attempts and not any(a["ok"] for a in attempts)
        else:
            valid = (saved["status"] in ("pending", "error") and len(attempts) < max_attempts
                     and not any(a["ok"] for a in attempts))
        if not valid:
            raise ValueError(f"{path}: inconsistent status or attempts")
        rows[row] = saved
    return list(rows.values())

