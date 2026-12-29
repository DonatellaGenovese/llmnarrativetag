"""Abstention gate, generation, verification and retry, for a set of jets.

    build artefact -> regime?
        abstain -> record, no model call
        full / caveat -> generate -> verify -> pass? keep : retry

Two retry modes, `llm.retry_mode`:

  refine     the PONTE loop (hercolelab/personalized_xai). A rejected narrative
             goes back to the same model with the verifier's failures on it and
             the de-duplicated history of every earlier failure on this jet
             (narrative.feedback), and the model rewrites it whole, at
             `refine_temperature`. Up to `max_attempts`; the first that passes
             is delivered, and if none does nothing is.
  resample   each retry generates afresh, blind to what failed, with the next
             seed and a temperature raised by `retry_temperature_step`. At
             temperature 0 a fixed seed would reproduce the failing narrative
             verbatim and the loop would spin without ever recovering.

Every attempt is written out, failures included: the rate at which narratives
survive verification is itself a Part 4 measurement, and it cannot be recovered
from the accepted ones alone.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import yaml

from . import feedback
from .artefact import ArtefactBuilder, REGIME_ABSTAIN, REGIME_CAVEAT, additivity_error
from .checkpoints import atomic_write, fingerprint, locked_run, restore
from .generator import NarrativeGenerator, load_glossary
from .llm_client import LLMClient
from .stats import ReferenceStats
from .task import load_task
from .truncation import is_truncated, truncation_summary
from .verifier import verify

STATUS_OK = "ok"
STATUS_ABSTAINED = "abstained"
STATUS_FAILED = "failed_verification"
STATUS_ERROR = "error"


def sample_jets(n: int, n_rows: int, seed: int, path: Path) -> List[int]:
    """Row indices for a run, drawn once and reused.

    The file is the unit of comparison: every model must narrate the *same*
    jets, or half of any difference between them is sampling noise. If `path`
    exists it is loaded verbatim and `n`/`seed` are ignored.

    Sampling is not optional. The TopLandscape test file is ordered in blocks of
    up to 100 identical labels, so the first N rows are not a sample of anything
    — the first 8 are all QCD.
    """
    if path.exists():
        return json.loads(path.read_text())["jets"]
    rng = np.random.default_rng(seed)
    jets = sorted(int(i) for i in rng.choice(n_rows, size=min(n, n_rows), replace=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"n": len(jets), "seed": seed, "n_rows": n_rows, "jets": jets}))
    return jets


class Orchestrator:
    def __init__(
        self,
        repo: Path,
        config_path: Path,
        model: Optional[str] = None,
        backend: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        prompt: Optional[Path] = None,
        extra_body: Optional[dict] = None,
    ):
        self.repo = repo
        self.cfg = yaml.safe_load(config_path.read_text())
        # CLI overrides, so one config serves every model in a sweep across
        # providers without being edited between runs. `prompt` additionally
        # lets an ablation hold everything else fixed while varying one prompt:
        # comparing two prompts through two edited configs invites a second,
        # unnoticed difference between them.
        if prompt:
            self.cfg["prompt"] = {**self.cfg["prompt"], "path": str(prompt)}
        if model:
            self.cfg["llm"] = {**self.cfg["llm"], "model": model}
        if backend:
            self.cfg["llm"] = {**self.cfg["llm"], "backend": backend}
        if reasoning_effort:
            self.cfg["llm"] = {**self.cfg["llm"], "reasoning_effort": reasoning_effort}
        if extra_body:
            self.cfg["llm"] = {**self.cfg["llm"], "extra_body": extra_body}
        # Resolve the run label to the provider ID after CLI overrides. Include
        # the release metadata in the settings fingerprint used for resume.
        llm = self.cfg["llm"]
        for g in self.cfg.get("generators", []):
            if g["backend"] == llm["backend"] and llm["model"] in (g["name"], g["model"]):
                llm["model"] = g["model"]
                if g.get("documented_version"):
                    llm["documented_version"] = g["documented_version"]
                break
        if llm["backend"] == "vllm" and os.environ.get("VLLM_MODEL_REVISION"):
            llm["revision"] = os.environ["VLLM_MODEL_REVISION"]
        # The batch prepares artefacts sequentially. Protect direct run_one
        # calls too, since the EBM does not guarantee thread-safe prediction.
        self._build_lock = threading.Lock()

        # Top tagging by default; a config may name a task module that brings
        # its own artefact builder and checks (narrative.task).
        self.task = load_task(self.cfg)
        if self.task is not None and hasattr(self.task, "make_builder"):
            self.builder = self.task.make_builder(repo, self.cfg)
        else:
            stats = ReferenceStats.load(repo / self.cfg["outputs"]["stats"])
            self.builder = ArtefactBuilder(repo / self.cfg["inputs"]["model"], stats, self.cfg)
        self.glossary = load_glossary(
            repo / self.cfg["glossary"]["path"],
            require_reviewed=bool(self.cfg["glossary"]["require_reviewed"]),
        )
        self.generator = NarrativeGenerator(
            repo / self.cfg["prompt"]["path"],
            self.glossary,
            LLMClient.from_config(self.cfg),
        )
        self.max_attempts = int(self.cfg["llm"]["max_attempts"])
        self.base_seed = self.cfg["llm"].get("seed") or 0
        self.base_temperature = float(self.cfg["llm"]["temperature"])
        self.retry_temp_step = float(self.cfg["llm"].get("retry_temperature_step", 0.0))
        # "refine": the PONTE loop, each retry rewrites the rejected narrative
        # from the verifier's failures. "resample": each retry generates afresh
        # with the next seed and a higher temperature, blind to what failed.
        self.retry_mode = self.cfg["llm"].get("retry_mode", "resample")
        if self.retry_mode not in ("refine", "resample"):
            raise ValueError(f"llm.retry_mode must be refine or resample, not {self.retry_mode!r}")
        self.refine_temperature = float(self.cfg["llm"].get("refine_temperature", 0.2))

    def _prepare(self, df, index: int) -> dict:
        with self._build_lock:
            record = self.builder.build(df, index)
        artefact, meta = record["artefact"], record["meta"]
        add_err = (self.builder.additivity_error(record) if hasattr(self.builder, "additivity_error")
                   else additivity_error(record))
        meta["additivity_error"] = round(add_err, 4)

        out = {
            "jet_id": artefact["jet_id"],
            "row": int(index),
            "status": STATUS_ABSTAINED,
            "regime": meta["regime"],
            "artefact": artefact,
            "meta": meta,
            "prompt_id": self.generator.prompt_id,
            "narrative": None,
            "attempts": [],
        }

        if meta["regime"] == REGIME_ABSTAIN and hasattr(self.builder, "abstention_reason"):
            out["abstention_reason"] = self.builder.abstention_reason(meta)
            return out
        if meta["regime"] == REGIME_ABSTAIN:
            out["abstention_reason"] = (
                f"|residual| = {abs(meta['residual']):.3f} exceeds "
                f"{self.builder.caveat_threshold}; the observable basis does not "
                "account for this decision closely enough to describe it"
            )
            return out

        # Direct --jets requests can bypass the complete-observable sample.
        if meta.get("imputed_observables"):
            raise ValueError(f"Jet {artefact['jet_id']} has imputed observables "
                             f"{meta['imputed_observables']}. Only measured values can be narrated.")
        caveat = meta["regime"] == REGIME_CAVEAT
        out["prompt_hash"] = self.generator.prompt_hash(artefact, caveat=caveat)

        out["retry_mode"] = self.retry_mode
        if self.retry_mode == "refine":
            out["refine_id"] = self.generator.refine_id
        out["status"] = "pending"
        return out

    def run_one(self, df, index: int) -> dict:
        return self._complete(self._prepare(df, index))

    def _complete(self, out, save=None, stop=None):
        if out["status"] in (STATUS_ABSTAINED, STATUS_OK, STATUS_FAILED):
            return out
        artefact = out["artefact"]
        caveat = out["regime"] == REGIME_CAVEAT
        last_text, last_lines, history = None, [], []

        def assess(completion):
            report = verify(completion["text"], artefact, glossary=self.glossary,
                            task=self.task, prompt_id=out["prompt_id"])
            truncated = is_truncated(completion)
            lines = feedback.failure_lines(report.violations, task=self.task)
            if truncated:
                lines.insert(0, "The response reached the output token limit. Rewrite it more concisely.")
            return report, report.ok and not truncated, lines

        # Reconstruct the feedback from completed attempts without calling the
        # model. Request errors have no text and consume no refinement slots.
        for previous in out["attempts"]:
            last_text = previous["completion"]["text"]
            _, passed, last_lines = assess(previous["completion"])
            if passed:
                raise ValueError(f"Unexpected passing attempt on pending jet {out['jet_id']}")
            feedback.update_history(history, last_lines)

        for attempt in range(len(out["attempts"]), self.max_attempts):
            if stop is not None and stop.is_set():
                return out
            seed = self.base_seed + attempt
            refining = self.retry_mode == "refine" and attempt > 0 and last_text is not None
            if refining:
                temperature = self.refine_temperature
            else:
                temperature = self.base_temperature + attempt * self.retry_temp_step
            try:
                if refining:
                    failures_txt = feedback.render(last_lines, "No failures recorded.")
                    history_txt = feedback.render(history, "No prior feedback history.")
                    completion, _ = self.generator.refine(
                        artefact, last_text, failures_txt, history_txt,
                        caveat=caveat, seed=seed, temperature=temperature,
                    )
                else:
                    completion, _ = self.generator.generate(
                        artefact, caveat=caveat, seed=seed, temperature=temperature
                    )
            except Exception as exc:  # network, quota, auth
                out.setdefault("request_errors", []).append(
                    {"attempt": attempt, "seed": seed, "error": repr(exc)}
                )
                out["status"] = STATUS_ERROR
                return out

            result = completion.to_dict()
            report, passed, new_lines = assess(result)
            record = {
                "attempt": attempt,
                "kind": "refine" if refining else "generate",
                "seed": seed,
                "completion": result,
                "ok": passed,
                "violations": [
                    {"kind": v.kind, "detail": v.detail, "tag": v.tag} for v in report.violations
                ],
            }
            if refining:
                # What this attempt was told, so a rewrite can be read against it.
                record["feedback"] = {"failures": list(last_lines), "history": list(history)}
            out["attempts"].append(record)
            if passed:
                out["status"] = STATUS_OK
                out["narrative"] = completion.text
                return out
            if save is not None and attempt + 1 < self.max_attempts:
                out["status"] = "pending"
                save(out)
            last_text = completion.text
            last_lines = new_lines
            feedback.update_history(history, last_lines)

        # As in PONTE, nothing is delivered when no attempt passes; every
        # attempt stays in the record.
        out["status"] = STATUS_FAILED
        return out

    def run(self, indices: Sequence[int], out_path: Path, workers: int = 1) -> List[dict]:
        """Save each jet independently. Publish the JSONL in sample order."""
        import pandas as pd

        df = pd.read_parquet(self.repo / self.cfg["inputs"]["features"])
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(df) for i in indices):
            raise ValueError("Duplicate or out-of-range sample row")
        initial = [self._prepare(df, int(i)) for i in indices]
        if len({r["jet_id"] for r in initial}) != len(initial):
            raise ValueError("Duplicate jet ID in sample")
        # Cover the effective CLI overrides, ordered sample, artefacts and gate.
        # The rendered initial prompt hash does not include the refine template.
        signature = {
            "model": self.cfg["llm"]["model"],
            "backend": self.cfg["llm"]["backend"],
            "settings": fingerprint(self.cfg["llm"]),
            "sample": fingerprint(initial),
            "prompt": self.generator.prompt_id,
            "refinement": fingerprint(self.generator.refine_template),
            "verifier": fingerprint([Path(__file__).with_name(name).read_text()
                                     for name in ("verifier.py", "feedback.py")]),
        }
        if signature["backend"] == "vllm":
            signature["server"] = os.environ.get("VLLM_RUN_SIGNATURE")
        with locked_run(out_path, signature) as directory:
            records = restore(directory, initial, self.max_attempts)
            terminal = (STATUS_OK, STATUS_FAILED, STATUS_ABSTAINED)
            if out_path.exists():
                published = [json.loads(line) for line in out_path.read_text().splitlines()]
                if published != records or any(r["status"] not in terminal for r in records):
                    raise ValueError(f"{out_path}: output differs from checkpoints")
                print(f"Already complete: {out_path}")
                return records

            pending = sum(r["status"] not in terminal for r in records)
            print(f"{out_path}: {pending}/{len(records)} jets pending generation", flush=True)
            stop = threading.Event()

            def process(rec):
                path = directory / f"jet-{rec['row']}.json"

                def save(state):
                    atomic_write(path, json.dumps(state))

                if stop.is_set() or (rec["status"] in terminal and path.exists()):
                    return
                try:
                    self._complete(rec, save, stop)
                    save(rec)
                except BaseException:
                    # Do not start more requests after a worker or disk failure.
                    stop.set()
                    raise
                print(f"  jet {rec['jet_id']:>7}  {rec['regime']:<7}  {rec['status']:<20} "
                      f"({len(rec['attempts'])} attempts)", flush=True)

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                try:
                    for _ in pool.map(process, records):
                        pass
                except BaseException:
                    stop.set()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
            errors = sum(r["status"] == STATUS_ERROR for r in records)
            if errors:
                raise RuntimeError(f"{errors} jet(s) with request errors. Rerun to resume {out_path}")
            atomic_write(out_path, "".join(json.dumps(r) + "\n" for r in records))
            return records


def summarise(records: List[dict]) -> str:
    n = len(records)
    by_status, by_regime = {}, {}
    attempts = []
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_regime[r["regime"]] = by_regime.get(r["regime"], 0) + 1
        if r["status"] in (STATUS_OK, STATUS_FAILED):
            attempts.append(len(r["attempts"]))
    lines = [f"{n} jets"]
    lines.append("  status: " + ", ".join(f"{k}={v} ({v / n:.0%})" for k, v in sorted(by_status.items())))
    lines.append("  regime: " + ", ".join(f"{k}={v} ({v / n:.0%})" for k, v in sorted(by_regime.items())))
    if attempts:
        lines.append(f"  attempts per narrated jet: mean={np.mean(attempts):.2f} max={max(attempts)}")
        narrated = [r for r in records if r["status"] in (STATUS_OK, STATUS_FAILED)]
        lines.append("  " + truncation_summary(narrated))
        first = sum(1 for r in narrated if r["attempts"] and r["attempts"][0].get("ok"))
        final = sum(1 for r in narrated if r["status"] == STATUS_OK)
        m = len(narrated)
        lines.append(f"  verified: first attempt {first}/{m} ({first / m:.0%}), "
                     f"after retries {final}/{m} ({final / m:.0%})")
        # Include earlier attempts restored from checkpoints in the comparison.
        completions = [a["completion"] for r in narrated for a in r["attempts"]]
        for key in ("documented_version", "served_model", "model_version", "revision", "system_fingerprint"):
            values = sorted({c[key] for c in completions if c.get(key)})
            if values:
                prefix = "WARNING: multiple " if len(values) > 1 else ""
                lines.append(f"  {prefix}{key}: {', '.join(values)}")
    return "\n".join(lines)


def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=repo / "narrative/configs/narrative_top.yaml")
    p.add_argument("--jets", type=int, nargs="+", default=None, help="Explicit row indices")
    p.add_argument("--n", type=int, default=5, help="First N rows, if --jets is not given")
    p.add_argument("--model", default=None, help="Override llm.model from the config")
    p.add_argument("--backend", default=None, help="Override llm.backend from the config")
    p.add_argument("--reasoning-effort", default=None,
                   help="none/low/medium/high; for models that cannot switch reasoning off")
    p.add_argument("--prompt", type=Path, default=None,
                   help="Override prompt.path from the config; for prompt ablations")
    p.add_argument("--jets-file", type=Path, default=None,
                   help="Shared random sample; created on first use, reused after")
    p.add_argument("--sample", type=int, default=None, help="Sample size for --jets-file")
    p.add_argument("--sample-seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="Jets narrated concurrently; >1 only against a served model (vllm)")
    p.add_argument("--extra-body", default=None,
                   help="JSON merged into each OpenAI-compatible request, e.g. "
                        "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    args = p.parse_args()

    orch = Orchestrator(repo, args.config, model=args.model, backend=args.backend,
                        reasoning_effort=args.reasoning_effort, prompt=args.prompt,
                        extra_body=json.loads(args.extra_body) if args.extra_body else None)

    if args.jets_file:
        import pandas as pd

        n_rows = pd.read_parquet(
            repo / orch.cfg["inputs"]["features"], columns=["jet_id"]
        ).shape[0]
        indices = sample_jets(args.sample or args.n, n_rows, args.sample_seed, args.jets_file)
        print(f"{len(indices)} jets from {args.jets_file}")
    elif args.jets:
        indices = args.jets
    else:
        indices = list(range(args.n))

    print(f"model: {orch.cfg['llm']['model']}")
    out = args.out or (repo / orch.cfg["outputs"]["narratives"] / "narratives.jsonl")

    records = orch.run(indices, out, workers=args.workers)
    print()
    print(summarise(records))
    print(f"Wrote → {out}")


if __name__ == "__main__":
    main()
