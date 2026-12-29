"""Score shared verified final narratives from a sweep or a standalone item set.

The default rubric is judge-v3. Each judge sees only the narrative with its
tags removed. Keep the same input for human annotators when measuring agreement.

The default judge is muse-spark-1.3 via Meta (META_API_KEY or ~/.meta_key).
Optionally select zai-glm-5-3 via Mistral (MISTRAL_API_KEY or ~/.mistral_key).
Use --dry-run to inspect the selection before making API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from narrative.generator import NarrativeGenerator, load_glossary
from narrative.report_validation import read_records, read_sample, validate_run
from narrative.truncation import is_truncated

from evaluation.ratings import (
    DIMENSIONS, LEGACY_DIMENSIONS, text_digest, truncated_judgment, validate_scores,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "narrative/configs/narrative_top.yaml"
DEFAULT_PROMPT = REPO / "evaluation/judge_prompt_v3.yaml"

# `reasoning` is what the judge is pinned to, and it is part of its identity
# rather than a knob. Reasoning was measured and it did not help: it costs
# thinking tokens and latency without buying sensitivity, and on the one probe
# with an unambiguous answer it made the verdict worse.
#
# The Mistral-API judges cannot switch reasoning off: GLM 5.3 and Mistral Large 4
# accept only low, high or max (measured, 2026-11-06). They are pinned to the
# floor, `low`, and every verdict records the reasoning tokens it spent, so the
# asymmetry with Sonnet is quantified rather than hidden. None of them shares a
# family with a generator; Mistral's own DeepSeek is left out for that reason.
JUDGES = {
    "claude-sonnet-5": {"backend": "anthropic", "model": "claude-sonnet-5", "reasoning": "off"},
    "zai-glm-5-3": {"backend": "mistral", "model": "zai-glm-5-3", "reasoning": "low",
                    "reasoning_effort": "low", "min_max_tokens": 8000},
    "zai-glm-5-3-flash": {"backend": "mistral", "model": "zai-glm-5-3-flash", "reasoning": "low",
                          "reasoning_effort": "low", "min_max_tokens": 8000},
    "mistral-large-4": {"backend": "mistral", "model": "mistral-large-4", "reasoning": "low",
                        "reasoning_effort": "low", "min_max_tokens": 8000},
    # Meta's Model API, OpenAI-style. Reasoning cannot be switched off either;
    # `minimal` is its floor (minimal/low/medium/high/xhigh). Not a generator's
    # family. The contributor tier is Meta's to train on: not the default.
    "muse-spark-1.3": {"backend": "meta", "model": "muse-spark-1.3", "reasoning": "minimal",
                       "reasoning_effort": "minimal", "min_max_tokens": 8000},
    "muse-spark-1.3-contributor": {"backend": "meta", "model": "muse-spark-1.3-contributor",
                                   "reasoning": "minimal", "reasoning_effort": "minimal",
                                   "min_max_tokens": 8000},
}
# Muse belongs to a different model family from each narrative generator.
DEFAULT_JUDGES = ["muse-spark-1.3"]
JUDGE_SEED = 42
# Meta still accepts the deprecated best-effort seed on Chat Completions.
SEED_FIELDS = {"meta": "seed", "mistral": "random_seed"}


def read_key(env: str, path: str) -> str:
    key = os.environ.get(env, "")
    if not key and Path(path).expanduser().exists():
        key = Path(path).expanduser().read_text().strip()
    if not key:
        raise RuntimeError(f"no credential: set {env} or write it to {path}")
    return key


def parse_verdict(text: str, dimensions=DIMENSIONS) -> dict:
    """Pull the JSON object out of a reply, tolerating a fenced block around it.

    Raises rather than guessing: a verdict that cannot be read is a datum about
    the prompt, and silently coercing it would hide exactly what a pilot run is
    for.
    """
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    v = json.loads(m.group(0))
    validate_scores(v, dimensions)
    return v


def call_anthropic(system: str, prompt: str, model: str, max_tokens: int = 2000) -> dict:
    import anthropic

    # An identity-linked API key (one issued to a person rather than to an
    # organisation) is refused with a 400 unless the request names the workspace
    # it acts in. Plain organisation keys ignore the header, so sending it when
    # it is available is safe either way.
    headers = {}
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
    if not ws and Path("~/.anthropic_workspace").expanduser().exists():
        ws = Path("~/.anthropic_workspace").expanduser().read_text().strip()
    if ws:
        headers["anthropic-workspace-id"] = ws

    client = anthropic.Anthropic(
        api_key=read_key("ANTHROPIC_API_KEY", "~/.anthropic_key"),
        default_headers=headers or None,
    )
    # No temperature: Sonnet 5 rejects sampling parameters outright.
    #
    # Thinking off, and explicitly so: it is on by default here, and left alone
    # the reasoning tokens are drawn from max_tokens and truncated the reply on
    # the one probe that needed the most deliberation, at 2000 tokens with a
    # verdict half written.
    r = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return {"text": text, "usage": {"in": r.usage.input_tokens, "out": r.usage.output_tokens},
            "stop": r.stop_reason, "thinking": "disabled",
            "temperature": None, "top_p": None, "seed": None, "seed_parameter": None,
            "served_model": getattr(r, "model", None),
            "model_version": getattr(r, "model_version", None),
            "system_fingerprint": getattr(r, "system_fingerprint", None)}


def call_mistral(system: str, prompt: str, model: str, max_tokens: int = 2000,
                 effort: Optional[str] = None,
                 url: str = "https://api.mistral.ai/v1/chat/completions",
                 key_env: str = "MISTRAL_API_KEY", key_path: str = "~/.mistral_key",
                 provider: str = "mistral") -> dict:
    """One call to an OpenAI-style chat-completions API: Mistral's (which also
    serves the Z.ai GLMs) by default, Meta's through `call_meta`.

    Over urllib rather than an SDK, as llm_client does for the OpenAI-style
    generators. Greedy decoding: temperature 0, and top_p 1 with it, since the
    API refuses greedy sampling with any other top_p.

    Reasoning models answer with a list of parts, `thinking` and `text`. Only the
    text is the verdict; the thinking is never parsed, and is recorded by size.
    """
    import urllib.error
    import urllib.request

    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
    }
    seed_field = SEED_FIELDS[provider]
    body[seed_field] = JUDGE_SEED
    if effort is not None:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {read_key(key_env, key_path)}",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            d = json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{provider} {model}: HTTP {e.code}: {e.read().decode()[:300]}") from e

    choice = d["choices"][0]
    content = choice["message"].get("content") or ""
    thinking_chars = 0
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        thinking_chars = sum(len(json.dumps(p.get("thinking", ""))) for p in content
                             if p.get("type") == "thinking")
    else:
        text = content
    u = d.get("usage", {}) or {}
    usage = {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if rt is not None:
        usage["reasoning"] = rt
    if thinking_chars:
        usage["thinking_chars"] = thinking_chars
    return {"text": text, "usage": usage, "stop": choice.get("finish_reason"),
            "thinking": f"effort={effort}" if effort else "default",
            "temperature": body["temperature"], "top_p": body["top_p"],
            "seed": body[seed_field], "seed_parameter": seed_field,
            "served_model": d.get("model"), "model_version": d.get("model_version"),
            "system_fingerprint": d.get("system_fingerprint")}


def call_meta(system: str, prompt: str, model: str, max_tokens: int = 2000,
              effort: Optional[str] = None) -> dict:
    """Meta Model API Chat Completions, with an optional base URL override."""
    base = os.environ.get("META_BASE_URL", "https://api.meta.ai/v1").rstrip("/")
    return call_mistral(system, prompt, model, max_tokens, effort,
                        url=f"{base}/chat/completions", key_env="META_API_KEY",
                        key_path="~/.meta_key", provider="meta")


def judge_one(narrative: str, judge: str, prompt: dict, max_tokens: int) -> dict:
    spec = JUDGES[judge]
    task = prompt["task"].replace("{narrative}", narrative)
    # Reasoning and verdict share a budget. A minimum reduces truncation risk.
    max_tokens = max(max_tokens, spec.get("min_max_tokens", 0))
    t0 = time.time()
    if spec["backend"] == "anthropic":
        raw = call_anthropic(prompt["system"].strip(), task, spec["model"], max_tokens)
    elif spec["backend"] == "mistral":
        raw = call_mistral(prompt["system"].strip(), task, spec["model"], max_tokens,
                           spec.get("reasoning_effort"))
    elif spec["backend"] == "meta":
        raw = call_meta(prompt["system"].strip(), task, spec["model"], max_tokens,
                        spec.get("reasoning_effort"))
    else:
        raise ValueError(f"unknown judge backend {spec['backend']!r}")
    # The outer record's "model" identifies the narrative generator.
    raw.update(judge_backend=spec["backend"], requested_model=spec["model"],
               max_tokens=max_tokens, reasoning_effort=spec.get("reasoning_effort"),
               timestamp_utc=datetime.now(timezone.utc).isoformat(),
               seconds=round(time.time() - t0, 1))
    return raw


def load_from_runs(runs: Path, block: str, models: Optional[List[str]], accepted_only: bool = True,
                   glossary: Optional[dict] = None, which: str = "final",
                   task=None, *, config=None) -> Dict[str, dict]:
    """Pair final, delivered and freshly verified narratives by jet across generators."""
    from narrative.blocks_report import select_top_three, verified_deliveries
    from narrative.verifier import verify

    if not accepted_only or which != "final":
        raise ValueError("judges accept only verified final narratives")
    automatic = models is None
    sample = None
    if automatic or block.startswith("uniform"):
        sample = read_sample(runs / f"{block}_jets.json")
        if config is None:
            raise ValueError("uniform runs require the narrative configuration")
        configured = {g["name"]: g for g in config["generators"]}
        if len(configured) != len(config["generators"]):
            raise ValueError("duplicate generator names in configuration")
        if automatic:
            models = list(configured)
        elif len(models) != 3:
            raise ValueError("select exactly three generators for a uniform block")
        prompt = NarrativeGenerator(Path(__file__).resolve().parents[1] / config["prompt"]["path"],
                                    glossary, None)
    if not models or len(set(models)) != len(models):
        raise ValueError("expected distinct generator names")

    out: Dict[str, dict] = {}
    delivered = {}
    accepted = {m: set() for m in models}
    for m in models:
        path = runs / f"{block}_{m}.jsonl"
        issues = []
        records = read_records(path, strict=True, issues=issues)
        if issues or not records:
            raise ValueError("\n".join(issues) or f"{path.name}: empty run")
        if sample is not None:
            validate_run(records, sample, configured[m], prompt, config["llm"])
            delivered[m] = verified_deliveries(records, glossary, task)
        short = m.replace("gemini-3.5-", "g").replace("deepseek-v4-", "d").replace("gpt-oss-", "o")
        for r in records:
            if r["status"] != "ok":
                continue
            jet = r["jet_id"]
            attempts = r["attempts"]
            if not attempts or "completion" not in attempts[-1] or "error" in attempts[-1]:
                raise ValueError(f"{path.name}: jet {jet} missing final completion")
            att = attempts[-1]
            if is_truncated(att["completion"]):
                raise ValueError(f"{path.name}: jet {jet} truncated final completion")
            raw = att["completion"]["text"]
            if r.get("narrative", raw) != raw or r["regime"] == "abstain":
                raise ValueError(f"{path.name}: jet {jet} inconsistent delivery")
            if sample is None and not verify(raw, r["artefact"], glossary=glossary, task=task,
                                            prompt_id=r.get("prompt_id")).ok:
                continue
            key = f"{short}-{jet}"
            if key in out:
                raise ValueError(f"duplicate narrative ID {key}")
            accepted[m].add(jet)
            out[key] = {
                "text": re.sub(r"[ \t]{2,}", " ",
                               re.sub(r"\[/?[A-Za-z][A-Za-z0-9_]*\]", "", raw)).strip(),
                "model": m, "jet_id": jet, "status": "ok", "status_recorded": r["status"],
                "regime": r["regime"], "view": "final", "attempt": att["attempt"],
                "n_attempts": len(attempts), "delivered": True,
                "decision": r["artefact"]["decision"],
            }
    # Rank on every eligible jet. Only the selected generators determine
    # which jets are shared, even when another generator failed on them.
    if automatic:
        models = select_top_three(delivered)
    common = set.intersection(*(accepted[m] for m in models))
    return {k: v for m in models for k, v in out.items()
            if v["model"] == m and v["jet_id"] in common}


def prepare_runs(config, block, models, prompt, jets=None):
    """Use exactly the same verified pool and fingerprint for humans and judges."""
    from narrative.task import load_task

    cfg = yaml.safe_load(config.read_text())
    glossary = load_glossary(REPO / cfg["glossary"]["path"], require_reviewed=True)
    meta = load_from_runs(REPO / cfg["outputs"]["narratives"], block, models, glossary=glossary,
                          task=load_task(cfg), config=cfg)
    common = {v["jet_id"] for v in meta.values()}
    if jets:
        missing = set(jets) - common
        if missing:
            raise ValueError(f"jets without verified finals from all generators: {sorted(missing)}")
        common = set(jets)
        meta = {k: v for k, v in meta.items() if v["jet_id"] in common}
    if not common:
        raise ValueError("no shared jets with verified final narratives")
    gens = list(dict.fromkeys(r["model"] for r in meta.values()))
    print(f"block {block} | selected generators: {', '.join(gens)}")
    print(f"common jets: {len(common)} x {len(gens)} generators"
          f" = {len(meta)} verified final narratives")
    payload = json.dumps([block, prompt, meta], sort_keys=True).encode()
    return meta, hashlib.sha256(payload).hexdigest()


def resume_state(path, cohort, prompt_id, dims, items):
    """Validate before appending. Only an unterminated last record can be torn."""
    done = set()
    tail = b""
    if not path.exists():
        return done, tail
    with path.open("rb") as fh:
        for i, line in enumerate(fh, 1):
            try:
                r = json.loads(line)
            except ValueError as exc:
                if line.endswith(b"\n"):
                    raise ValueError(f"{path}:{i}: corrupt JSON") from exc
                tail = line
                break
            if not isinstance(r, dict):
                raise ValueError(f"{path}:{i}: expected a JSON object")
            if r.get("cohort") != cohort or r["prompt_id"] != prompt_id or r["id"] not in items:
                raise ValueError(f"{path} contains judgments from a different sample or prompt")
            if "text_sha256" in r and r["text_sha256"] != text_digest(items[r["id"]]):
                raise ValueError(f"{path}:{i}: narrative changed")
            if "verdict" in r and not truncated_judgment(r):
                validate_scores(r["verdict"], dims)
                key = (r["id"], r["judge"], r.get("rep", 0))
                if key in done:
                    raise ValueError(f"{path}:{i}: duplicate verdict {key}")
                done.add(key)
    return done, tail


def prepare_append(path, tail):
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("r+b") as fh:
        if tail:
            # Preserve the torn bytes for inspection before removing the fragment.
            backup = path.with_suffix(path.suffix + "." + hashlib.sha256(tail).hexdigest()[:12] + ".partial")
            if not backup.exists():
                backup.write_bytes(tail)
            fh.seek(-len(tail), os.SEEK_END)
            if fh.read() != tail or backup.read_bytes() != tail:
                raise ValueError("judgment file changed during recovery")
            fh.truncate(fh.tell() - len(tail))
        else:
            fh.seek(-1, os.SEEK_END)
            if fh.read() != b"\n":
                fh.write(b"\n")


def load_items(d: Path) -> Dict[str, str]:
    """id -> the explanation text, taken from the item files as handed out."""
    out = {}
    for f in sorted(d.glob("*.txt")):
        body = f.read_text()
        # Strip only the archived v16 header. Keep separators within the prose.
        out[f.stem] = body.split("--- EXPLANATION (what the writer produced) ---\n\n", 1)[-1].strip()
    return out


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", type=Path, default=repo / "evaluation/annotation_set")
    p.add_argument("--items", default="items", help="Subdirectory of --set to score")
    p.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES, choices=list(JUDGES))
    p.add_argument("--only", nargs="+", default=None, help="Score just these ids, e.g. N01 N02")
    p.add_argument("--repeat", type=int, default=1, help="Score each item this many times")
    p.add_argument("--max-tokens", type=int, default=2000)
    p.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--from-runs", metavar="BLOCK", default=None,
                   help="Score a sweep block directly, e.g. uniform500, instead of an item directory")
    p.add_argument("--models", nargs="+", default=None,
                   help="Override automatic top-three selection with explicit generator names")
    p.add_argument("--attempt", choices=["final"], default="final",
                   help="Only verified, delivered final narratives are eligible")
    p.add_argument("--dry-run", action="store_true",
                   help="Check the inputs and count judgments without writing files or calling APIs")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="With --from-runs, the narrative config of the use case")
    p.add_argument("--jets", type=int, nargs="+", default=None,
                   help="With --from-runs, score only these jet ids (every model's narrative of each)")
    args = p.parse_args()

    prompt = yaml.safe_load(args.prompt.read_text())
    # Historical judge-v2 has no dimensions field.
    dims = tuple(prompt.get("dimensions") or LEGACY_DIMENSIONS)
    if args.repeat < 1 or len(args.judges) != len(set(args.judges)):
        p.error("expected a positive repeat count and distinct judges")
    meta: Dict[str, dict] = {}
    if args.from_runs:
        if args.only:
            p.error("use --jets with --from-runs to keep all generators paired")
        try:
            meta, cohort = prepare_runs(args.config, args.from_runs, args.models, prompt, args.jets)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            p.error(f"invalid run inputs: {exc}")
        items = {k: v["text"] for k, v in meta.items()}
    else:
        if args.models or args.jets:
            p.error("--models and --jets require --from-runs")
        items = load_items(args.set / args.items)
        if not items:
            p.error("empty annotation set")
        cohort = text_digest(json.dumps([prompt, items], sort_keys=True))
    ids = args.only or sorted(items)
    if len(set(ids)) != len(ids):
        p.error("duplicate item IDs")
    missing = [i for i in ids if i not in items]
    if missing:
        sys.exit(f"unknown ids: {' '.join(missing)}")

    tag = f"_{args.from_runs}_final" if args.from_runs else ""
    suffix = f"_{cohort[:12]}"
    out_path = args.out or (repo / f"evaluation/results/judgments{tag}_{prompt['id']}{suffix}.jsonl")

    try:
        done, tail = resume_state(out_path, cohort, prompt["id"], dims, items)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        p.error(str(exc))
    total = len(ids) * len(args.judges) * args.repeat
    print(f"Judges: {', '.join(args.judges)}")
    todo = sum(1 for n in ids for j in args.judges for k in range(args.repeat)
               if (n, j, k) not in done)
    print(f"{prompt['id']} | {len(ids)} items x {len(args.judges)} judges x {args.repeat}"
          f" = {total}"
          + (f", {total - todo} already done, {todo} to do" if done else ""))
    if args.dry_run:
        print(f"dry run only, output would be {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_append(out_path, tail)
    n_bad = 0
    with open(out_path, "a") as fh:
        for nid in ids:
            for judge in args.judges:
                for rep in range(args.repeat):
                    if (nid, judge, rep) in done:
                        continue
                    rec = {"id": nid, "judge": judge, "prompt_id": prompt["id"], "rep": rep}
                    rec.update(cohort=cohort, n_items=len(items), text_sha256=text_digest(items[nid]))
                    if nid in meta:
                        rec["block"] = args.from_runs
                        rec.update({k: v for k, v in meta[nid].items() if k != "text"})
                    try:
                        raw = judge_one(items[nid], judge, prompt, args.max_tokens)
                        rec.update(raw)
                        rec["truncated"] = truncated_judgment(rec)
                        if rec["truncated"]:
                            raise ValueError(f"truncated judge response (stop={rec.get('stop')})")
                        rec["verdict"] = parse_verdict(raw["text"], dims)
                        scores = " ".join(f"{d[:4]}={rec['verdict'][d]['score']}" for d in dims)
                        print(f"  {nid} {judge:<16} rep{rep}  {scores}  ({raw['seconds']}s)")
                    except Exception as exc:
                        n_bad += 1
                        rec["error"] = f"{type(exc).__name__}: {exc}"
                        print(f"  {nid} {judge:<16} rep{rep}  FAILED: {rec['error'][:110]}")
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
    print(f"\nwrote -> {out_path}" + (f"   ({n_bad} failed)" if n_bad else ""))
    if n_bad:
        sys.exit("Some verdicts failed. Rerun the same command to retry them.")


if __name__ == "__main__":
    main()
