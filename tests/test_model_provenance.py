"""Exercise the actual client serializers with offline provider responses."""
import io
import json
import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from narrative.llm_client import LLMClient
from narrative.orchestrator import Orchestrator, summarise


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "narrative/configs/narrative_top.yaml"


def configured_client(backend, model):
    with patch("narrative.orchestrator.ReferenceStats.load"), patch("narrative.orchestrator.ArtefactBuilder"):
        return Orchestrator(ROOT, CONFIG, backend=backend, model=model).generator.client


def chat(client, *, message=None, **metadata):
    payload = dict(choices=[{"message": {"content": "answer", **(message or {})}}], **metadata)
    with patch.dict(os.environ, DEEPSEEK_API_KEY="test-only"), patch(
        "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
    ) as send:
        record = client.generate("system", "prompt").to_dict()
    return json.loads(send.call_args.args[0].data), json.loads(json.dumps(record))


class ModelProvenanceTest(unittest.TestCase):
    def test_reasoning_counts_distinguish_zero_from_missing(self):
        client = LLMClient(backend="vllm", model="test", thinking_budget=0)
        for tokens, message, chars in (
            (None, {}, None),
            (0, {"reasoning_content": ""}, 0),
            (17, {"reasoning": "private"}, 7),
            (None, {"reasoning": None, "reasoning_content": "private"}, 7),
        ):
            with self.subTest(tokens=tokens, message=message):
                usage = {} if tokens is None else {"completion_tokens_details": {"reasoning_tokens": tokens}}
                _, result = chat(client, message=message, usage=usage)
                self.assertEqual(result["reasoning_effort"], "none")
                self.assertIsNone(result["enable_thinking"])
                self.assertEqual(result["thoughts_token_count"], tokens)
                self.assertEqual(result["reasoning_chars"], chars)
                for key in ("thoughts_token_count", "reasoning_chars"):
                    self.assertEqual(result[key], result["usage"].get(key))
                self.assertNotIn("private", json.dumps(result))

    def test_vertex_reports_token_count_independently_of_budget(self):
        client = LLMClient(backend="vertex", model="test", thinking_budget=0)
        client._client = Mock()
        for tokens in (None, 0, 17):
            with self.subTest(tokens=tokens):
                client._client.models.generate_content.return_value = SimpleNamespace(
                    text="answer", usage_metadata=SimpleNamespace(thoughts_token_count=tokens)
                )
                result = client.generate("system", "prompt").to_dict()
                self.assertEqual(result["thinking_budget"], 0)
                self.assertIsNone(result["thinking_level"])
                self.assertEqual(result["thoughts_token_count"], tokens)
                self.assertIsNone(result["reasoning_chars"])

    def test_deepseek_run_name_and_alias_use_same_request(self):
        for name in ("deepseek-v4.1-flash-1214", "deepseek-flash"):
            with self.subTest(name=name):
                client = configured_client("deepseek", name)
                body, result = chat(client, model="deepseek-flash", system_fingerprint="fp1")
                self.assertEqual(body["model"], "deepseek-flash")
                self.assertNotIn("documented_version", body)
                self.assertEqual(result["model"], "deepseek-flash")
                self.assertEqual(result["served_model"], "deepseek-flash")
                self.assertIsNone(result["model_version"])
                self.assertEqual(result["documented_version"], "DeepSeek-V4.1-Flash-1214")
                self.assertEqual(result["system_fingerprint"], "fp1")
                self.assertEqual(datetime.fromisoformat(result["timestamp_utc"]).utcoffset(), timedelta(0))

    def test_vertex_records_response_version_even_after_thinking_fallback(self):
        client = LLMClient(backend="vertex", model="gemini-3.5-flash", thinking_budget=0)
        client._client = Mock()
        client._client.models.generate_content.side_effect = [
            ValueError("thinking unsupported"),
            SimpleNamespace(text="answer", model_version="provider-version"),
        ]
        result = client.generate("system", "prompt").to_dict()
        self.assertEqual(result["thinking_control"], "unsupported")
        self.assertIsNone(result["thinking_budget"])
        self.assertIsNone(result["thinking_level"])
        self.assertIsNone(result["thoughts_token_count"])
        self.assertEqual(result["model"], "gemini-3.5-flash")
        self.assertEqual(result["model_version"], "provider-version")
        self.assertEqual(result["served_model"], "provider-version")
        self.assertIsNone(result["system_fingerprint"])

    def test_vllm_revision_stays_local(self):
        with patch.dict(os.environ, VLLM_MODEL_REVISION="abc123"):
            client = configured_client("vllm", "qwen3.8-27b")
            body, result = chat(client, model="local-model")
            self.assertNotIn("revision", body)
            self.assertEqual(result["served_model"], "local-model")
            self.assertEqual(result["revision"], "abc123")
            _, other = chat(configured_client("deepseek", "deepseek-flash"))
            self.assertIsNone(other["revision"])
            self.assertIsNone(other["served_model"])

    def test_summary_flags_backend_change_across_attempts(self):
        client = configured_client("deepseek", "deepseek-flash")
        attempts = [dict(completion=chat(client, model="deepseek-flash", system_fingerprint=fp)[1])
                    for fp in ("first", "second")]
        summary = summarise([dict(status="ok", regime="full", attempts=attempts)])
        self.assertIn("WARNING: multiple system_fingerprint", summary)
        self.assertIn("first, second", summary)
