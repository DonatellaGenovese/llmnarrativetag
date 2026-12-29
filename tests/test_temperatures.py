"""Verify requested temperatures and seeds in serialized requests, without provider calls."""
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from google import genai
from google.oauth2.credentials import Credentials

from narrative.orchestrator import Orchestrator


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "narrative/configs/narrative_top.yaml"


class TemperatureTest(unittest.TestCase):
    def test_initial_and_refinement_requests_for_all_generators(self):
        # An incomplete narrative forces all four rewrites.
        def vertex_send(client, request, **kwargs):
            requests.append(json.loads(request.content)["generationConfig"])
            candidate = {"content": {"role": "model", "parts": [{"text": "incomplete"}]}}
            return httpx.Response(200, json={"candidates": [candidate]}, request=request)

        def chat_send(request, **kwargs):
            requests.append(json.loads(request.data))
            return io.BytesIO(b'{"choices":[{"message":{"content":"incomplete"}}]}')

        with (
            patch("narrative.orchestrator.ReferenceStats.load"),
            patch("narrative.orchestrator.ArtefactBuilder"),
            patch.dict(os.environ, DEEPSEEK_API_KEY="test-only"),
            patch("httpx.Client.send", vertex_send),
            patch("urllib.request.urlopen", chat_send),
            patch("socket.socket.connect", side_effect=AssertionError("offline test")),
        ):
            for g in yaml.safe_load(CONFIG.read_text())["generators"]:
                with self.subTest(model=g["name"]):
                    requests = []
                    orch = Orchestrator(ROOT, CONFIG, backend=g["backend"], model=g["model"],
                                        reasoning_effort=g.get("reasoning_effort"),
                                        extra_body=g.get("extra_body"))
                    if g["backend"] == "vertex":
                        client = genai.Client(vertexai=True, project="test", location="global",
                                               credentials=Credentials(token="test-only"))
                        self.addCleanup(client.close)
                        orch.generator.client._client = client
                    result = orch._complete(dict(status="pending", regime="full", attempts=[],
                                                 artefact={"features": [], "decision": "top"},
                                                 prompt_id=orch.generator.prompt_id))
                    self.assertFalse(result.get("request_errors"), result.get("request_errors"))
                    attempts = result["attempts"]
                    self.assertEqual([a["kind"] for a in attempts], ["generate"] + ["refine"] * 4)
                    expected = [0.0, 0.2, 0.2, 0.2, 0.2]
                    self.assertEqual([r["temperature"] for r in requests], expected)
                    self.assertEqual([a["completion"]["temperature"] for a in attempts], expected)
                    seeds = [42, 43, 44, 45, 46]
                    self.assertEqual([r["seed"] for r in requests], seeds)
                    self.assertEqual([a["seed"] for a in attempts], seeds)
                    self.assertEqual([a["completion"]["seed"] for a in attempts], seeds)
                    for request, attempt in zip(requests, attempts):
                        completion = attempt["completion"]
                        if g["backend"] == "vllm":
                            self.assertEqual(request["max_tokens"], 8192)
                        self.assertEqual(completion["reasoning_effort"], request.get("reasoning_effort"))
                        template = request.get("chat_template_kwargs", {})
                        self.assertIs(completion["enable_thinking"], template.get("enable_thinking"))
                        self.assertIsNone(completion["thinking_level"])
                        self.assertIsNone(completion["thoughts_token_count"])
                        self.assertIsNone(completion["reasoning_chars"])
                    if g["backend"] == "deepseek":
                        self.assertTrue(all(r["reasoning_effort"] == "none" for r in requests))
