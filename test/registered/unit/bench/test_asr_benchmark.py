"""Regression coverage for ASR benchmark response handling."""

import asyncio
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import httpx

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def load_bound_asr():
    script = (
        Path(__file__).resolve().parents[4] / "benchmark" / "asr" / "bench_sglang.py"
    )
    # Only the full benchmark uses these optional evaluation dependencies.
    evaluate = ModuleType("evaluate")
    evaluate.load = None
    with patch.dict(
        sys.modules, {"evaluate": evaluate, "librosa": ModuleType("librosa")}
    ):
        return runpy.run_path(str(script))["bound_asr"]


class TestAsrBenchmark(CustomTestCase):
    def test_stream_http_errors_are_excluded_from_scoring(self):
        bound_asr = load_bound_asr()

        def tokenizer(text, add_special_tokens=False):
            return SimpleNamespace(input_ids=text.split())

        cases = (
            (
                200,
                'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n',
                (1, "hello", "hello"),
            ),
            (200, "data: [DONE]\n\n", (0, "", "hello")),
            (503, '{"error":"service unavailable"}', None),
        )
        for status, body, expected in cases:
            with self.subTest(status=status, body=body):
                transport = httpx.MockTransport(
                    lambda req: httpx.Response(status, text=body)
                )
                with (
                    httpx.Client(transport=transport) as client,
                    patch("httpx.stream", client.stream),
                ):
                    result = asyncio.run(
                        bound_asr(
                            asyncio.Semaphore(1),
                            None,
                            "mock-model",
                            tokenizer,
                            ([0.0] * 160, 16000),
                            "hello",
                            api_type="transcription",
                            stream=True,
                            base_url="http://127.0.0.1",
                        )
                    )
                self.assertEqual(result[1:] if result is not None else None, expected)


if __name__ == "__main__":
    unittest.main()
