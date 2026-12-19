"""Timing for the OCR benchmark includes reading the response body."""

import asyncio
import runpy
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOCRResponseLatency(CustomTestCase):
    def test_latency_covers_response_body(self):
        script = Path(__file__).resolve().parents[4] / "benchmark/ocr/bench_sglang.py"
        request = runpy.run_path(str(script))["run_ocr_request"]
        clock = 5.0

        async def read_body():
            nonlocal clock
            clock += 0.25
            return {"choices": [{"message": {"content": "text"}}]}

        @asynccontextmanager
        async def post(*_args, **_kwargs):
            nonlocal clock
            clock += 0.125
            yield SimpleNamespace(status=200, json=read_body)

        with patch.dict(
            request.__globals__, time=SimpleNamespace(perf_counter=lambda: clock)
        ):
            output, latency = asyncio.run(
                request(
                    SimpleNamespace(post=post), "unused", "model", "image", "ocr", 2
                )
            )
        self.assertEqual(output, "text")
        self.assertEqual(latency, 0.375)


if __name__ == "__main__":
    unittest.main()
