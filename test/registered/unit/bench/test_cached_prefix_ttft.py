"""Measure cached-prefix TTFT from the first generated token."""

import asyncio
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCachedPrefixTTFT(CustomTestCase):
    def test_metadata_chunk_is_not_a_generated_token(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "benchmark/disaggregation/bench_cached_prefix.py"
        )
        run = runpy.run_path(str(path))["main"]

        async def benchmark(result, emits_token):
            async def generate(request):
                await request.json()
                response = web.StreamResponse(
                    headers={"Content-Type": "text/event-stream"}
                )
                await response.prepare(request)
                await response.write(
                    b'data: {"text":"","meta_info":{"completion_tokens":0}}\n\n'
                )
                if emits_token:
                    await asyncio.sleep(0.25)
                    # A generated control token can have no visible text.
                    await response.write(
                        b'data: {"text":"","meta_info":{"completion_tokens":1}}\n\n'
                    )
                await response.write(b"data: [DONE]\n\n")
                return response

            app = web.Application()
            app.router.add_post("/generate", generate)
            async with TestServer(app) as server:
                await run(
                    SimpleNamespace(
                        url=str(server.make_url("/")).rstrip("/"),
                        workers=[],
                        prefix=0,
                        unique=2,
                        output=1,
                        requests=1,
                        concurrency=1,
                        result=str(result),
                    )
                )

        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "report.json"
            asyncio.run(benchmark(result, emits_token=True))
            (record,) = json.loads(result.read_text())["records"]
            self.assertGreaterEqual(record["ttft_s"], 0.2)
            self.assertLess(record["elapsed_s"] - record["ttft_s"], 0.15)
            missing = Path(directory) / "no-token.json"
            with self.assertRaisesRegex(RuntimeError, "ended before producing a token"):
                asyncio.run(benchmark(missing, emits_token=False))
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
