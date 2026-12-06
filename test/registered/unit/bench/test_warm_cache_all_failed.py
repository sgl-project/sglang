"""Warm-cache benchmark failures report the request error path."""

import asyncio
import random
import runpy
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestWarmCacheAllFailed(CustomTestCase):
    def test_failed_responses_do_not_reach_empty_percentile(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "benchmark/hicache/bench_warm_cache.py"
        )
        benchmark = runpy.run_path(str(path))["benchmark_shared_prefix_pct"]
        args = SimpleNamespace(
            total_tokens=8,
            num_prompts=2,
            output_len=1,
            max_concurrency=1,
            disable_ignore_eos=False,
            extra_request_body={},
            backend="sglang",
            output_file=None,
        )
        tokenizer = SimpleNamespace(encode=lambda *_a, **_kw: [1])

        async def serve_run(mixed):
            count = 0

            async def respond(_request):
                nonlocal count
                count += 1
                if mixed and count == 1:
                    return web.Response(
                        text='data: {"text":"ok","meta_info":{"completion_tokens":1}}\n\ndata: [DONE]\n',
                        content_type="text/event-stream",
                    )
                return web.json_response({"error": "fixture 503"}, status=503)

            app = web.Application()
            app.router.add_post("/generate", respond)
            async with TestServer(app) as server:
                return await benchmark(
                    str(server.make_url("/generate")),
                    str(server.make_url("/")),
                    tokenizer,
                    list(range(32)),
                    random.Random(42),
                    pct=0,
                )

        with patch.dict(
            benchmark.__globals__,
            args=args,
            flush_cache=lambda _url: None,
            time=SimpleNamespace(
                sleep=lambda _seconds: None, perf_counter=time.perf_counter
            ),
        ):
            metrics, _, _, _, total = asyncio.run(serve_run(mixed=True))
            self.assertEqual((metrics.completed, total), (1, 2))
            with self.assertRaisesRegex(RuntimeError, "All requests failed"):
                asyncio.run(serve_run(mixed=False))


if __name__ == "__main__":
    unittest.main()
