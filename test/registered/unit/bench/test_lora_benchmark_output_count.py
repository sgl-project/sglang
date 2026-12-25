"""Regression for LoRA benchmark token counts when generation stops early."""

import asyncio
import runpy
import unittest
from argparse import Namespace
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLoraBenchmarkOutputCount(CustomTestCase):
    def test_uses_server_completion_token_count(self):
        asyncio.run(self._check_output_counts())

    async def _check_output_counts(self):
        script = Path(__file__).resolve().parents[4] / "benchmark/lora/lora_bench.py"
        request_fn = runpy.run_path(str(script))["async_request_openai_completions"]
        request_fn.__globals__["args"] = Namespace(base_only=True)

        async def generate(request):
            payload = await request.json()
            self.assertEqual(payload["sampling_params"]["max_new_tokens"], 128)
            supplied_count = payload["text"]
            meta_info = (
                {}
                if supplied_count == "legacy"
                else {"completion_tokens": int(supplied_count)}
            )
            return web.json_response(
                {
                    "text": "" if supplied_count == "0" else "done",
                    "meta_info": meta_info,
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            for supplied_count, expected_count in [("3", 3), ("0", 0), ("legacy", 128)]:
                with self.subTest(completion_tokens=supplied_count):
                    output = await request_fn(
                        Namespace(
                            api_url=str(server.make_url("/generate")),
                            prompt=supplied_count,
                            prompt_len=1,
                            output_len=128,
                        )
                    )
                    self.assertTrue(output.success, getattr(output, "error", ""))
                    self.assertEqual(output.output_len, expected_count)


if __name__ == "__main__":
    unittest.main()
