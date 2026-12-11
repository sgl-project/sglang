"""Validate the prefill embedding benchmark's request-success accounting."""

import asyncio
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from transformers import AutoTokenizer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPrefillEmbeddingResponse(CustomTestCase):
    def test_batch_validation_reaches_http_success_accounting(self):
        directory = Path(__file__).resolve().parents[4] / "benchmark/prefill_only"
        utilities = ModuleType("util")
        vars(utilities).update(runpy.run_path(str(directory / "util.py")))
        utilities.generate_text_with_token_count = lambda *a, **kw: "sample"
        with (
            patch.dict(sys.modules, {"util": utilities}),
            patch.object(AutoTokenizer, "from_pretrained", return_value=object()),
        ):
            run = runpy.run_path(str(directory / "bench_embeddings.py"))[
                "run_benchmark"
            ]

        async def run_responses(**options):
            vector = {"embedding": [1.0, 2.0]}
            payloads = [
                {"data": [vector, vector]},
                {"data": [vector]},
                {"data": [vector, {"embedding": []}]},
                {"data": [vector, {"embedding": [3.0]}]},
                {"data": [vector, {"embedding": "ab"}]},
                {"message": "no embedding data"},
            ]

            async def respond(request):
                index = int(request.match_info["index"])
                return web.json_response(payloads[index])

            app = web.Application()
            app.router.add_post("/{index}", respond)
            async with TestServer(app) as server, aiohttp.ClientSession() as session:
                results = asyncio.Queue()
                _, payload = options["build_request_func"](0, options["item_count"])
                for index in range(len(payloads)):
                    await utilities.make_http_call(
                        session,
                        payload,
                        index,
                        results,
                        str(server.make_url(f"/{index}")),
                        options["response_validator"],
                    )
            return [results.get_nowait()[2] for _ in payloads]

        for dimensions, expected in (
            (None, [True, False, False, False, False, False]),
            (2, [True, False, False, False, False, False]),
        ):
            with (
                self.subTest(dimensions=dimensions),
                patch.dict(
                    run.__globals__,
                    MATRYOSHKA_DIMENSIONS=dimensions,
                    run_generic_benchmark=run_responses,
                ),
            ):
                self.assertEqual(asyncio.run(run(1, 1, 2)), expected)


if __name__ == "__main__":
    unittest.main()
