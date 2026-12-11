"""The pointwise scoring benchmark counts only complete score responses."""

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

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillPointwiseScoreResponse(CustomTestCase):
    def test_only_complete_score_matrices_count_as_success(self):
        directory = Path(__file__).resolve().parents[4] / "benchmark/prefill_only"
        utilities = ModuleType("util")
        vars(utilities).update(runpy.run_path(str(directory / "util.py")))
        with patch.dict(sys.modules, {"util": utilities}):
            run = runpy.run_path(str(directory / "bench_score.py"))["run_benchmark"]

        payloads = [
            {"scores": [[0.0, 0.0], [-2.0, -1.0]]},
            {"scores": [[0.25, 0.75]]},
            {"scores": [[0.25, 0.75], [0.5]]},
            {"scores": [[[0.25], [0.75]], [[0.5], [0.5]]]},
            {"scores": None},
            {"logprobs": [[-1.0, -2.0], [-2.0, -1.0]]},
            {"scores": [[0.25, 0.75], ["0.5", 0.5]]},
        ]

        async def run_responses(**options):
            async def respond(request):
                return web.json_response(payloads[int(request.match_info["index"])])

            app = web.Application()
            app.router.add_post("/{index}", respond)
            results = asyncio.Queue()
            async with TestServer(app) as server, aiohttp.ClientSession() as session:
                for index in range(len(payloads)):
                    await utilities.make_http_call(
                        session,
                        {},
                        index,
                        results,
                        str(server.make_url(f"/{index}")),
                        options["response_validator"],
                    )
            return [results.get_nowait()[2] for _ in payloads]

        with patch.dict(
            run.__globals__,
            SCORE_LABEL_TOKEN_IDS=[1, 2],
            create_score_request_builder=lambda: None,
            run_generic_benchmark=run_responses,
        ):
            actual = asyncio.run(run(1, 1, 2))
        self.assertEqual(actual, [True] + [False] * (len(payloads) - 1))


if __name__ == "__main__":
    unittest.main()
