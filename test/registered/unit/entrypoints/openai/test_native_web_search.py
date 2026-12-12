# SPDX-License-Identifier: Apache-2.0
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import orjson
from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.srt.entrypoints.openai.tool_server import NativeToolServer
from sglang.srt.entrypoints.search.exa_client import ExaClient
from sglang.srt.entrypoints.search.parallel_client import ParallelClient
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNativeWebSearch(CustomTestCase):
    def test_provider_selection(self):
        async def case():
            for provider, exa_key, parallel_key, expected in (
                (None, None, "parallel-test-key", None),
                (None, "exa-test-key", "parallel-test-key", ExaClient),
                ("exa", "exa-test-key", "parallel-test-key", ExaClient),
                ("parallel", "exa-test-key", "parallel-test-key", ParallelClient),
            ):
                with (
                    self.subTest(provider=provider, expected=expected),
                    envs.SGLANG_WEB_SEARCH_PROVIDER.override(provider),
                    envs.EXA_API_KEY.override(exa_key),
                    envs.PARALLEL_API_KEY.override(parallel_key),
                ):
                    server = NativeToolServer()
                    self.assertFalse(server.has_tool("python"))
                    self.assertEqual(server.has_tool("browser"), expected is not None)
                    if expected is not None:
                        async with server.get_tool_session("browser") as browser:
                            self.assertIsInstance(browser.client, expected)
                    await server.aclose()

        asyncio.run(case())

    def test_invalid_provider_configuration(self):
        for provider, missing_key, exa_key, parallel_key in (
            ("unknown", "must be 'exa' or 'parallel'", None, None),
            ("exa", "EXA_API_KEY", None, "parallel-test-key"),
            ("parallel", "PARALLEL_API_KEY", "exa-test-key", None),
        ):
            with (
                self.subTest(provider=provider),
                envs.SGLANG_WEB_SEARCH_PROVIDER.override(provider),
                envs.EXA_API_KEY.override(exa_key),
                envs.PARALLEL_API_KEY.override(parallel_key),
                self.assertRaisesRegex(ValueError, missing_key),
            ):
                NativeToolServer()

    def test_parallel_browser_search_open_and_find(self):
        async def case():
            url = "https://example.com/guide"
            key = "parallel-test-key"
            query = "example domain guide"
            requests = []

            async def search(request):
                requests.append(request.path)
                self.assertEqual(request.headers["x-api-key"], key)
                self.assertEqual(
                    await request.json(),
                    {
                        "search_queries": [query],
                        "mode": "fast",
                        "advanced_settings": {"max_results": 10},
                    },
                )
                return web.json_response(
                    {
                        "search_id": "search-example",
                        "results": [
                            {"title": "Guide", "url": url, "excerpts": ["A snippet."]}
                        ],
                    }
                )

            async def extract(request):
                requests.append(request.path)
                self.assertEqual(request.headers["x-api-key"], key)
                self.assertEqual(
                    await request.json(),
                    {"urls": [url], "advanced_settings": {"full_content": True}},
                )
                return web.json_response(
                    {
                        "results": [
                            {"title": "Guide", "url": url, "full_content": "A match."}
                        ]
                    }
                )

            app = web.Application()
            app.router.add_post("/v1/search", search)
            app.router.add_post("/v1/extract", extract)
            async with TestServer(app) as api:
                with (
                    envs.SGLANG_WEB_SEARCH_PROVIDER.override("parallel"),
                    envs.PARALLEL_API_KEY.override(key),
                    patch(
                        "sglang.srt.entrypoints.tool.ParallelClient",
                        return_value=ParallelClient(
                            key, base_url=str(api.make_url("/"))
                        ),
                    ),
                ):
                    server = NativeToolServer()
                try:
                    async with server.get_tool_session("browser") as browser:
                        context = SimpleNamespace(messages=[])

                        async def call(action, **args):
                            message = SimpleNamespace(
                                recipient=f"browser.{action}",
                                content=[SimpleNamespace(text=orjson.dumps(args))],
                            )
                            context.messages.append(message)
                            (result,) = await browser.get_result(context)
                            return result.content[0].text

                        search_text = await call("search", query=query)
                        self.assertIn("[1] Guide", search_text)
                        self.assertIn(url, search_text)
                        self.assertIn("A snippet.", search_text)
                        self.assertIn("A match.", await call("open", cursor=1))
                        self.assertIn(
                            "A match.", await call("find", cursor=1, pattern="match")
                        )
                finally:
                    await server.aclose()
            self.assertEqual(requests, ["/v1/search", "/v1/extract"])

        asyncio.run(case())

    def test_parallel_http_errors_omit_response_body(self):
        async def case():
            async def search(request):
                return web.Response(status=401, text="private upstream details")

            async def extract(request):
                return web.Response(status=429, text="private upstream details")

            app = web.Application()
            app.router.add_post("/v1/search", search)
            app.router.add_post("/v1/extract", extract)
            async with TestServer(app) as api:
                client = ParallelClient("test-key", base_url=str(api.make_url("/")))
                try:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        r"^Parallel API returned HTTP 401\. Check PARALLEL_API_KEY "
                        r"on the SGLang server\.$",
                    ):
                        await client.search("example domain guide")
                    with self.assertRaisesRegex(
                        RuntimeError, "^Parallel API returned HTTP 429$"
                    ):
                        await client.contents(["https://example.com/guide"])
                finally:
                    await client.close()

        asyncio.run(case())


if __name__ == "__main__":
    unittest.main()
