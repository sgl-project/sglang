# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from types import SimpleNamespace

import orjson
from aiohttp import web
from openai_harmony import Message, Role
from sglang.srt.entrypoints.openai.tool_server import NativeToolServer
from sglang.srt.entrypoints.search.backend import (
    create_web_search_backend,
    native_web_search_enabled,
)
from sglang.srt.entrypoints.search.base import SearchClient, SearchClientError
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalClientError,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import (
    EXA_INTEGRATION_HEADER,
    EXA_INTEGRATION_NAME,
    ExaClient,
    ExaClientError,
    ExaSearchConfig,
)
from sglang.srt.entrypoints.tool import HarmonyBrowserTool
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


async def _start_mock_server(routes: dict[str, object]):
    app = web.Application()
    for path, handler in routes.items():
        app.router.add_post(path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


class TestWebSearchProviderSelection(unittest.TestCase):
    def test_default_selection_uses_epochal_with_keyless_fallback(self):
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            self.assertTrue(native_web_search_enabled())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, SearchClient)
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        # Unset provider stays on keyless Epochal even if EXA_API_KEY is present.
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            self.assertTrue(native_web_search_enabled())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override(None),
        ):
            self.assertTrue(native_web_search_enabled())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "ep-key")
            self.assertFalse(backend.is_keyless)

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertFalse(backend.is_keyless)

    def test_explicit_provider_selection_disable_and_validation(self):
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("exa"),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, SearchClient)
            self.assertIsInstance(backend, ExaClient)

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("epochal"),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        for disabled in ("none", "off", "disabled", "NONE"):
            with (
                envs.SGLANG_WEB_SEARCH_PROVIDER.override(disabled),
                envs.EPOCHAL_API_KEY.override("ep-key"),
                envs.EXA_API_KEY.override("exa-key"),
            ):
                self.assertFalse(native_web_search_enabled())
                self.assertIsNone(create_web_search_backend())

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("exa"),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override(None),
        ):
            with self.assertRaisesRegex(ValueError, "EXA_API_KEY is required"):
                create_web_search_backend()

        with envs.SGLANG_WEB_SEARCH_PROVIDER.override("unknown"):
            with self.assertRaisesRegex(ValueError, "SGLANG_WEB_SEARCH_PROVIDER"):
                create_web_search_backend()

    def test_search_num_results_bounds(self):
        with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(15):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 15)
            self.assertEqual(envs.SGLANG_EXA_NUM_RESULTS.get(), 15)
        with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(99):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)
        with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(0):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)


class TestSearchClientsAndBrowserTool(unittest.IsolatedAsyncioTestCase):
    async def test_search_fetch_and_harmony_browser_flow(self):
        seen_requests: list[tuple[str, dict, str]] = []
        target_url = "https://example.com/article"

        async def handle_search(request: web.Request):
            body = await request.json()
            seen_requests.append(
                (request.path, body, request.headers.get("x-api-key", ""))
            )
            return web.json_response(
                {
                    "request_id": "req_123",
                    "results": [
                        {
                            "title": "SGLang Release Notes",
                            "url": target_url,
                            "snippet": "SGLang adds built-in web search.",
                            "published_at": "2026-12-01T00:00:00Z",
                        }
                    ],
                }
            )

        async def handle_fetch(request: web.Request):
            body = await request.json()
            seen_requests.append(
                (request.path, body, request.headers.get("x-api-key", ""))
            )
            if body["url"].endswith("missing"):
                return web.json_response(
                    {
                        "request_id": "req_fetch_404",
                        "status": "error",
                        "page_error": {
                            "http_status_code": 404,
                            "message": "Not Found",
                        },
                        "url": body["url"],
                        "final_url": body["url"],
                        "title": "",
                        "content": "",
                    }
                )
            return web.json_response(
                {
                    "request_id": "req_fetch_ok",
                    "status": "success",
                    "url": body["url"],
                    "final_url": body["url"] + "/canonical",
                    "title": "SGLang Release Notes",
                    "content": "Line one\nBuilt-in browser backend works\nLine three",
                }
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        try:
            client = EpochalClient(
                "test-key",
                config=EpochalSearchConfig(num_results=5),
                base_url=base_url,
            )
            try:
                # Filter passthrough with country location.
                res = await client.search(
                    "sglang",
                    domains=["docs.sglang.io", "bad.example"],
                    exclude_domains=["bad.example"],
                    location={"country": "us", "city": "San Francisco"},
                )
                self.assertEqual(res["requestId"], "req_123")
                self.assertEqual(seen_requests[0][0], "/v1/search")
                self.assertEqual(seen_requests[0][2], "test-key")
                self.assertEqual(
                    seen_requests[0][1],
                    {
                        "query": "sglang",
                        "num_results": 5,
                        "domains": ["docs.sglang.io"],
                        "exclude_domains": ["bad.example"],
                        "location": "US",
                    },
                )

                # Lat/long location passthrough.
                await client.search(
                    "sglang",
                    location={"latitude": 37.77, "longitude": -122.42, "country": "us"},
                )
                self.assertEqual(
                    seen_requests[1][1]["location"],
                    {"latitude": 37.77, "longitude": -122.42, "country": "US"},
                )

                # Exhausted allowlist must return empty without an unfiltered call.
                before_count = len(seen_requests)
                empty_res = await client.search(
                    "sglang",
                    domains=["sub.blocked.example"],
                    exclude_domains=["blocked.example"],
                )
                self.assertEqual(empty_res["results"], [])
                self.assertEqual(len(seen_requests), before_count)

                # Drive HarmonyBrowserTool through search -> open -> find -> 404.
                browser = HarmonyBrowserTool(client=client)
                ctx = SimpleNamespace(messages=[])

                async def invoke(recipient: str, args: dict) -> str:
                    msg = Message.from_role_and_content(
                        Role.ASSISTANT, orjson.dumps(args).decode()
                    ).with_recipient(recipient)
                    ctx.messages = [msg]
                    (reply,) = await browser.get_result(ctx)
                    return reply.content[0].text

                search_out = await invoke("browser.search", {"query": "sglang"})
                self.assertIn("SGLang Release Notes", search_out)
                self.assertIn(target_url, search_out)

                open_out = await invoke("browser.open", {"cursor": 1})
                self.assertIn("Opened page: SGLang Release Notes", open_out)
                self.assertIn("Built-in browser backend works", open_out)

                find_out = await invoke(
                    "browser.find", {"cursor": 1, "pattern": "browser backend"}
                )
                self.assertIn("Built-in browser backend works", find_out)

                err_out = await invoke(
                    "browser.open", {"url": "https://example.com/missing"}
                )
                self.assertIn("HTTP 404", err_out)
                self.assertIn("Not Found", err_out)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_epochal_keyless_and_http_errors(self):
        seen_keys: list[str] = []

        async def handle_search(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            if len(seen_keys) == 1:
                return web.json_response(
                    {
                        "request_id": "req_keyless",
                        "results": [
                            {
                                "title": "Result",
                                "url": "https://docs.sglang.io",
                                "snippet": "Keyless search works.",
                            }
                        ],
                    }
                )
            return web.json_response(
                {"error": {"type": "invalid_api_key", "message": "bad key"}},
                status=401,
            )

        async def handle_fetch(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_exceeded",
                        "message": "Rate limit reached. Retry in 1 second.",
                    }
                },
                status=429,
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        try:
            client = EpochalClient(base_url=base_url)
            self.assertTrue(client.is_keyless)
            self.assertEqual(client.api_key, "keyless")
            try:
                res = await client.search("sglang")
                self.assertEqual(res["requestId"], "req_keyless")

                with self.assertRaises(EpochalClientError) as ctx_429:
                    await client.fetch("https://docs.sglang.io")
                self.assertIsInstance(ctx_429.exception, SearchClientError)
                self.assertEqual(ctx_429.exception.status_code, 429)
                self.assertIn("Rate limit reached", str(ctx_429.exception))

                with self.assertRaises(EpochalClientError) as ctx_401:
                    await client.search("sglang")
                self.assertEqual(ctx_401.exception.status_code, 401)
                self.assertIn("bad key", str(ctx_401.exception))
                self.assertEqual(seen_keys, ["keyless", "keyless", "keyless"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_exa_client_search_contents_and_error_handling(self):
        seen: list[tuple[str, dict, dict[str, str]]] = []

        async def handle_search(request: web.Request):
            body = await request.json()
            seen.append((request.path, body, dict(request.headers)))
            return web.json_response(
                {
                    "requestId": "exa_req_1",
                    "results": [
                        {
                            "title": "SGLang Docs",
                            "url": "https://docs.sglang.io",
                            "highlights": ["Fast serving."],
                        }
                    ],
                }
            )

        async def handle_contents(request: web.Request):
            body = await request.json()
            seen.append((request.path, body, dict(request.headers)))
            if body["urls"] == ["https://err.example"]:
                return web.Response(text="x" * 1000, status=502)
            return web.json_response(
                {
                    "results": [
                        {
                            "url": body["urls"][0],
                            "title": "SGLang Docs",
                            "text": "Full contents.",
                        }
                    ]
                }
            )

        runner, base_url = await _start_mock_server(
            {"/search": handle_search, "/contents": handle_contents}
        )
        try:
            client = ExaClient(
                "exa-secret",
                config=ExaSearchConfig(
                    num_results=7, search_type="fast", include_highlights=True
                ),
                base_url=base_url,
            )
            try:
                res = await client.search(
                    "sglang",
                    domains=["docs.sglang.io"],
                    exclude_domains=["spam.example"],
                )
                self.assertEqual(res["requestId"], "exa_req_1")
                self.assertEqual(seen[0][0], "/search")
                self.assertEqual(
                    seen[0][1],
                    {
                        "query": "sglang",
                        "numResults": 7,
                        "type": "fast",
                        "includeDomains": ["docs.sglang.io"],
                        "excludeDomains": ["spam.example"],
                        "contents": {"highlights": True},
                    },
                )
                self.assertEqual(seen[0][2]["x-api-key"], "exa-secret")
                self.assertEqual(
                    seen[0][2][EXA_INTEGRATION_HEADER], EXA_INTEGRATION_NAME
                )

                pages = await client.contents(["https://docs.sglang.io"])
                self.assertEqual(pages["results"][0]["text"], "Full contents.")

                with self.assertRaises(ExaClientError) as err_ctx:
                    await client.contents(["https://err.example"])
                self.assertIsInstance(err_ctx.exception, SearchClientError)
                self.assertEqual(err_ctx.exception.status_code, 502)
                self.assertLess(len(str(err_ctx.exception)), 600)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_native_tool_server_lifecycle(self):
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            backend = server.get_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertTrue(backend.is_keyless)
            await server.aclose()

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("none"),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            server = NativeToolServer()
            self.assertFalse(server.has_tool("browser"))
            self.assertIsNone(server.get_web_search_backend())
            await server.aclose()

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            backend = server.get_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertFalse(backend.is_keyless)
            await server.aclose()


if __name__ == "__main__":
    sys.exit(unittest.main())
