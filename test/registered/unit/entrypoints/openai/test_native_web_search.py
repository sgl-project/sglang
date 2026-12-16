# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace

import meteorjson
import pytest
from aiohttp import web
from openai_harmony import Message, Role

from sglang.srt.entrypoints.openai.tool_server import NativeToolServer
from sglang.srt.entrypoints.search.backend import (
    create_web_search_backend,
    native_web_search_enabled,
)
from sglang.srt.entrypoints.search.base import SearchClientError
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
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    host, port = runner.addresses[0][:2]
    return runner, f"http://{host}:{port}"


async def _browser_call(browser, context, recipient: str, args: dict) -> str:
    context.messages = [
        Message.from_role_and_content(
            Role.ASSISTANT, meteorjson.dumps(args).decode()
        ).with_recipient(recipient)
    ]
    (reply,) = await browser.get_result(context)
    return reply.content[0].text


def _search_env(*, provider=None, epochal_key=None, exa_key=None) -> ExitStack:
    """Pin every web search knob, so a developer's own env cannot leak in."""
    stack = ExitStack()
    stack.enter_context(envs.SGLANG_WEB_SEARCH_PROVIDER.override(provider))
    stack.enter_context(envs.EPOCHAL_API_KEY.override(epochal_key))
    stack.enter_context(envs.EXA_API_KEY.override(exa_key))
    return stack


class TestWebSearchProviderSelection(unittest.TestCase):
    def test_disabled_until_a_provider_or_vendor_key_is_set(self):
        """Native web search is opt-in: an upgraded server with no search
        configuration must never reach an external search API."""
        for provider in (None, "", "none", "off", "DISABLED"):
            with self.subTest(provider=provider), _search_env(provider=provider):
                self.assertFalse(native_web_search_enabled())
                self.assertIsNone(create_web_search_backend())

    def test_vendor_key_selects_its_own_provider(self):
        """An existing EXA_API_KEY deployment keeps using Exa on upgrade."""
        with _search_env(exa_key="exa-key"):
            self.assertTrue(native_web_search_enabled())
            self.assertIsInstance(create_web_search_backend(), ExaClient)

        with _search_env(exa_key="exa-key", epochal_key="ep-key"):
            self.assertIsInstance(create_web_search_backend(), ExaClient)

        with _search_env(epochal_key="ep-key"):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertFalse(backend.is_keyless)

    def test_explicit_provider_wins_and_a_typo_is_rejected(self):
        with _search_env(provider="epochal", exa_key="exa-key"):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            # The keyless free tier still works without EPOCHAL_API_KEY.
            self.assertTrue(backend.is_keyless)
            self.assertEqual(backend.api_key, "keyless")

        with _search_env(provider="exa"):
            with self.assertRaisesRegex(ValueError, "EXA_API_KEY is required"):
                create_web_search_backend()

        with _search_env(provider="epochol"):
            with self.assertRaisesRegex(ValueError, "SGLANG_WEB_SEARCH_PROVIDER"):
                native_web_search_enabled()

    def test_num_results_is_shared_by_both_providers(self):
        self.enterContext(envs.SGLANG_EXA_NUM_RESULTS.override(""))
        with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(15):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 15)
            self.assertEqual(envs.SGLANG_EXA_NUM_RESULTS.get(), 15)
        for out_of_range in (0, 99):
            with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(out_of_range):
                self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)


class TestEpochalClientAndBrowserTool(unittest.IsolatedAsyncioTestCase):
    BOOM_URL = "https://example.com/boom?signature=secret-token"
    CREDENTIALED_URL = "https://demo:dummy-token@example.org/boom"
    MALFORMED_URL = "https://[bad/boom"
    MISSING_URL = "https://example.com/missing"
    TARGET_URL = "https://example.com/article"

    async def _epochal_client(self, requests: list[tuple[str, dict]]):
        async def handle_search(request: web.Request):
            requests.append((request.path, await request.json()))
            return web.json_response(
                {
                    "request_id": "req_123",
                    "results": [
                        {
                            "title": "SGLang Release Notes",
                            "url": self.TARGET_URL,
                            "snippet": "SGLang adds built-in web search.",
                        }
                    ],
                }
            )

        async def handle_fetch(request: web.Request):
            body = await request.json()
            requests.append((request.path, body))
            if "/boom" in body["url"]:
                return web.json_response(
                    {"error": {"message": "upstream exploded"}}, status=500
                )
            if body["url"] == self.MISSING_URL:
                return web.json_response(
                    {
                        "status": "error",
                        "page_error": {"http_status_code": 404, "message": "Not Found"},
                        "url": body["url"],
                    }
                )
            return web.json_response(
                {
                    "status": "success",
                    "url": body["url"],
                    "final_url": body["url"],
                    "title": "SGLang Release Notes",
                    "content": "Line one\nBuilt-in browser backend works\nLine three",
                }
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        client = EpochalClient(
            "test-key", config=EpochalSearchConfig(num_results=5), base_url=base_url
        )
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(client.close)
        return client

    async def test_search_payload_carries_sanitized_filters(self):
        """A domain excluded from the allowlist is subtracted from it, and a
        non-finite coordinate falls back to the country instead of raising."""
        requests: list[tuple[str, dict]] = []
        client = await self._epochal_client(requests)

        await client.search(
            "sglang",
            domains=["docs.sglang.io", "bad.example"],
            exclude_domains=["bad.example"],
            location={"country": "us", "latitude": "nope", "longitude": float("inf")},
        )
        self.assertEqual(
            requests[0][1],
            {
                "query": "sglang",
                "num_results": 5,
                "domains": ["docs.sglang.io"],
                "location": "US",
            },
        )

        await client.search(
            "sglang",
            location={"latitude": 37.77, "longitude": -122.42, "country": "us"},
        )
        self.assertEqual(
            requests[1][1]["location"],
            {"latitude": 37.77, "longitude": -122.42, "country": "US"},
        )

        # An allowlist left empty by the exclusions must not run unfiltered.
        empty = await client.search(
            "sglang",
            domains=["sub.blocked.example"],
            exclude_domains=["blocked.example"],
        )
        self.assertEqual(empty["results"], [])

        # A blank allowlist is still an allowlist, not "search everything".
        blank = await client.search("sglang", domains=["   "])
        self.assertEqual(blank["results"], [])
        self.assertEqual(len(requests), 2)

    async def test_browser_tool_flow_and_unsearchable_fetch_error(self):
        """A failed fetch is reported, never stored as page text that a later
        browser.find could match."""
        requests: list[tuple[str, dict]] = []
        client = await self._epochal_client(requests)
        browser = HarmonyBrowserTool(client=client)
        context = SimpleNamespace(messages=[], tool_state={})

        async def invoke(recipient: str, args: dict) -> str:
            return await _browser_call(browser, context, recipient, args)

        search_out = await invoke("browser.search", {"query": "sglang"})
        self.assertIn("SGLang Release Notes", search_out)
        self.assertIn(self.TARGET_URL, search_out)

        open_out = await invoke("browser.open", {"cursor": 1})
        self.assertIn("Opened page: SGLang Release Notes", open_out)
        self.assertIn("Built-in browser backend works", open_out)

        find_out = await invoke(
            "browser.find", {"cursor": 1, "pattern": "browser backend"}
        )
        self.assertIn("Built-in browser backend works", find_out)

        error_out = await invoke("browser.open", {"url": self.MISSING_URL})
        self.assertIn("HTTP 404", error_out)
        self.assertIn("Not Found", error_out)

        missed = await invoke(
            "browser.find", {"url": self.MISSING_URL, "pattern": "Not Found"}
        )
        self.assertNotIn("Matches for", missed)
        self.assertIn("HTTP 404", missed)

    def test_a_bad_coordinate_falls_back_to_the_country(self):
        """A coordinate that cannot become a finite float must not raise or
        reach the API: 10**400 overflows, and NaN/inf break JSON encoding."""
        client = EpochalClient("test-key")
        for bad in ("nope", float("inf"), float("nan"), 10**400):
            with self.subTest(latitude=bad):
                payload = client._search_payload(
                    "sglang",
                    location={"country": "us", "latitude": bad, "longitude": 1.0},
                )
                self.assertEqual(payload["location"], "US")

    async def test_a_blank_exception_is_still_reported_as_a_failure(self):
        """str(asyncio.TimeoutError()) is "", which must not read as a page
        that was fetched successfully."""
        client = EpochalClient("test-key")

        async def timeout(url, **kwargs):
            raise asyncio.TimeoutError()

        client.fetch = timeout
        pages = await client.contents([self.TARGET_URL])
        self.assertEqual(pages["results"][0]["error"], "TimeoutError")

        browser = HarmonyBrowserTool(client=client)
        context = SimpleNamespace(messages=[], tool_state={})
        out = await _browser_call(
            browser, context, "browser.open", {"url": self.TARGET_URL}
        )
        self.assertIn("Unable to open", out)
        self.assertNotIn("Opened page", out)

    async def test_batch_fetch_reports_failures_per_url(self):
        """A URL whose request fails must not drop the pages fetched beside it,
        not even an unparsable one, and the log keeps only its origin."""
        requests: list[tuple[str, dict]] = []
        client = await self._epochal_client(requests)

        with self.assertLogs(
            "sglang.srt.entrypoints.search.epochal_client", "WARNING"
        ) as logs:
            pages = await client.contents(
                [
                    self.BOOM_URL,
                    self.CREDENTIALED_URL,
                    self.MALFORMED_URL,
                    self.MISSING_URL,
                    self.TARGET_URL,
                ]
            )
        logged = "\n".join(logs.output)
        self.assertIn("https://example.com", logged)
        self.assertIn("https://example.org", logged)
        self.assertIn("<invalid-url>", logged)
        for secret in ("secret-token", "dummy-token", "demo:", "/boom"):
            self.assertNotIn(secret, logged)

        errors = [page["error"] for page in pages["results"]]
        self.assertEqual(len(errors), 5)
        self.assertTrue(all("500" in error for error in errors[:3]), errors)
        self.assertIn("404", errors[3])
        self.assertEqual(pages["results"][3]["text"], "")
        self.assertIsNone(errors[4])
        self.assertIn("Built-in browser backend works", pages["results"][4]["text"])

    async def test_keyless_requests_and_http_error_mapping(self):
        seen_keys: list[str] = []

        async def handle_search(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response(
                {"error": {"type": "invalid_api_key", "message": "bad key"}}, status=401
            )

        async def handle_fetch(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response(
                {"error": {"message": "Rate limit reached. Retry in 1 second."}},
                status=429,
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        client = EpochalClient(base_url=base_url)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(client.close)

        self.assertTrue(client.is_keyless)
        with self.assertRaises(EpochalClientError) as unauthorized:
            await client.search("sglang")
        self.assertEqual(unauthorized.exception.status_code, 401)
        self.assertIn("bad key", str(unauthorized.exception))

        with self.assertRaises(EpochalClientError) as rate_limited:
            await client.fetch("https://docs.sglang.io")
        self.assertIsInstance(rate_limited.exception, SearchClientError)
        self.assertEqual(rate_limited.exception.status_code, 429)
        self.assertIn("Rate limit reached", str(rate_limited.exception))
        self.assertEqual(seen_keys, ["keyless", "keyless"])


class TestExaClient(unittest.IsolatedAsyncioTestCase):
    async def test_search_never_sends_both_domain_lists(self):
        """Exa rejects a payload carrying includeDomains and excludeDomains."""
        seen: list[tuple[dict, dict]] = []

        async def handle_search(request: web.Request):
            seen.append((await request.json(), dict(request.headers)))
            return web.json_response({"results": []})

        async def handle_contents(request: web.Request):
            return web.Response(text="x" * 1000, status=502)

        runner, base_url = await _start_mock_server(
            {"/search": handle_search, "/contents": handle_contents}
        )
        client = ExaClient(
            "exa-secret",
            config=ExaSearchConfig(
                num_results=7, search_type="fast", include_highlights=True
            ),
            base_url=base_url,
        )
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(client.close)

        await client.search(
            "sglang",
            domains=["docs.sglang.io", "spam.example"],
            exclude_domains=["spam.example"],
        )
        self.assertEqual(
            seen[0][0],
            {
                "query": "sglang",
                "numResults": 7,
                "type": "fast",
                "includeDomains": ["docs.sglang.io"],
                "contents": {"highlights": True},
            },
        )
        self.assertEqual(seen[0][1]["x-api-key"], "exa-secret")
        self.assertEqual(seen[0][1][EXA_INTEGRATION_HEADER], EXA_INTEGRATION_NAME)

        await client.search("sglang", exclude_domains=["spam.example"])
        self.assertEqual(seen[1][0]["excludeDomains"], ["spam.example"])
        self.assertNotIn("includeDomains", seen[1][0])

        # An allowlist left empty by the exclusions must not run unfiltered.
        empty = await client.search(
            "sglang", domains=["sub.spam.example"], exclude_domains=["spam.example"]
        )
        self.assertEqual(empty["results"], [])
        self.assertEqual(len(seen), 2)

        with self.assertRaises(ExaClientError) as failed:
            await client.contents(["https://err.example"])
        self.assertEqual(failed.exception.status_code, 502)
        self.assertLess(len(str(failed.exception)), 600)


class TestNativeToolServer(unittest.IsolatedAsyncioTestCase):
    async def test_browser_session_is_opened_only_when_search_is_configured(self):
        async def handle_search(request: web.Request):
            return web.json_response({"request_id": "req_1", "results": []})

        runner, base_url = await _start_mock_server({"/v1/search": handle_search})
        self.addAsyncCleanup(runner.cleanup)

        with _search_env(epochal_key="ep-key"):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            self.assertIsNotNone(server.get_tool_description("browser"))
            async with server.get_tool_session("browser") as tool:
                self.assertTrue(tool.enabled)
                self.assertIsInstance(tool.client, EpochalClient)
                # Keep the request local, then hold the pooled HTTP session the
                # call opened: close() drops the client's reference to it.
                tool.client.base_url = base_url
                await tool.client.search("sglang")
                http_session = tool.client._session
                self.assertFalse(http_session.closed)
            await server.aclose()
            self.assertTrue(http_session.closed)

        with _search_env():
            server = NativeToolServer()
            self.assertFalse(server.has_tool("browser"))
            await server.aclose()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
