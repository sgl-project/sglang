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
from sglang.srt.entrypoints.search.base import (
    SearchClientError,
    resolve_domain_filters,
)
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import (
    EXA_INTEGRATION_HEADER,
    EXA_INTEGRATION_NAME,
    ExaClient,
)
from sglang.srt.entrypoints.search.keenable_client import (
    KEENABLE_TITLE_HEADER,
    KEENABLE_TITLE_VALUE,
    KeenableClient,
    KeenableSearchConfig,
)
from sglang.srt.entrypoints.tool import HarmonyBrowserTool
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TARGET_URL = "https://example.com/article"
MISSING_URL = "https://example.com/missing"
# Failing fetches: a signed query, embedded credentials, and an unparsable host.
BOOM_URLS = (
    "https://example.com/boom?signature=secret-token",
    "https://demo:dummy-token@example.org/boom",
    "https://[bad/boom",
)


def _search_env(
    *, provider=None, epochal_key=None, exa_key=None, keenable_key=None
) -> ExitStack:
    """Pin every web search knob, so a developer's own env cannot leak in."""
    stack = ExitStack()
    stack.enter_context(envs.SGLANG_WEB_SEARCH_PROVIDER.override(provider))
    stack.enter_context(envs.EPOCHAL_API_KEY.override(epochal_key))
    stack.enter_context(envs.EXA_API_KEY.override(exa_key))
    stack.enter_context(envs.KEENABLE_API_KEY.override(keenable_key))
    return stack


async def _start_mock_server(routes: dict[str, object]):
    app = web.Application()
    for path, handler in routes.items():
        app.router.add_post(path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    host, port = runner.addresses[0][:2]
    return runner, f"http://{host}:{port}"


class TestProviderSelection(unittest.TestCase):
    def test_a_provider_is_used_only_when_one_is_configured(self):
        """Web search is opt-in, so a server that configures none must never
        reach an external API, and one carrying EXA_API_KEY stays on Exa."""
        for env, expected in (
            ({}, None),
            ({"provider": "none"}, None),
            ({"provider": "DISABLED", "exa_key": "k"}, None),
            ({"provider": "off", "keenable_key": "k"}, None),
            ({"exa_key": "k"}, ExaClient),
            ({"epochal_key": "k"}, EpochalClient),
            ({"keenable_key": "k"}, KeenableClient),
            ({"exa_key": "k", "epochal_key": "k"}, ExaClient),
            ({"exa_key": "k", "keenable_key": "k"}, ExaClient),
            ({"provider": "epochal", "exa_key": "k"}, EpochalClient),
            ({"provider": "keenable", "exa_key": "k"}, KeenableClient),
            ({"provider": "KEENABLE"}, KeenableClient),
        ):
            with self.subTest(**env), _search_env(**env):
                self.assertIs(native_web_search_enabled(), expected is not None)
                backend = create_web_search_backend()
                if expected is None:
                    self.assertIsNone(backend)
                else:
                    self.assertIsInstance(backend, expected)

    def test_a_provider_that_cannot_run_is_rejected(self):
        with _search_env(provider="epochol"):
            with self.assertRaisesRegex(ValueError, "SGLANG_WEB_SEARCH_PROVIDER"):
                native_web_search_enabled()
        with _search_env(provider="exa"):
            with self.assertRaisesRegex(ValueError, "EXA_API_KEY is required"):
                create_web_search_backend()

    def test_the_result_count_is_shared_and_epochal_runs_keyless(self):
        self.enterContext(envs.SGLANG_EXA_NUM_RESULTS.override(""))
        with _search_env(provider="epochal"):
            with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(15):
                backend = create_web_search_backend()
                self.assertTrue(backend.is_keyless)
                self.assertEqual(backend.config.num_results, 15)
                self.assertEqual(envs.SGLANG_EXA_NUM_RESULTS.get(), 15)
        with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(99):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)
            self.assertEqual(KeenableSearchConfig.from_env().num_results, 10)
        with _search_env(provider="keenable"):
            with envs.SGLANG_WEB_SEARCH_NUM_RESULTS.override(25):
                backend = create_web_search_backend()
                self.assertIsInstance(backend, KeenableClient)
                self.assertTrue(backend.is_keyless)
                self.assertEqual(backend.config.num_results, 25)


class TestSearchPayloads(unittest.TestCase):
    def test_an_exhausted_allowlist_resolves_to_nothing(self):
        """None tells a backend to return no results; running the query without
        the allowlist would search the domains the client ruled out."""
        docs, spam = ["docs.sglang.io"], ["spam.example"]
        for domains, excluded, expected in (
            (docs + spam, spam, (docs, [])),
            (None, spam, ([], spam)),
            (
                ["example.com"],
                ["sub.example.com", *spam],
                (["example.com"], ["sub.example.com"]),
            ),
            (["sub.spam.example"], spam, None),
            (["   "], None, None),
        ):
            with self.subTest(domains=domains, excluded=excluded):
                self.assertEqual(resolve_domain_filters(domains, excluded), expected)

    def test_epochal_sends_both_resolved_filters(self):
        epochal = EpochalClient("k")._search_payload(
            "sglang",
            domains=["example.com"],
            exclude_domains=["sub.example.com", "unrelated.example"],
        )
        self.assertEqual(epochal["domains"], ["example.com"])
        self.assertEqual(epochal["exclude_domains"], ["sub.example.com"])

    def test_a_coordinate_that_is_not_a_finite_number_falls_back_to_the_country(self):
        """Non-numeric, boolean, non-finite and out-of-range coordinates drop out
        to a country-only location rather than failing or sending bad geography."""
        client = EpochalClient("k")
        for latitude, longitude in (
            ("nope", 1.0),
            (True, 1.0),
            (float("inf"), 1.0),
            (float("nan"), 1.0),
            (10**400, 1.0),
            (91.0, 1.0),
            (1.0, -181.0),
        ):
            with self.subTest(latitude=latitude, longitude=longitude):
                payload = client._search_payload(
                    "sglang",
                    location={
                        "country": "us",
                        "latitude": latitude,
                        "longitude": longitude,
                    },
                )
                self.assertEqual(payload["location"], "US")
        placed = client._search_payload(
            "sglang",
            location={"country": "us", "latitude": 37.77, "longitude": -122.42},
        )
        self.assertEqual(
            placed["location"],
            {"latitude": 37.77, "longitude": -122.42, "country": "US"},
        )


class TestEpochalOverHttp(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.api_keys: list[str] = []

        async def handle_search(request: web.Request):
            self.api_keys.append(request.headers.get("x-api-key", ""))
            hit = {"title": "Release Notes", "url": TARGET_URL, "snippet": "built in"}
            return web.json_response({"request_id": "req_123", "results": [hit]})

        async def handle_fetch(request: web.Request):
            url = (await request.json())["url"]
            if "/boom" in url:
                return web.json_response({"error": {"message": "boom"}}, status=500)
            if url == MISSING_URL:
                failure = {"http_status_code": 404, "message": "Not Found"}
                return web.json_response({"status": "error", "page_error": failure})
            return web.json_response(
                {
                    "status": "success",
                    "url": url,
                    "title": "Release Notes",
                    "content": "Line one\nBuilt-in browser backend works\nLine three",
                }
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        self.client = EpochalClient("test-key", base_url=base_url)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(self.client.close)

    async def _browse(self, browser, context, recipient: str, args: dict) -> str:
        context.messages = [
            Message.from_role_and_content(
                Role.ASSISTANT, meteorjson.dumps(args).decode()
            ).with_recipient(recipient)
        ]
        (reply,) = await browser.get_result(context)
        return reply.content[0].text

    async def test_a_failed_fetch_is_reported_and_never_becomes_page_text(self):
        """browser.find would match an error message stored as page content, so
        a failure has to stop at browser.open with the text left empty."""
        browser = HarmonyBrowserTool(client=self.client)
        context = SimpleNamespace(messages=[], tool_state={})

        found = await self._browse(browser, context, "browser.search", {"query": "x"})
        self.assertIn("Release Notes", found)
        self.assertIn(TARGET_URL, found)

        opened = await self._browse(browser, context, "browser.open", {"cursor": 1})
        self.assertIn("Opened page: Release Notes", opened)
        self.assertIn("Built-in browser backend works", opened)
        matched = await self._browse(
            browser, context, "browser.find", {"cursor": 1, "pattern": "backend"}
        )
        self.assertIn("Built-in browser backend works", matched)

        missing = await self._browse(
            browser, context, "browser.find", {"url": MISSING_URL, "pattern": "Not"}
        )
        self.assertIn("HTTP 404", missing)
        self.assertNotIn("Matches for", missing)

    async def test_one_broken_url_does_not_drop_the_pages_beside_it(self):
        """A batch keeps every sibling page, even next to a URL urlsplit cannot
        parse, and the log keeps the origin without the credentials or query."""
        with self.assertLogs(
            "sglang.srt.entrypoints.search.epochal_client", "WARNING"
        ) as logs:
            pages = await self.client.contents([*BOOM_URLS, MISSING_URL, TARGET_URL])
        logged = "\n".join(logs.output)
        self.assertIn("https://example.com", logged)
        self.assertIn("https://example.org", logged)
        self.assertIn("<invalid-url>", logged)
        for secret in ("secret-token", "dummy-token", "demo:", "/boom"):
            self.assertNotIn(secret, logged)

        errors = [page["error"] for page in pages["results"]]
        self.assertTrue(all("500" in error for error in errors[:3]), errors)
        self.assertIn("404", errors[3])
        self.assertEqual(pages["results"][3]["text"], "")
        self.assertIsNone(errors[4])
        self.assertIn("Built-in browser backend works", pages["results"][4]["text"])

    async def test_an_exhausted_allowlist_stops_before_the_request(self):
        empty = await self.client.search("sglang", domains=["   "])
        self.assertEqual(empty["results"], [])
        self.assertEqual(self.api_keys, [])

    async def test_a_blank_exception_is_still_reported_as_a_failure(self):
        """str(asyncio.TimeoutError()) is "", which a caller would read back as
        a page that was fetched successfully."""

        async def timeout(url):
            raise asyncio.TimeoutError()

        self.client.fetch = timeout
        pages = await self.client.contents([TARGET_URL])
        self.assertEqual(pages["results"][0]["error"], "TimeoutError")

    async def test_cancellation_propagates_out_of_contents(self):
        """CancelledError is a BaseException, not a per-URL fetch failure."""

        async def cancelled(url):
            raise asyncio.CancelledError()

        self.client.fetch = cancelled
        with self.assertRaises(asyncio.CancelledError):
            await self.client.contents([TARGET_URL])

    async def test_exa_post_filters_subdomain_exclusions_under_an_allowlist(self):
        """Exa rejects payloads carrying both includeDomains and excludeDomains,
        so narrower subdomain exclusions are filtered from the response."""
        seen_payloads: list[dict] = []

        async def handle_exa_search(request: web.Request):
            self.assertEqual(
                request.headers[EXA_INTEGRATION_HEADER], EXA_INTEGRATION_NAME
            )
            seen_payloads.append(await request.json())
            return web.json_response(
                {
                    "results": [
                        {"url": "https://example.com/keep", "title": "Keep"},
                        {"url": "https://sub.example.com/drop", "title": "Drop"},
                        {"url": "https://a.sub.example.com/drop2", "title": "Drop 2"},
                    ]
                }
            )

        runner, base_url = await _start_mock_server({"/search": handle_exa_search})
        client = ExaClient("exa-secret", base_url=base_url)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(client.close)

        data = await client.search(
            "sglang", domains=["example.com"], exclude_domains=["sub.example.com"]
        )
        self.assertEqual(seen_payloads[0]["includeDomains"], ["example.com"])
        self.assertNotIn("excludeDomains", seen_payloads[0])
        await client.search("sglang", exclude_domains=["spam.example"])
        self.assertEqual(seen_payloads[1]["excludeDomains"], ["spam.example"])
        self.assertNotIn("includeDomains", seen_payloads[1])
        self.assertEqual(
            await client.search("sglang", domains=["   "]), {"results": []}
        )
        self.assertEqual(len(seen_payloads), 2)
        self.assertEqual(
            [item["url"] for item in data["results"]], ["https://example.com/keep"]
        )

    async def test_an_http_error_carries_its_status_and_the_vendor_message(self):
        async def unauthorized(request: web.Request):
            self.api_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response({"error": {"message": "bad key"}}, status=401)

        async def rate_limited(request: web.Request):
            return web.Response(text="Rate limit reached. " + "x" * 2000, status=429)

        runner, base_url = await _start_mock_server(
            {"/v1/search": unauthorized, "/v1/fetch": rate_limited}
        )
        client = EpochalClient(base_url=base_url)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(client.close)

        with self.assertLogs(
            "sglang.srt.entrypoints.search.epochal_client", "WARNING"
        ) as logs:
            with self.assertRaises(SearchClientError) as refused:
                await client.search("sglang")
        self.assertEqual(refused.exception.status_code, 401)
        self.assertIn("bad key", str(refused.exception))
        self.assertEqual(self.api_keys, ["keyless"])
        self.assertIn("keyless access", "\n".join(logs.output))
        self.assertNotIn("rejected EPOCHAL_API_KEY", "\n".join(logs.output))

        with self.assertRaises(SearchClientError) as throttled:
            await client.fetch("https://docs.sglang.io")
        self.assertEqual(throttled.exception.status_code, 429)
        self.assertIn("Rate limit reached", str(throttled.exception))
        self.assertLess(len(str(throttled.exception)), 600)


class TestKeenableOverHttp(unittest.IsolatedAsyncioTestCase):
    async def _browse(self, browser, context, recipient: str, args: dict) -> str:
        context.messages = [
            Message.from_role_and_content(
                Role.ASSISTANT, meteorjson.dumps(args).decode()
            ).with_recipient(recipient)
        ]
        (reply,) = await browser.get_result(context)
        return reply.content[0].text

    async def test_keyed_and_keyless_endpoints_headers_and_browser_actions(self):
        """Keyed Keenable calls hit /v1/search and /v1/fetch with X-API-Key,
        while keyless calls use the /public endpoints with X-Keenable-Title;
        per-page fetch errors never leak into cached page_text for browser.find."""
        seen: list[tuple[str, dict[str, str], dict]] = []

        async def handle_search(request: web.Request):
            body = await request.json()
            seen.append((request.path, dict(request.headers), body))
            if body.get("site") == "docs.sglang.io":
                return web.json_response(
                    {
                        "request_id": "req_docs",
                        "results": [
                            {
                                "title": "Docs Guide",
                                "url": "https://docs.sglang.io/guide",
                                "snippet": "docs guide",
                            },
                            {
                                # Duplicate of example.com's hit without its metadata.
                                "title": "Release Notes Mirror",
                                "url": TARGET_URL,
                                "snippet": "mirror",
                            },
                        ],
                    }
                )
            return web.json_response(
                {
                    "results": [
                        {
                            "title": "Release Notes",
                            "url": TARGET_URL,
                            "snippet": "fast serving",
                            "published_at": "2026-01-01T00:00:00Z",
                        },
                        {
                            "title": "Other Host",
                            "url": "https://other.org/post",
                            "snippet": "ignored under multi-domain filter",
                        },
                    ]
                }
            )

        async def handle_fetch(request: web.Request):
            body = await request.json()
            seen.append((request.path, dict(request.headers), body))
            results = []
            for url in body["urls"]:
                if url == MISSING_URL:
                    results.append(
                        {
                            "url": url,
                            "status_code": 404,
                            "error": {
                                "code": "target_http_error",
                                "message": "Not Found",
                            },
                        }
                    )
                elif url == "https://example.com/blocked":
                    results.append({"url": url, "error": "Blocked by robots.txt"})
                else:
                    results.append(
                        {
                            "url": url,
                            "title": "Release Notes",
                            "content": "# Heading\nKeenable markdown body\nTail",
                            "truncated": False,
                            "total_chars": 36,
                        }
                    )
            return web.json_response({"results": results})

        runner, base_url = await _start_mock_server(
            {
                "/v1/search": handle_search,
                "/v1/fetch": handle_fetch,
                "/v1/search/public": handle_search,
                "/v1/fetch/public": handle_fetch,
            }
        )
        keyed = KeenableClient("kn-secret", base_url=base_url)
        keyless = KeenableClient(base_url=base_url)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(keyed.close)
        self.addAsyncCleanup(keyless.close)

        browser = HarmonyBrowserTool(client=keyed)
        context = SimpleNamespace(messages=[], tool_state={})

        found = await self._browse(browser, context, "browser.search", {"query": "sgl"})
        self.assertIn("Release Notes", found)
        self.assertIn(TARGET_URL, found)
        self.assertIn("fast serving", found)
        self.assertEqual(seen[-1][0], "/v1/search")
        self.assertEqual(seen[-1][1].get("X-API-Key"), "kn-secret")
        self.assertNotIn(KEENABLE_TITLE_HEADER, seen[-1][1])
        self.assertEqual(seen[-1][2], {"query": "sgl", "max_results": 10})

        opened = await self._browse(browser, context, "browser.open", {"cursor": 1})
        self.assertIn("Opened page: Release Notes", opened)
        self.assertIn("Keenable markdown body", opened)
        self.assertEqual(seen[-1][0], "/v1/fetch")
        self.assertEqual(seen[-1][1].get("X-API-Key"), "kn-secret")
        self.assertEqual(seen[-1][2], {"urls": [TARGET_URL]})

        matched = await self._browse(
            browser, context, "browser.find", {"cursor": 1, "pattern": "markdown"}
        )
        self.assertIn("Keenable markdown body", matched)

        missing = await self._browse(
            browser, context, "browser.find", {"url": MISSING_URL, "pattern": "Not"}
        )
        self.assertIn("HTTP 404: Not Found", missing)
        self.assertNotIn("Matches for", missing)

        batch = await keyless.contents(
            [TARGET_URL, MISSING_URL, "https://example.com/blocked"]
        )
        self.assertEqual(seen[-1][0], "/v1/fetch/public")
        self.assertEqual(seen[-1][1].get(KEENABLE_TITLE_HEADER), KEENABLE_TITLE_VALUE)
        self.assertNotIn("X-API-Key", seen[-1][1])
        self.assertIsNone(batch["results"][0]["error"])
        self.assertIn("Keenable markdown body", batch["results"][0]["text"])
        self.assertEqual(batch["results"][1]["error"], "HTTP 404: Not Found")
        self.assertIsNone(batch["results"][1]["status_code"])
        self.assertEqual(batch["results"][1]["text"], "")
        self.assertEqual(batch["results"][2]["error"], "Blocked by robots.txt")
        self.assertIsNone(batch["results"][2]["status_code"])

        before = len(seen)
        keyless_data = await keyless.search(
            "sgl",
            num_results=99,
            domains=["example.com", "docs.sglang.io"],
            exclude_domains=["sub.example.com"],
        )
        multi_seen = seen[before:]
        self.assertEqual(len(multi_seen), 2)
        for path, headers, payload in multi_seen:
            self.assertEqual(path, "/v1/search/public")
            self.assertEqual(headers.get(KEENABLE_TITLE_HEADER), KEENABLE_TITLE_VALUE)
            self.assertNotIn("X-API-Key", headers)
            self.assertEqual(payload["query"], "sgl")
            self.assertEqual(payload["max_results"], 50)
            self.assertEqual(payload["exclude_domains"], ["sub.example.com"])
        self.assertEqual(
            sorted(payload["site"] for _, _, payload in multi_seen),
            ["docs.sglang.io", "example.com"],
        )
        self.assertEqual(keyless_data["requestId"], "req_docs")
        self.assertEqual(
            [item["url"] for item in keyless_data["results"]],
            [TARGET_URL, "https://docs.sglang.io/guide"],
        )
        self.assertEqual(keyless_data["results"][0]["title"], "Release Notes")
        self.assertEqual(
            keyless_data["results"][0]["published_at"], "2026-01-01T00:00:00Z"
        )

        capped = await keyless.search(
            "sgl", num_results=1, domains=["example.com", "docs.sglang.io"]
        )
        self.assertEqual([item["url"] for item in capped["results"]], [TARGET_URL])

        await keyed.search(
            "sgl", domains=["example.com"], exclude_domains=["sub.example.com"]
        )
        self.assertEqual(
            seen[-1][2],
            {
                "query": "sgl",
                "max_results": 10,
                "site": "example.com",
                "exclude_domains": ["sub.example.com"],
            },
        )

        count_before = len(seen)
        self.assertEqual((await keyed.search("sgl", domains=["   "]))["results"], [])
        self.assertEqual((await keyed.contents([]))["results"], [])
        self.assertEqual(len(seen), count_before)

    async def test_http_errors_decode_errors_and_timeouts(self):
        """HTTP errors surface status and vendor message with operator warnings,
        malformed JSON raises SearchClientError, and slow calls time out."""

        async def unauthorized(request: web.Request):
            return web.json_response(
                {"error": "unauthorized", "message": "Invalid API key"}, status=401
            )

        async def rate_limited(request: web.Request):
            return web.json_response(
                {"error": "rate_limited", "message": "Hourly IP limit exceeded"},
                status=429,
            )

        async def invalid_json(request: web.Request):
            return web.Response(text="not-json", status=200)

        async def slow(request: web.Request):
            await asyncio.sleep(0.5)
            return web.json_response({"results": []})

        runner, base_url = await _start_mock_server(
            {
                "/v1/search": unauthorized,
                "/v1/search/public": rate_limited,
                "/v1/fetch": invalid_json,
                "/v1/fetch/public": slow,
            }
        )
        keyed = KeenableClient("bad-key", base_url=base_url)
        keyless = KeenableClient(base_url=base_url, timeout=0.05)
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(keyed.close)
        self.addAsyncCleanup(keyless.close)

        with self.assertLogs(
            "sglang.srt.entrypoints.search.keenable_client", "WARNING"
        ) as logs:
            with self.assertRaises(SearchClientError) as refused:
                await keyed.search("sglang")
        self.assertEqual(refused.exception.status_code, 401)
        self.assertIn("Invalid API key", str(refused.exception))
        self.assertIn("rejected KEENABLE_API_KEY", "\n".join(logs.output))

        with self.assertLogs(
            "sglang.srt.entrypoints.search.keenable_client", "WARNING"
        ) as logs:
            with self.assertRaises(SearchClientError) as throttled:
                await keyless.search("sglang")
        self.assertEqual(throttled.exception.status_code, 429)
        self.assertIn("Hourly IP limit exceeded", str(throttled.exception))
        self.assertIn("keyless rate limit reached", "\n".join(logs.output))

        with self.assertRaises(SearchClientError) as bad_decode:
            await keyed.contents([TARGET_URL])
        self.assertIsNone(bad_decode.exception.status_code)
        self.assertIn("not-json", str(bad_decode.exception))

        with self.assertRaises(asyncio.TimeoutError):
            await keyless.contents([TARGET_URL])


class TestNativeToolServer(unittest.IsolatedAsyncioTestCase):
    async def test_the_browser_session_owns_the_http_session_it_opened(self):
        """aclose() has to reach the client's pooled aiohttp session, which the
        tool server only holds indirectly through the browser tool."""

        async def handle_search(request: web.Request):
            return web.json_response({"request_id": "req_1", "results": []})

        runner, base_url = await _start_mock_server({"/v1/search": handle_search})
        self.addAsyncCleanup(runner.cleanup)

        with _search_env(epochal_key="ep-key"):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            async with server.get_tool_session("browser") as tool:
                self.assertIsInstance(tool.client, EpochalClient)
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
