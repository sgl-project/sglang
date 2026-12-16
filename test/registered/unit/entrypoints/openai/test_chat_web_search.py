# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from utils import make_serving

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionResponse,
    PromptTokensDetails,
    ToolCall,
    UsageInfo,
    WebSearchOptions,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.search.base import SearchClientError
from sglang.srt.entrypoints.search.epochal_client import EpochalClient
from sglang.srt.entrypoints.search.web_tools import (
    WebToolBudget,
    WebToolCallStreamFilter,
    WebToolConfig,
    _check_url_policy,
    build_url_citations,
    execute_web_tool_call,
    execute_web_tool_calls,
    extract_chat_web_tool_config,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


async def start_mock_search_server(
    *, redirect_fetch_to: str | None = None, fetch_status: str = "success"
):
    seen_requests: list[tuple[str, dict]] = []

    async def handle_search(request: web.Request):
        body = await request.json()
        seen_requests.append((request.path, body))
        return web.json_response(
            {
                "request_id": "req_search_1",
                "results": [
                    {
                        "title": "SGLang Docs",
                        "url": "https://docs.sglang.io/web-search",
                        "snippet": "Native web search works on all models.",
                        "published_at": "2026-12-01T00:00:00Z",
                    },
                    {
                        "title": "Blocked Domain",
                        "url": "https://blocked.example/secret",
                        "snippet": "Should be filtered out when disallowed.",
                    },
                ],
            }
        )

    async def handle_fetch(request: web.Request):
        body = await request.json()
        seen_requests.append((request.path, body))
        if fetch_status == "error":
            return web.json_response(
                {
                    "request_id": "req_fetch_1",
                    "status": "error",
                    "page_error": {"message": "Forbidden", "http_status_code": 403},
                }
            )
        return web.json_response(
            {
                "request_id": "req_fetch_1",
                "status": "success",
                "url": body["url"],
                "final_url": redirect_fetch_to or body["url"],
                "title": "SGLang Docs",
                "content": "Full page body: built-in web_search and web_fetch.",
            }
        )

    app = web.Application()
    app.router.add_post("/v1/search", handle_search)
    app.router.add_post("/v1/fetch", handle_fetch)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", seen_requests


QWEN_TOOL_CALL_CHUNKS = (
    "Let me look it up.",
    "\n<tool_call>\n",
    '{"name": "web_search", ',
    '"arguments": {"query": "sglang"}}',
    "\n</tool_call>",
)
QWEN_TOOL_CALL_MARKUP = "".join(QWEN_TOOL_CALL_CHUNKS)


def _sse(frame: dict) -> str:
    payload = {
        "id": "child",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "x",
        "choices": [
            {
                "index": 0,
                "delta": frame.get("delta") or {},
                "logprobs": frame.get("logprobs"),
                "finish_reason": frame.get("finish_reason"),
            }
        ],
    }
    if frame.get("usage") is not None:
        payload["usage"] = frame["usage"]
    return f"data: {json.dumps(payload)}\n\n"


def _qwen_replay_stream(turn_outputs: list[list[str]]):
    """A _generate_chat_stream stub that runs the real Qwen parser per turn.

    It mirrors the child stream's frames: the parser's normal text and its
    tool-call deltas, then one terminal finish_reason frame.
    """

    def fake_stream(adapted, processed, raw, wire=None):
        chunks = turn_outputs.pop(0)
        parser = FunctionCallParser(processed.tools or [], "qwen")

        async def generate():
            yield _sse({"delta": {"role": "assistant"}})
            saw_call = False
            for position, chunk in enumerate(chunks):
                for text, calls in parser.parse_stream_segments(
                    chunk, finished=position == len(chunks) - 1
                ):
                    if text:
                        yield _sse({"delta": {"content": text}})
                    for call in calls:
                        saw_call = True
                        function = {"arguments": call.parameters or ""}
                        delta = {"index": call.tool_index, "function": function}
                        if call.name:
                            function["name"] = call.name
                            delta["id"] = f"call_{call.tool_index}"
                            delta["type"] = "function"
                        yield _sse({"delta": {"tool_calls": [delta]}})
            yield _sse(
                {
                    "finish_reason": "tool_calls" if saw_call else "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                }
            )
            yield "data: [DONE]\n\n"

        return generate()

    return fake_stream


def _search_call_frame(index: int = 0, name: str = "web_search") -> dict:
    return {
        "delta": {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": index,
                    "id": f"call_{name}",
                    "type": "function",
                    "function": {"name": name, "arguments": '{"query":"sglang"}'},
                }
            ],
        }
    }


def _child_stream(turns: list[list[dict]]):
    """A _generate_chat_stream stub replaying one scripted turn per call.

    It honors ``stream_options.include_usage`` exactly as the real stream does,
    so a turn whose usage the loop needs is only reported when asked for.
    """

    def fake_stream(adapted, processed, raw, wire=None):
        frames = turns.pop(0)
        include_usage = bool(
            processed.stream_options and processed.stream_options.include_usage
        )

        async def generate():
            for frame in frames:
                if frame.get("usage") is not None and not include_usage:
                    frame = {k: v for k, v in frame.items() if k != "usage"}
                yield _sse(frame)
            yield "data: [DONE]\n\n"

        return generate()

    return fake_stream


async def _collect(response) -> list[str]:
    frames = []
    async for item in response.body_iterator:
        frames.append(item.decode() if isinstance(item, bytes) else item)
    return frames


def _deltas(frames: list[str]) -> list[dict]:
    payloads = []
    for frame in frames:
        if not frame.startswith("data: ") or frame.strip() == "data: [DONE]":
            continue
        payloads.append(json.loads(frame[6:]))
    return payloads


class TestWebToolPolicyAndExecution(unittest.IsolatedAsyncioTestCase):
    def test_chat_options_extraction(self):
        cfg = extract_chat_web_tool_config(
            WebSearchOptions(
                search_context_size="low",
                user_location={
                    "type": "approximate",
                    "approximate": {"country": "GB"},
                },
                allowed_domains=["example.com"],
            ),
            {"web_search"},
        )
        self.assertTrue(cfg.enable_search)
        self.assertTrue(cfg.enable_fetch)
        self.assertEqual(cfg.num_results, 5)
        self.assertEqual(cfg.location, {"country": "GB"})
        self.assertEqual(cfg.search_allowed_domains, ["example.com"])
        self.assertEqual(cfg.fetch_allowed_domains, ["example.com"])
        # A caller tool already named web_search pushes the built-in aside.
        self.assertEqual(cfg.search_tool_name, "__sglang_web_search")
        self.assertEqual(cfg.fetch_tool_name, "web_fetch")

    async def test_domain_filtering_redirects_and_call_budget(self):
        runner, base_url, seen = await start_mock_search_server(
            redirect_fetch_to="https://evil.example/redirected"
        )
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                cfg = WebToolConfig(
                    enable_search=True,
                    enable_fetch=True,
                    search_allowed_domains=["docs.sglang.io"],
                    fetch_allowed_domains=["docs.sglang.io"],
                )
                budget = WebToolBudget()
                # A parallel batch of 2 under a cap of 1 runs only the first.
                with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
                    execs = await execute_web_tool_calls(
                        client,
                        [
                            ("c1", "web_search", {"query": "sglang"}),
                            ("c2", "web_search", {"query": "second"}),
                        ],
                        cfg,
                        budget=budget,
                    )
                self.assertIsNone(execs[0].error)
                self.assertEqual(len(execs[0].results), 1)
                self.assertEqual(
                    execs[0].results[0]["url"], "https://docs.sglang.io/web-search"
                )
                self.assertEqual(execs[1].error_code, "max_uses_exceeded")
                self.assertEqual(len(seen), 1)

                # Scheme-less URL is rejected before hitting backend.
                bad_scheme = await execute_web_tool_call(
                    client,
                    call_id="c3",
                    tool_name="web_fetch",
                    raw_arguments={"url": "docs.sglang.io/page"},
                    config=cfg,
                )
                self.assertEqual(bad_scheme.error_code, "url_not_allowed")

                # Disallowed post-redirect final_url is rejected.
                redir = await execute_web_tool_call(
                    client,
                    call_id="c4",
                    tool_name="web_fetch",
                    raw_arguments={"url": "https://docs.sglang.io/web-search"},
                    config=cfg,
                )
                self.assertEqual(redir.error_code, "url_not_allowed")
                self.assertEqual(redir.results, [])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_unparseable_url_is_a_tool_error_not_a_request_failure(self):
        """urlparse raises on a bracketed host; it must not escape the gather."""
        cfg = WebToolConfig(enable_search=True, enable_fetch=True)
        execs = await execute_web_tool_calls(
            Mock(),
            [
                ("c1", "web_fetch", {"url": "http://[::1"}),
                ("c2", "web_fetch", {"url": "http://[bad]/path"}),
            ],
            cfg,
            budget=WebToolBudget(),
        )
        self.assertEqual([ex.error_code for ex in execs], ["url_not_allowed"] * 2)
        self.assertTrue(
            all("not a parseable URL" in ex.formatted_output for ex in execs)
        )

    async def test_unreadable_page_reports_the_backend_error(self):
        runner, base_url, _ = await start_mock_search_server(fetch_status="error")
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                execution = await execute_web_tool_call(
                    client,
                    call_id="c1",
                    tool_name="web_fetch",
                    raw_arguments={"url": "https://docs.sglang.io/web-search"},
                    config=WebToolConfig(enable_search=True, enable_fetch=True),
                )
                self.assertEqual(execution.error_code, "url_not_accessible")
                self.assertIn("HTTP 403: Forbidden", execution.formatted_output)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    def test_url_policy_rejects_credentials_bad_ports_and_private_hosts(self):
        """A URL the backend would fetch for us must be public and bare."""
        cfg = WebToolConfig(enable_search=True, enable_fetch=True)
        for url in (
            "https://user:pass@docs.sglang.io/page",
            "https://docs.sglang.io:99999/page",
            "https://docs.sglang.io:0/page",
            "http://127.0.0.1/admin",
            "http://127.0.0.1./admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(_check_url_policy(url, None, None))
        self.assertIsNone(
            _check_url_policy("https://docs.sglang.io:8443/x", None, None)
        )

    async def test_failure_log_carries_no_vendor_detail(self):
        """A vendor error body quotes the URL, signed query and all."""
        secret_url = "https://docs.sglang.io/doc?sig=SUPERSECRETTOKEN"

        class FailingBackend:
            async def search(self, query, **kwargs):
                raise SearchClientError(
                    f"Search API request failed with status 400: bad url {secret_url}",
                    status_code=400,
                )

        with self.assertLogs(
            "sglang.srt.entrypoints.search.web_tools", level="WARNING"
        ) as logs:
            execution = await execute_web_tool_call(
                FailingBackend(),
                call_id="c1",
                tool_name="web_search",
                raw_arguments={"query": "sglang"},
                config=WebToolConfig(enable_search=True, enable_fetch=True),
            )
        logged = "\n".join(logs.output)
        self.assertNotIn("SUPERSECRETTOKEN", logged)
        self.assertIn("HTTP 400", logged)
        self.assertEqual(execution.error_code, "unavailable")

    async def test_blank_page_error_is_still_a_failure(self):
        """An empty error string is an error, not a page worth citing."""

        class BlankErrorBackend:
            async def contents(self, urls):
                return {
                    "results": [
                        {
                            "url": urls[0],
                            "final_url": urls[0],
                            "title": "",
                            "text": "",
                            "error": "",
                        }
                    ]
                }

        execution = await execute_web_tool_call(
            BlankErrorBackend(),
            call_id="c1",
            tool_name="web_fetch",
            raw_arguments={"url": "https://docs.sglang.io/page"},
            config=WebToolConfig(enable_search=True, enable_fetch=True),
        )
        self.assertEqual(execution.error_code, "url_not_accessible")
        self.assertEqual(execution.results, [])
        self.assertEqual(build_url_citations([execution]), [])

    def test_stream_filter_keeps_client_calls_in_source_order(self):
        """An earlier call whose name is still growing holds back the later ones."""
        config = WebToolConfig(enable_search=True, enable_fetch=True)
        stream_filter = WebToolCallStreamFilter(config, {"weather", "web_stats"})
        self.assertEqual(
            stream_filter.feed([{"index": 0, "function": {"name": "web_"}}]), []
        )
        self.assertEqual(
            stream_filter.feed(
                [{"index": 1, "function": {"name": "weather", "arguments": "{}"}}]
            ),
            [],
        )
        self.assertEqual(
            stream_filter.feed(
                [
                    {
                        "index": 2,
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ]
            ),
            [],
        )
        released = stream_filter.feed(
            [{"index": 0, "function": {"name": "stats", "arguments": "{}"}}]
        )
        self.assertEqual(
            [(frame["index"], frame["function"].get("name")) for frame in released],
            [(0, "web_"), (0, "stats"), (1, "weather")],
        )
        self.assertTrue(stream_filter.has_client_calls())
        self.assertEqual(
            [name for _, name, _ in stream_filter.builtin_calls()], ["web_search"]
        )

    def test_stream_filter_never_flushes_a_truncated_internal_name(self):
        """A name no caller declared that could still be internal is dropped."""
        config = extract_chat_web_tool_config(WebSearchOptions(), {"web_search"})
        stream_filter = WebToolCallStreamFilter(config, {"web_search"})
        stream_filter.feed([{"index": 0, "id": "call_a", "function": {}}])
        stream_filter.feed([{"index": 1, "function": {"name": "__sglang_"}}])
        self.assertEqual(stream_filter.flush(), [])
        self.assertFalse(stream_filter.has_client_calls())


class TestChatCompletionsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_chat_serving(self, backend):
        serving = make_serving(model_type="qwen2")
        chat = OpenAIServingChat(serving.tokenizer_manager, serving.template_manager)
        chat.web_search_backend = backend
        chat.tool_call_parser = "qwen"
        return chat

    @staticmethod
    def _tool_call_response(
        response_id: str, name: str, arguments: str, usage: UsageInfo
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=response_id,
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=f"call_{response_id}",
                                function=FunctionResponse(
                                    name=name, arguments=arguments
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=usage,
        )

    async def test_non_streaming_search_fetch_and_required_tool_choice(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                request_logger = Mock(log_requests=True, log_requests_level=2)
                chat.tokenizer_manager.request_logger = request_logger
                turn_responses = [
                    self._tool_call_response(
                        "1",
                        "web_search",
                        '{"query": "sglang"}',
                        UsageInfo(
                            prompt_tokens=10,
                            completion_tokens=5,
                            total_tokens=15,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
                        ),
                    ),
                    self._tool_call_response(
                        "2",
                        "web_fetch",
                        '{"url": "https://docs.sglang.io/web-search"}',
                        UsageInfo(
                            prompt_tokens=20,
                            completion_tokens=6,
                            total_tokens=26,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=10),
                        ),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-3",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    content="SGLang supports built-in web search.",
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=30, completion_tokens=8, total_tokens=38
                        ),
                    ),
                ]
                seen_turn_reqs: list[ChatCompletionRequest] = []
                adapted_requests: list[SimpleNamespace] = []

                def checking_convert(req, raw):
                    # Every turn message must still be a model _apply_jinja_template
                    # can dump, including the ones turn 2+ appends.
                    for msg in req.messages:
                        msg.model_dump()
                    seen_turn_reqs.append(req)
                    adapted = SimpleNamespace(rid="rid-web-tools")
                    adapted_requests.append(adapted)
                    return adapted, req

                chat._convert_to_internal_request = checking_convert

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turn_responses.pop(0)

                chat._chat_completion_response = fake_chat_resp

                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "What is SGLang search?"}],
                    web_search_options={
                        "search_context_size": "medium",
                        "allowed_domains": ["docs.sglang.io"],
                    },
                    tool_choice="required",
                )
                resp = await chat.handle_request(req, None)
                self.assertIsInstance(resp, ChatCompletionResponse)
                self.assertEqual(
                    resp.choices[0].message.content,
                    "SGLang supports built-in web search.",
                )
                self.assertIsNone(resp.choices[0].message.tool_calls)
                self.assertEqual(
                    resp.choices[0].message.annotations[0]["url_citation"]["url"],
                    "https://docs.sglang.io/web-search",
                )
                self.assertEqual(resp.usage.prompt_tokens, 60)
                self.assertEqual(resp.usage.completion_tokens, 19)
                self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 14)
                self.assertEqual(
                    resp.usage.completion_tokens_details.reasoning_tokens, 0
                )
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
                self.assertEqual(
                    [t.function.name for t in seen_turn_reqs[0].tools],
                    ["web_search", "web_fetch"],
                )
                # The base handler's bookkeeping survives the web search route.
                request_logger.log_openai_received_request.assert_called_once()
                self.assertTrue(
                    all(
                        isinstance(adapted.received_time, float)
                        for adapted in adapted_requests[1:]
                    )
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_non_streaming_hides_internal_calls_the_budget_cut_off(self):
        """A turn that only called web tools after the cap is not a tool-call turn."""
        chat = self._make_chat_serving(Mock())

        def convert(req, raw):
            return SimpleNamespace(rid="rid-web-tools"), req

        chat._convert_to_internal_request = convert

        async def fake_chat_resp(adapted, processed, raw, wire=None):
            return self._tool_call_response(
                "1",
                "web_search",
                '{"query": "sglang"}',
                UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
            )

        chat._chat_completion_response = fake_chat_resp

        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            resp = await chat.handle_request(
                ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    web_search_options={},
                    max_completion_tokens=4,
                ),
                None,
            )
        self.assertIsNone(resp.choices[0].message.tool_calls)
        self.assertEqual(resp.choices[0].finish_reason, "length")

    async def test_streaming_hides_internal_calls_split_across_name_deltas(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(rid="rid-web-tools"),
                    req,
                )
                chat._generate_chat_stream = _child_stream(
                    [
                        [
                            # The built-in name arrives in two pieces, and a
                            # client tool call shares the turn at index 1.
                            {
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_ws",
                                            "type": "function",
                                            "function": {"name": "web_"},
                                        }
                                    ],
                                }
                            },
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "name": "search",
                                                "arguments": '{"query":"x"}',
                                            },
                                        }
                                    ]
                                }
                            },
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 1,
                                            "id": "call_user",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city":"SF"}',
                                            },
                                        }
                                    ]
                                }
                            },
                            {
                                "finish_reason": "tool_calls",
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                            },
                        ]
                    ]
                )

                response = await chat.handle_request(
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "Weather"}],
                        tools=[
                            {
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "parameters": {"type": "object"},
                                },
                            }
                        ],
                        web_search_options={},
                        stream=True,
                        stream_options={"include_usage": True},
                    ),
                    None,
                )
                frames = await _collect(response)
                self.assertEqual(frames[-1], "data: [DONE]\n\n")

                streamed_calls = []
                usage = None
                finish_reasons = []
                for payload in _deltas(frames):
                    if payload.get("usage"):
                        usage = payload["usage"]
                    for choice in payload.get("choices") or []:
                        streamed_calls.extend(choice["delta"].get("tool_calls") or [])
                        if choice["finish_reason"] is not None:
                            finish_reasons.append(choice["finish_reason"])
                # Only the client's call reaches the caller, renumbered to 0.
                self.assertEqual(len(streamed_calls), 1)
                self.assertEqual(streamed_calls[0]["index"], 0)
                self.assertEqual(streamed_calls[0]["function"]["name"], "get_weather")
                self.assertEqual(finish_reasons, ["tool_calls"])
                self.assertEqual(usage["prompt_tokens"], 10)
                self.assertEqual(usage["completion_tokens"], 5)
                # A turn that also called a client tool runs no web tool.
                self.assertEqual(seen, [])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_runs_web_tools_and_counts_terminal_usage_once(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(rid="rid-web-tools"),
                    req,
                )
                chat._generate_chat_stream = _child_stream(
                    [
                        [
                            {
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_ws",
                                            "type": "function",
                                            "function": {
                                                "name": "web_search",
                                                "arguments": '{"query":"sglang"}',
                                            },
                                        }
                                    ],
                                },
                                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                            },
                            {
                                "finish_reason": "tool_calls",
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                            },
                        ],
                        [
                            {"delta": {"role": "assistant", "content": "Grounded "}},
                            {"delta": {"content": "answer."}},
                            {
                                "finish_reason": "stop",
                                "usage": {"prompt_tokens": 25, "completion_tokens": 7},
                            },
                        ],
                    ]
                )

                response = await chat.handle_request(
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "Search sglang"}],
                        web_search_options={},
                        stream=True,
                        stream_options={"include_usage": True},
                    ),
                    None,
                )
                frames = await _collect(response)
                self.assertEqual(frames[-1], "data: [DONE]\n\n")
                self.assertEqual(
                    sum(1 for f in frames if f.strip() == "data: [DONE]"), 1
                )
                content = ""
                usage = None
                for payload in _deltas(frames):
                    if payload.get("usage"):
                        usage = payload["usage"]
                    for choice in payload.get("choices") or []:
                        self.assertNotIn("tool_calls", choice["delta"])
                        content += choice["delta"].get("content") or ""
                self.assertEqual(content, "Grounded answer.")
                # Terminal usage per turn only: 10+25 prompt, 5+7 completion.
                self.assertEqual(usage["prompt_tokens"], 35)
                self.assertEqual(usage["completion_tokens"], 12)
                self.assertEqual([p for p, _ in seen], ["/v1/search"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_token_budget_holds_without_include_usage(self):
        """Internal turns report usage even when the caller asked for none."""
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        turns = [
            [
                {
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_ws",
                                "type": "function",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"sglang"}',
                                },
                            }
                        ],
                    }
                },
                {
                    "finish_reason": "tool_calls",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 16},
                },
            ]
        ]
        chat._generate_chat_stream = _child_stream(turns)

        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Search sglang"}],
                web_search_options={},
                stream=True,
                max_tokens=16,
            ),
            None,
        )
        frames = await _collect(response)
        payloads = _deltas(frames)
        # The one scripted turn is the only turn: the budget hit zero.
        self.assertEqual(turns, [])
        self.assertEqual(
            [
                choice["finish_reason"]
                for payload in payloads
                for choice in payload.get("choices") or []
                if choice["finish_reason"] is not None
            ],
            ["length"],
        )
        # The caller did not ask for usage, so no usage chunk is forwarded.
        self.assertTrue(all(payload.get("usage") is None for payload in payloads))
        self.assertEqual(frames[-1], "data: [DONE]\n\n")

    async def test_streaming_turn_failure_after_output_ends_the_stream(self):
        """A later turn that cannot be converted still closes the SSE stream."""
        chat = self._make_chat_serving(Mock())
        converted = []

        def convert(req, raw):
            converted.append(req)
            if len(converted) > 1:
                raise ValueError("This model's maximum context length is 4096 tokens")
            return SimpleNamespace(rid="rid-web-tools"), req

        chat._convert_to_internal_request = convert
        chat._generate_chat_stream = _child_stream(
            [
                [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ws",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query":"sglang"}',
                                    },
                                }
                            ],
                        }
                    },
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                ]
            ]
        )

        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Search sglang"}],
                web_search_options={},
                stream=True,
            ),
            None,
        )
        frames = await _collect(response)
        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        errors = [p["error"] for p in _deltas(frames) if "error" in p]
        self.assertEqual(len(errors), 1)
        self.assertIn("maximum context length", errors[0]["message"])

    async def test_turn_zero_failure_maps_to_an_http_error(self):
        """The base handler's exception mapping still covers the web search route."""
        chat = self._make_chat_serving(Mock())

        def convert(req, raw):
            raise ValueError("This model's maximum context length is 4096 tokens")

        chat._convert_to_internal_request = convert
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Search sglang"}],
                web_search_options={},
                stream=True,
            ),
            None,
        )
        self.assertEqual(response.status_code, 400)

    async def test_missing_backend_is_rejected_before_generation(self):
        chat = self._make_chat_serving(None)
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                web_search_options={},
            ),
            None,
        )
        self.assertEqual(response.status_code, 400)

    def _wrap_up_turn_request(self, chat, user_tools):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            tools=user_tools,
            web_search_options={},
        )
        merged = chat._merge_builtin_web_tools(request)
        return chat._web_turn_request(
            merged,
            messages=merged.messages,
            allow_builtins=False,
            remaining_tokens=None,
        )

    def test_wrap_up_turn_keeps_the_qwen_parser_on(self):
        """The last turn hides the built-ins but still parses a call for one.

        With no caller tools, dropping the built-ins left the request with no
        tools at all, which switches the parser off: a <tool_call> the model
        writes anyway reached the caller as raw markup inside content.
        """
        chat = self._make_chat_serving(Mock())
        client_tool = {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }
        for label, user_tools in (
            ("no caller tools", None),
            ("caller tools", [client_tool]),
        ):
            with self.subTest(label):
                turn = self._wrap_up_turn_request(chat, user_tools)
                prompt_tools = (
                    [] if turn.tool_choice == "none" else chat._prompt_tools(turn) or []
                )
                self.assertNotIn(
                    "web_search", [tool["function"]["name"] for tool in prompt_tools]
                )
                # The parser still knows the built-ins the prompt hides.
                self.assertIn("web_search", [t.function.name for t in turn.tools])
                self.assertTrue(chat._tool_call_parsing_active(turn))
                effective_tools = chat._effective_tools(turn)
                parser = FunctionCallParser(effective_tools, "qwen")
                self.assertTrue(parser.has_tool_call(QWEN_TOOL_CALL_MARKUP))
                text, _ = parser.parse_non_stream(QWEN_TOOL_CALL_MARKUP)
                self.assertNotIn("<tool_call>", text)

                stream_parser = FunctionCallParser(effective_tools, "qwen")
                streamed = ""
                for chunk in QWEN_TOOL_CALL_CHUNKS:
                    chunk_text, _ = stream_parser.parse_stream_chunk(chunk)
                    streamed += chunk_text
                tail, _ = stream_parser.parse_stream_end()
                self.assertNotIn("<tool_call>", streamed + tail)

    async def test_non_streaming_abort_runs_no_search(self):
        """A turn the engine cut short never asked for the call it was parsed with."""
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(rid="rid-web-tools"),
                    req,
                )
                turns = [
                    self._tool_call_response(
                        "1",
                        "web_search",
                        '{"query": "sglang"}',
                        UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
                    )
                ]
                turns[0].choices[0].finish_reason = "abort"

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turns.pop(0)

                chat._chat_completion_response = fake_chat_resp
                resp = await chat.handle_request(
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "hi"}],
                        web_search_options={},
                    ),
                    None,
                )
                self.assertEqual(seen, [])
                self.assertEqual(turns, [])
                self.assertIsNone(resp.choices[0].message.tool_calls)
                self.assertEqual(resp.choices[0].finish_reason, "abort")
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_abort_runs_no_search(self):
        """An aborted turn runs no tool and keeps "abort", even mixed with a
        client call the parser recovered from the same truncated output."""
        client_call_frame = {
            "delta": {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call_user",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"SF"}',
                        },
                    }
                ]
            }
        }
        for label, extra_frames in (
            ("built-in only", []),
            ("mixed with a client call", [client_call_frame]),
        ):
            with self.subTest(label):
                chat = self._make_chat_serving(Mock())
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(rid="rid-web-tools"),
                    req,
                )
                turns = [
                    [
                        _search_call_frame(),
                        *extra_frames,
                        {
                            "finish_reason": "abort",
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        },
                    ]
                ]
                chat._generate_chat_stream = _child_stream(turns)
                response = await chat.handle_request(
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "Search sglang"}],
                        tools=[
                            {
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "parameters": {"type": "object"},
                                },
                            }
                        ],
                        web_search_options={},
                        stream=True,
                    ),
                    None,
                )
                frames = await _collect(response)
                self.assertEqual(turns, [])
                self.assertEqual(
                    [
                        choice["finish_reason"]
                        for payload in _deltas(frames)
                        for choice in payload.get("choices") or []
                        if choice["finish_reason"] is not None
                    ],
                    ["abort"],
                )
                self.assertEqual(frames[-1], "data: [DONE]\n\n")

    async def test_streaming_first_event_failure_keeps_its_http_status(self):
        """Nothing is on the wire yet, so the caller gets the engine's status."""
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )

        def failing_stream(adapted, processed, raw, wire=None):
            async def generate():
                yield (
                    'data: {"error": {"message": "Engine is unavailable", '
                    '"type": "ServiceUnavailable", "code": 503}}\n\n'
                )
                yield "data: [DONE]\n\n"

            return generate()

        chat._generate_chat_stream = failing_stream
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Search sglang"}],
                web_search_options={},
                stream=True,
            ),
            None,
        )
        self.assertEqual(response.status_code, 503)

    async def test_non_streaming_renumbers_surviving_client_calls(self):
        """The caller's call must not keep the index a dropped call left behind."""
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        response = ChatCompletionResponse(
            id="chatcmpl-1",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="call_ws",
                                index=0,
                                function=FunctionResponse(
                                    name="web_search", arguments='{"query":"x"}'
                                ),
                            ),
                            ToolCall(
                                id="call_user",
                                index=1,
                                function=FunctionResponse(
                                    name="get_weather", arguments='{"city":"SF"}'
                                ),
                            ),
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=4, total_tokens=9),
        )

        async def fake_chat_resp(adapted, processed, raw, wire=None):
            return response

        chat._chat_completion_response = fake_chat_resp
        result = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Weather"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                web_search_options={},
            ),
            None,
        )
        surviving = result.choices[0].message.tool_calls
        self.assertEqual([call.function.name for call in surviving], ["get_weather"])
        self.assertEqual([call.index for call in surviving], [0])
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")

    async def test_input_ids_with_web_search_options_is_rejected(self):
        """Turn 2+ re-renders the prompt, which precomputed ids cannot carry."""
        chat = self._make_chat_serving(Mock())
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                input_ids=[1, 2, 3],
                web_search_options={},
            ),
            None,
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(bytes(response.body))["param"], "input_ids")

    async def test_streaming_preserves_logprobs_and_continuous_usage(self):
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        logprobs_payload = {"content": [{"token": "hi", "logprob": -0.5}]}
        chat._generate_chat_stream = _child_stream(
            [
                [
                    {
                        "delta": {"role": "assistant", "content": "hi"},
                        "logprobs": logprobs_payload,
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    },
                    {
                        "finish_reason": "stop",
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                    },
                ]
            ]
        )
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                web_search_options={},
                stream=True,
                logprobs=True,
                stream_options={"include_usage": True, "continuous_usage_stats": True},
            ),
            None,
        )
        payloads = _deltas(await _collect(response))
        content_frames = [
            payload
            for payload in payloads
            if any(
                choice["delta"].get("content")
                for choice in payload.get("choices") or []
            )
        ]
        self.assertEqual(len(content_frames), 1)
        self.assertEqual(content_frames[0]["choices"][0]["logprobs"], logprobs_payload)
        self.assertEqual(content_frames[0]["usage"]["completion_tokens"], 1)

    async def test_usage_keeps_multimodal_and_explicit_zero_cached_tokens(self):
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        response = ChatCompletionResponse(
            id="chatcmpl-1",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="done"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=30,
                completion_tokens=4,
                total_tokens=34,
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=0, image_tokens=7, audio_tokens=3
                ),
            ),
        )

        async def fake_chat_resp(adapted, processed, raw, wire=None):
            return response

        chat._chat_completion_response = fake_chat_resp
        result = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                web_search_options={},
            ),
            None,
        )
        details = result.usage.prompt_tokens_details
        self.assertIsNotNone(details)
        self.assertEqual(details.cached_tokens, 0)
        self.assertEqual(details.image_tokens, 7)
        self.assertEqual(details.audio_tokens, 3)

    async def test_streaming_wrap_up_never_spills_a_built_in_call_into_content(self):
        """The cap is spent and the model calls web_search once more anyway.

        The wrap-up turn used to drop the built-in tools from the request, so
        the parser met a name it did not know mid-call, discarded what it had
        buffered and streamed the rest of the call - arguments and all - as
        content.
        """
        client_tool = {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(rid="rid-web-tools"),
                    req,
                )
                chat._generate_chat_stream = _qwen_replay_stream(
                    [list(QWEN_TOOL_CALL_CHUNKS), list(QWEN_TOOL_CALL_CHUNKS)]
                )
                with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
                    response = await chat.handle_request(
                        ChatCompletionRequest(
                            model="x",
                            messages=[{"role": "user", "content": "Search sglang"}],
                            tools=[client_tool],
                            web_search_options={},
                            stream=True,
                        ),
                        None,
                    )
                    frames = await _collect(response)
                payloads = _deltas(frames)
                content = "".join(
                    choice["delta"].get("content") or ""
                    for payload in payloads
                    for choice in payload.get("choices") or []
                )
                self.assertNotIn("<tool_call>", content)
                self.assertNotIn("arguments", content)
                self.assertNotIn("sglang", content)
                self.assertEqual(content, "Let me look it up.Let me look it up.")
                self.assertEqual(
                    [
                        choice["delta"].get("tool_calls")
                        for payload in payloads
                        for choice in payload.get("choices") or []
                        if choice["delta"].get("tool_calls")
                    ],
                    [],
                )
                # One turn ran the search; the wrap-up turn's call was dropped.
                self.assertEqual([path for path, _ in seen], ["/v1/search"])
                self.assertEqual(
                    [
                        choice["finish_reason"]
                        for payload in payloads
                        for choice in payload.get("choices") or []
                        if choice["finish_reason"] is not None
                    ],
                    ["stop"],
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_discards_a_name_the_model_never_finished(self):
        """A truncated internal name is hidden, and must not be dispatched.

        Running it raises, which used to reach the caller as an SSE error
        instead of the answer the turn actually produced.
        """
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        chat._generate_chat_stream = _child_stream(
            [
                [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_truncated",
                                    "type": "function",
                                    "function": {"name": "__sglang_"},
                                }
                            ],
                        }
                    },
                    {
                        "finish_reason": "tool_calls",
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                    },
                ]
            ]
        )
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                web_search_options={},
                stream=True,
            ),
            None,
        )
        payloads = _deltas(await _collect(response))
        self.assertEqual([payload for payload in payloads if "error" in payload], [])
        self.assertEqual(
            [
                choice["delta"].get("tool_calls")
                for payload in payloads
                for choice in payload.get("choices") or []
                if choice["delta"].get("tool_calls")
            ],
            [],
        )
        self.assertEqual(
            [
                choice["finish_reason"]
                for payload in payloads
                for choice in payload.get("choices") or []
                if choice["finish_reason"] is not None
            ],
            ["stop"],
        )

    async def test_streaming_forwards_a_standalone_logprobs_frame(self):
        """With a parser on, the child flushes logprobs in a frame of its own."""
        chat = self._make_chat_serving(Mock())
        chat._convert_to_internal_request = lambda req, raw: (
            SimpleNamespace(rid="rid-web-tools"),
            req,
        )
        text_logprobs = {"content": [{"token": "hi", "logprob": -0.5}]}
        hidden_logprobs = {"content": [{"token": "web_search", "logprob": -0.1}]}
        chat._generate_chat_stream = _child_stream(
            [
                [
                    {"delta": {"role": "assistant", "content": "hi"}},
                    {"logprobs": text_logprobs},
                    _search_call_frame(),
                    {"logprobs": hidden_logprobs},
                    {
                        "finish_reason": "stop",
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                    },
                ]
            ]
        )
        response = await chat.handle_request(
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                web_search_options={},
                stream=True,
                logprobs=True,
            ),
            None,
        )
        streamed_logprobs = [
            choice["logprobs"]
            for payload in _deltas(await _collect(response))
            for choice in payload.get("choices") or []
            if choice["logprobs"] is not None
        ]
        # The flush behind visible text is forwarded; the one behind the
        # suppressed built-in call is not.
        self.assertEqual(streamed_logprobs, [text_logprobs])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
