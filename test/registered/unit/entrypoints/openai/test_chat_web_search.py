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
from sglang.srt.entrypoints.search.epochal_client import EpochalClient
from sglang.srt.entrypoints.search.web_tools import (
    WebToolBudget,
    WebToolConfig,
    execute_web_tool_call,
    execute_web_tool_calls,
    extract_chat_web_tool_config,
)
from sglang.srt.environ import envs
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
                "finish_reason": frame.get("finish_reason"),
            }
        ],
    }
    if frame.get("usage") is not None:
        payload["usage"] = frame["usage"]
    return f"data: {json.dumps(payload)}\n\n"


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
                    max_search_uses=1,
                )
                budget = WebToolBudget()
                # Parallel batch of 2 searches with max_search_uses=1 runs only 1.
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
