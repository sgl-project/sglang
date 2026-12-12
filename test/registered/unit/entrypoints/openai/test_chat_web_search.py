# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from types import SimpleNamespace

from aiohttp import web
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionResponse,
    PromptTokensDetails,
    ToolCall,
    UsageInfo,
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
from sglang.test.ci.ci_register import register_cpu_ci
from utils import make_serving

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


async def start_mock_search_server(*, redirect_fetch_to: str | None = None):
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


class TestChatWebToolConfigAndPolicy(unittest.IsolatedAsyncioTestCase):
    def test_chat_options_extraction(self):
        cfg = extract_chat_web_tool_config(
            {
                "search_context_size": "low",
                "user_location": {
                    "type": "approximate",
                    "approximate": {"country": "GB"},
                },
                "allowed_domains": ["example.com"],
            },
            set(),
        )
        self.assertIsNotNone(cfg)
        self.assertTrue(cfg.enable_search)
        self.assertTrue(cfg.enable_fetch)
        self.assertEqual(cfg.num_results, 5)
        self.assertEqual(cfg.location, {"country": "GB"})
        self.assertEqual(cfg.search_allowed_domains, ["example.com"])
        self.assertEqual(cfg.fetch_allowed_domains, ["example.com"])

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


class TestChatCompletionsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_chat_serving(self, backend):
        serving = make_serving(model_type="qwen2")
        chat = OpenAIServingChat(serving.tokenizer_manager, serving.template_manager)
        chat.web_search_backend = backend
        chat.tool_call_parser = "qwen"
        return chat

    async def test_chat_completions_non_streaming_search_fetch_and_required_choice(
        self,
    ):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                turn_responses = [
                    ChatCompletionResponse(
                        id="chatcmpl-1",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_1",
                                            function=FunctionResponse(
                                                name="web_search",
                                                arguments='{"query": "sglang"}',
                                            ),
                                        )
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=10,
                            completion_tokens=5,
                            total_tokens=15,
                            prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
                        ),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-2",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_2",
                                            function=FunctionResponse(
                                                name="web_fetch",
                                                arguments='{"url": "https://docs.sglang.io/web-search"}',
                                            ),
                                        )
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=UsageInfo(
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

                def checking_convert(req, raw):
                    # Verify every turn message is a Pydantic model (model_dump works
                    # just as _apply_jinja_template requires on turn 2+).
                    for msg in req.messages:
                        msg.model_dump()
                    seen_turn_reqs.append(req)
                    return SimpleNamespace(), req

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
                self.assertIsNotNone(resp.choices[0].message.annotations)
                self.assertEqual(
                    resp.choices[0].message.annotations[0]["url_citation"]["url"],
                    "https://docs.sglang.io/web-search",
                )
                self.assertEqual(resp.usage.prompt_tokens, 60)
                self.assertEqual(resp.usage.completion_tokens, 19)
                self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 14)
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
                self.assertEqual(
                    [t.function.name for t in seen_turn_reqs[0].tools],
                    ["web_search", "web_fetch"],
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_chat_completions_streaming_remaps_indices_and_counts_usage_once(
        self,
    ):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)

                def checking_convert(req, raw):
                    for msg in req.messages:
                        msg.model_dump()
                    return SimpleNamespace(), req

                chat._convert_to_internal_request = checking_convert

                def _sse(
                    chunk_id: str, delta: dict, finish_reason=None, usage=None
                ) -> str:
                    payload = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "x",
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                    if usage is not None:
                        payload["usage"] = usage
                    return f"data: {json.dumps(payload)}\n\n"

                turn_streams = [
                    [
                        _sse(
                            "c1",
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_ws",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": json.dumps(
                                                {"query": "sglang"}
                                            ),
                                        },
                                    }
                                ],
                            },
                            usage={"prompt_tokens": 10, "completion_tokens": 2},
                        ),
                        _sse(
                            "c1",
                            {},
                            finish_reason="tool_calls",
                            usage={"prompt_tokens": 10, "completion_tokens": 5},
                        ),
                        "data: [DONE]\n\n",
                    ],
                    [
                        _sse("c2", {"role": "assistant", "content": "Grounded "}),
                        _sse("c2", {"content": "answer."}),
                        _sse(
                            "c2",
                            {},
                            finish_reason="stop",
                            usage={"prompt_tokens": 25, "completion_tokens": 7},
                        ),
                        "data: [DONE]\n\n",
                    ],
                ]

                def fake_stream(adapted, processed, raw, wire=None):
                    chunks = turn_streams.pop(0)

                    async def _gen():
                        for c in chunks:
                            yield c

                    return _gen()

                chat._generate_chat_stream = fake_stream

                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Search sglang"}],
                    web_search_options={},
                    stream=True,
                    stream_options={"include_usage": True},
                )
                streaming_resp = await chat.handle_request(req, None)
                frames = []
                async for item in streaming_resp.body_iterator:
                    frames.append(item.decode() if isinstance(item, bytes) else item)

                self.assertEqual(frames[-1], "data: [DONE]\n\n")
                self.assertEqual(
                    sum(1 for f in frames if f.strip() == "data: [DONE]"), 1
                )
                content = ""
                final_usage = None
                for f in frames:
                    if not f.startswith("data: ") or f.strip() == "data: [DONE]":
                        continue
                    obj = json.loads(f[6:])
                    if obj.get("usage"):
                        final_usage = obj["usage"]
                    if obj.get("choices"):
                        delta = obj["choices"][0]["delta"]
                        self.assertNotIn("tool_calls", delta)
                        content += delta.get("content") or ""
                self.assertEqual(content, "Grounded answer.")
                # Terminal usage per turn only: 10+25=35 prompt, 5+7=12 completion.
                self.assertEqual(final_usage["prompt_tokens"], 35)
                self.assertEqual(final_usage["completion_tokens"], 12)
                self.assertEqual([p for p, _ in seen], ["/v1/search"])

                # Mixed builtin (index 0) + client tool (index 1): client call must
                # be remapped to index 0 and builtin must NOT execute.
                before_calls = len(seen)
                turn_streams.append(
                    [
                        _sse(
                            "c3",
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_ws_2",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": '{"query":"x"}',
                                        },
                                    },
                                    {
                                        "index": 1,
                                        "id": "call_user_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"SF"}',
                                        },
                                    },
                                ],
                            },
                        ),
                        _sse("c3", {}, finish_reason="tool_calls"),
                        "data: [DONE]\n\n",
                    ]
                )
                mixed_req = ChatCompletionRequest(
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
                )
                mixed_resp = await chat.handle_request(mixed_req, None)
                seen_tc = []
                async for item in mixed_resp.body_iterator:
                    line = item.decode() if isinstance(item, bytes) else item
                    if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                        continue
                    obj = json.loads(line[6:])
                    if obj.get("choices"):
                        seen_tc.extend(obj["choices"][0]["delta"].get("tool_calls", []))
                self.assertEqual(len(seen_tc), 1)
                self.assertEqual(seen_tc[0]["index"], 0)
                self.assertEqual(seen_tc[0]["function"]["name"], "get_weather")
                self.assertEqual(len(seen), before_calls)
            finally:
                await client.close()
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    sys.exit(unittest.main())
