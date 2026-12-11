# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from types import SimpleNamespace

from aiohttp import web
from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionResponse,
    ToolCall,
    UsageInfo,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.search.epochal_client import EpochalClient
from sglang.test.ci.ci_register import register_cpu_ci
from test_chat_web_search import start_mock_search_server
from utils import make_serving

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_turns():
    return [
        ChatCompletionResponse(
            id="chatcmpl-a1",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="srvtoolu_1",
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
            usage=UsageInfo(prompt_tokens=10, completion_tokens=4, total_tokens=14),
        ),
        ChatCompletionResponse(
            id="chatcmpl-a2",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="srvtoolu_2",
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
            usage=UsageInfo(prompt_tokens=20, completion_tokens=5, total_tokens=25),
        ),
        ChatCompletionResponse(
            id="chatcmpl-a3",
            model="x",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content="Grounded answer from web search.",
                    ),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=30, completion_tokens=6, total_tokens=36),
        ),
    ]


class TestAnthropicMessagesWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_anthropic_serving(self, backend):
        base_serving = make_serving(model_type="qwen2")
        chat = OpenAIServingChat(
            base_serving.tokenizer_manager, base_serving.template_manager
        )
        chat.web_search_backend = backend
        chat.tool_call_parser = "qwen"

        def checking_convert(req, raw):
            # Verify turn 2+ messages are real Pydantic models (model_dump works).
            for msg in req.messages:
                msg.model_dump()
            return SimpleNamespace(), req

        chat._convert_to_internal_request = checking_convert
        return chat, AnthropicServing(chat)

    async def test_anthropic_non_streaming_search_fetch_and_replay(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat, anth = self._make_anthropic_serving(client)
                turns = _make_turns()

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turns.pop(0)

                chat._chat_completion_response = fake_chat_resp

                req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 128,
                        "messages": [{"role": "user", "content": "Check SGLang"}],
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search"},
                            {"type": "web_fetch_20250910", "name": "web_fetch"},
                        ],
                    }
                )
                json_resp = await anth.handle_messages(req, None)
                self.assertEqual(json_resp.status_code, 200)
                payload = json.loads(json_resp.body)
                self.assertEqual(
                    [b["type"] for b in payload["content"]],
                    [
                        "server_tool_use",
                        "web_search_tool_result",
                        "server_tool_use",
                        "web_fetch_tool_result",
                        "text",
                    ],
                )
                self.assertEqual(payload["content"][0]["name"], "web_search")
                self.assertEqual(payload["content"][2]["name"], "web_fetch")
                self.assertEqual(
                    payload["content"][4]["text"], "Grounded answer from web search."
                )
                self.assertEqual(payload["stop_reason"], "end_turn")
                self.assertEqual(payload["usage"]["input_tokens"], 60)
                self.assertEqual(payload["usage"]["output_tokens"], 15)
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])

                # Replay of server_tool_use + result blocks succeeds.
                replay_req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 64,
                        "messages": [
                            {"role": "user", "content": "Check SGLang"},
                            {"role": "assistant", "content": payload["content"]},
                            {"role": "user", "content": "Summarize that."},
                        ],
                    }
                )
                chat_replay = anth._convert_to_chat_completion_request(replay_req)
                self.assertEqual(len(chat_replay.messages), 3)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_anthropic_streaming_search_and_fetch(self):
        runner, base_url, seen = await start_mock_search_server()
        try:
            client = EpochalClient("test-key", base_url=base_url)
            try:
                chat, anth = self._make_anthropic_serving(client)
                turns = _make_turns()

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turns.pop(0)

                chat._chat_completion_response = fake_chat_resp

                stream_req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "Check SGLang"}],
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search"},
                        ],
                    }
                )
                stream_resp = await anth.handle_messages(stream_req, None)
                sse_events = []
                async for raw_chunk in stream_resp.body_iterator:
                    chunk = (
                        raw_chunk.decode()
                        if isinstance(raw_chunk, bytes)
                        else raw_chunk
                    )
                    for line in chunk.splitlines():
                        if line.startswith("data: "):
                            sse_events.append(json.loads(line[6:]))

                event_types = [e["type"] for e in sse_events]
                self.assertEqual(event_types[0], "message_start")
                self.assertEqual(event_types[-1], "message_stop")
                started_blocks = [
                    e["content_block"]["type"]
                    for e in sse_events
                    if e["type"] == "content_block_start"
                ]
                self.assertEqual(
                    started_blocks,
                    [
                        "server_tool_use",
                        "web_search_tool_result",
                        "server_tool_use",
                        "web_fetch_tool_result",
                        "text",
                    ],
                )
                delta_event = next(
                    e for e in sse_events if e["type"] == "message_delta"
                )
                self.assertEqual(delta_event["usage"]["input_tokens"], 60)
                self.assertEqual(delta_event["usage"]["output_tokens"], 15)
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_anthropic_per_kind_domains_max_uses_and_429_error_code(self):
        calls_seen = 0

        async def handle_search(request: web.Request):
            nonlocal calls_seen
            calls_seen += 1
            return web.json_response(
                {"error": {"type": "rate_limit_exceeded", "message": "slow down"}},
                status=429,
            )

        app = web.Application()
        app.router.add_post("/v1/search", handle_search)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            client = EpochalClient(base_url=f"http://127.0.0.1:{port}")
            try:
                chat, anth = self._make_anthropic_serving(client)
                req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 128,
                        "messages": [{"role": "user", "content": "Search twice"}],
                        "tools": [
                            {
                                "type": "web_search_20250305",
                                "name": "web_search",
                                "max_uses": 1,
                                "allowed_domains": ["search-only.example"],
                            },
                            {
                                "type": "web_fetch_20250910",
                                "name": "web_fetch",
                                "max_uses": 3,
                                "allowed_domains": ["fetch-only.example"],
                            },
                        ],
                    }
                )
                cfg = anth._extract_web_tool_config(req)
                self.assertEqual(cfg.search_allowed_domains, ["search-only.example"])
                self.assertEqual(cfg.fetch_allowed_domains, ["fetch-only.example"])
                self.assertEqual(cfg.max_search_uses, 1)
                self.assertEqual(cfg.max_fetch_uses, 3)

                turns = [
                    ChatCompletionResponse(
                        id="c1",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="srv_1",
                                            function=FunctionResponse(
                                                name="web_search",
                                                arguments='{"query":"a"}',
                                            ),
                                        ),
                                        ToolCall(
                                            id="srv_2",
                                            function=FunctionResponse(
                                                name="web_search",
                                                arguments='{"query":"b"}',
                                            ),
                                        ),
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=10, completion_tokens=4, total_tokens=14
                        ),
                    ),
                    ChatCompletionResponse(
                        id="c2",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    content="Search was rate-limited.",
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=15, completion_tokens=5, total_tokens=20
                        ),
                    ),
                ]

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turns.pop(0)

                chat._chat_completion_response = fake_chat_resp
                resp = await anth.handle_messages(req, None)
                self.assertEqual(resp.status_code, 200)
                payload = json.loads(resp.body)
                result_blocks = [
                    b
                    for b in payload["content"]
                    if b["type"] == "web_search_tool_result"
                ]
                # First call hit 429 -> too_many_requests; second hit max_uses=1 -> max_uses_exceeded.
                self.assertEqual(calls_seen, 1)
                self.assertEqual(
                    result_blocks[0]["content"]["error_code"], "too_many_requests"
                )
                self.assertEqual(
                    result_blocks[1]["content"]["error_code"], "max_uses_exceeded"
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    sys.exit(unittest.main())
