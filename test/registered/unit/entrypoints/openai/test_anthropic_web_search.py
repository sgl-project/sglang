# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from types import SimpleNamespace

import pytest
from anthropic.types import ServerToolUseBlock as SdkServerToolUseBlock
from anthropic.types import WebFetchToolResultBlock as SdkWebFetchToolResultBlock
from anthropic.types import WebSearchToolResultBlock as SdkWebSearchToolResultBlock
from fastapi import HTTPException
from test_chat_web_search import mock_search_backend
from utils import make_serving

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
from sglang.srt.entrypoints.search.base import SearchClientError
from sglang.srt.entrypoints.search.web_tools import extract_anthropic_web_tool_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}
FETCH_TOOL = {"type": "web_fetch_20250910", "name": "web_fetch"}

# Each emitted block is validated against the model the official SDK parses it
# with, so a field it requires (``encrypted_content``) or an error code outside
# its enum fails here rather than in a caller's client.
SDK_BLOCK_MODELS = {
    "server_tool_use": SdkServerToolUseBlock,
    "web_search_tool_result": SdkWebSearchToolResultBlock,
    "web_fetch_tool_result": SdkWebFetchToolResultBlock,
}


async def _connected() -> bool:
    return False


RAW_REQUEST = SimpleNamespace(is_disconnected=_connected)


class _RateLimitedBackend:
    async def search(self, *args, **kwargs):
        raise SearchClientError("Epochal search failed", status_code=429)


def _request(**overrides) -> AnthropicMessagesRequest:
    payload = {
        "model": "x",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Check SGLang"}],
        "tools": [SEARCH_TOOL, FETCH_TOOL],
    }
    payload.update(overrides)
    return AnthropicMessagesRequest.model_validate(payload)


def _turn(*, content=None, calls=(), prompt=10, completion=5) -> ChatCompletionResponse:
    """One generation turn's response, calling tools or answering."""
    tool_calls = [
        ToolCall(id=call_id, function=FunctionResponse(name=name, arguments=arguments))
        for call_id, name, arguments in calls
    ]
    return ChatCompletionResponse(
        id="chatcmpl-x",
        model="x",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(
                    role="assistant", content=content, tool_calls=tool_calls or None
                ),
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


def _serving(backend, turns):
    """An /v1/messages handler answering from ``turns``, plus the turn requests."""
    base = make_serving(model_type="qwen2")
    chat = OpenAIServingChat(base.tokenizer_manager, base.template_manager)
    chat.web_search_backend = backend
    chat.tool_call_parser = "qwen"
    turn_requests = []

    def convert(request, raw_request):
        # Every message a turn appends must still be one the template can dump.
        for message in request.messages:
            message.model_dump()
        turn_requests.append(request)
        return SimpleNamespace(rid="rid-anthropic-web"), request

    async def respond(adapted, processed, raw_request, wire=None):
        return turns.pop(0)

    chat._convert_to_internal_request = convert
    chat._chat_completion_response = respond
    return AnthropicServing(chat), turn_requests


def _blocks(payload: dict) -> list[dict]:
    content = payload["content"]
    for block in content:
        model = SDK_BLOCK_MODELS.get(block["type"])
        if model is not None:
            model.model_validate(block)
    return content


async def _sse_events(response) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        async for chunk in response.body_iterator
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


class TestAnthropicWebToolConfig(unittest.TestCase):
    def test_declaring_only_search_leaves_fetch_undeclared(self):
        config = extract_anthropic_web_tool_config(
            _request(tools=[SEARCH_TOOL]).tools, set()
        )
        self.assertEqual(config.search_tool_name, "web_search")
        self.assertIsNone(config.fetch_tool_name)

    def test_per_tool_limits_become_one_request_budget(self):
        tools = [
            {
                **SEARCH_TOOL,
                "max_uses": 2,
                "allowed_domains": ["docs.sglang.io"],
                "blocked_domains": ["blocked.example"],
            },
            {**FETCH_TOOL, "max_uses": 3, "max_content_tokens": 100},
        ]
        config = extract_anthropic_web_tool_config(
            _request(tools=tools).tools, {"web_search"}
        )
        self.assertEqual(config.max_calls, 5)
        # The caller already owns the name, so the built-in takes another.
        self.assertEqual(config.search_tool_name, "__sglang_web_search")
        self.assertEqual(config.blocked_domains, ["blocked.example"])
        # A fetch declared without an allowlist stays inside the search one.
        self.assertEqual(config.allowed_domains_for("fetch"), ["docs.sglang.io"])
        self.assertEqual(config.fetch_char_limit, 400)


class TestAnthropicMessagesWebTools(unittest.IsolatedAsyncioTestCase):
    async def test_search_then_fetch_then_answer(self):
        async with mock_search_backend() as (client, seen):
            serving, _ = _serving(
                client,
                [
                    _turn(calls=[("srvtoolu_1", "web_search", '{"query": "sglang"}')]),
                    _turn(
                        calls=[
                            (
                                "srvtoolu_2",
                                "web_fetch",
                                '{"url": "https://docs.sglang.io/web-search"}',
                            )
                        ],
                        prompt=20,
                        completion=6,
                    ),
                    _turn(content="Grounded answer.", prompt=30, completion=7),
                ],
            )

            response = await serving.handle_messages(_request(), RAW_REQUEST)

            payload = json.loads(response.body)
            content = _blocks(payload)
            self.assertEqual(
                [block["type"] for block in content],
                [
                    "server_tool_use",
                    "web_search_tool_result",
                    "server_tool_use",
                    "web_fetch_tool_result",
                    "text",
                ],
            )
            self.assertEqual(content[0]["input"], {"query": "sglang"})
            self.assertEqual(
                content[1]["content"][0]["url"], "https://docs.sglang.io/web-search"
            )
            self.assertEqual(content[2]["name"], "web_fetch")
            self.assertEqual(
                content[3]["content"]["content"]["source"]["data"],
                "Full page body: built-in web_search and web_fetch.",
            )
            self.assertEqual(content[4]["text"], "Grounded answer.")
            self.assertEqual(payload["stop_reason"], "end_turn")
            self.assertEqual(
                payload["usage"], {"input_tokens": 60, "output_tokens": 18}
            )
            self.assertEqual([path for path, _ in seen], ["/v1/search", "/v1/fetch"])

            # Replaying the blocks keeps the answer and drops the server's work.
            replayed = serving._convert_to_chat_completion_request(
                _request(
                    tools=[],
                    messages=[
                        {"role": "user", "content": "Check SGLang"},
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": "Summarize that."},
                    ],
                )
            )
            self.assertEqual(
                [message.content for message in replayed.messages],
                ["Check SGLang", "Grounded answer.", "Summarize that."],
            )

    async def test_streaming_reports_each_block_once(self):
        async with mock_search_backend() as (client, seen):
            serving, _ = _serving(
                client,
                [
                    _turn(calls=[("srvtoolu_1", "web_search", '{"query": "sglang"}')]),
                    _turn(content="Grounded answer.", prompt=20, completion=6),
                ],
            )

            response = await serving.handle_messages(
                _request(stream=True, tools=[SEARCH_TOOL]), RAW_REQUEST
            )

            events = await _sse_events(response)
            self.assertEqual(events[0]["type"], "message_start")
            self.assertEqual(events[-1]["type"], "message_stop")
            self.assertEqual(
                [
                    event["content_block"]["type"]
                    for event in events
                    if event["type"] == "content_block_start"
                ],
                ["server_tool_use", "web_search_tool_result", "text"],
            )
            call_start, call_delta = events[1], events[2]
            self.assertEqual(call_start["content_block"]["input"], {})
            self.assertEqual(
                json.loads(call_delta["delta"]["partial_json"]), {"query": "sglang"}
            )
            self.assertEqual(
                len([e for e in events if e["type"] == "content_block_stop"]), 3
            )
            message_delta = next(e for e in events if e["type"] == "message_delta")
            self.assertEqual(message_delta["delta"]["stop_reason"], "end_turn")
            self.assertEqual(message_delta["usage"]["output_tokens"], 11)
            self.assertEqual([path for path, _ in seen], ["/v1/search"])

    async def test_search_alone_never_fetches(self):
        async with mock_search_backend() as (client, seen):
            serving, turn_requests = _serving(
                client,
                [
                    _turn(calls=[("srvtoolu_1", "web_search", '{"query": "sglang"}')]),
                    _turn(content="Grounded answer."),
                ],
            )

            response = await serving.handle_messages(
                _request(tools=[{**SEARCH_TOOL, "max_uses": 1}]), RAW_REQUEST
            )

            self.assertEqual(
                [tool.function.name for tool in turn_requests[0].tools], ["web_search"]
            )
            self.assertEqual([path for path, _ in seen], ["/v1/search"])
            self.assertNotIn(
                "web_fetch_tool_result",
                [block["type"] for block in json.loads(response.body)["content"]],
            )

    async def test_a_suppressed_call_ends_the_turn_on_the_budget_it_had_left(self):
        """A wrap-up turn that only calls the server's own tools is over: it
        carries no tool_use block, so its stop reason is not ``tool_use``."""
        async with mock_search_backend() as (client, seen):
            serving, turn_requests = _serving(
                client,
                [
                    _turn(calls=[("srvtoolu_1", "web_search", '{"query": "a"}')]),
                    _turn(
                        calls=[("srvtoolu_2", "web_search", '{"query": "b"}')],
                        completion=6,
                    ),
                ],
            )

            response = await serving.handle_messages(
                _request(tools=[{**SEARCH_TOOL, "max_uses": 1}], max_tokens=50),
                RAW_REQUEST,
            )

            payload = json.loads(response.body)
            self.assertEqual(payload["stop_reason"], "end_turn")
            self.assertEqual(
                [block["type"] for block in payload["content"]],
                ["server_tool_use", "web_search_tool_result"],
            )
            # The wrap-up turn runs on what the first turn left of max_tokens.
            self.assertEqual(turn_requests[1].max_completion_tokens, 45)
            self.assertEqual([path for path, _ in seen], ["/v1/search"])

    async def test_a_failed_call_reports_the_code_its_result_block_takes(self):
        serving, _ = _serving(
            _RateLimitedBackend(),
            [
                _turn(
                    calls=[
                        ("srvtoolu_1", "web_search", '{"query": "a"}'),
                        ("srvtoolu_2", "web_search", "{}"),
                        ("srvtoolu_3", "web_search", '{"query": "c"}'),
                    ]
                ),
                _turn(content="Search was rate-limited."),
            ],
        )

        response = await serving.handle_messages(
            _request(tools=[{**SEARCH_TOOL, "max_uses": 2}]), RAW_REQUEST
        )

        payload = json.loads(response.body)
        self.assertEqual(
            [
                block["content"]["error_code"]
                for block in _blocks(payload)
                if block["type"] == "web_search_tool_result"
            ],
            ["too_many_requests", "invalid_tool_input", "max_uses_exceeded"],
        )

    async def test_a_first_turn_failure_is_an_http_error_not_an_event(self):
        """Nothing is on the wire before the first turn answers, so a streaming
        request that fails there keeps the upstream status and type."""
        serving, _ = _serving(_RateLimitedBackend(), [])
        chat = serving.openai_serving_chat

        async def reject(adapted, processed, raw_request, wire=None):
            return chat.create_error_response(
                "context length exceeded", err_type="invalid_request_error"
            )

        chat._chat_completion_response = reject

        response = await serving.handle_messages(_request(stream=True), RAW_REQUEST)

        self.assertEqual(response.status_code, 400)
        error = json.loads(response.body)["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("context length exceeded", error["message"])

    async def test_each_tool_spends_only_the_uses_it_was_given(self):
        """One budget per tool: a second search is refused while the request's
        shared cap of two still has room for the fetch it declared."""
        async with mock_search_backend() as (client, seen):
            serving, _ = _serving(
                client,
                [
                    _turn(
                        calls=[
                            ("srvtoolu_1", "web_search", '{"query": "a"}'),
                            ("srvtoolu_2", "web_search", '{"query": "b"}'),
                        ]
                    ),
                    _turn(content="Grounded answer."),
                ],
            )

            response = await serving.handle_messages(
                _request(
                    tools=[
                        {**SEARCH_TOOL, "max_uses": 1},
                        {**FETCH_TOOL, "max_uses": 1},
                    ]
                ),
                RAW_REQUEST,
            )

            results = [
                block["content"]
                for block in _blocks(json.loads(response.body))
                if block["type"] == "web_search_tool_result"
            ]
            self.assertEqual([path for path, _ in seen], ["/v1/search"])
            self.assertIsInstance(results[0], list)
            self.assertEqual(results[1]["error_code"], "max_uses_exceeded")

    async def test_a_broken_call_is_logged_without_its_arguments(self):
        """A web_fetch URL carries a query, and a signed one its token."""
        async with mock_search_backend() as (client, _):
            serving, _ = _serving(
                client,
                [
                    _turn(
                        calls=[
                            ("srvtoolu_1", "web_fetch", '"https://host/p?sig=s3cr3t"')
                        ]
                    ),
                    _turn(content="Could not read that page."),
                ],
            )

            with self.assertLogs(
                "sglang.srt.entrypoints.anthropic.serving", level="WARNING"
            ) as logs:
                await serving.handle_messages(_request(), RAW_REQUEST)

            logged = "\n".join(logs.output)
            self.assertNotIn("s3cr3t", logged)
            self.assertNotIn("host/p", logged)
            self.assertIn("rid-anthropic-web", logged)

    async def test_an_overloaded_engine_keeps_its_status(self):
        """A full queue is 503, not an internal error, streaming or not."""
        serving, _ = _serving(None, [])

        async def overloaded(adapted, processed, raw_request, wire=None):
            raise HTTPException(status_code=503, detail="The server is overloaded")

        serving.openai_serving_chat.web_search_backend = _RateLimitedBackend()
        serving.openai_serving_chat._chat_completion_response = overloaded

        for stream in (False, True):
            response = await serving.handle_messages(
                _request(stream=stream), RAW_REQUEST
            )
            self.assertEqual(response.status_code, 503)
            # The status and type are the engine's; a 5xx detail stays internal.
            self.assertEqual(
                json.loads(response.body)["error"],
                {"type": "overloaded_error", "message": "Internal server error"},
            )

    async def test_a_request_the_server_cannot_serve_is_rejected(self):
        serving, _ = _serving(None, [])

        response = await serving.handle_messages(_request(), RAW_REQUEST)

        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "SGLANG_WEB_SEARCH_PROVIDER", json.loads(response.body)["error"]["message"]
        )
        # tool_choice "none" asks for no tool at all, so none is validated.
        chat_request = serving._convert_to_chat_completion_request(
            _request(tool_choice={"type": "none"})
        )
        self.assertIsNone(chat_request._web_tools)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
