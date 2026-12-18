# SPDX-License-Identifier: Apache-2.0
"""Anthropic Messages ``web_search`` / ``web_fetch``: the server-side tool loop."""

import json
import sys
import unittest
from types import SimpleNamespace

import pytest
from anthropic.types import ServerToolUseBlock as SdkServerToolUseBlock
from anthropic.types import WebFetchToolResultBlock as SdkWebFetchToolResultBlock
from anthropic.types import WebSearchToolResultBlock as SdkWebSearchToolResultBlock
from fastapi import HTTPException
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
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DOC_URL = "https://docs.sglang.io/web-search"
SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}
FETCH_TOOL = {"type": "web_fetch_20250910", "name": "web_fetch"}
OVERLOADED = HTTPException(status_code=503, detail="The server is overloaded")
RAW_REQUEST = SimpleNamespace(is_disconnected=lambda: _connected(), headers={})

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


class FakeBackend:
    """The configured SearchClient, recording what the loop asked it for; the
    query ``rate-limited`` is the one the provider refuses.

    The real client over HTTP is covered by test_native_web_search.py.
    """

    def __init__(self):
        self.calls: list[str] = []

    async def search(self, query, **kwargs):
        if query == "rate-limited":
            raise SearchClientError("Epochal search failed", status_code=429)
        self.calls.append(f"search {query}")
        return {"results": [{"title": "SGLang Docs", "url": DOC_URL}]}

    async def contents(self, urls):
        self.calls.append(f"fetch {urls[0]}")
        page = {"url": urls[0], "final_url": urls[0], "title": "SGLang Docs"}
        return {"results": [page | {"text": "Full page body."}]}


def _call(call_id: str, name: str, raw_arguments: str) -> ToolCall:
    return ToolCall(
        id=call_id, function=FunctionResponse(name=name, arguments=raw_arguments)
    )


def _turn(*, content=None, calls=(), prompt=10, completion=5) -> ChatCompletionResponse:
    """One generation turn's response, calling tools or answering."""
    message = ChatMessage(role="assistant", content=content, tool_calls=list(calls))
    return ChatCompletionResponse(
        id="chatcmpl-x",
        model="x",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=message,
                finish_reason="tool_calls" if calls else "stop",
            )
        ],
        usage=UsageInfo(prompt_tokens=prompt, completion_tokens=completion),
    )


def _serving(turns, backend=None):
    """An /v1/messages handler answering from ``turns``, plus the turn requests.

    A turn that is an exception is raised the way the engine raises it.
    """
    base = make_serving(model_type="qwen2")
    chat = OpenAIServingChat(base.tokenizer_manager, base.template_manager)
    chat.web_search_backend = backend
    chat.tool_call_parser = "qwen"
    # The model's own template renders the replayed tool results, as on chat.
    chat.template_manager.chat_template_name = None
    turn_requests = []

    def convert(request, raw_request):
        # Every message a turn appends must still be one the template can dump.
        for message in request.messages:
            message.model_dump()
        turn_requests.append(request)
        return SimpleNamespace(rid=request.rid, received_time=None), request

    async def respond(adapted, processed, raw_request, wire=None):
        turn = turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    chat._convert_to_internal_request = convert
    chat._chat_completion_response = respond
    return AnthropicServing(chat), turn_requests


def _request(**overrides) -> AnthropicMessagesRequest:
    payload = {
        "model": "x",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Check SGLang"}],
        "tools": [SEARCH_TOOL, FETCH_TOOL],
    }
    payload.update(overrides)
    return AnthropicMessagesRequest.model_validate(payload)


def _blocks(response) -> list[dict]:
    content = json.loads(response.body)["content"]
    for block in content:
        model = SDK_BLOCK_MODELS.get(block["type"])
        if model is not None:
            model.model_validate(block)
    return content


async def _events(response) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        async for chunk in response.body_iterator
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ]


class TestAnthropicWebTools(unittest.IsolatedAsyncioTestCase):
    async def test_search_then_fetch_then_answer(self):
        backend = FakeBackend()
        serving, _ = _serving(
            [
                _turn(calls=[_call("srvtoolu_1", "web_search", '{"query": "sglang"}')]),
                _turn(
                    calls=[_call("srvtoolu_2", "web_fetch", f'{{"url": "{DOC_URL}"}}')],
                    prompt=20,
                    completion=6,
                ),
                _turn(content="Grounded answer.", prompt=30, completion=7),
            ],
            backend,
        )

        response = await serving.handle_messages(_request(), RAW_REQUEST)

        content = _blocks(response)
        self.assertEqual(
            [block["type"] for block in content],
            ["server_tool_use"]
            + ["web_search_tool_result", "server_tool_use"]
            + ["web_fetch_tool_result", "text"],
        )
        self.assertEqual(content[0]["input"], {"query": "sglang"})
        self.assertEqual(content[1]["content"][0]["url"], DOC_URL)
        self.assertEqual(
            content[3]["content"]["content"]["source"]["data"], "Full page body."
        )
        self.assertEqual(content[4]["text"], "Grounded answer.")
        self.assertEqual(backend.calls, ["search sglang", f"fetch {DOC_URL}"])
        payload = json.loads(response.body)
        self.assertEqual(payload["stop_reason"], "end_turn")
        # Every turn the answer took is summed, the server's own among them.
        self.assertEqual(payload["usage"], {"input_tokens": 60, "output_tokens": 18})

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

    async def test_streaming_frames_each_block_once(self):
        serving, _ = _serving(
            [
                _turn(calls=[_call("srvtoolu_1", "web_search", '{"query": "sglang"}')]),
                _turn(content="Grounded answer.", prompt=20, completion=6),
            ],
            FakeBackend(),
        )

        response = await serving.handle_messages(
            _request(stream=True, tools=[SEARCH_TOOL]), RAW_REQUEST
        )

        events = await _events(response)
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-1]["type"], "message_stop")
        self.assertEqual(
            [e["content_block"]["type"] for e in events if "content_block" in e],
            ["server_tool_use", "web_search_tool_result", "text"],
        )
        # A call opens empty and its arguments arrive as one input_json delta.
        self.assertEqual(events[1]["content_block"]["input"], {})
        self.assertEqual(
            json.loads(events[2]["delta"]["partial_json"]), {"query": "sglang"}
        )
        self.assertEqual(sum(e["type"] == "content_block_stop" for e in events), 3)
        delta = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(delta["delta"]["stop_reason"], "end_turn")
        self.assertEqual(delta["usage"]["output_tokens"], 11)

    async def test_each_tool_spends_only_the_uses_it_was_given(self):
        """One budget per tool: a third search is refused while the request's
        shared cap of four still has room for the fetch it declared."""
        tools = [
            {**SEARCH_TOOL, "max_uses": 2},
            {**FETCH_TOOL, "max_uses": 2, "max_content_tokens": 100},
        ]
        config = extract_anthropic_web_tool_config(
            _request(tools=tools).tools, {"web_search"}
        )
        # The caller already owns the name, so the built-in takes another;
        # max_content_tokens becomes the character cap the fetch truncates to.
        self.assertEqual(config.search_tool_name, "__sglang_web_search")
        self.assertEqual((config.max_calls, config.max_fetch_chars), (4, 400))
        backend = FakeBackend()
        serving, turn_requests = _serving(
            [
                _turn(
                    calls=[
                        _call("srvtoolu_1", "web_search", '{"query": "sglang"}'),
                        _call("srvtoolu_2", "web_search", '{"query": "rate-limited"}'),
                        _call("srvtoolu_3", "web_search", "{}"),
                    ]
                ),
                _turn(content="Grounded answer."),
            ],
            backend,
        )

        response = await serving.handle_messages(_request(tools=tools), RAW_REQUEST)

        self.assertEqual(
            [tool.function.name for tool in turn_requests[0].tools],
            ["web_search", "web_fetch"],
        )
        self.assertEqual(backend.calls, ["search sglang"])
        results = [
            block["content"]
            for block in _blocks(response)
            if block["type"] == "web_search_tool_result"
        ]
        self.assertIsInstance(results[0], list)
        self.assertEqual(
            [result["error_code"] for result in results[1:]],
            ["too_many_requests", "max_uses_exceeded"],
        )

    async def test_the_operator_cap_ends_the_answer_on_a_wrap_up_turn(self):
        """A wrap-up turn that only calls the server's own tools is over: it
        carries no tool_use block, so its stop reason is not ``tool_use``."""
        serving, turn_requests = _serving(
            [
                _turn(calls=[_call("srvtoolu_1", "web_search", '{"query": "a"}')]),
                _turn(
                    calls=[_call("srvtoolu_2", "web_search", '{"query": "b"}')],
                    completion=6,
                ),
            ],
            FakeBackend(),
        )

        # The operator's cap bounds the request below the max_uses it asked for.
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            response = await serving.handle_messages(
                _request(tools=[{**SEARCH_TOOL, "max_uses": 5}], max_tokens=50),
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

    async def test_a_broken_call_is_logged_without_its_arguments(self):
        """A web_fetch URL carries a query, and a signed one its token."""
        serving, _ = _serving(
            [
                _turn(
                    calls=[_call("srvtoolu_1", "web_fetch", '"https://host/p?sig=s"')]
                ),
                _turn(content="Could not read that page."),
            ],
            FakeBackend(),
        )

        with self.assertLogs(
            "sglang.srt.entrypoints.anthropic.serving", level="WARNING"
        ) as logs:
            response = await serving.handle_messages(_request(), RAW_REQUEST)

        logged = "\n".join(logs.output)
        self.assertNotIn("sig=s", logged)
        self.assertNotIn("host/p", logged)
        self.assertIn("rid=", logged)
        self.assertEqual(_blocks(response)[0]["input"], {})

    async def test_a_failed_turn_keeps_the_status_the_engine_gave_it(self):
        """A full queue is 503, not an internal error, on either path; a stream
        already on the wire reports it as an error event instead."""
        error_body = {"type": "overloaded_error", "message": "Internal server error"}

        for stream in (False, True):
            serving, _ = _serving([OVERLOADED], FakeBackend())
            response = await serving.handle_messages(
                _request(stream=stream), RAW_REQUEST
            )
            self.assertEqual(response.status_code, 503)
            # The status and type are the engine's; a 5xx detail stays internal.
            self.assertEqual(json.loads(response.body)["error"], error_body)

        serving, _ = _serving(
            [_turn(calls=[_call("1", "web_search", '{"query": "a"}')]), OVERLOADED],
            FakeBackend(),
        )
        response = await serving.handle_messages(_request(stream=True), RAW_REQUEST)

        events = await _events(response)
        self.assertEqual(events[-2]["error"], error_body)
        self.assertEqual(events[-1]["type"], "message_stop")

        # A server with no provider rejects the request before it generates.
        serving, _ = _serving([])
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
