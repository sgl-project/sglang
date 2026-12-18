# SPDX-License-Identifier: Apache-2.0
"""Responses API built-in web tools: the server-side search and fetch loop."""

import json
import sys
import unittest

import pytest
from utils import (
    collect_stream_events,
    engine_chunk,
    event_payloads,
    event_types,
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import (
    MessageProcessingResult,
    ResponsesRequest,
)
from sglang.srt.entrypoints.search.web_tools import (
    WebToolConfig,
    extract_responses_web_tool_config,
)
from sglang.srt.environ import envs
from sglang.srt.parser.beam import BeamReasoningDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DOC_URL = "https://docs.sglang.io/web-search"
SEARCH_CALL = '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang"}}\n</tool_call>'
FETCH_CALL = f'<tool_call>\n{{"name": "web_fetch", "arguments": {{"url": "{DOC_URL}"}}}}\n</tool_call>'
ANSWER = "SGLang runs web_search and web_fetch on the server."
WEB_SEARCH_TOOL = {"type": "web_search"}


class FakeBackend:
    """The configured SearchClient, recording what the loop asked it for.

    The real client over HTTP is covered by test_native_web_search.py.
    """

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def search(self, query, **kwargs):
        self.calls.append(("search", query))
        hit = {"title": "Docs", "url": DOC_URL, "summary": "Native web search works"}
        return {"results": [hit]}

    async def contents(self, urls):
        self.calls.append(("fetch", urls[0]))
        page = {"url": urls[0], "final_url": urls[0], "title": "Docs"}
        return {"results": [page | {"text": "Full page body"}]}


def _processed(prompt: str = "", **kwargs) -> MessageProcessingResult:
    return MessageProcessingResult(
        prompt=prompt,
        prompt_ids=[1, 2, 3],
        image_data=None,
        video_data=None,
        audio_data=None,
        modalities=[],
        stop=[],
        **kwargs,
    )


def _web_serving(backend, *, tool_call_parser="qwen"):
    """A non-Harmony /v1/responses handler, plus the prompts its turns render."""
    serving = make_serving(model_type="qwen2")
    serving.web_search_backend = backend
    serving.tool_call_parser = tool_call_parser
    prompts: list[dict] = []

    def process_messages(chat_request, is_multimodal, output_constrained=False):
        prompts.append(
            {
                "last": str(chat_request.messages[-1]),
                "tools": [t.function.name for t in (chat_request.tools or [])],
                "prompt_tools": [
                    t["function"]["name"]
                    for t in (serving._prompt_tools(chat_request) or [])
                ],
            }
        )
        return _processed(tool_call_constraint=None, require_reasoning=False)

    serving._process_messages = process_messages
    return serving, prompts


TURN_META = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "cached_tokens": 0,
    "reasoning_tokens": 0,
    "finish_reason": {"type": "stop"},
}


def _reply_with(serving, turn_outputs):
    """Make each generate_request return the next canned turn output."""

    async def one_turn(text):
        yield {"text": text, "meta_info": TURN_META}

    serving.tokenizer_manager.generate_request.side_effect = lambda adapted, raw: (
        one_turn(turn_outputs.pop(0))
    )


def _beam_serving(backend, recipient: str, parameter: str, value: str):
    """A beam handler answering with one wire-form call. Beam renders its own
    wire form and owns a tool adapter the built-in web tools must not step on."""
    serving = make_serving(model_type="beam")
    serving.web_search_backend = backend
    serving.reasoning_parser = serving.tool_call_parser = "beam"
    serving._reasoning_detector = BeamReasoningDetector()
    serving.template_manager.chat_template_name = None
    tokenizer = serving.tokenizer_manager.tokenizer
    tokenizer.response_template = None
    tokenizer.init_kwargs = {}
    tokenizer.decode.return_value = "<|start|>assistant"
    serving._apply_jinja_template = lambda request, tools, multimodal: _processed(
        "<|start|>assistant"
    )
    raw = (
        f"<|start|>assistant to={recipient}<|channel|>analysis "
        f'<|constrain|>xml<|message|><rfl:parameter name="{parameter}">\n'
        f"{value}\n</rfl:parameter><|call|>"
    )

    async def generate(request, *args):
        yield engine_chunk(raw, len(raw), finish=True)

    serving.tokenizer_manager.generate_request = generate
    return serving


def _web_request(**kwargs) -> ResponsesRequest:
    return ResponsesRequest(
        model="x", input="Does SGLang support web search?", **kwargs
    )


class TestResponsesWebToolConfig(unittest.TestCase):
    def test_each_tool_declaration_keeps_its_own_policy(self):
        tools = [
            {"type": "function", "name": "web_search", "parameters": {}},
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["a.com"]},
                "search_context_size": "high",
            },
            {"type": "web_fetch", "filters": {"allowed_domains": ["b.com"]}},
        ]
        config = extract_responses_web_tool_config(
            _web_request(tools=tools).tools, {"web_search"}
        )
        # The caller already took ``web_search``, so the built-in is renamed.
        self.assertNotEqual(config.search_tool_name, "web_search")
        self.assertEqual(config.fetch_tool_name, "web_fetch")
        self.assertEqual(config.allowed_domains_for("search"), ["a.com"])
        self.assertEqual(config.allowed_domains_for("fetch"), ["b.com"])
        self.assertEqual(config.num_results, 20)
        # web_fetch alone leaves search undeclared, so it is never offered.
        fetch_only = extract_responses_web_tool_config(
            _web_request(tools=[{"type": "web_fetch"}]).tools, set()
        )
        self.assertIsNone(fetch_only.search_tool_name)

    def test_client_max_tool_calls_cannot_raise_the_operator_cap(self):
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            self.assertEqual(WebToolConfig(max_tool_calls=2).max_calls, 1)
            self.assertEqual(WebToolConfig(max_tool_calls=0).max_calls, 0)
            self.assertEqual(WebToolConfig().max_calls, 1)


class TestResponsesWebSearch(unittest.IsolatedAsyncioTestCase):
    async def test_search_then_fetch_then_answer(self):
        backend = FakeBackend()
        serving, prompts = _web_serving(backend)
        _reply_with(serving, [SEARCH_CALL, FETCH_CALL, ANSWER])

        response = await serving.create_responses(_web_request(tools=[WEB_SEARCH_TOOL]))

        self.assertEqual(response.status, "completed")
        self.assertEqual(
            [item.type for item in response.output],
            ["web_search_call", "web_search_call", "message"],
        )
        self.assertEqual(response.output[0].action.query, "sglang")
        self.assertEqual(response.output[1].action.url, DOC_URL)
        self.assertEqual(response.output[2].content[0].text, ANSWER)
        self.assertEqual(backend.calls, [("search", "sglang"), ("fetch", DOC_URL)])
        # Each tool result reaches the turn after it.
        self.assertIn("Native web search works", prompts[1]["last"])
        self.assertIn("Full page body", prompts[2]["last"])
        self.assertEqual(response.usage.prompt_tokens, 30)
        self.assertEqual(response.usage.completion_tokens, 15)

    async def test_streaming_reports_the_search_without_leaking_the_call(self):
        serving, _ = _web_serving(FakeBackend())
        _reply_with(serving, [SEARCH_CALL, ANSWER])
        canned = serving.tokenizer_manager.generate_request.side_effect
        streams = []
        serving.tokenizer_manager.generate_request.side_effect = lambda adapted, raw: (
            streams.append(adapted.stream) or canned(adapted, raw)
        )

        # ``model`` is omitted here too: a stream must not open with HTTP 200
        # and then die building a response body that needs a model name.
        stream = await serving.create_responses(
            ResponsesRequest(input="q", tools=[WEB_SEARCH_TOOL], stream=True)
        )
        events = await collect_stream_events(stream)

        # Each turn generates non-streaming, so incremental deltas cannot
        # truncate tool-call markup before it is parsed.
        self.assertEqual(streams, [False, False])
        self.assertEqual(
            " ".join(t.removeprefix("response.") for t in event_types(events)),
            "created in_progress output_item.added web_search_call.in_progress "
            "web_search_call.searching web_search_call.completed output_item.done "
            "output_item.added content_part.added output_text.delta "
            "output_text.done content_part.done output_item.done completed",
        )
        payloads = event_payloads(events)
        self.assertEqual(
            [event["sequence_number"] for event in payloads], list(range(len(payloads)))
        )
        self.assertEqual(
            {event["response"]["model"] for event in payloads if "response" in event},
            {serving.tokenizer_manager.served_model_name},
        )

    async def test_max_tool_calls_zero_answers_without_the_builtins(self):
        backend = FakeBackend()
        serving, prompts = _web_serving(backend)
        _reply_with(serving, [ANSWER])

        response = await serving.create_responses(
            _web_request(tools=[WEB_SEARCH_TOOL], max_tool_calls=0)
        )

        self.assertEqual(response.status, "completed")
        self.assertEqual(serving.tokenizer_manager.generate_request.call_count, 1)
        self.assertEqual(backend.calls, [])
        # The built-ins stay declared so a call to one is parsed and dropped,
        # but the prompt never offers them, so none is invited.
        self.assertEqual(prompts[0]["tools"], ["web_search", "web_fetch"])
        self.assertEqual(prompts[0]["prompt_tools"], [])

    async def test_unservable_requests_are_rejected_before_any_turn(self):
        request = _web_request(tools=[WEB_SEARCH_TOOL])
        no_backend = await _web_serving(None)[0].create_responses(request)
        no_parser_serving, _ = _web_serving(FakeBackend(), tool_call_parser=None)
        no_parser = await no_parser_serving.create_responses(request)

        self.assertEqual((no_backend.status_code, no_parser.status_code), (400, 400))
        self.assertIn(
            "SGLANG_WEB_SEARCH_PROVIDER",
            json.loads(no_backend.body)["error"]["message"],
        )
        self.assertIn(
            "--tool-call-parser", json.loads(no_parser.body)["error"]["message"]
        )

    async def test_namespaced_client_tool_named_web_search_is_not_intercepted(self):
        """A namespace member's bare name can match a built-in; the server must
        hand that call to the caller instead of running it as its own search."""
        backend = FakeBackend()
        serving = _beam_serving(backend, "local__web_search", "query", "c")
        namespace = {
            "type": "namespace",
            "name": "local",
            "tools": [
                {
                    "type": "function",
                    "name": "web_search",
                    "parameters": {"type": "object"},
                }
            ],
        }

        response = await serving.create_responses(
            _web_request(tools=[namespace, WEB_SEARCH_TOOL])
        )

        self.assertEqual(backend.calls, [])
        call = response.output[-1]
        self.assertEqual((call.type, call.name), ("function_call", "web_search"))
        self.assertEqual(call.model_extra["namespace"], "local")

    async def test_streaming_items_carry_the_tool_adapter_shape(self):
        """The item events and the terminal response must agree: a beam shell
        call is a shell_call in both, never a bash function_call in one."""
        serving = _beam_serving(FakeBackend(), "bash", "command", "ls")
        shell = {"type": "shell", "environment": {"type": "local"}}

        stream = await serving.create_responses(
            _web_request(stream=True, tools=[shell, WEB_SEARCH_TOOL])
        )
        payloads = event_payloads(await collect_stream_events(stream))

        items = [
            (event["type"].removeprefix("response.output_item."), event["item"])
            for event in payloads
            if isinstance(event.get("item"), dict)
            and event["item"]["type"] != "reasoning"
        ]
        call_id = items[0][1]["id"]
        self.assertEqual(
            [(phase, item["type"], item["id"]) for phase, item in items],
            [("added", "shell_call", call_id), ("done", "shell_call", call_id)],
        )
        self.assertEqual(
            [
                (item["type"], item["id"])
                for item in payloads[-1]["response"]["output"]
                if item["type"] != "reasoning"
            ],
            [("shell_call", call_id)],
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
