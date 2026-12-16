# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest

import pytest
from test_chat_web_search import mock_search_backend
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
    ResponsesResponse,
)
from sglang.srt.entrypoints.search.web_tools import (
    WebToolConfig,
    extract_responses_web_tool_config,
)
from sglang.srt.environ import envs
from sglang.srt.parser.beam import BeamReasoningDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SEARCH_CALL = '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang"}}\n</tool_call>'
FETCH_CALL = '<tool_call>\n{"name": "web_fetch", "arguments": {"url": "https://docs.sglang.io/web-search"}}\n</tool_call>'
ANSWER = "SGLang runs web_search and web_fetch on the server."


def _web_serving(backend, *, tool_call_parser="qwen"):
    """A non-Harmony /v1/responses handler, plus the prompts its turns render."""
    serving = make_serving(model_type="qwen2")
    serving.web_search_backend = backend
    serving.tool_call_parser = tool_call_parser
    prompts: list[dict] = []

    def process_messages(chat_request, is_multimodal, output_constrained=False):
        prompts.append(
            {
                "messages": [
                    message.model_dump() if hasattr(message, "model_dump") else message
                    for message in chat_request.messages
                ],
                "tools": [tool.function.name for tool in (chat_request.tools or [])],
                "prompt_tools": [
                    tool["function"]["name"]
                    for tool in (serving._prompt_tools(chat_request) or [])
                ],
            }
        )
        return MessageProcessingResult(
            prompt="",
            prompt_ids=[1, 2, 3],
            image_data=None,
            video_data=None,
            audio_data=None,
            modalities=[],
            stop=[],
            tool_call_constraint=None,
            skip_special_tokens=True,
            require_reasoning=False,
        )

    serving._process_messages = process_messages
    return serving, prompts


def _reply_with(serving, turn_outputs, *, finish_reason="stop", completion_tokens=5):
    """Make each generate_request return the next canned turn output."""

    def fake_generate(adapted_request, raw_request):
        text = turn_outputs.pop(0)

        async def _gen():
            yield {
                "text": text,
                "meta_info": {
                    "prompt_tokens": 10,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "finish_reason": {"type": finish_reason},
                },
            }

        return _gen()

    serving.tokenizer_manager.generate_request.side_effect = fake_generate


def _beam_serving(backend):
    """A beam /v1/responses handler: it renders its own wire form and owns a
    tool adapter, which the built-in web tools must not step on."""
    serving = make_serving(model_type="beam")
    serving.web_search_backend = backend
    serving.reasoning_parser = serving.tool_call_parser = "beam"
    serving._reasoning_detector = BeamReasoningDetector()
    serving.template_manager.chat_template_name = None
    tokenizer = serving.tokenizer_manager.tokenizer
    tokenizer.response_template = None
    tokenizer.init_kwargs = {}
    tokenizer.decode.return_value = "<|start|>assistant"
    serving._apply_jinja_template = lambda request, tools, is_multimodal: (
        MessageProcessingResult(
            prompt="<|start|>assistant",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )
    )
    return serving


def _beam_call(recipient: str, parameter: str, value: str) -> str:
    return (
        f"<|start|>assistant to={recipient}<|channel|>analysis "
        f'<|constrain|>xml<|message|><rfl:parameter name="{parameter}">\n'
        f"{value}\n</rfl:parameter><|call|>"
    )


def _reply_once(serving, raw: str) -> None:
    async def generate(request, *args):
        yield engine_chunk(raw, len(raw), finish=True)

    serving.tokenizer_manager.generate_request = generate


def _web_request(**kwargs) -> ResponsesRequest:
    return ResponsesRequest(
        model="x", input="Does SGLang support web search?", **kwargs
    )


class TestResponsesWebToolConfig(unittest.TestCase):
    def test_search_and_fetch_keep_their_own_allowlists(self):
        request = _web_request(
            tools=[
                {"type": "function", "name": "web_search", "parameters": {}},
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["a.com"]},
                    "search_context_size": "high",
                },
                {"type": "web_fetch", "filters": {"allowed_domains": ["b.com"]}},
            ],
        )
        config = extract_responses_web_tool_config(request.tools, {"web_search"})
        # The caller already took ``web_search``, so the built-in is renamed.
        self.assertNotEqual(config.search_tool_name, "web_search")
        self.assertEqual(config.fetch_tool_name, "web_fetch")
        self.assertEqual(config.allowed_domains, ["a.com"])
        self.assertEqual(config.fetch_allowed_domains, ["b.com"])
        self.assertEqual(config.num_results, 20)

    def test_web_fetch_alone_leaves_search_undeclared(self):
        config = extract_responses_web_tool_config(
            _web_request(tools=[{"type": "web_fetch"}]).tools, set()
        )
        self.assertIsNone(config.search_tool_name)
        self.assertEqual(config.fetch_tool_name, "web_fetch")

    def test_max_tool_calls_zero_is_honored(self):
        config = extract_responses_web_tool_config(
            _web_request(tools=[{"type": "web_search"}]).tools, set(), max_tool_calls=0
        )
        self.assertEqual(config.max_calls, 0)

    def test_client_max_tool_calls_cannot_raise_the_operator_cap(self):
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(1):
            self.assertEqual(WebToolConfig(max_tool_calls=2).max_calls, 1)
            self.assertEqual(WebToolConfig(max_tool_calls=0).max_calls, 0)
            self.assertEqual(WebToolConfig().max_calls, 1)


class TestResponsesWebSearch(unittest.IsolatedAsyncioTestCase):
    async def test_search_then_fetch_then_answer(self):
        async with mock_search_backend() as (client, seen):
            serving, prompts = _web_serving(client)
            _reply_with(serving, [SEARCH_CALL, FETCH_CALL, ANSWER])

            response = await serving.create_responses(
                _web_request(tools=[{"type": "web_search"}])
            )

            self.assertIsInstance(response, ResponsesResponse)
            self.assertEqual(response.status, "completed")
            self.assertEqual(
                [item.type for item in response.output],
                ["web_search_call", "web_search_call", "message"],
            )
            self.assertEqual(response.output[0].action.query, "sglang")
            self.assertEqual(
                response.output[1].action.url, "https://docs.sglang.io/web-search"
            )
            self.assertEqual(response.output[2].content[0].text, ANSWER)
            self.assertEqual([path for path, _ in seen], ["/v1/search", "/v1/fetch"])
            # Each tool result reaches the turn after it.
            self.assertIn(
                "Native web search works", prompts[1]["messages"][-1]["content"]
            )
            self.assertIn("Full page body", prompts[2]["messages"][-1]["content"])
            self.assertEqual(response.usage.prompt_tokens, 30)
            self.assertEqual(response.usage.completion_tokens, 15)

    async def test_streaming_reports_the_search_without_leaking_the_call(self):
        async with mock_search_backend() as (client, _):
            serving, _prompts = _web_serving(client)
            streams = []
            _reply_with(serving, [SEARCH_CALL, ANSWER])
            original = serving.tokenizer_manager.generate_request.side_effect

            def record_stream(adapted_request, raw_request):
                streams.append(adapted_request.stream)
                return original(adapted_request, raw_request)

            serving.tokenizer_manager.generate_request.side_effect = record_stream

            stream = await serving.create_responses(
                _web_request(tools=[{"type": "web_search"}], stream=True)
            )
            events = await collect_stream_events(stream)
            payloads = event_payloads(events)

            # Each turn generates non-streaming, so incremental deltas cannot
            # truncate tool-call markup before it is parsed.
            self.assertEqual(streams, [False, False])
            self.assertEqual(
                event_types(events),
                [
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.web_search_call.in_progress",
                    "response.web_search_call.searching",
                    "response.web_search_call.completed",
                    "response.output_item.done",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_text.delta",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.completed",
                ],
            )
            self.assertEqual(
                [event["sequence_number"] for event in payloads],
                list(range(len(payloads))),
            )
            self.assertNotIn(
                "function_call",
                [
                    event["item"]["type"]
                    for event in payloads
                    if isinstance(event.get("item"), dict)
                ],
            )

    async def test_over_budget_call_is_refused_before_it_is_announced(self):
        async with mock_search_backend() as (client, seen):
            serving, _prompts = _web_serving(client)
            parallel_calls = SEARCH_CALL + FETCH_CALL
            _reply_with(serving, [parallel_calls, ANSWER])

            stream = await serving.create_responses(
                _web_request(
                    tools=[{"type": "web_search"}], max_tool_calls=1, stream=True
                )
            )
            payloads = event_payloads(await collect_stream_events(stream))

            # Only the call inside the budget runs, so only it is announced; the
            # refused one still reports the URL the model asked for.
            searching = [
                event
                for event in payloads
                if event["type"] == "response.web_search_call.searching"
            ]
            self.assertEqual(len(searching), 1)
            self.assertEqual([path for path, _ in seen], ["/v1/search"])
            final = payloads[-1]["response"]
            self.assertEqual(final["status"], "incomplete")
            self.assertIsNone(final["incomplete_details"])
            refused = [
                item
                for item in final["output"]
                if item["type"] == "web_search_call" and item["status"] == "failed"
            ]
            self.assertEqual(
                [item["action"]["url"] for item in refused],
                ["https://docs.sglang.io/web-search"],
            )

    async def test_max_tool_calls_zero_answers_without_the_builtins(self):
        async with mock_search_backend() as (client, seen):
            serving, prompts = _web_serving(client)
            _reply_with(serving, [ANSWER])

            response = await serving.create_responses(
                _web_request(tools=[{"type": "web_search"}], max_tool_calls=0)
            )

            self.assertEqual(response.status, "completed")
            self.assertEqual(serving.tokenizer_manager.generate_request.call_count, 1)
            self.assertEqual(seen, [])
            # The built-ins stay declared so a call to one is parsed and dropped,
            # but the prompt never offers them, so none is invited.
            self.assertEqual(prompts[0]["tools"], ["web_search", "web_fetch"])
            self.assertEqual(prompts[0]["prompt_tools"], [])

    async def test_requests_web_search_cannot_serve_are_rejected(self):
        request = _web_request(tools=[{"type": "web_search"}])
        no_backend = await _web_serving(None)[0].create_responses(request)
        self.assertEqual(no_backend.status_code, 400)
        self.assertIn(
            "SGLANG_WEB_SEARCH_PROVIDER",
            json.loads(no_backend.body)["error"]["message"],
        )

        async with mock_search_backend() as (client, seen):
            no_parser_serving, _ = _web_serving(client, tool_call_parser=None)
            no_parser = await no_parser_serving.create_responses(request)
            self.assertEqual(no_parser.status_code, 400)
            self.assertIn(
                "--tool-call-parser", json.loads(no_parser.body)["error"]["message"]
            )

            serving, _ = _web_serving(client)
            serving.enable_response_store = True
            background = await serving.create_responses(
                _web_request(tools=[{"type": "web_search"}], background=True)
            )
            self.assertEqual(background.status_code, 400)
            self.assertIn("background", json.loads(background.body)["error"]["message"])

            # tool_choice="none" asks for no tool at all, so the built-ins are
            # never offered and a server without a backend still answers.
            declining_serving, _ = _web_serving(None)
            _reply_with(declining_serving, [ANSWER])
            declined = await declining_serving.create_responses(
                _web_request(tools=[{"type": "web_search"}], tool_choice="none")
            )
            self.assertIsInstance(declined, ResponsesResponse)
            self.assertEqual(seen, [])

    async def test_namespaced_client_tool_named_web_search_is_not_intercepted(self):
        """A namespace member's bare name can match a built-in; the server must
        hand that call to the caller instead of running it as its own search."""
        async with mock_search_backend() as (client, seen):
            serving = _beam_serving(client)
            _reply_once(serving, _beam_call("local__web_search", "query", "client"))

            response = await serving.create_responses(
                _web_request(
                    tools=[
                        {
                            "type": "namespace",
                            "name": "local",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "web_search",
                                    "parameters": {"type": "object"},
                                }
                            ],
                        },
                        {"type": "web_search"},
                    ]
                )
            )

            self.assertEqual(seen, [])
            call = response.output[-1]
            self.assertEqual(call.type, "function_call")
            self.assertEqual(call.name, "web_search")
            self.assertEqual(call.model_extra["namespace"], "local")

    async def test_streaming_items_carry_the_tool_adapter_shape(self):
        """The item events and the terminal response must agree: a beam shell
        call is a shell_call in both, never a bash function_call in one."""
        async with mock_search_backend() as (client, _):
            serving = _beam_serving(client)
            _reply_once(serving, _beam_call("bash", "command", "ls"))

            stream = await serving.create_responses(
                _web_request(
                    stream=True,
                    tools=[
                        {"type": "shell", "environment": {"type": "local"}},
                        {"type": "web_search"},
                    ],
                )
            )
            payloads = event_payloads(await collect_stream_events(stream))

            items = [
                (event["type"], event["item"]["type"], event["item"]["id"])
                for event in payloads
                if isinstance(event.get("item"), dict)
                and event["item"]["type"] != "reasoning"
            ]
            self.assertEqual(
                items,
                [
                    ("response.output_item.added", "shell_call", items[0][2]),
                    ("response.output_item.done", "shell_call", items[0][2]),
                ],
            )
            self.assertEqual(
                [
                    (item["type"], item["id"])
                    for item in payloads[-1]["response"]["output"]
                    if item["type"] != "reasoning"
                ],
                [("shell_call", items[0][2])],
            )

    async def test_model_may_be_omitted_when_streaming(self):
        """``model`` is optional, and a stream must not open with HTTP 200 and
        then die building a response body that needs a model name."""
        async with mock_search_backend() as (client, _):
            serving, _prompts = _web_serving(client)
            _reply_with(serving, [ANSWER])

            stream = await serving.create_responses(
                ResponsesRequest(input="q", tools=[{"type": "web_search"}], stream=True)
            )
            payloads = event_payloads(await collect_stream_events(stream))

            self.assertEqual(payloads[-1]["type"], "response.completed")
            self.assertEqual(
                {
                    event["response"]["model"]
                    for event in payloads
                    if "response" in event
                },
                {serving.tokenizer_manager.served_model_name},
            )

    async def test_truncated_turn_does_not_dispatch_its_call(self):
        async with mock_search_backend() as (client, seen):
            serving, _prompts = _web_serving(client)
            _reply_with(serving, [SEARCH_CALL], finish_reason="length")

            response = await serving.create_responses(
                _web_request(tools=[{"type": "web_search"}])
            )

            self.assertEqual(serving.tokenizer_manager.generate_request.call_count, 1)
            self.assertEqual(seen, [])
            self.assertEqual(response.status, "incomplete")
            self.assertEqual(
                [item.type for item in response.output], ["web_search_call"]
            )
            self.assertEqual(response.output[0].status, "failed")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
