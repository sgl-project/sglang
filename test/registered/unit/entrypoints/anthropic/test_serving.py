import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede imports that may pull in sgl_kernel

import anthropic.types as sdk  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from jinja2 import Environment  # noqa: E402

from sglang.srt.entrypoints.anthropic.protocol import (  # noqa: E402
    AnthropicCountTokensRequest,
    AnthropicMessage,
    AnthropicMessagesRequest,
)
from sglang.srt.entrypoints.anthropic.serving import (  # noqa: E402
    AnthropicServing,
    _native_message,
)
from sglang.srt.entrypoints.openai.protocol import (  # noqa: E402
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from sglang.srt.entrypoints.search.base import SearchClientError  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.parser.template_detection import (  # noqa: E402
    detect_inline_system_support,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _FakeOpenAIServingChat:
    native_reasoning_history = False
    native_tool_loading = False
    web_search_backend = None

    def __init__(self, stream_lines=None, chat_template=None):
        self.stream_lines = stream_lines or []
        self.apply_reasoning_calls: list[bool] = []
        self.tokenizer_manager = SimpleNamespace(
            tokenizer=SimpleNamespace(chat_template=chat_template)
        )
        self.supports_inline_system = detect_inline_system_support(chat_template)

    def supports_native_reasoning_history(self):
        return self.native_reasoning_history

    def _generate_chat_stream(self, adapted_request, processed_request, raw_request):
        async def _gen():
            for line in self.stream_lines:
                yield line

        return _gen()

    def apply_reasoning_enabled(self, chat_request, enabled):
        self.apply_reasoning_calls.append(enabled)

    def wrap_reasoning_history(self, text):
        return f"<think>\n{text}\n</think>"


class _FakeNonStreamingErrorOpenAI:
    """Returns an error response or raises an exception from the OpenAI handler."""

    supports_inline_system = False
    native_tool_loading = False
    web_search_backend = None

    def __init__(self, status_code=400, body=None, content=None, exception=None):
        self._status_code = status_code
        self._body = body
        self._content = content
        self._exception = exception

    def _validate_request(self, chat_request):
        return None

    def _convert_to_internal_request(self, chat_request, raw_request):
        return SimpleNamespace(), chat_request

    async def _chat_completion_response(
        self, adapted_request, processed_request, raw_request
    ):
        if self._exception is not None:
            raise self._exception
        if self._body is not None:
            # Build a response object exposing raw bytes via `.body`.
            return SimpleNamespace(status_code=self._status_code, body=self._body)
        return JSONResponse(
            status_code=self._status_code,
            content=self._content
            or {
                "error": {
                    "type": "invalid_request_error",
                    "message": "context length exceeded",
                }
            },
        )


class _FakeWebSearchChat(_FakeNonStreamingErrorOpenAI):
    """Answers each web tool turn from ``turns`` (an exception is raised the way
    the engine raises it) and doubles as the configured SearchClient."""

    def __init__(self, turns, *, configured=True, kimi_ids=False):
        super().__init__()
        self._turns = list(turns)
        self._kimi_ids = kimi_ids
        self.web_search_backend = self if configured else None
        self.web_calls: list[str] = []
        self.turns_run: list[tuple[bool, int]] = []
        self.turn_messages: list[list] = []

    def _reject_web_search_request(self, chat_request, raw_request):
        return None if self.web_search_backend else JSONResponse({}, status_code=400)

    def _visible_web_tool_call_id(self, request):
        """Kimi-K2 numbers a call over the history; others keep the parser's id."""
        if not self._kimi_ids:
            return None
        return lambda position, name: f"functions.{name}:{position}"

    async def _web_turn(self, request, raw_request, *, adapted_request, **turn):
        self.turns_run.append((turn["allow_builtins"], turn["tokens"].remaining_tokens))
        self.turn_messages.append(list(turn["messages"]))
        return adapted_request, request

    async def _chat_completion_response(self, adapted, processed, raw_request):
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    async def search(self, query, **kwargs):
        if query == "rate-limited":
            raise SearchClientError("rate limited", status_code=429)
        self.web_calls.append(query)
        return {"results": [{"title": "Docs", "url": DOC_URL}]}

    async def contents(self, urls):
        self.web_calls.append(urls[0])
        return {"results": [{"url": urls[0], "title": "Docs", "text": "Page body."}]}


def _chunk(delta=None, *, finish_reason=None, usage=None):
    choices = []
    if delta is not None:
        choices.append({"index": 0, "delta": delta, "finish_reason": finish_reason})
    data = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": choices,
    }
    if usage is not None:
        data["usage"] = usage
    return f"data: {json.dumps(data)}\n\n"


def _tool_chunk(**call):
    return _chunk({"tool_calls": [call]})


def _chat_response(message, *, usage, finish_reason="stop", **metadata):
    return ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-test",
            **metadata,
            "model": "test-model",
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": usage,
        }
    )


DOC_URL = "https://docs.sglang.io/web-search"
_WEB_TOOLS = [
    {"type": "web_search_20250305", "name": "web_search"},
    {"type": "web_fetch_20250910", "name": "web_fetch"},
]
_OVERLOADED = HTTPException(status_code=503, detail="The server is overloaded")


def _web_turn(*calls, content=None, prompt=10):
    """A turn making the ``(name, arguments)`` calls, else answering."""
    tool_calls = [
        {"id": str(i), "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(calls)
    ]
    return _chat_response(
        {"role": "assistant", "content": content, "tool_calls": tool_calls},
        usage={"prompt_tokens": prompt, "completion_tokens": 5},
        finish_reason="tool_calls" if calls else "stop",
    )


def _block_events(events):
    return [
        (event["type"], event.get("content_block", {}).get("type"))
        for event in events
        if event["type"].startswith("content_block")
    ]


async def _collect_anthropic_events(serving, anthropic_request):
    events = []
    async for sse in serving._generate_anthropic_stream(
        adapted_request=object(),
        processed_request=object(),
        anthropic_request=anthropic_request,
        raw_request=object(),
    ):
        for line in sse.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class TestAnthropicServing(unittest.TestCase):
    # Renders system at any position (GLM/Kimi/Qwen3) → can pass through.
    INLINE_SYSTEM_TEMPLATE = (
        "{%- for message in messages %}"
        "{{- message.role }}: {{ message.content }}\n"
        "{%- endfor %}"
    )
    GLM_TOOL_RESULT_TEMPLATE = """
{%- for message in messages if message.role == "tool" -%}
{%- if loop.first -%}<|observation|>{%- endif -%}
{%- if message.content is string -%}
<tool_response>{{ message.content }}</tool_response>
{%- elif message.content.0.type == "tool_reference" -%}
<tool_response><tools>
{%- for reference in message.content -%}
{%- for tool in tools if tool.function.name == reference.name -%}
{{ tool.function.name }}
{%- endfor -%}
{%- endfor -%}
</tools></tool_response>
{%- endif -%}
{%- endfor -%}
"""

    def _serving(self, stream_lines=None, chat_template=None):
        return AnthropicServing(_FakeOpenAIServingChat(stream_lines, chat_template))

    def _stream_events(self, *lines):
        serving = self._serving(list(lines))
        return asyncio.run(
            _collect_anthropic_events(serving, self._anthropic_request())
        )

    def _assert_text_closed_before(self, events, next_type):
        blocks = _block_events(events)
        self.assertEqual(blocks[0], ("content_block_start", "text"))
        stop = next(
            i for i, block in enumerate(blocks) if block == ("content_block_stop", None)
        )
        start = next(
            i
            for i, block in enumerate(blocks)
            if block == ("content_block_start", next_type)
        )
        self.assertLess(stop, start)

    def _anthropic_request(self, **overrides):
        data = {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        }
        data.update(overrides)
        return AnthropicMessagesRequest.model_validate(data)

    def _non_streaming_error(self, serving):
        chat_request = ChatCompletionRequest(
            model="test-model",
            max_tokens=16,
            messages=[{"role": "user", "content": "hello"}],
        )
        anthropic_request = self._anthropic_request(stream=False)
        response = asyncio.run(
            serving._handle_non_streaming(chat_request, anthropic_request, object())
        )
        return response, json.loads(response.body)

    def _non_streaming_exception_response(self, exception):
        serving = AnthropicServing(_FakeNonStreamingErrorOpenAI(exception=exception))
        return asyncio.run(
            serving.handle_messages(self._anthropic_request(stream=False), object())
        )

    def _tool_result_request(self, content, tools=None):
        overrides = {
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": content,
                        }
                    ],
                }
            ],
        }
        if tools is not None:
            overrides["tools"] = tools
        return self._anthropic_request(**overrides)

    def _web_messages(self, turns, *, configured=True, kimi_ids=False, **overrides):
        """/v1/messages with the built-in web tools answered from ``turns``: the
        fake chat, the response, and its JSON body or SSE event payloads."""
        chat = _FakeWebSearchChat(turns, configured=configured, kimi_ids=kimi_ids)
        request = self._anthropic_request(**{"tools": _WEB_TOOLS, **overrides})
        raw = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        async def run():
            response = await AnthropicServing(chat).handle_messages(request, raw)
            if not isinstance(response, StreamingResponse):
                return response, json.loads(response.body)
            return response, [
                json.loads(line[len("data: ") :])
                async for chunk in response.body_iterator
                for line in chunk.splitlines()
                if line.startswith("data: ")
            ]

        return (chat, *asyncio.run(run()))

    def test_messages_preserves_pd_rendezvous_through_native_conversion(self):
        """PD routers inject bootstrap fields into /v1/messages bodies; dropping
        them in the Chat Completions conversion strands the decode request."""
        request = self._anthropic_request(
            bootstrap_host="prefill.internal",
            bootstrap_port=8998,
            bootstrap_room=2**62 + 17,
            routed_dp_rank=3,
            disagg_prefill_dp_rank=2,
        )
        converted = self._serving()._convert_to_chat_completion_request(request)
        self.assertEqual(converted.bootstrap_host, "prefill.internal")
        self.assertEqual(converted.bootstrap_port, 8998)
        self.assertEqual(converted.bootstrap_room, 2**62 + 17)
        self.assertEqual(converted.routed_dp_rank, 3)
        self.assertEqual(converted.disagg_prefill_dp_rank, 2)

    def test_messages_preserves_cache_salt_through_native_conversion(self):
        for stream in (False, True):
            for overrides, expected in (
                ({}, None),
                ({"cache_salt": None}, None),
                ({"cache_salt": ""}, ""),
                ({"cache_salt": "tenant-a"}, "tenant-a"),
                ({"cache_salt": "tenant-b"}, "tenant-b"),
            ):
                with self.subTest(stream=stream, cache_salt=expected):
                    request = self._anthropic_request(stream=stream, **overrides)
                    converted = self._serving()._convert_to_chat_completion_request(
                        request
                    )
                    self.assertEqual(converted.cache_salt, expected)

    def test_stream_closes_tool_block_before_text_delta(self):
        events = self._stream_events(
            _chunk({"role": "assistant", "content": ""}),
            _tool_chunk(
                index=0,
                id="call_1",
                type="function",
                function={"name": "lookup", "arguments": '{"query"'},
            ),
            _tool_chunk(
                index=0, type="function", function={"arguments": ': "sglang"}'}
            ),
            _chunk({"content": "done"}),
            _chunk({}, finish_reason="stop"),
            "data: [DONE]\n\n",
        )
        block_events = _block_events(events)

        self.assertEqual(
            block_events,
            [
                ("content_block_start", "tool_use"),
                ("content_block_delta", None),
                ("content_block_delta", None),
                ("content_block_stop", None),
                ("content_block_start", "text"),
                ("content_block_delta", None),
                ("content_block_stop", None),
            ],
        )

        text_delta = [
            event
            for event in events
            if event["type"] == "content_block_delta"
            and event["delta"].get("type") == "text_delta"
        ][0]
        self.assertEqual(text_delta["index"], 1)

    def test_stream_reasoning_content_uses_thinking_block(self):
        events = self._stream_events(
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"reasoning_content": "think first"}),
            _chunk({"content": "answer"}),
            _chunk({}, finish_reason="stop"),
            "data: [DONE]\n\n",
        )
        content_events = [
            event for event in events if event["type"].startswith("content_block")
        ]

        self.assertEqual(content_events[0]["content_block"]["type"], "thinking")
        # Signature is absent (None and excluded) — never emit empty
        # string, which would fail downstream Anthropic signature verifiers.
        self.assertNotIn("signature", content_events[0]["content_block"])
        self.assertEqual(content_events[1]["delta"]["type"], "thinking_delta")
        self.assertEqual(content_events[1]["delta"]["thinking"], "think first")
        # No empty signature_delta event between thinking_delta and content_block_stop.
        self.assertEqual(content_events[2]["type"], "content_block_stop")
        self.assertEqual(content_events[3]["content_block"]["type"], "text")
        # Confirm no signature_delta event was emitted in the entire stream.
        sig_deltas = [
            event
            for event in events
            if event["type"] == "content_block_delta"
            and event.get("delta", {}).get("type") == "signature_delta"
        ]
        self.assertEqual(sig_deltas, [])

    def test_stream_usage_subtracts_cache_read_and_omits_final_input_tokens(self):
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 0,
            "total_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
        final_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
        events = self._stream_events(
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"content": "hi"}, usage=usage),
            _chunk(usage=final_usage),
            "data: [DONE]\n\n",
        )
        message_start = [event for event in events if event["type"] == "message_start"][
            0
        ]
        message_delta = [event for event in events if event["type"] == "message_delta"][
            0
        ]

        self.assertEqual(message_start["message"]["usage"]["input_tokens"], 6)
        self.assertEqual(
            message_start["message"]["usage"]["cache_read_input_tokens"], 4
        )
        self.assertNotIn("input_tokens", message_delta["usage"])
        self.assertEqual(message_delta["usage"]["output_tokens"], 2)

    def test_non_streaming_usage_subtracts_cache_read_tokens(self):
        response = _chat_response(
            {"role": "assistant", "content": "ok"},
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        )

        anthropic_response = self._serving()._convert_response(response, rid="rid-test")

        self.assertEqual(anthropic_response.usage.input_tokens, 6)
        self.assertEqual(anthropic_response.usage.output_tokens, 2)
        self.assertEqual(anthropic_response.usage.cache_read_input_tokens, 4)

    def test_tool_result_search_result_content_is_flattened(self):
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "content": [
                                    {
                                        "type": "search_result",
                                        "title": "SGLang docs",
                                        "source": "https://docs.sglang.ai",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": "Anthropic API notes",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        tool_message = [
            msg
            for msg in chat_request.model_dump()["messages"]
            if msg["role"] == "tool"
        ][0]

        self.assertIn("SGLang docs", tool_message["content"])
        self.assertIn("https://docs.sglang.ai", tool_message["content"])
        self.assertIn("Anthropic API notes", tool_message["content"])

    def _document_request(self, document):
        return self._anthropic_request(
            messages=[
                {
                    "role": "user",
                    "content": [document, {"type": "text", "text": "Summarize it."}],
                }
            ]
        )

    def _user_text(self, request):
        chat_request = self._serving()._convert_to_chat_completion_request(request)
        content = chat_request.model_dump(exclude_none=True)["messages"][0]["content"]
        if isinstance(content, str):
            return content
        return "\n".join(part["text"] for part in content)

    def test_text_document_is_rendered_before_the_question(self):
        request = self._document_request(
            {
                "type": "document",
                "title": "Release notes",
                "context": "Internal draft",
                "citations": {"enabled": True},
                "cache_control": {"type": "ephemeral"},
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": "The scheduler now batches prefill.",
                },
            }
        )

        text = self._user_text(request)

        self.assertIn("Title: Release notes", text)
        self.assertIn("Context: Internal draft", text)
        self.assertIn("Content: The scheduler now batches prefill.", text)
        self.assertLess(text.index("batches prefill"), text.index("Summarize it."))

    def test_content_document_joins_its_text_blocks(self):
        for content in (
            "first part\nsecond part",
            [
                {"type": "text", "text": "first part"},
                {"type": "text", "text": "second part"},
            ],
        ):
            with self.subTest(content=content):
                request = self._document_request(
                    {
                        "type": "document",
                        "source": {"type": "content", "content": content},
                    }
                )

                self.assertIn(
                    "Content: first part\nsecond part", self._user_text(request)
                )

    def test_tool_result_document_content_is_flattened(self):
        request = self._tool_result_request(
            [
                {
                    "type": "document",
                    "title": "Lookup result",
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": "42 rows matched",
                    },
                }
            ]
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        tool_message = chat_request.model_dump()["messages"][0]

        self.assertEqual(tool_message["role"], "tool")
        self.assertIn("Lookup result", tool_message["content"])
        self.assertIn("42 rows matched", tool_message["content"])

    def test_unreadable_document_sources_become_a_note(self):
        sources = {
            "base64": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": "JVBERi0=",
            },
            "url": {"type": "url", "url": "https://example.com/a.pdf"},
            "file": {"type": "file", "file_id": "file_1"},
        }
        for source_type, source in sources.items():
            with self.subTest(source_type=source_type):
                request = self._document_request(
                    {"type": "document", "title": "Q3 report", "source": source}
                )

                text = self._user_text(request)

                self.assertIn("Title: Q3 report", text)
                self.assertIn(f"cannot read '{source_type}' document sources", text)
                self.assertNotIn("JVBERi0=", text)
                self.assertIn("Summarize it.", text)

    def test_content_document_keeps_images_in_source_order(self):
        image_source = {
            "type": "base64",
            "media_type": "image/png",
            "data": "iVBORw0KGgo=",
        }
        request = self._document_request(
            {
                "type": "document",
                "title": "Chart",
                "source": {
                    "type": "content",
                    "content": [
                        {"type": "image", "source": image_source},
                        {"type": "text", "text": "caption"},
                    ],
                },
            }
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        parts = chat_request.model_dump(exclude_none=True)["messages"][0]["content"]

        self.assertEqual(
            [part["type"] for part in parts], ["text", "image_url", "text", "text"]
        )
        self.assertEqual(parts[0]["text"], "Title: Chart")
        self.assertEqual(
            parts[1]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo="
        )
        self.assertEqual(parts[2]["text"], "caption")

    def test_malformed_or_empty_documents_are_rejected(self):
        sources = {
            "empty text": {"type": "text", "media_type": "text/plain", "data": ""},
            "non-string text": {"type": "text", "data": ["a"]},
            "missing content": {"type": "content"},
            "non-list content": {"type": "content", "content": 5},
            "unknown content block": {
                "type": "content",
                "content": [{"type": "tool_use", "id": "t", "name": "n"}],
            },
            "missing type": {},
        }
        for name, source in sources.items():
            with self.subTest(name):
                request = self._document_request({"type": "document", "source": source})

                with self.assertRaisesRegex(ValueError, "document"):
                    self._serving()._convert_to_chat_completion_request(request)

    def test_document_image_with_unusable_source_is_rejected(self):
        image_sources = {
            "empty base64 data": {"type": "base64", "media_type": "image/png"},
            "non-dict source": "iVBORw0KGgo=",
        }
        for name, image_source in image_sources.items():
            document = {
                "type": "document",
                "title": "Chart",
                "source": {
                    "type": "content",
                    "content": [{"type": "image", "source": image_source}],
                },
            }
            requests = {
                "user message": self._document_request(document),
                "tool result": self._tool_result_request([document]),
            }
            for placement, request in requests.items():
                with self.subTest(name, placement=placement):
                    with self.assertRaisesRegex(ValueError, "document image source"):
                        self._serving()._convert_to_chat_completion_request(request)

    def test_file_image_in_a_document_becomes_a_note(self):
        request = self._document_request(
            {
                "type": "document",
                "source": {
                    "type": "content",
                    "content": [
                        {"type": "text", "text": "caption"},
                        {
                            "type": "image",
                            "source": {"type": "file", "file_id": "file_1"},
                        },
                    ],
                },
            }
        )

        text = self._user_text(request)

        self.assertIn("caption\n[Image not shown", text)
        self.assertIn("Summarize it.", text)

    def test_document_outside_user_content_is_rejected(self):
        document = {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "body"},
        }
        user = {"role": "user", "content": "hello"}
        placements = {
            "top-level system": {"system": [document], "messages": [user]},
            "system message": {
                "messages": [user, {"role": "system", "content": [document]}]
            },
            "assistant message": {
                "messages": [user, {"role": "assistant", "content": [document]}, user]
            },
        }
        for name, overrides in placements.items():
            with self.subTest(name):
                request = self._anthropic_request(**overrides)

                with self.assertRaisesRegex(ValueError, "user messages"):
                    self._serving()._convert_to_chat_completion_request(request)

    def test_native_rendering_receives_document_as_text_and_image_blocks(self):
        image = {
            "type": "image",
            "source": {"type": "url", "url": "https://example.com/a.png"},
        }
        document = {
            "type": "document",
            "title": "Lookup result",
            "source": {
                "type": "content",
                "content": [{"type": "text", "text": "42 rows matched"}, image],
            },
        }
        message = AnthropicMessage.model_validate(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [document],
                    },
                    document,
                ],
            }
        )

        native = _native_message(message)["content"]

        expected = [
            {"type": "text", "text": "Title: Lookup result\nContent: 42 rows matched"},
            image,
        ]
        self.assertEqual(native[0]["content"], expected)
        self.assertEqual(native[1:], expected)

    def test_mixed_tool_reference_content_preserves_part_order(self):
        request = self._tool_result_request(
            [
                {"type": "text", "text": "Tool loaded: Bash"},
                {"type": "tool_reference", "tool_name": "Bash"},
                {"type": "text", "text": "Ready"},
            ]
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        messages = chat_request.model_dump(exclude_none=True)["messages"]

        self.assertEqual([message["role"] for message in messages], ["tool"] * 3)
        self.assertEqual(
            [message["tool_call_id"] for message in messages], ["call_1"] * 3
        )
        self.assertEqual(messages[0]["content"], "Tool loaded: Bash")
        self.assertEqual(
            messages[1]["content"],
            [{"type": "tool_reference", "name": "Bash"}],
        )
        self.assertEqual(messages[2]["content"], "Ready")

    def test_mixed_tool_reference_content_renders_text_and_schema(self):
        template = Environment().from_string(self.GLM_TOOL_RESULT_TEMPLATE)
        request = self._tool_result_request(
            [
                {"type": "text", "text": "Tool loaded: Bash"},
                {"type": "tool_reference", "tool_name": "Bash"},
            ],
            tools=[
                {
                    "name": "Bash",
                    "description": "Run a shell command",
                    "input_schema": {"type": "object", "properties": {}},
                    "defer_loading": True,
                }
            ],
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        payload = chat_request.model_dump(exclude_none=True)
        prompt = template.render(messages=payload["messages"], tools=payload["tools"])

        self.assertIn("<tool_response>Tool loaded: Bash</tool_response>", prompt)
        self.assertIn("<tools>Bash</tools>", prompt)
        self.assertEqual(prompt.count("<|observation|>"), 1)

    def test_reference_only_tool_result_remains_one_message(self):
        request = self._tool_result_request(
            [
                {"type": "tool_reference", "tool_name": "Bash"},
                {"type": "tool_reference", "tool_name": "Read"},
            ]
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)
        messages = chat_request.model_dump(exclude_none=True)["messages"]

        self.assertEqual(len(messages), 1)
        self.assertEqual(
            messages[0]["content"],
            [
                {"type": "tool_reference", "name": "Bash"},
                {"type": "tool_reference", "name": "Read"},
            ],
        )

    def test_tool_addition_fails_where_tools_cannot_load_mid_conversation(self):
        """A tool_addition block must not vanish on a model that cannot render it."""
        request = self._anthropic_request(
            messages=[
                {"role": "user", "content": "hello"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "tool_addition",
                            "tool": {"type": "tool_reference", "name": "Bash"},
                        }
                    ],
                },
            ]
        )

        with self.assertRaisesRegex(ValueError, "tool_addition"):
            self._serving()._convert_to_chat_completion_request(request)

    def test_builtin_web_search_tool_is_declared_to_the_model(self):
        """The server runs web_search itself, so the model is offered the
        built-in tool rather than the schema-less Anthropic declaration."""
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "search sglang"}],
                "tools": [{"name": "web_search", "type": "web_search_20250305"}],
                "tool_choice": {"type": "auto"},
            }
        )

        chat_request = self._serving()._convert_to_chat_completion_request(request)

        self.assertEqual(
            [tool.function.name for tool in chat_request.tools], ["web_search"]
        )
        self.assertEqual(chat_request.tool_choice, "auto")
        self.assertIsNotNone(chat_request._web_tools)

    def test_custom_tool_without_description_matches_openai_path(self):
        """A tool sent without a description converts with none, as
        /v1/chat/completions passes it, not with an empty one."""
        request = self._anthropic_request(
            tools=[
                {"name": "bare", "input_schema": {"type": "object"}},
                {
                    "name": "read",
                    "description": "Read a file",
                    "input_schema": {"type": "object"},
                },
            ],
        )

        bare, read = (
            tool.function.model_dump()
            for tool in self._serving()
            ._convert_to_chat_completion_request(request)
            .tools
        )

        self.assertIsNone(bare["description"])
        self.assertEqual(read["description"], "Read a file")

    def test_custom_tool_without_schema_is_rejected(self):
        # With the discriminated union, an AnthropicCustomTool variant must
        # carry an input_schema. The check fires at request-parse time
        # (Pydantic raises ValidationError, a subclass of ValueError).
        with self.assertRaisesRegex(ValueError, "input_schema"):
            AnthropicMessagesRequest.model_validate(
                {
                    "model": "test-model",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "call a tool"}],
                    "tools": [{"name": "custom_without_schema"}],
                }
            )

    def test_non_streaming_http_exception_4xx_preserves_status_and_message(self):
        for status_code, expected_type in [
            (400, "invalid_request_error"),
            (418, "api_error"),
        ]:
            with self.subTest(status_code=status_code):
                response = self._non_streaming_exception_response(
                    HTTPException(status_code=status_code, detail="Request rejected")
                )
                self.assertEqual(response.status_code, status_code)
                self.assertEqual(
                    json.loads(response.body)["error"],
                    {"type": expected_type, "message": "Request rejected"},
                )

    def test_non_streaming_http_exception_non_str_detail_is_stringified(self):
        response = self._non_streaming_exception_response(
            HTTPException(status_code=400, detail={"message": "Bad request"})
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            json.loads(response.body)["error"],
            {
                "type": "invalid_request_error",
                "message": "{'message': 'Bad request'}",
            },
        )

    # ------------------------------------------------------------------
    # Edge-case coverage added in the review-fix pass
    # ------------------------------------------------------------------

    def test_stream_text_then_tool_use_closes_text_block(self):
        """Text deltas followed by tool_use must close the text block before opening tool_use index."""
        events = self._stream_events(
            _chunk({"role": "assistant", "content": "Hello"}),
            _chunk({"content": " world"}),
            _tool_chunk(
                index=0,
                id="call_1",
                type="function",
                function={"name": "search", "arguments": '{"q":"hello"}'},
            ),
            _chunk({}, finish_reason="tool_calls"),
            "data: [DONE]\n\n",
        )
        self._assert_text_closed_before(events, "tool_use")

    def test_stream_tool_use_without_arguments_is_not_empty_completion(self):
        """A zero-argument tool call is valid content even without input_json_delta."""
        events = self._stream_events(
            _chunk({"role": "assistant", "content": ""}),
            _tool_chunk(
                index=0,
                id="call_1",
                type="function",
                function={"name": "ping", "arguments": ""},
            ),
            _chunk({}, finish_reason="tool_calls"),
            "data: [DONE]\n\n",
        )

        self.assertFalse(any(event["type"] == "error" for event in events))
        tool_start = next(
            event
            for event in events
            if event["type"] == "content_block_start"
            and event["content_block"]["type"] == "tool_use"
        )
        self.assertEqual(tool_start["content_block"]["name"], "ping")
        message_delta = next(
            event for event in events if event["type"] == "message_delta"
        )
        self.assertEqual(message_delta["delta"]["stop_reason"], "tool_use")

    def test_stream_no_usage_chunk_emits_error_event(self):
        """Stream that yields only [DONE] (no content delta) must surface as an error event."""
        events = self._stream_events("data: [DONE]\n\n")
        types = [event["type"] for event in events]
        # Sequence: message_start, error, message_stop
        self.assertEqual(types, ["message_start", "error", "message_stop"])
        error_event = events[1]
        self.assertEqual(error_event["error"]["type"], "api_error")
        self.assertIn("no content", error_event["error"]["message"].lower())

    def test_cache_read_exceeds_prompt_tokens_clamps_to_zero(self):
        """When cached_tokens > prompt_tokens, input_tokens clamps to 0 instead of going negative."""
        usage = {
            "prompt_tokens": 4,
            "completion_tokens": 0,
            "total_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 10},
        }
        events = self._stream_events(
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"content": "ok"}, usage=usage),
            _chunk({}, finish_reason="stop"),
            "data: [DONE]\n\n",
        )
        message_start = next(e for e in events if e["type"] == "message_start")
        usage_out = message_start["message"]["usage"]
        self.assertEqual(usage_out["input_tokens"], 0)
        self.assertEqual(usage_out["cache_read_input_tokens"], 10)

    def test_non_streaming_error_with_non_json_body(self):
        """Non-JSON upstream error body falls back to body[:500] as the message (for 4xx)."""
        serving = AnthropicServing(
            _FakeNonStreamingErrorOpenAI(
                status_code=400,
                body=b"<html>upstream gateway rejected: bad payload</html>",
            )
        )
        response, payload = self._non_streaming_error(serving)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertIn("upstream gateway rejected", payload["error"]["message"])

    def test_non_streaming_error_5xx_scrubs_message(self):
        """5xx errors always return a generic message regardless of upstream payload."""
        for status_code, expected_type in [
            (500, "api_error"),
            (502, "api_error"),
            (503, "overloaded_error"),
            (504, "api_error"),
        ]:
            serving = AnthropicServing(
                _FakeNonStreamingErrorOpenAI(
                    status_code=status_code,
                    body=b'{"error":{"message":"sensitive internals: /opt/secret","type":"internal"}}',
                )
            )
            response, payload = self._non_streaming_error(serving)
            self.assertEqual(
                response.status_code,
                status_code,
                f"status {status_code} should be preserved",
            )
            self.assertEqual(
                payload["error"]["type"],
                expected_type,
                f"status {status_code} should map to {expected_type}",
            )
            self.assertEqual(
                payload["error"]["message"],
                "Internal server error",
                f"status {status_code} must scrub the message; got {payload['error']['message']!r}",
            )

    def test_non_streaming_response_includes_thinking_block(self):
        """When the OpenAI response carries reasoning_content, the Anthropic response has a thinking block first."""
        response = _chat_response(
            {
                "role": "assistant",
                "content": "the answer is 4",
                "reasoning_content": "2 + 2 = 4",
            },
            usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        )
        anthropic_response = self._serving()._convert_response(response, rid="rid-test")
        # thinking block first, then text block
        self.assertEqual(anthropic_response.content[0].type, "thinking")
        self.assertEqual(anthropic_response.content[0].thinking, "2 + 2 = 4")
        self.assertEqual(anthropic_response.content[1].type, "text")
        self.assertEqual(anthropic_response.content[1].text, "the answer is 4")

    def test_request_thinking_disabled_invokes_apply_reasoning_enabled(self):
        """``thinking={"type": "disabled"}`` must flip the reasoning toggle off."""
        serving = self._serving()
        request = self._anthropic_request(thinking={"type": "disabled"}, stream=False)
        serving._convert_to_chat_completion_request(request)
        self.assertEqual(serving.openai_serving_chat.apply_reasoning_calls, [False])

    def test_request_thinking_shape_violations_are_rejected(self):
        """Each SDK thinking variant's field rules (``thinking_config_*_param.py``)."""
        from pydantic import ValidationError

        for thinking, field in [
            ({"type": "enabled", "budget_tokens": 512}, "1024"),
            ({"type": "disabled", "display": "omitted"}, "display"),
            ({"type": "disabled", "budget_tokens": 2048}, "budget_tokens"),
            ({"type": "adaptive", "budget_tokens": 2048}, "budget_tokens"),
        ]:
            with self.subTest(thinking=thinking):
                with self.assertRaises(ValidationError) as ctx:
                    self._anthropic_request(thinking=thinking, stream=False)
                self.assertIn(field, str(ctx.exception))

    def test_request_claude_code_display_updates_is_accepted(self):
        """Claude Code's opening request (beta ``display="updates"`` with
        ``output_config`` and ``context_management``) must not 400."""
        import logging

        serving = self._serving()
        request = self._anthropic_request(
            thinking={"type": "adaptive", "display": "updates"},
            output_config={"effort": "high"},
            context_management={
                "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
            },
            metadata={"user_id": "session"},
            stream=False,
        )
        with self.assertLogs(
            "sglang.srt.entrypoints.anthropic.serving", level=logging.WARNING
        ) as log:
            chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual(serving.openai_serving_chat.apply_reasoning_calls, [True])
        self.assertEqual(chat_request.reasoning_effort, "high")
        self.assertTrue(any("updates" in r for r in log.output))

    def test_request_thinking_unknown_display_is_rejected(self):
        """Only the SDK's display values pass; anything else is a 400."""
        from pydantic import ValidationError

        with self.assertRaises(ValidationError) as ctx:
            self._anthropic_request(
                thinking={"type": "adaptive", "display": "streaming"}, stream=False
            )
        self.assertIn("display", str(ctx.exception))

    def test_request_output_config_xhigh_effort_maps_to_max(self):
        """The OpenAI effort Literal has no ``xhigh``."""
        serving = self._serving()
        request = self._anthropic_request(
            output_config={"effort": "xhigh"}, stream=False
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual(chat_request.reasoning_effort, "max")

    def test_json_output_reaches_sampling_constraints(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer", "enum": [42]}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        request = self._anthropic_request(
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        converted = self._serving()._convert_to_chat_completion_request(request)
        self.assertEqual(
            json.loads(converted.to_sampling_params([], {})["json_schema"]), schema
        )

    def test_invalid_json_output_format_is_rejected(self):
        for output_format in ({"type": "text", "schema": {}}, {"type": "json_schema"}):
            with (
                self.subTest(output_format=output_format),
                self.assertRaises(ValueError),
            ):
                self._anthropic_request(output_config={"format": output_format})

    def test_count_tokens_renders_output_config_like_messages(self):
        rendered = []

        class _CountingOpenAI(_FakeOpenAIServingChat):
            def __init__(self):
                super().__init__()
                self.tokenizer_manager.model_config = SimpleNamespace(
                    is_multimodal=False
                )

            def _process_messages(self, chat_request, is_multimodal):
                rendered.append(chat_request)
                return SimpleNamespace(prompt_ids=[1])

        output_config = {
            "effort": "high",
            "format": {"type": "json_schema", "schema": {"type": "object"}},
        }
        serving = AnthropicServing(_CountingOpenAI())
        asyncio.run(
            serving.handle_count_tokens(
                AnthropicCountTokensRequest(
                    model="test-model",
                    messages=[{"role": "user", "content": "hello"}],
                    output_config=output_config,
                ),
                object(),
            )
        )
        messages = serving._convert_to_chat_completion_request(
            self._anthropic_request(output_config=output_config)
        )
        self.assertIsNotNone(messages.response_format)
        self.assertEqual(
            (rendered[0].response_format, rendered[0].reasoning_effort),
            (messages.response_format, messages.reasoning_effort),
        )

    def _assistant_with_thinking_history(self, serving):
        request = self._anthropic_request(
            stream=False,
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "ponder"},
                        {"type": "text", "text": "hello"},
                    ],
                },
                {"role": "user", "content": "again"},
            ],
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        # ``ChatCompletionRequest.messages`` is a list of Pydantic
        # ChatCompletionMessage*Param instances; access via attributes.
        return next(m for m in chat_request.messages if m.role == "assistant")

    def test_assistant_thinking_history_is_rewrapped_for_chat_template(self):
        """Past-turn thinking blocks get re-emitted via wrap_reasoning_history."""
        serving = self._serving()
        assistant_msg = self._assistant_with_thinking_history(serving)
        content = assistant_msg.content
        # Reasoning history sits in front; the thinking block itself is dropped
        # from the prompt so its text is not duplicated.
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict):
                    texts.append(part.get("text", ""))
                else:
                    texts.append(getattr(part, "text", "") or "")
        else:
            texts = [content]
        joined = "\n".join(texts)
        self.assertIn("<think>", joined)
        self.assertIn("ponder", joined)
        self.assertNotIn("<think>\nponder\n</think>\nponder", joined)

    def test_assistant_thinking_history_uses_native_reasoning_content(self):
        """Channel-framing encoders take thinking history as ``reasoning_content``.

        Splicing the detector's markers into content would nest a reasoning block
        inside the content channel and leave the real one empty, training the
        model to emit raw markers as visible text.
        """

        class _NativeOpenAI(_FakeOpenAIServingChat):
            native_reasoning_history = True

            def wrap_reasoning_history(self, text):
                raise AssertionError("must not rewrap for a native-history encoder")

        serving = AnthropicServing(_NativeOpenAI())
        assistant_msg = self._assistant_with_thinking_history(serving)
        self.assertEqual(assistant_msg.reasoning_content, "ponder")
        self.assertEqual(assistant_msg.content, "hello")

    def test_redacted_thinking_history_is_rejected(self):
        """``redacted_thinking`` cannot be rendered by local parsers."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque"},
                    ],
                },
            ],
        )
        with self.assertRaises(ValueError):
            serving._convert_to_chat_completion_request(request)

    def test_stream_text_then_thinking_closes_text_block(self):
        """Text deltas followed by reasoning_content must close the text block before opening thinking."""
        events = self._stream_events(
            _chunk({"role": "assistant", "content": "Direct"}),
            _chunk({"reasoning_content": "but wait, let me think"}),
            _chunk({}, finish_reason="stop"),
            "data: [DONE]\n\n",
        )
        self._assert_text_closed_before(events, "thinking")

    def test_stream_consecutive_tool_calls_get_separate_blocks(self):
        """Two tool_use calls in sequence must occupy distinct content_block indices."""
        events = self._stream_events(
            _tool_chunk(
                index=0, id="call_a", function={"name": "alpha", "arguments": '{"x":1}'}
            ),
            _tool_chunk(
                index=1, id="call_b", function={"name": "beta", "arguments": '{"y":2}'}
            ),
            _chunk({}, finish_reason="tool_calls"),
            "data: [DONE]\n\n",
        )
        starts = [
            (e["index"], e["content_block"]["name"])
            for e in events
            if e["type"] == "content_block_start"
        ]
        stops = [e["index"] for e in events if e["type"] == "content_block_stop"]
        deltas = [
            (e["index"], e["delta"].get("partial_json"))
            for e in events
            if e["type"] == "content_block_delta"
            and e["delta"].get("type") == "input_json_delta"
        ]
        # Each tool gets its own start, its own stop, and its own
        # argument delta — without the fix, beta's args were appended
        # to alpha's index 0 block.
        self.assertEqual(starts, [(0, "alpha"), (1, "beta")])
        self.assertEqual(stops, [0, 1])
        self.assertEqual(deltas, [(0, '{"x":1}'), (1, '{"y":2}')])

    def test_stream_finish_chunk_with_payload_emits_delta(self):
        """A chunk carrying both finish_reason and content must not drop the content."""
        events = self._stream_events(
            _chunk({"role": "assistant"}),
            _chunk({"content": "last token"}, finish_reason="stop"),
            "data: [DONE]\n\n",
        )
        text_deltas = [
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta"
            and e["delta"].get("type") == "text_delta"
        ]
        self.assertEqual(text_deltas, ["last token"])
        # And stop_reason still travels via message_delta
        message_delta = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(message_delta["delta"]["stop_reason"], "end_turn")

    def test_stream_empty_completion_with_finish_reason_emits_message_delta(self):
        """An empty stream with a finish_reason is a legitimate stop, not api_error."""
        events = self._stream_events(
            _chunk({"role": "assistant"}),
            _chunk({}, finish_reason="length"),
            "data: [DONE]\n\n",
        )
        types = [e["type"] for e in events]
        self.assertIn("message_start", types)
        self.assertIn("message_delta", types)
        self.assertIn("message_stop", types)
        self.assertNotIn("error", types)
        message_delta = next(e for e in events if e["type"] == "message_delta")
        self.assertEqual(message_delta["delta"]["stop_reason"], "max_tokens")

    def test_stream_upstream_error_envelope_is_forwarded(self):
        """OpenAI handler streaming-error JSON must surface real type/message."""
        upstream_error = {
            "error": {
                "object": "error",
                "message": "context length exceeded",
                "type": "BadRequestError",
                "code": 400,
            }
        }
        events = self._stream_events(
            _chunk({"role": "assistant"}),
            f"data: {json.dumps(upstream_error)}\n\n",
        )
        err = next(e for e in events if e["type"] == "error")
        self.assertEqual(err["error"]["type"], "invalid_request_error")
        self.assertEqual(err["error"]["message"], "context length exceeded")
        # message_stop must still close the stream
        self.assertEqual(events[-1]["type"], "message_stop")

    def test_stream_parse_failure_closes_open_content_block(self):
        """Unparsable mid-stream chunk must still close any open content_block."""
        events = self._stream_events(
            _chunk({"role": "assistant", "content": "first"}),
            "data: {not-json\n\n",
        )
        types = [e["type"] for e in events]
        # Sequence: message_start, content_block_start, content_block_delta,
        # content_block_stop, error, message_stop
        self.assertIn("content_block_start", types)
        self.assertEqual(
            types.count("content_block_stop"),
            types.count("content_block_start"),
            f"unbalanced block events: {types}",
        )
        self.assertIn("error", types)
        self.assertEqual(types[-1], "message_stop")

    def test_stream_pre_first_chunk_value_error_emits_envelope(self):
        """ValueError before any chunk must yield a clean Anthropic error sequence."""

        class _RaisingOpenAI(_FakeOpenAIServingChat):
            def _generate_chat_stream(
                self, adapted_request, processed_request, raw_request
            ):
                async def _gen():
                    raise ValueError("tokenization failed")
                    yield  # pragma: no cover

                return _gen()

        serving = AnthropicServing(_RaisingOpenAI())
        events = asyncio.run(
            _collect_anthropic_events(serving, self._anthropic_request())
        )
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "message_start")
        self.assertIn("error", types)
        err = next(e for e in events if e["type"] == "error")
        self.assertEqual(err["error"]["type"], "invalid_request_error")
        self.assertIn("tokenization failed", err["error"]["message"])
        self.assertEqual(types[-1], "message_stop")

    def test_server_tool_only_with_tool_choice_any_raises_400(self):
        """A request whose only tool the backend cannot run (unlike web_search,
        which the server runs itself) cannot honor tool_choice=any."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            tools=[{"type": "computer_20250124", "name": "computer"}],
            tool_choice={"type": "any"},
        )
        with self.assertRaises(ValueError) as ctx:
            serving._convert_to_chat_completion_request(request)
        self.assertIn("tool_choice", str(ctx.exception))

    def test_tool_choice_named_custom_tool_is_resolved(self):
        """tool_choice={type:'tool', name:'X'} where X is a custom tool wires through."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            tools=[
                {
                    "type": "custom",
                    "name": "lookup",
                    "input_schema": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                }
            ],
            tool_choice={"type": "tool", "name": "lookup"},
        )
        # Must not AttributeError: Tool.function is a Pydantic model, not a
        # dict — access must be via .name, never .get("name").
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual(chat_request.tool_choice.type, "function")
        self.assertEqual(chat_request.tool_choice.function.name, "lookup")

    def test_tool_choice_named_unknown_tool_raises_400(self):
        """tool_choice={type:'tool', name:'X'} where X is missing must raise."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            tools=[
                {
                    "type": "custom",
                    "name": "lookup",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            tool_choice={"type": "tool", "name": "nonexistent"},
        )
        with self.assertRaises(ValueError) as ctx:
            serving._convert_to_chat_completion_request(request)
        self.assertIn("nonexistent", str(ctx.exception))

    def test_custom_tool_constraints_are_forwarded(self):
        for tool_fields, tool_choice, expected in (
            ({}, {"type": "auto"}, (False, True)),
            (
                {"strict": True},
                {"type": "auto", "disable_parallel_tool_use": False},
                (True, True),
            ),
            (
                {"strict": False},
                {"type": "auto", "disable_parallel_tool_use": True},
                (False, False),
            ),
        ):
            with self.subTest(tool_fields=tool_fields, tool_choice=tool_choice):
                request = self._anthropic_request(
                    tools=[
                        {
                            "name": "lookup",
                            "input_schema": {"type": "object"},
                            **tool_fields,
                        }
                    ],
                    tool_choice=tool_choice,
                )
                converted = self._serving()._convert_to_chat_completion_request(request)
                self.assertEqual(
                    (converted.tools[0].function.strict, converted.parallel_tool_calls),
                    expected,
                )

    def test_rejected_requests_are_client_errors(self):
        class _RejectingOpenAI(_FakeOpenAIServingChat):
            def __init__(self, error):
                super().__init__()
                self.tokenizer_manager.model_config = SimpleNamespace(
                    is_multimodal=False
                )
                self.error = error

            def _validate_request(self, chat_request):
                return None

            def _convert_to_internal_request(self, chat_request, raw_request):
                raise self.error

            def _process_messages(self, chat_request, is_multimodal):
                raise self.error

        chat_request = ChatCompletionRequest(
            model="test-model",
            max_tokens=16,
            messages=[{"role": "user", "content": "hello"}],
        )
        count_request = AnthropicCountTokensRequest(
            model="test-model", messages=[{"role": "user", "content": "hello"}]
        )
        for error, status, error_type in (
            (ValueError("unsupported tool control"), 400, "invalid_request_error"),
            (RuntimeError("internal failure"), 500, "api_error"),
        ):
            serving = AnthropicServing(_RejectingOpenAI(error))
            routes = {
                "messages": serving._handle_non_streaming(
                    chat_request, self._anthropic_request(stream=False), object()
                ),
                "stream": serving._handle_streaming(
                    chat_request, self._anthropic_request(), object()
                ),
                "count_tokens": serving.handle_count_tokens(count_request, object()),
            }
            for route, handled in routes.items():
                with self.subTest(error=type(error).__name__, route=route):
                    response = asyncio.run(handled)
                    payload = json.loads(response.body)
                    self.assertEqual(
                        (response.status_code, payload["error"]["type"]),
                        (status, error_type),
                    )

    def test_convert_response_non_streaming_empty_content_keeps_block(self):
        """Empty-string completion must still produce a content list of len 1."""
        response = _chat_response(
            {"role": "assistant", "content": ""},
            usage={"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
            object="chat.completion",
            created=0,
        )
        serving = self._serving()
        anthropic_response = serving._convert_response(response, rid="rid-test")
        self.assertEqual(len(anthropic_response.content), 1)
        self.assertEqual(anthropic_response.content[0].type, "text")
        self.assertEqual(anthropic_response.content[0].text, "")

    def test_user_message_text_tool_text_preserves_order(self):
        """User message [text, tool_result, text] must stay user→tool→user on the wire."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_x",
                            "content": "ok",
                        },
                        {"type": "text", "text": "second"},
                    ],
                }
            ],
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        # chat_request.messages items are Pydantic ChatCompletionMessage*Param
        # variants — use attribute access, not subscripts.
        roles = [m.role for m in chat_request.messages]
        self.assertEqual(roles, ["user", "tool", "user"])
        self.assertEqual(chat_request.messages[0].content, "first")
        self.assertEqual(chat_request.messages[2].content, "second")

    def test_empty_text_assistant_turn_preserves_role_alternation(self):
        """Assistant turn with only empty text must NOT vanish from the wire."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            messages=[
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": [{"type": "text", "text": ""}]},
                {"role": "user", "content": "u2"},
            ],
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        roles = [m.role for m in chat_request.messages]
        # Without the fix this collapses to ['user', 'user'] and breaks
        # strict role-alternation chat templates (qwen, llama, mistral).
        self.assertEqual(roles, ["user", "assistant", "user"])

    def test_in_messages_system_attached_in_place_when_template_requires_first(self):
        """When the chat template rejects mid-conversation ``role: "system"``
        (e.g. Qwen's system-first guard), inline system messages are attached
        to the preceding user message instead of being hoisted into the leading
        system block.  This keeps earlier turns identical across requests so the
        prefix cache keeps matching."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Reply with exactly: OK"},
                {"role": "user", "content": "go"},
            ],
        )
        self.assertIsNone(request.system)
        self.assertEqual([m.role for m in request.messages], ["user", "system", "user"])
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual([m.role for m in chat_request.messages], ["user", "user"])
        self.assertIn(
            "<system>Reply with exactly: OK</system>", chat_request.messages[0].content
        )

    def test_in_messages_system_kept_separate_from_top_level_on_merge_path(self):
        """On the merge path, the top-level ``system`` field stays in the leading
        system block while mid-conversation system messages are attached in place
        to the preceding user message."""
        serving = self._serving()
        request = self._anthropic_request(
            stream=False,
            system="You are terse.",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "One word only."},
                {"role": "user", "content": "go"},
            ],
        )
        self.assertEqual(request.system, "You are terse.")
        self.assertEqual([m.role for m in request.messages], ["user", "system", "user"])
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual(
            [m.role for m in chat_request.messages], ["system", "user", "user"]
        )
        self.assertEqual(chat_request.messages[0].content, "You are terse.")
        self.assertIn(
            "<system>One word only.</system>", chat_request.messages[1].content
        )

    def test_in_messages_system_passed_through_when_template_allows_inline(self):
        """When the chat template renders ``role: "system"`` at any position
        (GLM / Kimi / Qwen3), the inline system turn stays at its original
        position — preserving the prefix cache and the request's structure."""
        serving = self._serving(chat_template=self.INLINE_SYSTEM_TEMPLATE)
        self.assertFalse(serving._merge_inline_system)
        request = self._anthropic_request(
            stream=False,
            system="You are terse.",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Reply with exactly: OK"},
                {"role": "user", "content": "go"},
            ],
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual(
            [m.role for m in chat_request.messages],
            ["system", "user", "system", "user"],
        )
        self.assertEqual(chat_request.messages[0].content, "You are terse.")
        self.assertEqual(chat_request.messages[2].content, "Reply with exactly: OK")

    def test_inline_system_support_comes_from_the_prompt_renderer(self):
        """Native encoders have no Jinja template to probe, so Messages must use
        the serving chat's renderer decision instead of hoisting inline system."""
        chat = _FakeOpenAIServingChat(chat_template=None)
        chat.supports_inline_system = True
        serving = AnthropicServing(chat)
        request = self._anthropic_request(
            stream=False,
            system="Stable instructions",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "New instruction"},
                {"role": "user", "content": "go"},
            ],
        )
        converted = serving._convert_to_chat_completion_request(request)
        self.assertEqual(
            [m.role for m in converted.messages],
            ["system", "user", "system", "user"],
        )
        self.assertEqual(converted.messages[0].content, "Stable instructions")

    def test_constructed_message_objects_attached_on_merge_path(self):
        """Requests built programmatically with ``AnthropicMessage`` objects
        (e.g. ``handle_count_tokens``) also get inline system attached in place
        on the merge path."""
        serving = self._serving()
        request = AnthropicMessagesRequest(
            model="m",
            max_tokens=8,
            messages=[
                AnthropicMessage(role="user", content="hi"),
                AnthropicMessage(role="system", content="be terse"),
                AnthropicMessage(role="user", content="go"),
            ],
        )
        self.assertEqual([m.role for m in request.messages], ["user", "system", "user"])
        chat_request = serving._convert_to_chat_completion_request(request)
        self.assertEqual([m.role for m in chat_request.messages], ["user", "user"])
        self.assertIn("<system>be terse</system>", chat_request.messages[0].content)

    def _converted(self, serving, **overrides):
        request = self._anthropic_request(stream=False, **overrides)
        chat_request = serving._convert_to_chat_completion_request(request)
        return [
            m.model_dump(include={"role", "content"}) for m in chat_request.messages
        ]

    def test_inline_system_prefix_cache_stability(self):
        """On the merge path, a request that extends a conversation converts
        to the previous request's messages followed by new ones, so the radix
        cache keeps matching the earlier turns."""
        serving = self._serving()
        turn1 = [
            {"role": "user", "content": "task"},
            {"role": "system", "content": "env"},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
            {"role": "system", "content": "budget: 9"},
        ]
        msgs1 = self._converted(serving, system="top", messages=turn1)
        msgs2 = self._converted(serving, system="top", messages=turn2)
        self.assertEqual(
            msgs1,
            [
                {"role": "system", "content": "top"},
                {"role": "user", "content": "task\n\n<system>env</system>"},
            ],
        )
        self.assertEqual(msgs2[: len(msgs1)], msgs1)
        self.assertEqual(
            msgs2[len(msgs1) :],
            [
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "next\n\n<system>budget: 9</system>"},
            ],
        )

    def test_inline_system_attached_to_tool_result(self):
        """An inline system message after a tool result goes at the end of
        that tool message."""
        serving = self._serving()
        messages = self._converted(
            serving,
            messages=[
                {"role": "user", "content": "call tool"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "fn",
                            "input": {"x": 1},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "result",
                        }
                    ],
                },
                {"role": "system", "content": "new context"},
                {"role": "user", "content": "continue"},
            ],
        )
        self.assertEqual(
            [m["role"] for m in messages], ["user", "assistant", "tool", "user"]
        )
        self.assertEqual(
            messages[2]["content"], "result\n\n<system>new context</system>"
        )

    def test_inline_system_after_assistant_becomes_user_message(self):
        """With no user or tool message right before it, an inline system
        message becomes a user message of its own, in place."""
        serving = self._serving()
        messages = self._converted(
            serving,
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "system", "content": "note"},
                {"role": "user", "content": "next"},
            ],
        )
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "<system>note</system>"},
                {"role": "user", "content": "next"},
            ],
        )

    def test_leading_inline_system_joins_leading_system_message(self):
        """System messages before the first user or assistant message stay in
        the leading system message: nothing renders before them, so they do
        not change how later turns render."""
        serving = self._serving()
        messages = self._converted(
            serving,
            system="top",
            messages=[
                {"role": "system", "content": "context"},
                {"role": "system", "content": "more"},
                {"role": "user", "content": "go"},
                {"role": "system", "content": "late"},
            ],
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "top\ncontext\nmore"},
                {"role": "user", "content": "go\n\n<system>late</system>"},
            ],
        )

    def test_thinking_history_drop_on_missing_detector(self):
        """Replaying a thinking block on a non-reasoning model should not 400."""

        class _NoDetectorOpenAI(_FakeOpenAIServingChat):
            def wrap_reasoning_history(self, text):
                raise ValueError("no reasoning detector is configured")

        serving = AnthropicServing(_NoDetectorOpenAI())
        request = self._anthropic_request(
            stream=False,
            messages=[
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "I think..."}],
                },
                {"role": "user", "content": "follow-up"},
            ],
        )
        # Must convert successfully; the thinking block is silently dropped.
        chat_request = serving._convert_to_chat_completion_request(request)
        roles = [m.role for m in chat_request.messages]
        self.assertIn("user", roles)
        # The assistant turn was rendered (as empty placeholder) so
        # alternation is preserved.
        self.assertIn("assistant", roles)

    def test_stop_reason_content_filter_falls_back_with_warning(self):
        """Unmapped OpenAI finish_reasons default to 'end_turn' + log a warning.

        ``content_filter`` and ``abort`` have no entry in STOP_REASON_MAP
        because Anthropic's ``stop_reason`` Literal (end_turn/max_tokens/
        stop_sequence/tool_use) has no perfect target. The fallback must
        produce a spec-valid stop_reason and a WARNING so operators don't
        silently lose the safety/abort signal.
        """
        import logging

        response = _chat_response(
            {"role": "assistant", "content": "hi"},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            object="chat.completion",
            created=0,
            finish_reason="content_filter",
        )
        serving = self._serving()
        with self.assertLogs(
            "sglang.srt.entrypoints.anthropic.serving", level=logging.WARNING
        ) as log:
            anthropic_response = serving._convert_response(response, rid="rid-test")
        self.assertEqual(anthropic_response.stop_reason, "end_turn")
        self.assertTrue(
            any("content_filter" in rec for rec in log.output),
            f"expected a warning mentioning the unmapped finish_reason: {log.output}",
        )

    def test_stop_sequences_ignore_reasoning_by_default_and_report_stop_sequence(self):
        """Anthropic stop_sequences exempt thinking blocks by default (unless
        thinking is disabled) and map matched stops to stop_reason='stop_sequence'."""
        serving = self._serving()
        req_enabled = self._anthropic_request(
            thinking={"type": "enabled", "budget_tokens": 1024},
            stop_sequences=["STOP"],
            stream=False,
        )
        chat_enabled = serving._convert_to_chat_completion_request(req_enabled)
        self.assertTrue(chat_enabled.ignore_stop_in_reasoning)
        self.assertEqual(chat_enabled.stop, ["STOP"])

        req_disabled = self._anthropic_request(
            thinking={"type": "disabled"},
            stop_sequences=["STOP"],
            stream=False,
        )
        chat_disabled = serving._convert_to_chat_completion_request(req_disabled)
        self.assertFalse(chat_disabled.ignore_stop_in_reasoning)

        response = _chat_response(
            {"role": "assistant", "reasoning_content": "quote STOP", "content": "ok"},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            object="chat.completion",
            created=0,
            finish_reason="stop",
        )
        response.choices[0].matched_stop = "STOP"
        anthropic_response = serving._convert_response(
            response, stop_sequences=["STOP"]
        )
        self.assertEqual(anthropic_response.stop_reason, "stop_sequence")
        self.assertEqual(anthropic_response.stop_sequence, "STOP")

    def test_ergo_stop_excludes_ignored_reasoning_prefix(self):
        """A stop straddling a hidden prefix must not trim the first answer character."""
        from sglang.srt.entrypoints.openai.serving_ergo import ErgoOutputParser

        protocol = SimpleNamespace(
            open_id=7,
            close_id=8,
            reasoning_open_id=1,
            reasoning_close_id=2,
            function_open_id=3,
            function_close_id=4,
        )
        pieces = {5: "a", 6: "bab"}
        tok = SimpleNamespace(
            control_protocol=protocol,
            eos_token_id=8,
            decode=lambda ids: "".join(pieces.get(i, "") for i in ids),
        )
        for separate, expected in ((True, ("a", "b")), (False, ("", "ab"))):
            with self.subTest(separate=separate):
                parser = ErgoOutputParser(
                    tok,
                    starts_in_reasoning=True,
                    parse_tool_calls=False,
                    ignore_stop_in_reasoning=True,
                    separate_reasoning=separate,
                    stop=["ab"],
                )
                out = parser.finish(
                    [5, 2, 6], finish_reason={"type": "stop", "matched": "ab"}
                )
                self.assertEqual((out.reasoning, out.content), expected)

    def test_ergo_adjacent_assistant_tool_use_joins_turn(self):
        from sglang.srt.entrypoints.openai.serving_ergo import ErgoChatEncodingAdapter

        ks = "open close reasoning_open reasoning_close function_open function_close"
        ids_map = dict(zip((f"{k}_id" for k in ks.split()), (99, 100, 1, 2, 3, 4)))
        tok = SimpleNamespace(
            control_protocol=SimpleNamespace(**ids_map),
            encode=lambda s: [s] if s else [],
        )
        kw = dict(tokenizer=tok, reasoning_parser="ergo", tool_call_parser="ergo")
        adp = ErgoChatEncodingAdapter(**kw, chat_hooks=None)

        def _proc(req, _mm):
            ms = [m.model_dump(exclude_none=True) for m in req.messages]
            ids = adp.encode_messages(
                messages=ms, request=req, tools=None, thinking=True, image_data=[]
            )
            return SimpleNamespace(prompt_ids=ids)

        chat = _FakeOpenAIServingChat()
        chat.native_reasoning_history = True
        chat.encoding_adapter, chat._process_messages = adp, _proc
        chat.tokenizer_manager.model_config = SimpleNamespace(is_multimodal=False)
        srv = AnthropicServing(chat)
        tu = lambda i, n: {"type": "tool_use", "id": i, "name": n, "input": {}}
        tr = lambda i, c: {"type": "tool_result", "tool_use_id": i, "content": c}
        tu1, tu2 = tu("c1", "f1"), tu("c2", "f2")
        tr1, tr2 = tr("c1", "r1"), tr("c2", "r2")
        _t = lambda s: {"type": "text", "text": s}
        _th = lambda s: {"type": "thinking", "thinking": s}
        _a = lambda c: {"role": "assistant", "content": c}
        _u = lambda c: {"role": "user", "content": c}
        u = _u("hi")
        adj = [u, _a([tu1]), _a([tu2]), _u([tr2, tr1])]
        post = [u, _a([_t("A"), tu1]), _a("B"), _u([tr1])]
        tail = [u, _a([tu1]), _a([tu2, _t("Z")]), _u([tr1, tr2])]
        mid = [u, _a([_t("T1"), tu1, _t("T2"), tu2, _t("T3")]), _u([tr1, tr2])]
        th_mid = [u, _a([tu1, _th("R2"), _t("T2")]), _u([tr1])]
        th_both = [u, _a([_th("R1"), tu1, _th("R2"), _t("T2")]), _u([tr1])]
        cases = [(adj, {2}, ("r1", "r2")), (post, {2}, ("B", "r1"))]
        cases += [(tail, {2, 3}, ("f2", "Z", "r1", "r2"))]
        cases += [([u, _a("a"), _a("b")], (), None)]
        cases += [(mid, {2, 3}, ("T1", "f1", "T2", "f2", "T3", "r1", "r2"))]
        cases += [(th_mid, {2}, ("f1", "R2", "T2", "r1"))]
        cases += [(th_both, {2}, ("R1", "f1", "R2", "T2", "r1"))]
        for msgs, exp, order in cases:
            ar = self._anthropic_request(messages=msgs)
            req = srv._convert_to_chat_completion_request(ar)
            self.assertEqual(req._joined_assistant_indices, frozenset(exp))
            if order:
                enc = "".join(map(str, _proc(req, False).prompt_ids))
                pos = [enc.index(s) for s in order]
                self.assertEqual(pos, sorted(pos))
        for msgs in (adj, tail, mid, th_mid):
            ct = AnthropicCountTokensRequest(model="m", messages=msgs)
            res = asyncio.run(srv.handle_count_tokens(ct, object()))
            self.assertEqual(res.status_code, 200)

    def test_web_tools_run_between_turns_as_server_blocks(self):
        """Each call the server runs is a server_tool_use plus its result block,
        on either path, and the usage sums every turn."""
        turns = [
            _web_turn(("web_search", {"query": "sglang"})),
            _web_turn(("web_fetch", {"url": DOC_URL}), prompt=20),
            _web_turn(content="Grounded answer.", prompt=30),
        ]
        kinds = ["server_tool_use", "web_search_tool_result", "server_tool_use"]
        kinds += ["web_fetch_tool_result", "text"]
        chat, _, body = self._web_messages(turns, stream=False)
        # The official SDK must parse it: encrypted_content, the error code enum.
        sdk.Message.model_validate(body)
        blocks = body["content"]
        self.assertEqual([block["type"] for block in blocks], kinds)
        self.assertEqual(
            blocks[3]["content"]["content"]["source"]["data"], "Page body."
        )
        self.assertEqual(chat.web_calls, ["sglang", DOC_URL])
        self.assertEqual(body["usage"], {"input_tokens": 60, "output_tokens": 15})
        # Each turn renders the one before it: the model reads the server's own
        # call and its result back out of the prompt, not out of the blocks.
        assistant, result = chat.turn_messages[1][-2:]
        self.assertEqual(assistant.tool_calls[0].function.name, "web_search")
        self.assertIn(DOC_URL, result.content)

        # The caller replays the blocks it was sent; the server's own work is
        # already in no prompt but this request's, so it is dropped on the way in.
        replay = self._serving()._convert_to_chat_completion_request(
            self._anthropic_request(
                stream=False,
                tools=_WEB_TOOLS,
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": blocks},
                    {"role": "user", "content": "and now?"},
                ],
            )
        )
        self.assertEqual(
            [msg.content for msg in replay.messages if msg.role == "assistant"],
            ["Grounded answer."],
        )

        _, _, events = self._web_messages(turns)
        self.assertEqual(
            [e["content_block"]["type"] for e in events if "content_block" in e], kinds
        )
        # A call opens empty and its arguments arrive as one input_json delta.
        self.assertEqual(events[1]["content_block"]["input"], {})
        self.assertEqual(events[2]["delta"]["partial_json"], '{"query": "sglang"}')
        # message_start saw only the first turn, so the totals every client reads
        # off the stream are the ones message_delta carries.
        self.assertEqual(events[-2]["usage"], body["usage"])

    def test_web_tool_budgets_are_spent_before_dispatch(self):
        """A tool spends only its own max_uses, a failed call among them; the
        operator cap bounds their sum, and the turn after it is spent runs no
        web tool, so a stray call there ends the answer rather than awaiting one."""
        searches = [("web_search", {"query": q}) for q in ("a", "rate-limited", "b")]
        fetch = _web_turn(("web_fetch", {"url": DOC_URL}))
        tools = [{**tool, "max_uses": 2} for tool in _WEB_TOOLS]
        with envs.SGLANG_WEB_SEARCH_MAX_CALLS.override(3):
            chat, _, body = self._web_messages(
                [_web_turn(*searches), fetch, fetch], tools=tools, stream=False
            )
        self.assertEqual(chat.web_calls, ["a", DOC_URL])
        self.assertEqual(chat.turns_run, [(True, 16), (True, 11), (False, 6)])
        results = [block["content"] for block in body["content"][1::2]]
        self.assertEqual(results[1]["error_code"], "too_many_requests")
        self.assertEqual(results[2]["error_code"], "max_uses_exceeded")
        self.assertEqual(body["stop_reason"], "end_turn")

    def test_a_web_call_the_server_will_not_run_is_reported_not_dropped(self):
        """A turn that also calls a client tool hands the caller that call and
        reports the web call it never ran; disable_parallel_tool_use runs one
        call per turn, and a turn the engine cut short keeps its own reason."""
        weather = {
            "name": "get_weather",
            "description": "Weather",
            "input_schema": {"type": "object", "properties": {}},
        }
        mixed = _web_turn(("web_search", {"query": "a"}), ("get_weather", {}))
        chat, _, body = self._web_messages(
            [mixed], tools=_WEB_TOOLS + [weather], stream=False, kimi_ids=True
        )
        sdk.Message.model_validate(body)
        self.assertEqual(
            [block["type"] for block in body["content"]],
            ["server_tool_use", "web_search_tool_result", "tool_use"],
        )
        self.assertEqual(body["content"][1]["content"]["error_code"], "unavailable")
        self.assertEqual((chat.web_calls, body["stop_reason"]), ([], "tool_use"))
        # The replayed history holds no web turn, so the id is numbered over it.
        self.assertEqual(body["content"][2]["id"], "functions.get_weather:0")

        cut_short = _web_turn(("get_weather", {}))
        cut_short.choices[0].finish_reason = "length"
        _, _, body = self._web_messages(
            [cut_short], tools=_WEB_TOOLS + [weather], stream=False
        )
        self.assertEqual(body["stop_reason"], "max_tokens")

        searches = [("web_search", {"query": q}) for q in ("a", "b")]
        chat, _, body = self._web_messages(
            [_web_turn(*searches), _web_turn(content="Answer.")],
            stream=False,
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
        self.assertEqual(chat.web_calls, ["a"])
        self.assertEqual(body["content"][3]["content"]["error_code"], "unavailable")

    def test_web_tool_failures_keep_their_status_and_log_no_arguments(self):
        # A web_fetch URL may be signed, so a malformed call logs no arguments.
        turns = [_web_turn(("web_fetch", "https://host/p?sig=s")), _web_turn()]
        with self.assertLogs(level=logging.WARNING) as logs:
            _, _, body = self._web_messages(turns, stream=False)
        self.assertEqual(body["content"][0]["input"], {})
        self.assertNotIn("host/p", "".join(logs.output))
        self.assertIn("rid=", "".join(logs.output))

        # A full queue is 503 on either path; once streaming it is an error event.
        error = {"type": "overloaded_error", "message": "Internal server error"}
        for stream in (False, True):
            _, response, body = self._web_messages([_OVERLOADED], stream=stream)
            self.assertEqual((response.status_code, body["error"]), (503, error))
        search = _web_turn(("web_search", {"query": "a"}))
        _, _, events = self._web_messages([search, _OVERLOADED])
        self.assertEqual(
            [events[-2]["error"], events[-1]["type"]], [error, "message_stop"]
        )

        # A server with no search provider rejects the request before any turn.
        _, response, _ = self._web_messages([], configured=False, stream=False)
        self.assertEqual(response.status_code, 400)


class TestDetectInlineSystemSupport(unittest.TestCase):
    """Chat-template detection for mid-conversation system messages (#28883)."""

    def test_guarded_template_not_supported(self):
        guarded = (
            "{%- for message in messages %}"
            "{%- if message.role == 'system' and not loop.first %}"
            "{{- raise_exception('system must be first') }}"
            "{%- endif %}"
            "{%- endfor %}"
        )
        self.assertFalse(detect_inline_system_support(guarded))

    def test_inline_template_supported(self):
        inline = (
            "{%- for message in messages %}"
            "{{- message.role }}: {{ message.content }}\n"
            "{%- endfor %}"
        )
        self.assertTrue(detect_inline_system_support(inline))

    def test_silent_drop_template_not_supported(self):
        # Renders only the leading system; silently ignores later system turns.
        silent_drop = (
            "{%- if messages[0].role == 'system' %}"
            "{{ messages[0].content }}\n"
            "{%- endif %}"
            "{%- for message in messages %}"
            "{%- if message.role in ('user', 'assistant') %}"
            "{{ message.role }}: {{ message.content }}\n"
            "{%- endif %}"
            "{%- endfor %}"
        )
        self.assertFalse(detect_inline_system_support(silent_drop))

    def test_no_template_not_supported(self):
        self.assertFalse(detect_inline_system_support(None))
        self.assertFalse(detect_inline_system_support(""))


if __name__ == "__main__":
    unittest.main()
