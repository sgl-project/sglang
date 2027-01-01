"""Kimi-K3 image-placeholder neutralization covers every prompt text channel.

The K3 renderer scans rendered text for ``<|kimi_image_placeholder|>`` and
consumes an image prompt for each occurrence. SGLang's encoder passes tools and
response-format schemas into that renderer, so a literal placeholder in a tool
description or JSON schema must be neutralized just like message content.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_kimi_k3 import (
    KIMI_K3_IMAGE_PLACEHOLDER,
    KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED,
    KimiK3ChatEncodingAdapter,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PLACEHOLDER = KIMI_K3_IMAGE_PLACEHOLDER
_ESCAPED = KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


class TestKimiK3PlaceholderNeutralization(unittest.TestCase):
    def _encode(self, **request_fields):
        tokenizer = Mock()
        tokenizer.chat_template = None
        tokenizer.apply_chat_template.return_value = [1, 2, 3]
        hooks = SimpleNamespace(
            effective_tools=lambda request: list(request.tools or []),
            split_assistant_prefix=lambda messages, request: (messages, None),
            append_assistant_prefix=lambda ids, prefix: ids + [99],
        )
        adapter = KimiK3ChatEncodingAdapter(
            tokenizer=tokenizer,
            hf_config=SimpleNamespace(model_type="kimi_k3"),
            chat_hooks=hooks,
        )
        request = ChatCompletionRequest(model="kimi-k3", **request_fields)
        messages = [message.model_dump() for message in request.messages]
        adapter.encode_messages(
            messages=messages,
            request=request,
            tools=None,
            thinking=False,
            image_data=[],
        )
        return tokenizer.apply_chat_template.call_args

    def _assert_neutralized(self, value):
        text = "\n".join(_strings(value))
        self.assertNotIn(_PLACEHOLDER, text)
        self.assertIn(_ESCAPED, text)

    def test_top_level_tool_schema_is_neutralized(self):
        call = self._encode(
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": f"Use {_PLACEHOLDER} when matching.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": f"Literal {_PLACEHOLDER} is safe.",
                                    "default": _PLACEHOLDER,
                                }
                            },
                        },
                    },
                }
            ],
        )
        self._assert_neutralized(call.kwargs["tools"])

    def test_message_level_tool_schema_is_neutralized(self):
        call = self._encode(
            messages=[
                {
                    "role": "system",
                    "content": "",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "description": f"Use {_PLACEHOLDER} when matching.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "query": {
                                            "type": "string",
                                            "description": _PLACEHOLDER,
                                        }
                                    },
                                },
                            },
                        }
                    ],
                },
                {"role": "user", "content": "hi"},
            ]
        )
        self._assert_neutralized(call.args[0][0]["tools"])

    def test_response_format_schema_is_neutralized(self):
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": f"Echo {_PLACEHOLDER} verbatim.",
                        }
                    },
                },
            },
        }
        for fields in (
            {"response_format": response_format},
            {"chat_template_kwargs": {"response_format": response_format}},
        ):
            with self.subTest(fields=tuple(fields)):
                call = self._encode(
                    messages=[{"role": "user", "content": "hi"}], **fields
                )
                self._assert_neutralized(call.kwargs["response_format"])

    def test_message_text_and_tool_arguments_stay_neutralized(self):
        call = self._encode(
            messages=[
                {"role": "user", "content": f"Literal {_PLACEHOLDER}"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": f"thinking {_PLACEHOLDER}",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": f'{{"query": "{_PLACEHOLDER}"}}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ]
        )
        self._assert_neutralized(call.args[0])


if __name__ == "__main__":
    unittest.main()
