from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import unittest
from unittest.mock import Mock, patch

from sglang.srt.entrypoints.openai import serving_ernie55
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_ernie55 import Ernie55ChatEncodingAdapter
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def render_chat(
    messages,
    tools=None,
    *,
    add_generation_prompt=True,
    continue_final_message=False,
    enable_thinking=None,
    reasoning_effort=None,
    options=None,
    response_format=None,
):
    # Same contract as the checkpoint's module-level render_chat: an explicit
    # signature, so any keyword it does not know raises TypeError.
    return [len(messages)]


_THINK_IDS = {"<ernie:think>": 101, "</ernie:think>": 102}


class _ErnieLikeTokenizer:
    def __init__(self):
        self.template_kwargs: list[dict] = []
        self.rendered: list[list[dict]] = []

    def convert_tokens_to_ids(self, tokens):
        return [_THINK_IDS[token] for token in tokens]

    def render_chat(self, conversation, tools=None, **kwargs):
        return render_chat(conversation, tools, **kwargs)

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=False,
        continue_final_message=False,
        tokenize=True,
        return_dict=False,
        **kwargs,
    ):
        self.template_kwargs.append(kwargs)
        self.rendered.append(
            dict(
                messages=conversation,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )
        )
        return render_chat(
            conversation,
            tools,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            **kwargs,
        )


class TestErnie55ChatEncodingAdapter(CustomTestCase):
    def _encode(
        self, *, thinking=False, chat_template_kwargs=None, messages=None, **req
    ):
        messages = messages or [{"role": "user", "content": "hi"}]
        tokenizer = _ErnieLikeTokenizer()
        hooks = Mock()
        hooks.split_assistant_prefix = lambda msgs, request: (
            OpenAIServingChat._handle_last_assistant_message(None, msgs, request)
        )
        adapter = Ernie55ChatEncodingAdapter(tokenizer=tokenizer, chat_hooks=hooks)
        request = ChatCompletionRequest(
            model="ernie",
            messages=messages,
            chat_template_kwargs=chat_template_kwargs,
            **req,
        )
        adapter.encode_messages(
            messages=[dict(m) for m in messages],
            request=request,
            tools=None,
            thinking=thinking,
            image_data=[],
        )
        tokenizer.adapter = adapter
        tokenizer.request = request
        return tokenizer

    def test_template_kwargs_the_renderer_rejects_are_dropped(self):
        """ERNIE's strict Python renderer raises on unknown keywords, such as a
        frontend's DeepSeek-style `thinking`; the client's enable_thinking still
        gets through."""
        forwarded = self._encode(
            thinking=False,
            chat_template_kwargs={"thinking": False, "enable_thinking": False},
        ).template_kwargs[-1]
        self.assertEqual(forwarded, {"enable_thinking": False})

    def test_thinking_toggle_is_left_to_the_template_default(self):
        """The prompt's thinking follows the template's enable_thinking default,
        which the ernie55 reasoning parser also reads, not the handler's
        `thinking` decision."""
        forwarded = self._encode(thinking=False).template_kwargs[-1]
        self.assertNotIn("enable_thinking", forwarded)

    def test_continue_final_message_continues_the_assistant_turn(self):
        """With continue_final_message the renderer continues the trailing
        assistant turn; without it that turn becomes a user turn, as on the Jinja
        path."""
        conversation = [
            {"role": "user", "content": "3+5=?"},
            {"role": "assistant", "content": "The answer is"},
        ]
        rendered = self._encode(
            messages=conversation, continue_final_message=True
        ).rendered[-1]
        self.assertEqual(rendered["messages"][-1]["role"], "assistant")
        self.assertTrue(rendered["continue_final_message"])
        self.assertFalse(rendered["add_generation_prompt"])

        rendered = self._encode(messages=conversation).rendered[-1]
        self.assertEqual(rendered["messages"][-1]["role"], "user")
        self.assertFalse(rendered["continue_final_message"])
        self.assertTrue(rendered["add_generation_prompt"])

    def test_continued_turn_parses_as_answer_only_when_the_adapter_rendered_it(self):
        """The adapter's renderer closes the continued turn's think block, so the
        continuation is answer text; a prompt another renderer built keeps the
        think block as the prefix left it."""
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        conversation = [
            {"role": "user", "content": "3+5=?"},
            {"role": "assistant", "content": "<ernie:think>Let me check"},
        ]
        rendered = self._encode(messages=conversation, continue_final_message=True)
        unrendered = ChatCompletionRequest(
            model="ernie", messages=conversation, continue_final_message=True
        )
        for request, expected in (
            (rendered.request, ("", " the sum")),
            (unrendered, (" the sum", "")),
        ):
            with self.subTest(adapter_rendered=request is rendered.request):
                parser = ReasoningParser(
                    model_type="ernie55", force_reasoning=True, request=request
                )
                result = parser.detector.detect_and_parse(" the sum")
                self.assertEqual((result.reasoning_text, result.normal_text), expected)

    def test_supplied_prompt_ids_decide_whether_reasoning_is_closed(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        start, end = _THINK_IDS["<ernie:think>"], _THINK_IDS["</ernie:think>"]
        adapter = Ernie55ChatEncodingAdapter(
            tokenizer=_ErnieLikeTokenizer(), chat_hooks=Mock()
        )
        conversation = [
            {"role": "user", "content": "3+5=?"},
            {"role": "assistant", "content": "The answer is"},
        ]
        for input_ids, expected in (
            ([1, start, 7, end, 8], ("", " 8")),
            ([1, start, 7, end, 8, start, 9], (" 8", "")),
            ([1, 8], (" 8", "")),
        ):
            with self.subTest(input_ids=input_ids):
                request = ChatCompletionRequest(
                    model="ernie",
                    messages=conversation,
                    input_ids=input_ids,
                    continue_final_message=True,
                )
                self.assertIsNone(adapter.validate_request(request))
                parser = ReasoningParser(
                    model_type="ernie55", force_reasoning=True, request=request
                )
                result = parser.detector.detect_and_parse(" 8")
                self.assertEqual((result.reasoning_text, result.normal_text), expected)

    _SCHEMA_FORMAT = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {"type": "object", "properties": {"n": {"type": "integer"}}},
            "strict": False,
        },
    }

    def test_response_format_reaches_a_renderer_that_takes_it(self):
        """A renderer that states response_format in the prompt receives the
        schema, and the adapter says so, so the handler drops the grammar."""
        tokenizer = self._encode(response_format=self._SCHEMA_FORMAT)
        self.assertTrue(tokenizer.adapter.renders_response_format)
        self.assertEqual(
            tokenizer.template_kwargs[-1]["response_format"], self._SCHEMA_FORMAT
        )

    def test_renderer_without_response_format_keeps_the_grammar(self):
        """A renderer without the response_format keyword does not receive it,
        and the grammar stays on."""
        accepted = frozenset({"add_generation_prompt", "enable_thinking"})
        with patch.object(
            serving_ernie55, "_accepted_render_kwargs", return_value=accepted
        ):
            tokenizer = self._encode(response_format=self._SCHEMA_FORMAT)
        self.assertFalse(tokenizer.adapter.renders_response_format)
        self.assertNotIn("response_format", tokenizer.template_kwargs[-1])

    def test_request_effort_outranks_the_server_default(self):
        """The request's effort outranks a server default effort the handler
        merged into chat_template_kwargs."""
        forwarded = self._encode(
            chat_template_kwargs={"reasoning_effort": "high"},
            reasoning_effort="low",
        ).template_kwargs[-1]
        self.assertEqual(forwarded["reasoning_effort"], "low")


class TestErnie55ChatEncodingSpec(CustomTestCase):
    def test_spec_needs_the_python_renderer(self):
        """A tokenizer without ErnieChatTokenizer's renderer (no
        --trust-remote-code, or a base checkpoint's) keeps the default path."""
        from types import SimpleNamespace

        from sglang.srt.entrypoints.openai.chat_encoding import (
            resolve_chat_encoding_spec,
        )

        hf_config = SimpleNamespace(
            architectures=["Ernie5_5_MoeForCausalLM"], model_type="ernie5_5_moe"
        )
        for tokenizer, spec in (
            (_ErnieLikeTokenizer(), "ernie5_5"),
            (SimpleNamespace(chat_template=None), None),
        ):
            with self.subTest(tokenizer=type(tokenizer).__name__):
                self.assertEqual(
                    resolve_chat_encoding_spec(
                        hf_config=hf_config, tokenizer=tokenizer, tool_call_parser=None
                    ),
                    spec,
                )


if __name__ == "__main__":
    unittest.main()
