"""
Unit-tests for OpenAIServingChat -- rewritten to use only the std-lib 'unittest'.
Run with either:
    python tests/test_serving_chat_unit.py -v
or
    python -m unittest discover -s tests -p "test_*unit.py" -v
"""

from sglang.test.test_utils import CustomTestCase, enter_override, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import copy
import gc
import itertools
import json
import sys
import unittest
import uuid
import weakref
from http import HTTPStatus
from typing import Optional
from unittest.mock import Mock, patch

from fastapi import HTTPException, Request
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import models as tokenizer_models
from tokenizers import pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import _compile_jinja_template
from xgrammar import Grammar, StructuralTag
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.chat_encoding_adapters import NativePrompt
from sglang.srt.entrypoints.openai.kimi_k3_wire import (
    GENERATION_STUB_TOKENS,
    KimiK3ChatWire,
)
from sglang.srt.entrypoints.openai.parallel_prompt_encode import encode_prompt_segments
from sglang.srt.entrypoints.openai.protocol import (
    STREAM_DELTA_CONTEXT,
    ChatCompletionRequest,
    DeltaMessage,
    Function,
    FunctionResponse,
    MessageProcessingResult,
    StreamOptions,
    Tool,
    ToolCall,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    normalize_tool_content,
)
from sglang.srt.entrypoints.openai.sse_utils import build_sse_content
from sglang.srt.entrypoints.openai.tool_call_constraint_cache import (
    ToolCallConstraintCache,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimik3_format import TOOLS_CLOSE, TOOLS_OPEN
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import InitialReasoningState
from sglang.srt.parser.jinja_template_utils import (
    jinja_template_may_reorder_tool_results,
)
from sglang.srt.parser.python_chat_template import GLM53, install_python_chat_template
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import (
    GRAMMAR_AFTER_REASONING,
    GRAMMAR_AT_ANSWER,
    GRAMMAR_FROM_START,
    ResponseTemplateReasoningDetector,
    ResponseTemplateToolDetector,
)
from sglang.srt.parser.template_detection import (
    ReasoningToggleConfig,
    detect_reasoning_pattern,
)
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_OFF,
    get_request_answer_frame,
    get_request_reasoning_in_grammar,
    get_request_reasoning_open,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_or_create_event_loop
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=122, suite="base-a-test-cpu")

# Every spec resolve_chat_encoding_spec can return; pinned by the guard below.

_RESPONSE_TEMPLATE = {
    "start_anchor": "<assistant>",
    "fields": {
        "content": {"content": "text"},
        "tool_calls": {
            "open_pattern": r"<call:(?P<name>\w+)>",
            "close": "</call>",
            "content": "json",
            "repeats": True,
            "transform": {
                "type": "function",
                "function": {
                    "name": "{name}",
                    "arguments": "{content}",
                },
            },
        },
    },
}
# Every field is delimited, so the template gives no field to text outside them.
_DELIMITED_RESPONSE_TEMPLATE = {
    "start_anchor": "<assistant>",
    "fields": {
        "thinking": {"open": "<think>", "close": "</think>"},
        "content": {"open": "<answer>", "close": "</answer>"},
        "tool_calls": _RESPONSE_TEMPLATE["fields"]["tool_calls"],
    },
}
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
}


def _user_request(content="Hi?", **options):
    return ChatCompletionRequest(
        model="x", messages=[{"role": "user", "content": content}], **options
    )


def _addition_request():
    return _user_request(
        "What is 2+2?",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add two numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "integer"},
                            "b": {"type": "integer"},
                        },
                        "required": ["a", "b"],
                    },
                },
            }
        ],
    )


def _weather_history_request(follow_up, *, stream):
    return ChatCompletionRequest(
        model="x",
        messages=[
            {"role": "user", "content": "What's the weather today in paris?"},
            {
                "role": "assistant",
                "content": "Let me do some search first.",
                "tool_calls": [
                    {
                        "id": "functions.get_weather:0",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "It's rainy in paris now.",
                "tool_call_id": "functions.get_weather:0",
            },
            {
                "role": "assistant",
                "content": "It's rainy now.",
            },
            {
                "role": "user",
                "content": follow_up,
            },
        ],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        stream=stream,
    )


def _spec_result(index):
    return {
        "text": f"choice-{index}",
        "meta_info": {
            "id": "chatcmpl-spec-test",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "finish_reason": {"type": "stop"},
            "weight_version": "default",
            "spec_accept_rate": 0.5,
            "spec_accept_length": 2.0,
            "spec_cap_length": index + 1.0,
            "spec_block_accept_length": index + 0.5,
            "spec_num_correct_drafts": 1,
            "spec_num_proposed_drafts": 2,
            "spec_verify_ct": 1,
            "spec_correct_drafts_histogram": [0, 1],
            "spec_cap_lens_histogram": [index, 1],
        },
        "index": index,
    }


_TOOL_RESULT_REORDER_TEMPLATE = """
{%- for assistant in messages
    if assistant.role == 'assistant' and assistant.tool_calls -%}
    {%- for tool_call in assistant.tool_calls -%}
        {%- for result in messages
            if result.role == 'tool' and result.tool_call_id == tool_call.id -%}
            {%- for part in result.content -%}
                {%- if part.type == 'text' -%}
                    {{- part.text -}}
                {%- else -%}
                    {{- '<' + part.type + '>' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- endfor -%}
{%- endfor -%}
"""


def _use_chat_encoding(chat: OpenAIServingChat, spec: Optional[str]) -> None:
    chat.chat_encoding_spec = spec
    chat._encoding_adapter = chat._build_chat_encoding_adapter()


class _MockTokenizerManager:
    """Minimal mock that satisfies OpenAIServingChat."""

    def __init__(self):
        self.mm_processor = None
        self.model_config = Mock(
            is_multimodal=False, vocab_size=32000, hf_eos_token_id=set()
        )
        self.server_args = Mock(
            model_path="deepseek-ai/DeepSeek-V4-Flash",
            revision=None,
            enable_cache_report=False,
            tool_call_parser="hermes",
            reasoning_parser=None,
            stream_response_default_include_usage=False,
            default_chat_template_kwargs=None,
            return_input_ids=False,
            return_output_ids=False,
            incremental_streaming_output=False,
            grammar_backend="xgrammar",
        )
        self.model_path = self.server_args.model_path
        # The manager tracks the served name itself; a weight update rewrites it.
        self.served_model_name = "test-model"
        # Stands in for the context's resolved leaves: an override replaces the
        # field's one live value, the seed stays on server_args.
        self._config_overrides = {}

        # Mock hf_config for _resolve_chat_encoding_spec check
        mock_hf_config = Mock()
        mock_hf_config.architectures = ["LlamaForCausalLM"]
        mock_hf_config.to_dict.return_value = {}
        self.model_config.hf_config = mock_hf_config

        self.chat_template_name: Optional[str] = "llama-3"

        # tokenizer stub
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2, 3, 4, 5]
        self.tokenizer.decode.return_value = "Test response"
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1

        # async generator stub for generate_request
        async def _mock_generate():
            yield {
                "text": "Test response",
                "meta_info": {
                    "id": f"chatcmpl-{uuid.uuid4()}",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cached_tokens": 0,
                    "weight_version": "test-version",
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": [(0.1, 1, "Test"), (0.2, 2, "response")],
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.generate_request = Mock(return_value=_mock_generate())
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    def config_value(self, name: str):
        """The value in effect for one config field."""
        if name in self._config_overrides:
            return self._config_overrides[name]
        return getattr(self.server_args, name)


class _MockTemplateManager:
    """Minimal mock for TemplateManager."""

    def __init__(self):
        self.chat_template_name: Optional[str] = "llama-3"
        self.jinja_template_content_format: Optional[str] = None
        self.completion_template_name: Optional[str] = None
        self.reasoning_config = None
        self.force_reasoning = False
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


class TestChatTemplateCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", default_chat_template_kwargs=None),
            role="tokenizer",
        )
        self.tokenizer_manager = _MockTokenizerManager()
        self.chat = OpenAIServingChat(
            self.tokenizer_manager,
            _MockTemplateManager(),
        )
        self.tokenizer_manager.tokenizer.apply_chat_template.return_value = "rendered"
        self.tokenizer_manager.tokenizer.encode.return_value = [11, 12]
        self.tokenizer_manager.tokenizer.decode.return_value = "decoded"
        self.tokenizer_manager.tokenizer.reset_mock()

    def _render(self, **overrides):
        kwargs = {
            "messages": [{"role": "user", "content": "same text prefix"}],
            "tools": None,
            "template_kwargs": {"enable_thinking": False},
            "encode_kwargs": {"add_special_tokens": False},
            "use_cache": True,
        }
        kwargs.update(overrides)
        return self.chat._render_and_encode_chat_template(**kwargs)

    def test_cache_hit_reuses_render_encode_and_returns_an_owned_id_list(self):
        first = self._render()
        first[0].append(99)
        second = self._render()

        self.assertEqual(second, ([11, 12], "decoded"))
        self.tokenizer_manager.tokenizer.apply_chat_template.assert_called_once()
        self.tokenizer_manager.tokenizer.encode.assert_called_once()
        self.tokenizer_manager.tokenizer.decode.assert_called_once()


class TestToolCallConstraintCache(CustomTestCase):
    def test_retained_bytes_stay_bounded_evicting_least_recently_used(self):
        def tag(text):
            return (
                "structural_tag",
                StructuralTag.model_validate(
                    {"format": {"type": "const_string", "value": text}}
                ),
            )

        entry = ToolCallConstraintCache(max_entries=8, max_bytes=1 << 20).put(
            b"k", tag("x" * 1000)
        )
        size = sys.getsizeof(b"k") + sys.getsizeof(entry[1])
        cache = ToolCallConstraintCache(max_entries=8, max_bytes=2 * size)
        for key in (b"a", b"b"):
            cache.put(key, tag("x" * 1000))
        cache.get(b"a")
        cache.put(b"c", tag("x" * 1000))

        self.assertIsNotNone(cache.get(b"a"))
        self.assertIsNone(cache.get(b"b"))
        self.assertIsNotNone(cache.get(b"c"))
        oversized = cache.put(b"d", tag("x" * 4000))
        self.assertIsInstance(oversized[1], str)
        self.assertIsNone(cache.get(b"d"))

    def test_ebnf_constraints_are_cached_and_byte_bounded(self):
        grammar = 'root ::= "' + ("x" * 1000) + '"'
        size = sys.getsizeof(b"k") + sys.getsizeof(grammar)
        for kind in ("ebnf", "full_assistant_ebnf"):
            with self.subTest(kind=kind):
                cache = ToolCallConstraintCache(max_entries=8, max_bytes=size)
                self.assertEqual(cache.put(b"k", (kind, grammar)), (kind, grammar))
                self.assertEqual(cache.get(b"k"), (kind, grammar))
                oversized = (kind, grammar + "x")
                self.assertEqual(cache.put(b"big", oversized), oversized)
                self.assertIsNone(cache.get(b"big"))


class TestPythonChatTemplateSegments(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", default_chat_template_kwargs=None),
            role="tokenizer",
        )
        backend = BackendTokenizer(
            tokenizer_models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", eos_token="<|endoftext|>"
        )
        self.tokenizer.add_tokens(
            ["hello", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>"]
        )
        install_python_chat_template(self.tokenizer, GLM53)
        tokenizer_manager = _MockTokenizerManager()
        tokenizer_manager.tokenizer = self.tokenizer
        template_manager = _MockTemplateManager()
        template_manager.python_chat_template = GLM53
        self.chat = OpenAIServingChat(tokenizer_manager, template_manager)
        self.messages = [{"role": "user", "content": "hello there"}]

    def _render(self, template_kwargs):
        return self.chat._render_and_encode_chat_template(
            self.messages,
            tools=None,
            template_kwargs=template_kwargs,
            encode_kwargs={},
            use_cache=False,
        )[0]

    def test_template_variables_encode_the_rendered_segments(self):
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.encode_prompt_segments",
            wraps=encode_prompt_segments,
        ) as encode:
            ids = self._render({"reasoning_effort": "low"})
            # An apply_chat_template argument goes through apply_chat_template.
            documents_ids = self._render(
                {"reasoning_effort": "low", "documents": [{"title": "t", "text": "x"}]}
            )
        self.assertEqual(encode.call_count, 1)
        rendered = self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="low",
        )
        self.assertEqual(ids, self.tokenizer.encode(rendered))
        self.assertEqual(documents_ids, ids)

    def test_final_assistant_turn_preserves_reasoning(self):
        """A final assistant reply with reasoning used to render as a user turn."""
        self.tokenizer.add_tokens(["<think>", "</think>", "reason", "answer"])
        request = ChatCompletionRequest(
            model="x",
            messages=[
                *self.messages,
                {
                    "role": "assistant",
                    "reasoning_content": "reason",
                    "content": "answer",
                },
            ],
        )
        result = self.chat._apply_jinja_template(request, None, False)
        suffix = self.tokenizer.encode(
            "<|assistant|><think>reason</think>answer<|assistant|><think>"
        )
        self.assertEqual(result.prompt_ids[-len(suffix) :], suffix)


class ServingChatTestCase(CustomTestCase):
    def test_gemma4_text_disables_skipping_special_tokens(self):
        for model_type, skip_special_tokens in (
            ("gemma4_text", False),
            ("gemma4", False),
            ("llama", True),
        ):
            with self.subTest(model_type=model_type):
                self.tm.model_config.hf_config.model_type = model_type
                chat = OpenAIServingChat(self.tm, self.template_manager)
                request = _user_request("Hi", input_ids=[1], skip_special_tokens=True)
                chat._process_messages(request, is_multimodal=False)
                self.assertEqual(request.skip_special_tokens, skip_special_tokens)

    # ------------- common fixtures -------------
    @classmethod
    def setUpClass(cls):
        # The per-test collection in _close_event_loops would otherwise walk
        # every object the imports created; freezing the survivors of one
        # collection makes it scan only what tests allocate.
        gc.collect()
        gc.freeze()
        cls.addClassCleanup(gc.unfreeze)

    def setUp(self):
        # The serving layer reads its config from the bags, so the fixture has
        # to publish one rather than hang the values off a mock manager.
        reset_context()
        self.addCleanup(reset_context)
        # Tests drive coroutines through get_or_create_event_loop(), which
        # creates a fresh loop per call and leaves the previous one unclosed.
        # Finalize those loops here, between tests: if the cyclic GC collects
        # one mid-import, its ResourceWarning imports tracemalloc while the
        # outer import still holds the module-lock bookkeeping, which raises
        # KeyError from importlib._bootstrap on Python < 3.12.
        self.addCleanup(self._close_event_loops)
        publish(
            ServerArgs(
                model_path="dummy",
                revision=None,
                enable_cache_report=False,
                tool_call_parser="hermes",
                reasoning_parser=None,
                stream_response_default_include_usage=False,
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.template_manager = _MockTemplateManager()
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        self.tm.tokenizer.reset_mock()

        # frequently reused requests
        self.basic_req = _user_request(
            session_id="session-1", temperature=0.7, max_tokens=100, stream=False
        )
        self.stream_req = _user_request(temperature=0.7, max_tokens=100, stream=True)

        self.fastapi_request = Mock(spec=Request)
        self.fastapi_request.headers = {}

    def test_root_message_tools_are_effective_tools(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "root",
                    "content": "You are A.",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                },
                {"role": "user", "content": "Hi?"},
            ],
        )
        self.assertEqual(
            [tool.function.name for tool in self.chat._effective_tools(request)],
            ["lookup"],
        )
        self.assertEqual(request.tool_choice, "auto")

    @staticmethod
    def _close_event_loops():
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
        except RuntimeError:
            loop = None
        if loop is not None and not loop.is_closed():
            loop.close()
        asyncio.set_event_loop(None)
        gc.collect()

    @staticmethod
    def _render_tool_results_in_call_order(messages, **kwargs):
        """Block-level tool_call_id association, like the GLM chat templates."""
        del kwargs
        rendered = []
        index = 0
        while index < len(messages):
            message = messages[index]
            index += 1
            tool_calls = message.get("tool_calls") or []
            if message.get("role") != "assistant" or not tool_calls:
                continue
            run = []
            while index < len(messages) and messages[index].get("role") == "tool":
                run.append(messages[index])
                index += 1
            by_id = {result.get("tool_call_id"): result for result in run}
            for tool_call in tool_calls:
                result = by_id.get(tool_call.get("id"))
                if result is None:
                    continue
                for part in result.get("content") or []:
                    if part.get("type") == "text":
                        rendered.append(part.get("text", ""))
                    else:
                        rendered.append(f"<{part.get('type')}>")
        return "".join(rendered)

    @staticmethod
    def _tool_round(call_ids, result_ids, part_type="image_url"):
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call_id, "function": {"name": call_id, "arguments": {}}}
                for call_id in call_ids
            ],
        }
        part_key = {"image_url": "image_url", "video_url": "video_url"}[part_type]
        results = [
            {
                "role": "tool",
                "tool_call_id": result_id,
                "content": [{"type": part_type, part_key: {"url": result_id}}],
            }
            for result_id in result_ids
        ]
        return [assistant] + results

    def test_canonicalize_tool_message_order_sorts_media_runs(self):
        messages = self._tool_round(
            ["call-a", "call-b"], ["call-b", "call-a"]
        ) + self._tool_round(["call-c", "call-d"], ["call-d", "call-c"], "video_url")

        canonical = self.chat._canonicalize_tool_message_order(messages)

        self.assertEqual(
            [
                message["tool_call_id"]
                for message in canonical
                if message.get("role") == "tool"
            ],
            ["call-a", "call-b", "call-c", "call-d"],
        )

    def _install_qwen4_processor(self, normalize):
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

        class Qwen4VLProcessor:
            chat_template = None

        processor = Qwen4VLProcessor()
        processor.tokenizer = self.tm.tokenizer
        if normalize is not None:
            processor.normalize_messages = normalize
        self.tm.processor = processor
        self.tm.mm_processor = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        self.tm.mm_processor._processor = processor

    def _qwen4_media_chat(self, normalize):
        # Render in call order independently of the processor's normalization.
        render = self._render_tool_results_in_call_order

        class Qwen4Tokenizer:
            chat_template = None

            def apply_chat_template(self, messages, **kwargs):
                return list(render(messages).encode())

            def decode(self, ids):
                return bytes(ids).decode()

        self.tm.tokenizer = Qwen4Tokenizer()
        self._install_qwen4_processor(normalize)
        self.tm.model_config.hf_config.model_type = "qwen4_exp"
        template = TemplateManager()
        template.load_chat_template(self.tm, None, "dummy")
        return OpenAIServingChat(self.tm, template)

    def test_qwen4_tool_media_follows_prompt_order_across_turns(self):
        """Native Qwen4 renders in call order even when results arrive reversed."""

        def normalize(messages, *, preserve_thinking):
            return [messages[i] for i in (0, 2, 1, 3, 5, 4)]

        normalizer = Mock(side_effect=normalize)
        chat = self._qwen4_media_chat(normalizer)
        first = self._tool_round(["a", "b"], ["b", "a"])
        second = self._tool_round(["b", "a"], ["a", "b"], "video_url")
        for tool in first[1:] + second[1:]:
            label = tool["tool_call_id"]
            tool["content"].insert(0, {"type": "text", "text": label})
        for tool in first[1:]:
            tool["content"].append(
                {"type": "audio_url", "audio_url": {"url": tool["tool_call_id"]}}
            )
        first[2]["content"].append({"type": "image_url", "image_url": {"url": "a2"}})
        for preserve in (True, False):
            with self.subTest(preserve=preserve):
                request = ChatCompletionRequest(
                    model="x",
                    messages=first + second,
                    chat_template_kwargs={"preserve_thinking": preserve},
                )
                original = request.model_dump()
                result = chat._apply_jinja_template(request, None, is_multimodal=True)

                self.assertEqual(
                    normalizer.call_args.kwargs,
                    request.chat_template_kwargs,
                )
                self.assertEqual(
                    result.prompt,
                    "a<image><audio><image>b<image><audio>b<video>a<video>",
                )
                self.assertEqual(
                    [image.url for image in result.image_data], ["a", "a2", "b"]
                )
                self.assertEqual(result.audio_data, ["a", "b"])
                self.assertEqual(result.video_data, ["b", "a"])
                self.assertEqual(request.model_dump(), original)

    def test_qwen4_without_processor_normalizer(self):
        request = ChatCompletionRequest(
            model="x", messages=self._tool_round(["a"], ["a"])
        )
        chat = self._qwen4_media_chat(None)
        result = chat._apply_jinja_template(request, None, is_multimodal=True)
        self.assertEqual(result.prompt, "<image>")
        self.assertEqual(result.image_data[0].url, "a")

    def test_qwen4_compat_jinja_uses_detected_tool_order(self):
        self.tm.server_args.reasoning_parser = "qwen4"
        self.tm.model_config.hf_config.model_type = "qwen4_moe"
        normalizer = Mock()
        self._install_qwen4_processor(normalizer)
        tokenizer = self.tm.tokenizer
        tokenizer.get_vocab.return_value = {}
        tokenizer.encode.side_effect = lambda text: list(text.encode())
        tokenizer.decode.side_effect = lambda ids: bytes(ids).decode()

        def render(messages, *, tokenize, **kwargs):
            prompt = _compile_jinja_template(tokenizer.chat_template).render(
                messages=messages
            )
            return tokenizer.encode(prompt) if tokenize else prompt

        tokenizer.apply_chat_template.side_effect = render
        messages = self._tool_round(["a", "b"], ["b", "a"])
        for tool in messages[1:]:
            tool["content"].insert(0, {"type": "text", "text": tool["tool_call_id"]})
        request = ChatCompletionRequest(model="x", messages=messages)
        for field, order in (("m.content[0].text", "ba"), ("m.tool_call_id", "ab")):
            with self.subTest(field=field):
                tokenizer.chat_template = (
                    "{% for m in messages if m.role == 'tool' %}"
                    "{{ " + field + " }}<image>{% endfor %}"
                )
                template = TemplateManager()
                template.load_chat_template(self.tm, None, "dummy")
                chat = OpenAIServingChat(self.tm, template)
                result = chat._apply_jinja_template(request, None, is_multimodal=True)
                self.assertEqual(result.prompt, "".join(c + "<image>" for c in order))
                self.assertEqual(
                    [image.url for image in result.image_data], list(order)
                )
                normalizer.assert_not_called()

    def test_dsv32_tool_results_follow_call_order(self):
        """DSML pairs results by position, even when parallel calls finish in reverse."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        _use_chat_encoding(self.chat, "dsv32")
        self.tm.tokenizer.encode.side_effect = lambda text: list(text.encode())
        calls = [
            {
                "id": call_id,
                "function": {"name": "weather", "arguments": {"city": city}},
            }
            for call_id, city in [("b", "Oslo"), ("a", "Lima")]
        ]
        oslo = {"role": "tool", "tool_call_id": "b", "content": "2 C"}
        lima = {"role": "tool", "tool_call_id": "a", "content": "25 C"}

        def render(first, second, thinking=False):
            request = ChatCompletionRequest(
                model="x",
                messages=[
                    {"role": "user", "content": "Compare temperatures."},
                    {"role": "assistant", "tool_calls": calls},
                    first,
                    second,
                ],
                chat_template_kwargs={"thinking": thinking},
            )
            result = self.chat._process_messages(request, is_multimodal=False)
            return bytes(result.prompt_ids).decode()

        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                prompt = render(lima, oslo, thinking=thinking)
                self.assertIn("<result>2 C</result>\n<result>25 C</result>", prompt)
                self.assertEqual(prompt, render(oslo, lima, thinking=thinking))

        for call_id in (None, "a", "unknown"):
            with self.subTest(call_id=call_id):
                prompt = render(lima, {**oslo, "tool_call_id": call_id})
                self.assertIn("<result>25 C</result>\n<result>2 C</result>", prompt)

    def test_jinja_text_tool_result_order_follows_model_not_parser(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        cases = (
            ("gigachat4", None, ["call-a", "call-b"]),
            ("gigachat4", "gigachat4", ["call-a", "call-b"]),
            ("gigachat3_5", None, ["call-b", "call-a"]),
        )
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Compare both results."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": call_id, "arguments": "{}"},
                        }
                        for call_id in ("call-a", "call-b")
                    ],
                },
                {"role": "tool", "tool_call_id": "call-b", "content": "result-b"},
                {"role": "tool", "tool_call_id": "call-a", "content": "result-a"},
            ],
        )
        self.tm.tokenizer.apply_chat_template.return_value = "rendered"
        for model_type, parser, expected_order in cases:
            with self.subTest(model_type=model_type, parser=parser):
                self.tm.model_config.hf_config.model_type = model_type
                self.tm.server_args.tool_call_parser = parser
                chat = OpenAIServingChat(self.tm, self.template_manager)

                chat._apply_jinja_template(request, None, is_multimodal=False)

                rendered = self.tm.tokenizer.apply_chat_template.call_args[0][0]
                self.assertEqual(
                    [m["tool_call_id"] for m in rendered if m["role"] == "tool"],
                    expected_order,
                )
                self.assertEqual(
                    [m.tool_call_id for m in request.messages if m.role == "tool"],
                    ["call-b", "call-a"],
                )

    def test_jinja_path_recovers_tool_result_images_only_when_template_needs_it(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "openai"
        self.template_manager.jinja_template_may_reorder_tool_results = (
            jinja_template_may_reorder_tool_results(_TOOL_RESULT_REORDER_TEMPLATE)
        )
        self.assertTrue(self.template_manager.jinja_template_may_reorder_tool_results)
        self.tm.tokenizer.apply_chat_template.side_effect = (
            self._render_tool_results_in_call_order
        )
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "inspect"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-a",
                            "type": "function",
                            "function": {"name": "a", "arguments": {}},
                        },
                        {
                            "id": "call-b",
                            "type": "function",
                            "function": {"name": "b", "arguments": {}},
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-b",
                    "content": [{"type": "image_url", "image_url": {"url": "image-b"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-a",
                    "content": [{"type": "image_url", "image_url": {"url": "image-a"}}],
                },
            ],
        )

        result = self.chat._apply_jinja_template(request, None, is_multimodal=True)

        self.assertEqual(
            [item.url for item in result.image_data], ["image-a", "image-b"]
        )
        self.assertEqual(self.tm.tokenizer.apply_chat_template.call_count, 1)
        rendered_messages = self.tm.tokenizer.apply_chat_template.call_args[0][0]
        self.assertEqual(
            [m.get("tool_call_id") for m in rendered_messages if "tool_call_id" in m],
            ["call-a", "call-b"],
        )

        # An already-ordered request must produce the exact same render input.
        ordered_request = ChatCompletionRequest(
            model="x",
            messages=request.messages[:2] + request.messages[2:][::-1],
        )
        self.tm.tokenizer.apply_chat_template.reset_mock()
        self.chat._apply_jinja_template(ordered_request, None, is_multimodal=True)
        self.tm.tokenizer.apply_chat_template.assert_not_called()

        self.template_manager.jinja_template_may_reorder_tool_results = False
        self.tm.tokenizer.apply_chat_template.reset_mock()
        result = self.chat._apply_jinja_template(request, None, is_multimodal=True)
        self.assertEqual(
            [item.url for item in result.image_data], ["image-b", "image-a"]
        )
        self.assertEqual(self.tm.tokenizer.apply_chat_template.call_count, 1)

    def test_multimodal_prompt_text_is_decoded_only_where_it_is_read(self):
        """A text-only chat completion sends ids, so decoding them only delayed the first token;
        media requests and the other callers of _process_messages still read the text."""
        self.tm.model_config.is_multimodal = True
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "openai"
        # The mock tokenizer's encode("") is not empty.
        self.chat._tokenizer_auto_adds_specials = False
        tokenizer = self.tm.tokenizer
        tokenizer.apply_chat_template.return_value = "rendered"
        tokenizer.encode.return_value = [11, 12]
        tokenizer.decode.side_effect = lambda ids: f"decoded {ids}"

        # Twice: neither the render nor a hit on its cache entry decodes.
        for _ in range(2):
            adapted, _ = self.chat._convert_to_internal_request(_user_request())
            self.assertEqual(adapted.input_ids, [11, 12])
        tokenizer.decode.assert_not_called()

        # The same prompt from callers that send its text: decoded once.
        for _ in range(2):
            processed = self.chat._process_messages(_user_request(), is_multimodal=True)
            self.assertEqual(processed.prompt, "decoded [11, 12]")
        tokenizer.decode.assert_called_once()
        tokenizer.apply_chat_template.assert_called_once()
        # The text written back to the entry leaves its ids as they were.
        adapted, _ = self.chat._convert_to_internal_request(_user_request())
        self.assertEqual(adapted.input_ids, [11, 12])

        # A continued final message is appended after the cached render,
        # so its text is decoded from the extended ids.
        continued = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Hi?"},
                {"role": "assistant", "content": "Sure"},
            ],
            continue_final_message=True,
        )
        processed = self.chat._process_messages(continued, is_multimodal=True)
        self.assertEqual(processed.prompt_ids, [11, 12, 11, 12])
        self.assertEqual(processed.prompt, "decoded [11, 12, 11, 12]")
        # The chat completion sends those ids and decodes nothing.
        decodes = tokenizer.decode.call_count
        adapted, _ = self.chat._convert_to_internal_request(continued)
        self.assertEqual(adapted.input_ids, [11, 12, 11, 12])
        self.assertEqual(tokenizer.decode.call_count, decodes)

        for media in ("image_url", "video_url", "audio_url"):
            request = _user_request(
                [
                    {"type": "text", "text": "describe"},
                    {"type": media, media: {"url": "https://example.com/media"}},
                ]
            )
            with self.subTest(media=media):
                adapted, _ = self.chat._convert_to_internal_request(request)
                self.assertEqual(adapted.text, "decoded [11, 12]")
                self.assertIsNone(adapted.input_ids)

        # Without media the text is still what the engine gets when the ids
        # cannot be reused: Moss-VL's processor, auto-added specials, no ids.
        with self.subTest(reuse="Moss-VL"):
            hf_config = self.tm.model_config.hf_config
            architectures = hf_config.architectures
            hf_config.architectures = ["MossVLForConditionalGeneration"]
            adapted, _ = self.chat._convert_to_internal_request(_user_request())
            hf_config.architectures = architectures
            self.assertEqual(adapted.text, "decoded [11, 12]")
            self.assertIsNone(adapted.input_ids)
        with self.subTest(reuse="auto-added specials"):
            self.chat._tokenizer_auto_adds_specials = True
            adapted, _ = self.chat._convert_to_internal_request(_user_request())
            self.chat._tokenizer_auto_adds_specials = False
            self.assertEqual(adapted.text, "decoded [11, 12]")
            self.assertIsNone(adapted.input_ids)
        with self.subTest(reuse="no ids"):
            tokenizer.encode.return_value = []
            adapted, _ = self.chat._convert_to_internal_request(_user_request("Hi!"))
            self.assertEqual(adapted.text, "decoded []")
            self.assertIsNone(adapted.input_ids)

        # A detector with an optional opener reads the end of the text to tell a
        # prompt that opened the reasoning block: the ids still go to the engine.
        with self.subTest(reader="optional reasoning opener"):

            class OptionalOpenerDetector(BaseReasoningFormatDetector):
                def get_optional_think_start_token_id(self, tokenizer):
                    return 7

            self.chat.reasoning_parser = "mistral"
            self.chat._reasoning_detector = OptionalOpenerDetector(
                think_start_token="[THINK]", think_end_token="[/THINK]"
            )
            tokenizer.encode.return_value = [11, 12]
            tokenizer.decode.side_effect = lambda ids: "rendered [THINK]"
            request = _user_request("Think.")
            processed = self.chat._process_messages(
                request, is_multimodal=True, sends_text_only_prompt_as_ids=True
            )
            self.assertEqual(processed.prompt, "rendered [THINK]")
            self.assertTrue(
                self.chat._can_reuse_text_only_prompt_ids(processed, is_multimodal=True)
            )
            self.assertEqual(
                self.chat._resolve_initial_reasoning_state(
                    request, processed, require_reasoning=True
                ),
                InitialReasoningState.OPEN,
            )

    def test_text_only_model_rejects_media_before_generation(self):
        media_parts = {
            "image_url": {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
            "video_url": {
                "type": "video_url",
                "video_url": {"url": "https://example.com/video.mp4"},
            },
            "audio_url": {
                "type": "audio_url",
                "audio_url": {"url": "https://example.com/audio.wav"},
            },
        }

        for media_type, media_part in media_parts.items():
            with self.subTest(media_type=media_type):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                media_part,
                            ],
                        }
                    ],
                )
                response = get_or_create_event_loop().run_until_complete(
                    self.chat.handle_request(request, self.fastapi_request)
                )
                error = json.loads(response.body)
                self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
                self.assertEqual(error["type"], "BadRequestError")
                self.assertIn(media_type, error["message"])
        self.tm.generate_request.assert_not_called()

    def test_media_validation_does_not_reject_supported_content(self):
        text_request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "tool_reference", "name": "get_weather"}],
                }
            ],
        )
        self.assertIsNone(self.chat._validate_request(text_request))

        self.tm.model_config.is_multimodal = True
        multimodal_request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        }
                    ],
                }
            ],
        )
        self.assertIsNone(self.chat._validate_request(multimodal_request))

    def test_output_limit_precedence_preserves_zero_during_validation(self):
        """A zero completion limit must not fall back during context validation."""
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_model",
            return_value=Mock(context_length=4),
        ):
            zero_limit = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=0,
                max_tokens=5,
            )
            self.assertIsNone(self.chat._validate_request(zero_limit))

            excessive_limit = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=5,
                max_tokens=0,
            )
            self.assertIn("too large", self.chat._validate_request(excessive_limit))

    def test_output_limit_boundary_and_auto_truncate_during_validation(self):
        """Only a limit above the context length is rejected, unless auto-truncating."""
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_model",
            return_value=Mock(context_length=4),
        ):
            at_limit = ChatCompletionRequest(messages=messages, max_completion_tokens=4)
            self.assertIsNone(self.chat._validate_request(at_limit))

            above_limit = ChatCompletionRequest(
                messages=messages, max_completion_tokens=5
            )
            with patch(
                "sglang.srt.entrypoints.openai.serving_chat.get_serving",
                return_value=Mock(allow_auto_truncate=True),
            ):
                self.assertIsNone(self.chat._validate_request(above_limit))

    def test_request_stop_joins_non_list_template_stop_str(self):
        """A request's stop joins the template's stop strings when the template
        declares stop_str as a string or a tuple, not only as a list."""
        cases = {
            "phi-4-mm": ["<|end|>"],
            "minicpmv": ["<|im_end|>", "<|endoftext|>"],
        }
        for template_name, template_stop in cases.items():
            for request_stop in ("x", ["x", "y"]):
                with self.subTest(template=template_name, stop=request_stop):
                    self.template_manager.chat_template_name = template_name
                    request = _user_request(stop=request_stop)
                    result = self.chat._apply_conversation_template(
                        request, is_multimodal=False
                    )
                    self.assertEqual(result.stop, template_stop + list(request_stop))

    def test_conversation_template_enable_thinking_suffix(self):
        """enable_thinking True / False appends the template's enable_thinking_suffix
        (MiniCPM-V 4.5: `<think>` or an empty think block, as its own chat template
        does). Left unset, it follows the reasoning parser: thinking with qwen3,
        nothing without one. Templates without a suffix are unchanged."""
        turn = "<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"

        def render(template, chat_template_kwargs):
            self.template_manager.chat_template_name = template
            request = _user_request(chat_template_kwargs=chat_template_kwargs)
            return self.chat._apply_conversation_template(
                request, is_multimodal=False
            ).prompt

        for parser in (None, "qwen3"):
            with self.subTest(reasoning_parser=parser):
                self.chat.reasoning_parser = parser
                self.chat._reasoning_detector = (
                    ReasoningParser.DetectorMap[parser]() if parser else None
                )
                self.assertEqual(
                    render("minicpmv-4.5", {"enable_thinking": False}),
                    turn + "<think>\n\n</think>\n\n",
                )
                self.assertEqual(
                    render("minicpmv-4.5", None), turn + ("<think>\n" if parser else "")
                )
                self.assertEqual(
                    render("minicpmv-4.5", {"enable_thinking": True}),
                    turn + "<think>\n",
                )
                self.assertNotIn(
                    "<think>", render("minicpmv", {"enable_thinking": False})
                )

    # ------------- conversion tests -------------

    def test_hy4_dfly_preserves_explicit_sampling_policy(self):
        self.tm.model_config.hf_config.architectures = [
            "HYV4VLForConditionalGeneration"
        ]
        self.chat.default_sampling_params = {"temperature": 0.9, "top_k": -1}
        with get_context().override_server_args(speculative_algorithm="DFLY"):
            for opts, expected in [({}, (0, 1)), ({"temperature": 0.9}, (0.9, -1))]:
                adapted, _ = self.chat._convert_to_internal_request(
                    _user_request(input_ids=[1], **opts)
                )
                params = adapted.sampling_params
                self.assertEqual((params["temperature"], params["top_k"]), expected)

    def test_response_template_prefix_uses_prompt_token_ids(self):
        class ResponseTemplateAlias(ResponseTemplateToolDetector):
            pass

        processed_messages = MessageProcessingResult(
            "prompt decoded with default spacing",
            [1, 2, 3],
            None,
            None,
            [],
            [],
            None,
            uses_response_template=True,
        )
        self.chat.tool_call_parser = "response-template-alias"
        self.basic_req.input_ids = [1, 2, 3]
        self.basic_req.tools = [
            Tool(function=Function(name="get_weather", parameters={}))
        ]
        self.basic_req.tool_choice = "auto"
        self.tm.tokenizer.decode.return_value = "<first><second>"

        with (
            patch.dict(
                FunctionCallParser.ToolCallParserEnum,
                {"response-template-alias": ResponseTemplateAlias},
            ),
            patch.object(
                self.chat,
                "_process_messages",
                return_value=processed_messages,
            ),
        ):
            self.assertTrue(
                self.chat._requires_response_template_detokenization(self.basic_req)
            )
            _, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertEqual(request._response_parser_prefix, "<first><second>")
        self.tm.tokenizer.decode.assert_called_once_with(
            [1, 2, 3],
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )

    def test_response_template_prefix_uses_engine_prompt_text(self):
        processed_messages = MessageProcessingResult(
            "exact engine prompt",
            [],
            None,
            None,
            [],
            [],
            None,
        )
        self.chat.reasoning_parser = "response_template"
        self.chat._reasoning_detector = ResponseTemplateReasoningDetector(
            response_template=_RESPONSE_TEMPLATE,
            prefix="",
        )
        self.tm.model_config.is_multimodal = True

        def render(request, _):
            self.assertIsNone(request.chat_template_kwargs)
            return processed_messages

        with patch.object(
            self.chat,
            "_apply_conversation_template",
            side_effect=render,
        ):
            adapted, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertEqual(request._response_parser_prefix, "exact engine prompt")
        self.assertFalse(request.skip_special_tokens)
        self.assertFalse(adapted.sampling_params["spaces_between_special_tokens"])
        self.tm.tokenizer.decode.assert_not_called()

    def test_qwen4_reasoning_keeps_think_end_token(self):
        # Qwen4's </think> is a special token: skipping special tokens would drop
        # it, and the whole output would read as reasoning.
        self.chat.reasoning_parser = "qwen4"
        self.chat._reasoning_detector = ReasoningParser.DetectorMap["qwen4"]()
        processed_messages = MessageProcessingResult(
            "prompt", [], None, None, [], [], None
        )

        with patch.object(
            self.chat, "_apply_conversation_template", return_value=processed_messages
        ):
            _, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertFalse(request.skip_special_tokens)

    def _use_delimited_response_template(
        self,
        reasoning_parser,
        template=_DELIMITED_RESPONSE_TEMPLATE,
        tool_call_parser="beam",
    ):
        self.tm.tokenizer.response_template = template
        self.tm.tokenizer.encode.side_effect = lambda text, **_: (
            [7] if text == "</call>" else [1, 2, 3] if text else []
        )
        self.tm.model_config.is_multimodal = True
        self.chat.tool_call_parser = tool_call_parser
        self.chat.reasoning_parser = reasoning_parser
        self.chat._reasoning_detector = (
            ReasoningParser.DetectorMap[reasoning_parser](response_template=template)
            if reasoning_parser
            else None
        )
        # Always-on reasoning: the output grammar starts after the reasoning.
        self.template_manager.reasoning_config = (
            ReasoningToggleConfig(special_case="always") if reasoning_parser else None
        )

    @staticmethod
    def _stopped_on_token(text, token_id):
        return {
            "text": text,
            "meta_info": {
                "id": "chatcmpl-stopped",
                "prompt_tokens": 5,
                "completion_tokens": 9,
                "cached_tokens": 0,
                "weight_version": "default",
                "finish_reason": {"type": "stop", "matched": token_id},
            },
            "index": 0,
        }

    def _convert_rendered_as(self, prompt, request=None, **fields):
        if request is None:
            fields.setdefault("messages", [{"role": "user", "content": "Weather?"}])
            request = ChatCompletionRequest(model="x", **fields)
        # The engine, and so the response parsers, read the rendered prompt.
        rendered = MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt,
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )
        with patch.object(
            self.chat, "_apply_conversation_template", return_value=rendered
        ):
            return self.chat._convert_to_internal_request(request)

    def test_response_template_parser_context_records_grammar_start(self):
        """JSON output starts where the reasoning grammar releases the constraint."""
        pattern_closed = {
            **_DELIMITED_RESPONSE_TEMPLATE,
            "fields": {
                **_DELIMITED_RESPONSE_TEMPLATE["fields"],
                "thinking": {"open": "<think>", "close_pattern": r"</think>\s+"},
            },
        }
        json_object = {"response_format": {"type": "json_object"}}
        cases = {
            "auto tool choice": ("beam", {"tools": [_WEATHER_TOOL]}, None),
            "response_format after reasoning": (
                "beam",
                json_object,
                GRAMMAR_AT_ANSWER,
            ),
            "response_format without reasoning": (
                None,
                {"tools": [_WEATHER_TOOL], **json_object},
                GRAMMAR_FROM_START,
            ),
            "response_format, reasoning without an end token": (
                "beam",
                json_object,
                GRAMMAR_FROM_START,
                pattern_closed,
            ),
        }
        for name, (reasoning_parser, fields, grammar_start, *template) in cases.items():
            with self.subTest(name):
                self._use_delimited_response_template(reasoning_parser, *template)
                _, request = self._convert_rendered_as("<assistant>", **fields)
                self.assertEqual(request._response_parser_grammar_start, grammar_start)

    def test_json_schema_after_reasoning_close_pattern(self):
        """A literal regex closer defers JSON with or without a tool lookahead."""
        template = copy.deepcopy(_DELIMITED_RESPONSE_TEMPLATE)
        vocab = {"</think>": 248069, "<tool_call>": 248058}
        for pattern in ("</think>", "</think>|(?=<tool_call>)"):
            with self.subTest(pattern=pattern):
                template["fields"]["thinking"] = {
                    "open": "<think>",
                    "close_pattern": pattern,
                }
                self._use_delimited_response_template("response_template", template)
                self.tm.tokenizer.get_added_vocab.return_value = vocab
                self.tm.tokenizer.encode.side_effect = lambda text, **_: (
                    [vocab[text]] if text in vocab else []
                )
                _, request = self._convert_rendered_as(
                    "<assistant><think>", response_format={"type": "json_object"}
                )
                self.assertEqual(
                    request._response_parser_grammar_start, GRAMMAR_AFTER_REASONING
                )

    def test_call_ended_by_another_stop_token_is_complete(self):
        """A complete call ended by a stop token other than its closer must not be
        dropped."""
        text = '<think>Plan</think><call:get_weather>{"city": "Paris"}'
        stopped = self._stopped_on_token(text, 2)
        cut_off = copy.deepcopy(stopped)
        cut_off["meta_info"]["finish_reason"] = {"type": "length", "length": 9}
        weather = [("get_weather", {"city": "Paris"})]
        for parser, tool_choice, output, expected in (
            ("beam", "required", stopped, weather),
            ("beam", "required", cut_off, []),
            ("response_template", "auto", stopped, []),
        ):
            self._use_delimited_response_template(parser, tool_call_parser=parser)
            for stream, incremental in ((False, False), (True, False), (True, True)):
                with self.subTest(
                    choice=tool_choice, stream=stream, incremental=incremental
                ):
                    self.assertEqual(
                        self._served(
                            output,
                            stream,
                            incremental=incremental,
                            tools=[_WEATHER_TOOL],
                            tool_choice=tool_choice,
                        ),
                        ("Plan", "", expected),
                    )

    def test_tool_call_is_parsed_under_delimited_template(self):
        """A call must not be lost when it ends on the tool closer that detokenization
        keeps."""
        for reasoning_parser, constraint in (
            (None, {"tool_choice": "required"}),
            ("beam", {"tool_choice": "required"}),
            ("beam", {"response_format": {"type": "json_object"}}),
        ):
            self._use_delimited_response_template(reasoning_parser)
            reasoning = "Check the forecast." if reasoning_parser else ""
            city = "a</call>b" if reasoning_parser else "Paris"
            call = "<call:get_weather>" + json.dumps({"city": city}) + "</call>"
            text = (f"<think>{reasoning}</think>" if reasoning else "") + call
            for stream in (False, True):
                with self.subTest(parser=reasoning_parser, stream=stream, **constraint):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[_WEATHER_TOOL],
                            **constraint,
                        ),
                        (reasoning, "", [("get_weather", {"city": city})]),
                    )

    def test_kept_tool_closer_after_json_answer_is_trimmed(self):
        """A kept tool closer must not leak into a JSON answer, whichever increment
        brings it."""
        self._use_delimited_response_template("beam")
        output = self._stopped_on_token('<think>Plan</think><answer>{"a": 1}</call>', 7)
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(
                    self._served(
                        output,
                        stream,
                        tools=[_WEATHER_TOOL],
                        response_format={"type": "json_object"},
                    ),
                    ("Plan", '{"a": 1}', []),
                )

    def test_tool_markup_inside_an_answer_is_answer_data(self):
        """Tool markup inside a text or JSON answer must stay in the answer, never
        become a call, whether the opener arrives split or together with the
        answer and whether or not the reasoning is separated. A call instead of
        the answer stays a call."""
        self._use_delimited_response_template("beam")
        markup = '<call:get_weather>{"city": "Paris"}'
        payload = json.dumps({"note": markup + "</call>"})
        json_object = {"response_format": {"type": "json_object"}}
        call = self._stopped_on_token("<think>Plan</think>" + markup + "</call>", 7)
        for answer, response_format in (
            ("A call looks like " + markup + " and that is all.", {}),
            (payload, json_object),
        ):
            answered = "<think>Plan</think><answer>" + answer
            output = self._stopped_on_token(answered, 2)
            fields = {"tools": [_WEATHER_TOOL], **response_format}
            for separate in (True, False):
                reasoning = "Plan" if separate else ""
                cases = (
                    (output, (reasoning, answer if separate else answered, [])),
                    (
                        call,
                        (
                            reasoning,
                            "" if separate else "<think>Plan</think>",
                            [("get_weather", {"city": "Paris"})],
                        ),
                    ),
                )
                for served_output, expected in cases:
                    for stream, incremental in ((False, False), (True, True)):
                        with self.subTest(
                            text=served_output["text"],
                            separate=separate,
                            stream=stream,
                            incremental=incremental,
                        ):
                            served = self._served(
                                served_output,
                                stream,
                                incremental=incremental,
                                separate_reasoning=separate,
                                **fields,
                            )
                            self.assertEqual(served, expected)
        fields = {"tools": [_WEATHER_TOOL], **json_object}
        output = self._stopped_on_token("<think>Plan</think><answer>" + payload, 2)
        adapted, request = self._convert_rendered_as(
            "<assistant>", stream=True, **fields
        )
        self.assertEqual(
            self._chat_outcome(adapted, request, output),
            ([], "Plan", payload, ["stop"]),
        )

    def test_markup_inside_reasoning_is_reasoning(self):
        """Answer or call markup quoted inside the reasoning must neither end call
        parsing nor become a call, whether or not the reasoning is separated;
        unseparated output keeps the reasoning as it was written."""
        self._use_delimited_response_template("beam")
        call = '<call:get_weather>{"city": "Paris"}'
        quoted_answer = "<think>The marker is <answer>. Use the tool.</think>"
        quoted_call = "<think>Calls look like " + call + "</think><answer>Sunny."
        cases = (
            (
                self._stopped_on_token(quoted_answer + call + "</call>", 7),
                (
                    "The marker is <answer>. Use the tool.",
                    "",
                    [("get_weather", {"city": "Paris"})],
                ),
                ("", quoted_answer, [("get_weather", {"city": "Paris"})]),
            ),
            (
                self._stopped_on_token(quoted_call, 2),
                ("Calls look like " + call, "Sunny.", []),
                ("", quoted_call, []),
            ),
        )
        for output, separated, unseparated in cases:
            for separate, expected in ((True, separated), (False, unseparated)):
                for stream, incremental in ((False, False), (True, True)):
                    with self.subTest(
                        text=output["text"],
                        separate=separate,
                        stream=stream,
                        incremental=incremental,
                    ):
                        served = self._served(
                            output,
                            stream,
                            incremental=incremental,
                            tools=[_WEATHER_TOOL],
                            separate_reasoning=separate,
                        )
                        self.assertEqual(served, expected)

    def _served(
        self, output, stream, *, incremental=True, prompt="<assistant>", **fields
    ):
        output = copy.deepcopy(output)
        adapted, request = self._convert_rendered_as(prompt, stream=stream, **fields)
        if not stream:
            choice = self.chat._build_chat_response(request, [output], 0).choices[0]
            message = choice.message
            calls = [
                (call.function.name, json.loads(call.function.arguments))
                for call in message.tool_calls or []
            ]
            served = message.reasoning_content or "", message.content or "", calls
            finishes = [choice.finish_reason]
        else:

            async def generate():
                text = output["text"].removesuffix("</call>")
                unfinished = {**output["meta_info"], "finish_reason": None}
                for index, char in enumerate(text):
                    yield {
                        **output,
                        "text": char if incremental else text[: index + 1],
                        "meta_info": unfinished,
                    }
                yield {
                    **output,
                    "text": (
                        output["text"][len(text) :] if incremental else output["text"]
                    ),
                }

            self.tm.generate_request = Mock(return_value=generate())
            with get_context().override_server_args(
                incremental_streaming_output=incremental
            ):
                choices = [
                    choice
                    for chunk in self._parse_chunks(
                        self._run_chat_stream(adapted, request)
                    )
                    for choice in chunk.get("choices", [])
                ]
            deltas = [choice.get("delta") or {} for choice in choices]
            streamed = [
                call["function"]
                for delta in deltas
                for call in delta.get("tool_calls") or []
            ]
            name = "".join(call.get("name") or "" for call in streamed)
            arguments = "".join(call.get("arguments") or "" for call in streamed)
            served = (
                "".join(delta.get("reasoning_content") or "" for delta in deltas),
                "".join(delta.get("content") or "" for delta in deltas),
                [(name, json.loads(arguments))] if arguments else [],
            )
            finishes = [
                choice["finish_reason"]
                for choice in choices
                if choice.get("finish_reason")
            ]
        expected_finish = (
            "tool_calls" if served[2] else output["meta_info"]["finish_reason"]["type"]
        )
        self.assertEqual(finishes, [expected_finish])
        return served

    def test_markers_in_call_arguments_under_json_answer_stay_arguments(self):
        """Answer or thinking markers in call arguments must not open a region before a
        JSON answer."""
        self._use_delimited_response_template("beam")
        for city in ("<answer>Paris", "<think>Plan</think>"):
            call = "<call:get_weather>" + json.dumps({"city": city}) + "</call>"
            for text, reasoning in ((call, ""), ("<think>Hm</think>" + call, "Hm")):
                for stream in (False, True):
                    with self.subTest(text=text, stream=stream):
                        served = self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[_WEATHER_TOOL],
                            response_format={"type": "json_object"},
                        )

                        self.assertEqual(
                            served, (reasoning, "", [("get_weather", {"city": city})])
                        )

    def test_kept_tool_closer_after_answer_is_trimmed(self):
        """A kept tool closer that stopped an answer must not leak into its content."""
        self._use_delimited_response_template("beam")
        function = {**_WEATHER_TOOL["function"], "strict": True}
        answer = "<think>Hm</think><answer>Sunny.</call>"
        for text, no_stop_trim, served in (
            (answer, False, ("Hm", "Sunny.", [])),
            (answer, True, ("Hm", "Sunny.</call>", [])),
        ):
            for stream in (False, True):
                with self.subTest(text=text, no_stop_trim=no_stop_trim, stream=stream):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[{**_WEATHER_TOOL, "function": function}],
                            no_stop_trim=no_stop_trim,
                        ),
                        served,
                    )

    def test_json_answer_keeps_the_answer_framing(self):
        """JSON output must not skip the answer opener or admit an answer closer after
        the JSON, while a forced tool array stays bare JSON."""
        self._use_delimited_response_template("beam")
        answer, call = '<answer>{"a": 1}', '<call:get_weather>{"city": "Paris"}</call>'
        for prompt, from_start, texts in (
            (
                "<assistant>",
                True,
                {
                    answer: False,
                    "<think>Plan</think>" + answer: True,
                    "<think>Plan</think>" + answer + "</answer>": False,
                    '<think>Plan</think><answer>{"a": "</answer>"}': True,
                    call: False,
                    "<answer>no": False,
                    '{"a": 1}': False,
                },
            ),
            (
                "<assistant><think>So",
                False,
                {answer: True, call: True, '{"a": 1}': False},
            ),
        ):
            adapted, _ = self._convert_rendered_as(
                prompt, tools=[_WEATHER_TOOL], response_format={"type": "json_object"}
            )
            params = adapted.sampling_params

            self.assertNotIn("json_schema", params)
            self.assertIs(
                get_request_reasoning_in_grammar(params.get("custom_params")),
                from_start,
            )
            grammar = Grammar.from_structural_tag(params["structural_tag"])
            for text, expected in texts.items():
                with self.subTest(prompt=prompt, text=text):
                    self.assertIs(_is_grammar_accept_string(grammar, text), expected)

        # A forced tool-call array is not an answer; a native call must not
        # replace it. No grammar writes this JSON dialect, so forced calls take
        # the array.
        fields = _DELIMITED_RESPONSE_TEMPLATE["fields"]
        self._use_delimited_response_template(
            "beam",
            {
                **_DELIMITED_RESPONSE_TEMPLATE,
                "fields": {
                    **fields,
                    "tool_calls": {
                        **fields["tool_calls"],
                        "content_args": {"unquoted_keys": True},
                    },
                },
            },
        )
        adapted, request = self._convert_rendered_as(
            "<assistant>", tools=[_WEATHER_TOOL], tool_choice="required"
        )

        self.assertNotIn("structural_tag", adapted.sampling_params)
        self.assertIn("json_schema", adapted.sampling_params)
        self.assertEqual(
            request._response_parser_grammar_start, GRAMMAR_AFTER_REASONING
        )

    def test_json_answer_admits_only_calls_the_tool_parser_reads(self):
        """Before a JSON answer, the grammar must not admit calls the tool parser cannot
        read, and calls must keep the strictness and count the tools ask for."""
        self._use_delimited_response_template("beam")
        strict = copy.deepcopy(_WEATHER_TOOL)
        strict["function"]["strict"] = True
        weather = {"tools": [_WEATHER_TOOL]}
        single = {"tools": [_WEATHER_TOOL], "parallel_tool_calls": False}
        call = '<call:get_weather>{"city": "Paris"}</call>'
        answer = '<answer>{"a": 1}'
        for parser, fields, text, admitted in (
            ("beam", weather, call, True),
            ("beam", weather, answer, True),
            ("hermes", weather, call, False),
            ("hermes", weather, answer, True),
            ("beam", {"tools": [strict]}, call, True),
            ("beam", {"tools": [strict]}, call.replace('"Paris"', "1"), False),
            ("beam", single, call, True),
            ("beam", single, call + call, False),
        ):
            self.chat.tool_call_parser = parser
            adapted, _ = self._convert_rendered_as(
                "<assistant>", response_format={"type": "json_object"}, **fields
            )
            grammar = Grammar.from_structural_tag(
                adapted.sampling_params["structural_tag"]
            )
            with self.subTest(parser=parser, fields=fields, text=text):
                self.assertIs(
                    _is_grammar_accept_string(grammar, "<think>Hm</think>" + text),
                    admitted,
                )

    def test_other_output_constraints_reject_constrained_automatic_calls(self):
        """A client grammar must not silently drop the strictness or count of the tag it
        replaces."""
        self._use_delimited_response_template("beam")
        strict = copy.deepcopy(_WEATHER_TOOL)
        strict["function"]["strict"] = True
        structural_tag = {
            "type": "structural_tag",
            "format": {"type": "regex", "pattern": ".*"},
        }
        for tool, fields in (
            (strict, {"regex": ".*"}),
            (_WEATHER_TOOL, {"parallel_tool_calls": False, "ebnf": 'root ::= "x"'}),
            (strict, {"response_format": structural_tag}),
        ):
            with self.subTest(fields=fields, strict=tool["function"].get("strict")):
                with self.assertRaisesRegex(ValueError, "another output constraint"):
                    self._convert_rendered_as("<assistant>", tools=[tool], **fields)

    def test_automatic_calls_need_a_grammar_from_the_message_start(self):
        """Grammar-held automatic calls must not go unenforced when output may skip the
        reasoning."""
        template = copy.deepcopy(_DELIMITED_RESPONSE_TEMPLATE)
        template["fields"]["thinking"] = {
            "open_pattern": r"<think>\s*",
            "close": "</think>",
        }
        self._use_delimited_response_template("beam", template)
        strict = {**_WEATHER_TOOL, "function": {**_WEATHER_TOOL["function"]}}
        strict["function"]["strict"] = True
        for prompt, rejected in (
            ("<assistant>", True),
            ("<assistant><think>So", False),
        ):
            with self.subTest(prompt=prompt):
                request = _user_request("Weather?", tools=[strict])
                if rejected:
                    with self.assertRaisesRegex(ValueError, "skip the reasoning"):
                        self._convert_rendered_as(prompt, request)
                    continue
                adapted, _ = self._convert_rendered_as(prompt, request)
                self.assertIn("structural_tag", adapted.sampling_params)

    def _chat_outcome(self, adapted, request, output, *more_chunks):
        """(calls, reasoning, content, finish reasons) as a client reconstructs them."""
        if not request.stream:
            choice = self.chat._build_chat_response(request, [output], 0).choices[0]
            calls = [
                (call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or []
            ]
            return (
                calls,
                choice.message.reasoning_content or "",
                choice.message.content or "",
                [choice.finish_reason],
            )

        async def generate():
            yield output
            for chunk in more_chunks:
                yield chunk

        self.tm.generate_request = Mock(return_value=generate())
        choices = [
            choice
            for chunk in self._parse_chunks(self._run_chat_stream(adapted, request))
            for choice in chunk.get("choices", [])
        ]
        deltas = [choice.get("delta") or {} for choice in choices]
        calls: dict[int, list[str]] = {}
        for delta in deltas:
            for call in delta.get("tool_calls") or []:
                name, arguments = calls.setdefault(call["index"], ["", ""])
                calls[call["index"]] = [
                    name + (call["function"].get("name") or ""),
                    arguments + (call["function"].get("arguments") or ""),
                ]
        return (
            [tuple(calls[index]) for index in sorted(calls)],
            "".join(delta.get("reasoning_content") or "" for delta in deltas),
            "".join(delta.get("content") or "" for delta in deltas),
            [
                choice["finish_reason"]
                for choice in choices
                if choice.get("finish_reason")
            ],
        )

    def test_required_tool_json_is_parsed_under_delimited_template(self):
        """Required-tool JSON after the reasoning becomes the call, also when it
        ends on the tool closer that detokenization keeps."""
        payload = '[{"name": "get_weather", "parameters": {"city": "Paris"}}]'
        for reasoning_parser in (None, "response_template"):
            self._use_delimited_response_template(
                reasoning_parser, tool_call_parser="response_template"
            )
            reasoning = "Check the forecast." if reasoning_parser else ""
            text = (f"<think>{reasoning}</think>" if reasoning else "") + payload
            text += "</call>"
            for stream in (False, True):
                with self.subTest(reasoning_parser=reasoning_parser, stream=stream):
                    adapted, request = self._convert_rendered_as(
                        "<assistant>",
                        _user_request(
                            "Weather?",
                            tools=[_WEATHER_TOOL],
                            tool_choice="required",
                            stream=stream,
                        ),
                    )
                    calls, got_reasoning, content, finish_reasons = self._chat_outcome(
                        adapted, request, self._stopped_on_token(text, 7)
                    )

                    ((name, arguments),) = calls
                    self.assertEqual(name, "get_weather")
                    self.assertEqual(json.loads(arguments), {"city": "Paris"})
                    self.assertEqual(got_reasoning, reasoning)
                    self.assertEqual(content, "")
                    self.assertEqual(finish_reasons, ["tool_calls"])

    def test_json_response_format_with_auto_tools_stays_content(self):
        """A JSON response format with automatic tools must return the JSON
        intact; template tool syntax inside its strings is never a call."""
        payload = '{"example": "<call:get_weather>{}</call>"}'
        for reasoning_parser in (None, "response_template"):
            self._use_delimited_response_template(
                reasoning_parser, tool_call_parser="response_template"
            )
            reasoning = "Plan" if reasoning_parser else ""
            text = (f"<think>{reasoning}</think>" if reasoning else "") + payload
            for stream in (False, True):
                with self.subTest(reasoning_parser=reasoning_parser, stream=stream):
                    adapted, request = self._convert_rendered_as(
                        "<assistant>",
                        _user_request(
                            "Weather?",
                            tools=[_WEATHER_TOOL],
                            tool_choice="auto",
                            response_format={"type": "json_object"},
                            stream=stream,
                        ),
                    )
                    outcome = self._chat_outcome(
                        adapted, request, self._stopped_on_token(text, 2)
                    )

                    self.assertEqual(outcome, ([], reasoning, payload, ["stop"]))

    def test_native_output_under_other_constraints_is_parsed_by_the_template(self):
        """A structural tag, regex or EBNF can spell the template's own framing,
        so its content and a call ending on the kept tool closer still parse."""
        native = '<answer>Sunny</answer><call:get_weather>{"city": "Paris"}</call>'
        structural_tag = {
            "type": "structural_tag",
            "structures": [
                {
                    "begin": "<call:get_weather>",
                    "schema": _WEATHER_TOOL["function"]["parameters"],
                    "end": "</call>",
                }
            ],
            "triggers": ["<call:"],
        }
        regex = "<answer>[^<]+</answer><call:get_weather>[^<]+</call>"
        ebnf = 'root ::= "<answer>" [^<]+ "</answer><call:get_weather>" [^<]+ "</call>"'
        constraints = {
            "structural_tag": {"response_format": structural_tag},
            "regex": {"regex": regex},
            "ebnf": {"ebnf": ebnf},
        }
        self._use_delimited_response_template("beam")
        for name, fields in constraints.items():
            with self.subTest(name):
                _, request = self._convert_rendered_as(
                    "<assistant>", tools=[_WEATHER_TOOL], **fields
                )
                output = self._stopped_on_token("<think>Plan</think>" + native, 7)
                choice = self.chat._build_chat_response(request, [output], 0).choices[0]
                (call,) = choice.message.tool_calls
                self.assertEqual(
                    (choice.message.reasoning_content, choice.message.content),
                    ("Plan", "Sunny"),
                )
                self.assertEqual(
                    (call.function.name, json.loads(call.function.arguments)),
                    ("get_weather", {"city": "Paris"}),
                )
                self.assertEqual(choice.finish_reason, "tool_calls")

    def test_prompt_reuse_only_for_text_on_a_processor_free_model(self):
        self.tm.model_config.is_multimodal = True
        _use_chat_encoding(self.chat, None)
        self.template_manager.chat_template_name = None
        self.chat._tokenizer_auto_adds_specials = False
        self.chat._prompt_text_round_trip_is_lossy = False
        # (architecture, image_data, reuses the rendered token ids)
        cases = {
            "text only": ("LlamaForCausalLM", None, True),
            "media": ("LlamaForCausalLM", ["image"], False),
            "always-on processor": ("MossVLForConditionalGeneration", None, False),
        }
        for name, (architecture, image_data, reuses_ids) in cases.items():
            with self.subTest(name):
                self.tm.model_config.hf_config.architectures = [architecture]
                processed = MessageProcessingResult(
                    prompt="rendered prompt",
                    prompt_ids=[11, 22, 33],
                    image_data=image_data,
                    audio_data=None,
                    video_data=None,
                    modalities=[],
                    stop=[],
                )
                with patch.object(
                    self.chat, "_process_messages", return_value=processed
                ):
                    adapted, _ = self.chat._convert_to_internal_request(self.basic_req)
                if reuses_ids:
                    self.assertEqual(adapted.input_ids, [11, 22, 33])
                    self.assertIsNone(adapted.text)
                else:
                    self.assertEqual(adapted.text, "rendered prompt")
                    self.assertIsNone(adapted.input_ids)

    def test_chat_applies_pd_header_overrides(self):
        request = _user_request(
            rid="body-rid", routed_dp_rank=3, disagg_prefill_dp_rank=4, priority=5
        )
        self.fastapi_request.headers = {
            "x-override-rid": "header-rid",
            "x-override-bootstrap-host": "header-host",
            "x-override-bootstrap-port": "8998",
            "x-override-bootstrap-room": "456",
            "x-override-conversation-id": "conversation-1",
            "x-override-routed-dp-rank": "6",
            "x-override-disagg-prefill-dp-rank": "7",
            "x-override-priority": "8",
        }
        body = request.model_dump()

        processed_messages = MessageProcessingResult(
            "Test prompt", [1, 2, 3], None, None, [], [], None
        )
        with (
            envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.override(True),
            patch.object(
                self.chat, "_process_messages", return_value=processed_messages
            ),
        ):
            response = get_or_create_event_loop().run_until_complete(
                self.chat.handle_request(request, self.fastapi_request)
            )

        self.assertEqual(response.choices[0].message.content, "Test response")
        adapted_request = self.tm.generate_request.call_args.args[0]
        self.assertEqual(adapted_request.bootstrap_room, 456)
        self.assertEqual(adapted_request.bootstrap_host, "header-host")
        self.assertEqual(adapted_request.bootstrap_port, 8998)
        self.assertEqual(adapted_request.rid, "header-rid")
        self.assertEqual(adapted_request.conversation_id, "conversation-1")
        self.assertEqual(adapted_request.routed_dp_rank, 6)
        self.assertEqual(adapted_request.disagg_prefill_dp_rank, 7)
        self.assertEqual(adapted_request.priority, 8)
        self.assertEqual(request.model_dump(), body)
        self.assertFalse(hasattr(request, "conversation_id"))

    def test_convert_to_internal_request_rejects_stream_token_ids(self):
        for field in ("return_prompt_token_ids", "return_token_ids"):
            req = _user_request(stream=True, **{field: True})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.chat._convert_to_internal_request(req, self.fastapi_request)

    def test_validate_request_rejects_sampling_mask_without_meta_info(self):
        req = _user_request(return_sampling_mask=True)

        self.assertEqual(
            self.chat._validate_request(req),
            "return_sampling_mask requires return_meta_info=true.",
        )

    def test_validate_request_bounds_top_logprobs_to_vocab(self):
        """top_logprobs outside [0, vocab_size] must be a 400, not a topk that
        kills the scheduler."""
        for top_logprobs, ok in ((32001, False), (0, True), (32000, True)):
            with self.subTest(top_logprobs=top_logprobs):
                req = _user_request(logprobs=True, top_logprobs=top_logprobs)
                error = self.chat._validate_request(req)
                if ok:
                    self.assertIsNone(error)
                else:
                    self.assertEqual(
                        error,
                        f"top_logprobs must be in [0, 32000], got {top_logprobs}.",
                    )

    def test_convert_to_internal_request_rejects_stream_return_meta_info(self):
        req = _user_request(stream=True, return_meta_info=True)

        with self.assertRaisesRegex(
            ValueError, "return_meta_info is not supported with streaming"
        ):
            self.chat._convert_to_internal_request(req, self.fastapi_request)

    def test_convert_to_internal_request_input_ids_bypasses_template(self):
        self.tm.tokenizer = None
        req = _user_request(
            input_ids=[101, 102, 103],
            stop=["STOP"],
            return_prompt_token_ids=True,
            cache_salt="tenant-a",
            extra_key="classification",
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted, processed = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

        self.assertEqual(processed, req)
        self.assertEqual(adapted.input_ids, [101, 102, 103])
        self.assertTrue(adapted.return_prompt_token_ids)
        self.assertEqual(adapted.sampling_params["stop"], ["STOP"])
        self.assertEqual(adapted.cache_salt, "tenant-a")
        self.assertEqual(adapted.extra_key, "classification")
        conv_mock.assert_not_called()

    def test_process_messages_records_template_reasoning_state(self):
        self.chat.default_chat_template_kwargs = {"thinking": True}
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=False
        )
        self.chat.reasoning_parser = "deepseek-v3"
        request = _user_request("What is 2+2?")
        rendered = MessageProcessingResult(
            prompt="prompt",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

        with patch.object(
            self.chat, "_apply_conversation_template", return_value=rendered
        ):
            processed = self.chat._process_messages(request, is_multimodal=False)

        self.assertTrue(processed.require_reasoning)

    def test_default_chat_template_kwargs_overridden_per_request(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.default_chat_template_kwargs = {"enable_thinking": False}

        req = _user_request(
            "What is 2+2?", chat_template_kwargs={"enable_thinking": True}
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertIs(kwargs["enable_thinking"], True)

    def test_template_tool_call_grammar_covers_skipped_reasoning(self):
        """Output from the message start must open with the reasoning, and calls
        after it take the tool-call grammar."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        call = (
            " to=get_weather<|channel|>analysis <|constrain|>xml<|message|>"
            '<rfl:parameter name="city">\nParis\n</rfl:parameter>'
        )
        full_call = "<|start|>assistant" + call
        thought = "<|channel|>analysis<|message|>Plan<|end|>"
        for prompt, from_start, texts in (
            (
                "<|start|>assistant",
                True,
                {call: False, thought + full_call: True, " " + "Paris": False},
            ),
            (
                "<|start|>assistant<|channel|>analysis<|message|>So",
                False,
                # The reasoning closer already wrote <|start|>assistant.
                {call: True, full_call: False},
            ),
        ):
            with self.subTest(prompt=prompt):
                adapted, _ = self._convert_rendered_as(
                    prompt,
                    _user_request("hi", tools=[_WEATHER_TOOL], tool_choice="required"),
                )
                params = adapted.sampling_params

                self.assertIs(adapted.require_reasoning, True)
                self.assertIs(
                    get_request_reasoning_in_grammar(params.get("custom_params")),
                    from_start,
                )
                grammar = Grammar.from_structural_tag(params["structural_tag"])
                for text, expected in texts.items():
                    self.assertIs(
                        _is_grammar_accept_string(grammar, text), expected, text
                    )

    def test_muse_template_states_the_json_format_or_the_answer_goes_unframed(self):
        """Only Muse's frame, which leaves the model to learn the format from the
        template, passes response_format to it; a template that does not read it
        keeps main's unframed grammar instead of a frame the model was not told."""
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        req = _user_request("hi", response_format={"type": "json_object"})
        for parser, template, passes_format, frame in (
            ("muse", "{{ response_format }}", True, None),
            ("muse", "{{ messages }}", True, ANSWER_FRAME_OFF),
            ("qwen3", "{{ response_format }}", False, None),
        ):
            with self.subTest(parser=parser, template=template):
                self.tm._config_overrides["reasoning_parser"] = parser
                self.tm.tokenizer.chat_template = template
                self.chat = OpenAIServingChat(self.tm, self.template_manager)

                self.chat._process_messages(req, is_multimodal=False)
                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertIs("response_format" in kwargs, passes_format)

                adapted, _ = self._convert_rendered_as("<|start|>assistant", req)
                custom_params = adapted.sampling_params.get("custom_params")
                self.assertEqual(get_request_answer_frame(custom_params), frame)

    def test_template_turn_grammar_frames_unconstrained_turns(self):
        """Beam holds every turn nothing else constrains to the template's framing,
        opening with the reasoning; other template parsers leave it unconstrained."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        thought = "<|channel|>analysis<|message|>Plan<|end|>"
        answer = "<|start|>assistant<|channel|>final<|message|>Sunny<|return|>"
        call = (
            "<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml"
            '<|message|><rfl:parameter name="city">\nParis\n</rfl:parameter><|call|>'
        )
        for fields, calls in (
            ({}, False),
            ({"tools": [_WEATHER_TOOL], "tool_choice": "none"}, False),
            ({"tools": [_WEATHER_TOOL]}, True),
        ):
            with self.subTest(fields=fields):
                adapted, _ = self._convert_rendered_as("<|start|>assistant", **fields)
                grammar = Grammar.from_structural_tag(
                    adapted.sampling_params["structural_tag"]
                )
                self.assertTrue(_is_grammar_accept_string(grammar, thought + answer))
                self.assertIs(_is_grammar_accept_string(grammar, thought + call), calls)
                self.assertFalse(_is_grammar_accept_string(grammar, answer))
                self.assertFalse(_is_grammar_accept_string(grammar, "Sunny"))

        adapted, _ = self._convert_rendered_as(
            "<|start|>assistant", tools=[_WEATHER_TOOL], regex=".*"
        )
        self.assertNotIn("structural_tag", adapted.sampling_params)
        with envs.SGLANG_ENABLE_RESPONSE_TEMPLATE_TURN_GRAMMAR.override(False):
            adapted, _ = self._convert_rendered_as("<|start|>assistant")
        self.assertNotIn("structural_tag", adapted.sampling_params)
        self.tm._config_overrides["grammar_backend"] = "llguidance"
        adapted, _ = self._convert_rendered_as("<|start|>assistant")
        self.assertNotIn("structural_tag", adapted.sampling_params)
        del self.tm._config_overrides["grammar_backend"]

        self._use_delimited_response_template(
            "response_template", tool_call_parser="response_template"
        )
        adapted, _ = self._convert_rendered_as("<assistant>", tools=[_WEATHER_TOOL])
        self.assertNotIn("structural_tag", adapted.sampling_params)

    def test_template_turn_grammar_continues_the_final_answer(self):
        """A continued final message resumes inside the answer, whose grammar
        covers only the rest of it."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        tokenizer = self.tm.tokenizer
        tokenizer.encode.side_effect = lambda text, **_: [text]
        for prompt, resumed in (
            ("<|start|>assistant", "<|channel|>final<|message|>The capital is "),
            ("<|start|>assistant<|channel|>analysis<|message|>", "The capital is "),
        ):
            with self.subTest(prompt=prompt):
                tokenizer.decode.return_value = prompt
                self.assertEqual(
                    self.chat._append_assistant_prefix_to_prompt_ids(
                        [0], "The capital is "
                    ),
                    [0, resumed],
                )

        prompt = "<|start|>assistant<|channel|>final<|message|>The capital is "
        continued = {
            "messages": [
                {"role": "user", "content": "Capital?"},
                {"role": "assistant", "content": "The capital is "},
            ],
            "continue_final_message": True,
        }
        adapted, _ = self._convert_rendered_as(prompt, **continued)
        grammar = Grammar.from_structural_tag(adapted.sampling_params["structural_tag"])
        self.assertFalse(adapted.require_reasoning)
        self.assertTrue(_is_grammar_accept_string(grammar, "Paris.<|return|>"))
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, "Paris.<|end|><|start|>assistant<|channel|>final<|message|>"
            )
        )
        # With tools, the rest of the answer is still served as generated.
        for separate in (True, False):
            for stream, incremental in ((False, False), (True, True)):
                with self.subTest(
                    separate=separate, stream=stream, incremental=incremental
                ):
                    served = self._served(
                        self._stopped_on_token("Paris.", 2),
                        stream,
                        incremental=incremental,
                        prompt=prompt,
                        tools=[_WEATHER_TOOL],
                        separate_reasoning=separate,
                        **continued,
                    )
                    self.assertEqual(served, ("", "Paris.", []))

    def test_jinja_uses_openai_tool_schema_first(self):
        """Ensure Jinja chat templates receive OpenAI-shaped tools by default."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        req = _addition_request()

        self.chat._process_messages(req, is_multimodal=False)

        expected_tools = [tool.model_dump() for tool in req.tools]
        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["tools"], expected_tools)

    def test_glm47_without_tools_has_no_tool_call_constraint(self):
        """A plain GLM47 chat must not get the full-assistant EBNF: its
        terminal state finishes the request even under ignore_eos."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.tool_call_parser = "glm47"

        req = _user_request("What is 2+2?")

        processed = self.chat._process_messages(req, is_multimodal=False)

        self.assertIsNone(processed.tool_call_constraint)

    def test_glm47_full_assistant_opt_out_preserves_required_fallback(self):
        self.chat.tool_call_parser = "glm47"
        tool = {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        named = ToolChoice(function=ToolChoiceFuncName(name="weather"))
        for enabled in (True, False):
            for tools, choice in (
                ([], "none"),
                ([tool], "none"),
                ([tool], "auto"),
                ([tool], "required"),
                ([tool], named),
            ):
                with (
                    self.subTest(enabled=enabled, tools=bool(tools), choice=choice),
                    envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.override(
                        enabled
                    ),
                    patch(
                        "sglang.srt.function_call.glm47_moe_detector._glm47_native_structural_tag_available",
                        return_value=False,
                    ),
                ):
                    request = ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "Weather?"}],
                        input_ids=[1, 2, 3],
                        tools=tools,
                        tool_choice=choice,
                    )
                    processed = self.chat._process_messages(
                        request, is_multimodal=False
                    )
                    constraint = processed.tool_call_constraint
                    if enabled and tools and choice != "none":
                        self.assertEqual(constraint[0], "full_assistant_ebnf")
                    elif choice == "required" or isinstance(choice, ToolChoice):
                        self.assertEqual(constraint[0], "json_schema")
                    else:
                        self.assertIsNone(constraint)

    def test_jinja_tool_schema_fallback_to_flat_function(self):
        """Fallback to function-only schema when template rejects OpenAI wrapper."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        req = _addition_request()

        self.tm.tokenizer.apply_chat_template.side_effect = [
            RuntimeError("template expects flat tools format"),
            [1, 2, 3],
        ]

        self.chat._process_messages(req, is_multimodal=False)

        first_tools = self.tm.tokenizer.apply_chat_template.call_args_list[0].kwargs[
            "tools"
        ]
        second_tools = self.tm.tokenizer.apply_chat_template.call_args_list[1].kwargs[
            "tools"
        ]
        self.assertEqual(first_tools, [tool.model_dump() for tool in req.tools])
        self.assertEqual(
            second_tools, [tool.function.model_dump() for tool in req.tools]
        )

    def test_cached_tool_call_constraint_rebuilds_on_any_build_input_change(self):
        """A cached tool-call constraint equals a cold build, and changing any
        tool field or request setting the build reads must rebuild it."""
        self.chat.tool_call_parser = "qwen3_coder"
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "maxLength": 32}},
                    "required": ["city"],
                },
                "strict": True,
            },
        }

        def body(tool=tool, **fields):
            return {
                "model": "x",
                "messages": [{"role": "user", "content": "hi"}],
                "input_ids": [1, 2, 3],
                "tools": [tool],
                **fields,
            }

        def changed(path, value):
            changed_tool = copy.deepcopy(tool)
            *parents, leaf = path
            node = changed_tool
            for key in parents:
                node = node[key]
            node[leaf] = value
            return changed_tool

        def constraint(chat, request_body):
            request = ChatCompletionRequest(**copy.deepcopy(request_body))
            result = chat._process_messages(request, is_multimodal=False)
            return request.to_sampling_params(
                stop=[],
                model_generation_config={},
                tool_call_constraint=result.tool_call_constraint,
            ).get("structural_tag")

        def cold(request_body):
            chat = OpenAIServingChat(self.tm, self.template_manager)
            chat.tool_call_parser = self.chat.tool_call_parser
            chat.reasoning_parser = self.chat.reasoning_parser
            chat._reasoning_detector = self.chat._reasoning_detector
            return constraint(chat, request_body)

        tool_changes = {
            "type": changed(("type",), "custom"),
            "defer_loading": changed(("defer_loading",), True),
            "function.name": changed(("function", "name"), "get_time"),
            "function.description": changed(("function", "description"), "Other"),
            "function.parameters": changed(
                ("function", "parameters", "properties", "city", "maxLength"), 8
            ),
            "function.strict": changed(("function", "strict"), False),
            "function.defer_loading": changed(("function", "defer_loading"), True),
            "function.key_order": {
                "type": "function",
                "function": dict(reversed(list(tool["function"].items()))),
            },
        }
        self.assertEqual(
            set(tool_changes),
            {name for name in Tool.model_fields if name != "function"}
            | {f"function.{name}" for name in Function.model_fields},
        )
        variants = {
            name: body(changed_tool) for name, changed_tool in tool_changes.items()
        }
        variants["tool_choice"] = body(
            tool_choice={"type": "function", "function": {"name": "get_weather"}}
        )
        variants["parallel_tool_calls"] = body(parallel_tool_calls=False)

        with patch.object(
            FunctionCallParser,
            "get_structure_constraint",
            autospec=True,
            side_effect=FunctionCallParser.get_structure_constraint,
        ) as build:
            first = constraint(self.chat, body())
            self.assertEqual(constraint(self.chat, body()), first)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(first, cold(body()))

            for name, request_body in variants.items():
                with self.subTest(changed=name):
                    calls = build.call_count
                    self.assertEqual(
                        constraint(self.chat, request_body), cold(request_body)
                    )
                    self.assertEqual(build.call_count, calls + 2)
            with self.subTest(changed="tool strict level"):
                with envs.SGLANG_TOOL_STRICT_LEVEL.override(2):
                    calls = build.call_count
                    constraint(self.chat, body())
                    self.assertEqual(build.call_count, calls + 1)
            with self.subTest(changed="reasoning detector"):
                self.chat.reasoning_parser = "qwen3"
                self.chat._reasoning_detector = ReasoningParser(
                    model_type="qwen3", stream_reasoning=True
                ).detector
                stripped = constraint(self.chat, body())
                self.assertNotEqual(stripped, first)
                self.assertEqual(stripped, cold(body()))

    def test_glm47_full_assistant_ebnf_cached_and_keyed_on_all_inputs(self):
        """GLM-4.7 EBNF caches identical requests, splits on inputs, and isolates flag toggles."""
        self.chat.tool_call_parser = "glm47"
        tools = [
            _WEATHER_TOOL,
            {"type": "function", "function": {"name": "get_time"}},
        ]

        def constraint_for(chat, **fields):
            req = _user_request("hi", input_ids=[1, 2, 3], tools=tools, **fields)
            return chat._process_messages(req, is_multimodal=False).tool_call_constraint

        def cold(**fields):
            chat = OpenAIServingChat(self.tm, self.template_manager)
            chat.tool_call_parser = "glm47"
            return constraint_for(chat, **fields)

        with (
            envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.override(True),
            patch.object(
                FunctionCallParser,
                "get_structure_constraint",
                autospec=True,
                side_effect=FunctionCallParser.get_structure_constraint,
            ) as build,
        ):
            first = constraint_for(self.chat)
            self.assertEqual(first[0], "full_assistant_ebnf")
            self.assertIsInstance(first[1], str)
            self.assertEqual(constraint_for(self.chat), first)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(first, cold())

            variants = {
                "required": {"tool_choice": "required"},
                "named": {
                    "tool_choice": ToolChoice(
                        function=ToolChoiceFuncName(name="get_weather")
                    )
                },
                "thinking_false": {"chat_template_kwargs": {"enable_thinking": False}},
                "parallel_false": {"parallel_tool_calls": False},
            }
            for name, fields in variants.items():
                with self.subTest(variant=name):
                    calls = build.call_count
                    built = constraint_for(self.chat, **fields)
                    self.assertEqual(built[0], "full_assistant_ebnf")
                    self.assertNotEqual(built, first)
                    self.assertEqual(build.call_count, calls + 1)
                    self.assertEqual(constraint_for(self.chat, **fields), built)
                    self.assertEqual(build.call_count, calls + 1)
                    self.assertEqual(built, cold(**fields))

        req_kwargs = {
            "tool_choice": "required",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with patch(
            "sglang.srt.function_call.glm47_moe_detector._glm47_native_structural_tag_available",
            return_value=False,
        ):
            with envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.override(True):
                auto_on = constraint_for(self.chat, tool_choice="auto")
                req_on = constraint_for(self.chat, **req_kwargs)
                self.assertEqual(auto_on[0], "full_assistant_ebnf")
                self.assertEqual(req_on[0], "full_assistant_ebnf")
            with envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.override(False):
                self.assertIsNone(constraint_for(self.chat, tool_choice="auto"))
                self.assertEqual(
                    constraint_for(self.chat, **req_kwargs)[0], "json_schema"
                )
            with envs.SGLANG_ENABLE_GLM47_FULL_ASSISTANT_CONSTRAINT.override(True):
                self.assertEqual(constraint_for(self.chat, tool_choice="auto"), auto_on)
                self.assertEqual(constraint_for(self.chat, **req_kwargs), req_on)

    def test_unconstrained_auto_tool_choice_stays_unkeyed(self):
        """Auto mode on non-GLM parsers (including parses_required_natively) skips keying."""
        for parser_name in ("qwen", "qwen4"):
            with self.subTest(tool_call_parser=parser_name):
                self.chat.tool_call_parser = parser_name
                req = _user_request(
                    "hi", input_ids=[1, 2, 3], tools=[_WEATHER_TOOL], tool_choice="auto"
                )
                with patch(
                    "sglang.srt.entrypoints.openai.serving_chat.tool_call_constraint_key"
                ) as key_fn:
                    processed = self.chat._process_messages(req, is_multimodal=False)
                self.assertIsNone(processed.tool_call_constraint)
                self.assertEqual(key_fn.call_count, 0)
                self.assertEqual(len(self.chat._tool_call_constraint_cache._entries), 0)

    def test_dsv32_tool_choice_none_omits_message_tools_from_prompt(self):
        """A tool declared on a message must not reach the prompt when
        tool_choice="none" turns tool-call parsing off."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        tool = {
            "type": "function",
            "function": {
                "name": "calculator",
                "parameters": {"type": "object"},
            },
        }

        self.chat.chat_encoding_spec = "dsv32"
        for tool_choice, expects_tools in (("none", False), ("auto", True)):
            with self.subTest(tool_choice=tool_choice):
                self.tm.tokenizer.encode.reset_mock()
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        {
                            "role": "developer",
                            "content": "Follow the request.",
                            "tools": [tool],
                        },
                        {"role": "user", "content": "Solve 100 / 7."},
                    ],
                    tool_choice=tool_choice,
                )

                self.chat._process_messages(request, is_multimodal=False)

                prompt = self.tm.tokenizer.encode.call_args.args[0]
                self.assertEqual("calculator" in prompt, expects_tools)

    _WORD_ANSWER_SCHEMA = {
        "type": "object",
        "properties": {"word": {"type": "string"}},
        "required": ["word"],
        "additionalProperties": False,
    }

    def _auto_json_params(
        self,
        parser_name,
        strict,
        enable_thinking=False,
        schema=None,
        prefix=None,
        tool_choice="auto",
        response_format=None,
        tool=None,
        **fields,
    ):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.chat.tool_call_parser = parser_name
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        msgs = [{"role": "user", "content": "Read note.txt, report the word."}]
        if prefix is not None:
            msgs.append({"role": "assistant", "content": prefix})
        fmt = response_format or {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": schema or self._WORD_ANSWER_SCHEMA,
            },
        }
        req = ChatCompletionRequest(
            model="x",
            messages=msgs,
            continue_final_message=prefix is not None,
            tools=[tool or self._read_file_tool(strict=strict)],
            tool_choice=tool_choice,
            response_format=fmt,
            chat_template_kwargs={"enable_thinking": enable_thinking},
            **fields,
        )
        self._processed = p = self.chat._process_messages(req, is_multimodal=False)
        return req.to_sampling_params(
            stop=p.stop,
            model_generation_config={},
            tool_call_constraint=p.tool_call_constraint,
            renderer_handles_response_format=self.chat._renders_response_format(),
            tool_call_constraint_covers_answer=p.tool_call_constraint_covers_answer,
        )

    def _assert_grammar(self, grammar, cases, prefix=""):
        for out, ok in cases:
            with self.subTest(out=out):
                self.assertEqual(_is_grammar_accept_string(grammar, prefix + out), ok)

    def test_glm47_auto_tools_with_json_answer_keeps_tools_callable(self):
        """tool_choice="auto" plus a JSON response_format leaves tools callable."""
        for thinking in (False, True):
            params = self._auto_json_params("glm47", False, enable_thinking=thinking)
            self.assertNotIn("json_schema", params)
            self.assertTrue(params["ebnf_full_assistant"])
            self._assert_grammar(
                Grammar.from_ebnf(params["ebnf"]),
                (
                    (self._GLM_CALL, True),
                    ('{"word": "banana"}', True),
                    ("The word is banana.", False),
                    ('{"other": "banana"}', False),
                    ("The word is banana." + self._GLM_CALL, False),
                ),
                prefix="Plan.</think>" if thinking else "",
            )

    _KIMI_RESP_OPEN = "<|open|>response<|sep|>"
    _KIMI_RESP_CLOSE = "<|close|>response<|sep|>"
    _KIMI_THINK_CLOSE = "<|close|>think<|sep|>"
    _KIMI_MSG_END = "<|close|>response<|sep|><|close|>message<|sep|>"
    _KIMI_TAGS = (_KIMI_RESP_OPEN, _KIMI_RESP_CLOSE, _KIMI_THINK_CLOSE, _KIMI_MSG_END)
    _KIMI_NOTE = [("read_file", {"path": "note.txt"})]
    _KIMI_READ_NOTE = (
        TOOLS_OPEN + '<|open|>call tool="read_file" index="1"<|sep|>'
        '<|open|>argument key="path" type="string"<|sep|>note.txt'
        "<|close|>argument<|sep|><|close|>call<|sep|>" + TOOLS_CLOSE
    )

    def _setup_kimi(self, reasoning_parser=None, toggle=None):
        self.chat.tool_call_parser = "kimi_k3"
        self.chat.reasoning_parser = reasoning_parser
        det_map = ReasoningParser.DetectorMap
        self.chat._reasoning_detector = (
            det_map[reasoning_parser]() if reasoning_parser else None
        )
        self.template_manager.force_reasoning = reasoning_parser is not None
        cfg = (
            {"special_case": "always"}
            if toggle == "always"
            else {"toggle_param": toggle, "default_enabled": True}
        )
        self.template_manager.reasoning_config = (
            ReasoningToggleConfig(**cfg) if toggle else None
        )

    def _assert_served_modes(self, raw_or_out, expected, **fields):
        label = raw_or_out if isinstance(raw_or_out, str) else raw_or_out["text"]
        for stream, inc in ((False, False), (True, False), (True, True)):
            with self.subTest(raw=label, stream=stream, incremental=inc):
                actual = self._served_answer(raw_or_out, stream, inc, **fields)
                self.assertEqual(actual, expected)

    def test_kimi_k3_auto_tools_with_json_answer_keeps_tools_callable(self):
        """The Kimi-K3 tag admits tools or a schema-shaped response."""
        self.chat.chat_encoding_spec = "kimi_k3"
        self.chat._encoding_adapter = self.chat._build_chat_encoding_adapter()
        params = self._auto_json_params("kimi_k3", True)
        self.assertNotIn("json_schema", params)
        self.assertNotIn(TOOLS_CLOSE, params["stop"] or ())
        call, rc = self._KIMI_READ_NOTE, self._KIMI_RESP_CLOSE
        self._assert_grammar(
            Grammar.from_structural_tag(params["structural_tag"]),
            (
                (call, True),
                (call + "extra", False),
                ('{"word": "banana"}' + rc, True),
                ('{"word": "' + TOOLS_CLOSE + '"}' + rc, True),
                ("The word is banana." + rc, False),
            ),
        )

    def test_auto_tools_with_json_answer_keeps_backend_checks(self):
        """Schemas or backends that cannot compile the combined grammar keep plain json_schema."""
        nul = {"type": "string", "pattern": "\x00"}
        uniq = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
        no_props = {"type": "object", "required": ["id"]}
        no_props = {"name": "f", "strict": True, "parameters": no_props}
        self.chat.chat_encoding_spec = "kimi_k3"
        self.chat._encoding_adapter = self.chat._build_chat_encoding_adapter()
        cases = (
            ("kimi_k3", {"tool": {"type": "function", "function": no_props}}, {}),
            ("glm47", {"schema": {"type": "string", "pattern": "(("}}, {}),
            ("glm47", {"schema": nul}, {}),
            ("kimi_k3", {"schema": nul}, {}),
            ("glm47", {"schema": uniq}, {}),
            ("kimi_k3", {"schema": uniq}, {}),
            ("hermes", {}, {}),  # has no combined grammar
            ("glm47", {}, {"grammar_backend": "outlines"}),
            ("kimi_k3", {}, {"grammar_backend": "outlines"}),
        )
        for parser_name, kwargs, config in cases:
            with self.subTest(parser=parser_name, config=config):
                self.tm._config_overrides.update(config)
                params = self._auto_json_params(
                    parser_name, parser_name == "kimi_k3", **kwargs
                )
                self.tm._config_overrides.clear()
                self.assertEqual(
                    json.loads(params["json_schema"]),
                    kwargs.get("schema", self._WORD_ANSWER_SCHEMA),
                )
                self.assertIsNone(params.get("ebnf"))
                self.assertIsNone(params.get("structural_tag"))
                if parser_name == "kimi_k3":
                    self.assertNotIn(TOOLS_CLOSE, params["stop"] or ())
                    self.assertIsNone(self._processed.section_stop)

    def test_kimi_k3_json_answer_without_combined_grammar_keeps_quoted_markers(self):
        """With JSON schema holding output alone, quoted channel markers stay text."""
        self.chat.tool_call_parser = "kimi_k3"
        self.tm._config_overrides["grammar_backend"] = "outlines"
        self.addCleanup(self.tm._config_overrides.clear)
        ro, rc, _, me = self._KIMI_TAGS
        for ans in (
            '{"word":"' + TOOLS_OPEN + '"}',
            '{"word":"' + ro + 'x"}',
            '{"word":"a' + rc + 'b"}',
        ):
            for raw in (ans + me, ro + ans + me):
                self._assert_served_modes(raw, ("", ans, []))

    def test_kimi_k3_forced_call_keeps_tools_stop_with_json_format(self):
        """Forced tool calls replace the JSON format and stop after the last call,
        outside the client's stop_regex, whose quota they would use up."""
        self.chat.chat_encoding_spec = "kimi_k3"
        self.chat._encoding_adapter = self.chat._build_chat_encoding_adapter()
        named = {"type": "function", "function": {"name": "read_file"}}
        schema_fmt = self._json_answer_fields()["response_format"]
        for tc, fmt in itertools.product(
            ("required", named), ({"type": "json_object"}, schema_fmt)
        ):
            with self.subTest(tool_choice=tc, format=fmt["type"]):
                params = self._auto_json_params(
                    "kimi_k3",
                    False,
                    tool_choice=tc,
                    response_format=fmt,
                    stop_regex=["x"],
                )
                self.assertNotIn("json_schema", params)
                self.assertNotIn(TOOLS_CLOSE, params["stop"] or ())
                self.assertEqual(params["stop_regex"], ["x"])
                self.assertEqual(
                    self._processed.section_stop, "<|close|>call<|sep|>" + TOOLS_CLOSE
                )

    def test_glm_auto_tools_with_json_answer_follows_effective_reasoning(self):
        """GLM-5.3 thinks even with enable_thinking=false."""
        self.chat.reasoning_parser = "glm45"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="always"
        )
        params = self._auto_json_params("glm47", False, enable_thinking=False)
        self._assert_grammar(
            Grammar.from_ebnf(params["ebnf"]),
            (('Plan.</think>{"word": "banana"}', True), ('{"word": "banana"}', False)),
        )

    def test_glm_json_answer_continuing_closed_thinking_opens_no_block(self):
        """Continuing closed thinking must not require a second think block."""
        self.chat.reasoning_parser = "glm45"
        self._toggle_enable_thinking()
        for prefix in ("Plan.</think>", [{"type": "text", "text": "Plan.</think>"}]):
            params = self._auto_json_params(
                "glm47", False, enable_thinking=True, prefix=prefix
            )
            self._assert_grammar(
                Grammar.from_ebnf(params["ebnf"]),
                (
                    (self._GLM_CALL, True),
                    ('{"word": "banana"}', True),
                    ('</think>{"word": "banana"}', False),
                ),
            )

    def test_glm_tool_strict_level_parameter_skips_non_strict_grammar(self):
        """SGLANG_TOOL_STRICT_LEVEL=2 enforces required params on non-strict tools."""
        from sglang.srt.environ import ToolStrictLevel, envs

        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.chat.tool_call_parser = "glm47"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
            req = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Read note.txt"}],
                tools=[self._read_file_tool(strict=False)],
                tool_choice="auto",
            )
            processed = self.chat._process_messages(req, is_multimodal=False)
            params = self._auto_json_params("glm47", False)
        # With a JSON answer it would be a second constraint, which Responses rejects.
        self.assertIn("json_schema", params)
        self.assertIsNone(self._processed.tool_call_constraint)
        self.assertEqual(processed.tool_call_constraint[0], "structural_tag")

    def test_auto_tools_with_json_answer_follows_whitespace_flags(self):
        """The server's JSON whitespace flags apply to the answer branch."""
        for flags, spaced, allowed in (
            ({"constrained_json_disable_any_whitespace": True}, "\n", False),
            ({"constrained_json_max_whitespace_cnt": 1}, " ", True),
            ({"constrained_json_max_whitespace_cnt": 1}, "    ", False),
        ):
            cases = (('{"word":%s"hi"}' % spaced, allowed), ('{"word": "hi"}', True))
            with get_context().override_server_args(**flags):
                kimi = self._auto_json_params("kimi_k3", True)
                glm = self._auto_json_params("glm47", False)
            self._assert_grammar(
                Grammar.from_structural_tag(kimi["structural_tag"]),
                [
                    (self._KIMI_RESP_OPEN + a + self._KIMI_RESP_CLOSE, ok)
                    for a, ok in cases
                ],
            )
            self._assert_grammar(Grammar.from_ebnf(glm["ebnf"]), cases)

    def test_glm_auto_tools_with_json_answer_under_strict_thinking(self):
        """Only requests that reason under a reasoning parser skip full-assistant EBNF."""
        self._toggle_enable_thinking()
        for rp, thinking, combined in (
            ("glm45", True, False),
            ("glm45", False, True),
            (None, True, True),
        ):
            with self.subTest(reasoning_parser=rp, enable_thinking=thinking):
                self.chat.reasoning_parser = rp
                with get_context().override_server_args(enable_strict_thinking=True):
                    params = self._auto_json_params(
                        "glm47", False, enable_thinking=thinking
                    )
                if combined:
                    self.assertTrue(params["ebnf_full_assistant"])
                    self.assertIsNone(params.get("json_schema"))
                else:
                    self.assertEqual(
                        json.loads(params["json_schema"]), self._WORD_ANSWER_SCHEMA
                    )
                    self.assertIsNone(params.get("ebnf"))

    _READ_FILE_TOOL = {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    _GLM_CALL = "<tool_call>read_file<arg_key>path</arg_key><arg_value>note.txt</arg_value></tool_call>"

    def _read_file_tool(self, **function_fields):
        tool = self._READ_FILE_TOOL
        return {**tool, "function": {**tool["function"], **function_fields}}

    def _toggle_enable_thinking(self):
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )

    def _served_answer(self, raw_or_out, stream, incremental, **fields):
        out = (
            raw_or_out
            if isinstance(raw_or_out, dict)
            else self._stopped_on_token(raw_or_out, 1)
        )
        fields = {**self._json_answer_fields(), **fields}
        return self._served(out, stream, incremental=incremental, **fields)

    def _json_answer_fields(self):
        return {
            "tools": [self._READ_FILE_TOOL],
            "tool_choice": "auto",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": self._WORD_ANSWER_SCHEMA},
            },
        }

    def test_glm_json_answer_thinking_end_only_without_reasoning_parser(self):
        """Mark thinking end for tool parser only when no reasoning parser separates it."""
        self.chat.tool_call_parser = "glm47"
        self._toggle_enable_thinking()
        for rp, kw, sep, end in (
            (None, None, True, "</think>"),
            (None, {"enable_thinking": False}, True, ""),
            (None, None, False, "</think>"),
            ("glm45", None, True, ""),
            ("glm45", None, False, "</think>"),
        ):
            with self.subTest(reasoning_parser=rp, template_kwargs=kw, separate=sep):
                self.chat.reasoning_parser = rp
                _, req = self._convert_rendered_as(
                    "<assistant>",
                    chat_template_kwargs=kw,
                    separate_reasoning=sep,
                    **self._json_answer_fields(),
                )
                self.assertEqual(req._response_parser_thinking_end, end)

    def test_glm_json_answer_without_reasoning_parser_drops_thinking(self):
        """With no reasoning parser, leading thinking stays out of content."""
        self.chat.tool_call_parser = "glm47"
        call, note = self._GLM_CALL, self._KIMI_NOTE
        cut_off = self._stopped_on_token("Plan the", 1)
        cut_off["meta_info"]["finish_reason"] = {"type": "length", "length": 2}
        qtc = '{"word": "<tool_call>"}'
        for output, expected in (
            ('Plan.</think>{"word": "banana"}', ("", '{"word": "banana"}', [])),
            ('Plan.</think>{"word": "a</think>b"}', ("", '{"word": "a</think>b"}', [])),
            ("Plan.</think>" + qtc, ("", qtc, [])),
            ("Plan.</think>" + call, ("", "", note)),
            (cut_off, ("", "", [])),
        ):
            self._assert_served_modes(output, expected)

    def test_glm_json_answer_unseparated_keeps_thinking_before_calls(self):
        """Unseparated thinking without a reasoning parser stays before calls."""
        self.chat.tool_call_parser = "glm47"
        call, note = self._GLM_CALL, self._KIMI_NOTE
        cut_off = self._stopped_on_token("Plan the", 1)
        cut_off["meta_info"]["finish_reason"] = {"type": "length", "length": 2}
        qtc = '{"word": "<tool_call>"}'
        cases = [
            ("Plan.</think>" + call, ("", "Plan.</think>", note)),
            ('Plan.</think>{"word": "hi"}', ("", '{"word": "hi"}', [])),
            ("Plan.</think>" + qtc, ("", qtc, [])),
            (
                "I may <tool_call> later.</think>" + call,
                ("", "I may <tool_call> later.</think>", note),
            ),
            (cut_off, ("", "Plan the", [])),
        ]
        for text in ("Plan.</think>", "Plan.</think> \n", "Plan.</think><tool_"):
            stopped = self._stopped_on_token(text, 1)
            stopped["meta_info"]["finish_reason"] = {"type": "length", "length": 3}
            cases.append((stopped, ("", text, [])))
        for output, expected in cases:
            self._assert_served_modes(output, expected, separate_reasoning=False)
        parser = FunctionCallParser(
            [Tool.model_validate(self._READ_FILE_TOOL)],
            "glm47",
            thinking_end="</think>",
            keep_thinking_before_calls=True,
        )
        streamed = "".join(
            parser.parse_stream_chunk(c)[0] for c in "Plan.</think><tool_call>"
        )
        streamed += parser.parse_stream_end()[0]
        self.assertTrue(streamed.startswith("Plan.</think>"), streamed)

    def test_glm_json_answer_with_reasoning_parser_parses_calls_by_turn(self):
        """With glm45, quoted markers stay answers and calls keep thinking."""
        self.chat.tool_call_parser = "glm47"
        self.chat.reasoning_parser = "glm45"
        self._toggle_enable_thinking()
        call, note = self._GLM_CALL, self._KIMI_NOTE
        qtc = '{"word": "<tool_call>"}'
        quoted = '{"word": "<tool_call>ping</tool_call>"}'
        off = {"enable_thinking": False}
        for raw, sep, kw, expected in (
            ("Plan.</think>" + qtc, True, None, ("Plan.", qtc, [])),
            ("Plan.</think>" + call, False, None, ("", "Plan.</think>", note)),
            (call, False, None, ("", "", note)),
            ("Plan." + call, False, None, ("", "Plan.", note)),
            ('Plan.</think>{"word": "hi"}', False, None, ("", '{"word": "hi"}', [])),
            ("Plan.</think>" + qtc, False, None, ("", qtc, [])),
            (quoted, False, off, ("", quoted, [])),
            (call, False, off, ("", "", note)),
        ):
            self._assert_served_modes(
                raw, expected, separate_reasoning=sep, chat_template_kwargs=kw
            )

    def test_kimi_k3_json_answer_content_matches_streaming(self):
        """Kimi-K3 answers drop only response markers and keep quoted openers."""
        self._setup_kimi("kimi_k3")
        ro, _, tc, me = self._KIMI_TAGS
        for ans in ('{"word": "hi"}', '{"word": "' + ro + 'hi"}'):
            output = self._stopped_on_token("Plan." + tc + ro + ans + me, 1)
            for sep, expected in (
                (True, ("Plan.", ans, [])),
                (False, ("", "Plan." + tc + ans, [])),
            ):
                for stream in (False,) if ro in ans else (False, True):
                    with self.subTest(ans=ans, separate=sep, stream=stream):
                        served = self._served(
                            output,
                            stream,
                            tools=[self._READ_FILE_TOOL],
                            separate_reasoning=sep,
                        )
                        self.assertEqual(served, expected)

    def test_kimi_k3_answer_without_tool_call_drops_response_markers(self):
        """With only kimi_k3 tool parser, response markers drop while quoted ones stay."""
        self.chat.tool_call_parser = "kimi_k3"
        ro, rc, tc, me = self._KIMI_TAGS
        quoted = '{"marker": "' + ro + rc + '"}'
        for raw, answer in (
            ('{"word": "hi"}' + me, None),
            ("Plan." + tc + ro + quoted + me, "Plan." + tc + quoted),
            (ro + quoted + "<|close|>response", quoted),
        ):
            with self.subTest(raw=raw):
                tool_calls, text, _ = self.chat._process_tool_calls(
                    text=raw,
                    tools=[self._READ_FILE_TOOL],
                    finish_reason={"type": "stop", "matched": None},
                    tool_choice="auto",
                )
                self.assertIsNone(tool_calls)
                self.assertEqual(text, answer or '{"word": "hi"}')

    def test_kimi_k3_framed_json_answer_keeps_quoted_markers_streamed_or_not(self):
        """Framed Kimi-K3 JSON answers drop only their own response markers."""
        ro, rc, tc, me = self._KIMI_TAGS
        answers = (
            '{"word": "' + ro + 'hi"}',
            '{"word": "a' + rc + 'b"}',
            '{"word": "x' + rc + '<|close|>message<|sep|>"}',
            '{"word": "' + TOOLS_OPEN + '"}',
            "Not JSON.",
        )
        for rp, prefix in ((None, ""), ("kimi_k3", "Plan." + tc)):
            self._setup_kimi(rp, toggle="always" if prefix else None)
            for ans, opened in itertools.product(answers, (True, False)):
                if opened or not prefix:
                    for sep in (False, True):
                        self._assert_served_modes(
                            prefix + (ro if opened else "") + ans + me,
                            ("Plan." if sep and prefix else "", ans, []),
                            separate_reasoning=sep,
                        )

    def test_kimi_k3_json_answer_cut_off_in_a_string_keeps_its_tail(self):
        """Text that looks like a marker at a length cutoff is still the string's."""
        ro, rc, tc, _ = self._KIMI_TAGS
        for rp, tail in itertools.product(
            (None, "kimi_k3"), ("<", "<|close|>resp", rc)
        ):
            self._setup_kimi(rp, toggle="always" if rp else None)
            ans = '{"word": "' + tail
            out = self._stopped_on_token((tc + ro if rp else "") + ans, 1)
            out["meta_info"]["finish_reason"] = {"type": "length", "length": 1}
            for sep in (False, True):
                self._assert_served_modes(out, ("", ans, []), separate_reasoning=sep)

    def test_kimi_k3_json_answer_unseparated_keeps_thinking_before_calls(self):
        """With separate_reasoning=false, Kimi-K3 keeps thinking only before calls."""
        self._setup_kimi("kimi_k3", toggle="always")
        ro, tc, me = self._KIMI_RESP_OPEN, self._KIMI_THINK_CLOSE, self._KIMI_MSG_END
        hi = '{"word": "hi"}'
        for raw, expected in (
            ("Plan." + tc + self._KIMI_READ_NOTE, ("", "Plan." + tc, self._KIMI_NOTE)),
            ("Plan." + tc + ro + hi + me, ("", hi, [])),
            ("Plan." + ro + hi + me, ("", hi, [])),
            ("Plan." + ro, ("", "", [])),
            ("Plan." + tc + ro, ("", "Plan." + tc, [])),
        ):
            self._assert_served_modes(raw, expected, separate_reasoning=False)

    def test_kimi_k3_json_answer_opener_only_at_the_channel_boundary(self):
        """Only boundary openers open the channel; quoted openers/closers stay text."""
        ro, tc, me = self._KIMI_RESP_OPEN, self._KIMI_THINK_CLOSE, self._KIMI_MSG_END
        quoted = '{"word": "' + ro + '"}'
        qpair = '{"word": "' + tc + ro + 'x"}'
        self._setup_kimi("kimi_k3", toggle="thinking")
        for thinking, raw, content in (
            (True, "Plan." + tc + ro + '{"word": "hi"}' + me, '{"word": "hi"}'),
            (True, "Plan." + tc + qpair + me, qpair),
            (True, ro + qpair + me, qpair),
            (False, quoted + me, quoted),
            (False, qpair + me, qpair),
            (False, ro + qpair + me, qpair),
        ):
            self._assert_served_modes(
                raw,
                ("", content, []),
                separate_reasoning=False,
                chat_template_kwargs={"thinking": thinking},
            )

    def test_kimi_k3_json_answer_parser_frees_without_the_collector(self):
        """A JSON-answer Kimi-K3 parser holds no reference cycle."""
        parser = FunctionCallParser(
            [Tool.model_validate(self._READ_FILE_TOOL)],
            "kimi_k3",
            json_answer_channel=True,
        )
        parser.parse_stream_chunk(self._KIMI_RESP_OPEN + '{"word": "hi"}')
        parser.parse_stream_end()
        detector = weakref.ref(parser.detector)
        gc.disable()
        try:
            del parser
            self.assertIsNone(detector())
        finally:
            gc.enable()

    def test_kimi_k3_json_answer_channel_holds_a_closer_before_tools(self):
        """An empty answer closed before tools streams no closer across split chunks."""
        raw = self._KIMI_RESP_OPEN + self._KIMI_RESP_CLOSE + self._KIMI_READ_NOTE
        split = raw.index("tools<|sep|>")
        for chunks in (
            [raw[:split], raw[split:]],
            [raw[: split - 3], raw[split - 3 : split], raw[split:]],
            list(raw),
        ):
            with self.subTest(chunks=len(chunks)):
                parser = FunctionCallParser(
                    [Tool.model_validate(self._READ_FILE_TOOL)],
                    "kimi_k3",
                    json_answer_channel=True,
                )
                out = [parser.parse_stream_chunk(c) for c in chunks] + [
                    parser.parse_stream_end()
                ]
                text = "".join(n for n, _ in out)
                names = [c.name for _, cs in out for c in cs if c.name]
                self.assertEqual((text, names), ("", ["read_file"]))

    def test_kimi_k3_json_answer_empty_response_before_calls(self):
        """An empty response before calls routes to tool calls, streamed or not."""
        ro, rc, tc, _ = self._KIMI_TAGS
        call, note = self._KIMI_READ_NOTE, self._KIMI_NOTE
        for rp, sep, raw, expected in (
            (None, True, ro + rc + call, ("", "", note)),
            (None, True, rc + call, ("", "", note)),
            ("kimi_k3", False, "Plan." + tc + ro + rc + call, ("", "Plan." + tc, note)),
            ("kimi_k3", False, "Plan." + ro + rc + call, ("", "Plan.", note)),
            ("kimi_k3", True, "Plan." + tc + ro + rc + call, ("Plan.", "", note)),
            ("kimi_k3", True, "Plan." + ro + rc + call, ("Plan.", "", note)),
        ):
            self._setup_kimi(rp, toggle="always" if rp else None)
            self._assert_served_modes(raw, expected, separate_reasoning=sep)

    def test_kimi_k3_json_answer_thinking_ends_at_the_reasoning_parser_closer(self):
        """Thinking from another parser ends only at its closer; separated, Kimi
        drops its opener."""
        self._setup_kimi("qwen3", toggle="enable_thinking")
        ro, _, _, me = self._KIMI_TAGS
        call, note, ans = self._KIMI_READ_NOTE, self._KIMI_NOTE, '{"word": "hi"}'
        self._assert_served_modes("Plan.</think>" + ro + ans + me, ("Plan.", ans, []))
        for thinking in (
            "Plan.",
            "Say " + ro + " then.",
            "Use " + TOOLS_OPEN + " maybe.",
            "Close " + self._KIMI_THINK_CLOSE + " here.",
        ):
            for raw, content, calls in (
                (thinking + "</think>" + ro + ans + me, ans, []),
                (thinking + "</think>" + call, thinking + "</think>", note),
            ):
                self._assert_served_modes(
                    raw, ("", content, calls), separate_reasoning=False
                )

    def test_kimi_k3_json_answer_thinking_ends_at_the_request_effort_closer(self):
        """k2_horizon closes thinking with the token of the request's effort."""
        self._setup_kimi("k2_horizon", toggle="enable_thinking")
        ro, me, ans = self._KIMI_RESP_OPEN, self._KIMI_MSG_END, '{"word": "hi"}'
        for effort, think_end in (
            ("medium", "</ifm|think_fast>"),
            ("low", "</ifm|think_faster>"),
            ("high", "</ifm|think>"),
        ):
            self._assert_served_modes(
                "Plan." + think_end + ro + ans + me,
                ("", ans, []),
                separate_reasoning=False,
                reasoning_effort=effort,
            )

    def test_validate_request_accepts_draft07_schema_identifiers(self):
        """A plain-name ``$id`` fragment is valid draft-07 but fails the 2020-12
        metaschema; it constrains nothing, so the tool is accepted."""
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {
                            "$id": "#lookup",
                            "type": "object",
                            "properties": {"q": {"type": "string"}},
                        },
                    },
                }
            ],
        )

        self.assertIsNone(self.chat._validate_request(request))

    def test_message_tools_participate_in_validation_across_encodings(self):
        tool = {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object"},
            },
        }
        messages = [
            {"role": "system", "content": "", "tools": [tool]},
            {"role": "user", "content": "Weather?"},
        ]
        for chat_encoding_spec in (None, "dsv4", "dsv32", "kimi_k3"):
            with self.subTest(chat_encoding_spec=chat_encoding_spec):
                self.chat.chat_encoding_spec = chat_encoding_spec
                automatic = ChatCompletionRequest(
                    model="x", messages=messages, tool_choice=None
                )
                self.assertEqual(automatic.tool_choice, "auto")
                self.assertIsNone(self.chat._validate_request(automatic))

                required = ChatCompletionRequest(
                    model="x", messages=messages, tool_choice="required"
                )
                self.assertIsNone(self.chat._validate_request(required))

                duplicate = ChatCompletionRequest(
                    model="x",
                    messages=messages,
                    tools=[tool],
                    tool_choice="required",
                )
                self.assertEqual(
                    self.chat._validate_request(duplicate),
                    "Tool names must be unique across request and message tools.",
                )

    def test_dsv32_continues_a_lone_assistant_message(self):
        """Continuing a request whose only message is the assistant one leaves
        the dsv32 encoder an empty history; inserting the leading system
        message indexed into it (IndexError, a 500)."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.chat.chat_encoding_spec = "dsv32"
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "assistant", "content": "Sure,", "prefix": True}],
        )
        self.chat._process_messages(request, is_multimodal=False)

    def test_dsv32_default_thinking_sets_the_grammar_gate(self):
        """The dsv32 encoder opens the prompt's thinking block from the same
        resolved setting as dsv4/dsv41 (thinking kwarg, then the server
        default), so the scheduler's grammar gate must follow it too."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.server_args.reasoning_parser = "deepseek-v3"
        chat = OpenAIServingChat(self.tm, self.template_manager)
        chat.chat_encoding_spec = "dsv32"
        for kwargs, expected in ((None, True), ({"thinking": False}, False)):
            with (
                self.subTest(kwargs=kwargs),
                envs.SGLANG_DEFAULT_THINKING.override(True),
            ):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    chat_template_kwargs=kwargs,
                )
                processed = chat._process_messages(request, is_multimodal=False)
                rendered = self.tm.tokenizer.encode.call_args.args[0]
                self.assertTrue(
                    rendered.endswith("<think>" if expected else "</think>"),
                    rendered[-80:],
                )
                self.assertEqual(processed.require_reasoning, expected)

    def test_history_tool_call_arguments_must_be_a_json_object(self):
        """History tool call arguments must parse to a JSON object, for Jinja
        templates and the DeepSeek encoders alike; an object-shaped OpenAI JSON
        string reaches a Jinja template as a dict."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        def request(arguments):
            call = {"name": "get_weather", "arguments": arguments}
            return ChatCompletionRequest(
                model="x",
                messages=[
                    {"role": "user", "content": "Where is it raining?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": call}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
            )

        for spec in (None, "dsv32"):
            self.chat.chat_encoding_spec = spec
            for arguments in ('"Beijing"', '["Beijing"]'):
                with self.subTest(spec=spec, arguments=arguments):
                    self.tm.tokenizer.apply_chat_template.reset_mock()
                    with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                        self.chat._process_messages(
                            request(arguments), is_multimodal=False
                        )
                    self.tm.tokenizer.apply_chat_template.assert_not_called()
            with self.subTest(spec=spec, arguments="object"):
                self.chat._process_messages(
                    request('{"city": "Beijing"}'), is_multimodal=False
                )
                if spec is None:
                    messages = self.tm.tokenizer.apply_chat_template.call_args.args[0]
                    self.assertEqual(
                        messages[1]["tool_calls"][0]["function"]["arguments"],
                        {"city": "Beijing"},
                    )

    def test_stop_str_isolation_between_requests(self):
        """Test that stop strings from one request don't affect subsequent requests.

        This tests the fix for the bug where conv.stop_str was being mutated globally,
        causing stop strings from one request to persist in subsequent requests.
        """
        # Mock conversation template with initial stop_str
        initial_stop_str = ["\n"]

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            # Create a mock conversation object that will be returned by generate_chat_conv
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_ins.image_data = None
            conv_ins.audio_data = None
            conv_ins.modalities = []
            conv_ins.stop_str = (
                initial_stop_str.copy()
            )  # Template's default stop strings
            conv_mock.return_value = conv_ins

            # First request with additional stop string
            req1 = _user_request("First request", stop=["CUSTOM_STOP"])

            # Call the actual _apply_conversation_template method (not mocked)
            result1 = self.chat._apply_conversation_template(req1, is_multimodal=False)

            # Verify first request has both stop strings
            expected_stop1 = initial_stop_str + ["CUSTOM_STOP"]
            self.assertEqual(result1.stop, expected_stop1)

            # Verify the original template's stop_str wasn't mutated after first request
            self.assertEqual(conv_ins.stop_str, initial_stop_str)

            # Second request without additional stop string
            req2 = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Second request"}],
                # No custom stop strings
            )
            result2 = self.chat._apply_conversation_template(req2, is_multimodal=False)

            # Verify second request only has original stop strings (no CUSTOM_STOP from req1)
            self.assertEqual(result2.stop, initial_stop_str)
            self.assertNotIn("CUSTOM_STOP", result2.stop)
            self.assertEqual(conv_ins.stop_str, initial_stop_str)

    def _remaining_weather_args(self, arguments):
        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())
        mock_detector.prev_tool_call_arr = [
            {"name": "get_weather", "arguments": arguments}
        ]
        mock_detector.streamed_args_for_tool = [
            '{"location": "San Francisco"'  # Partial arguments streamed so far
        ]
        mock_parser.detector = mock_detector
        content = {"meta_info": {"id": "chatcmpl-test123"}}
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )
        self.assertIsNotNone(result, "Should return chunk with remaining arguments")
        return result

    def test_unstreamed_tool_args_completion(self):
        """Test that remaining tool call arguments are sent when generation finishes."""

        result = self._remaining_weather_args(
            {"location": "San Francisco", "unit": "celsius"}
        )

        # Parse the result to verify content
        self.assertTrue(result.startswith("data: "))
        chunk = json.loads(result[6:])
        self.assertEqual(chunk["created"], 123)
        tool_calls = chunk["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(len(tool_calls), 1)
        arguments = tool_calls[0]["function"]["arguments"]
        self.assertIn(', "unit": "celsius"}', arguments)

        self.assertIn(
            '"finish_reason":null',
            result,
            "Should not include finish_reason in completion chunk",
        )

    def test_unstreamed_tool_args_skip_a_call_that_never_closed(self):
        mock_parser = Mock()
        mock_parser.detector = Mock(
            incomplete_tool_call_indices={0},
            prev_tool_call_arr=[
                {
                    "name": "get_weather",
                    "arguments": {"location": "San Francisco", "unit": "celsius"},
                }
            ],
            streamed_args_for_tool=['{"location": "San Francisco"'],
        )
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content={"meta_info": {"id": "chatcmpl-test123"}},
            request=request,
            index=0,
            created=123,
        )

        self.assertIsNone(result)

    def test_unstreamed_tool_args_raw_string_completion(self):
        """Test remaining raw JSON string arguments are sent at finish."""

        result = self._remaining_weather_args(
            '{"location": "San Francisco", "unit": "celsius"}'
        )
        chunk = json.loads(result[6:])
        tool_calls = chunk["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(tool_calls[0]["function"]["arguments"], ', "unit": "celsius"}')

    # ------------- kimi_k2 tool_call_id formatting -------------
    def test_kimi_k2_non_streaming_tool_call_id_with_history(self):
        """Ensure non-streaming tool_call.id increase with tool calls history for kimi_k2 parser."""

        # Force kimi_k2 parser
        self.chat.tool_call_parser = "kimi_k2"

        # Prepare request with tool calls history
        req = _weather_history_request("What about LA and Tokyo?", stream=False)

        # Mock FunctionCallParser.parse_non_stream to return one tool call
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value

            # Build a mock ToolCallItem-like object
            call_info = Mock()
            call_info.name = "get_weather"
            call_info.parameters = '{"city":"Loa Angeles"}'
            # Kimi-K2 series models might generate fixed number tool_indx,
            # ignoring the tool calls history and mess up all the following tool calls
            call_info.tool_index = 0

            call_info2 = Mock()
            call_info2.name = "get_weather"
            call_info2.parameters = '{"city":"Tokyo"}'
            call_info2.tool_index = 1

            parser_instance.has_tool_call.return_value = True
            parser_instance.answers_without_calls.return_value = False
            parser_instance.split_thinking.side_effect = lambda text: ("", text)
            parser_instance.parse_non_stream.return_value = (
                "",
                [call_info, call_info2],
            )

            finish_reason = {"type": "stop", "matched": None}
            tools = [
                {"type": "function", "function": {"name": "get_weather"}},
            ]

            history_tool_calls_cnt = self.chat._get_history_tool_calls_cnt(req)
            tool_calls, remaining_text, _ = self.chat._process_tool_calls(
                text="<|tool_calls_section_begin|>...",
                tools=tools,
                finish_reason=finish_reason,
                history_tool_calls_cnt=history_tool_calls_cnt,
            )

            self.assertEqual(history_tool_calls_cnt, 1)
            self.assertIsNotNone(tool_calls)
            self.assertEqual(len(tool_calls), 2)
            self.assertEqual(tool_calls[0].id, "functions.get_weather:1")
            self.assertEqual(tool_calls[0].function.name, "get_weather")
            self.assertEqual(tool_calls[1].id, "functions.get_weather:2")
            self.assertEqual(tool_calls[1].function.name, "get_weather")

    def test_non_streaming_tool_call_index_is_the_call_ordinal(self):
        """Two calls to one tool are numbered 0 and 1, as in the streaming deltas,
        not by the detector's tool_index (0 for both)."""
        self.chat.tool_call_parser = "deepseekv4"
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value
            calls = []
            for city in ("San Francisco", "London"):
                call_info = Mock()
                call_info.name = "get_weather"
                call_info.parameters = json.dumps({"location": city})
                call_info.tool_index = 0
                calls.append(call_info)
            parser_instance.has_tool_call.return_value = True
            parser_instance.answers_without_calls.return_value = False
            parser_instance.split_thinking.side_effect = lambda text: ("", text)
            parser_instance.parse_non_stream.return_value = ("", calls)

            tool_calls, _, finish_reason = self.chat._process_tool_calls(
                text="<｜DSML｜tool_calls>...",
                tools=tools,
                finish_reason={"type": "stop", "matched": None},
                history_tool_calls_cnt=0,
            )

        self.assertEqual([tc.index for tc in tool_calls], [0, 1])
        self.assertEqual(
            [tc.function.arguments for tc in tool_calls],
            [
                json.dumps({"location": "San Francisco"}),
                json.dumps({"location": "London"}),
            ],
        )
        self.assertEqual(finish_reason["type"], "tool_calls")

    _HY = ":opensource"

    _HY_CALL = (
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>Paris</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>"
    )

    def _use_hunyuan_parsers(self, reasoning_parser="hunyuan"):
        self.tm.tokenizer.get_vocab.return_value = {
            f"<{name}{self._HY}>": i
            for i, name in enumerate(
                ("tool_calls", "tool_call", "arg_key", "arg_value", "think")
            )
        }
        self.tm._config_overrides.update(
            tool_call_parser="hunyuan", reasoning_parser=reasoning_parser
        )
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="hunyuan_effort"
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)

    def test_hunyuan_constraint_cache_separates_prompt_thinking_modes(self):
        self._use_hunyuan_parsers(reasoning_parser=None)
        call = self._HY_CALL
        thought = f"Checking.</think{self._HY}>" + call
        for thinking in (True, False, True):
            self.tm.tokenizer.decode.return_value = (
                f"<think{self._HY}>" if thinking else "answer"
            )
            req = _user_request(
                input_ids=[1 if thinking else 2],
                tools=[_WEATHER_TOOL],
                tool_choice="required",
            )
            kind, tag = self.chat._process_messages(req, False).tool_call_constraint
            self.assertEqual(kind, "structural_tag")
            grammar = Grammar.from_structural_tag(tag)
            self.assertEqual(_is_grammar_accept_string(grammar, thought), thinking)
            self.assertEqual(_is_grammar_accept_string(grammar, call), not thinking)

    def test_hunyuan_auto_tools_without_tokenizer(self):
        self.tm.tokenizer = None
        self.tm._config_overrides.update(
            tool_call_parser="hunyuan", reasoning_parser=None, skip_tokenizer_init=True
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        req = _user_request(input_ids=[1], tools=[_WEATHER_TOOL], tool_choice="auto")
        result = self.chat._process_messages(req, False)
        self.assertEqual(result.prompt_ids, [1])
        self.assertIsNone(result.tool_call_constraint)

    def test_hunyuan_reasoning_stream_finishes_with_tool_calls(self):
        self._use_hunyuan_parsers()
        req = _user_request(
            input_ids=[1],
            tools=[_WEATHER_TOOL],
            tool_choice="required",
            reasoning_effort="high",
            stream=True,
        )
        wire = f"work</think{self._HY}>" + self._HY_CALL

        async def generate():
            yield {
                "text": wire,
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 1,
                    "completion_tokens": 5,
                    "finish_reason": {"type": "stop", "matched": None},
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = generate()
        chunks = self._parse_chunks(self._run_chat_stream(None, req))
        choices = [c for chunk in chunks for c in chunk.get("choices", [])]
        deltas = [c["delta"] for c in choices]
        self.assertEqual(
            "".join(d.get("reasoning_content") or "" for d in deltas), "work"
        )
        calls = [c for d in deltas for c in (d.get("tool_calls") or [])]
        self.assertEqual(
            [c["function"]["name"] for c in calls if c["function"].get("name")],
            ["get_weather"],
        )
        self.assertEqual(
            json.loads("".join(c["function"].get("arguments") or "" for c in calls)),
            {"city": "Paris"},
        )
        self.assertEqual(
            [c["finish_reason"] for c in choices if c.get("finish_reason")],
            ["tool_calls"],
        )

    def test_required_tool_choice_skips_json_fallback_for_native_parser(self):
        """A structural-tag parser owns the output format, so a missing tool
        call must not be pushed through the json_schema array fallback."""
        self.chat.tool_call_parser = "kimi_k3"
        tools = [copy.deepcopy(_WEATHER_TOOL)]
        texts = {
            "prose": "<|open|>response<|sep|>I'll check that.<|close|>response<|sep|>",
            "empty": "",
            "json_object": '{"name": "get_weather", "parameters": {"city": "Paris"}}',
        }
        for choice in (
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            for label, text in texts.items():
                with self.subTest(tool_choice=choice, payload=label):
                    finish_reason = {"type": "stop", "matched": None}
                    with self.assertLogs(
                        "sglang.srt.entrypoints.openai.serving_chat", level="WARNING"
                    ) as logs:
                        tool_calls, remaining, finish_reason = (
                            self.chat._process_tool_calls(
                                text=text,
                                tools=tools,
                                finish_reason=finish_reason,
                                tool_choice=choice,
                            )
                        )
                    self.assertIsNone(tool_calls)
                    self.assertEqual(remaining, text)
                    self.assertEqual(finish_reason["type"], "stop")
                    self.assertNotIn("Tool call parsing error", "\n".join(logs.output))

    def test_truncated_native_tool_call_logs_and_drops(self):
        """A tools section cut off before its closing tag parses to zero calls
        without raising; the sync path used to drop it with no log at all."""
        self.chat.tool_call_parser = "kimi_k3"
        tools = [copy.deepcopy(_WEATHER_TOOL)]
        truncated = TOOLS_OPEN + '<|open|>call tool="get_weather" index="1"<|sep|>'
        for choice in ("auto", "required"):
            with self.subTest(tool_choice=choice):
                finish_reason = {"type": "stop", "matched": None}
                with self.assertLogs(
                    "sglang.srt.entrypoints.openai.serving_chat", level="WARNING"
                ) as logs:
                    tool_calls, remaining, finish_reason = (
                        self.chat._process_tool_calls(
                            text=truncated,
                            tools=tools,
                            finish_reason=finish_reason,
                            tool_choice=choice,
                        )
                    )
                self.assertIsNone(tool_calls)
                self.assertEqual(remaining, "")
                self.assertEqual(finish_reason["type"], "stop")
                self.assertIn("no complete call", "\n".join(logs.output))

    def test_required_tool_choice_json_fallback_tolerates_odd_shapes(self):
        """Parsers without a structural tag keep the JSON array fallback, but a
        non-array payload degrades instead of raising an opaque TypeError."""
        self.chat.tool_call_parser = "glm"
        tools = [copy.deepcopy(_WEATHER_TOOL)]
        cases = [
            (
                '[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
                '{"city": "Paris"}',
            ),
            (
                '{"name": "get_weather", "parameters": {"city": "Paris"}}',
                '{"city": "Paris"}',
            ),
            ('{"name": "get_weather"}', "{}"),
        ]
        for text, expected_args in cases:
            with self.subTest(text=text):
                tool_calls, _, finish_reason = self.chat._process_tool_calls(
                    text=text,
                    tools=tools,
                    finish_reason={"type": "stop", "matched": None},
                    tool_choice="required",
                )
                self.assertEqual(len(tool_calls), 1)
                self.assertEqual(tool_calls[0].function.name, "get_weather")
                self.assertEqual(tool_calls[0].function.arguments, expected_args)
                self.assertEqual(finish_reason["type"], "tool_calls")

        finish_reason = {"type": "stop", "matched": None}
        with self.assertLogs(
            "sglang.srt.entrypoints.openai.serving_chat", level="ERROR"
        ):
            tool_calls, remaining, finish_reason = self.chat._process_tool_calls(
                text='["get_weather"]',
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )
        self.assertIsNone(tool_calls)
        self.assertEqual(remaining, '["get_weather"]')
        self.assertEqual(finish_reason["type"], "stop")

    def test_required_tool_choice_rejects_conflicting_output_constraint(self):
        """response_format and a forced tool call cannot both be honored: the
        tool-call constraint was dropped with only a warning, so the model was
        constrained to a shape that can never contain a tool call."""
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        constraint = ("structural_tag", None)
        conflicting = [
            {"type": "json_object"},
            {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "object"}},
            },
        ]
        for tool_choice in (
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            for response_format in conflicting:
                with self.subTest(tool_choice=tool_choice, rf=response_format["type"]):
                    request = _user_request(
                        "hi",
                        tools=tools,
                        tool_choice=tool_choice,
                        response_format=response_format,
                    )
                    with self.assertRaises(ValueError) as ctx:
                        request.to_sampling_params(
                            stop=[],
                            model_generation_config={},
                            tool_call_constraint=constraint,
                        )
                    self.assertIn("cannot be combined", str(ctx.exception))

    def test_auto_tool_choice_keeps_response_format_without_raising(self):
        """ "auto" means the model need not call a tool, so dropping the
        tool-call constraint still leaves a satisfiable request."""
        request = _user_request(
            "hi",
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
        )
        sampling_params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            tool_call_constraint=("structural_tag", None),
        )
        self.assertEqual(sampling_params["json_schema"], '{"type": "object"}')

    def test_kimi_k2_streaming_tool_call_id_with_history(self):
        """Ensure streaming first chunk tool_call.id increase with tool calls history for kimi_k2 parser."""

        # Force kimi_k2 parser
        self.chat.tool_call_parser = "kimi_k2"

        # Prepare request with tool calls history
        req = _weather_history_request("What about LA?", stream=True)

        # Patch FunctionCallParser used inside _process_tool_call_stream
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value

            # First call returns one ToolCallItem-like chunk (with name)
            first_chunk_call = Mock()
            # Kimi-K2 series models might generate fixed number tool_indx,
            # ignoring the tool calls history and mess up all the following tool calls
            first_chunk_call.tool_index = 0
            first_chunk_call.name = "get_weather"
            first_chunk_call.parameters = ""
            parser_instance.parse_stream_segments.side_effect = [
                [("", [first_chunk_call])],
                [("", [])],
            ]

            async def collect_first_tool_chunk():
                gen = self.chat._process_tool_call_stream(
                    index=0,
                    delta="irrelevant",
                    parser_dict={},
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls={},
                    created=123,
                )
                # Get first yielded SSE line
                line = None
                async for emitted in gen:
                    line = emitted
                    break
                return line

            loop = get_or_create_event_loop()
            line = loop.run_until_complete(collect_first_tool_chunk())
            self.assertIsNotNone(line)
            self.assertTrue(line.startswith("data: "))

            payload = json.loads(line[len("data: ") :])
            self.assertEqual(payload["created"], 123)
            tool_calls = payload["choices"][0]["delta"]["tool_calls"]
            self.assertEqual(tool_calls[0]["id"], "functions.get_weather:1")

    def test_tool_call_stream_keeps_generation_order_within_a_delta(self):
        """Text after a call in the same delta is sent after that call."""
        self.chat.tool_call_parser = "glm47"
        req = _user_request(
            "Weather in Paris?",
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=True,
        )
        delta = (
            "Sure.<tool_call>get_weather<arg_key>city</arg_key>"
            "<arg_value>Paris</arg_value></tool_call> Done."
        )

        async def collect():
            return [
                line
                async for line in self.chat._process_tool_call_stream(
                    index=0,
                    delta=delta,
                    parser_dict={},
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls={},
                    created=0,
                )
            ]

        lines = get_or_create_event_loop().run_until_complete(collect())
        order = []
        for line in lines:
            message = json.loads(line[len("data: ") :])["choices"][0]["delta"]
            part = message["content"] or "<call>"
            if not order or part != order[-1]:
                order.append(part)
        self.assertEqual(order, ["Sure.", "<call>", " Done."])

    def test_ling3_stream_keeps_text_and_calls_in_wire_order(self):
        self.chat.tool_call_parser = "ling3"
        req = ChatCompletionRequest(
            model="ling",
            messages=[{"role": "user", "content": "test"}],
            tools=[
                {"type": "function", "function": {"name": "get_date"}},
                copy.deepcopy(_WEATHER_TOOL),
            ],
            stream=True,
        )
        zero_arg_call = "<tool_call>get_date</tool_call>"
        arg_call = (
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
        )

        async def read_stream(chunks):
            parsers, has_calls = {}, {}
            order, arguments, completed_before_content = [], {}, set()
            for i, chunk in enumerate(chunks):
                async for line in self.chat._process_tool_call_stream(
                    index=0,
                    delta=chunk,
                    parser_dict=parsers,
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls=has_calls,
                    created=123,
                    flush=i == len(chunks) - 1,
                ):
                    delta = json.loads(line.removeprefix("data: "))["choices"][0][
                        "delta"
                    ]
                    if delta.get("content"):
                        # Every prior call must have complete JSON arguments
                        # before any subsequent content delta arrives.
                        for raw in arguments.values():
                            json.loads(raw)
                        completed_before_content.update(arguments)
                        order.extend(delta["content"])
                    for item in delta.get("tool_calls") or []:
                        index, fn = item["index"], item["function"]
                        self.assertNotIn(index, completed_before_content)
                        if fn.get("name"):
                            order.append((index, fn["name"]))
                        arguments[index] = arguments.get(index, "") + fn["arguments"]
            return order, arguments

        cases = [
            (
                f"A \n{arg_call}B{zero_arg_call}尾文 <tool_",
                ["A", (0, "get_weather"), "B", (1, "get_date"), *"尾文 <tool_"],
                {0: '{"city": "Paris"}', 1: "{}"},
            ),
            (
                f"{zero_arg_call}Done.\n",
                [(0, "get_date"), *"Done.\n"],
                {0: "{}"},
            ),
        ]
        for wire, expected_order, expected_args in cases:
            for chunks in ([wire], list(wire)):
                with self.subTest(wire=wire, chunks=chunks):
                    order, arguments = get_or_create_event_loop().run_until_complete(
                        read_stream(chunks)
                    )
                    self.assertEqual(order, expected_order)
                    self.assertEqual(arguments, expected_args)

    def test_continued_qwen_tool_call_after_thinking(self):
        self._setup_fallback("qwen3")
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        expected = ("", "", [("get_weather", {"city": "Paris"})])
        for parser, opening, body, closer in (
            (
                "qwen3_coder",
                "<tool_call>\n<function=get_weather>\n<parameter=city>\n",
                "Paris\n</parameter>\n",
                "</function>",
            ),
            (
                "qwen",
                '<tool_call>\n{"name":"get_weather","arguments":{"city":"',
                'Paris"}}\n',
                "</tool_call>",
            ),
        ):
            self.chat.tool_call_parser = parser
            fields = dict(
                messages=[
                    {"role": "user", "content": "Weather?"},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": opening}],
                    },
                ],
                tools=[_WEATHER_TOOL],
                continue_final_message=True,
            )
            anchored = closer + "$"
            with self.assertRaisesRegex(ValueError, "stop_regex"):
                self._convert_rendered_as(
                    "", stop_regex=r"</(tool_call|function)>$", **fields
                )
            for stream in (False, True):
                self.chat.reasoning_parser = "qwen3-thinking" if stream else "qwen3"
                with self.subTest(parser=parser, stream=stream):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(body, anchored),
                            stream,
                            stop_regex=anchored,
                            **fields,
                        ),
                        expected,
                    )
            stop = "\n" + closer if parser == "qwen" else closer
            for trim in (True, False):
                text = (body + closer).removesuffix(stop) if trim else body + closer
                self.assertEqual(
                    self._served(
                        self._stopped_on_token(text, stop),
                        True,
                        incremental=False,
                        stop=[stop],
                        stop_regex=r"END\d+",
                        no_stop_trim=not trim,
                        response_format={"type": "text"},
                        **fields,
                    ),
                    expected,
                )
            with self.assertRaisesRegex(ValueError, "Cannot continue"):
                self._convert_rendered_as(
                    "", response_format={"type": "json_object"}, **fields
                )
            strict = copy.deepcopy(_WEATHER_TOOL)
            strict["function"]["strict"] = True
            fields["tools"] = [strict]
            with self.assertRaisesRegex(ValueError, "strict"):
                self._convert_rendered_as("", **fields)

    def test_continued_qwen_stream_stop_boundaries(self):
        """A split closing tag must not leak into the argument or consume a literal '<'."""
        self.chat.tool_call_parser = "qwen3_coder"
        opening = "<tool_call>\n<function=get_weather>\n<parameter=city>\n"
        closer = "</function>"
        adapted, request = self._convert_rendered_as(
            "",
            messages=[{"role": "assistant", "content": opening}],
            tools=[_WEATHER_TOOL],
            continue_final_message=True,
            stream=True,
            stop_regex=[closer, closer + "$", r"END\d+"],
            stop=["</tool_call>"],
        )
        with get_context().override_server_args(incremental_streaming_output=True):
            cases = [(closer[:split], "", closer) for split in range(len(closer) - 1)]
            cases += [("</func", "", closer + "$"), (closer[:-1], ">", closer + "$")]
            for prefix, last, matched in cases:
                first = self._stopped_on_token("Paris" + prefix, None)
                first["meta_info"]["finish_reason"] = None
                final = self._stopped_on_token(last, matched)
                calls, reasoning, content, finishes = self._chat_outcome(
                    adapted, request, first, final
                )
                self.assertEqual(
                    (reasoning, content, finishes), ("", "", ["tool_calls"])
                )
                self.assertEqual(
                    [(name, json.loads(args)) for name, args in calls],
                    [("get_weather", {"city": "Paris"})],
                )

            first = self._stopped_on_token("Paris<", None)
            final = self._stopped_on_token("", closer + "$")
            calls, reasoning, content, finishes = self._chat_outcome(
                adapted, request, first, final
            )
            self.assertEqual((reasoning, content, finishes), ("", "", ["tool_calls"]))
            self.assertEqual(
                [(name, json.loads(args)) for name, args in calls],
                [("get_weather", {"city": "Paris<"})],
            )

    def test_continued_qwen_newline_stop_regex_is_not_ambiguous(self):
        self.chat.tool_call_parser = "qwen"
        self._convert_rendered_as(
            "",
            messages=[
                {
                    "role": "assistant",
                    "content": '<tool_call>\n{"name":"get_weather","arguments":{"city":"',
                }
            ],
            tools=[_WEATHER_TOOL],
            continue_final_message=True,
            stop_regex=r"\n",
        )

    def test_continued_qwen_stream_does_not_complete_truncated_arguments(self):
        for parser, opening, stop in (
            ("qwen", '<tool_call>\n{"name":"get_weather","arguments":{"city":"', "!"),
            (
                "qwen3_coder",
                "<tool_call>\n<function=get_weather>\n<parameter=city>\n",
                "</tool_call>",
            ),
        ):
            self.chat.tool_call_parser = parser
            adapted, request = self._convert_rendered_as(
                "",
                messages=[{"role": "assistant", "content": opening}],
                tools=[_WEATHER_TOOL],
                continue_final_message=True,
                stream=True,
                stop=[stop],
            )
            first = self._stopped_on_token("Par", None)
            second = self._stopped_on_token("is", None)
            for chunk in (first, second):
                chunk["meta_info"]["finish_reason"] = None
            with get_context().override_server_args(incremental_streaming_output=True):
                calls, reasoning, content, finishes = self._chat_outcome(
                    adapted, request, first, second, self._stopped_on_token("", stop)
                )
            self.assertEqual((reasoning, content, finishes), ("", "", ["stop"]))
            # The JSON parser holds back the last fragment until it is stable.
            partial = "Par" if parser == "qwen" else "Paris"
            self.assertEqual(calls, [("get_weather", '{"city": "' + partial)])

    def test_template_messages_thinking_replay(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
        from sglang.srt.parser.beam import BeamReasoningDetector
        from sglang.srt.parser.reasoning_parser import Glm45Detector

        request = AnthropicMessagesRequest(
            model="x",
            max_tokens=32,
            messages=[
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Consider the question."},
                        {"type": "text", "text": "Hello."},
                    ],
                },
                {"role": "user", "content": "Continue"},
            ],
        )
        reads, content_only = (
            "{{ messages[1].reasoning_content }}",
            "{{ messages[1].content }}",
        )
        cases = [
            (reads, None, None, True),
            ("{{ messages[1]['reasoning_content'] }}", None, None, True),
            ("{{ messages[1].get('reasoning_content') }}", None, None, True),
            (content_only, None, None, False),
            ("{# reasoning_content #}" + content_only, None, None, False),
            (content_only, reads, None, True),
            (reads, content_only, None, False),
            (reads, None, "chatml", False),
        ]
        for (template, default, conversation, native), detector in itertools.product(
            cases, (BeamReasoningDetector, Glm45Detector)
        ):
            with self.subTest(
                template=template,
                default=default,
                conversation=conversation,
                detector=detector.__name__,
            ):
                self.tm.tokenizer.chat_template = template
                self.template_manager.chat_template_name = conversation
                defaults = None if default is None else {"chat_template": default}
                with get_context().override_server_args(
                    default_chat_template_kwargs=defaults
                ):
                    chat = OpenAIServingChat(self.tm, self.template_manager)
                chat.chat_encoding_spec = None
                chat._reasoning_detector = detector()
                converted = AnthropicServing(chat)._convert_to_chat_completion_request(
                    request
                )
                assistant = converted.messages[1]
                if native:
                    self.assertEqual(
                        assistant.reasoning_content, "Consider the question."
                    )
                    self.assertEqual(assistant.content, "Hello.")
                else:
                    self.assertIsNone(assistant.reasoning_content)
                    self.assertIn("Consider the question.", assistant.content[0].text)

    # ------------- dsv4 task -------------

    def _adapt_with_mock_prompt(self, req, conv_mock):
        conv_ins = Mock()
        conv_ins.get_prompt.return_value = "Test prompt"
        conv_mock.return_value = conv_ins
        return self.chat._convert_to_internal_request(req, self.fastapi_request)

    def test_streaming_abort_yields_error(self):
        """Test that an abort finish reason during streaming correctly yields an error and stops."""
        err_msg = "Aborted by scheduler"
        err_code = HTTPStatus.INTERNAL_SERVER_ERROR

        async def _mock_generate_abort():
            yield {
                "text": "Partial ",
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": err_msg,
                    },
                    "output_token_logprobs": [],
                    "output_token_logprobs_length": 0,
                    "output_top_logprobs": [],
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate_abort()

        req = _user_request(
            temperature=0.7, max_tokens=100, stream=True, logprobs=True, top_logprobs=5
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted_request, _ = self._adapt_with_mock_prompt(req, conv_mock)

            async def run_stream():
                chunks = []
                try:
                    async for chunk in self.chat._generate_chat_stream(
                        adapted_request, req, self.fastapi_request
                    ):
                        chunks.append(chunk)
                except Exception as e:
                    print(f"Error during stream iteration: {e}")
                return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        error_chunk_data = None
        for c in chunks:
            if "error" in c:
                error_chunk_data = json.loads(c[len("data: ") :])
                break
        self.assertIsNotNone(error_chunk_data, "Error chunk not found in stream")
        self.assertEqual(error_chunk_data["error"]["message"], err_msg)
        self.assertEqual(error_chunk_data["error"]["code"], err_code.value)

        # Ensure the stream stops after the abort error
        # The last chunk should be "data: [DONE]\n\n"
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

        # Check that there is an error chunk and a DONE chunk
        self.assertEqual(len(chunks), 2)
        self.assertIn("error", chunks[0])

    def test_streaming_error_abort_still_finalizes_other_choices(self):
        """An error abort ends generation but still runs finalization, so a
        sibling choice's finish chunk and the usage chunk follow the error."""
        err_code = HTTPStatus.SERVICE_UNAVAILABLE

        async def _mock_generate():
            yield {
                "text": "hello",
                "prompt_token_ids": [4, 5, 6],
                "output_ids": [1, 2],
                "meta_info": {
                    "id": "chatcmpl-multi-abort",
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }
            yield {
                "text": "partial",
                "prompt_token_ids": [4, 5, 6],
                "output_ids": [7],
                "meta_info": {
                    "id": "chatcmpl-multi-abort",
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": "Aborted by scheduler",
                    },
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 1,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = _user_request(
            max_tokens=100,
            n=2,
            stream=True,
            stream_options={"include_usage": True},
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
        )

        chunks = self._stream_with_mock_prompt(req)

        error_idx = next(i for i, c in enumerate(chunks) if "error" in c)
        after_error = self._parse_chunks(chunks[error_idx + 1 :])

        finish_reasons = [
            choice["finish_reason"]
            for c in after_error
            for choice in c.get("choices", [])
            if choice.get("finish_reason") is not None
        ]
        self.assertEqual(finish_reasons, ["stop"])
        self.assertTrue(
            any(c.get("usage") is not None for c in after_error),
            "usage chunk dropped after error abort",
        )

    def test_truncated_response_template_call_keeps_stop_without_arguments(self):
        self.chat.tool_call_parser = "response_template"
        self.tm.tokenizer.response_template = _RESPONSE_TEMPLATE
        request = _user_request(
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
        request._response_parser_prefix = "<assistant>"

        async def generate():
            yield {
                "text": '<call:get_weather>{"city":',
                "meta_info": {
                    "id": "chatcmpl-truncated-call",
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": "CUSTOM_STOP"},
                },
                "index": 0,
            }

        self.tm.generate_request = Mock(return_value=generate())
        adapted_request = GenerateReqInput(
            text="<assistant>",
            sampling_params={},
            stream=True,
        )

        chunks = self._run_chat_stream(adapted_request, request)
        parsed = self._parse_chunks(chunks)
        arguments = "".join(
            tool_call["function"]["arguments"]
            for chunk in parsed
            for choice in chunk.get("choices", [])
            for tool_call in choice.get("delta", {}).get("tool_calls", [])
        )
        finish = next(
            choice
            for chunk in parsed
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason") is not None
        )

        self.assertEqual(arguments, "")
        self.assertEqual(finish["finish_reason"], "stop")
        self.assertEqual(finish["matched_stop"], "CUSTOM_STOP")

    def _stream_with_mock_prompt(self, req):
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted_request, _ = self._adapt_with_mock_prompt(req, conv_mock)
            return self._run_chat_stream(adapted_request, req)

    def _run_chat_stream(self, adapted_request, req):
        async def run_stream():
            chunks = []
            async for chunk in self.chat._generate_chat_stream(
                adapted_request, req, self.fastapi_request
            ):
                chunks.append(chunk)
            return chunks

        return get_or_create_event_loop().run_until_complete(run_stream())

    def _parse_chunks(self, chunks):
        parsed = []
        for c in chunks:
            if c.startswith("data: ") and c != "data: [DONE]\n\n":
                parsed.append(json.loads(c[len("data: ") :]))
        return parsed

    def test_streaming_created_is_stable_across_chunks(self):
        for spec in (None, "inkling"):
            with self.subTest(spec=spec):
                if spec == "inkling":
                    self._stream_inkling_output_in_two_chunks()
                self._assert_streaming_created_is_stable()

    def _stream_inkling_output_in_two_chunks(self):
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        tokenizer = load_tml_renderers().tokenizer
        output_ids = [
            tokenizer.encode_special("message_model"),
            tokenizer.encode_special("content_text"),
            *tokenizer.encode_ordinary("Hello there"),
            tokenizer.encode_special("end_message"),
        ]

        async def generate():
            for count, finish in (
                (len(output_ids) - 1, None),
                (len(output_ids), {"type": "stop", "matched": None}),
            ):
                yield {
                    "text": "",
                    "output_ids": output_ids[:count],
                    "index": 0,
                    "meta_info": {
                        "id": "chatcmpl-inkling",
                        "prompt_tokens": 2,
                        "completion_tokens": count,
                        "cached_tokens": 0,
                        "finish_reason": finish,
                    },
                }

        self.chat.chat_encoding_spec = "inkling"
        self.chat.reasoning_parser = "inkling"
        self.chat.tool_call_parser = "inkling"
        self.tm.tokenizer = None
        self.chat._encoding_adapter = self.chat._build_chat_encoding_adapter()
        self.tm.generate_request.return_value = generate()

    def _assert_streaming_created_is_stable(self):
        req = _user_request(stream=True, stream_options={"include_usage": True})

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.time.time",
            side_effect=[100, 101, 102, 103],
        ) as current_time:
            chunks = self._run_chat_stream(Mock(), req)

        parsed = self._parse_chunks(chunks)
        self.assertGreater(len(parsed), 1)
        identities = {
            (chunk["id"], chunk["created"], chunk["model"]) for chunk in parsed
        }
        self.assertEqual(len(identities), 1)
        response_id, created, model = identities.pop()
        self.assertTrue(response_id)
        self.assertEqual((created, model), (100, "x"))
        self.assertTrue(
            any(not chunk["choices"] and chunk.get("usage") for chunk in parsed)
        )
        current_time.assert_called_once_with()

    async def _collect_stream_content(self, content, choice_logprobs, req):
        chunks = []
        async for chunk in self.chat._generate_stream_content(
            content=content,
            index=0,
            request=req,
            created=123,
            stream_offsets={},
            reasoning_parser_dict={},
            parser_dict={},
            has_tool_calls={},
            choice_logprobs=choice_logprobs,
            finish_reason_type="stop",
            continuous_usage_stats=False,
            prompt_tokens={0: 5},
            reasoning_tokens={0: 0},
            completion_tokens={0: 1},
        ):
            chunks.append(chunk)
        return chunks

    def test_streaming_top_logprobs_follow_each_token_in_chunk(self):
        """Each token of a multi-token streaming chunk keeps its own alternatives."""
        content = {
            "meta_info": {
                "output_token_logprobs": [
                    (-0.1, 1, "a"),
                    (-0.2, 2, "b"),
                    (-0.3, 3, "c"),
                ],
                "output_top_logprobs": [
                    [(-0.1, 1, "a"), (-2.0, 9, "x")],
                    [(-0.2, 2, "b"), (-3.0, 8, "y")],
                    [(-0.3, 3, "c"), (-4.0, 7, "z")],
                ],
            },
        }
        choice_logprobs = self.chat._process_streaming_logprobs(content, 1, 3)
        tokens = [entry.token for entry in choice_logprobs.content]
        alternatives = [
            [top.token for top in entry.top_logprobs]
            for entry in choice_logprobs.content
        ]
        self.assertEqual(tokens, ["b", "c"])
        self.assertEqual(alternatives, [["b", "y"], ["c", "z"]])

    def test_streaming_logprobs_attached_with_reasoning_parser(self):
        """Logprobs must ride on the reasoning chunk when a reasoning parser is active."""
        self.chat.reasoning_parser = "qwen3"

        content = {
            "text": "thinking...",
            "meta_info": {
                "id": "chatcmpl-reasoning",
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": [(0.1, 1, "think"), (0.2, 2, "ing")],
                "output_top_logprobs": [],
                "output_token_logprobs_length": 2,
            },
            "index": 0,
        }
        choice_logprobs = self.chat._process_streaming_logprobs(
            content, 0, 2
        ).model_dump()

        req = _user_request(stream=True, logprobs=True, separate_reasoning=True)

        with patch.object(self.chat, "_process_reasoning_stream") as proc_mock:
            proc_mock.return_value = ("Let me think", "")
            chunks = get_or_create_event_loop().run_until_complete(
                self._collect_stream_content(content, choice_logprobs, req)
            )

        parsed = self._parse_chunks(chunks)
        reasoning_chunks = [
            c
            for c in parsed
            if c["choices"][0]["delta"].get("reasoning_content") is not None
        ]
        self.assertTrue(
            reasoning_chunks, "reasoning_parser did not emit a reasoning_content chunk"
        )
        logprob_chunks = [
            c for c in parsed if c["choices"][0].get("logprobs") is not None
        ]
        self.assertTrue(
            logprob_chunks,
            "logprobs dropped: no chunk carried logprobs with reasoning_parser active",
        )

    def test_streaming_logprobs_flushed_when_tool_parser_buffers_delta(self):
        """Logprobs must be flushed on a standalone chunk when the tool parser emits no content delta."""
        self.chat.tool_call_parser = "hermes"

        content = {
            "text": "(<",
            "meta_info": {
                "id": "chatcmpl-tool",
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": [(0.3, 9, "(<")],
                "output_top_logprobs": [],
                "output_token_logprobs_length": 1,
            },
            "index": 0,
        }
        choice_logprobs = self.chat._process_streaming_logprobs(
            content, 0, 1
        ).model_dump()

        req = _user_request(
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=True,
            logprobs=True,
        )

        async def _empty_tool_stream(*args, **kwargs):
            return
            yield  # make it an async generator

        with patch.object(self.chat, "_process_tool_call_stream", _empty_tool_stream):
            chunks = get_or_create_event_loop().run_until_complete(
                self._collect_stream_content(content, choice_logprobs, req)
            )

        parsed = self._parse_chunks(chunks)
        logprob_chunks = [
            c for c in parsed if c["choices"][0].get("logprobs") is not None
        ]
        self.assertTrue(
            logprob_chunks,
            "logprobs dropped: no flush chunk carried logprobs when tool parser buffered the delta",
        )

    def test_streaming_logprobs_not_flushed_on_empty_delta_step_without_parser(self):
        """With no parser active, an empty-delta step must not emit a standalone
        empty-delta logprobs chunk — clients expect each chunk to carry real
        content/reasoning/tool_calls or a finish_reason."""
        self.chat.reasoning_parser = None
        self.chat.tool_call_parser = None

        async def _mock_generate():
            yield {
                "text": "",
                "meta_info": {
                    "id": "chatcmpl-empty",
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": [(0.5, 7, "")],
                    "output_top_logprobs": [],
                    "output_token_logprobs_length": 1,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = _user_request(stream=True, logprobs=True)

        chunks = self._stream_with_mock_prompt(req)

        parsed = self._parse_chunks(chunks)
        empty_logprob_chunks = [
            c
            for c in parsed
            if c["choices"][0].get("logprobs") is not None
            and not c["choices"][0]["delta"].get("content")
            and not c["choices"][0]["delta"].get("reasoning_content")
            and not c["choices"][0]["delta"].get("tool_calls")
            and not c["choices"][0].get("finish_reason")
        ]
        self.assertFalse(
            empty_logprob_chunks,
            "empty-delta logprobs chunk emitted without a parser; would break client chunk-shape assumptions",
        )

    def test_non_streaming_meta_info_omits_response_level_routed_experts(self):
        req = _user_request(
            max_tokens=100, n=2, return_meta_info=True, return_routed_experts=True
        )
        ret = [
            {
                "text": f"Response {index}",
                "meta_info": {
                    "id": "chatcmpl-meta-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": index,
                    "routed_experts": routed_experts,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
            for index, routed_experts in enumerate(["cm91dGUtYQ==", "cm91dGUtYg=="])
        ]

        response = self.chat._build_chat_response(req, ret, 1234567890)

        self.assertIsNone(
            response.sglext,
            "sglext is absent only when routed_experts is the sole extension",
        )
        self.assertEqual(
            [choice.meta_info for choice in response.choices],
            [ret_item["meta_info"] for ret_item in ret],
        )
        dumped_response = response.model_dump()
        self.assertNotIn("sglext", dumped_response)
        self.assertEqual(
            [choice["meta_info"] for choice in dumped_response["choices"]],
            [ret_item["meta_info"] for ret_item in ret],
        )
        serialized_response = json.dumps(dumped_response)
        self.assertEqual(serialized_response.count('"routed_experts"'), 2)

    def test_non_streaming_meta_info_preserves_cache_and_spec_in_sglext(self):
        req = _user_request(
            max_tokens=100,
            n=2,
            return_meta_info=True,
            return_routed_experts=True,
            return_cached_tokens_details=True,
            return_spec_tokens_details=True,
        )
        routed_experts = ["cm91dGUtYQ==", "cm91dGUtYg=="]
        ret = [_spec_result(index) for index in range(2)]
        for index, ret_item in enumerate(ret):
            ret_item["meta_info"].update(
                {
                    "cached_tokens_details": {
                        "device": 4 - index,
                        "host": index,
                    },
                    "routed_experts": routed_experts[index],
                }
            )

        response = self.chat._build_chat_response(req, ret, 1234567890)

        self.assertIsNotNone(response.sglext)
        self.assertIsNone(response.sglext.routed_experts)
        self.assertEqual(
            response.sglext.cached_tokens_details.model_dump(exclude_none=True),
            {"device": 4, "host": 0},
        )
        self.assertEqual(
            [item.spec_cap_length for item in response.sglext.spec_tokens_details],
            [1.0, 2.0],
        )
        self.assertEqual(
            [choice.meta_info for choice in response.choices],
            [ret_item["meta_info"] for ret_item in ret],
        )
        dumped_response = response.model_dump()
        self.assertIn("sglext", dumped_response)
        self.assertIn("spec_tokens_details", dumped_response["sglext"])
        self.assertNotIn("routed_experts", dumped_response["sglext"])
        self.assertEqual(
            dumped_response["sglext"]["cached_tokens_details"],
            {"device": 4, "host": 0},
        )
        serialized_response = json.dumps(dumped_response)
        self.assertEqual(serialized_response.count('"routed_experts"'), 2)

    def test_parallel_sampling_returns_spec_details_per_choice(self):
        req = _user_request(max_tokens=100, n=2, return_spec_tokens_details=True)
        ret = [_spec_result(index) for index in range(2)]

        response = self.chat._build_chat_response(req, ret, 1234567890)

        details = response.sglext.spec_tokens_details
        self.assertEqual([item.spec_cap_length for item in details], [1.0, 2.0])
        self.assertEqual(
            [item.spec_cap_lens_histogram for item in details],
            [[0, 1], [1, 1]],
        )

        single_req = req.model_copy(update={"n": 1})
        single_response = self.chat._build_chat_response(
            single_req, ret[:1], 1234567890
        )
        self.assertEqual(
            single_response.sglext.spec_tokens_details.spec_cap_length,
            1.0,
        )

    def test_streaming_cached_tokens_details_emits_sglext(self):
        """Test that streaming chat responses emit cached token details in sglext."""

        async def _mock_generate_with_cached_tokens_details():
            yield {
                "text": "Cached response",
                "meta_info": {
                    "id": "chatcmpl-cache-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 6,
                    "cached_tokens_details": {
                        "device": 4,
                        "host": 1,
                        "storage": 1,
                        "storage_backend": "file",
                    },
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = (
            _mock_generate_with_cached_tokens_details()
        )

        req = _user_request(
            max_tokens=100, stream=True, return_cached_tokens_details=True
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted_request, _ = self._adapt_with_mock_prompt(req, conv_mock)

        chunks = self._run_chat_stream(adapted_request, req)

        sglext_chunks = []
        for chunk in chunks:
            if not chunk.startswith("data: ") or chunk.strip() == "data: [DONE]":
                continue
            data = json.loads(chunk[len("data: ") :])
            if "sglext" in data:
                sglext_chunks.append(data)

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["choices"], [])
        self.assertEqual(
            sglext_chunks[0]["sglext"]["cached_tokens_details"],
            {
                "device": 4,
                "host": 1,
                "storage": 1,
                "storage_backend": "file",
            },
        )

    def _output_ids_ret(self, *output_ids_by_choice):
        return [
            {
                "text": "Answer",
                "prompt_token_ids": [1, 2, 3],
                "output_ids": list(output_ids),
                "meta_info": {
                    "id": "chatcmpl-output-ids",
                    "prompt_tokens": 3,
                    "completion_tokens": len(output_ids),
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
            for output_ids in output_ids_by_choice
        ]

    def test_non_streaming_ids_emit_sglext(self):
        req = _user_request(
            n=2, return_input_ids_in_sglext=True, return_output_ids_in_sglext=True
        )

        response = self.chat._build_chat_response(
            req, self._output_ids_ret([5, 6, 7], [8, 9]), 123
        )

        self.assertIsNotNone(response.sglext)
        self.assertEqual(response.sglext.input_ids, [1, 2, 3])
        self.assertEqual(response.sglext.output_ids, [[5, 6, 7], [8, 9]])
        dumped = json.loads(response.model_dump_json())
        self.assertEqual(dumped["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(dumped["sglext"]["output_ids"], [[5, 6, 7], [8, 9]])
        # None sglext fields stay stripped from the serialized response.
        self.assertNotIn("routed_experts", dumped["sglext"])

    def test_non_streaming_ids_server_default_enables_flag(self):
        enter_override(
            self,
            get_context().override_server_args(
                return_input_ids=True, return_output_ids=True
            ),
        )
        req = _user_request()

        response = self.chat._build_chat_response(
            req, self._output_ids_ret([5, 6, 7]), 123
        )

        self.assertIsNotNone(response.sglext)
        self.assertEqual(response.sglext.input_ids, [1, 2, 3])
        self.assertEqual(response.sglext.output_ids, [[5, 6, 7]])

    def test_ids_headers_enable_flags(self):
        self.fastapi_request.headers = {
            "x-sglext-return-input-ids": "1",
            "x-sglext-return-output-ids": "1",
        }
        req = _user_request()
        processed_messages = MessageProcessingResult(
            "Test prompt",
            [1, 2, 3],
            None,
            None,
            [],
            ["</s>"],
            None,
        )

        with patch.object(
            self.chat, "_process_messages", return_value=processed_messages
        ):
            _, processed_request = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

        self.assertTrue(processed_request.return_input_ids_in_sglext)
        self.assertTrue(processed_request.return_output_ids_in_sglext)

    def _run_output_ids_stream(
        self,
        chunk_output_ids,
        incremental,
        framed=False,
        return_raw=False,
        cached_tokens_details=None,
    ):
        """Stream chunks with incremental or cumulative output_ids;
        return parsed sglext chunks, or raw SSE strings when return_raw."""
        enter_override(
            self,
            get_context().override_server_args(
                incremental_streaming_output=incremental
            ),
        )
        if framed:
            self.fastapi_request.headers["x-sglext-ids-framed"] = "1"

        async def _mock_generate():
            for i, ids in enumerate(chunk_output_ids):
                finished = i == len(chunk_output_ids) - 1
                yield {
                    "text": "chunk",
                    "prompt_token_ids": [1, 2, 3],
                    "output_ids": list(ids),
                    "meta_info": {
                        "id": "chatcmpl-output-ids-stream",
                        "prompt_tokens": 3,
                        "completion_tokens": 1 + i,
                        "cached_tokens": 0,
                        "cached_tokens_details": cached_tokens_details,
                        "finish_reason": (
                            {"type": "stop", "matched": None} if finished else None
                        ),
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }

        self.tm.generate_request.return_value = _mock_generate()

        req = _user_request(
            max_tokens=100,
            stream=True,
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
            return_cached_tokens_details=cached_tokens_details is not None,
        )

        chunks = self._stream_with_mock_prompt(req)

        if return_raw:
            return chunks
        return [c for c in self._parse_chunks(chunks) if "sglext" in c]

    _SGLEXT_IDS_EVENT_PREFIX = "event: sglext_ids\ndata: "

    def test_streaming_framed_ids_emits_named_event(self):
        raw = self._run_output_ids_stream(
            [[5, 6], [5, 6, 7]], incremental=False, framed=True, return_raw=True
        )

        named = [c for c in raw if c.startswith(self._SGLEXT_IDS_EVENT_PREFIX)]
        self.assertEqual(len(named), 1)
        payload = json.loads(named[0][len(self._SGLEXT_IDS_EVENT_PREFIX) :])
        self.assertEqual(payload["choices"], [])
        # The named event carries ONLY the id fields.
        self.assertEqual(set(payload["sglext"]), {"input_ids", "output_ids"})
        self.assertEqual(payload["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(payload["sglext"]["output_ids"], [[5, 6, 7]])
        # All requested sglext fields were ids, so no plain sglext chunk.
        self.assertEqual([c for c in self._parse_chunks(raw) if "sglext" in c], [])

    def test_streaming_framed_splits_non_id_fields_into_plain_chunk(self):
        raw = self._run_output_ids_stream(
            [[5, 6], [5, 6, 7]],
            incremental=False,
            framed=True,
            return_raw=True,
            cached_tokens_details={"device": 2, "host": 1},
        )

        named = [c for c in raw if c.startswith(self._SGLEXT_IDS_EVENT_PREFIX)]
        self.assertEqual(len(named), 1)
        named_payload = json.loads(named[0][len(self._SGLEXT_IDS_EVENT_PREFIX) :])
        self.assertEqual(set(named_payload["sglext"]), {"input_ids", "output_ids"})

        plain_sglext = [c for c in self._parse_chunks(raw) if "sglext" in c]
        self.assertEqual(len(plain_sglext), 1)
        self.assertEqual(
            plain_sglext[0]["sglext"]["cached_tokens_details"],
            {"device": 2, "host": 1},
        )
        self.assertNotIn("input_ids", plain_sglext[0]["sglext"])
        self.assertNotIn("output_ids", plain_sglext[0]["sglext"])
        # The plain non-id chunk precedes the named ids event.
        plain_raw_idx = next(
            i
            for i, c in enumerate(raw)
            if c.startswith("data: ") and "cached_tokens_details" in c
        )
        self.assertLess(plain_raw_idx, raw.index(named[0]))

    def _run_output_ids_stream_with_graceful_abort(
        self, normal_chunks, abort_output_ids, incremental, abort_completion_tokens
    ):
        """Stream normal chunks then a graceful-abort chunk; return parsed sglext chunks."""
        enter_override(
            self,
            get_context().override_server_args(
                incremental_streaming_output=incremental
            ),
        )

        async def _mock_generate():
            generated = 0
            for ids in normal_chunks:
                generated = generated + len(ids) if incremental else len(ids)
                yield {
                    "text": "chunk",
                    "output_ids": list(ids),
                    "meta_info": {
                        "id": "chatcmpl-abort-ids-stream",
                        "prompt_tokens": 3,
                        "completion_tokens": generated,
                        "cached_tokens": 0,
                        "finish_reason": None,
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }
            # Graceful abort terminal chunk (no status_code): falls through to
            # the normal finalization path.
            yield {
                "text": "chunk",
                "output_ids": list(abort_output_ids),
                "meta_info": {
                    "id": "chatcmpl-abort-ids-stream",
                    "prompt_tokens": 3,
                    "completion_tokens": abort_completion_tokens,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "abort", "message": "Aborted."},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = _user_request(
            max_tokens=100, stream=True, return_output_ids_in_sglext=True
        )

        chunks = self._stream_with_mock_prompt(req)

        return [c for c in self._parse_chunks(chunks) if "sglext" in c]

    def test_streaming_output_ids_incremental_ignores_abort_chunk(self):
        # Abort re-sends the last token; it must not be appended again.
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6], [7]],
            abort_output_ids=[7],
            incremental=True,
            abort_completion_tokens=3,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_output_ids_incremental_keeps_coalesced_abort_deltas(self):
        # Coalesced abort chunk: keep real deltas, drop the repeated last token.
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6]],
            abort_output_ids=[7, 8, 8],
            incremental=True,
            abort_completion_tokens=4,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7, 8]])

    def test_streaming_output_ids_non_incremental_abort_supersedes_earlier(self):
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6]],
            abort_output_ids=[5, 6, 7],
            incremental=False,
            abort_completion_tokens=3,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_parallel_sampling_orders_spec_details_by_choice(self):
        async def mock_generate():
            for index in (1, 0):
                yield _spec_result(index)

        self.tm.generate_request.return_value = mock_generate()
        req = _user_request(
            max_tokens=100, n=2, stream=True, return_spec_tokens_details=True
        )

        parsed = self._parse_chunks(self._run_chat_stream(Mock(), req))
        details = next(chunk["sglext"] for chunk in parsed if "sglext" in chunk)[
            "spec_tokens_details"
        ]
        self.assertEqual([item["spec_cap_length"] for item in details], [1.0, 2.0])
        self.assertEqual(
            [item["spec_cap_lens_histogram"] for item in details],
            [[0, 1], [1, 1]],
        )

    def _collect_continuous_usage(self, cached_tokens):
        content = {
            "text": "Hello",
            "meta_info": {
                "id": "chatcmpl-cont-usage",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cached_tokens": cached_tokens,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": None,
                "output_top_logprobs": None,
            },
            "index": 0,
        }
        req = _user_request(stream=True)

        async def _collect():
            chunks = []
            async for chunk in self.chat._generate_stream_content(
                content=content,
                index=0,
                request=req,
                created=123,
                stream_offsets={},
                reasoning_parser_dict={},
                parser_dict={},
                has_tool_calls={},
                choice_logprobs=None,
                finish_reason_type="stop",
                continuous_usage_stats=True,
                prompt_tokens={0: 10},
                reasoning_tokens={0: 0},
                completion_tokens={0: 2},
            ):
                chunks.append(chunk)
            return chunks

        chunks = get_or_create_event_loop().run_until_complete(_collect())
        return [c["usage"] for c in self._parse_chunks(chunks) if c.get("usage")]

    def test_continuous_usage_reports_cached_tokens(self):
        """continuous_usage_stats chunks include cached tokens when cache reporting is on."""
        enter_override(
            self, get_context().override_server_args(enable_cache_report=True)
        )
        for cached_tokens in (0, 6):
            with self.subTest(cached_tokens=cached_tokens):
                usages = self._collect_continuous_usage(cached_tokens=cached_tokens)
                self.assertTrue(usages, "continuous_usage_stats attached no usage")
                self.assertEqual(
                    usages[0]["prompt_tokens_details"]["cached_tokens"],
                    cached_tokens,
                )

    def test_continuous_usage_omits_cached_tokens_when_report_disabled(self):
        """With cache reporting off, continuous_usage_stats must not leak cached tokens."""
        enter_override(
            self, get_context().override_server_args(enable_cache_report=False)
        )
        usages = self._collect_continuous_usage(cached_tokens=6)
        self.assertTrue(usages, "continuous_usage_stats attached no usage")
        self.assertIsNone(usages[0].get("prompt_tokens_details"))

    # ------------- incremental streaming output tests -------------
    def test_incremental_streaming_output_delta(self):
        """Test that streaming with incremental_streaming_output produces correct deltas.

        When incremental_streaming_output is enabled, content["text"] is already the
        incremental delta (not the full accumulated text). The delta computation must
        use content["text"] directly instead of slicing by the accumulated buffer length.

        Regression test for https://github.com/sgl-project/sglang/issues/22510.
        """
        # Enable incremental_streaming_output on the mock
        enter_override(
            self, get_context().override_server_args(incremental_streaming_output=True)
        )

        # Simulate incremental streaming: each yield has ONLY the new text (delta),
        # NOT the full accumulated text.
        incremental_chunks = [
            ("I am", None),
            (" a large", None),
            (" language model", None),
            (".", {"type": "stop", "matched": None}),
        ]

        async def _mock_generate_incremental():
            for text, finish_reason in incremental_chunks:
                yield {
                    "text": text,
                    "meta_info": {
                        "id": "chatcmpl-incr-test",
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "cached_tokens": 0,
                        "finish_reason": finish_reason,
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }

        self.tm.generate_request.return_value = _mock_generate_incremental()

        req = _user_request(temperature=0.7, max_tokens=100, stream=True)

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted_request, _ = self._adapt_with_mock_prompt(req, conv_mock)

        chunks = self._run_chat_stream(adapted_request, req)

        # Extract content deltas from SSE chunks
        deltas = []
        for c in chunks:
            if not c.startswith("data: ") or c.strip() == "data: [DONE]":
                continue
            data = json.loads(c[len("data: ") :])
            if "choices" in data and data["choices"]:
                content = data["choices"][0]["delta"].get("content")
                if content:
                    deltas.append(content)

        joined = "".join(deltas)
        self.assertEqual(
            joined,
            "I am a large language model.",
            f"Streaming deltas produced broken text: {deltas!r}",
        )

    # ------------- X-Data-Parallel-Rank header tests -------------

    def test_extract_routed_dp_rank_header_overrides_body(self):
        """Test that header value has higher priority than body."""
        self.fastapi_request.headers = {"x-data-parallel-rank": "3"}
        result = self.chat.extract_routed_dp_rank_from_header(
            self.fastapi_request, body_routed_dp_rank=1
        )
        self.assertEqual(result, 3)  # header wins

    def test_extract_routed_dp_rank_from_header_invalid(self):
        """Test that invalid header value raises HTTPException."""
        from fastapi import HTTPException

        self.fastapi_request.headers = {"x-data-parallel-rank": "abc"}
        with self.assertRaises(HTTPException) as context:
            self.chat.extract_routed_dp_rank_from_header(
                self.fastapi_request, body_routed_dp_rank=None
            )
        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("must be an integer", context.exception.detail)

    def _use_preserved_reasoning_template(self):
        template = _compile_jinja_template(
            "{% for m in messages if m.role == 'assistant' %}"
            "{% if m.reasoning_content is not string %}"
            "{{ raise_exception('Assistant thinking fields must be strings') }}"
            "{% endif %}<think>{{ m.reasoning_content }}</think>{% endfor %}"
        )
        self.tm.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: (
            template.render(messages=messages)
        )
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.force_reasoning = True
        self.chat.reasoning_parser = self.chat.tool_call_parser = "k2_horizon"

    def _assert_empty_reasoning_replays(self, message):
        self.assertEqual(message["reasoning_content"], "")
        request = ChatCompletionRequest(
            model="x",
            messages=[*self.basic_req.messages, message, *self.basic_req.messages],
        )
        self.chat._apply_jinja_template(request, None, False)
        self.assertEqual(self.tm.tokenizer.encode.call_args.args[0], "<think></think>")

    _K2_TOOL = {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}},
    }
    _K2_TOOL_TEXT = '<ifm|tool_call>{"name":"lookup","arguments":{}}</ifm|tool_call>'

    def test_empty_reasoning_response_replays(self):
        self._use_preserved_reasoning_template()
        for tool_only in (False, True):
            with self.subTest(tool_only=tool_only):
                request = ChatCompletionRequest(
                    model="x",
                    messages=self.basic_req.messages,
                    tools=[self._K2_TOOL] if tool_only else None,
                )
                ret = _spec_result(0)
                ret["text"] = "</ifm|think>" + (
                    self._K2_TOOL_TEXT if tool_only else "Hello"
                )
                response = self.chat._build_chat_response(request, [ret], created=123)
                message = response.model_dump(mode="json")["choices"][0]["message"]
                self.assertEqual(message["content"], "" if tool_only else "Hello")
                self.assertEqual(bool(message.get("tool_calls")), tool_only)
                self._assert_empty_reasoning_replays(message)

    def test_empty_stream_reasoning_each_choice(self):
        self.template_manager.force_reasoning = True
        self.chat.reasoning_parser = self.chat.tool_call_parser = "k2_horizon"
        for tool_only in (False, True):
            with self.subTest(tool_only=tool_only):
                request = ChatCompletionRequest(
                    model="x",
                    messages=self.stream_req.messages,
                    stream=True,
                    n=2,
                    tools=[self._K2_TOOL] if tool_only else None,
                )

                async def generate():
                    for text in (
                        "</ifm|thi",
                        "</ifm|think>" + (self._K2_TOOL_TEXT if tool_only else "Hello"),
                    ):
                        for index in range(request.n):
                            ret = _spec_result(index)
                            ret["text"] = text
                            if text == "</ifm|thi":
                                ret["meta_info"]["finish_reason"] = None
                            yield ret

                self.tm.generate_request.return_value = generate()
                chunks = self._parse_chunks(self._run_chat_stream(None, request))
                self.assertFalse(any("error" in chunk for chunk in chunks), chunks)
                choices = [c for chunk in chunks for c in chunk.get("choices", [])]
                for index in range(request.n):
                    with self.subTest(index=index):
                        selected = [c for c in choices if c["index"] == index]
                        self.assertTrue(selected)
                        self.assertEqual(selected[0]["delta"]["reasoning_content"], "")
                        for choice in selected:
                            self.assertIn(
                                choice["delta"].get("reasoning_content"), (None, "")
                            )
                        self.assertEqual(
                            selected[-1]["finish_reason"],
                            "tool_calls" if tool_only else "stop",
                        )
                        self.assertEqual(
                            "".join(c["delta"].get("content") or "" for c in selected),
                            "" if tool_only else "Hello",
                        )

    def test_unparsed_reasoning_remains_null(self):
        for parser, separate in ((None, True), ("k2_horizon", False)):
            with self.subTest(parser=parser, separate=separate):
                self.chat.reasoning_parser = parser
                request = self.basic_req.model_copy(
                    update={"separate_reasoning": separate}
                )
                response = self.chat._build_chat_response(
                    request, [_spec_result(0)], created=123
                )
                self.assertIsNone(response.choices[0].message.reasoning_content)

                async def generate():
                    yield _spec_result(0)

                self.tm.generate_request.return_value = generate()
                chunks = self._parse_chunks(self._run_chat_stream(None, request))
                self.assertFalse(any("error" in chunk for chunk in chunks))
                for chunk in chunks:
                    for choice in chunk.get("choices", []):
                        self.assertIsNone(choice["delta"].get("reasoning_content"))

    def test_empty_reasoning_is_null_for_non_k2_parser(self):
        """A non-K2 parser that finds no reasoning reports reasoning_content as None, not ''."""
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.force_reasoning = False
        request = self.basic_req.model_copy(update={"separate_reasoning": True})
        ret = _spec_result(0)
        ret["text"] = "Hello"
        response = self.chat._build_chat_response(request, [ret], created=123)
        message = response.choices[0].message
        self.assertEqual(message.content, "Hello")
        self.assertIsNone(message.reasoning_content)

    def test_missing_reasoning_history_still_rejected(self):
        self._use_preserved_reasoning_template()
        for reasoning in ({}, {"reasoning_content": None}):
            with self.subTest(reasoning=reasoning):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        *self.basic_req.messages,
                        {"role": "assistant", "content": "Hello", **reasoning},
                        *self.basic_req.messages,
                    ],
                )
                with self.assertRaisesRegex(
                    ValueError, "thinking fields must be strings"
                ):
                    self.chat._apply_jinja_template(request, None, False)

    def test_non_stream_reasoning_response_preserves_payload_whitespace(self):
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.force_reasoning = False

        req = _user_request(stream=False, separate_reasoning=True)
        ret = [
            {
                "text": "<think>\nLet me think\n</think>\n\nThe answer is 42.\n",
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 5,
                    "completion_tokens": 8,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "test",
                },
                "index": 0,
            }
        ]

        response = self.chat._build_chat_response(req, ret, created=123)

        message = response.choices[0].message
        self.assertEqual(message.reasoning_content, "\nLet me think\n")
        self.assertEqual(message.content, "\n\nThe answer is 42.\n")

    # ------------- reasoning config tests -------------
    def test_get_reasoning_from_request_default_true_toggle(self):
        self.tm.server_args.reasoning_parser = "qwen3"
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )

        enabled_by_default = _user_request()
        disabled_explicitly = _user_request(
            chat_template_kwargs={"enable_thinking": False}
        )

        self.assertTrue(self.chat._get_reasoning_from_request(enabled_by_default))
        self.assertFalse(self.chat._get_reasoning_from_request(disabled_explicitly))

    def test_get_reasoning_from_request_default_false_toggle(self):
        self.tm.server_args.reasoning_parser = "deepseek-v3"
        self.chat.reasoning_parser = "deepseek-v3"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=False
        )

        disabled_by_default = _user_request()
        enabled_explicitly = _user_request(chat_template_kwargs={"thinking": True})

        self.assertFalse(self.chat._get_reasoning_from_request(disabled_by_default))
        self.assertTrue(self.chat._get_reasoning_from_request(enabled_explicitly))

    def test_guarded_thinking_default_streaming(self):
        self._setup_fallback("ling3")
        cases = [
            (False, None, True),
            (True, None, False),
            (False, True, True),
            (True, False, False),
        ]
        for default, override, stream_reasoning in cases:
            with self.subTest(default=default, override=override):
                template = (
                    "{%- if enable_thinking is not defined -%}"
                    "{%- set enable_thinking = " + str(default).lower() + " -%}"
                    "{%- endif -%}"
                )
                force, config = detect_reasoning_pattern(template)
                self.template_manager.force_reasoning = force
                self.template_manager.reasoning_config = config
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=[{"role": "user", "content": "Hi"}],
                    stream=True,
                    stream_reasoning=stream_reasoning,
                    chat_template_kwargs=None
                    if override is None
                    else {"enable_thinking": override},
                )
                enabled = default if override is None else override
                self.assertEqual(
                    self.chat._get_reasoning_from_request(request), enabled
                )
                chunks = (["Let me think.", "</think>"] if enabled else []) + [
                    "The answer ",
                    "is 42.",
                ]
                parsers = {}
                reasoning_parts, content_parts = [], []
                for chunk in chunks + [""]:
                    reasoning, content = self.chat._process_reasoning_stream(
                        0,
                        chunk,
                        parsers,
                        {},
                        request,
                        finish_reason_type="stop" if chunk == "" else None,
                    )
                    reasoning_parts.append(reasoning or "")
                    content_parts.append(content or "")
                self.assertEqual("".join(content_parts), "The answer is 42.")
                self.assertEqual(
                    "".join(reasoning_parts), "Let me think." if enabled else ""
                )

    def _setup_mistral_reasoning(self):
        self.tm.server_args.reasoning_parser = "mistral"
        self.chat.reasoning_parser = "mistral"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="mistral"
        )

    def test_mistral_common_thinking_capability(self):
        self._setup_mistral_reasoning()
        self.chat._uses_mistral_common_tokenizer = True
        setting = self.tm.tokenizer.tokenizer.instruct_tokenizer.tokenizer.model_settings_builder.reasoning_effort
        for values, supported in [
            (None, False),
            (["none"], False),
            (["none", "high"], True),
        ]:
            with self.subTest(values=values):
                setting.values = values
                self.assertIs(self.chat.supports_mistral_common_thinking, supported)
        self.chat._uses_mistral_common_tokenizer = False
        self.assertFalse(self.chat.supports_mistral_common_thinking)

    def test_continued_open_reasoning_reaches_the_grammar(self):
        self._setup_mistral_reasoning()
        user = {"role": "user", "content": "Is [THINK] a token?"}
        cases = (
            ("[THINK]I need to check", "high", True),
            ("[THINK]a[/THINK]b[THINK]c", "high", True),
            ("[THINK]a[/THINK]{", "high", False),
            ("[THINK]I need to check", "none", False),
            (None, "high", False),
        )
        for prefix, effort, expected in cases:
            with self.subTest(prefix=prefix, effort=effort):
                fields = {
                    "messages": [user],
                    "reasoning_effort": effort,
                    "response_format": {"type": "json_object"},
                }
                if prefix is not None:
                    fields["messages"] = [
                        user,
                        {"role": "assistant", "content": prefix},
                    ]
                    fields["continue_final_message"] = True
                adapted, _ = self._convert_rendered_as("", **fields)
                self.assertIs(
                    get_request_reasoning_open(
                        adapted.sampling_params.get("custom_params")
                    ),
                    expected,
                )

    def test_continued_content_parts_follow_the_rendered_prefix(self):
        self._setup_mistral_reasoning()
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        cases = (
            ("string", "Prefix", "[THINK]new[/THINK]answer", ("new", "answer"), False),
            (
                "string",
                "[THINK]checking",
                " more[/THINK]answer",
                (" more", "answer"),
                True,
            ),
            (
                "openai",
                "[THINK]checking",
                "[THINK]new[/THINK]answer",
                ("new", "answer"),
                False,
            ),
        )
        for content_format, text, output, expected, reasoning_open in cases:
            self.template_manager.jinja_template_content_format = content_format
            fields = {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": text}]},
                ],
                "continue_final_message": True,
                "reasoning_effort": "high",
                "separate_reasoning": True,
            }
            with self.subTest(content_format=content_format, text=text):
                adapted, _ = self._convert_rendered_as("", **fields)
                self.assertIs(
                    get_request_reasoning_open(
                        adapted.sampling_params.get("custom_params")
                    ),
                    reasoning_open,
                )
                for stream in (False, True):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(output, 2), stream, **fields
                        ),
                        (*expected, []),
                    )

    def test_glm45_skipped_think_finish_metadata(self):
        self.chat.reasoning_parser = "glm45"
        self.chat.tool_call_parser = None
        self.template_manager.force_reasoning = True
        self.tm.model_config.hf_eos_token_id = {4}
        for stream, fields, expected in (
            (False, {}, ("", "answer", [])),
            (True, {}, ("answer", "answer", [])),
            (False, {"stop_token_ids": [4]}, ("answer", "", [])),
            (True, {"stop_token_ids": [4]}, ("answer", "", [])),
            (False, {"response_format": {"type": "json_object"}}, ("answer", "", [])),
            (True, {"response_format": {"type": "json_object"}}, ("answer", "", [])),
        ):
            with self.subTest(stream=stream, fields=fields):
                self.assertEqual(
                    self._served(
                        self._stopped_on_token("answer", 4),
                        stream,
                        **fields,
                    ),
                    expected,
                )

    # --- fallback path tests (config=None, uses reasoning_default) ---

    def _setup_fallback(self, parser_name):
        """Set up reasoning with config=None to exercise the fallback path."""
        self.tm.server_args.reasoning_parser = parser_name
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        self.chat.reasoning_parser = parser_name
        self.template_manager.reasoning_config = None

    def test_fallback_enable_thinking_mode_default_on(self):
        self._setup_fallback("qwen3")
        req_default = _user_request()
        self.assertTrue(self.chat._get_reasoning_from_request(req_default))

        req_disabled = _user_request(chat_template_kwargs={"enable_thinking": False})
        self.assertFalse(self.chat._get_reasoning_from_request(req_disabled))

    def test_fallback_no_detector_returns_false(self):
        self.chat.reasoning_parser = "qwen3"
        self.chat._reasoning_detector = None
        self.template_manager.reasoning_config = None
        req = _user_request()
        self.assertFalse(self.chat._get_reasoning_from_request(req))

    # --- poolside_v1 (Laguna-XS.2) regression tests ---

    def test_qwen4_serving_contracts(self):
        sa = ServerArgs(model_path="dummy", trust_request_chat_template=True)
        sa.default_chat_template_kwargs = {"reasoning_effort": "low"}
        reset_context(), publish(sa, role="tokenizer")
        tm, tpl, act = self.tm, self.template_manager, Mock(return_value=[1, 3])
        tm.server_args.tool_call_parser = tm.server_args.reasoning_parser = "qwen4"
        tids = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
        ns = {
            "chat_template": None,
            "bos_token_id": None,
            "eos_token_id": 2,
            "apply_chat_template": act,
        }
        ns["convert_tokens_to_ids"] = lambda _, t: tids.get(t)
        tm.tokenizer, tpl.chat_template_name = type("Qwen4Tokenizer", (), ns)(), None
        chat, msg = OpenAIServingChat(tm, tpl), [{"role": "user", "content": "hi"}]
        nat, tpl.chat_template_name = chat.supports_native_reasoning_history(), "chatml"
        named, tpl.chat_template_name = chat.supports_native_reasoning_history(), None
        for b in (True, False):
            kw = {"enable_thinking": b, "reasoning_effort": "off" if b else "high"}
            r = ChatCompletionRequest(model="m", messages=msg, chat_template_kwargs=kw)
            self.assertRaises(ValueError, chat._convert_to_internal_request, r)
        p = {"model": "m", "messages": msg, "reasoning_effort": "none"}
        p["chat_template_kwargs"] = {"enable_thinking": True}
        chat._convert_to_internal_request(ChatCompletionRequest.model_validate(p))
        p["chat_template_kwargs"] = {"chat_template": "x"}
        err = chat._validate_request(ChatCompletionRequest.model_validate(p))
        ts = [Tool(type="function", function=Function(name="f", parameters={}))]
        cut = "<tool_call>\n<function=f>\n<parameter=a>\nx"
        q, call = cut + "</think>ok", cut + "\n</parameter>\n</function>\n</tool_call>"
        out, c = [], [1, 3, 4]
        cs = ((q, 2, [1, 3], None), (call, 2, c, None))
        for t, mid, pids, st in (*cs, (cut, 9, c, [9]), (cut, 2, c, [9])):
            rq = ChatCompletionRequest(model="m", messages=msg, tools=ts)
            rq.separate_reasoning, rq.input_ids, rq.stop_token_ids = False, pids, st
            m = {"id": "r", "prompt_tokens": 1, "completion_tokens": 1}
            m.update(finish_reason={"type": "stop", "matched": mid}, weight_version="0")
            out.append(chat._build_chat_response(rq, [{"text": t, "meta_info": m}], 0))
        mm = MessageProcessingResult("", [1], ["x"], None, None, [], [])
        got = (nat, named, act.call_args.kwargs["reasoning_effort"], "Qwen4" in err)
        got += (out[0].choices[0].message.content, out[1].choices[0].finish_reason)
        got += (out[2].choices[0].finish_reason, out[3].status_code)
        self.assertEqual(chat._engine_prompt(mm, True), ("input_ids", [1]))
        self.assertEqual(got, (True, False, "low", True, q, "tool_calls", "stop", 500))

    def test_qwen4_reasoning_gate_follows_the_prompt(self):
        """A prompt that already closed its think block must not leave the scheduler
        or the output parser waiting for </think>: the grammar would never apply, and
        the answer would come back as reasoning."""
        tids = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}

        class Qwen4Tokenizer:
            chat_template = None
            bos_token_id = None
            eos_token_id = tids["<|im_end|>"]

            def convert_tokens_to_ids(self, token):
                return tids.get(token)

            def apply_chat_template(self, *args, **kwargs):
                return [1, 3]

            def encode(self, text, **kwargs):
                pieces = text.replace("</think>", " </think> ").split()
                return [tids.get(piece, 9) for piece in pieces]

        self.tm.server_args.reasoning_parser = "qwen4"
        self.tm.tokenizer = Qwen4Tokenizer()
        self.template_manager.chat_template_name = None
        chat = OpenAIServingChat(self.tm, self.template_manager)
        user = {"role": "user", "content": "hi"}

        def continued(prefix):
            return {
                "messages": [user, {"role": "assistant", "content": prefix}],
                "continue_final_message": True,
            }

        for name, expected, fields in (
            ("new turn", True, {}),
            ("continued reasoning", True, continued("Let me")),
            ("continued answer", False, continued("Let me</think>Paris")),
            ("closed input_ids", False, {"input_ids": [1, 3, 9, 4]}),
            ("open input_ids", True, {"input_ids": [1, 3, 9]}),
        ):
            with self.subTest(name):
                request = ChatCompletionRequest(
                    model="m",
                    **{"messages": [user], "regex": "[0-9]+", **fields},
                )
                adapted, _ = chat._convert_to_internal_request(request)
                self.assertIs(adapted.require_reasoning, expected)

                reasoning = "I think" if expected else ""
                output = f"{reasoning}</think>42" if expected else "42"
                ret = {
                    "text": output,
                    "meta_info": {
                        "id": "chatcmpl-test",
                        "prompt_tokens": 4,
                        "completion_tokens": 2,
                        "finish_reason": {"type": "stop"},
                        "weight_version": "default",
                    },
                }
                response = chat._build_chat_response(request, [ret], 0)
                message = response.choices[0].message
                self.assertEqual(message.content, "42")
                self.assertEqual(message.reasoning_content or "", reasoning)
                streamed = chat._process_reasoning_stream(
                    0, output, {}, {}, request, finish_reason_type="stop"
                )
                self.assertEqual((streamed[0] or "", streamed[1]), (reasoning, "42"))


class TestProcessToolCallsWithRequiredToolChoice(unittest.TestCase):
    """Test _process_tool_calls with tool_choice='required' uses model-specific parser."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        tm = _MockTokenizerManager()
        tm.server_args.tool_call_parser = "kimi_k2"
        self.chat = OpenAIServingChat(tm, _MockTemplateManager())

    def test_required_with_parser_uses_function_call_parser(self):
        """tool_choice='required' should use FunctionCallParser when tool_call_parser is set."""
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            call_info = Mock()
            call_info.name = "get_weather"
            call_info.parameters = '{"location":"Tokyo"}'
            call_info.tool_index = 0

            parser_instance = ParserMock.return_value
            parser_instance.has_tool_call.return_value = True
            parser_instance.answers_without_calls.return_value = False
            parser_instance.split_thinking.side_effect = lambda text: ("", text)
            parser_instance.parse_non_stream.return_value = ("", [call_info])

            finish_reason = {"type": "stop", "matched": None}
            tools = [{"type": "function", "function": {"name": "get_weather"}}]

            tool_calls, text, fr = self.chat._process_tool_calls(
                text="<|tool_calls_section_begin|>...<|tool_calls_section_end|>",
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )

            self.assertIsNotNone(tool_calls)
            self.assertEqual(len(tool_calls), 1)
            self.assertEqual(tool_calls[0].function.name, "get_weather")
            self.assertEqual(fr["type"], "tool_calls")

    def test_empty_parser_result_is_not_reported_as_tool_call(self):
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value
            parser_instance.has_tool_call.return_value = True
            parser_instance.answers_without_calls.return_value = False
            parser_instance.split_thinking.side_effect = lambda text: ("", text)
            parser_instance.detector.supports_structural_tag.return_value = True
            parser_instance.parse_non_stream.return_value = ("Visible prefix.", [])

            finish_reason = {"type": "stop", "matched": None}
            tools = [{"type": "function", "function": {"name": "get_weather"}}]

            tool_calls, text, fr = self.chat._process_tool_calls(
                text="<|malformed_tool_call|>",
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )

            self.assertIsNone(tool_calls)
            self.assertEqual(text, "Visible prefix.")
            self.assertEqual(fr, {"type": "stop", "matched": None})

    def test_required_without_parser_falls_back_to_json(self):
        """tool_choice='required' without parser should parse as JSON array."""
        self.chat.tool_call_parser = None

        finish_reason = {"type": "stop", "matched": None}
        tools = [{"type": "function", "function": {"name": "get_weather"}}]

        tool_calls, text, fr = self.chat._process_tool_calls(
            text='[{"name":"get_weather","parameters":{"location":"Tokyo"}}]',
            tools=tools,
            finish_reason=finish_reason,
            tool_choice="required",
        )

        self.assertIsNotNone(tool_calls)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].function.name, "get_weather")

    def test_required_without_parser_invalid_json_returns_none(self):
        """tool_choice='required' without parser and invalid JSON returns tool_calls=None."""
        self.chat.tool_call_parser = None

        finish_reason = {"type": "stop", "matched": None}
        tools = [{"type": "function", "function": {"name": "get_weather"}}]

        tool_calls, text, fr = self.chat._process_tool_calls(
            text="<|tool_calls_section_begin|>not json",
            tools=tools,
            finish_reason=finish_reason,
            tool_choice="required",
        )

        self.assertIsNone(tool_calls)


class TestNormalizeToolContent(unittest.TestCase):
    """Unit tests for normalize_tool_content()."""

    def test_multiple_text_parts_joined(self):
        result = normalize_tool_content(
            "tool",
            [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}],
        )
        self.assertEqual(result, "hello world")

    def test_non_text_part_list_preserved(self):
        content = [{"name": "func", "output": "result"}]
        result = normalize_tool_content("tool", content)
        self.assertIs(result, content)


class TestUsageReasoningTokens(CustomTestCase):
    def test_reasoning_tokens_use_the_openai_field(self):
        """OpenAI clients read reasoning tokens from usage.completion_tokens_details."""
        from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor

        usage = UsageProcessor.calculate_token_usage(
            prompt_tokens=5, completion_tokens=7, reasoning_tokens=3
        )
        self.assertEqual(usage.completion_tokens_details.reasoning_tokens, 3)
        no_reasoning = UsageProcessor.calculate_token_usage(
            prompt_tokens=5, completion_tokens=7
        )
        self.assertEqual(no_reasoning.completion_tokens_details.reasoning_tokens, 0)


class TestShouldIncludeUsage(CustomTestCase):
    def test_explicit_include_usage_overrides_server_default(self):
        from sglang.srt.entrypoints.openai.utils import should_include_usage

        for include_usage, server_default, expected in (
            (False, True, False),
            (True, False, True),
            (None, True, True),
            (None, False, False),
        ):
            with self.subTest(
                include_usage=include_usage, server_default=server_default
            ):
                stream_options = StreamOptions(include_usage=include_usage)
                self.assertEqual(
                    should_include_usage(stream_options, server_default)[0], expected
                )


class TestRequestChatTemplateTrustGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.chat = OpenAIServingChat(_MockTokenizerManager(), _MockTemplateManager())

    def _request(self, **kwargs):
        return ChatCompletionRequest(
            model="test-model", messages=[{"role": "user", "content": "hi"}], **kwargs
        )

    def test_rejected_by_default(self):
        for template in ("{{ messages }}", "", None):
            with self.subTest(template=template):
                error = self.chat._validate_request(
                    self._request(chat_template_kwargs={"chat_template": template})
                )
                self.assertIn("--trust-request-chat-template", error)

    def test_allowed_when_trusted(self):
        with get_context().override_server_args(trust_request_chat_template=True):
            self.assertIsNone(
                self.chat._validate_request(
                    self._request(
                        chat_template_kwargs={"chat_template": "{{ messages }}"}
                    )
                )
            )

    def test_the_default_value_passes(self):
        for template in ("{{ messages }}", "", None):
            with self.subTest(template=template):
                self.chat.default_chat_template_kwargs = {"chat_template": template}
                request = self._request(
                    chat_template_kwargs={"chat_template": template}
                )
                self.assertIsNone(self.chat._validate_request(request))
                self.chat._apply_request_defaults(request)

    def test_merged_default_passes_later_checks(self):
        self.chat.default_chat_template_kwargs = {"chat_template": "{{ messages }}"}
        encoder = Mock()
        encoder.encode_native.return_value = NativePrompt(prompt_ids=[7, 8], tools=[])
        self.chat._encoding_adapter = Mock(
            spec=["native_encoder", "validate_request"],
            native_encoder=encoder,
            validate_request=Mock(return_value=None),
        )
        request = self._request()
        self.chat.prepare_native_prompt(request, protocol="messages", body={})
        self.assertIsNone(self.chat._validate_request(request))
        processed = self.chat._process_messages(request, is_multimodal=False)
        self.assertEqual(processed.prompt_ids, [7, 8])
        request.chat_template_kwargs["chat_template"] = "{{ 1 }}"
        with self.assertRaisesRegex(ValueError, "--trust-request-chat-template"):
            self.chat._process_messages(request, is_multimodal=False)


class TestStreamNullFieldsOutsideK3(CustomTestCase):
    def test_reasoning_content_key_kept(self):
        frame = json.loads(build_sse_content("id", 0, "m", 0, content="hi")[6:])
        choice = frame["choices"][0]
        self.assertIn("reasoning_content", choice["delta"])
        self.assertIsNone(choice["delta"]["reasoning_content"])
        self.assertNotIn("usage", choice)
        delta = json.loads(DeltaMessage(content="hi").model_dump_json())
        self.assertIn("reasoning_content", delta)
        self.assertIsNone(delta["reasoning_content"])

    def test_history_tool_call_without_id_keeps_its_keys(self):
        # Request messages reach chat templates through model_dump().
        call = ToolCall(function=FunctionResponse(name="f", arguments="{}"))
        self.assertEqual(call.model_dump()["type"], "function")
        streamed = call.model_dump(context=STREAM_DELTA_CONTEXT)
        self.assertNotIn("type", streamed)


class K3StreamSpecConformanceTestCase(unittest.TestCase):
    _STUB = GENERATION_STUB_TOKENS

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                incremental_streaming_output=True,
                enable_cache_report=False,
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.tm.server_args.incremental_streaming_output = True
        self.template_manager = _MockTemplateManager()
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        _use_chat_encoding(self.chat, "kimi_k3")
        self.fastapi_request = Mock(spec=Request)
        self.fastapi_request.headers = {}

    # ------------- helpers -------------
    def _event(self, *, index=0, rid="rid0", text="hi", finish=None, **meta):
        info = {
            "id": rid,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "reasoning_tokens": 4,
            "cached_tokens": 6,
            "output_token_logprobs_length": 0,
            "finish_reason": finish,
        }
        info.update(meta)
        return {
            "text": text,
            "output_ids": [101, 102],
            "meta_info": info,
            "index": index,
        }

    def _stream(self, events, req):
        """Stream ``events`` as the chat route does; the wire stays on ``self.wire``."""

        async def _gen():
            for e in events:
                yield e

        self.tm.generate_request = Mock(return_value=_gen())
        self.wire = self.chat.chat_wire.new_response(req, created=1_700_000_000)

        async def _run():
            out = []
            async for chunk in self.chat._generate_chat_stream(
                Mock(), req, self.fastapi_request, wire=self.wire
            ):
                out.append(chunk)
            return out

        return get_or_create_event_loop().run_until_complete(_run())

    @staticmethod
    def _frames(chunks):
        return [
            json.loads(c[len("data: ") :])
            for c in chunks
            if c.startswith("data: ") and c.strip() != "data: [DONE]"
        ]

    def _req(self, **kw):
        kw.setdefault("model", "kimi-k3")
        kw.setdefault("messages", [{"role": "user", "content": "Hi?"}])
        kw.setdefault("stream", True)
        return ChatCompletionRequest(**kw)

    def _engine(self, events):
        async def _gen():
            for e in events:
                if isinstance(e, BaseException):
                    raise e
                yield e

        self.tm.generate_request = Mock(side_effect=lambda *a, **k: _gen())
        self.tm.create_abort_task = Mock(return_value=None)

    # ------------- usage summary -------------
    def test_summary_frame_carries_both_usage_detail_objects(self):
        self.tm.server_args.enable_cache_report = False
        req = self._req(stream_options={"include_usage": True})
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )

        summary = [f for f in frames if f["choices"] == []]
        self.assertEqual(len(summary), 1, "expected exactly one summary frame")
        usage = summary[0]["usage"]
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 4)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 6)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.assertIs(type(usage[key]), int, key)

    def test_end_frame_usage_matches_summary_frame(self):
        req = self._req(stream_options={"include_usage": True})
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )
        end = [f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]]
        self.assertEqual(len(end), 1)
        end_usage = end[0]["choices"][0]["usage"]
        summary_usage = [f for f in frames if f["choices"] == []][0]["usage"]
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "completion_tokens_details",
            "prompt_tokens_details",
        ):
            self.assertEqual(end_usage[key], summary_usage[key], key)

    def test_continuous_usage_never_leaks_to_k3_increment_frames(self):
        for include in (True, False):
            req = self._req(
                stream_options={
                    "include_usage": include,
                    "continuous_usage_stats": True,
                }
            )
            frames = self._frames(
                self._stream(
                    [
                        self._event(text="hello"),
                        self._event(text="!", finish={"type": "stop", "matched": None}),
                    ],
                    req,
                )
            )
            summaries = [f for f in frames if not f["choices"]]
            self.assertEqual(len(summaries), int(include))
            for frame in frames:
                if frame["choices"]:
                    self.assertIsNone(frame.get("usage"))
                    choice = frame["choices"][0]
                    if choice["finish_reason"]:
                        self.assertIsInstance(choice["usage"], dict)
                    else:
                        self.assertIsNone(choice.get("usage"))

    # ------------- usage accounting headers -------------
    def test_usage_headers_agree_with_the_final_usage(self):
        self.tm.server_args.enable_cache_report = False
        req = self._req(stream_options={"include_usage": True})
        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Test-Usage"):
            frames = self._frames(
                self._stream(
                    [self._event(finish={"type": "stop", "matched": None})], req
                )
            )
            headers = self.wire.headers()
        usage = [f for f in frames if f["choices"] == []][0]["usage"]
        self.assertEqual(
            int(headers["X-Test-Usage-Prompt-Tokens"]), usage["prompt_tokens"]
        )
        self.assertEqual(
            int(headers["X-Test-Usage-Cached-Tokens"]),
            usage["prompt_tokens_details"]["cached_tokens"],
        )
        self.assertEqual(usage["prompt_tokens"], 10 - self._STUB)

    # ------------- constant response id -------------
    def test_wire_id_is_constant_across_frames_with_n_gt_1(self):
        req = self._req(n=2, stream_options={"include_usage": True})
        chunks = self._stream(
            [
                self._event(index=0, rid="a1b2c3d4e5f60718", text="one"),
                self._event(index=1, rid="99887766554433", text="two"),
                self._event(
                    index=0,
                    rid="a1b2c3d4e5f60718",
                    text="one.",
                    finish={"type": "stop", "matched": None},
                ),
                self._event(
                    index=1,
                    rid="99887766554433",
                    text="two.",
                    finish={"type": "stop", "matched": None},
                ),
            ],
            req,
        )
        frames = self._frames(chunks)
        ids = {f["id"] for f in frames}
        self.assertEqual(len(ids), 1, f"id must be constant, saw {sorted(ids)}")
        self.assertRegex(ids.pop(), r"^chatcmpl-[0-9a-f]{24}$")
        created = {f["created"] for f in frames}
        self.assertEqual(len(created), 1, "created must be constant too")
        self.assertTrue(all(len(f["choices"]) <= 1 for f in frames))
        finished = {
            f["choices"][0]["index"]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        }
        self.assertEqual(finished, {0, 1})

    def test_wire_id_separates_rids_that_share_no_hex(self):
        wire = KimiK3ChatWire(tokenizer=None)
        seen = set()
        for rid in ("req-a", "req-b", "x", "y"):
            response = wire.new_response(self._req(), created=1_700_000_000)
            response_id = response.response_id(rid)
            self.assertRegex(response_id, r"^chatcmpl-[0-9a-f]{24}$")
            seen.add(response_id)
        self.assertEqual(len(seen), 4, f"ids collided: {sorted(seen)}")

    def test_wire_id_sorts_lexicographically_by_time(self):
        wire = KimiK3ChatWire(tokenizer=None)
        early = wire.new_response(self._req(), created=1_700_000_000)
        late = wire.new_response(self._req(), created=1_700_000_001)
        self.assertLess(early.response_id("same-rid"), late.response_id("same-rid"))

    # ------------- abort finish reasons -------------
    def test_abort_becomes_server_interrupted_not_an_error_frame(self):
        req = self._req()
        chunks = self._stream(
            [
                self._event(text="partial"),
                self._event(
                    text="partial",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                        "message": "engine died",
                    },
                ),
            ],
            req,
        )
        for c in chunks:
            self.assertNotIn('"error"', c, f"error-only frame on the wire: {c}")
        frames = self._frames(chunks)
        end = [f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]]
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]["choices"][0]["finish_reason"], "server_interrupted")
        self.assertIsInstance(end[0]["choices"][0]["usage"], dict)

    def test_mid_stream_failure_ends_every_open_choice(self):
        abort = self._event(
            index=0,
            text="",
            finish={
                "type": "abort",
                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                "message": "oom",
            },
        )
        for name, failure in (("abort", abort), ("exception", RuntimeError("died"))):
            with self.subTest(failure=name):
                req = self._req(n=2)
                self._engine(
                    [
                        self._event(index=0, rid="r0", text="one"),
                        self._event(index=1, rid="r1", text="two"),
                        failure,
                    ]
                )
                wire = self.chat.chat_wire.new_response(req, created=0)

                async def _run():
                    return [
                        c
                        async for c in self.chat._generate_chat_stream(
                            Mock(), req, self.fastapi_request, wire=wire
                        )
                    ]

                frames = self._frames(
                    get_or_create_event_loop().run_until_complete(_run())
                )
                ends = {
                    f["choices"][0]["index"]: f["choices"][0]["finish_reason"]
                    for f in frames
                    if f["choices"] and f["choices"][0]["finish_reason"]
                }
                self.assertEqual(
                    ends, {0: "server_interrupted", 1: "server_interrupted"}
                )

    def test_non_streaming_abort_is_server_interrupted(self):
        self._engine(
            [self._event(text="part", finish={"type": "abort"}, weight_version="v")]
        )
        response = get_or_create_event_loop().run_until_complete(
            self.chat._handle_non_streaming_request(
                Mock(), self._req(stream=False), None
            )
        )
        self.assertEqual(response.choices[0].finish_reason, "server_interrupted")

    def _abort_before_first_token(self, status_code):
        async def _gen():
            yield self._event(
                text="",
                finish={
                    "type": "abort",
                    "status_code": status_code,
                    "message": "grammar failed",
                },
            )

        self.tm.generate_request = Mock(return_value=_gen())
        self.tm.create_abort_task = Mock(return_value=None)
        return get_or_create_event_loop().run_until_complete(
            self.chat._handle_streaming_request(
                Mock(), self._req(), self.fastapi_request
            )
        )

    def test_client_abort_before_first_token_is_an_http_error(self):
        with self.assertRaises(HTTPException) as ctx:
            self._abort_before_first_token(HTTPStatus.BAD_REQUEST)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.detail, "grammar failed")

    # ------------- pre-stream errors -------------
    def test_error_body_is_wrapped_in_an_error_envelope(self):
        response = self.chat.create_error_response("bad thing", "invalid_request_error")
        payload = json.loads(bytes(response.body))
        self.assertIn("error", payload)
        self.assertEqual(payload["error"]["message"], "bad thing")
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(response.status_code, 400)

    def test_request_validation_errors_use_the_error_envelope(self):
        from types import SimpleNamespace

        from fastapi.exceptions import RequestValidationError

        from sglang.srt.entrypoints.http_server import validation_exception_handler

        error = RequestValidationError(
            errors=[{"loc": ("body", "messages"), "msg": "bad", "type": "x"}]
        )

        def handle(path):
            request = SimpleNamespace(
                url=SimpleNamespace(path=path),
                scope={"root_path": ""},
                app=SimpleNamespace(
                    state=SimpleNamespace(openai_serving_chat=self.chat)
                ),
            )
            return get_or_create_event_loop().run_until_complete(
                validation_exception_handler(request, error)
            )

        response = handle("/v1/chat/completions")
        self.assertEqual(response.status_code, 400)
        self.assertIn("message", json.loads(bytes(response.body))["error"])

        _use_chat_encoding(self.chat, None)
        payload = json.loads(bytes(handle("/v1/chat/completions").body))
        self.assertNotIn("error", payload)

    def test_internal_content_without_a_byte_decoder_is_a_client_error(self):
        self.tm.tokenizer.model = None
        self.tm.tokenizer.tokenizer = None
        self._engine([self._event(finish={"type": "stop", "matched": None})])
        response = get_or_create_event_loop().run_until_complete(
            self.chat.handle_request(
                self._req(stream_options={"include_internal_content": True}),
                self.fastapi_request,
            )
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "byte decoder", json.loads(bytes(response.body))["error"]["message"]
        )
        self.tm.generate_request.assert_not_called()

    # ------------- internal content token ids -------------
    def test_tool_wire_usage_and_internal_content_with_buffered_markers(self):
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            tools=[{"type": "function", "function": {"name": "python"}}],
            stream_options={
                "include_internal_content": True,
                "include_usage": True,
                "continuous_usage_stats": True,
            },
        )
        pieces = [
            TOOLS_OPEN,
            '<|open|>call tool="python" index="1"<|sep|>',
            '<|open|>argument key="code" type="string"<|sep|>',
            "first",
            "second",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            TOOLS_CLOSE,
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i - 100].encode()
        )
        events = []
        for i, piece in enumerate(pieces):
            event = self._event(
                text=piece,
                completion_tokens=i + 1,
                finish={"type": "stop"} if i == len(pieces) - 1 else None,
            )
            event["output_ids"] = [100 + i]
            events.append(event)
        frames = self._frames(self._stream(events, req))
        fragments = []
        for frame in frames:
            if not frame["choices"]:
                continue
            self.assertIsNone(frame.get("usage"))
            choice = frame["choices"][0]
            delta = choice["delta"]
            self.assertNotIn("internal_content", delta)
            if delta.get("tool_calls"):
                call = delta["tool_calls"][0]
                if "id" in call:
                    self.assertRegex(call["id"], r"^call_[0-9a-f]{24}$")
                    self.assertEqual(call["function"]["arguments"], "")
                    self.assertEqual(choice["internal_content"][0]["token_ids"], [101])
                else:
                    self.assertEqual(set(call), {"index", "function"})
                    self.assertEqual(set(call["function"]), {"arguments"})
                    fragment = call["function"]["arguments"]
                    # "{" comes with the opening, which already carried [101].
                    expected_ids = {
                        "{": None,
                        '"code": "': [102],
                        "first": [103],
                        "second": [104],
                        '"': [105],
                        "}": [106],
                    }
                    internal = choice.get("internal_content")
                    self.assertEqual(
                        internal and internal[0]["token_ids"], expected_ids[fragment]
                    )
                    fragments.append(fragment)
        self.assertEqual(json.loads("".join(fragments)), {"code": "firstsecond"})
        self.assertIn("first", fragments)
        self.assertIn("second", fragments)
        terminal = [
            f["choices"][0]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        ][0]
        self.assertEqual(terminal["finish_reason"], "tool_calls")

    def test_one_engine_batch_has_separate_reasoning_and_content_token_ids(self):
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        pieces = [
            "thought",
            "<|close|>think<|sep|>",
            "<|open|>response<|sep|>",
            "answer",
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        event = self._event(
            text="".join(pieces), finish={"type": "stop"}, completion_tokens=4
        )
        event["output_ids"] = list(range(4))
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([event], req))
        increments = [
            c
            for f in frames
            for c in f.get("choices", [])
            if c["delta"].get("content") or c["delta"].get("reasoning_content")
        ]
        self.assertEqual(len(increments), 2)
        self.assertEqual(increments[0]["internal_content"], [{"token_ids": [0]}])
        self.assertEqual(increments[1]["internal_content"], [{"token_ids": [3]}])

    def test_reclassified_reasoning_keeps_original_token_ids(self):
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        pieces = ["answer", "<|close|>response<|sep|>"]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        events = []
        for i, text in enumerate(pieces):
            event = self._event(
                text=text,
                completion_tokens=i + 1,
                finish={"type": "stop"} if i == 1 else None,
            )
            event["output_ids"] = [i]
            events.append(event)
        req = self._req(
            stream_options={"include_internal_content": True},
            chat_template_kwargs={"force_nonempty_content": True},
        )
        frames = self._frames(self._stream(events, req))
        increments = [
            c
            for f in frames
            for c in f.get("choices", [])
            if c["delta"].get("content") or c["delta"].get("reasoning_content")
        ]
        self.assertEqual(len(increments), 2)
        self.assertEqual(increments[0]["delta"]["reasoning_content"], "answer")
        self.assertEqual(increments[1]["delta"]["content"], "answer")
        for choice in increments:
            self.assertEqual(choice["internal_content"], [{"token_ids": [0]}])

    def test_truncated_tool_header_does_not_synthesize_arguments(self):
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(tools=[{"type": "function", "function": {"name": "python"}}])
        text = TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
        frames = self._frames(
            self._stream([self._event(text=text, finish={"type": "length"})], req)
        )
        args = "".join(
            call["function"]["arguments"]
            for f in frames
            for choice in f["choices"]
            for call in choice["delta"].get("tool_calls", [])
        )
        self.assertEqual(args, "{")
        terminal = [
            f["choices"][0]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        ][0]
        self.assertEqual(terminal["finish_reason"], "length")

    def test_internal_content_is_ignored_outside_k3(self):
        _use_chat_encoding(self.chat, None)
        req = self._req(stream_options={"include_internal_content": True})
        chunks = self._stream(
            [self._event(text="hi", finish={"type": "stop", "matched": None})], req
        )
        self.assertFalse([c for c in chunks if "internal_content" in c])

    # ------------- only /v1/chat/completions takes the K3 wire -------------
    def test_anthropic_stream_errors_keep_their_stock_shape(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        cases = {
            "overloaded_error": [
                self._event(text="partial"),
                self._event(
                    text="",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                        "message": "oom",
                    },
                ),
            ],
            "invalid_request_error": [
                self._event(
                    text="",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.BAD_REQUEST,
                        "message": "too long",
                    },
                )
            ],
        }
        anthropic_request = AnthropicMessagesRequest(
            model="kimi-k3", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        for error_type, events in cases.items():
            with self.subTest(error_type=error_type):
                self._engine(events)

                async def _run():
                    return [
                        frame
                        async for frame in AnthropicServing(
                            self.chat
                        )._generate_anthropic_stream(
                            Mock(), self._req(), anthropic_request, self.fastapi_request
                        )
                    ]

                frames = get_or_create_event_loop().run_until_complete(_run())
                self.assertIn(f'"type":"{error_type}"', "".join(frames))

    def test_anthropic_response_ignores_the_usage_headers(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        req = self._req(stream=False)
        self.chat._convert_to_internal_request = Mock(return_value=(Mock(), req))
        anthropic_request = AnthropicMessagesRequest(
            model="kimi-k3", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        done = self._event(finish={"type": "stop", "matched": None}, weight_version="v")
        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Test-Usage"):
            self._engine([done])
            openai = get_or_create_event_loop().run_until_complete(
                self.chat._handle_non_streaming_request(Mock(), req, None)
            )
            self._engine([done])
            anthropic = get_or_create_event_loop().run_until_complete(
                AnthropicServing(self.chat)._handle_non_streaming(
                    req, anthropic_request, None
                )
            )
        self.assertEqual(openai.headers["X-Test-Usage-Prompt-Tokens"], "7")
        self.assertEqual(anthropic.status_code, 200)
        self.assertEqual(json.loads(bytes(anthropic.body))["type"], "message")


class KimiK3ThinkingTestCase(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                tool_call_parser="kimi_k3",
                reasoning_parser="kimi_k3",
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.tm.server_args.tool_call_parser = "kimi_k3"
        self.tm.server_args.reasoning_parser = "kimi_k3"
        self.tm.chat_template_name = None
        self.tm.tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
        template_manager = _MockTemplateManager()
        template_manager.chat_template_name = None
        template_manager.jinja_template_content_format = "string"
        self.chat = OpenAIServingChat(self.tm, template_manager)
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"

    def _template_kwargs(self, **kwargs):
        request = ChatCompletionRequest(model="x", messages=self.MESSAGES, **kwargs)
        self.chat._process_messages(request, is_multimodal=False)
        return self.tm.tokenizer.apply_chat_template.call_args.kwargs

    def test_keep_is_accepted(self):
        request = ChatCompletionRequest(
            model="x", messages=self.MESSAGES, thinking={"keep": "none"}
        )
        self.assertIsNone(self.chat._validate_request(request))

    def test_bad_thinking_is_a_client_error(self):
        for thinking in (False, {"type": "bogus"}):
            with self.subTest(thinking=thinking):
                request = ChatCompletionRequest(
                    model="x", messages=self.MESSAGES, thinking=thinking
                )
                self.assertIn("invalid thinking", self.chat._validate_request(request))

    def test_kimi_k3_named_tool_choice_prompt_narrowing(self):
        weather = {"type": "function", "function": {"name": "get_weather"}}
        audit = {"type": "function", "function": {"name": "write_audit_log"}}
        choice = {"type": "function", "function": {"name": "write_audit_log"}}

        kwargs = self._template_kwargs(tools=[weather, audit], tool_choice=choice)
        self.assertEqual(kwargs.get("tool_choice"), "required")
        self.assertEqual(
            [t["function"]["name"] for t in kwargs["tools"]], ["write_audit_log"]
        )

        # Explicit chat_template_kwargs["tool_choice"] is preserved.
        override = self._template_kwargs(
            tools=[weather, audit],
            tool_choice=choice,
            chat_template_kwargs={"tool_choice": "auto"},
        )
        self.assertEqual(override.get("tool_choice"), "auto")
        self.assertEqual(
            [t["function"]["name"] for t in override["tools"]], ["write_audit_log"]
        )

        # Message-level target tool is preserved and top-level distractors dropped.
        messages = [
            {"role": "system", "content": "", "tools": [audit]},
            {"role": "user", "content": "hi"},
        ]
        for top_level_tools in (None, [weather]):
            request = ChatCompletionRequest(
                model="x",
                messages=messages,
                tools=top_level_tools,
                tool_choice=choice,
            )
            self.chat._process_messages(request, is_multimodal=False)
            call_args = self.tm.tokenizer.apply_chat_template.call_args
            self.assertEqual(call_args.kwargs.get("tool_choice"), "required")
            self.assertIsNone(call_args.kwargs["tools"])
            self.assertEqual(
                [t["function"]["name"] for t in call_args.args[0][0]["tools"]],
                ["write_audit_log"],
            )


class AutoToolsJsonResponseFormatTestCase(unittest.TestCase):
    TOOL = {
        "type": "function",
        "function": {
            "name": "list_files",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    RESPONSE_FORMAT = {
        "type": "json_schema",
        "json_schema": {
            "name": "files",
            "schema": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "note": {"type": "string"},
                },
                "required": ["count"],
                "additionalProperties": False,
            },
        },
    }

    def _make_chat(
        self, tool_call_parser, *, grammar_backend="xgrammar", reasoning_parser=None
    ):
        reset_context()
        self.addCleanup(reset_context)
        init_parser = None if tool_call_parser == "deepseekv41" else tool_call_parser
        publish(
            ServerArgs(
                model_path="dummy",
                tool_call_parser=init_parser,
                reasoning_parser=reasoning_parser,
                grammar_backend=grammar_backend,
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        tm = _MockTokenizerManager()
        tm.server_args.tool_call_parser = init_parser
        tm.server_args.reasoning_parser = reasoning_parser
        tm.server_args.grammar_backend = grammar_backend
        tm.chat_template_name = None
        tm.tokenizer.apply_chat_template = Mock(return_value="prompt")
        tm.tokenizer.get_vocab = Mock(return_value={})
        template_manager = _MockTemplateManager()
        template_manager.chat_template_name = None
        template_manager.jinja_template_content_format = "string"
        chat = OpenAIServingChat(tm, template_manager)
        chat.tool_call_parser = tool_call_parser
        chat.reasoning_parser = reasoning_parser
        if tool_call_parser == "kimi_k3":
            _use_chat_encoding(chat, "kimi_k3")
            tm.tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
        return chat

    def test_standard_parsers_compose_or_structural_tag_for_auto_tools_and_json_schema(
        self,
    ):
        for parser_name in ("glm47", "deepseekv41", "qwen3_coder", "hermes", "kimi_k3"):
            with self.subTest(parser=parser_name):
                chat = self._make_chat(parser_name)
                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "list /tmp"}],
                    tools=[self.TOOL],
                    tool_choice="auto",
                    response_format=self.RESPONSE_FORMAT,
                )
                adapted, _ = chat._convert_to_internal_request(req)
                sp = adapted.sampling_params
                self.assertNotIn("json_schema", sp)
                self.assertIn("structural_tag", sp)
                tag = json.loads(sp["structural_tag"])
                self.assertEqual(tag["format"]["type"], "or")

    def test_fallback_for_ambiguous_parser_non_xgrammar_and_required_conflict(self):
        for parser_name, backend in (
            ("llama3", "xgrammar"),
            ("deepseekv31", "xgrammar"),
            ("mistral", "xgrammar"),
            ("hermes", "llguidance"),
        ):
            with self.subTest(parser=parser_name, backend=backend):
                chat = self._make_chat(parser_name, grammar_backend=backend)
                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "list /tmp"}],
                    tools=[self.TOOL],
                    tool_choice="auto",
                    response_format=self.RESPONSE_FORMAT,
                )
                adapted, _ = chat._convert_to_internal_request(req)
                self.assertIn("json_schema", adapted.sampling_params)
                self.assertNotIn("structural_tag", adapted.sampling_params)

        chat = self._make_chat("hermes")
        req_required = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "list /tmp"}],
            tools=[self.TOOL],
            tool_choice="required",
            response_format=self.RESPONSE_FORMAT,
        )
        with self.assertRaises(ValueError):
            chat._convert_to_internal_request(req_required)

    def test_quoted_tool_tag_in_json_answer_stays_content_non_stream_and_stream(self):
        chat = self._make_chat("glm47")
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "summarize"}],
            tools=[self.TOOL],
            tool_choice="auto",
            response_format=self.RESPONSE_FORMAT,
        )
        chat._convert_to_internal_request(req)
        self.assertTrue(req._answer_or_tools_constrained)
        payload = '{"count": 1, "note": "<tool_call>list_files<arg_key>path</arg_key><arg_value>/tmp</arg_value></tool_call>"}'

        calls, text, _ = chat._process_tool_calls(
            payload,
            req.tools,
            {"type": "stop", "matched": None},
            "auto",
            answer_or_tools=req._answer_or_tools_constrained,
        )
        self.assertIsNone(calls)
        self.assertEqual(text, payload)

        parser = FunctionCallParser(req.tools, "glm47", answer_or_tools=True)
        out_text = ""
        out_calls = []
        for piece in (
            "  ",
            '{"count": 1, "note": "',
            "<tool_call>list_files<arg_key>path</arg_key>",
            "<arg_value>/tmp</arg_value></tool_call>",
            '"}',
        ):
            for normal, seg_calls in parser.parse_stream_segments(piece):
                out_text += normal
                out_calls.extend(seg_calls)
        end_text, end_calls = parser.parse_stream_end()
        out_text += end_text
        out_calls.extend(end_calls)
        self.assertEqual(out_calls, [])
        self.assertEqual(out_text, "  " + payload)

    def test_kimik3_answer_stream_and_non_stream_strip_outer_markers(self):
        tools = [Tool(**self.TOOL)]
        cases = (
            '{"count": 1, "note": "<|open|>tools<|sep|>", "n": "<|close|>response<|sep|>", "m": "<|close|>message<|sep|>"}',
            '"<|close|>response<|sep|>"',
            "42",
        )
        for payload in cases:
            framed = f"<|open|>response<|sep|>{payload}<|close|>response<|sep|><|close|>message<|sep|>"
            unframed_tail = f"{payload}<|close|>response<|sep|>"
            # Non-streaming without --reasoning-parser kimi_k3
            parser = FunctionCallParser(tools, "kimi_k3", answer_or_tools=True)
            self.assertFalse(parser.has_tool_call(framed))
            self.assertEqual(parser.strip_answer_outer_markers(framed), payload)
            self.assertEqual(parser.strip_answer_outer_markers(unframed_tail), payload)
            # Streaming split across marker boundaries without --reasoning-parser kimi_k3
            for label, chunks in (
                ("1-char", list(framed)),
                (
                    "boundary",
                    [
                        "<|open|>resp",
                        f"onse<|sep|>{payload}<|clo",
                        "se|>response<|s",
                        "ep|><|close|>mes",
                        "sage<|sep|>",
                    ],
                ),
                (
                    "truncated-close-token",
                    ["<|open|>response<|sep|>", payload, "<|close|>"],
                ),
                (
                    "truncated-close-resp",
                    ["<|open|>response<|sep|>", payload, "<|close|>response"],
                ),
                ("pre-stripped", [payload]),
            ):
                with self.subTest(payload=payload[:20], label=label):
                    sp = FunctionCallParser(tools, "kimi_k3", answer_or_tools=True)
                    out_text, out_calls = "", []
                    for piece in chunks:
                        for normal, seg_calls in sp.parse_stream_segments(piece):
                            out_text += normal
                            out_calls.extend(seg_calls)
                    end_text, end_calls = sp.parse_stream_end()
                    out_text += end_text
                    out_calls.extend(end_calls)
                    self.assertEqual(out_calls, [])
                    self.assertEqual(out_text, payload)

    def test_or_grammar_accepts_post_think_leading_whitespace_before_json(self):
        import xgrammar as xgr
        from xgrammar.testing import _is_grammar_accept_string

        tools = [Tool(**self.TOOL)]
        schema = json.dumps(
            {
                "type": "object",
                "properties": {"sum": {"type": "integer"}},
                "required": ["sum"],
                "additionalProperties": False,
            }
        )
        for parser_name in ("hermes", "glm47"):
            with self.subTest(parser=parser_name):
                parser = FunctionCallParser(tools, parser_name)
                kind, tag = parser.get_answer_structure_constraint(schema)
                self.assertEqual(kind, "structural_tag")
                grammar = xgr.Grammar.from_structural_tag(tag)
                self.assertTrue(_is_grammar_accept_string(grammar, '{"sum": 42}'))
                self.assertTrue(_is_grammar_accept_string(grammar, '\n\n{"sum": 42}'))
                self.assertFalse(_is_grammar_accept_string(grammar, "\n\nHello world"))

        # Finding #5 & #6 & #7: Hermes non-strict arguments reject null, max_whitespace_cnt
        # bounds leading whitespace, and colliding $defs across tools still compose cleanly.
        colliding_tools = [
            Tool(
                type="function",
                function={
                    "name": "tool_a",
                    "parameters": {
                        "$defs": {"Item": {"type": "integer"}},
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/Item"}},
                    },
                },
            ),
            Tool(
                type="function",
                function={
                    "name": "tool_b",
                    "parameters": {
                        "$defs": {"Item": {"type": "string"}},
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/Item"}},
                    },
                },
            ),
        ]
        hermes = FunctionCallParser(colliding_tools, "hermes")
        _, tag = hermes.get_answer_structure_constraint(schema, max_whitespace_cnt=2)
        g = xgr.Grammar.from_structural_tag(tag)
        self.assertTrue(_is_grammar_accept_string(g, '\n\n{"sum": 42}'))
        self.assertFalse(_is_grammar_accept_string(g, '\n\n\n{"sum": 42}'))
        self.assertTrue(
            _is_grammar_accept_string(
                g, '<tool_call>{"name":"tool_a", "arguments":{"x": 1}}</tool_call>'
            )
        )
        self.assertFalse(
            _is_grammar_accept_string(
                g, '<tool_call>{"name":"tool_a", "arguments":null}</tool_call>'
            )
        )

    def test_kimik3_none_tool_choice_and_skip_trimmer_with_reasoning_parser(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "answer"}],
            tools=[self.TOOL],
            tool_choice="none",
            response_format=self.RESPONSE_FORMAT,
        )
        # Without --reasoning-parser kimi_k3, keep bare json_schema (no leaked channel markers).
        chat_no_rp = self._make_chat("kimi_k3", reasoning_parser=None)
        adapted_no_rp, _ = chat_no_rp._convert_to_internal_request(req)
        self.assertIn("json_schema", adapted_no_rp.sampling_params)
        self.assertNotIn("structural_tag", adapted_no_rp.sampling_params)

        # With --reasoning-parser kimi_k3, compose Kimi-K3's answer structural tag.
        chat_rp = self._make_chat("kimi_k3", reasoning_parser="kimi_k3")
        adapted_rp, _ = chat_rp._convert_to_internal_request(req)
        self.assertIn("structural_tag", adapted_rp.sampling_params)
        self.assertNotIn("json_schema", adapted_rp.sampling_params)

        # When reasoning parser already stripped framing, skip char-by-char trimming.
        sp = FunctionCallParser(
            [Tool(**self.TOOL)],
            "kimi_k3",
            answer_or_tools=True,
            strip_answer_framing=False,
        )
        self.assertEqual(
            sp.parse_stream_segments('{"count": 1}'), [('{"count": 1}', [])]
        )
        self.assertIsNone(sp._kimi_answer_trimmer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
