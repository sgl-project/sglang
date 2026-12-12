import functools
import json
import unittest
import warnings
from unittest.mock import patch

import xgrammar as xgr

from sglang.srt.entrypoints.openai.protocol import (
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.cohere_command4_detector import CohereCommand4Detector
from sglang.srt.function_call.core_types import StreamingParseResult
from sglang.srt.function_call.deepseekv3_detector import DeepSeekV3Detector
from sglang.srt.function_call.deepseekv4_detector import DeepSeekV4Detector
from sglang.srt.function_call.deepseekv31_detector import DeepSeekV31Detector
from sglang.srt.function_call.deepseekv32_detector import DeepSeekV32Detector
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.gemma4_detector import (
    Gemma4Detector,
    _parse_gemma4_args,
    _parse_gemma4_array,
    _parse_gemma4_value,
)
from sglang.srt.function_call.gigachat3_detector import GigaChat3Detector
from sglang.srt.function_call.glm4_moe_detector import Glm4MoeDetector
from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector
from sglang.srt.function_call.gpt_oss_detector import GptOssDetector
from sglang.srt.function_call.inkling_detector import InklingDetector
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.kimik2_detector import KimiK2Detector
from sglang.srt.function_call.lfm2_detector import Lfm2Detector
from sglang.srt.function_call.ling3_detector import Ling3Detector
from sglang.srt.function_call.llama32_detector import Llama32Detector
from sglang.srt.function_call.mistral_detector import MistralDetector
from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
from sglang.srt.function_call.pythonic_detector import PythonicDetector
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.utils import get_schema_properties
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cpu_ci(est_time=70, suite="extra-test-cpu-intel")


@functools.lru_cache(maxsize=None)
def _shared_tokenizer(path: str):
    from sglang.srt.hf_transformers import get_tokenizer

    return get_tokenizer(path)


class TestInklingDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="weather",
                    description="Lookup weather",
                    parameters={"type": "object"},
                ),
            )
        ]

    def test_canonical_header_is_not_visible_content(self):
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "SF"})

    def test_streaming_header_is_buffered_until_the_tool_kind(self):
        detector = InklingDetector()
        chunks = [
            "<|message_model|>",
            "weat",
            "her",
            "<|content_invoke_tool_json|>",
            '{"name":"weather",',
            '"args":{"city":"SF"}}',
            "<|end_message|>",
        ]
        normal_text = ""
        name = None
        parameters = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            normal_text += result.normal_text
            for call in result.calls:
                name = call.name or name
                parameters += call.parameters
        self.assertEqual(normal_text, "")
        self.assertEqual(name, "weather")
        self.assertEqual(json.loads(parameters), {"city": "SF"})

    def test_header_name_is_ignored_and_payload_name_wins(self):
        """The message header is author metadata, not a name check: a header
        that differs from the payload name still yields a call named by the
        payload."""
        detector = InklingDetector()
        source = (
            "<|message_model|>other<|content_invoke_tool_json|>"
            '{"name":"weather","args":{}}<|end_message|>'
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")
        self.assertEqual(result.normal_text, "")

    def test_raw_fallback_strips_protocol_tokens(self):
        """When a payload cannot be parsed or recovered, the visible text is
        surfaced as content with the <|...|> special tokens stripped."""
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            "{not json at all<|end_message|>"
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertEqual(result.calls, [])
        self.assertNotIn("<|", result.normal_text)
        self.assertIn("{not json at all", result.normal_text)

    def test_headerless_legacy_tool_call_still_parses(self):
        """Spec tolerance: a bare <|content_invoke_tool_json|> block with no
        <|message_model|>name header (the pre-canonical form) must keep
        parsing in both modes."""
        source = '<|content_invoke_tool_json|>{"name":"weather","args":{"city":"SF"}}<|end_message|>'
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")

        streaming = InklingDetector()
        name = None
        parameters = ""
        for char in source:
            for call in streaming.parse_streaming_increment(char, self.tools).calls:
                name = call.name or name
                parameters += call.parameters
        self.assertEqual(name, "weather")
        self.assertEqual(json.loads(parameters), {"city": "SF"})

    def test_streaming_two_sequential_tool_calls_get_distinct_indices(self):
        """Coverage for multi-call responses: two back-to-back canonical tool
        calls must stream as tool_index 0 and 1 with per-call args."""
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"NY"}}<|end_message|>'
        )
        args_by_index: dict = {}
        for char in source:
            for call in detector.parse_streaming_increment(char, self.tools).calls:
                args_by_index[call.tool_index] = (
                    args_by_index.get(call.tool_index, "") + call.parameters
                )
        self.assertEqual(sorted(args_by_index), [0, 1])
        self.assertEqual(json.loads(args_by_index[0]), {"city": "SF"})
        self.assertEqual(json.loads(args_by_index[1]), {"city": "NY"})

    def test_streaming_two_complete_tool_calls_in_one_delta_both_emit(self):
        """Bug regression: parse_streaming_increment parsed one call per delta
        and re-buffered the rest, relying on the NEXT delta to drain it. Two
        complete calls arriving in a single (e.g. final) delta left the second
        stranded in the buffer with no stream-end flush, so only the first was
        emitted."""
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"NY"}}<|end_message|>'
        )
        args_by_index: dict = {}
        for call in detector.parse_streaming_increment(source, self.tools).calls:
            args_by_index[call.tool_index] = (
                args_by_index.get(call.tool_index, "") + call.parameters
            )
        self.assertEqual(sorted(args_by_index), [0, 1])
        self.assertEqual(json.loads(args_by_index[0]), {"city": "SF"})
        self.assertEqual(json.loads(args_by_index[1]), {"city": "NY"})

    def test_streaming_text_then_tool_call_in_one_delta_emits_both(self):
        """Bug regression: a delta carrying visible text followed by a complete
        tool call emitted only the text and stranded the call in the buffer
        (the drain loop stopped after the leading-text run), so a final such
        delta dropped the call. The drain must continue past leading text."""
        detector = InklingDetector()
        source = (
            "Sure, let me check.<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
        )
        result = detector.parse_streaming_increment(source, self.tools)
        self.assertIn("Sure, let me check.", result.normal_text)
        names = [c.name for c in result.calls if c.name]
        self.assertEqual(names, ["weather"])
        args = "".join(c.parameters for c in result.calls)
        self.assertEqual(json.loads(args), {"city": "SF"})

    def test_streaming_differing_headers_all_stream(self):
        """The header is author metadata, not a name gate: three calls with
        differing headers all stream, indexed 0/1/2 by payload name."""
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
            "<|message_model|>other<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"XX"}}<|end_message|>'
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"NY"}}<|end_message|>'
        )
        args_by_index: dict = {}
        for call in detector.parse_streaming_increment(source, self.tools).calls:
            args_by_index[call.tool_index] = (
                args_by_index.get(call.tool_index, "") + call.parameters
            )
        self.assertEqual(sorted(args_by_index), [0, 1, 2])
        self.assertEqual(json.loads(args_by_index[0]), {"city": "SF"})
        self.assertEqual(json.loads(args_by_index[1]), {"city": "XX"})
        self.assertEqual(json.loads(args_by_index[2]), {"city": "NY"})

    def test_streaming_malformed_call_switches_to_raw_passthrough(self):
        """A call that fails to frame switches the stream to raw passthrough:
        earlier calls stay emitted (streaming cannot un-emit), and everything
        after the failure is surfaced as content, never as further calls."""
        detector = InklingDetector()
        chunks = [
            "<|message_model|>weather<|content_invoke_tool_json|>",
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>',
            # unrecoverable -> raw passthrough from here on
            "<|message_model|>weather<|content_invoke_tool_json|>",
            "{not json at all<|end_message|>",
            # would-be call, now passthrough text
            "<|message_model|>weather<|content_invoke_tool_json|>",
            '{"name":"weather","args":{"city":"LA"}}<|end_message|>',
        ]
        calls: list = []
        normal_text = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            normal_text += result.normal_text
            calls.extend(result.calls)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "weather")
        self.assertEqual(json.loads(calls[0].parameters), {"city": "SF"})
        self.assertNotIn("<|", normal_text)
        self.assertIn("{not json at all", normal_text)
        self.assertIn("LA", normal_text)

    def test_undeclared_tool_name_is_surfaced(self):
        """A call to a tool absent from the request's tool list surfaces as a
        structured tool_call (OpenAI behavior for hallucinated tools) so agent
        harnesses can return a tool error and let the model self-correct,
        instead of the serialized invocation becoming terminal answer text."""
        detector = InklingDetector()
        source = (
            "<|message_model|>document_search<|content_invoke_tool_json|>"
            '{"name":"document_search","args":{"query":"q"}}<|end_message|>'
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "document_search")
        self.assertEqual(json.loads(result.calls[0].parameters), {"query": "q"})
        self.assertNotIn("<|", result.normal_text)

    def test_undeclared_tool_name_surfaces_in_streaming(self):
        detector = InklingDetector()
        source = (
            "<|message_model|>document_search<|content_invoke_tool_json|>"
            '{"name":"document_search","args":{"query":"q"}}<|end_message|>'
        )
        normal_text = ""
        name = None
        parameters = ""
        for char in source:
            result = detector.parse_streaming_increment(char, self.tools)
            normal_text += result.normal_text
            for call in result.calls:
                name = call.name or name
                parameters += call.parameters
        self.assertEqual(name, "document_search")
        self.assertEqual(json.loads(parameters), {"query": "q"})
        self.assertNotIn("<|", normal_text)

    def test_malformed_json_surfaces_as_raw_fallback(self):
        """Malformed JSON that also fails recovery surfaces the visible payload
        as content (special tokens stripped), not a tool call."""
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            "{not json at all<|end_message|>"
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertEqual(result.calls, [])
        self.assertNotIn("<|", result.normal_text)
        self.assertIn("{not json at all", result.normal_text)

    def test_parser_preserves_raw_fallback_text(self):
        """The parser wrapper preserves the detector's raw fallback, so the
        visible prefix plus the failed payload reach the caller as content."""
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        source = (
            "Visible prefix."
            "<|message_model|>weather<|content_invoke_tool_json|>"
            "{not json at all<|end_message|>"
        )
        normal_text, calls = FunctionCallParser(self.tools, "inkling").parse_non_stream(
            source
        )
        self.assertEqual(calls, [])
        self.assertTrue(normal_text.startswith("Visible prefix."))
        self.assertIn("{not json at all", normal_text)

    def test_parser_preserves_text_without_tool_call_marker(self):
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        source = "  Ordinary assistant text.  "
        normal_text, calls = FunctionCallParser(self.tools, "inkling").parse_non_stream(
            source
        )
        self.assertEqual(normal_text, source)
        self.assertEqual(calls, [])

    def test_one_malformed_call_fails_the_whole_batch(self):
        """All-or-nothing: a single unrecoverable call fails canonical framing
        for the whole response, so even an earlier valid call is discarded and
        the visible text is surfaced as content."""
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
            "<|message_model|>weather<|content_invoke_tool_json|>"
            "{not json at all<|end_message|>"
        )
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(result.calls, [])
        self.assertNotIn("<|", result.normal_text)
        self.assertIn('{"name":"weather","args":{"city":"SF"}}', result.normal_text)
        self.assertIn("{not json at all", result.normal_text)

    def test_clean_normal_text_strips_the_full_control_alphabet(self):
        """Fall-through text is cleaned against the whole shared control-token
        alphabet, not a hand-picked subset."""
        detector = InklingDetector()
        source = (
            "<|message_model|><|content_thinking|>leak<|end_message|>"
            "<|message_user|>x<|content_audio_input|><|audio_end|>"
        )
        result = detector.detect_and_parse(source, self.tools)
        self.assertNotIn("<|", result.normal_text)

    def test_structural_tag_uses_the_canonical_header(self):
        info = InklingDetector().structure_info()("weather")
        header = "<|message_model|>weather<|content_invoke_tool_json|>"
        self.assertEqual(info.trigger, header)
        self.assertTrue(info.begin.startswith(header + '{"name":"weather"'))

    def test_content_after_tool_call_is_preserved(self):
        """A tool call followed by a text block returns both: the call plus the
        trailing visible content, not just the prefix before the marker."""
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
            "<|message_model|><|content_text|>Here you go.<|end_message|>"
        )
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")
        self.assertEqual(result.normal_text, "Here you go.")

    def test_empty_name_is_allowed_on_the_canonical_path(self):
        source = '<|content_invoke_tool_json|>{"name":"","args":{}}<|end_message|>'
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "")

    def test_recovery_uses_only_the_last_marker(self):
        """Canonical framing fails on the garbage payload; recovery reads only
        the payload after the LAST marker."""
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>garbage"
            "<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
        )
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "SF"})

    def test_recovery_requires_a_nonempty_name(self):
        """Recovery (unlike the canonical path) rejects an empty name, falling
        through to raw text."""
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>bad"
            '<|content_invoke_tool_json|>{"name":"","args":{}}<|end_message|>'
        )
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(result.calls, [])
        self.assertNotIn("<|", result.normal_text)

    def test_nonfinite_numbers_rejected_canonically_but_recovered(self):
        """NaN/Infinity are not valid canonical JSON, so the strict pass fails;
        recovery accepts them."""
        source = (
            "<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"v":NaN}}<|end_message|>'
        )
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "weather")

    def test_streaming_name_not_emitted_before_end_message(self):
        """Atomicity: the tool name is withheld until the closing marker, so a
        call that never completes never leaks an orphan name delta."""
        detector = InklingDetector()
        pre = detector.parse_streaming_increment(
            '<|message_model|>weather<|content_invoke_tool_json|>{"name":"wea',
            self.tools,
        )
        self.assertEqual(pre.calls, [])
        post = detector.parse_streaming_increment(
            'ther","args":{"city":"SF"}}<|end_message|>', self.tools
        )
        self.assertEqual(len(post.calls), 1)
        self.assertEqual(post.calls[0].name, "weather")
        self.assertEqual(json.loads(post.calls[0].parameters), {"city": "SF"})

    def test_raw_text_tool_invocation_surfaces_as_a_call(self):
        """A headerless <|content_invoke_tool_text|> block reaches the tool loop
        as a call carrying the raw body, instead of being dropped."""
        source = "<|content_invoke_tool_text|>search the web<|end_message|>"
        result = InklingDetector().detect_and_parse(source, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters), {"text": "search the web"}
        )


class TestPythonicDetector(unittest.TestCase):
    def setUp(self):
        # Create sample tools for testing
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "Location to get weather for",
                            },
                            "unit": {
                                "type": "string",
                                "description": "Temperature unit",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Search for information",
                    parameters={
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
        ]
        self.detector = PythonicDetector()

    def test_has_tool_call_detects_marker(self):
        # Guards the pythonic ``[func(kw=v)]`` regex predicate, which
        # detect_and_parse does not exercise in isolation.
        self.assertTrue(self.detector.has_tool_call('[get_weather(location="Tokyo")]'))
        self.assertFalse(self.detector.has_tool_call("plain text only"))

    def test_invalid_escape_sequence_still_parses(self):
        """An invalid Python escape (e.g. "\\d+") must not drop the tool call.

        CPython keeps the backslash and only warns; if the warning were
        promoted to an error the whole call would fall out as normal text."""
        text = '[search(query="\\d+")]'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "\\d+")
        self.assertEqual(result.normal_text, "")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_parse_streaming_no_brackets(self):
        """Test parsing text with no brackets (no tool calls)."""
        text = "This is just normal text without any tool calls."
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.calls, [])
        self.assertEqual(self.detector._buffer, "")  # Buffer should be cleared

    def test_parse_streaming_complete_tool_call(self):
        """Test parsing a complete tool call."""
        text = "Here's a tool call: [get_weather(location='New York', unit='celsius')]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "Here's a tool call: ")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            self.detector._buffer, ""
        )  # Buffer should be cleared after processing

        # Check the parameters
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "New York")
        self.assertEqual(params["unit"], "celsius")

    def test_parse_streaming_partial_tool_call(self):
        """Test parsing a partial tool call that spans multiple chunks."""
        # First chunk with opening bracket but no closing bracket
        text1 = "Let me check the weather: [get_weather(location="
        result1 = self.detector.parse_streaming_increment(text1, self.tools)

        self.assertEqual(result1.normal_text, "Let me check the weather: ")
        self.assertEqual(result1.calls, [])
        self.assertEqual(
            self.detector._buffer, "[get_weather(location="
        )  # Partial tool call remains in buffer

        # Second chunk completing the tool call
        text2 = "'Paris')]"
        result2 = self.detector.parse_streaming_increment(text2, self.tools)

        self.assertEqual(result2.normal_text, "")
        self.assertEqual(len(result2.calls), 1)
        self.assertEqual(result2.calls[0].name, "get_weather")

        # Check the parameters
        params = json.loads(result2.calls[0].parameters)
        self.assertEqual(params["location"], "Paris")
        self.assertEqual(
            self.detector._buffer, ""
        )  # Buffer should be cleared after processing

    def test_parse_streaming_bracket_without_text_before(self):
        """Test parsing a tool call that starts at the beginning of the text."""
        text = "[search(query='python programming')]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")

        # Check the parameters
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "python programming")

    def test_parse_streaming_text_after_tool_call(self):
        """Test parsing text that appears after a tool call."""
        # First chunk with complete tool call and some text after
        text = "[get_weather(location='Tokyo')] Here's the forecast:"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            self.detector._buffer, " Here's the forecast:"
        )  # Text after tool call remains in buffer

        # Process the remaining text in buffer
        result2 = self.detector.parse_streaming_increment("", self.tools)
        self.assertEqual(result2.normal_text, " Here's the forecast:")
        self.assertEqual(result2.calls, [])
        self.assertEqual(self.detector._buffer, "")  # Buffer should be cleared

    def test_parse_streaming_multiple_tool_calls(self):
        """Test parsing multiple tool calls in sequence."""
        text = "[get_weather(location='Berlin')] and [search(query='restaurants')]"

        # First tool call
        result1 = self.detector.parse_streaming_increment(text, self.tools)
        self.assertEqual(len(result1.calls), 1)
        self.assertEqual(result1.calls[0].name, "get_weather")
        self.assertEqual(self.detector._buffer, " and [search(query='restaurants')]")

        # Second tool call
        result2 = self.detector.parse_streaming_increment("", self.tools)
        self.assertEqual(result2.normal_text, " and ")
        self.assertEqual(len(result2.calls), 1)
        self.assertEqual(result2.calls[0].name, "search")
        self.assertEqual(self.detector._buffer, "")

    def test_parse_streaming_opening_bracket_only(self):
        """Test parsing text with only an opening bracket but no closing bracket."""
        text = "Let's try this: ["
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "Let's try this: ")
        self.assertEqual(result.calls, [])
        self.assertEqual(
            self.detector._buffer, "["
        )  # Opening bracket remains in buffer

    def test_parse_streaming_nested_brackets(self):
        """Test parsing tool calls with nested brackets in arguments."""
        # Test with list argument containing nested brackets
        text = "[get_weather(location='New York', unit='celsius', data=[1, 2, 3])]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(self.detector._buffer, "")

        # Check the parameters
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "New York")
        self.assertEqual(params["unit"], "celsius")
        self.assertEqual(params["data"], [1, 2, 3])

    def test_parse_streaming_nested_brackets_dict(self):
        """Test parsing tool calls with nested dictionaries and lists."""
        # Test with nested dict and list arguments
        text = "[search(query='test', config={'options': [1, 2], 'nested': {'key': 'value'}})]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")
        self.assertEqual(self.detector._buffer, "")

        # Check the parameters
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "test")
        self.assertEqual(params["config"]["options"], [1, 2])
        self.assertEqual(params["config"]["nested"]["key"], "value")

    def test_parse_streaming_multiple_tools_with_nested_brackets(self):
        """Test parsing multiple tool calls with nested brackets."""
        text = "[get_weather(location='Paris', data=[10, 20]), search(query='test', filters=['a', 'b'])]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(self.detector._buffer, "")

        # Check first tool call
        params1 = json.loads(result.calls[0].parameters)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(params1["location"], "Paris")
        self.assertEqual(params1["data"], [10, 20])

        # Check second tool call
        params2 = json.loads(result.calls[1].parameters)
        self.assertEqual(result.calls[1].name, "search")
        self.assertEqual(params2["query"], "test")
        self.assertEqual(params2["filters"], ["a", "b"])

    def test_parse_streaming_partial_nested_brackets(self):
        """Test parsing partial tool calls with nested brackets across chunks."""
        # First chunk with nested brackets but incomplete
        text1 = "Here's a call: [get_weather(location='Tokyo', data=[1, 2"
        result1 = self.detector.parse_streaming_increment(text1, self.tools)

        self.assertEqual(result1.normal_text, "Here's a call: ")
        self.assertEqual(result1.calls, [])
        self.assertEqual(
            self.detector._buffer, "[get_weather(location='Tokyo', data=[1, 2"
        )

        # Second chunk completing the nested brackets
        text2 = ", 3])]"
        result2 = self.detector.parse_streaming_increment(text2, self.tools)

        self.assertEqual(result2.normal_text, "")
        self.assertEqual(len(result2.calls), 1)
        self.assertEqual(result2.calls[0].name, "get_weather")
        self.assertEqual(self.detector._buffer, "")

        # Check the parameters
        params = json.loads(result2.calls[0].parameters)
        self.assertEqual(params["location"], "Tokyo")
        self.assertEqual(params["data"], [1, 2, 3])

    def test_parse_streaming_with_python_start_and_end_token(self):
        """Test parsing a message that starts with <|python_start|> and <|python_end|> across chunks."""
        chunks = [
            "Here's a call: ",
            "<|python_",
            "start|>[get_weather(location=",
            "'Tokyo', data=[1, 2",
            ", 3])]<|python_end|>",
        ]

        normal_text = ""
        call_name = ""
        parameters = ""
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.normal_text:
                normal_text += result.normal_text
            if result.calls:
                call_name += result.calls[0].name
                parameters += result.calls[0].parameters

        self.assertEqual(normal_text, "Here's a call: ")
        self.assertEqual(call_name, "get_weather")
        self.assertEqual(self.detector._buffer, "")
        self.assertEqual(
            result.normal_text, "", "Final result should have no normal text"
        )

        # Check the parameters
        params = json.loads(parameters)
        self.assertEqual(params["location"], "Tokyo")
        self.assertEqual(params["data"], [1, 2, 3])

        chunks = [
            "Here's a call: <|python_start|>[get_weather(location='Tokyo', data=[1, 2, 3])]<|python_end|>"
        ]

        normal_text = ""
        call_name = ""
        parameters = ""
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.normal_text:
                normal_text += result.normal_text
            if result.calls:
                call_name += result.calls[0].name
                parameters += result.calls[0].parameters

        self.assertEqual(normal_text, "Here's a call: ")
        self.assertEqual(call_name, "get_weather")
        self.assertEqual(self.detector._buffer, "")

        # Check the parameters
        params = json.loads(parameters)
        self.assertEqual(params["location"], "Tokyo")
        self.assertEqual(params["data"], [1, 2, 3])

    def test_detect_and_parse_with_python_start_and_end_token(self):
        """Test parsing a message that starts with <|python_start|> and contains a valid tool call."""
        text = "User wants to get the weather in Mars. <|python_start|>[get_weather(location='Mars', unit='celsius')]<|python_end|> In this way we will get the weather in Mars."
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(
            result.normal_text,
            "User wants to get the weather in Mars.  In this way we will get the weather in Mars.",
        )
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(self.detector._buffer, "")

        # Check the parameters
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "Mars")
        self.assertEqual(params["unit"], "celsius")

    def test_non_finite_argument_never_emits_invalid_json(self):
        """A 1e999 literal overflows to inf and json.dumps rendered it as
        Infinity — parameters no JSON parser accepts, delivered as a
        successful call. The call is skipped instead."""
        text = "[get_weather(location='Tokyo', unit=1e999)]"
        result = self.detector.detect_and_parse(text, self.tools)

        for call in result.calls:
            json.loads(call.parameters)
        self.assertEqual(result.calls, [])

    def test_unconvertible_argument_skips_only_that_call(self):
        """A bytes argument is an ast.Constant, so it passed value
        extraction and only failed later inside json.dumps, escaping to the
        block-level handler and dropping every parseable sibling call."""
        text = "[get_weather(location='Tokyo'), search(query=b'raw')]"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual([c.name for c in result.calls], ["get_weather"])
        self.assertEqual(json.loads(result.calls[0].parameters), {"location": "Tokyo"})


class TestMistralDetector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for Mistral format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="make_next_step_decision",
                    description="Test function for decision making",
                    parameters={
                        "type": "object",
                        "properties": {
                            "decision": {
                                "type": "string",
                                "description": "The next step to take",
                            },
                            "content": {
                                "type": "string",
                                "description": "The content of the next step",
                            },
                        },
                        "required": ["decision", "content"],
                    },
                ),
            ),
        ]
        self.detector = MistralDetector()

    def test_detect_and_parse_with_nested_brackets_in_content(self):
        """Test parsing Mistral format with nested brackets in JSON content.

        This test case specifically addresses the issue where the regex pattern
        was incorrectly truncating JSON when it contained nested brackets like [City Name].
        """
        # This is the exact problematic text from the original test failure
        test_text = '[TOOL_CALLS] [{"name":"make_next_step_decision", "arguments":{"decision":"","content":"```\\nTOOL: Access a weather API or service\\nOBSERVATION: Retrieve the current weather data for the top 5 populated cities in the US\\nANSWER: The weather in the top 5 populated cities in the US is as follows: [City Name] - [Weather Conditions] - [Temperature]\\n```"}}]'

        result = self.detector.detect_and_parse(test_text, self.tools)

        # Verify that the parsing was successful
        self.assertEqual(len(result.calls), 1, "Should detect exactly one tool call")

        call = result.calls[0]
        self.assertEqual(
            call.name,
            "make_next_step_decision",
            "Should detect the correct function name",
        )

        # Verify that the parameters are valid JSON and contain the expected content
        params = json.loads(call.parameters)
        self.assertEqual(
            params["decision"], "", "Decision parameter should be empty string"
        )

        # The content should contain the full text including the nested brackets [City Name]
        expected_content = "```\nTOOL: Access a weather API or service\nOBSERVATION: Retrieve the current weather data for the top 5 populated cities in the US\nANSWER: The weather in the top 5 populated cities in the US is as follows: [City Name] - [Weather Conditions] - [Temperature]\n```"
        self.assertEqual(
            params["content"],
            expected_content,
            "Content should include nested brackets without truncation",
        )

        # Verify that normal text is empty (since the entire input is a tool call)
        self.assertEqual(
            result.normal_text, "", "Normal text should be empty for pure tool call"
        )

    def test_detect_and_parse_no_tool_calls(self):
        """Test parsing text without any tool calls."""
        test_text = "This is just normal text without any tool calls."

        result = self.detector.detect_and_parse(test_text, self.tools)

        self.assertEqual(len(result.calls), 0, "Should detect no tool calls")
        self.assertEqual(
            result.normal_text,
            test_text,
            "Should return the original text as normal text",
        )

    def test_detect_and_parse_with_text_before_tool_call(self):
        """Test parsing text that has content before the tool call."""
        test_text = 'Here is some text before the tool call: [TOOL_CALLS] [{"name":"make_next_step_decision", "arguments":{"decision":"ANSWER", "content":"The answer is 42"}}]'

        result = self.detector.detect_and_parse(test_text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, "Here is some text before the tool call:")

        call = result.calls[0]
        self.assertEqual(call.name, "make_next_step_decision")

        params = json.loads(call.parameters)
        self.assertEqual(params["decision"], "ANSWER")
        self.assertEqual(params["content"], "The answer is 42")

    def test_detect_and_parse_compact_args_format(self):
        """Test parsing compact format: [TOOL_CALLS]name[ARGS]{...}."""
        test_text = '[TOOL_CALLS]make_next_step_decision[ARGS]{"decision":"TOOL", "content":"Use weather API"}'

        result = self.detector.detect_and_parse(test_text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "make_next_step_decision")
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["decision"], "TOOL")
        self.assertEqual(params["content"], "Use weather API")

    def test_streaming_compact_args_format_emits_tool_calls(self):
        """Test streaming chunks for compact format produce tool_calls items."""
        chunks = [
            "[TOOL_CALLS]make_next_step_decision[ARGS]",
            '{"decision":"TOOL", ',
            '"content":"Use weather API"}',
        ]

        emitted = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                emitted.extend(result.calls)

        # Expect two items: name chunk + full args chunk
        self.assertEqual(len(emitted), 2)
        self.assertEqual(emitted[0].name, "make_next_step_decision")
        self.assertEqual(emitted[0].parameters, "")
        self.assertIsNone(emitted[1].name)
        params = json.loads(emitted[1].parameters)
        self.assertEqual(params["decision"], "TOOL")
        self.assertEqual(params["content"], "Use weather API")


class TestBaseFormatDetector(unittest.TestCase):
    """Test buffer management and sequential tool index assignment in BaseFormatDetector."""

    def setUp(self):
        """Set up test detector and tools."""

        # Create a concrete implementation of BaseFormatDetector for testing
        class TestFormatDetector(BaseFormatDetector):
            def __init__(self):
                super().__init__()
                self.bot_token = "<tool_call>"
                self.eot_token = "</tool_call>"

            def detect_and_parse(self, text, tools):
                # Not used in streaming tests
                pass

            def has_tool_call(self, text):
                return "<tool_call>" in text

            def structure_info(self):
                # Not used in streaming tests
                pass

        self.detector = TestFormatDetector()
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]

    def test_sequential_tool_index_assignment(self):
        """Test that multiple tool calls get sequential tool_index values (0, 1, 2, ...)."""
        # Simulate streaming chunks for two consecutive tool calls
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Paris"}}',
            ", ",
            '{"name": "get_tourist_attractions", ',
            '"arguments": {"city": "London"}}',
            "</tool_call>",
        ]

        tool_indices_seen = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            if result.calls:
                for call in result.calls:
                    if call.tool_index is not None:
                        tool_indices_seen.append(call.tool_index)

        # Verify we got sequential tool indices
        unique_indices = sorted(set(tool_indices_seen))
        self.assertEqual(
            unique_indices,
            [0, 1],
            f"Expected sequential tool indices [0, 1], got {unique_indices}",
        )

    def test_buffer_content_preservation(self):
        """Test that buffer correctly preserves unprocessed content when tool completes."""
        # Test simpler scenario: tool completion followed by new tool start
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Paris"}}',
            ", ",
            '{"name": "get_tourist_attractions", ',
            '"arguments": {"city": "London"}} </tool_call>',
        ]

        tool_calls_seen = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if (
                        call.name
                    ):  # Only count calls with names (not just parameter updates)
                        tool_calls_seen.append(call.name)

        # Should see both tool names
        self.assertIn("get_weather", tool_calls_seen, "Should process first tool")
        self.assertIn(
            "get_tourist_attractions", tool_calls_seen, "Should process second tool"
        )

    def test_current_tool_id_increment_on_completion(self):
        """Test that current_tool_id increments when a tool completes."""
        # Initial state
        self.assertEqual(
            self.detector.current_tool_id, -1, "Should start with current_tool_id=-1"
        )

        # Process first tool completely
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
        ]

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

        self.assertEqual(
            self.detector.current_tool_id, 0, "current_tool_id should be 0"
        )
        self.assertEqual(
            result.calls[0].name, "get_weather", "The first tool should be get_weather"
        )
        self.assertEqual(
            result.calls[0].tool_index, 0, "The first tool index should be 0"
        )

        # Complete second tool name - this should show that current_tool_id is now 1
        result = self.detector.parse_streaming_increment(
            '"arguments": {"city": "Paris"}}, {"name": "get_', self.tools
        )
        self.assertEqual(result.calls[0].parameters, '{"city": "Paris"}')

        self.assertEqual(
            self.detector.current_tool_id,
            1,
            "current_tool_id should be 1 after first tool completes and second tool starts",
        )

        result = self.detector.parse_streaming_increment(
            'tourist_attractions", ', self.tools
        )

        # Second tool should have tool_index=1
        tourist_calls = [
            call for call in result.calls if call.name == "get_tourist_attractions"
        ]
        self.assertEqual(
            tourist_calls[0].tool_index, 1, "Second tool should have tool_index=1"
        )

    def test_buffer_reset_on_invalid_tool(self):
        """Test that buffer and state are reset when an invalid tool name is encountered."""
        # Start fresh with an invalid tool name from the beginning
        result = self.detector.parse_streaming_increment(
            '<tool_call>{"name": "invalid_tool", ', self.tools
        )

        # Should return empty result and reset state
        self.assertEqual(result.calls, [], "Should return no calls for invalid tool")
        self.assertEqual(
            self.detector.current_tool_id,
            -1,
            "current_tool_id should remain -1 for invalid tool",
        )
        self.assertEqual(
            self.detector._buffer, "", "Buffer should be cleared for invalid tool"
        )

    def test_chinese_characters_not_double_escaped(self):
        """Test that Chinese characters in tool call parameters are not double-escaped."""
        # Test with Chinese city name "杭州" (Hangzhou)
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "杭州"}}',
            "</tool_call>",
        ]

        accumulated_parameters = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.parameters:
                        tool_idx = call.tool_index if call.tool_index is not None else 0
                        if tool_idx not in accumulated_parameters:
                            accumulated_parameters[tool_idx] = ""
                        accumulated_parameters[tool_idx] += call.parameters

        # Verify that Chinese characters are preserved (not escaped as \uXXXX)
        self.assertGreater(
            len(accumulated_parameters), 0, "Should have parsed parameters"
        )
        final_params_str = accumulated_parameters[0]

        # The parameters string should contain the actual Chinese characters, not escaped Unicode
        self.assertIn(
            "杭州", final_params_str, "Should contain actual Chinese characters"
        )
        self.assertNotIn(
            "\\u676d", final_params_str, "Should not contain escaped Unicode sequences"
        )
        self.assertNotIn(
            "\\u5dde", final_params_str, "Should not contain escaped Unicode sequences"
        )

        # Verify the JSON can be parsed and contains the correct value
        params = json.loads(final_params_str)
        self.assertEqual(
            params["city"], "杭州", "Should correctly parse Chinese city name"
        )

    def test_chinese_characters_incremental_streaming(self):
        """Test that Chinese characters work correctly with incremental streaming."""
        # Test incremental streaming with Chinese characters
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "',
            "杭州",
            '"}}',
            "</tool_call>",
        ]

        accumulated_parameters = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.parameters:
                        tool_idx = call.tool_index if call.tool_index is not None else 0
                        if tool_idx not in accumulated_parameters:
                            accumulated_parameters[tool_idx] = ""
                        accumulated_parameters[tool_idx] += call.parameters

        # Verify Chinese characters are preserved throughout streaming
        self.assertGreater(
            len(accumulated_parameters), 0, "Should have parsed parameters"
        )
        final_params_str = accumulated_parameters[0]

        # Should contain actual Chinese characters, not escaped
        self.assertIn(
            "杭州", final_params_str, "Should contain actual Chinese characters"
        )

        # Parse and verify
        params = json.loads(final_params_str)
        self.assertEqual(
            params["city"], "杭州", "Should correctly parse Chinese city name"
        )

    def test_chunk_stops_when_a_step_resends_its_buffer(self):
        # Several detectors' error paths send their whole buffer as text and
        # keep it, so stepping again would send it again.
        def resend(new_text, tools):
            self.detector._buffer += new_text
            return StreamingParseResult(normal_text=self.detector._buffer)

        with patch.object(self.detector, "parse_streaming_increment", resend):
            results = self.detector.parse_streaming_segments("<tool_call>{", self.tools)
            # The stream's last delta may be empty.
            results += self.detector.parse_streaming_segments("", self.tools)
        self.assertEqual([r.normal_text for r in results], ["<tool_call>{", ""])


class TestLlama32Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for Mistral format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = Llama32Detector()

    def test_single_json(self):
        text = '{"name": "get_weather", "parameters": {"city": "Paris"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert result.normal_text == ""

    def test_multiple_json_with_separator(self):
        text = (
            '<|python_tag|>{"name": "get_weather", "parameters": {"city": "Paris"}};'
            '{"name": "get_tourist_attractions", "parameters": {"city": "Paris"}}'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[1].name, "get_tourist_attractions")
        self.assertEqual(result.normal_text, "")

    def test_multiple_json_with_separator_customized(self):
        text = (
            '<|python_tag|>{"name": "get_weather", "parameters": {}}'
            '<|python_tag|>{"name": "get_tourist_attractions", "parameters": {}}'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[1].name, "get_tourist_attractions")
        self.assertEqual(result.normal_text, "")

    def test_json_with_trailing_text(self):
        text = '{"name": "get_weather", "parameters": {}} Some follow-up text'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertIn("follow-up", result.normal_text)

    def test_invalid_then_valid_json(self):
        text = (
            '{"name": "get_weather", "parameters": {'  # malformed
            '{"name": "get_weather", "parameters": {}}'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

    def test_plain_text_only(self):
        text = "This is just plain explanation text."
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.calls, [])
        self.assertEqual(result.normal_text, text)

    def test_with_python_tag_prefix(self):
        text = 'Some intro. <|python_tag|>{"name": "get_weather", "parameters": {}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertTrue(result.normal_text.strip().startswith("Some intro."))


class TestKimiK2Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = KimiK2Detector()

    def test_multiple_tool_calls(self):
        """Test parsing multiple tool calls in a complete text."""
        text = '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_call_begin|>functions.get_tourist_attractions:1<|tool_call_argument_begin|>{"city": "London"}<|tool_call_end|><|tool_calls_section_end|>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[0].parameters, '{"city": "Paris"}')
        self.assertEqual(result.calls[1].name, "get_tourist_attractions")
        self.assertEqual(result.calls[1].parameters, '{"city": "London"}')
        self.assertEqual(result.normal_text, "")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}<|tool_call_end|>",
            "<|tool_call_begin|>functions.get_tourist_attractions:1<|tool_call_argument_begin|>{",
            '"city": "London"',
            "}<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"}')
        self.assertEqual(tool_calls[1]["name"], "get_tourist_attractions")
        self.assertEqual(tool_calls[1]["parameters"], '{"city": "London"}')

    def test_tool_call_completion(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}",
            "<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        ]

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

        # After processing all chunks, the buffer should be empty and current_tool_id should be reset
        self.assertEqual(self.detector._buffer, "")
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_tool_name_streaming(self):
        """Test that tool names are streamed correctly with the right index."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}",
            "<|tool_call_end|>",
            "<|tool_call_begin|>functions.get_tourist_attractions:1<|tool_call_argument_begin|>{",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"}')
        self.assertEqual(tool_calls[1]["name"], "get_tourist_attractions")

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = 'invalid_tool:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_calls_section_end|>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, text)

    def test_partial_tool_call(self):
        """Test that partial tool calls are handled correctly in streaming mode."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"')


class TestDeepSeekV3Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV3 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV3Detector()

    def test_parse_streaming_multiple_tool_calls_with_multi_token_chunk(self):
        """Test parsing multiple tool calls when streaming chunks contains multi-tokens (e.g. DeepSeekV3 enable MTP)"""
        # Simulate streaming chunks with multi-tokens for two consecutive tool calls
        chunks = [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>function",
            "<｜tool▁sep｜>get",
            "_weather\n",
            "```json\n",
            '{"city":',
            '"Shanghai',
            '"}\n```<｜tool▁call▁end｜>',
            "\n<｜tool▁call▁begin｜>",
            "function<｜tool▁sep｜>",
            "get_tour",
            "ist_att",
            'ractions\n```json\n{"',
            'city": "',
            'Beijing"}\n',
            "```<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
        ]

        tool_calls_seen = []
        tool_calls_parameters = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.name:
                        tool_calls_seen.append(call.name)
                    if call.parameters:
                        tool_calls_parameters.append(call.parameters)

        # Should see both tool names
        self.assertIn("get_weather", tool_calls_seen, "Should process first tool")
        self.assertIn(
            "get_tourist_attractions", tool_calls_seen, "Should process second tool"
        )

        # Verify that the parameters are valid JSON and contain the expected content
        params1 = json.loads(tool_calls_parameters[0])
        params2 = json.loads(tool_calls_parameters[1])
        self.assertEqual(params1["city"], "Shanghai")
        self.assertEqual(params2["city"], "Beijing")

    def _assert_two_buffered_calls_stream_in_order(self, detector, text):
        # Each step emits one name or one argument diff; step until one emits nothing.
        calls = list(detector.parse_streaming_increment(text, self.tools).calls)
        for _ in range(4):
            step = detector.parse_streaming_increment("", self.tools).calls
            if not step:
                break
            calls += step
        names = [c.name for c in calls if c.name]
        args = [json.loads(c.parameters) for c in calls if c.parameters]
        indices = [c.tool_index for c in calls]

        self.assertEqual(names, ["get_weather", "get_tourist_attractions"])
        self.assertEqual(args, [{"city": "Paris"}, {"city": "Tokyo"}])
        self.assertEqual(indices, [0, 0, 1, 1])

    def test_parse_streaming_two_complete_calls_in_one_increment(self):
        """Two complete calls in one increment stream in order, the first one included."""
        self._assert_two_buffered_calls_stream_in_order(
            self.detector,
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            '```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>'
            "\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_tourist_attractions\n"
            '```json\n{"city": "Tokyo"}\n```<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>",
        )

    def test_v31_parse_streaming_two_complete_calls_in_one_increment(self):
        """The same for the V3.1 format, whose call has no type or code fence."""
        self._assert_two_buffered_calls_stream_in_order(
            DeepSeekV31Detector(),
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}'
            "<｜tool▁call▁end｜>"
            "<｜tool▁call▁begin｜>get_tourist_attractions<｜tool▁sep｜>"
            '{"city": "Tokyo"}<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>",
        )


class TestDeepSeekV32Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV32 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Searches for information related to query and displays topn results.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query string",
                            },
                            "topn": {
                                "type": "integer",
                                "description": "Number of top results to display",
                                "default": 10,
                            },
                            "source": {
                                "type": "string",
                                "description": "Source to search within",
                                "enum": ["web", "news"],
                                "default": "web",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_favorite_tourist_spot",
                    description="Return the favorite tourist spot for a given city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV32Detector()
        self.tokenizer = _shared_tokenizer("deepseek-ai/DeepSeek-V3.2")
        self.interval = 1

    def test_detect_and_parse_xml_format(self):
        """Test parsing standard XML format (DSML)"""
        text = """I'll help you with information about San Francisco and get its favorite tourist spot for you.\n\n
        <｜DSML｜function_calls>\n
            <｜DSML｜invoke name="get_favorite_tourist_spot">\n
                <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>\n
            </｜DSML｜invoke>\n
            <｜DSML｜invoke name="search">
                <｜DSML｜parameter name="query" string="true">WebNav benchmark</｜DSML｜parameter>
                <｜DSML｜parameter name="topn" string="false">10</｜DSML｜parameter>
                <｜DSML｜parameter name="source" string="true">web</｜DSML｜parameter>
            </｜DSML｜invoke>
        </｜DSML｜function_calls>
        """
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertIn("I'll help you with information", result.normal_text)
        self.assertEqual(len(result.calls), 2)

        # Check first call
        call1 = result.calls[0]
        self.assertEqual(call1.name, "get_favorite_tourist_spot")
        params1 = json.loads(call1.parameters)
        self.assertEqual(params1["city"], "San Francisco")

        # Check second call
        call2 = result.calls[1]
        self.assertEqual(call2.name, "search")
        params2 = json.loads(call2.parameters)
        self.assertEqual(params2["query"], "WebNav benchmark")
        self.assertEqual(params2["topn"], 10)
        self.assertEqual(params2["source"], "web")

    def test_detect_and_parse_json_format(self):
        """Test parsing JSON format inside invoke tags"""
        text = """I'll help you with information about San Francisco and get its favorite tourist spot for you.

        <｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
            {
                "city": "San Francisco"
            }
        </｜DSML｜invoke>
            <｜DSML｜invoke name="search">
            {
                "query": "WebNav benchmark",
                "topn": 10,
                "source": "web"
            }
        </｜DSML｜invoke>
        </｜DSML｜function_calls>
        """
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertIn("I'll help you with information", result.normal_text)
        self.assertEqual(len(result.calls), 2)

        # Check first call
        call1 = result.calls[0]
        self.assertEqual(call1.name, "get_favorite_tourist_spot")
        params1 = json.loads(call1.parameters)
        self.assertEqual(params1["city"], "San Francisco")

        # Check second call
        call2 = result.calls[1]
        self.assertEqual(call2.name, "search")
        params2 = json.loads(call2.parameters)
        self.assertEqual(params2["query"], "WebNav benchmark")
        self.assertEqual(params2["topn"], 10)
        self.assertEqual(params2["source"], "web")

    def test_streaming_xml_format(self):
        """Test streaming parsing of XML format"""
        text = """<｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
                <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>
                <｜DSML｜parameter name="another_city" string="true">London</｜DSML｜parameter>
                <｜DSML｜parameter name="topn" string="false">10</｜DSML｜parameter>
                <｜DSML｜parameter name="obj" string="false">{"name": "John", "age": 30}</｜DSML｜parameter>
            </｜DSML｜invoke>
        </｜DSML｜function_calls>"""

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i : i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        num_tool_call_chunks = 0
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                num_tool_call_chunks += 1
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(num_tool_call_chunks, 1)

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_favorite_tourist_spot")
        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["city"], "San Francisco")
        self.assertEqual(params["another_city"], "London")
        self.assertEqual(params["topn"], 10)
        self.assertEqual(params["obj"]["name"], "John")
        self.assertEqual(params["obj"]["age"], 30)

    def test_streaming_json_format(self):
        """Test streaming parsing of JSON format"""
        text = """<｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
            {
                "city": "San Francisco",
                "another_city": "London",
                "topn": 10,
                "obj": {
                    "name": "John",
                    "age": 30
                }
            }
            </｜DSML｜invoke>
        </｜DSML｜function_calls>"""

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i : i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        num_tool_call_chunks = 0
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                num_tool_call_chunks += 1
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(num_tool_call_chunks, 1)
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_favorite_tourist_spot")

        # Clean up parameters string if needed (trim whitespace)
        params_str = tool_calls_by_index[0]["parameters"].strip()
        params = json.loads(params_str)
        self.assertEqual(params["city"], "San Francisco")

    def test_detect_and_parse_no_parameters(self):
        """Test parsing function calls with no parameters (non-streaming)"""
        # Add a no-parameter tool
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        text = """Let me get the current date for you.

<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">
</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        result = self.detector.detect_and_parse(text, tools_with_no_param)

        self.assertIn("Let me get the current date", result.normal_text)
        self.assertEqual(len(result.calls), 1)

        call = result.calls[0]
        self.assertEqual(call.name, "get_date")
        params = json.loads(call.parameters)
        self.assertEqual(params, {})

    def test_streaming_no_parameters(self):
        """Test streaming parsing of function calls with no parameters.

        This test verifies the fix for the bug where functions with no parameters
        were being silently skipped in streaming mode.
        """
        # Add a no-parameter tool
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        text = """<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">
</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        # Reset detector state
        self.detector = DeepSeekV32Detector()

        # Simulate streaming by splitting into small chunks
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i : i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, tools_with_no_param)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        # Verify that the no-parameter function was correctly parsed
        self.assertEqual(
            len(tool_calls_by_index), 1, "Should have exactly one tool call"
        )
        self.assertEqual(tool_calls_by_index[0]["name"], "get_date")

        # Parameters should be empty JSON object
        params_str = tool_calls_by_index[0]["parameters"].strip()
        params = json.loads(params_str)
        self.assertEqual(params, {})

    def test_streaming_no_parameters_with_whitespace(self):
        """Test streaming parsing when invoke content has only whitespace (newlines)."""
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        # This format has newlines inside the invoke tag (common model output)
        text = """<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">

</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        # Reset detector state
        self.detector = DeepSeekV32Detector()

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i : i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, tools_with_no_param)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        # Should still parse correctly even with whitespace-only content
        self.assertEqual(
            len(tool_calls_by_index), 1, "Should have exactly one tool call"
        )
        self.assertEqual(tool_calls_by_index[0]["name"], "get_date")
        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params, {})

    def test_get_model_structural_tag(self):
        import xgrammar as xgr

        self.assertEqual(self.detector.get_structural_tag_name(), "deepseek_v3_2")

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)
        serialized = structural_tag.model_dump_json()
        self.assertIn("</｜DSML｜invoke>\\n", serialized)
        self.assertNotIn("</｜DSML｜invoke>\\n\\n", serialized)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="search")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

    def test_self_closing_zero_arg_invoke(self):
        """V32 inherits the same regex; verify self-closing parses to empty
        params here too (V32 model rarely emits this shape, but the parser
        must agree with V4 since V4 inherits from V32)."""
        submit_tool = Tool(
            type="function",
            function=Function(
                name="submit",
                parameters={"type": "object", "properties": {}},
            ),
        )
        text = (
            '<｜DSML｜function_calls>\n<｜DSML｜invoke name="submit"/>\n'
            "</｜DSML｜function_calls>"
        )
        result = self.detector.detect_and_parse(text, [submit_tool])
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "submit")
        self.assertEqual(json.loads(result.calls[0].parameters), {})


class TestDeepSeekV4Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV4 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Searches for information related to query and displays topn results.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query string",
                            },
                            "topn": {
                                "type": "integer",
                                "description": "Number of top results to display",
                                "default": 10,
                            },
                            "source": {
                                "type": "string",
                                "description": "Source to search within",
                                "enum": ["web", "news"],
                                "default": "web",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_favorite_tourist_spot",
                    description="Return the favorite tourist spot for a given city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV4Detector()

    def test_get_model_structural_tag(self):
        import xgrammar as xgr

        self.assertEqual(self.detector.get_structural_tag_name(), "deepseek_v4")

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)
        serialized = structural_tag.model_dump_json()
        self.assertIn("</｜DSML｜invoke>\\n", serialized)
        self.assertNotIn("</｜DSML｜invoke>\\n\\n", serialized)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="search")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)


class TestQwen3CoderDetector(unittest.TestCase):
    """Test suite for Qwen3CoderDetector."""

    def setUp(self):
        """Initialize test fixtures before each test method."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_current_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                            "days": {"type": "integer"},
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="sql_interpreter",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "dry_run": {"type": "boolean"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="TodoWrite",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "content": {"type": "string"},
                                        "status": {"type": "string"},
                                    },
                                    "required": ["content", "status"],
                                },
                            },
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_current_time",
                    parameters={
                        "type": "object",
                        "properties": {
                            "cities": {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    {"type": "null"},
                                ],
                                "default": None,
                            }
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="write_file",
                    parameters={
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "content": {"type": "string"},
                            "count": {"type": "integer"},
                            "metadata": {"type": "object"},
                        },
                    },
                ),
            ),
        ]
        self.detector = Qwen3CoderDetector()

    # ==================== Basic Functionality Tests ====================

    def test_plain_text_only(self):
        """
        Test parsing of plain text without any tool calls.

        Scenario: Input contains only plain text, no tool call markers.
        Purpose: Verify that plain text is correctly identified and no false tool calls are detected.
        """
        text = "This is plain text without any tool calls."
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(len(result.calls), 0)

    def test_single_tool_call_with_text_prefix(self):
        """
        Test parsing of tool call with preceding text.

        Scenario: Input has plain text followed by a tool call.
        Purpose: Verify correct separation of text and tool call.
        """
        text = """Let me check the weather for you.

<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertTrue(result.normal_text.startswith("Let me check"))
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_current_weather")

    def test_multiple_tool_calls(self):
        """
        Test parsing of multiple consecutive tool calls.

        Scenario: Input contains two tool calls one after another.
        Purpose: Verify that multiple tool calls are correctly identified and parsed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>
<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_current_weather")
        self.assertEqual(result.calls[1].name, "sql_interpreter")

        params1 = json.loads(result.calls[0].parameters)
        self.assertEqual(params1["location"], "New York")

        params2 = json.loads(result.calls[1].parameters)
        self.assertEqual(params2["query"], "SELECT * FROM users")
        self.assertEqual(params2["dry_run"], True)

    # ==================== Streaming Tests ====================

    def test_streaming_single_tool_call(self):
        """
        Test streaming parsing of a single tool call.

        Scenario: Tool call is fed incrementally in chunks.
        Purpose: Verify streaming parser correctly assembles tool call from chunks.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>",
            "Boston",
            "</parameter>",
            "<parameter=unit>celsius</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        all_calls = []
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        # Verify we got the tool call
        self.assertGreater(len(all_calls), 0)

        # Verify parameters were collected
        if collected_params:
            params = json.loads(collected_params)
            self.assertEqual(params["location"], "Boston")
            self.assertEqual(params["unit"], "celsius")

    def test_streaming_string_parameter_emits_before_closing_tag(self):
        detector = Qwen3CoderDetector()
        prefix = (
            "<tool_call><function=write_file>"
            "<parameter=file_path>/tmp/demo</parameter>"
            "<parameter=content>"
        )
        calls = detector.parse_streaming_increment(prefix, self.tools).calls
        calls += detector.parse_streaming_increment("x" * 1000, self.tools).calls

        fragments = "".join(call.parameters for call in calls)
        self.assertIn('"content": "', fragments)
        self.assertIn("x" * 100, fragments)
        self.assertLess(len(detector._buffer), 128)

        tail = (
            "</parameter><parameter=count>42</parameter>"
            '<parameter=metadata>{"a": [1, 2]}</parameter>'
            "</function></tool_call>"
        )
        calls += detector.parse_streaming_increment(tail, self.tools).calls
        parameters = "".join(call.parameters for call in calls)
        self.assertEqual(
            json.loads(parameters),
            {
                "file_path": "/tmp/demo",
                "content": "x" * 1000,
                "count": 42,
                "metadata": {"a": [1, 2]},
            },
        )

    def test_streaming_string_parameter_matches_non_streaming(self):
        values = [
            "",
            "null",
            "NULL",
            "nul",
            "nullish",
            "\n",
            "\n\n",
            "\n hello\n",
            "\n\nbody\n",
            '中文🙂"\\\t\r\n' * 20,
            "a < x and </param is not a delimiter",
        ]
        for value in values:
            text = (
                "<tool_call><function=write_file>"
                "<parameter=file_path>/tmp/demo</parameter>"
                f"<parameter=content>{value}</parameter>"
                "<parameter=count>42</parameter>"
                '<parameter=metadata>{"a": [1, 2]}</parameter>'
                "</function></tool_call>"
            )
            expected = json.loads(
                Qwen3CoderDetector()
                .detect_and_parse(text, self.tools)
                .calls[0]
                .parameters
            )
            for chunk_size in (1, 2, 3, 5, 17, 41, len(text)):
                with self.subTest(value=value, chunk_size=chunk_size):
                    detector = Qwen3CoderDetector()
                    fragments = []
                    for offset in range(0, len(text), chunk_size):
                        result = detector.parse_streaming_increment(
                            text[offset : offset + chunk_size], self.tools
                        )
                        fragments.extend(call.parameters for call in result.calls)
                    self.assertEqual(json.loads("".join(fragments)), expected)

    def test_streaming_composed_string_schemas_emit_before_closing_tag(self):
        """String unions must not buffer the whole value or change conversion."""
        schemas = [
            {"type": ["string", "null"]},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"oneOf": [{"type": "null"}, {"type": "string"}]},
            {"allOf": [{"type": "string"}, {"maxLength": 4096}]},
            {"enum": ["hello", "world"]},
            {"type": "str"},
            {},
        ]
        for schema in schemas:
            tools = [
                Tool(
                    type="function",
                    function=Function(
                        name="write",
                        parameters={
                            "type": "object",
                            "properties": {"content": schema},
                        },
                    ),
                )
            ]
            prefix = "<tool_call><function=write><parameter=content>"
            tail = "</parameter></function></tool_call>"
            for value in ('中文🙂"\\' * 100, "null", "NULL", "nullable", "\n\nbody\n"):
                text = prefix + value + tail
                expected = json.loads(
                    Qwen3CoderDetector()
                    .detect_and_parse(text, tools)
                    .calls[0]
                    .parameters
                )
                for chunk_size in (1, 2, 3, 5, 17, 4096):
                    with self.subTest(
                        schema=schema, value=value[:20], chunk_size=chunk_size
                    ):
                        detector = Qwen3CoderDetector()
                        parts = []
                        open_text = prefix + value
                        for offset in range(0, len(open_text), chunk_size):
                            parts.extend(
                                c.parameters
                                for c in detector.parse_streaming_increment(
                                    open_text[offset : offset + chunk_size], tools
                                ).calls
                            )
                        if len(value) > 100:
                            self.assertIn('"content": "', "".join(parts))
                            self.assertLess(len(detector._buffer), 128)
                        for offset in range(0, len(tail), chunk_size):
                            parts.extend(
                                c.parameters
                                for c in detector.parse_streaming_increment(
                                    tail[offset : offset + chunk_size], tools
                                ).calls
                            )
                        self.assertEqual(json.loads("".join(parts)), expected)

    def test_streaming_nonstring_schema_conversion_is_preserved(self):
        """Array unions and other typed values must never enter the string path."""
        cases = [
            (
                {
                    "anyOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "null"},
                    ]
                },
                '["NYC"]',
                ["NYC"],
            ),
            ({"type": ["array", "null"]}, '["NYC"]', ["NYC"]),
            ({"type": "integer"}, "42", 42),
            ({"type": "boolean"}, "true", True),
            ({"type": "object"}, '{"a": [1, 2]}', {"a": [1, 2]}),
        ]
        for schema, value, expected in cases:
            tools = [
                Tool(
                    type="function",
                    function=Function(
                        name="write",
                        parameters={
                            "type": "object",
                            "properties": {"content": schema},
                        },
                    ),
                )
            ]
            text = "<tool_call><function=write><parameter=content>" + value
            tail = "</parameter></function></tool_call>"
            for chunk_size in (1, 2, 3, 5, 17, 4096):
                with self.subTest(schema=schema, chunk_size=chunk_size):
                    detector = Qwen3CoderDetector()
                    parts = []
                    for offset in range(0, len(text), chunk_size):
                        parts.extend(
                            c.parameters
                            for c in detector.parse_streaming_increment(
                                text[offset : offset + chunk_size], tools
                            ).calls
                        )
                    self.assertEqual("".join(parts), "")
                    parts.extend(
                        c.parameters
                        for c in detector.parse_streaming_increment(tail, tools).calls
                    )
                    self.assertEqual(json.loads("".join(parts)), {"content": expected})
                    parsed = Qwen3CoderDetector().detect_and_parse(text + tail, tools)
                    self.assertEqual(
                        json.loads(parsed.calls[0].parameters), {"content": expected}
                    )

    def test_streaming_string_terminators_and_repeated_calls(self):
        """Split terminators must close only their value and reset the next call."""
        for terminator in ("</parameter>", "", "</parameter>\n"):
            text = (
                "<tool_call><function=write_file><parameter=content>\n\nbody\n"
                + terminator
                + "<parameter=count>42</parameter></function></tool_call>"
                + "<tool_call><function=write_file><parameter=content>null</function></tool_call>"
            )
            expected = [
                json.loads(c.parameters)
                for c in Qwen3CoderDetector().detect_and_parse(text, self.tools).calls
            ]
            for chunk_size in (1, 2, 3, 5, 17, len(text)):
                with self.subTest(terminator=terminator, chunk_size=chunk_size):
                    detector = Qwen3CoderDetector()
                    parts = {}
                    for offset in range(0, len(text), chunk_size):
                        for call in detector.parse_streaming_increment(
                            text[offset : offset + chunk_size], self.tools
                        ).calls:
                            parts[call.tool_index] = (
                                parts.get(call.tool_index, "") + call.parameters
                            )
                    self.assertEqual(
                        [json.loads(parts[k]) for k in sorted(parts)], expected
                    )

    def test_interrupted_stream_does_not_close_string_parameter(self):
        detector = Qwen3CoderDetector()
        chunks = [
            "<tool_call><function=write_file><parameter=content>",
            "x" * 1000,
            "y" * 1000,
        ]
        fragments = []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            fragments.extend(call.parameters for call in result.calls)
            self.assertLess(len(detector._buffer), 128)

        with self.assertRaises(json.JSONDecodeError):
            json.loads("".join(fragments))

    def test_streaming_with_text_and_tool(self):
        """
        Test streaming parsing with mixed text and tool call.

        Scenario: Stream contains plain text followed by a tool call.
        Purpose: Verify correct separation in streaming mode.
        """
        chunks = [
            "Let me ",
            "help you.\n\n",
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>Paris</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        full_text = ""
        all_calls = []

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            if result.normal_text:
                full_text += result.normal_text
            all_calls.extend(result.calls)

        self.assertTrue(full_text.startswith("Let me"))
        self.assertGreater(len(all_calls), 0)

    # ==================== Parameter Type Tests ====================

    def _check_structured_union_value(
        self, schema, raw_value, expected, definitions=None
    ):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="record",
                    parameters={
                        "type": "object",
                        "properties": {"value": schema},
                        "$defs": definitions or {},
                    },
                ),
            )
        ]
        text = (
            "<tool_call><function=record><parameter=value>"
            f"{raw_value}</parameter></function></tool_call>"
        )
        for chunk_size in (0, 1, 7):
            with self.subTest(
                schema=schema, raw_value=raw_value, chunk_size=chunk_size
            ):
                detector = Qwen3CoderDetector()
                if chunk_size == 0:
                    calls = detector.detect_and_parse(text, tools).calls
                else:
                    calls = []
                    for offset in range(0, len(text), chunk_size):
                        calls.extend(
                            detector.parse_streaming_increment(
                                text[offset : offset + chunk_size], tools
                            ).calls
                        )
                arguments = json.loads("".join(call.parameters for call in calls))
                self.assertEqual(arguments, {"value": expected})

    def test_structured_string_unions_preserve_objects_and_arrays(self):
        """Object/array alternatives must survive one arguments decode in either mode."""
        for value in ({"city": "Paris"}, [{"city": "Paris"}]):
            object_schema = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
            structured = (
                object_schema
                if isinstance(value, dict)
                else {"type": "array", "items": object_schema}
            )
            for keyword in ("anyOf", "oneOf"):
                for branches in (
                    [{"type": "string"}, structured],
                    [structured, {"type": "string"}],
                ):
                    self._check_structured_union_value(
                        {keyword: branches}, json.dumps(value), value
                    )

    def test_union_plain_text_skips_json_decoding(self):
        """Plain union strings must not pay for a failed JSON decode."""
        detector = Qwen3CoderDetector()
        for alternative in ("object", "null"):
            schema = {"anyOf": [{"type": "string"}, {"type": alternative}]}
            with patch(
                "sglang.srt.function_call.qwen3_coder_detector.json.loads"
            ) as loads:
                raw = "  Paris, France  "
                self.assertEqual(
                    detector._convert_param_value(
                        raw, "value", {"value": schema}, "record"
                    ),
                    raw,
                )
                loads.assert_not_called()
        for raw, expected in (("  {}", {}), ("  []", [])):
            self._check_structured_union_value(
                {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]},
                raw,
                expected,
            )

    def test_structured_union_conversion_preserves_string_values(self):
        """Structured decoding must not reinterpret plain strings or scalar unions."""
        union = {"anyOf": [{"type": "string"}, {"type": "object"}]}
        for schema, raw in (
            ({"type": "string"}, '{"city":"Paris"}'),
            (union, "Paris, France"),
            (union, '{"city":'),
            (union, '"Paris"'),
            ({"anyOf": [{"type": "number"}, {"type": "string"}]}, "250"),
            ({"anyOf": [{"type": "boolean"}, {"type": "string"}]}, "true"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_nonfinite_numbers_remain_strings(self):
        """Nested non-finite numbers must not produce invalid argument JSON."""
        schema = {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]}
        for number in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
            for raw in (f'{{"number":{number}}}', f"[{number}]"):
                self._check_structured_union_value(schema, raw, raw)
        self._check_structured_union_value(
            schema, '[1.5,1e3,"NaN","Infinity"]', [1.5, 1000.0, "NaN", "Infinity"]
        )

    def test_union_validation_errors_preserve_tool_calls(self):
        """Invalid or recursive schemas must preserve strings in both parse modes."""
        for branch in (
            {"$id": "urn:recursive", "$ref": "urn:recursive"},
            {"type": "map"},
            {"type": "array", "items": [{"type": "string"}]},
        ):
            schema = {"anyOf": [{"type": "string"}, branch]}
            raw = '["Paris"]' if branch.get("type") == "array" else "{}"
            self._check_structured_union_value(schema, raw, raw)

    def test_structured_union_conversion_requires_schema_match(self):
        """A decoded structure must satisfy constraints, including oneOf exclusivity."""
        object_schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        for schema, raw in (
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"country":"France"}'),
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"city":123}'),
            (
                {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "[123]",
            ),
            (
                {"oneOf": [{"type": "string"}, object_schema, {"type": "object"}]},
                '{"city":"Paris"}',
            ),
            ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/missing"}]}, "{}"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_references_use_enclosing_schema(self):
        """Root definitions must resolve without losing their validation constraints."""
        definitions = {
            "City": {"type": "string"},
            "Location": {
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/City"}},
                "required": ["city"],
            },
        }
        for keyword in ("anyOf", "oneOf"):
            schema = {keyword: [{"type": "string"}, {"$ref": "#/$defs/Location"}]}
            for raw, expected in (
                ('{"city":"Paris"}', {"city": "Paris"}),
                ('{"city":123}', '{"city":123}'),
                ('{"country":"France"}', '{"country":"France"}'),
            ):
                self._check_structured_union_value(schema, raw, expected, definitions)

    def test_union_schema_references_never_fetch(self):
        """Unresolved external references must not trigger network access."""
        with patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Unexpected schema fetch"),
        ) as urlopen:
            self._check_structured_union_value(
                {
                    "anyOf": [
                        {"type": "string"},
                        {"$ref": "https://example.invalid/schema"},
                    ]
                },
                "{}",
                "{}",
            )
            urlopen.assert_not_called()

    def test_integer_parameter_conversion(self):
        """
        Test correct type conversion for integer parameters.

        Scenario: Tool call with integer parameter.
        Purpose: Verify integer values are correctly parsed and typed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>Tokyo</parameter>
<parameter=days>5</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["days"], int)
        self.assertEqual(params["days"], 5)

    def test_boolean_parameter_conversion(self):
        """
        Test correct type conversion for boolean parameters.

        Scenario: Tool call with boolean parameter.
        Purpose: Verify boolean values are correctly parsed.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT 1</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["dry_run"], bool)
        self.assertEqual(params["dry_run"], True)

    def test_complex_array_parameter(self):
        """
        Test parsing of complex array parameters.

        Scenario: Tool call with array of objects as parameter.
        Purpose: Verify complex nested structures are correctly parsed.
        """
        text = """<tool_call>
<function=TodoWrite>
<parameter=todos>
[
  {"content": "Buy groceries", "status": "pending"},
  {"content": "Finish report", "status": "completed"}
]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["todos"], list)
        self.assertEqual(len(params["todos"]), 2)
        self.assertEqual(params["todos"][0]["content"], "Buy groceries")
        self.assertEqual(params["todos"][1]["status"], "completed")

    def test_anyof_array_parameter_conversion(self):
        """
        Test array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify array values are parsed as arrays, not JSON-looking strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
["NYC"]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    def test_anyof_array_parameter_conversion_null(self):
        """
        Test 'null' is converted correctly for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify null values are parsed as 'None', not as strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
null
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["cities"], None)

    def test_streaming_anyof_array_parameter_conversion(self):
        """
        Test streaming array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is streamed in Qwen3 Coder format.
        Purpose: Verify the streamed JSON fragments encode an array value, not a string value.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_time>",
            "<parameter=cities>",
            '["NYC"]',
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        params = json.loads(collected_params)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    # ==================== Edge Cases ====================

    def test_empty_parameter_value(self):
        """
        Test handling of empty parameter values.

        Scenario: Tool call with empty parameter value.
        Purpose: Verify empty values are handled gracefully.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location></parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "")

    def test_parameter_with_special_characters(self):
        """
        Test handling of parameters with special characters.

        Scenario: Parameter value contains special characters like quotes, newlines.
        Purpose: Verify special characters are correctly preserved.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users WHERE name = 'John "Doe"'</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIn("John", params["query"])
        self.assertIn("Doe", params["query"])

    def test_incomplete_tool_call(self):
        """
        Test handling of incomplete tool call at end of stream.

        Scenario: Stream ends with an incomplete tool call (missing closing tag).
        Purpose: Verify detector handles incomplete input gracefully without crashing.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>London"""

        # Should not crash
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertIsInstance(result, StreamingParseResult)

    def test_nested_anyof_array_with_multiple_types_parameter_conversion(self):
        """
        Test several edge cases of parameter conversion for nullable anyOf schemas.
        1) Test nested anyOf 'T | None' extracts 'T' correctly.
        2) Test that order of null and non-null type doesn't affect schema parsing.
        3) Test that list of multiple types (including dict) is parsed correctly.
        """

        tool = Tool(
            type="function",
            function=Function(
                name="process_optional_list",
                parameters={
                    "type": "object",
                    "properties": {
                        "optional_items_to_process": {
                            "anyOf": [
                                {
                                    "anyOf": [
                                        # Note: here "null" is listed before the non-null type.
                                        {"type": "null"},
                                        {
                                            "anyOf": [
                                                {
                                                    "type": "array",
                                                    "items": {},
                                                },
                                                {"type": "null"},
                                            ],
                                        },
                                    ],
                                },
                                {"type": "null"},
                            ],
                            "default": None,
                        }
                    },
                },
            ),
        )

        text = """<tool_call>
<function=process_optional_list>
<parameter=optional_items_to_process>
[true, null, {"enabled": false}]
</parameter>
</function>
</tool_call>"""

        result = self.detector.detect_and_parse(text, [tool])

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["optional_items_to_process"], list)
        self.assertEqual(
            params["optional_items_to_process"], [True, None, {"enabled": False}]
        )

    # ==================== Structural tag (xgrammar builtin) ====================
    # Qwen3 Coder uses the new builtin structural tag path. supports_structural_tag()
    # is True so required/named tool_choice routes through FunctionCallParser
    # instead of JsonArrayParser.

    def test_supports_structural_tag(self):
        self.assertTrue(self.detector.supports_structural_tag())

    def test_get_model_structural_tag(self):
        import xgrammar as xgr

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="get_current_weather")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)


class TestQwen4ToolCallParser(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                    },
                ),
            )
        ]
        self.text = (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
            "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"
            "</tool_call>"
        )

    def test_non_stream(self):
        normal, calls = FunctionCallParser(self.tools, "qwen4").parse_non_stream(
            self.text
        )
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(json.loads(calls[0].parameters), {"city": "Paris", "days": 3})

    def test_stream(self):
        parser = FunctionCallParser(self.tools, "qwen4")
        name, args = None, ""
        for i in range(0, len(self.text), 7):
            _, calls = parser.parse_stream_chunk(self.text[i : i + 7])
            for call in calls:
                name = name or call.name
                args += call.parameters or ""
        self.assertEqual(name, "get_weather")
        self.assertEqual(json.loads(args), {"city": "Paris", "days": 3})


class TestGptOssDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Searches for information.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "topn": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information for a city.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = GptOssDetector()

    def test_has_tool_call_detects_marker(self):
        # Guards the bot_token substring predicate, which detect_and_parse
        # does not exercise in isolation.
        self.assertTrue(
            self.detector.has_tool_call(
                "<|start|>assistant<|channel|>commentary to=get_weather<|return|>"
            )
        )
        self.assertFalse(self.detector.has_tool_call("no tool call here"))

    def test_get_model_structural_tag(self):
        import xgrammar as xgr

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="search")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        grammar = xgr.Grammar.from_structural_tag(structural_tag)
        self.assertIsInstance(grammar, xgr.Grammar)


class TestGlm4MoeDetector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date"},
                        },
                        "required": ["city", "date"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="api_fetch",
                    description="Fetch an API resource",
                    parameters={
                        "type": "object",
                        "properties": {
                            "body": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "params": {"type": ["null", "string"]},
                        },
                    },
                ),
            ),
        ]
        self.detector = Glm4MoeDetector()

    def _collect_streaming_tool_calls(self, chunks):
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                while len(tool_calls) <= tool_call_chunk.tool_index:
                    tool_calls.append({"name": "", "parameters": ""})
                tc = tool_calls[tool_call_chunk.tool_index]
                if tool_call_chunk.name:
                    tc["name"] = tool_call_chunk.name
                if tool_call_chunk.parameters:
                    tc["parameters"] += tool_call_chunk.parameters
        return tool_calls

    def test_nonstreaming_function_name_whitespace(self):
        """Whitespace around a defined name must not silently drop the call."""
        for name in (
            "get_weather",
            " get_weather",
            "get_weather ",
            "get_weather\t",
            "get_weather\r",
            "\tget_weather \t",
        ):
            for separator in ("\n", r"\n"):
                with self.subTest(name=name, separator=separator):
                    text = (
                        f"<tool_call>{name}{separator}"
                        "<arg_key>city</arg_key>\n<arg_value>  Beijing  </arg_value>\n"
                        "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n"
                        "</tool_call>"
                    )
                    result = self.detector.detect_and_parse(text, self.tools)
                    self.assertEqual(result.normal_text, "")
                    self.assertEqual(len(result.calls), 1)
                    self.assertEqual(result.calls[0].tool_index, 0)
                    self.assertEqual(result.calls[0].name, "get_weather")
                    self.assertEqual(
                        json.loads(result.calls[0].parameters),
                        {"city": "  Beijing  ", "date": "2024-06-27"},
                    )

    def test_multiple_tool_calls(self):
        text = (
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n"
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n"
            "</tool_call>"
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key>\n<arg_value>Shanghai</arg_value>\n"
            "<arg_key>date</arg_key>\n<arg_value>2024-06-28</arg_value>\n"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            result.calls[0].parameters, '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(result.calls[1].name, "get_weather")
        self.assertEqual(
            result.calls[1].parameters, '{"city": "Shanghai", "date": "2024-06-28"}'
        )
        self.assertEqual(result.normal_text, "")

    def test_streaming_tool_call(self):
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_streaming_tool_call_without_arguments(self):
        chunks = [
            "<tool_call>get_weather\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], "{}")
        self.assertEqual(self.detector.streamed_args_for_tool[0], "{}")

    def test_streaming_tool_call_without_arguments_single_chunk(self):
        """Test no-argument tool call when name and end token arrive together."""
        chunks = ["<tool_call>get_weather\n</tool_call>"]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], "{}")
        self.assertEqual(self.detector.streamed_args_for_tool[0], "{}")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call><tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Shanghai</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-28</arg_value>\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(tool_calls[1]["name"], "get_weather")
        self.assertEqual(
            tool_calls[1]["parameters"], '{"city": "Shanghai", "date": "2024-06-28"}'
        )

    def test_streaming_long_argument_is_not_rescanned(self):
        from unittest.mock import patch

        city = "Beijing " * 500
        chunks = ["<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>"]
        rest = f"{city}</arg_value>\n<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>"
        chunks += [rest[i : i + 3] for i in range(0, len(rest), 3)]
        pattern = Glm4MoeDetector._STREAMING_PARTIAL_PATTERN
        parameters = ""
        with patch.object(
            Glm4MoeDetector, "_STREAMING_PARTIAL_PATTERN", wraps=pattern
        ) as mock_pattern:
            for chunk in chunks:
                result = self.detector.parse_streaming_increment(chunk, self.tools)
                parameters += "".join(call.parameters for call in result.calls)
        self.assertEqual(mock_pattern.search.call_count, 1)
        self.assertEqual(json.loads(parameters), {"city": city, "date": "2024-06-27"})

    def test_tool_call_id(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call>",
        ]
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = "<tool_call>invalid_func\n<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n</tool_call>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)

    def test_partial_tool_call(self):
        """Test parsing a partial tool call that spans multiple chunks."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_array_argument_with_escaped_json(self):
        """Test that array arguments with escaped JSON are properly handled without double-escaping."""
        # Add a tool with array parameter
        tools_with_array = [
            Tool(
                type="function",
                function=Function(
                    name="todo_write",
                    description="Write todos",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "description": "The updated todo list",
                            }
                        },
                        "required": ["todos"],
                    },
                ),
            ),
        ]

        def check_params(result):
            self.assertEqual(1, len(result.calls))
            self.assertEqual("todo_write", result.calls[0].name)
            params = json.loads(result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(4, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the backend code",
                params["todos"][0]["task"],
            )
            self.assertEqual("in_progress", params["todos"][0]["status"])
            self.assertEqual("2", params["todos"][1]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the frontend code",
                params["todos"][1]["task"],
            )
            self.assertEqual("pending", params["todos"][1]["status"])
            self.assertEqual("3", params["todos"][2]["id"])
            self.assertEqual(
                "Check for code violating the Single Responsibility Principle",
                params["todos"][2]["task"],
            )
            self.assertEqual("pending", params["todos"][2]["status"])
            self.assertEqual("4", params["todos"][3]["id"])
            self.assertEqual(
                "Generate a rectification proposal report", params["todos"][3]["task"]
            )
            self.assertEqual("pending", params["todos"][3]["status"])

        # Simulate the raw response from GLM-4.6 model with normal and escaped JSON in XML
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>
</tool_call>""",
            tools_with_array,
        )
        check_params(result)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>
</tool_call>""",
            tools_with_array,
        )
        check_params(result)

        def check_single_todos(tool_result, expected):
            self.assertEqual(1, len(tool_result.calls))
            self.assertEqual("todo_write", tool_result.calls[0].name)
            params = json.loads(tool_result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(1, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(expected, params["todos"][0]["task"])
            self.assertEqual("pending", params["todos"][0]["status"])

        # Test with escaped JSON containing backslashes in content (e.g., Windows paths)
        expected_path = r"Check file at C:\Users\test.txt"
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_path)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_path)

        # Should contain literal \n, not actual newline
        expected_output = r"Print \n to see newline"
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_output)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_output)

    def test_empty_function_name_handling(self):
        """Test that empty function name is handled gracefully without assertion error."""
        # This test simulates the issue where the model outputs only the start token without a function name
        chunks = [
            "<tool_call>",  # Start token only, no function name yet
            "\n",  # More content without function name
        ]

        for chunk in chunks:
            # Should not raise AssertionError: func_name should not be empty
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            # Should return empty calls without error
            self.assertIsInstance(result, StreamingParseResult)
            self.assertEqual(result.calls, [])

    def test_whitespace_preserved_in_arg_values(self):
        """Test that leading/trailing whitespace in arg values is not stripped."""
        tools_with_string = [
            Tool(
                type="function",
                function=Function(
                    name="apply_diff",
                    description="Apply a diff",
                    parameters={
                        "type": "object",
                        "properties": {
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                        },
                        "required": ["old_string", "new_string"],
                    },
                ),
            )
        ]
        text = (
            "<tool_call>apply_diff\n"
            "<arg_key>old_string</arg_key>\n"
            "<arg_value>    indented code</arg_value>\n"
            "<arg_key>new_string</arg_key>\n"
            "<arg_value>        also indented</arg_value>\n"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, tools_with_string)
        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["old_string"], "    indented code")
        self.assertEqual(params["new_string"], "        also indented")

    def test_quoted_string_invalid_python_escape_no_warning(self):
        text = (
            '<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>"\\C|\\."</arg_value>\n'
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], r"\C|\.")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_parse_arguments_preserves_underscore_in_string_args(self):
        """PEP 515 makes ast.literal_eval strip underscores ("123_456"->123456);
        a string-typed arg must keep the raw value. See #30644."""
        from sglang.srt.function_call.glm4_moe_detector import parse_arguments

        value, is_good = parse_arguments("123_456", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "123_456")

        value, is_good = parse_arguments("1_000.5", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "1_000.5")

        value, is_good = parse_arguments("123_456")
        self.assertTrue(is_good)
        self.assertIsInstance(value, int)
        self.assertEqual(value, 123456)

    def test_parse_arguments_object_with_invalid_escape(self):
        """A dict arg containing an invalid escape ("\\d+") must stay a dict.

        If safe_literal_eval raised on the escape warning, Strategy 3 would
        fail and Strategy 4 would degrade the whole value to one string."""
        from sglang.srt.function_call.glm4_moe_detector import parse_arguments

        value, is_good = parse_arguments("{'pattern': '\\d+'}", arg_type="object")
        self.assertTrue(is_good)
        self.assertIsInstance(value, dict)
        self.assertEqual(value, {"pattern": "\\d+"})

    def test_nullable_string_null_preserved_non_streaming(self):
        text = (
            "<tool_call>api_fetch\n"
            "<arg_key>body</arg_key>\n<arg_value>null</arg_value>\n"
            "<arg_key>params</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )

        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "api_fetch")
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"body": None, "params": None},
        )

    def test_nullable_string_non_null_values_remain_strings(self):
        cases = (
            ('"null"', "null"),
            ("None", "None"),
            ("nullish", "nullish"),
        )
        for raw_value, expected in cases:
            with self.subTest(raw_value=raw_value):
                text = (
                    "<tool_call>api_fetch\n"
                    f"<arg_key>body</arg_key>\n<arg_value>{raw_value}</arg_value>\n"
                    "</tool_call>"
                )

                result = Glm4MoeDetector().detect_and_parse(text, self.tools)

                params = json.loads(result.calls[0].parameters)
                self.assertEqual(params, {"body": expected})
                self.assertIsInstance(params["body"], str)

    def test_nullable_string_null_preserved_streaming(self):
        text = (
            "<tool_call>api_fetch\n"
            "<arg_key>body</arg_key>\n<arg_value>null</arg_value>\n"
            "<arg_key>params</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )

        tool_calls = self._collect_streaming_tool_calls(list(text))

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "api_fetch")
        self.assertEqual(
            json.loads(tool_calls[0]["parameters"]),
            {"body": None, "params": None},
        )
        self.assertEqual(
            self.detector.streamed_args_for_tool[0], tool_calls[0]["parameters"]
        )

    def test_nullable_string_null_prefix_remains_string_streaming(self):
        for value in ("n", "nu", "nul", "nullish"):
            with self.subTest(value=value):
                self.detector = Glm4MoeDetector()
                text = (
                    "<tool_call>api_fetch\n"
                    f"<arg_key>body</arg_key>\n<arg_value>{value}</arg_value>\n"
                    "</tool_call>"
                )

                tool_calls = self._collect_streaming_tool_calls(list(text))

                params = json.loads(tool_calls[0]["parameters"])
                self.assertEqual(params, {"body": value})
                self.assertIsInstance(params["body"], str)

    def _parse_raw_null_argument(self, parameters):
        """`x` from a raw `null` value: the non-streaming result, and the distinct
        streamed results over whole-chunk, per-character and every single cut."""
        text = (
            "<tool_call>f\n"
            "<arg_key>x</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )
        self.tools = [
            Tool(type="function", function=Function(name="f", parameters=parameters))
        ]
        result = Glm4MoeDetector().detect_and_parse(text, self.tools)
        non_streaming = json.loads(result.calls[0].parameters)["x"]
        plans = [[text], list(text)]
        plans += [[text[:cut], text[cut:]] for cut in range(1, len(text))]
        streamed = set()
        for chunks in plans:
            self.detector = Glm4MoeDetector()
            tool_calls = self._collect_streaming_tool_calls(chunks)
            streamed.add(json.loads(tool_calls[0]["parameters"])["x"])
        return non_streaming, streamed

    def test_nullable_check_follows_refs(self):
        """A `$ref` branch makes an argument nullable only if its target allows null;
        `anyOf: [string, $ref -> integer]` must keep a raw `null` as a string."""
        for count_schema, expected in (
            ({"type": "integer"}, ("None", {"null"})),
            ({"type": "null"}, (None, {None})),
        ):
            with self.subTest(count=count_schema):
                parameters = {
                    "type": "object",
                    "properties": {
                        "x": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/count"}]}
                    },
                    "$defs": {"count": count_schema},
                    "required": ["x"],
                }
                self.assertEqual(self._parse_raw_null_argument(parameters), expected)

    def test_nullable_check_keeps_string_when_null_is_not_established(self):
        """Null that one schema branch allows but the full parameters schema rejects
        must not be emitted; the raw `null` keeps its string form."""
        cases = {
            "root allOf narrows x to string": {
                "type": "object",
                "allOf": [
                    {"properties": {"x": {"type": ["string", "null"]}}},
                    {"properties": {"x": {"type": "string"}}},
                ],
                "required": ["x"],
            },
            "ref resolves inside an embedded $id resource": {
                "type": "object",
                "properties": {
                    "x": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "$id": "https://example.com/integer-branch",
                                "$defs": {"count": {"type": "integer"}},
                                "$ref": "#/$defs/count",
                            },
                        ]
                    }
                },
                "$defs": {"count": {"type": "null"}},
                "required": ["x"],
            },
            "root enum": {
                "type": "object",
                "properties": {"x": {"type": ["string", "null"]}},
                "required": ["x"],
                "enum": [{"x": "null"}, {"x": "None"}],
            },
            "root const": {
                "type": "object",
                "properties": {"x": {"type": ["string", "null"]}},
                "required": ["x"],
                "const": {"x": "null"},
            },
        }
        for name, parameters in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._parse_raw_null_argument(parameters), ("None", {"null"})
                )


class TestGlm47MoeDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date"},
                        },
                        "required": ["city", "date"],
                    },
                ),
            ),
        ]
        self.detector = Glm47MoeDetector()

    def test_multiple_tool_calls(self):
        text = (
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>"
            "</tool_call>"
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            result.calls[0].parameters, '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(result.calls[1].name, "get_weather")
        self.assertEqual(
            result.calls[1].parameters, '{"city": "Shanghai", "date": "2024-06-28"}'
        )
        self.assertEqual(result.normal_text, "")

    def test_unclosed_trailing_calls_stay_in_normal_text(self):
        """Openers left unclosed after the last complete call form no call, and
        the text from the first of them is kept as normal text."""
        call = (
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>"
            "</tool_call>"
        )
        tail = "<tool_call>get_weather<arg_key>city" * 3
        result = self.detector.detect_and_parse(f"lead {call} mid {tail}", self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, f"lead  mid {tail}")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>",
            "</tool_call><tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(tool_calls[1]["name"], "get_weather")
        self.assertEqual(
            tool_calls[1]["parameters"], '{"city": "Shanghai", "date": "2024-06-28"}'
        )

    def test_streaming_long_argument_is_not_rescanned(self):
        from unittest.mock import patch

        city = "Beijing " * 500
        chunks = ["<tool_call>get_weather<arg_key>city</arg_key><arg_value>"]
        rest = f"{city}</arg_value><arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>"
        chunks += [rest[i : i + 3] for i in range(0, len(rest), 3)]
        pattern = Glm47MoeDetector._STREAMING_PARTIAL_PATTERN
        parameters = ""
        with patch.object(
            Glm47MoeDetector, "_STREAMING_PARTIAL_PATTERN", wraps=pattern
        ) as mock_pattern:
            for chunk in chunks:
                result = self.detector.parse_streaming_increment(chunk, self.tools)
                parameters += "".join(call.parameters for call in result.calls)
        self.assertEqual(mock_pattern.search.call_count, 1)
        self.assertEqual(json.loads(parameters), {"city": city, "date": "2024-06-27"})

    def test_tool_call_id(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>",
            "</tool_call>",
        ]
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = "<tool_call>invalid_func<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)

    def test_partial_tool_call(self):
        """Test parsing a partial tool call that spans multiple chunks."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_array_argument_with_escaped_json(self):
        """Test that array arguments with escaped JSON are properly handled without double-escaping."""
        # Add a tool with array parameter
        tools_with_array = [
            Tool(
                type="function",
                function=Function(
                    name="todo_write",
                    description="Write todos",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "description": "The updated todo list",
                            }
                        },
                        "required": ["todos"],
                    },
                ),
            ),
        ]

        def check_params(result):
            self.assertEqual(1, len(result.calls))
            self.assertEqual("todo_write", result.calls[0].name)
            params = json.loads(result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(4, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the backend code",
                params["todos"][0]["task"],
            )
            self.assertEqual("in_progress", params["todos"][0]["status"])
            self.assertEqual("2", params["todos"][1]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the frontend code",
                params["todos"][1]["task"],
            )
            self.assertEqual("pending", params["todos"][1]["status"])
            self.assertEqual("3", params["todos"][2]["id"])
            self.assertEqual(
                "Check for code violating the Single Responsibility Principle",
                params["todos"][2]["task"],
            )
            self.assertEqual("pending", params["todos"][2]["status"])
            self.assertEqual("4", params["todos"][3]["id"])
            self.assertEqual(
                "Generate a rectification proposal report", params["todos"][3]["task"]
            )
            self.assertEqual("pending", params["todos"][3]["status"])

        # Simulate the raw response from GLM-4.6 model with normal and escaped JSON in XML
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>
</tool_call>""",
            tools_with_array,
        )
        check_params(result)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>
</tool_call>""",
            tools_with_array,
        )
        check_params(result)

        def check_single_todos(tool_result, expected):
            self.assertEqual(1, len(tool_result.calls))
            self.assertEqual("todo_write", tool_result.calls[0].name)
            params = json.loads(tool_result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(1, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(expected, params["todos"][0]["task"])
            self.assertEqual("pending", params["todos"][0]["status"])

        # Test with escaped JSON containing backslashes in content (e.g., Windows paths)
        expected_path = r"Check file at C:\Users\test.txt"
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_path)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_path)

        # Should contain literal \n, not actual newline
        expected_output = r"Print \n to see newline"
        result = self.detector.detect_and_parse(
            """<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_output)
        result = self.detector.detect_and_parse(
            r"""<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>""",
            tools_with_array,
        )
        check_single_todos(result, expected_output)

    def test_whitespace_preserved_in_arg_values(self):
        """Test that leading/trailing whitespace in arg values is not stripped."""
        tools_with_string = [
            Tool(
                type="function",
                function=Function(
                    name="apply_diff",
                    description="Apply a diff",
                    parameters={
                        "type": "object",
                        "properties": {
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                        },
                        "required": ["old_string", "new_string"],
                    },
                ),
            )
        ]
        text = (
            "<tool_call>apply_diff"
            "<arg_key>old_string</arg_key>"
            "<arg_value>    indented code</arg_value>"
            "<arg_key>new_string</arg_key>"
            "<arg_value>        also indented</arg_value>"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, tools_with_string)
        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["old_string"], "    indented code")
        self.assertEqual(params["new_string"], "        also indented")

    def test_quoted_string_invalid_python_escape_no_warning(self):
        text = (
            '<tool_call>get_weather<arg_key>city</arg_key><arg_value>"\\C|\\."</arg_value>'
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], r"\C|\.")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_parse_arguments_preserves_underscore_in_string_args(self):
        """Same PEP 515 guard as the GLM-4 detector, on the GLM-4.7 parser."""
        from sglang.srt.function_call.glm47_moe_detector import parse_arguments

        value, is_good = parse_arguments("123_456", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "123_456")

        value, is_good = parse_arguments("1_000.5", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "1_000.5")

        value, is_good = parse_arguments("123_456")
        self.assertTrue(is_good)
        self.assertIsInstance(value, int)
        self.assertEqual(value, 123456)

    def test_parse_arguments_object_with_invalid_escape(self):
        """Same object-arg escape guard as the GLM-4 detector."""
        from sglang.srt.function_call.glm47_moe_detector import parse_arguments

        value, is_good = parse_arguments("{'pattern': '\\d+'}", arg_type="object")
        self.assertTrue(is_good)
        self.assertIsInstance(value, dict)
        self.assertEqual(value, {"pattern": "\\d+"})

    def test_get_model_structural_tag(self):
        """GLM-4.7/GLM-5 use xgrammar's native "glm_4_7" structural tag."""
        import xgrammar as xgr

        self.assertTrue(self.detector.supports_structural_tag())
        self.assertEqual(self.detector.get_structural_tag_name(), "glm_4_7")

        # thinking_mode=True keeps the </think> reasoning prefix.
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        self.assertIsInstance(
            xgr.Grammar.from_structural_tag(structural_tag), xgr.Grammar
        )
        serialized = structural_tag.model_dump_json()
        self.assertIn("glm_xml", serialized)
        self.assertIn("<tool_call>", serialized)
        self.assertIn("</think>", serialized)

        # thinking_mode=False drops the reasoning prefix (ReasonerGrammarBackend
        # owns </think> when --reasoning-parser is configured).
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        self.assertIsInstance(
            xgr.Grammar.from_structural_tag(structural_tag), xgr.Grammar
        )
        self.assertNotEqual("sequence", structural_tag.model_dump()["format"]["type"])

        # tool_choice="required" must still compile to a grammar.
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        self.assertIsInstance(
            xgr.Grammar.from_structural_tag(structural_tag), xgr.Grammar
        )

    def test_required_tool_choice_falls_back_when_native_tag_is_unavailable(self):
        from unittest.mock import patch

        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.function_call.glm47_moe_detector import (
            _glm47_native_structural_tag_available,
        )

        with patch(
            "sglang.srt.function_call.glm47_moe_detector.get_model_structural_tag",
            None,
        ):
            _glm47_native_structural_tag_available.cache_clear()
            self.assertFalse(self.detector.supports_structural_tag())
            self.assertIsNone(self.detector.get_structural_tag(self.tools))

            parser = FunctionCallParser(self.tools, "glm47")
            self.assertEqual(
                "full_assistant_ebnf",
                parser.get_structure_constraint("required")[0],
            )
            strict_tools = [
                tool.model_copy(
                    update={
                        "function": tool.function.model_copy(update={"strict": True})
                    }
                )
                for tool in self.tools
            ]
            parser = FunctionCallParser(strict_tools, "glm47")
            constraint = parser.get_structure_constraint("required")

            self.assertIsNotNone(constraint)
            self.assertEqual("json_schema", constraint[0])
            _glm47_native_structural_tag_available.cache_clear()


class TestGlm47FullAssistantGrammar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(
                [bytes([i]) for i in range(256)], vocab_type=xgr.VocabType.RAW
            ),
            max_threads=1,
        )

    def _compile(self, parameters=None, choice="auto", parallel=True, thinking=False):
        tools = [
            Tool(type="function", function=Function(name=name, parameters=parameters))
            for name in ("alpha", "beta")
        ]
        parser = FunctionCallParser(tools, "glm47")
        constraint = parser.get_structure_constraint(
            choice, parallel_tool_calls=parallel, thinking_mode=thinking
        )
        self.assertIsNotNone(constraint)
        return self.compiler.compile_grammar(xgr.Grammar.from_ebnf(constraint[1]))

    def _accepts(self, grammar, text):
        matcher = xgr.GrammarMatcher(grammar)
        return matcher.accept_string(text) and matcher.is_completed()

    def test_tool_choice_and_parallel_calls(self):
        alpha = "<tool_call>alpha</tool_call>"
        beta = "<tool_call>beta</tool_call>"
        named = ToolChoice(function=ToolChoiceFuncName(name="alpha"))
        for thinking in (False, True):
            prefix = "analysis</think>" if thinking else ""
            for parallel in (False, True):
                for choice in ("auto", "required", named, "none"):
                    with self.subTest(
                        thinking=thinking, parallel=parallel, choice=choice
                    ):
                        grammar = self._compile(
                            choice=choice, parallel=parallel, thinking=thinking
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + "Hello"),
                            choice in ("auto", "none"),
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + alpha), choice != "none"
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + beta),
                            choice in ("auto", "required"),
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + alpha * 2),
                            parallel and choice != "none",
                        )

    def test_enum_json_types_and_boolean_schemas(self):
        cases = [
            ({"enum": [1, 2]}, ["1", "2"], ["3"]),
            ({"enum": [True, False]}, ["true", "false"], ["True", "1"]),
            (
                {"type": ["string", "null"], "enum": ["ok", None]},
                ["ok", "null"],
                ["None", "bad"],
            ),
            ({"enum": [{"x": 1}, [True, None]]}, ['{"x": 1}', "[true, null]"], ["{}"]),
            (True, ["anything"], []),
            (False, ["anything"], []),
        ]
        for schema, accepted, rejected in cases:
            with self.subTest(schema=schema):
                grammar = self._compile({"properties": {"p": schema}})
                for values, expected in ((accepted, True), (rejected, False)):
                    for value in values:
                        text = f"<tool_call>alpha<arg_key>p</arg_key><arg_value>{value}</arg_value></tool_call>"
                        self.assertEqual(self._accepts(grammar, text), expected, text)

    def test_composed_and_unresolved_schemas_allow_arguments(self):
        schemas = [
            {keyword: [{"properties": {"city": {"type": "string"}}}]}
            for keyword in ("allOf", "anyOf", "oneOf")
        ]
        schemas += [
            {
                "properties": {"country": {"type": "string"}},
                "allOf": [{"properties": {"city": {"type": "string"}}}],
            },
            {
                "$ref": "#/$defs/args",
                "$defs": {"args": {"properties": {"city": {"type": "string"}}}},
            },
            {
                "anyOf": [
                    {"properties": {"city": {"enum": [1]}}},
                    {"properties": {"city": {"enum": ["Paris"]}}},
                ]
            },
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                grammar = self._compile(schema)
                arg = "<arg_key>city</arg_key><arg_value>Paris</arg_value>"
                self.assertTrue(
                    self._accepts(grammar, f"<tool_call>alpha{arg}</tool_call>")
                )
                self.assertTrue(
                    self._accepts(grammar, f"<tool_call>alpha{arg}{arg}</tool_call>")
                )
                self.assertTrue(self._accepts(grammar, "<tool_call>alpha</tool_call>"))

    def test_incomplete_composition_branches_allow_arguments(self):
        city = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        country = {
            "type": "object",
            "properties": {"country": {"type": "string"}},
            "required": ["country"],
            "additionalProperties": False,
        }
        branches = [
            {"$ref": "#/$defs/by_country"},
            {"patternProperties": {"^country$": {"type": "string"}}},
            {"properties": {"region": {"type": "string"}}, "allOf": [country]},
            {"additionalProperties": {"type": "string"}},
            True,
            {},
            {"properties": {}},
        ]
        text = "<tool_call>alpha<arg_key>country</arg_key><arg_value>France</arg_value></tool_call>"
        for branch in branches:
            for nested in (False, True):
                with self.subTest(branch=branch, nested=nested):
                    schema = {
                        "type": "object",
                        "anyOf": [
                            city,
                            {"allOf": [{"oneOf": [branch]}]} if nested else branch,
                        ],
                        "$defs": {"by_country": country},
                    }
                    grammar = self._compile(schema, choice="required", parallel=False)
                    self.assertTrue(self._accepts(grammar, text))
                    self.assertFalse(
                        self._accepts(grammar, text.replace("</arg_key>", ""))
                    )
                    self.assertFalse(self._accepts(grammar, text + text))

    def test_complete_compositions_restrict_argument_names(self):
        schema = {
            "allOf": [
                {"properties": {"city": {"type": "string"}}},
                {
                    "anyOf": [
                        {"oneOf": [{"properties": {"country": {"type": "string"}}}]}
                    ]
                },
            ]
        }
        grammar = self._compile(schema, choice="required", parallel=False)
        for key, accepted in (("city", True), ("country", True), ("unknown", False)):
            text = f"<tool_call>alpha<arg_key>{key}</arg_key><arg_value>Paris</arg_value></tool_call>"
            self.assertEqual(self._accepts(grammar, text), accepted)

    def test_escaped_property_names(self):
        for key in ['a"b', "path\\name", "line\nbreak", "tab\tkey", "control\x01key"]:
            with self.subTest(key=key):
                grammar = self._compile({"properties": {key: {"type": "string"}}})
                text = f"<tool_call>alpha<arg_key>{key}</arg_key><arg_value>v</arg_value></tool_call>"
                self.assertTrue(self._accepts(grammar, text))


class TestLing3Detector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "date": {"type": "string"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get current date",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]
        self.detector = Ling3Detector()

    def _collect_streaming_tool_calls(self, chunks):
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                while len(tool_calls) <= tool_call_chunk.tool_index:
                    tool_calls.append({"name": "", "parameters": ""})
                tc = tool_calls[tool_call_chunk.tool_index]
                if tool_call_chunk.name:
                    tc["name"] = tool_call_chunk.name
                if tool_call_chunk.parameters:
                    tc["parameters"] += tool_call_chunk.parameters
        return tool_calls

    def test_stream_end_preserves_text_with_tools(self):
        call = "<tool_call>get_date</tool_call>"
        cases = [
            (["hello!\n" + call], "hello!", ["get_date"]),
            (["hello!\n<tool_", "call>get_date</tool_call>"], "hello!", ["get_date"]),
            (["hello <tool_"], "hello <tool_", []),
            (["hello ", "<tool_"], "hello <tool_", []),
            (["hello!\n<tool_call>get_da"], "hello!", []),
            (
                [
                    "hello!\n<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>SF"
                ],
                "hello!",
                ["get_weather"],
            ),
            (
                list(
                    "hello!\n<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>SF"
                ),
                "hello!",
                ["get_weather"],
            ),
            (["hello!\n", call], "hello!", ["get_date"]),
            (["ok\u3000", call, "\u00a0"], "ok", ["get_date"]),
            ([call + "\n"], "", ["get_date"]),
            ([call + "Done.\n"], "Done.\n", ["get_date"]),
            (list(call + "Done.\n"), "Done.\n", ["get_date"]),
            ([call, "\nDone.\n"], "\nDone.\n", ["get_date"]),
            ([call + " <tool_"], " <tool_", ["get_date"]),
            ([call + "Done.<"], "Done.<", ["get_date"]),
            (["A ", "B<"], "A B<", []),
            (["A ", "B <", "tool_call>get_date</tool_call>"], "A B", ["get_date"]),
            (["a\n", call + call, "b"], "ab", ["get_date", "get_date"]),
            (["a\n", call, "\nb"], "a\nb", ["get_date"]),
            (["a", "\n", "b", "\n"], "a\nb\n", []),
            (["done\n"], "done\n", []),
            (["\n"], "\n", []),
        ]
        for chunks, expected_text, expected_names in cases:
            with self.subTest(chunks=chunks):
                parser = FunctionCallParser(self.tools, "ling3")
                output = [parser.parse_stream_chunk(chunk) for chunk in chunks]
                output.append(parser.parse_stream_end())
                self.assertEqual("".join(text for text, _ in output), expected_text)
                self.assertEqual(
                    [call.name for _, calls in output for call in calls if call.name],
                    expected_names,
                )
                self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_streaming_flushes_confirmed_prefix_before_partial_opener(self):
        # Without parse_stream_end() (e.g. graceful abort), prose before a
        # trailing partial opener must already be flushed.
        for chunks, expected_before_end, expected_after_end in [
            (["A ", "B<"], "A B", "A B<"),
            (["A ", "B", "<"], "A B", "A B<"),
            (["A ", "B <"], "A B", "A B <"),
            (["A ", "<tool_"], "A", "A <tool_"),
            (["hello!\n<tool_"], "hello!", "hello!\n<tool_"),
        ]:
            with self.subTest(chunks=chunks):
                parser = FunctionCallParser(self.tools, "ling3")
                emitted = "".join(
                    parser.parse_stream_chunk(chunk)[0] for chunk in chunks
                )
                self.assertEqual(emitted, expected_before_end)
                end_text, end_calls = parser.parse_stream_end()
                self.assertEqual(end_calls, [])
                self.assertEqual(emitted + end_text, expected_after_end)

        # Unresolved whitespace before a partial opener still resolves as
        # inter-word prose if the next chunk breaks the opener match.
        parser = FunctionCallParser(self.tools, "ling3")
        emitted = "".join(
            parser.parse_stream_chunk(chunk)[0] for chunk in ["A ", "B <", "x"]
        )
        self.assertEqual(emitted, "A B <x")

    def test_detect_and_parse_newline_and_compact_tool_call(self):
        cases = {
            "newline": (
                "<tool_call>get_weather\n"
                "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
                "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>"
                "</tool_call>",
                '{"city": "Beijing", "date": "2024-06-27"}',
            ),
            "compact": (
                "<tool_call>get_weather"
                "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>"
                "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>"
                "</tool_call>",
                '{"city": "Shanghai", "date": "2024-06-28"}',
            ),
        }
        for layout, (text, expected) in cases.items():
            with self.subTest(layout=layout):
                result = self.detector.detect_and_parse(text, self.tools)
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].name, "get_weather")
                self.assertEqual(result.calls[0].parameters, expected)

    def test_detect_and_parse_empty_args(self):
        result = self.detector.detect_and_parse(
            "<tool_call>get_date</tool_call>", self.tools
        )
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_date")
        self.assertEqual(json.loads(result.calls[0].parameters), {})

    def test_streaming_empty_args_emits_single_empty_object(self):
        tool_calls = self._collect_streaming_tool_calls(
            ["<tool_call>get_date", "</tool_call>"]
        )
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_date")
        self.assertEqual(tool_calls[0]["parameters"], "{}")
        self.assertEqual(self.detector.streamed_args_for_tool[0], "{}")

    def test_streaming_newline_and_compact_tool_call(self):
        cases = {
            "newline": (
                [
                    "<tool_call>get_weather\n",
                    "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
                    "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>",
                    "</tool_call>",
                ],
                '{"city": "Beijing", "date": "2024-06-27"}',
            ),
            "compact": (
                [
                    "<tool_call>get_weather",
                    "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>",
                    "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>",
                    "</tool_call>",
                ],
                '{"city": "Shanghai", "date": "2024-06-28"}',
            ),
        }
        for layout, (chunks, expected) in cases.items():
            with self.subTest(layout=layout):
                self.setUp()
                tool_calls = self._collect_streaming_tool_calls(chunks)
                self.assertEqual(len(tool_calls), 1)
                self.assertEqual(tool_calls[0]["name"], "get_weather")
                self.assertEqual(tool_calls[0]["parameters"], expected)


class TestJsonArrayParser(unittest.TestCase):
    def setUp(self):
        # Create sample tools for testing
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "Location to get weather for",
                            },
                            "unit": {
                                "type": "string",
                                "description": "Temperature unit",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Search for information",
                    parameters={
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
        ]
        self.detector = JsonArrayParser()

    def test_parse_streaming_increment_malformed_json(self):
        """Test parsing with malformed JSON"""
        # Test with malformed JSON
        text = '[{"name": "get_weather", "parameters": {"location": "Tokyo"'
        result = self.detector.parse_streaming_increment(text, self.tools)

        # Should not crash and return a valid result
        self.assertIsInstance(result, StreamingParseResult)

        text = "[{}}}]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertIsInstance(result, StreamingParseResult)

    def test_parse_streaming_increment_empty_input(self):
        """Test parsing with empty input"""
        result = self.detector.parse_streaming_increment("", self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "")

    def test_chunk_streams_the_arguments_of_whole_calls_once(self):
        """Calls that arrive whole in one chunk stream their arguments in that
        chunk, and stream end sends nothing more."""
        text = (
            '[{"name": "get_weather", "parameters": {"location": "Tokyo"}}, '
            '{"name": "search", "parameters": {"query": "restaurants"}}]'
        )
        calls = [
            call
            for result in self.detector.parse_streaming_segments(text, self.tools)
            for call in result.calls
        ]

        streamed = {}
        for call in calls:
            entry = streamed.setdefault(call.tool_index, {"name": "", "arguments": ""})
            entry["name"] += call.name or ""
            entry["arguments"] += call.parameters or ""
        self.assertEqual(
            [
                (e["name"], json.loads(e["arguments"]))
                for _, e in sorted(streamed.items())
            ],
            [
                ("get_weather", {"location": "Tokyo"}),
                ("search", {"query": "restaurants"}),
            ],
        )
        self.assertEqual(self.detector.finish(self.tools).calls, [])

    def test_braces_in_strings(self):
        """Test that JSON with } characters inside strings works correctly"""
        # Test case: JSON array with } inside string values - streamed across chunks
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "has } inside"'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = "}}"
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls), 0, "Should parse tool call with } in string"
        )

        # Test with separator (streaming in progress)
        chunk3 = '[{"name": "get_weather", "parameters": {"location": "has } inside"}'
        result3 = self.detector.parse_streaming_increment(chunk3, self.tools)
        self.assertIsInstance(result3, StreamingParseResult)
        chunk4 = "},"
        result4 = self.detector.parse_streaming_increment(chunk4, self.tools)
        self.assertIsInstance(result4, StreamingParseResult)
        chunk5 = '{"name": "get_weather"'
        result5 = self.detector.parse_streaming_increment(chunk5, self.tools)
        self.assertIsInstance(result5, StreamingParseResult)
        self.assertGreater(
            len(result5.calls),
            0,
            "Should parse tool calls with separator and } in string",
        )

    def test_separator_in_same_chunk(self):
        """Test that separator already present in chunk works correctly"""
        # Test case: separator already in the chunk (streaming in progress) with 2+ chunks per tool call
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "Tokyo"'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = '}},{"name": "get_weather"'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls),
            0,
            "Should parse tool calls with separator in same chunk",
        )

    def test_nested_objects_with_commas(self):
        """Test that nested objects with commas inside work correctly"""
        # Test with nested objects that have commas - should work with json.loads()
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "Tok'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = 'yo", "unit": "celsius"}}'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls), 0, "Should parse tool call with nested objects"
        )

    def test_three_tool_calls_separate_chunks_with_commas(self):
        """Test parsing 3 tool calls in separate chunks with commas at the end"""
        # First tool call: 2 chunks
        chunk1_1 = '[{"name": "get_weather", "parameters": '
        result1_1 = self.detector.parse_streaming_increment(chunk1_1, self.tools)
        chunk1_2 = '{"location": "Tokyo"}},'
        result1_2 = self.detector.parse_streaming_increment(chunk1_2, self.tools)
        self.assertIsInstance(result1_2, StreamingParseResult)
        self.assertGreater(len(result1_2.calls), 0, "Should parse first tool call")

        # Second tool call: 2 chunks
        chunk2_1 = '{"name": "search", "parameters": '
        result2_1 = self.detector.parse_streaming_increment(chunk2_1, self.tools)
        chunk2_2 = '{"query": "restaurants"}},'
        result2_2 = self.detector.parse_streaming_increment(chunk2_2, self.tools)
        self.assertIsInstance(result2_2, StreamingParseResult)
        self.assertGreater(len(result2_2.calls), 0, "Should parse second tool call")

        # Third tool call: 2 chunks
        chunk3_1 = '{"name": "get_weather", "parameters": '
        result3_1 = self.detector.parse_streaming_increment(chunk3_1, self.tools)
        chunk3_2 = '{"location": "Paris"}}]'
        result3_2 = self.detector.parse_streaming_increment(chunk3_2, self.tools)
        self.assertIsInstance(result3_2, StreamingParseResult)
        self.assertGreater(len(result3_2.calls), 0, "Should parse third tool call")
        # Verify all tool calls were parsed correctly
        total_calls = len(result1_2.calls) + len(result2_2.calls) + len(result3_2.calls)
        self.assertEqual(total_calls, 3, "Should have parsed exactly 3 tool calls")


class TestLfm2Detector(unittest.TestCase):
    """Tests for LFM2 (Liquid Foundation Model 2) function call detector."""

    def setUp(self):
        """Set up test tools and detector."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            },
                            "unit": {
                                "type": "string",
                                "description": "Temperature unit",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Search for information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="calculator",
                    description="Perform calculations",
                    parameters={
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Math expression",
                            },
                        },
                        "required": ["expression"],
                    },
                ),
            ),
        ]
        self.detector = Lfm2Detector()

    # ==================== has_tool_call tests ====================

    def test_has_tool_call_false(self):
        """Test no false positives for regular text."""
        text = "The weather in Paris is nice today."
        self.assertFalse(self.detector.has_tool_call(text))

    def test_has_tool_call_partial_marker(self):
        """Test that partial markers are detected (start token present)."""
        text = '<|tool_call_start|>[get_weather(city="Paris")'
        self.assertTrue(self.detector.has_tool_call(text))

    # ==================== detect_and_parse tests (Pythonic format) ====================

    def test_detect_and_parse_pythonic_simple(self):
        """Test parsing a simple Pythonic format tool call."""
        text = '<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[0].tool_index, 0)

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], "Paris")

    def test_detect_and_parse_pythonic_invalid_escape(self):
        """An invalid Python escape (e.g. "\\d+") must not drop the tool call."""
        text = '<|tool_call_start|>[search(query="\\d+")]<|tool_call_end|>'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "\\d+")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_detect_and_parse_pythonic_multiple_args(self):
        """Test parsing with multiple arguments."""
        text = '<|tool_call_start|>[get_weather(city="London", unit="celsius")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], "London")
        self.assertEqual(params["unit"], "celsius")

    def test_detect_and_parse_pythonic_no_args(self):
        """Test parsing function with no arguments."""
        # Add a no-arg tool for this test
        tools_with_noarg = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_time",
                    description="Get current time",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]
        text = "<|tool_call_start|>[get_time()]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, tools_with_noarg)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_time")

    def test_detect_and_parse_pythonic_multiple_calls(self):
        """Test parsing multiple tool calls in one block."""
        text = '<|tool_call_start|>[get_weather(city="Paris"), search(query="restaurants")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

        params1 = json.loads(result.calls[0].parameters)
        params2 = json.loads(result.calls[1].parameters)
        self.assertEqual(params1["city"], "Paris")
        self.assertEqual(params2["query"], "restaurants")

    def test_detect_and_parse_with_normal_text_before(self):
        """Test parsing with normal text before the tool call."""
        text = 'Let me check the weather for you. <|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "Let me check the weather for you.")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

    def test_detect_and_parse_special_characters_in_value(self):
        """Test parsing with special characters in argument values."""
        text = (
            '<|tool_call_start|>[search(query="what\'s the weather?")]<|tool_call_end|>'
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertIn("weather", params["query"])

    # ==================== detect_and_parse tests (JSON format) ====================

    def test_detect_and_parse_json_simple(self):
        """Test parsing JSON format tool call."""
        text = '<|tool_call_start|>[{"name": "get_weather", "arguments": {"city": "Berlin"}}]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], "Berlin")

    def test_detect_and_parse_json_multiple_calls(self):
        """Test parsing multiple JSON format tool calls."""
        text = '<|tool_call_start|>[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "search", "arguments": {"query": "hotels"}}]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    def test_detect_and_parse_json_with_parameters_key(self):
        """Test parsing JSON format with 'parameters' key instead of 'arguments'."""
        text = '<|tool_call_start|>[{"name": "get_weather", "parameters": {"city": "Madrid"}}]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], "Madrid")

    # ==================== Edge cases ====================

    def test_detect_and_parse_no_tool_call(self):
        """Test parsing text with no tool calls."""
        text = "This is just regular text without any tool calls."
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.calls, [])

    def test_detect_and_parse_unknown_function(self):
        """Test parsing with unknown function name - skipped by default (SGLANG_FORWARD_UNKNOWN_TOOLS=false)."""
        text = '<|tool_call_start|>[unknown_function(arg="value")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        # By default, unknown functions are skipped (consistent with other detectors)
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_empty_content(self):
        """Test parsing with empty content between markers."""
        text = "<|tool_call_start|><|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.calls, [])

    def test_detect_and_parse_multiple_blocks(self):
        """Test parsing multiple separate tool call blocks."""
        text = '<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|> Some text <|tool_call_start|>[search(query="food")]<|tool_call_end|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    # ==================== Streaming tests ====================
    # The LFM2 detector buffers until it sees complete <|tool_call_start|>...<|tool_call_end|>
    # blocks, then parses the complete block. This allows proper handling of both
    # JSON and Pythonic formats.

    def test_streaming_json_split_across_chunks(self):
        """Test streaming with JSON tool call split across multiple chunks - waits for complete block."""
        # Reset detector state
        self.detector = Lfm2Detector()

        # First chunk: start marker and partial JSON (no end token)
        chunk1 = '<|tool_call_start|>{"name": "get_weather", "arguments": {"city": '
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)

        # Should buffer and not emit calls yet (waiting for complete block)
        self.assertEqual(len(result1.calls), 0)
        self.assertEqual(result1.normal_text, "")

        # Second chunk: complete the JSON and end token
        chunk2 = '"Vienna"}}<|tool_call_end|>'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)

        # Now should have the complete tool call
        self.assertEqual(len(result2.calls), 1)
        self.assertEqual(result2.calls[0].name, "get_weather")

    def test_streaming_json_normal_text_before_tool_call(self):
        """Test streaming with normal text before JSON tool call."""
        # Reset detector state
        self.detector = Lfm2Detector()

        chunk1 = "I'll check the weather. "
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)

        # Normal text should be returned
        self.assertIn("check the weather", result1.normal_text)

        chunk2 = '<|tool_call_start|>{"name": "get_weather", "arguments": {"city": "Amsterdam"}}<|tool_call_end|>'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)

        self.assertEqual(len(result2.calls), 1)

    def test_streaming_eot_token_filtering(self):
        """Test that end-of-turn token is filtered from normal text."""
        # Reset detector state
        self.detector = Lfm2Detector()

        # Send text that ends with tool call end token (JSON format)
        text = '<|tool_call_start|>{"name": "get_weather", "arguments": {"city": "Oslo"}}<|tool_call_end|>'
        result = self.detector.parse_streaming_increment(text, self.tools)

        # The normal_text should not contain the eot_token
        self.assertNotIn("<|tool_call_end|>", result.normal_text)

    # ==================== Pythonic streaming tests ====================

    def test_streaming_pythonic_split_across_chunks(self):
        """Test streaming with Pythonic tool call split across multiple chunks."""
        self.detector = Lfm2Detector()

        # First chunk: start marker and partial call
        chunk1 = '<|tool_call_start|>[get_weather(city="'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)

        # Should buffer and not emit calls yet
        self.assertEqual(len(result1.calls), 0)

        # Second chunk: complete the call
        chunk2 = 'Munich")]<|tool_call_end|>'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)

        # Now should have the complete tool call
        self.assertEqual(len(result2.calls), 1)
        self.assertEqual(result2.calls[0].name, "get_weather")
        self.assertEqual(json.loads(result2.calls[0].parameters), {"city": "Munich"})

    def test_streaming_pythonic_multiple_calls(self):
        """Test streaming with multiple Pythonic tool calls."""
        self.detector = Lfm2Detector()

        text = '<|tool_call_start|>[get_weather(city="Paris"), search(query="hotels")]<|tool_call_end|>'
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    def test_streaming_tool_index_is_call_ordinal(self):
        """Streamed calls are numbered in emission order. Two calls to one
        tool must not share an index (a client would merge them), in JSON
        form and across separate blocks."""
        self.detector = Lfm2Detector()

        json_block = (
            '<|tool_call_start|>[{"name": "calculator", "arguments": '
            '{"expression": "1+1"}}, {"name": "calculator", "arguments": '
            '{"expression": "2+2"}}]<|tool_call_end|>'
        )
        result1 = self.detector.parse_streaming_increment(json_block, self.tools)
        pythonic_block = '<|tool_call_start|>[search(query="hotels")]<|tool_call_end|>'
        result2 = self.detector.parse_streaming_increment(pythonic_block, self.tools)

        calls = result1.calls + result2.calls
        self.assertEqual(
            [call.name for call in calls], ["calculator", "calculator", "search"]
        )
        self.assertEqual([call.tool_index for call in calls], [0, 1, 2])

    # ==================== recovery tests (dropped-call regressions) ====================

    def test_multiline_string_argument_recovered(self):
        """A raw newline inside a string argument (multi-line shell command)
        is invalid Python, so ast.parse failed and the whole call was
        dropped. The value must round-trip with the newline intact."""
        text = (
            "<|tool_call_start|>[search(query='line one\nline two')]<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "line one\nline two")

    def test_nul_byte_in_string_argument_recovered(self):
        """A NUL byte anywhere makes ast.parse raise ValueError (not
        SyntaxError), so the call was dropped with no recovery path."""
        text = "<|tool_call_start|>[search(query='printf a\x00b')]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "printf a\x00b")

    def test_nested_quotes_recovered(self):
        """Unescaped same-style quotes nested in a shell command
        (sed -n '360,450p') read as string/number juxtaposition, a
        SyntaxError, so the call was dropped even though only one closing
        quote yields parseable text."""
        text = (
            "<|tool_call_start|>[search(query='sed -n '360,450p' f.py')]"
            "<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "sed -n '360,450p' f.py")

    def test_ambiguous_nested_quotes_not_guessed(self):
        """When a later string argument's closing quote is also a plausible
        closer, the nesting is genuinely ambiguous; recovery must NOT guess
        a reading (guards the recovery predicate degrading to greedy)."""
        text = (
            "<|tool_call_start|>[get_weather(city='echo 'hi', unit='celsius')]"
            "<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.calls, [])

    def test_reserved_keyword_parameter_recovered(self):
        """A parameter named after a Python keyword (from=1) is a
        SyntaxError; the call was dropped. The original parameter name must
        be restored in the decoded arguments."""
        text = "<|tool_call_start|>[search(query='M.md', from=1)]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params, {"query": "M.md", "from": 1})

    def test_zero_padded_int_recovered(self):
        """Zero-padded ints (day=07) are a SyntaxError ("leading zeros in
        decimal integer literals"); the call was dropped."""
        text = "<|tool_call_start|>[get_weather(city='NYC', day=07)]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["day"], 7)

    def test_explicit_positive_number(self):
        """An explicitly signed positive number (+7) is UnaryOp(UAdd), which
        only had a USub branch, so the call was dropped."""
        text = "<|tool_call_start|>[search(query='x', limit=+7)]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["limit"], 7)

    def test_set_argument_decoded_as_list(self):
        """A set argument ({'a', 'b'}) raised in _get_parameter_value and
        dropped the call; JSON has no set type so it decodes as a list."""
        text = "<|tool_call_start|>[search(query={'a', 'b'})]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], ["a", "b"])

    def test_constant_fstring_argument(self):
        """A placeholder-free f-string (f'hello') parses as JoinedStr, not
        Constant, and dropped the call although it is a plain string."""
        text = "<|tool_call_start|>[search(query=f'hello')]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["query"], "hello")

    def test_bytes_argument_skips_only_that_call(self):
        """A bytes argument passed _get_parameter_value (it is an
        ast.Constant) and only failed later as TypeError inside json.dumps,
        which escaped the per-call handler and dropped every sibling call in
        the block."""
        text = (
            "<|tool_call_start|>[get_weather(city='SF'), search(query=b'z')]"
            "<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

    def test_non_finite_number_never_emits_invalid_json(self):
        """The literal 1e999 overflows to float inf, and json.dumps rendered
        it as Infinity — parameters that no JSON parser accepts. The call
        must be skipped instead; every emitted parameters string must be
        valid JSON."""
        text = "<|tool_call_start|>[search(query='x', limit=1e999)]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        for call in result.calls:
            json.loads(call.parameters)
        self.assertEqual(result.calls, [])

    def test_kwargs_unpack_merges_dict(self):
        """**-unpacked kwargs were skipped silently, emitting the call with
        arguments missing; a dict literal merges with later-binding-wins
        semantics instead, and non-dict operands reject the call."""
        text = "<|tool_call_start|>[search(**{'query': 'x'}, limit=2)]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params, {"query": "x", "limit": 2})

        bad = "<|tool_call_start|>[search(**[1, 2])]<|tool_call_end|>"
        self.assertEqual(self.detector.detect_and_parse(bad, self.tools).calls, [])

    def test_positional_argument_call_not_silently_corrupted(self):
        """get_weather('Paris', unit='celsius') used to silently drop
        'Paris' and emit a successful call with only {"unit": "celsius"} —
        a wrong execution instead of a visible failure. The call is
        rejected; a keyword-only sibling still comes through."""
        text = (
            "<|tool_call_start|>[search(query='x'), "
            "get_weather('Paris', unit='celsius')]<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")

    def test_good_call_survives_unparsable_block(self):
        """A genuinely ambiguous nested quote makes the whole block a
        SyntaxError, so no call list exists and the parseable sibling died
        with the block, leaving the agent loop with no tool result."""
        text = (
            "<|tool_call_start|>[search(query='ok'), "
            "get_weather(city='x 'y', unit='c')]<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")
        self.assertEqual(json.loads(result.calls[0].parameters), {"query": "ok"})

    def test_swallowing_reading_rejected(self):
        """Closing the broken string late makes the text parse by absorbing
        the sibling call into the argument value, so the tool would run with
        corrupted arguments. Rejecting readings that lose calls leaves the
        correct early close and recovers both calls."""
        text = (
            "<|tool_call_start|>[search(query='x 'y'), "
            "get_weather(city='p 'q')]<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual([c.name for c in result.calls], ["search", "get_weather"])
        self.assertEqual(json.loads(result.calls[0].parameters), {"query": "x 'y"})
        self.assertEqual(json.loads(result.calls[1].parameters), {"city": "p 'q"})

    def test_unrecoverable_block_reports_no_calls(self):
        """Splitting must not fabricate calls: when no segment parses, the
        block yields no tool calls at all."""
        text = (
            "<|tool_call_start|>[search(query='x 'y' 'z), "
            "get_weather(city='p 'q' 'r)]<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.calls, [])

    def test_streaming_recovers_multiline(self):
        """Streaming buffers the block and delegates to detect_and_parse;
        an incremental rewrite of the streaming path would bypass the
        recovery rewrites and re-drop multi-line commands."""
        text = (
            "<|tool_call_start|>[search(query='line one\nline two')]<|tool_call_end|>"
        )
        detector = Lfm2Detector()
        calls = []
        for i in range(0, len(text), 7):
            result = detector.parse_streaming_increment(text[i : i + 7], self.tools)
            calls.extend(result.calls)

        self.assertEqual(len(calls), 1)
        params = json.loads(calls[0].parameters)
        self.assertEqual(params["query"], "line one\nline two")

    def test_reserved_kwarg_suffix_parameter_not_rewritten(self):
        """A parameter literally named in_pyreservedkw_ must survive the
        normal parse path; only recovery-renamed kwargs get restored."""
        text = (
            "<|tool_call_start|>[search(query='x', in_pyreservedkw_=5)]"
            "<|tool_call_end|>"
        )
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params, {"query": "x", "in_pyreservedkw_": 5})

    def test_reserved_kwarg_with_nested_quote_recovered(self):
        """A keyword-named parameter holding a nested-quote command needs
        the rename and requote rewrites to compose."""
        text = "<|tool_call_start|>[search(from='sed -n '1,5p' f.py')]<|tool_call_end|>"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params, {"from": "sed -n '1,5p' f.py"})

    # ==================== structure_info tests ====================

    def test_supports_structural_tag(self):
        """Test that LFM2 does not support structural tags (Pythonic format)."""
        # LFM2 uses Pythonic format which is not JSON-compatible,
        # so structural_tag constrained generation cannot be used
        self.assertFalse(self.detector.supports_structural_tag())

    def test_structure_info(self):
        """Test structure info for constrained generation."""
        info_func = self.detector.structure_info()
        info = info_func("get_weather")

        self.assertEqual(info.begin, "<|tool_call_start|>[get_weather(")
        self.assertEqual(info.end, ")]<|tool_call_end|>")
        self.assertEqual(info.trigger, "<|tool_call_start|>")


class TestCohereCommand4Detector(unittest.TestCase):
    def test_streaming_tool_index_is_call_ordinal(self):
        """Streamed calls are numbered in emission order. Two calls to one
        tool must not share an index (a client would merge them), and the
        numbering continues across action blocks."""
        tools = [
            Tool(
                type="function",
                function=Function(
                    name=name, parameters={"type": "object", "properties": {}}
                ),
            )
            for name in ("get_weather", "search", "calculator")
        ]
        detector = CohereCommand4Detector()

        result1 = detector.parse_streaming_increment(
            '<|START_ACTION|>[{"tool_call_id": "0", "tool_name": "calculator", '
            '"parameters": {"expression": "1+1"}}, {"tool_call_id": "1", '
            '"tool_name": "calculator", "parameters": {"expression": "2+2"}}]'
            "<|END_ACTION|>",
            tools,
        )
        result2 = detector.parse_streaming_increment(
            '<|START_ACTION|>[{"tool_call_id": "2", "tool_name": "search", '
            '"parameters": {"query": "hotels"}}]<|END_ACTION|>',
            tools,
        )

        calls = result1.calls + result2.calls
        self.assertEqual(
            [call.name for call in calls], ["calculator", "calculator", "search"]
        )
        self.assertEqual([call.tool_index for call in calls], [0, 1, 2])


class TestGigaChat3Detector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="manage_user_memory",
                    description="Create, update, or delete a user memory entry.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "content": {
                                "anyOf": [{"type": "string"}, {"type": "null"}],
                                "default": None,
                            },
                            "action": {
                                "type": "string",
                                "enum": ["create", "update", "delete"],
                                "default": "create",
                            },
                            "id": {
                                "anyOf": [
                                    {"type": "string", "format": "uuid"},
                                    {"type": "null"},
                                ],
                                "default": None,
                            },
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = GigaChat3Detector()

    def test_has_tool_call_detects_both_markers(self):
        # Guards both marker forms the regex ORs together; the parser exercises
        # each via detect_and_parse but never the bare predicate.
        self.assertTrue(self.detector.has_tool_call("function call<|role_sep|>\n{}"))
        self.assertTrue(self.detector.has_tool_call("<|function_call|>{}"))
        self.assertFalse(self.detector.has_tool_call("No tool call here"))

    def test_detect_and_parse_no_tool_call(self):
        """Test parsing text without tool calls."""
        text = "How can I help you today?"
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_simple_tool_call(self):
        """Test parsing a simple tool call without content."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory", "arguments": {"action": "create", "id": "preferences"}}'
        result = self.detector.detect_and_parse(text, self.tools)

        # No content before tool call
        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "manage_user_memory")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["id"], "preferences")

    def test_detect_and_parse_parameterless_tool_call(self):
        """Test parsing a tool call with empty arguments."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory", "arguments": {}}'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "manage_user_memory")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params, {})

    def test_detect_and_parse_complex_tool_call(self):
        """Test parsing a tool call with nested objects."""
        text = """<|message_sep|>

function call<|role_sep|>
{"name": "manage_user_memory", "arguments": {"action": "create", "id": "preferences", "content": {"short_answers": true, "hate_emojis": true, "english_ui": false, "russian_math_explanations": true}}}"""

        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "manage_user_memory")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["id"], "preferences")
        self.assertIsInstance(params["content"], dict)
        self.assertEqual(params["content"]["short_answers"], True)
        self.assertEqual(params["content"]["hate_emojis"], True)

    def test_detect_and_parse_with_content_and_eos(self):
        """Test parsing tool call with content and EOS token."""
        text = 'I\'ll remember that.<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory", "arguments": {"action": "create", "id": "test"}}</s>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "I'll remember that.")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "manage_user_memory")

    def test_detect_and_parse_invalid_json(self):
        """Test parsing with invalid JSON in function call."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory", "arguments": {invalid json}}'
        result = self.detector.detect_and_parse(text, self.tools)

        # Should return the full text as content when JSON parsing fails
        self.assertIn("function call", result.normal_text)
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_missing_name(self):
        """Test parsing with missing function name."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"arguments": {"action": "create"}}'
        result = self.detector.detect_and_parse(text, self.tools)

        # Should not extract tool call if name is missing
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_missing_arguments(self):
        """Test parsing with missing arguments field."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory"}'
        result = self.detector.detect_and_parse(text, self.tools)

        # Should not extract tool call if arguments is missing
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_arguments_not_dict(self):
        """Test parsing with arguments that is not a dict."""
        text = '<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "manage_user_memory", "arguments": "string_args"}'
        result = self.detector.detect_and_parse(text, self.tools)

        # Should not extract tool call if arguments is not a dict
        self.assertEqual(len(result.calls), 0)

    def test_streaming_no_tool_call(self):
        """Test streaming text without tool calls."""
        chunks = ["How ", "can ", "I ", "help ", "you?"]

        accumulated_text = ""
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            accumulated_text += result.normal_text

        self.assertEqual(accumulated_text, "How can I help you?")
        self.assertEqual(len(result.calls), 0)

    def test_streaming_simple_tool_call(self):
        """Test streaming a simple tool call."""
        chunks = [
            "<|message_sep|>\n\n",
            "function call",
            "<|role_sep|>\n",
            '{"name": "manage_user_memory", ',
            '"arguments": {"action": "create"',
            ', "id": "preferences"}}',
        ]

        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "manage_user_memory")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["id"], "preferences")

    def test_streaming_with_content_before(self):
        """Test streaming with content before tool call."""
        chunks = [
            "I'll ",
            "help ",
            "you.",
            "<|message_sep|>\n\n",
            "function call",
            "<|role_sep|>\n",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Tokyo"}}',
        ]

        accumulated_text = ""
        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            accumulated_text += result.normal_text

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(accumulated_text, "I'll help you.")
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["city"], "Tokyo")

    def test_streaming_complex_arguments(self):
        """Test streaming with complex nested arguments."""
        chunks = [
            "<|message_sep|>\n\n",
            "functi",
            "on call<|role_sep|>\n",
            '{"name": "manage_user_memory", "arguments": ',
            '{"action": "create", "id": "prefs", ',
            '"content": {"likes": ["short", "clear"], ',
            '"dislikes": ["emojis", "verbose"]}',
            "}}",
        ]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "manage_user_memory")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["content"]["likes"], ["short", "clear"])
        self.assertEqual(params["content"]["dislikes"], ["emojis", "verbose"])

    def test_streaming_with_eos_token(self):
        """Test streaming with EOS token at the end."""
        chunks = [
            "<|message_sep|>\n\n",
            "function c",
            "all<|role_sep|>\n",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Paris"}}',
            "</s>",
        ]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["city"], "Paris")

    def test_streaming_incomplete_json(self):
        """Test streaming with incomplete JSON (no closing brace)."""
        chunks = [
            "<|message_sep|>\n\n",
            "fun",
            "ction call<|role_sep|>\n",
            '{"name": "get_weather", ',
            '"arguments": {"city": "London"',
            # Missing closing braces
        ]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        # Should have name but incomplete parameters
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")
        self.assertTrue(tool_calls_by_index[0]["parameters"].startswith('{"city":'))

    def test_streaming_large_steps(self):
        """Test streaming with large chunks that complete in fewer steps."""
        chunks = [
            "I'll remember that.",
            "<|message_sep|>\n\nfuncti",
            "on call<|role_sep|>\n",
            '{"name": "manage_user_memory", "arguments": {"action": "create", "id": "preferences", "content": {"short_answers": true, "hate_emojis": true, ',
            '"english_ui": false, "russian_math_explanations": true}',
            "}}",
        ]

        accumulated_text = ""
        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            accumulated_text += result.normal_text

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(accumulated_text, "I'll remember that.")
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "manage_user_memory")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["content"]["short_answers"], True)
        self.assertEqual(params["content"]["russian_math_explanations"], True)

    def test_streaming_very_small_chunks(self):
        """Test streaming with very small chunks (character by character)."""
        text = '{"name": "get_weather", "arguments": {"city": "NYC"}}'

        # Split into very small chunks (every 5 characters)
        chunk_size = 5
        chunked_text = [
            text[i : i + chunk_size] for i in range(0, len(text), chunk_size)
        ]
        chunks = [
            "<|message_sep|>\n\n",
            "func",
            "tion call",
            "<|role_sep|>\n",
            *chunked_text,
        ]
        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["city"], "NYC")

    def test_detect_and_parse_function_call_marker_simple_tool_call(self):
        """Test parsing a simple <|function_call|> tool call (GigaChat3.1-style)."""
        text = '<|function_call|>{"name": "manage_user_memory", "arguments": {"action": "create", "id": "preferences"}}'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "manage_user_memory")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["id"], "preferences")

    def test_streaming_function_call_marker_simple_tool_call(self):
        """Test streaming parsing of the <|function_call|> marker form."""
        chunks = [
            "I'll help you.",
            "<|function_call|>",
            '{"name": "manage_user_memory", "arguments": ',
            '{"action": "create", "id": "prefs"}}',
        ]

        accumulated_text = ""
        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            accumulated_text += result.normal_text

            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(accumulated_text, "I'll help you.")
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "manage_user_memory")

        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["action"], "create")
        self.assertEqual(params["id"], "prefs")


class TestGetStructureConstraint(unittest.TestCase):
    """Tests for FunctionCallParser.get_structure_constraint() logic.

    Verifies that detectors supporting structural_tag use it for required/named
    tool_choice, and that the generic json_schema fallback is used otherwise.
    """

    def _make_tools(self, strict=False):
        return [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                    strict=strict,
                ),
            ),
        ]

    def _make_parser(self, parser_name, strict=False):
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        return FunctionCallParser(self._make_tools(strict=strict), parser_name)

    def _constraint_json(self, result):
        return result[1].model_dump_json()

    # --- structural_tag detectors (kimi_k2, deepseekv3, qwen25, etc.) ---

    def test_kimi_required_strict_returns_structural_tag(self):
        import xgrammar as xgr

        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        self.assertIn("<|tool_calls_section_begin|>", self._constraint_json(result))

    def test_kimi_required_no_strict_returns_structural_tag(self):
        """required should use structural_tag even without strict, to preserve native format."""
        import xgrammar as xgr

        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        self.assertIn("<|tool_calls_section_begin|>", self._constraint_json(result))

    def test_kimi_auto_strict_returns_structural_tag(self):
        import xgrammar as xgr

        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("auto")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        serialized = self._constraint_json(result)
        self.assertIn('"type":"triggered_tags"', serialized)
        self.assertIn("<|tool_calls_section_begin|>", serialized)

    def test_kimi_auto_no_strict_returns_none(self):
        """auto without strict should not constrain."""
        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("auto")
        self.assertIsNone(result)

    def test_inkling_auto_constrains_json_after_tool_trigger(self):
        import xgrammar as xgr

        from sglang.srt.parser.inkling_tokenizer import INKLING_SPECIAL_TOKEN_IDS

        parser = self._make_parser("inkling", strict=False)
        result = parser.get_structure_constraint("auto")

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        format_ = result[1].model_dump()["format"]
        self.assertEqual(format_["type"], "token_triggered_tags")
        self.assertEqual(
            format_["trigger_tokens"],
            [INKLING_SPECIAL_TOKEN_IDS["<|content_invoke_tool_json|>"]],
        )
        tag = format_["tags"][0]
        self.assertEqual(
            tag["end"]["token"], INKLING_SPECIAL_TOKEN_IDS["<|end_message|>"]
        )
        schema = tag["content"]["json_schema"]
        self.assertEqual(schema["required"], ["name", "args"])
        self.assertFalse(schema["additionalProperties"])

    def test_kimi_named_tool_choice_returns_structural_tag(self):
        from sglang.srt.entrypoints.openai.protocol import (
            ToolChoice,
            ToolChoiceFuncName,
        )

        parser = self._make_parser("kimi_k2", strict=False)
        tool_choice = ToolChoice(function=ToolChoiceFuncName(name="get_weather"))
        result = parser.get_structure_constraint(tool_choice)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    def test_deepseekv3_required_no_strict_returns_structural_tag(self):
        parser = self._make_parser("deepseekv3", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    def test_qwen25_required_no_strict_returns_structural_tag(self):
        parser = self._make_parser("qwen", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    # --- structural_tag content verification ---

    def test_kimi_structural_tag_has_kimi_tokens(self):
        """Verify structural_tag contains kimi-specific special tokens."""
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn("<|tool_calls_section_begin|>", serialized)
        self.assertIn("functions.get_weather:", serialized)
        self.assertIn('"pattern":"\\\\d+"', serialized)
        self.assertIn("<|tool_call_end|>", serialized)
        self.assertIn("<|tool_calls_section_end|>", serialized)

    def test_kimi_required_no_strict_uses_loose_object_schema(self):
        """Kimi required calls keep non-strict arguments object-shaped but loose."""
        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn('"json_schema":{"type":"object"}', serialized)
        self.assertNotIn('"additionalProperties":false', serialized)
        self.assertNotIn('"properties"', serialized)

    def test_kimi_required_strict_uses_tool_schema(self):
        """With strict, native xgrammar should include the tool's parameter schema."""
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn('"properties"', serialized)
        self.assertIn('"city"', serialized)

    # --- reasoning-prefix ownership ---

    def test_default_thinking_mode_is_false(self):
        """Default must be False so callers don't silently get a reasoning
        prefix added to their grammar (only relevant for detectors routed
        through the xgrammar builtin)."""
        import inspect

        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        sig = inspect.signature(FunctionCallParser.get_structure_constraint)
        self.assertIs(sig.parameters["thinking_mode"].default, False)


class TestQwen25Detector(unittest.TestCase):
    """Test Qwen25Detector streaming and non-streaming multi-tool-call parsing."""

    def setUp(self):
        from sglang.srt.function_call.qwen25_detector import Qwen25Detector

        self.detector = Qwen25Detector()
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_current_weather",
                    description="Get the current weather in a given location",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "The city name",
                            },
                            "state": {
                                "type": "string",
                                "description": "Two-letter state abbreviation",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city", "state", "unit"],
                    },
                ),
            ),
        ]

    # -- Non-streaming tests --

    def test_detect_and_parse_multiple_tool_calls(self):
        text = (
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "Baltimore", "state": "MD", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "Minneapolis", "state": "MN", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "Los Angeles", "state": "CA", "unit": "fahrenheit"}}\n</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 4)
        cities = [json.loads(c.parameters)["city"] for c in result.calls]
        self.assertEqual(cities, ["NYC", "Baltimore", "Minneapolis", "Los Angeles"])

    def test_detect_and_parse_with_normal_text_prefix(self):
        text = (
            "Sure, let me check the weather.\n"
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "NYC", "state": "NY", "unit": "celsius"}}\n</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertIn("let me check", result.normal_text)

    # -- Streaming tests --

    def _collect_streaming_tool_calls(self, chunks):
        """Helper: feed chunks through streaming parser and collect tool calls by index."""
        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }
                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )
        return tool_calls_by_index

    def test_streaming_multiple_tool_calls(self):
        """Core regression test: multiple tool calls must all be parsed in streaming mode."""
        chunks = [
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}',
            "\n</tool_call>\n",
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "Baltimore", "state": "MD", "unit": "fahrenheit"}}',
            "\n</tool_call>\n",
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "LA", "state": "CA", "unit": "fahrenheit"}}',
            "\n</tool_call>",
        ]
        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 3, f"Expected 3 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "Baltimore", "LA"])

    def test_streaming_multiple_tool_calls_fused_chunks(self):
        """Test when separator and next bot_token arrive in a single chunk."""
        chunks = [
            '<tool_call>\n{"name": "get_current_weather", "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}',
            '\n</tool_call>\n<tool_call>\n{"name": "get_current_weather",',
            ' "arguments": {"city": "LA", "state": "CA", "unit": "fahrenheit"}}',
            "\n</tool_call>",
        ]
        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 2, f"Expected 2 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "LA"])

    def test_streaming_multiple_tool_calls_char_by_char_separator(self):
        """Test when the separator between tool calls arrives character by character."""
        call1 = '{"name": "get_current_weather", "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}'
        call2 = '{"name": "get_current_weather", "arguments": {"city": "LA", "state": "CA", "unit": "celsius"}}'
        separator = "\n</tool_call>\n<tool_call>\n"

        chunks = ["<tool_call>\n", call1]
        for ch in separator:
            chunks.append(ch)
        chunks.append(call2)
        chunks.append("\n</tool_call>")

        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 2, f"Expected 2 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "LA"])

    def test_finish_releases_held_back_end_token_prefix(self):
        """Text held back as a possible end-token prefix is released at stream end."""
        text = "Close the tag with </"
        streamed = self.detector.parse_streaming_increment(text, self.tools).normal_text
        streamed += self.detector.finish(self.tools).normal_text
        self.assertEqual(streamed, text)


class TestGemma4Detector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                ),
            )
        ]
        self.detector = Gemma4Detector()

    def test_detect_and_parse(self):
        text = 'Some text before <|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}<tool_call|>'
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "Some text before ")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "Tokyo")

    def test_parse_streaming_increment(self):
        chunks = [
            "Some text ",
            "before <|tool",
            "_call>call:get_we",
            "ather{location:<|",  # codespell:ignore
            '"|>Tokyo<|"|>}<tool_',
            "call|> after",
        ]

        all_results = []
        for chunk in chunks:
            res = self.detector.parse_streaming_increment(chunk, self.tools)
            all_results.append(res)

        combined_normal_text = "".join(r.normal_text for r in all_results)
        self.assertEqual(combined_normal_text, "Some text before  after")

        found_name = False
        found_params = False
        for res in all_results:
            for call in res.calls:
                if call.name == "get_weather":
                    found_name = True
                if call.parameters:
                    params = json.loads(call.parameters)
                    if params == {"location": "Tokyo"}:
                        found_params = True

        self.assertTrue(found_name)
        self.assertTrue(found_params)

    def test_nested_array_streaming(self):
        # Additional coverage for complex structure
        chunks = [
            '<|tool_call>call:get_weather{location:<|"',
            '|>New York<|"|>,nested:[1, 2, {inner:<|"|>',
            'val<|"|>}]}<tool_call|>',
        ]

        all_results = []
        for chunk in chunks:
            res = self.detector.parse_streaming_increment(chunk, self.tools)
            all_results.append(res)

        found_params = False
        for res in all_results:
            for call in res.calls:
                if call.parameters:
                    params = json.loads(call.parameters)
                    if "location" in params and params["location"] == "New York":
                        if "nested" in params and params["nested"] == [
                            1,
                            2,
                            {"inner": "val"},
                        ]:
                            found_params = True

        self.assertTrue(found_params)

    def test_detect_and_parse_no_tool_call(self):
        text = "This is plain text without any tool calls."
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(len(result.calls), 0)

    def test_detect_and_parse_unknown_tool_index(self):
        text = '<|tool_call>call:unknown_func{arg:<|"|>val<|"|>}<tool_call|>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].tool_index, -1)

    def test_detect_and_parse_nested_object(self):
        text = '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>,details:{temp:25,unit:<|"|>celsius<|"|>}}<tool_call|>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "Tokyo")
        self.assertIsInstance(params["details"], dict)
        self.assertEqual(params["details"]["temp"], 25)
        self.assertEqual(params["details"]["unit"], "celsius")

    def test_detect_and_parse_multiple_calls(self):
        extra_tools = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {"timezone": {"type": "string"}},
                    },
                ),
            )
        ]
        text = (
            'Some text <|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}<tool_call|>'
            'More text <|tool_call>call:get_time{timezone:<|"|>UTC<|"|>}<tool_call|>Done.'
        )
        result = self.detector.detect_and_parse(text, extra_tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "get_time")
        self.assertEqual(result.normal_text, "Some text More text Done.")

    def test_detect_and_parse_drops_call_cut_off_by_max_tokens(self):
        complete = '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}<tool_call|>'
        cut_off = '<|tool_call>call:get_weather{location:<|"|>Par'
        for text, expected_calls in [
            ("Sure. " + cut_off, 0),
            ("Sure. <|tool_call>call:get_we", 0),
            ("Sure. " + complete + cut_off, 1),
        ]:
            with self.subTest(text=text):
                result = self.detector.detect_and_parse(text, self.tools)
                self.assertEqual(result.normal_text, "Sure. ")
                self.assertEqual(len(result.calls), expected_calls)

    def test_detect_and_parse_keeps_unclosed_call_with_complete_arguments(self):
        for text, expected_name, expected_args in [
            (
                '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}',
                "get_weather",
                {"location": "Tokyo"},
            ),
            ("<|tool_call>\ncall:get_time{}", "get_time", {}),
        ]:
            with self.subTest(text=text):
                result = self.detector.detect_and_parse(text, self.tools)
                self.assertEqual(result.normal_text, "")
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].name, expected_name)
                self.assertEqual(json.loads(result.calls[0].parameters), expected_args)

    def test_parse_gemma4_args_empty(self):
        self.assertEqual(_parse_gemma4_args(""), {})
        self.assertEqual(_parse_gemma4_args("   "), {})

    def test_parse_gemma4_args_booleans(self):
        result = _parse_gemma4_args("flag:true,other:false")
        self.assertIs(result["flag"], True)
        self.assertIs(result["other"], False)

    def test_parse_gemma4_args_string_with_colon(self):
        result = _parse_gemma4_args('url:<|"|>http://example.com<|"|>')
        self.assertEqual(result["url"], "http://example.com")

    def test_parse_gemma4_args_nested_object(self):
        result = _parse_gemma4_args('outer:{inner:<|"|>val<|"|>,num:5}')
        self.assertIsInstance(result["outer"], dict)
        self.assertEqual(result["outer"]["inner"], "val")
        self.assertEqual(result["outer"]["num"], 5)

    def test_parse_gemma4_array_mixed_types(self):
        result = _parse_gemma4_array('<|"|>hello<|"|>, 42, true, {key:<|"|>val<|"|>}')
        self.assertEqual(result[0], "hello")
        self.assertEqual(result[1], 42)
        self.assertIs(result[2], True)
        self.assertIsInstance(result[3], dict)
        self.assertEqual(result[3]["key"], "val")

    def test_parse_gemma4_value_types(self):
        self.assertIs(_parse_gemma4_value("true"), True)
        self.assertIs(_parse_gemma4_value("false"), False)
        self.assertEqual(_parse_gemma4_value("42"), 42)
        self.assertAlmostEqual(_parse_gemma4_value("3.14"), 3.14)
        self.assertEqual(_parse_gemma4_value("hello"), "hello")
        self.assertEqual(_parse_gemma4_value(""), "")

    def _collect_streaming(self, chunks):
        """Helper: feed chunks and collect normal text + tool calls by index."""
        normal_text = ""
        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            normal_text += result.normal_text
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }
                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )
        return normal_text, tool_calls_by_index

    def test_null_and_exponent_values_round_trip(self):
        """The Gemma 4 chat template renders None as null and small or large
        floats in exponent form; both used to come back as JSON strings."""
        text = (
            "<|tool_call>call:calculate{exact:true,limit:null,tolerance:1e-05,"
            "values:[0,-0.5,1E+21,null],x:-3,y:2.5}<tool_call|>"
        )
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="calculate", parameters={"type": "object", "properties": {}}
                ),
            )
        ]
        expected = {
            "exact": True,
            "limit": None,
            "tolerance": 1e-05,
            "values": [0, -0.5, 1e21, None],
            "x": -3,
            "y": 2.5,
        }

        result = self.detector.detect_and_parse(text, tools)
        self.assertEqual(json.loads(result.calls[0].parameters), expected)

        streamed = Gemma4Detector().parse_streaming_increment(text, tools)
        self.assertEqual(
            json.loads("".join(call.parameters for call in streamed.calls)), expected
        )

    def test_stream_end_flushes_partial_opening_marker(self):
        """A literal suffix held as a possible marker must reach the client."""
        parser = FunctionCallParser(self.tools, "gemma4")
        self.assertEqual(parser.parse_stream_chunk("Hello <|tool_"), ("Hello ", []))

        segments = parser.parse_stream_segments("", finished=True)
        self.assertEqual("".join(text for text, _ in segments), "<|tool_")
        self.assertFalse(any(calls for _, calls in segments))
        self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_stream_end_does_not_emit_truncated_tool_markup_as_text(self):
        parser = FunctionCallParser(self.tools, "gemma4")
        text, calls = parser.parse_stream_chunk(
            "Hello <|tool_call>call:get_weather{location:"
        )
        self.assertEqual(text, "Hello ")
        self.assertEqual([call.name for call in calls], ["get_weather"])
        self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_non_numeric_bare_values_stay_strings(self):
        """Words containing "e" and spellings float() accepts must not become
        numbers, and overflow must not serialize as the invalid token Infinity."""
        for value in ("e5", "true_value", "nan", "inf", "Infinity", "1e999", "1_0e2"):
            self.assertEqual(_parse_gemma4_value(value), value)

        text = "<|tool_call>call:get_weather{location:1e999}<tool_call|>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.calls[0].parameters, '{"location": "1e999"}')

    def test_streaming_multiple_tool_calls(self):
        """Test streaming with two consecutive tool calls."""
        extra_tools = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {"timezone": {"type": "string"}},
                    },
                ),
            )
        ]
        chunks = [
            '<|tool_call>call:get_weather{location:<|"|>',
            'Tokyo<|"|>}<tool_call|>',
            ' <|tool_call>call:get_time{timezone:<|"|>',
            'UTC<|"|>}<tool_call|>',
        ]
        normal_text = ""
        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, extra_tools)
            normal_text += result.normal_text
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }
                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(len(tool_calls_by_index), 2)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")
        self.assertEqual(tool_calls_by_index[1]["name"], "get_time")
        params0 = json.loads(tool_calls_by_index[0]["parameters"])
        params1 = json.loads(tool_calls_by_index[1]["parameters"])
        self.assertEqual(params0["location"], "Tokyo")
        self.assertEqual(params1["timezone"], "UTC")

    def test_streaming_repeated_tool_calls_use_call_indices(self):
        """Repeated calls must reconstruct as separate calls in the client."""
        chunks = [
            "<|tool_call>call:get_weather{",
            'location:<|"|>Tokyo<|"|>}<tool_call|>',
            "<|tool_call>call:get_weather{",
            'location:<|"|>Paris<|"|>}<tool_call|>',
        ]

        normal_text, tool_calls = self._collect_streaming(chunks)

        self.assertEqual(normal_text, "")
        self.assertEqual(list(tool_calls), [0, 1])
        for index, location in enumerate(("Tokyo", "Paris")):
            self.assertEqual(tool_calls[index]["name"], "get_weather")
            self.assertEqual(
                json.loads(tool_calls[index]["parameters"]), {"location": location}
            )

    def test_streaming_very_small_chunks(self):
        """Test streaming with character-by-character chunks."""
        full_text = '<|tool_call>call:get_weather{location:<|"|>Rome<|"|>}<tool_call|>'
        chunks = list(full_text)

        normal_text, tool_calls = self._collect_streaming(chunks)

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        params = json.loads(tool_calls[0]["parameters"])
        self.assertEqual(params["location"], "Rome")

    def test_streaming_empty_args(self):
        """Test streaming a tool call with no arguments."""
        chunks = ["<|tool_call>call:get_weather{}", "<tool_call|>"]
        normal_text, tool_calls = self._collect_streaming(chunks)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")

    def test_streaming_text_between_tool_calls(self):
        """Test streaming with normal text interleaved between two different tool calls."""
        extra_tools = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {"timezone": {"type": "string"}},
                    },
                ),
            )
        ]
        chunks = [
            "Hello! ",
            '<|tool_call>call:get_weather{location:<|"|>Paris<|"|>}<tool_call|>',
            " Let me also check ",
            '<|tool_call>call:get_time{timezone:<|"|>UTC<|"|>}<tool_call|>',
        ]
        normal_text = ""
        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, extra_tools)
            normal_text += result.normal_text
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }
                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )
        self.assertIn("Hello!", normal_text)
        self.assertIn("Let me also check", normal_text)
        self.assertEqual(len(tool_calls_by_index), 2)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_weather")
        self.assertEqual(tool_calls_by_index[1]["name"], "get_time")
        params0 = json.loads(tool_calls_by_index[0]["parameters"])
        params1 = json.loads(tool_calls_by_index[1]["parameters"])
        self.assertEqual(params0["location"], "Paris")
        self.assertEqual(params1["timezone"], "UTC")


class TestGetSchemaProperties(unittest.TestCase):
    def test_flat_properties(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        self.assertEqual(get_schema_properties(schema), {"a": {"type": "string"}})

    def test_top_level_combinators(self):
        schema = {
            "type": "object",
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "acme"},
                        "payload": {"type": "object"},
                    },
                },
                {"type": "object", "properties": {"kind": {"const": "other"}}},
            ],
        }
        # duplicate keys resolve to the first branch that declares them
        self.assertEqual(
            get_schema_properties(schema),
            {"kind": {"const": "acme"}, "payload": {"type": "object"}},
        )

    def test_anyof_allof_and_nesting(self):
        anyof = {
            "anyOf": [{"properties": {"x": {"type": "integer"}}}, {"type": "null"}]
        }
        self.assertEqual(get_schema_properties(anyof), {"x": {"type": "integer"}})
        allof = {
            "allOf": [
                {"oneOf": [{"properties": {"y": {"type": "boolean"}}}]},
                {"properties": {"z": {"type": "string"}}},
            ]
        }
        self.assertEqual(
            get_schema_properties(allof),
            {"y": {"type": "boolean"}, "z": {"type": "string"}},
        )

    def test_non_dict_and_missing(self):
        self.assertEqual(get_schema_properties(None), {})
        self.assertEqual(
            get_schema_properties(
                {"type": "object"},
            ),
            {},
        )
        self.assertEqual(get_schema_properties({"oneOf": "not-a-list"}), {})


class TestTopLevelCompositeToolSchema(unittest.TestCase):
    """Parsers must resolve argument types when tool ``parameters`` declares
    its properties under a top-level anyOf/oneOf/allOf instead of directly."""

    def setUp(self):
        self.oneof_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "kind": {"const": "acme"},
                                    "payload": {
                                        "type": "object",
                                        "properties": {
                                            "value": {"type": "string"},
                                        },
                                        "required": ["value"],
                                    },
                                },
                                "required": ["kind", "payload"],
                            },
                            {
                                "type": "object",
                                "properties": {"kind": {"const": "other"}},
                                "required": ["kind"],
                            },
                        ],
                    },
                ),
            ),
        ]
        self.flat_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "payload": {
                                "type": "object",
                                "properties": {"value": {"type": "string"}},
                                "required": ["value"],
                            },
                        },
                        "required": ["kind", "payload"],
                    },
                ),
            ),
        ]
        self.glm47_text = (
            "<tool_call>acme"
            "<arg_key>kind</arg_key><arg_value>acme</arg_value>"
            "<arg_key>payload</arg_key>"
            '<arg_value>{"value": "hello"}</arg_value>'
            "</tool_call>"
        )
        self.glm4_text = (
            "<tool_call>acme\n"
            "<arg_key>kind</arg_key>\n<arg_value>acme</arg_value>\n"
            "<arg_key>payload</arg_key>\n"
            '<arg_value>{"value": "hello"}</arg_value>\n'
            "</tool_call>"
        )
        self.qwen_text = (
            "<tool_call><function=acme>"
            "<parameter=kind>acme</parameter>"
            '<parameter=payload>{"value": "hello"}</parameter>'
            "</function></tool_call>"
        )
        self.expected = {"kind": "acme", "payload": {"value": "hello"}}

    def _stream_arguments(self, detector, text, tools, chunk_size=8):
        name = None
        arguments = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i : i + chunk_size], tools)
            for call in result.calls:
                if call.name:
                    name = call.name
                arguments += call.parameters
        return name, arguments

    def test_glm47_streaming(self):
        detector = Glm47MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm47_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm47_streaming_object_argument_closes_outer_brace(self):
        detector = Glm47MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm47_text, self.flat_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm4_streaming(self):
        detector = Glm4MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm4_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm4_streaming_object_argument_closes_outer_brace(self):
        detector = Glm4MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm4_text, self.flat_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_qwen3_coder_detect_and_parse(self):
        detector = Qwen3CoderDetector()
        result = detector.detect_and_parse(self.qwen_text, self.oneof_tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(json.loads(result.calls[0].parameters), self.expected)

    def test_qwen3_coder_streaming(self):
        detector = Qwen3CoderDetector()
        name, arguments = self._stream_arguments(
            detector, self.qwen_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)


class TestMuseSparkFunctionCallParser(CustomTestCase):
    # Contract: meta-models/Muse-Spark-open-816B-A42B-NVFP4 at
    # 7ea492f704b13336c1f7dab909c70d9e4a8beabc, tokenizer_config.json's
    # response_template and chat_template.jinja. No checkpoint download needed.
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(name=name, parameters={"type": "object"}),
            )
            for name in ("report", "weather.lookup")
        ]

    def _assert_parses(self, text, expected_content, expected_calls):
        parser = FunctionCallParser(self.tools, "muse")
        content, calls = parser.parse_non_stream(text)
        self.assertEqual(content, expected_content)
        self.assertEqual(
            [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls],
            expected_calls,
        )
        for size in (1, 7, len(text)):
            with self.subTest(chunk_size=size):
                parser = FunctionCallParser(self.tools, "muse")
                content, calls = "", []
                for i in range(0, len(text), size):
                    delta, items = parser.parse_stream_chunk(text[i : i + size])
                    content += delta
                    calls.extend(items)
                delta, items = parser.parse_stream_end()
                content += delta
                calls.extend(items)
                self.assertEqual(content, expected_content)
                self.assertEqual(
                    [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls],
                    expected_calls,
                )
                self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_atem_parameter_types_and_multiline_strings(self):
        # JSON values decode; non-JSON text must retain whitespace and Unicode.
        text = (
            ' to=report<|message|><atem:function_calls><atem:invoke name="report">'
            '<atem:parameter name="text">  café\n"quoted"\n</atem:parameter>'
            '<atem:parameter name="quoted">"hello"</atem:parameter>'
            '<atem:parameter name="count">42</atem:parameter>'
            '<atem:parameter name="ratio">1.5</atem:parameter>'
            '<atem:parameter name="enabled">true</atem:parameter>'
            '<atem:parameter name="disabled">false</atem:parameter>'
            '<atem:parameter name="missing">null</atem:parameter>'
            '<atem:parameter name="object">{"a": [1, false]}</atem:parameter>'
            '<atem:parameter name="array">[1, "two", null]</atem:parameter>'
            '<atem:parameter name="empty"></atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        self._assert_parses(
            text,
            "",
            [
                (
                    0,
                    "report",
                    {
                        "text": '  café\n"quoted"\n',
                        "quoted": "hello",
                        "count": 42,
                        "ratio": 1.5,
                        "enabled": True,
                        "disabled": False,
                        "missing": None,
                        "object": {"a": [1, False]},
                        "array": [1, "two", None],
                        "empty": "",
                    },
                )
            ],
        )

    def test_parallel_calls_use_separate_messages_and_keep_namespaces(self):
        # The checkpoint template emits one invocation per assistant message.
        text = (
            " to=commentary<|message|>Checking.<|eom|>"
            "<|start|>assistant to=report<|message|>"
            '<atem:function_calls><atem:invoke name="report">'
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=weather.lookup<|message|>"
            '<atem:function_calls><atem:invoke name="weather.lookup">'
            '<atem:parameter name="city">Paris</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>Done.<|eot|>"
        )
        self._assert_parses(
            text,
            "Checking.Done.",
            [(0, "report", {}), (1, "weather.lookup", {"city": "Paris"})],
        )

    def test_quoted_atem_in_non_tool_channels_is_not_executed(self):
        quoted = (
            '<atem:function_calls><atem:invoke name="report">'
            "</atem:invoke></atem:function_calls>"
        )
        for recipient in ("self", "user", "commentary"):
            with self.subTest(recipient=recipient):
                self._assert_parses(
                    f" to={recipient}<|message|>{quoted}<|eom|>", quoted, []
                )

    def test_truncated_invocation_does_not_fabricate_a_call(self):
        self._assert_parses(
            ' to=report<|message|><atem:function_calls><atem:invoke name="report">'
            '<atem:parameter name="count">42</atem:parameter>',
            "",
            [],
        )

    def test_reasoning_to_tool_pipeline_preserves_channel_boundaries(self):
        quoted = '<atem:invoke name="report"></atem:invoke>'
        text = (
            f" to=self<|message|>Do not execute {quoted}.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            "<|start|>assistant to=report<|message|>"
            '<atem:function_calls><atem:invoke name="report">'
            '<atem:parameter name="count">42</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eom|>"
            f"<|start|>assistant to=user<|message|>Example: {quoted}<|eot|>"
        )
        expected = (
            f"Do not execute {quoted}.",
            f"Checking.Example: {quoted}",
            [(0, "report", {"count": 42})],
        )
        rp = ReasoningParser("muse", tool_call_parser_active=True)
        reasoning, remainder = rp.parse_non_stream(text)
        content, calls = FunctionCallParser(self.tools, "muse").parse_non_stream(
            remainder
        )
        self.assertEqual(
            (
                reasoning,
                content,
                [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls],
            ),
            expected,
        )
        # Every possible two-chunk split, including inside headers and ATEM tags.
        for split in range(1, len(text)):
            with self.subTest(split=split):
                rp = ReasoningParser("muse", tool_call_parser_active=True)
                fp = FunctionCallParser(self.tools, "muse")
                reasoning, content, calls = "", "", []
                for chunk in (text[:split], text[split:]):
                    thought, remainder = rp.parse_stream_chunk(chunk)
                    reasoning += thought
                    delta, items = fp.parse_stream_chunk(remainder)
                    content += delta
                    calls.extend(items)
                thought, remainder = rp.parse_stream_end()
                reasoning += thought
                delta, items = fp.parse_stream_chunk(remainder)
                content += delta
                calls.extend(items)
                delta, items = fp.parse_stream_end()
                content += delta
                calls.extend(items)
                self.assertEqual(
                    (
                        reasoning,
                        content,
                        [
                            (c.tool_index, c.name, json.loads(c.parameters))
                            for c in calls
                        ],
                    ),
                    expected,
                )


class TestStreamChunkOrder(unittest.TestCase):
    """Text and calls streamed in one chunk keep their generation order."""

    def setUp(self):
        tool = Tool(
            type="function",
            function=Function(
                name="get_weather",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            ),
        )
        self.parser = FunctionCallParser(tools=[tool], tool_call_parser="glm47")

    @staticmethod
    def _call(city):
        return (
            "<tool_call>get_weather<arg_key>city</arg_key>"
            f"<arg_value>{city}</arg_value></tool_call>"
        )

    def _segments(self, chunk):
        """Each segment as (text, names, arguments)."""
        return [
            (
                text,
                [c.name for c in calls if c.name],
                json.loads("".join(c.parameters for c in calls)) if calls else None,
            )
            for text, calls in self.parser.parse_stream_segments(chunk)
        ]

    def test_calls_split_by_text_all_come_in_their_chunk(self):
        chunk = "Sure." + self._call("Paris") + " Mid " + self._call("Rome") + " End"
        self.assertEqual(
            self._segments(chunk),
            [
                ("Sure.", ["get_weather"], {"city": "Paris"}),
                (" Mid ", ["get_weather"], {"city": "Rome"}),
                (" End", [], None),
            ],
        )


class TestToolCallParserNames(unittest.TestCase):
    def test_matches_registry(self):
        # `server_args` builds the --tool-call-parser choices from this list to
        # keep the registry, and its dependencies, out of argument parsing.
        self.assertEqual(
            sorted(TOOL_CALL_PARSER_NAMES),
            sorted(FunctionCallParser.ToolCallParserEnum),
        )


class TestRemovedToolCallParser(unittest.TestCase):
    def test_removed_name_names_its_replacement(self):
        with self.assertRaisesRegex(
            ValueError, "qwen25 was removed in SGLang 1.0; use qwen"
        ):
            FunctionCallParser([], "qwen25")


if __name__ == "__main__":
    unittest.main()
