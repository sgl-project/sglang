"""Unit tests for srt/parser/reasoning_parser.py"""

import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.openai.protocol import ChatCompletionMessageContentTextPart
from sglang.srt.parser.reasoning_parser import (
    Apertus2509Detector,
    BaseReasoningFormatDetector,
    CohereCommand4Detector,
    DeepSeekR1Detector,
    DeepSeekV4Detector,
    Gemma4Detector,
    Glm45Detector,
    GraniteThinkingDetector,
    InklingDetector,
    KimiDetector,
    Ling3Detector,
    MistralDetector,
    Nemotron3Detector,
    Qwen3Detector,
    Qwen4ReasoningDetector,
    ReasoningParser,
    Step5Detector,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBaseReasoningFormatDetector(CustomTestCase):
    def setUp(self):
        self.detector = BaseReasoningFormatDetector(
            think_start_token="<think>",
            think_end_token="</think>",
            force_reasoning=False,
            stream_reasoning=True,
        )

    def test_detect_and_parse_normal_text(self):
        """Test parsing normal text without reasoning."""
        text = "This is normal text"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_detect_and_parse_with_start_token(self):
        """Test parsing text starting with think token."""
        text = "<think>This is reasoning"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "")

    def test_detect_and_parse_complete_reasoning(self):
        """Test parsing complete reasoning block."""
        text = "<think>This is reasoning</think>This is normal"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "This is normal")

    def test_detect_and_parse_force_reasoning(self):
        """Test forced reasoning mode."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", force_reasoning=True
        )
        text = "This should be reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This should be reasoning")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_normal(self):
        """Test streaming parse of normal text."""
        result = self.detector.parse_streaming_increment("Hello world")
        self.assertEqual(result.normal_text, "Hello world")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_partial_token(self):
        """Test streaming parse with partial token."""
        # Test partial start token
        result = self.detector.parse_streaming_increment("<thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

        # Reset detector and test partial end token when in reasoning mode
        detector = BaseReasoningFormatDetector("<think>", "</think>")
        detector._in_reasoning = True
        result = detector.parse_streaming_increment("</thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_complete_start(self):
        """Test streaming parse with complete start token."""
        result = self.detector.parse_streaming_increment("<think>")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(self.detector._in_reasoning)
        self.assertTrue(self.detector.stripped_think_start)

    def test_parse_streaming_increment_reasoning_content(self):
        """Test streaming parse of reasoning content."""
        # First add start token
        self.detector.parse_streaming_increment("<think>")

        # Then add reasoning content
        result = self.detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "reasoning content")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_end_token(self):
        """Test streaming parse with end token."""
        # Start reasoning mode
        self.detector.parse_streaming_increment("<think>")
        self.detector.parse_streaming_increment("reasoning")

        # End reasoning - the reasoning content accumulated in previous calls is cleared when end token is found
        result = self.detector.parse_streaming_increment("</think>normal text")
        self.assertEqual(result.reasoning_text, "")  # Buffer cleared, returns empty
        self.assertEqual(result.normal_text, "normal text")
        self.assertFalse(self.detector._in_reasoning)

    def test_parse_streaming_increment_no_stream_reasoning(self):
        """Test streaming parse without streaming reasoning."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=False
        )

        # Start reasoning mode
        detector.parse_streaming_increment("<think>")

        # Add reasoning content - should not return content
        result = detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_mixed_content(self):
        """Test streaming parse with mixed content in one chunk."""
        result = self.detector.parse_streaming_increment(
            "<think>reasoning</think>normal"
        )
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "normal")

    def test_finish_flushes_truncated_reasoning_no_stream_reasoning(self):
        """Bug regression: with stream_reasoning=False the base detector buffers
        the whole thinking block and only emits it on </think>. A stream cut
        short (e.g. max_tokens) before </think> left the trace stuck in _buffer,
        and finish() dropped it. finish() must now emit it as reasoning, with the
        opening think token stripped, matching the non-streaming path."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=False
        )
        detector.parse_streaming_increment("<think>")
        self.assertEqual(
            detector.parse_streaming_increment("half a thought").reasoning_text, ""
        )
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "half a thought")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op (no duplicate flush).
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")

    def test_finish_flushes_partial_end_tag_when_streaming_reasoning(self):
        """With stream_reasoning=True everything in _buffer at the end of the
        stream is a trailing slice that was held back precisely because it could
        still have grown into `</think>`, so it was never emitted. Since the
        stream ended it never became a token, and dropping it would lose content
        whose only crime is looking like the start of one -- reasoning ending in
        a literal `<` is the common case. Flushing matches stream_reasoning=False
        and the non-streaming path, which both keep it."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=True
        )
        self.assertEqual(
            detector.parse_streaming_increment("<think>thought").reasoning_text,
            "thought",
        )
        self.assertEqual(detector.parse_streaming_increment("</thi").reasoning_text, "")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "</thi")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op.
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")


class TestDeepSeekR1Detector(CustomTestCase):
    def setUp(self):
        self.detector = DeepSeekR1Detector()

    def test_detect_and_parse_with_end_token(self):
        """Test parsing with end token."""
        text = "I think this is the answer</think>The final answer is 42."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "I think this is the answer")
        self.assertEqual(result.normal_text, "The final answer is 42.")

    def test_detect_and_parse_with_start_token(self):
        """Test parsing deepseek-ai/DeepSeek-R1-0528 format, which generates the <think> token."""
        text = "<think>I need to think about this.</think>The answer is 42."
        result = self.detector.detect_and_parse(text)
        # Should be treated as reasoning because force_reasoning=True
        self.assertEqual(result.reasoning_text, "I need to think about this.")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_finish_flushes_truncated_forced_reasoning(self):
        """Bug regression: DeepSeek-R1 forces reasoning without a <think> start
        token, so the whole output is reasoning until </think>. With
        stream_reasoning=False a stream cut before </think> buffered the trace;
        finish() must flush it as reasoning instead of dropping it."""
        detector = DeepSeekR1Detector(stream_reasoning=False)
        self.assertEqual(
            detector.parse_streaming_increment(
                "reasoning with no end token"
            ).reasoning_text,
            "",
        )
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "reasoning with no end token")
        self.assertEqual(end.normal_text, "")


class TestQwen3Detector(CustomTestCase):
    def setUp(self):
        self.detector = Qwen3Detector()

    def test_detect_and_parse_without_thinking(self):
        """Test parsing without thinking (enable_thinking=False case)."""
        text = "Direct answer without thinking."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")


class TestDeepSeekV4Detector(CustomTestCase):
    def test_strict_thinking_excludes_deepseek_control_tokens(self):
        detector = ReasoningParser(model_type="deepseek-v4").detector
        self.assertIsInstance(detector, DeepSeekV4Detector)
        self.assertEqual(
            detector.think_excluded_tokens,
            ["<｜end▁of▁sentence｜>", "｜DSML｜"],
        )

    def test_thinking_stays_explicit_opt_in(self):
        detector = ReasoningParser(model_type="deepseek-v4").detector
        self.assertEqual(detector.reasoning_default, "explicit_thinking")
        self.assertTrue(detector.thinks_internally)


class TestInklingDetector(CustomTestCase):
    def test_streaming_routes_blocks_across_all_string_boundaries(self):
        detector = InklingDetector()
        source = (
            "<|message_model|><|content_thinking|>think<|end_message|>"
            "<|message_model|><|content_text|>answer<|end_message|>"
            "<|content_model_end_sampling|>"
        )
        reasoning = ""
        content = ""
        for char in source:
            result = detector.parse_streaming_increment(char)
            reasoning += result.reasoning_text
            content += result.normal_text
        self.assertEqual(reasoning, "think")
        self.assertEqual(content, "answer")

    def test_tool_header_is_preserved_for_the_tool_parser(self):
        detector = InklingDetector()
        source = (
            "<|message_model|>weather<|content_invoke_tool_json|>"
            '{"name":"weather","args":{"city":"SF"}}<|end_message|>'
        )
        content = ""
        for char in source:
            content += detector.parse_streaming_increment(char).normal_text
        self.assertEqual(content, source)

    def test_raw_text_tool_framing_is_preserved_for_the_tool_parser(self):
        """The headerless <|content_invoke_tool_text|> block must survive into
        content so the tool-call detector can surface it, rather than being
        swallowed as header data."""
        detector = InklingDetector()
        source = "<|message_model|><|content_invoke_tool_text|>search<|end_message|>"
        result = detector.detect_and_parse(source)
        self.assertIn("<|content_invoke_tool_text|>", result.normal_text)
        self.assertIn("search", result.normal_text)
        self.assertEqual(result.reasoning_text, "")

    def test_quoted_message_model_token_inside_content_is_preserved(self):
        """Bug regression: the header branch flipped to header state on ANY
        <|message_model|> occurrence, so a literal token the model wrote
        inside a content block (e.g. quoting the protocol) silently swallowed
        all payload text up to the next control token."""
        detector = InklingDetector()
        source = (
            "<|message_model|><|content_text|>Header token: <|message_model|>"
            " then more text<|end_message|>"
        )
        result = detector.detect_and_parse(source)
        self.assertEqual(
            result.normal_text, "Header token: <|message_model|> then more text"
        )

    def test_control_token_inside_tool_header_shares_the_full_alphabet(self):
        """Bug regression: the tool-call detector validated headers against
        INKLING_SPECIAL_TOKENS while the reasoning parser keyed on the larger
        control alphabet (+ <|model_trigger_generation|>), so a control token
        smuggled inside a header passed one machine and not the other."""
        from sglang.srt.function_call.inkling_detector import (
            InklingDetector as ToolDetector,
        )

        detector = ToolDetector()
        prefix, name = detector._split_trailing_tool_header(
            "<|message_model|>weather<|model_trigger_generation|>"
        )
        self.assertIsNone(name)

    def test_continuation_stream_text_survives_chunk_boundaries(self):
        """Bug regression: text arriving with no open block (a
        continue_final_message stream resumes MID text block) was routed to
        content only when a chunk held no control token; a chunk like
        'ld<|end_message|>' silently dropped the 'ld'. All out-of-block text
        must reach content regardless of chunking."""
        source = (
            " world<|end_message|><|message_model|><|content_text|>next<|end_message|>"
        )
        for chunks in (
            [source],
            [
                " wor",
                "ld<|end_message|>",
                "<|message_model|><|content_text|>next<|end_message|>",
            ],
            list(source),
        ):
            detector = InklingDetector()
            content = ""
            for chunk in chunks:
                content += detector.parse_streaming_increment(chunk).normal_text
            self.assertEqual(content, " worldnext", msg=f"chunks={chunks!r}")

    def test_finish_flushes_reasoning_truncated_before_end_token(self):
        """Bug regression: with stream_reasoning=False the detector buffers the
        thinking block and only flushes it on a control/end token. When
        generation is cut mid-block (e.g. max_tokens) the stream ends with no
        end token, so the buffered trace was dropped entirely; finish() must
        emit it, matching the non-streaming detect_and_parse path."""
        detector = InklingDetector(stream_reasoning=False)
        source = "<|message_model|><|content_thinking|>truncated thinking"
        streamed_reasoning = ""
        for char in source:
            streamed_reasoning += detector.parse_streaming_increment(
                char
            ).reasoning_text
        # The block never closed, so nothing surfaces mid-stream.
        self.assertEqual(streamed_reasoning, "")
        # finish() flushes the buffered trace instead of dropping it.
        self.assertEqual(detector.finish().reasoning_text, "truncated thinking")


class TestKimiDetector(CustomTestCase):
    def setUp(self):
        self.detector = KimiDetector()

    def test_detect_and_parse_kimi_no_thinking(self):
        """Test parsing Kimi format without thinking."""
        text = "Direct answer without thinking tokens."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")


class TestGlm45Detector(CustomTestCase):
    """Test cases for GLM45 detector with tool interruption support."""

    def setUp(self):
        self.detector = Glm45Detector()

    def test_detect_and_parse_multiple_tool_calls_find(self):
        """
        Test that find() finds the FIRST occurrence of tool_start_token.

        If multiple tool calls exist in buffer, should split at the first one.
        """
        text = "<think>thinking<tool_call>first tool<tool_call>second tool<tool_call>final tool"
        result = self.detector.detect_and_parse(text)
        # Should split at the first <tool_call>
        self.assertEqual(result.reasoning_text, "thinking")
        self.assertEqual(
            result.normal_text,
            "<tool_call>first tool<tool_call>second tool<tool_call>final tool",
        )

    def test_detect_and_parse_normal_text_only(self):
        """Test parsing text without reasoning block."""
        text = "Just the answer without any reasoning."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_streaming_no_stream_reasoning(self):
        """Test streaming without stream_reasoning enabled."""
        detector = Glm45Detector(stream_reasoning=False)

        # Start reasoning
        detector.parse_streaming_increment("<think>")

        # Reasoning content is buffered and not returned yet
        result = detector.parse_streaming_increment("thinking")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "")

        # Tool interruption should still work - flushes buffered reasoning. The
        # opening tag is stripped from `self._buffer` as well as from the local
        # view, so the flush matches detect_and_parse instead of carrying the raw
        # <think> tag into reasoning_content.
        result = detector.parse_streaming_increment("<tool_call>tool call")
        self.assertEqual(result.reasoning_text, "thinking")
        self.assertEqual(result.normal_text, "<tool_call>tool call")

    def test_streaming_empty_reasoning_with_tool(self):
        """Test empty reasoning block followed by tool call."""
        result1 = self.detector.parse_streaming_increment("<think>")
        result2 = self.detector.parse_streaming_increment("<tool_call>tool call")
        self.assertEqual(result2.reasoning_text, "")
        self.assertEqual(result2.normal_text, "<tool_call>tool call")

    def test_forced_reasoning_mode(self):
        """Test GLM45 with force_reasoning=True."""
        detector = Glm45Detector(force_reasoning=True)

        # Without start token, should still be in reasoning mode
        text = "This is reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "")

        # Tool interruption should work with forced reasoning
        text = "More reasoning<tool_call>tool call"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "More reasoning")
        self.assertEqual(result.normal_text, "<tool_call>tool call")


class TestStep5Detector(CustomTestCase):
    def test_think_in_streamed_tool_arguments_stays_normal_text(self):
        detector = Step5Detector()
        chunks = ["plan", "<tool_call>", '{"code": "', "<think>", 'x"}', "</tool_call>"]
        results = [detector.parse_streaming_increment(chunk) for chunk in chunks]
        self.assertEqual("".join(r.reasoning_text for r in results), "plan")
        self.assertEqual(
            "".join(r.normal_text for r in results),
            '<tool_call>{"code": "<think>x"}</tool_call>',
        )

    def test_continued_prefix_inside_a_tool_call_is_normal_text(self):
        detector = Step5Detector(
            continue_final_message=True,
            previous_content="plan<tool_call>\n<function=write>\n<parameter=code>\n",
        )
        result = detector.parse_streaming_increment("print(1)\n</parameter>")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "print(1)\n</parameter>")

    def test_continued_prefix_given_as_text_parts(self):
        detector = Step5Detector(
            continue_final_message=True,
            previous_content=[
                ChatCompletionMessageContentTextPart(type="text", text="plan"),
                ChatCompletionMessageContentTextPart(type="text", text="<tool_call>\n"),
            ],
        )
        result = detector.parse_streaming_increment("<function=write>")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "<function=write>")

    def test_text_parts_join_like_the_rendered_prefix(self):
        detector = Step5Detector(
            continue_final_message=True,
            previous_content=[
                ChatCompletionMessageContentTextPart(type="text", text="plan<tool_"),
                ChatCompletionMessageContentTextPart(type="text", text="call>"),
            ],
        )
        result = detector.parse_streaming_increment("more reasoning")
        self.assertEqual(result.reasoning_text, "more reasoning")
        self.assertEqual(result.normal_text, "")

    def test_closed_text_part_prefix_without_streaming(self):
        detector = Step5Detector(
            continue_final_message=True,
            previous_content=[
                ChatCompletionMessageContentTextPart(type="text", text="plan</think>")
            ],
        )
        result = detector.detect_and_parse("Use <think> here.")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "Use <think> here.")

    def test_think_in_tool_arguments_of_the_first_chunk_is_kept(self):
        result = Step5Detector().parse_streaming_increment(
            'plan<tool_call>{"code": "<think>x"}</tool_call>'
        )
        self.assertEqual(result.reasoning_text, "plan")
        self.assertEqual(
            result.normal_text, '<tool_call>{"code": "<think>x"}</tool_call>'
        )


class TestLing3Detector(CustomTestCase):
    def setUp(self):
        self.detector = Ling3Detector()

    def test_tool_interrupt(self):
        text = "<think>I need a tool<tool_call>get_weather</tool_call>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "I need a tool")
        self.assertEqual(result.normal_text, "<tool_call>get_weather</tool_call>")

    def test_reasoning_only_swaps_to_normal_text(self):
        text = "<think>Final answer without a closing think tag"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "Final answer without a closing think tag")

    def test_reasoning_only_with_end_token_swaps_to_normal_text(self):
        text = "<think>Final answer accidentally wrapped as reasoning</think>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(
            result.normal_text, "Final answer accidentally wrapped as reasoning"
        )

    def test_force_nonempty_content_false_disables_swap(self):
        detector = Ling3Detector(force_nonempty_content=False)
        text = "<think>Reasoning only</think>"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "Reasoning only")
        self.assertEqual(result.normal_text, "")

    def test_does_not_swap_when_normal_text_exists(self):
        text = "<think>Reasoning here</think>The answer is 42."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "Reasoning here")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_empty_reasoning_with_normal_text(self):
        text = "<think></think>The answer is 42."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_plain_text_without_thinking(self):
        text = "The answer is 42."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, text)

    def test_streaming_reasoning_only_currently_streams_reasoning(self):
        self.detector.parse_streaming_increment("<think>")
        result = self.detector.parse_streaming_increment("The answer is 42.")
        self.assertEqual(result.reasoning_text, "The answer is 42.")
        self.assertEqual(result.normal_text, "")


class TestNemotron3Detector(CustomTestCase):
    def setUp(self):
        self.detector = Nemotron3Detector()

    def test_detect_and_parse_no_thinking(self):
        """Test parsing without thinking tokens."""
        text = "Direct answer without thinking."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_detect_and_parse_reasoning_only(self):
        """Test parsing when output is all reasoning (no content after </think>)."""
        text = "<think>All reasoning, no answer</think>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "All reasoning, no answer")
        self.assertEqual(result.normal_text, "")

    def test_force_nonempty_content_swaps_when_no_normal_text(self):
        """Test force_nonempty_content swaps reasoning to content when content is empty."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>All reasoning, no answer</think>"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, "All reasoning, no answer")
        self.assertEqual(result.reasoning_text, "")

    def test_force_nonempty_content_no_swap_when_normal_text_exists(self):
        """Test force_nonempty_content does not swap when content already exists."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>Reasoning here</think>The answer is 42."
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "Reasoning here")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_force_nonempty_content_truncated_reasoning(self):
        """Test force_nonempty_content with truncated reasoning (no end token)."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        text = "<think>Truncated reasoning without end token"
        result = detector.detect_and_parse(text)
        # Truncated reasoning has no normal_text, so swap should occur
        self.assertEqual(result.normal_text, "Truncated reasoning without end token")
        self.assertEqual(result.reasoning_text, "")

    def test_streaming_truncated_reasoning_reclassified_on_finish(self):
        """force_nonempty_content: truncated reasoning (no think_end) is flushed
        as normal_text when the stream ends, so streaming content is non-empty."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("reasoning part one")
        detector.parse_streaming_increment(" more reasoning")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "")
        self.assertEqual(end.normal_text, "reasoning part one more reasoning")

    def test_streaming_tool_start_ends_reasoning_and_noops_finish(self):
        """tool_start_token interrupts reasoning; finish() then no-ops because
        _in_reasoning is already False."""
        detector = Nemotron3Detector(force_nonempty_content=True)
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("reasoning here")
        result = detector.parse_streaming_increment(
            detector.tool_start_token + "payload"
        )
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, detector.tool_start_token + "payload")
        self.assertFalse(detector._in_reasoning)
        end = detector.finish()
        self.assertEqual(end.normal_text, "")

    def test_streaming_truncated_no_stream_reasoning_strips_think_start(self):
        """force_nonempty_content + stream_reasoning=False: the opening think
        token must not leak into content when truncation is flushed on finish.

        Regression: with stream_reasoning=False the base parse_streaming_increment
        never clears _buffer, so the stripped think_start survives in _buffer and
        finish() would prepend it to the reclassified content."""
        detector = Nemotron3Detector(
            force_nonempty_content=True, stream_reasoning=False
        )
        detector.parse_streaming_increment(detector.think_start_token)
        detector.parse_streaming_increment("hidden reasoning")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "")
        self.assertEqual(end.normal_text, "hidden reasoning")
        self.assertNotIn(detector.think_start_token, end.normal_text)


class TestApertus2509DetectorForceNonempty(CustomTestCase):
    """force_nonempty_content swap on Apertus2509 (non-streaming, via base helper)."""

    def test_swap_when_only_reasoning(self):
        detector = Apertus2509Detector(force_nonempty_content=True)
        text = (
            detector.think_start_token
            + "apertus reasoning only"
            + detector.think_end_token
        )
        result = detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, "apertus reasoning only")
        self.assertEqual(result.reasoning_text, "")

    def test_no_swap_when_normal_exists(self):
        detector = Apertus2509Detector(force_nonempty_content=True)
        text = (
            detector.think_start_token + "reason" + detector.think_end_token + "answer"
        )
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "reason")
        self.assertEqual(result.normal_text, "answer")


class TestGemma4Detector(CustomTestCase):
    def setUp(self):
        self.detector = Gemma4Detector()

    def test_streaming_end_token_mid_chunk(self):
        """Test end token arriving in the same chunk as reasoning content."""
        self.detector.parse_streaming_increment("<|channel>thought\n")
        result = self.detector.parse_streaming_increment(
            "some reasoning<channel|>the answer"
        )
        self.assertEqual(result.reasoning_text, "some reasoning")
        self.assertEqual(result.normal_text, "the answer")
        self.assertFalse(self.detector._in_reasoning)

    def test_streaming_self_label_split_across_chunks(self):
        """Test self_label ('thought\\n') arriving separately from start token."""
        result1 = self.detector.parse_streaming_increment("<|channel>")
        self.assertEqual(result1.reasoning_text, "")
        self.assertEqual(result1.normal_text, "")

        result2 = self.detector.parse_streaming_increment("thought\n")
        self.assertTrue(self.detector._in_reasoning)

        result3 = self.detector.parse_streaming_increment("reasoning here")
        self.assertEqual(result3.reasoning_text, "reasoning here")


class TestQwen4ReasoningParser(CustomTestCase):
    """Qwen4 prompts open the think block themselves, so only ``</think>`` splits
    the output and thinking-off output is all answer."""

    def test_registered_as_qwen4(self):
        self.assertIsInstance(ReasoningParser("qwen4").detector, Qwen4ReasoningDetector)

    # (thinking on, output, reasoning_content, content)
    OUTPUTS = (
        (
            True,
            "Let me think.\n</think>\n\nThe answer is 4.",
            "Let me think.\n",
            "\n\nThe answer is 4.",
        ),
        (True, "</think>The answer is 4.", "", "The answer is 4."),
        (
            True,
            "I should consider using <tool_call> next.\n</think>Actually, no tool needed.",
            "I should consider using <tool_call> next.\n",
            "Actually, no tool needed.",
        ),
        (
            True,
            "The user asked about <think> tags.\n</think>Here is the answer.",
            "The user asked about <think> tags.\n",
            "Here is the answer.",
        ),
        (True, "<think>echoed opener</think>answer", "echoed opener", "answer"),
        (
            True,
            "plan</think><tool_call>\n<function=f>\n</function>\n</tool_call>",
            "plan",
            "<tool_call>\n<function=f>\n</function>\n</tool_call>",
        ),
        (True, "cut off mid-thought </thi", "cut off mid-thought </thi", ""),
        (True, "<thi", "<thi", ""),
        (
            False,
            "In Qwen4, <think> opens reasoning and </think> closes it.",
            "",
            "In Qwen4, <think> opens reasoning and </think> closes it.",
        ),
        (
            False,
            "<think>not reasoning</think>answer",
            "",
            "<think>not reasoning</think>answer",
        ),
        (False, "The answer is 4.", "", "The answer is 4."),
    )

    @staticmethod
    def _stream(parser, text, cuts):
        reasoning, content = "", ""
        pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        steps = [parser.parse_stream_chunk(piece) for piece in pieces]
        for reasoning_text, normal_text in [*steps, parser.parse_stream_end()]:
            reasoning += reasoning_text or ""
            content += normal_text or ""
        return reasoning, content

    def test_output_splits_the_same_however_it_is_chunked(self):
        """A <tool_call> or <think> written inside the thinking, or inside a
        thinking-off answer, is text: it neither ends nor opens the reasoning,
        whether the output arrives whole or in any chunks."""
        for thinking, text, reasoning, content in self.OUTPUTS:
            chunkings = [
                [],
                *(list(range(size, len(text), size)) for size in (1, 2, 3, 7)),
                *([cut] for cut in range(1, len(text))),
            ]
            for stream_reasoning in (True, False):
                with self.subTest(text=text, stream_reasoning=stream_reasoning):
                    parser = ReasoningParser("qwen4", stream_reasoning, thinking)
                    self.assertEqual(
                        parser.parse_non_stream(text), (reasoning, content)
                    )
                    for cuts in chunkings:
                        parser = ReasoningParser("qwen4", stream_reasoning, thinking)
                        self.assertEqual(
                            self._stream(parser, text, cuts), (reasoning, content), cuts
                        )

    def test_buffered_reasoning_is_sent_with_the_think_end(self):
        """stream_reasoning=False sends no reasoning until the block closes."""
        parser = ReasoningParser("qwen4", stream_reasoning=False, force_reasoning=True)
        self.assertEqual(parser.parse_stream_chunk("step one, "), ("", ""))
        self.assertEqual(
            parser.parse_stream_chunk("step two</think>done"),
            ("step one, step two", "done"),
        )

    class _FakeQwen4Tokenizer:
        """Minimal tokenizer mirroring Qwen4's special vs ordinary BPE tokens."""

        THINK_START_ID = 248068
        THINK_END_ID = 248069

        def __init__(self):
            self._id_to_piece = {
                self.THINK_START_ID: "<think>",
                self.THINK_END_ID: "</think>",
                10: "Let me mention ",
                11: "</",
                12: "think",
                13: ">",
                14: " inside thought.",
                15: "Final answer.",
                16: "<",
                17: "</th",
                18: "ink>",
                19: "a",
                20: b"\xe4\xb8",  # first 2 bytes of UTF-8 '中'
                21: b"\xad",  # final byte of UTF-8 '中'
                22: "b",
                23: "Still thinking ",
            }
            self._special = {
                "<think>": self.THINK_START_ID,
                "</think>": self.THINK_END_ID,
            }

        def convert_tokens_to_ids(self, token):
            return self._special.get(token)

        def convert_ids_to_tokens(self, token_id):
            piece = self._id_to_piece.get(token_id)
            return piece if isinstance(piece, str) else None

        def decode(
            self,
            token_ids,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        ):
            del spaces_between_special_tokens
            buf = bytearray()
            for tid in token_ids:
                if skip_special_tokens and tid in (
                    self.THINK_START_ID,
                    self.THINK_END_ID,
                ):
                    continue
                piece = self._id_to_piece[tid]
                if isinstance(piece, bytes):
                    buf.extend(piece)
                else:
                    buf.extend(piece.encode("utf-8"))
            return buf.decode("utf-8", errors="replace")

    @staticmethod
    def _stream_with_ids(
        parser, tokenizer, token_ids, cuts, *, cumulative=False, skip_special=False
    ):
        reasoning, content = "", ""
        seen = []
        emitted_text = ""
        for a, b in zip([0, *cuts], [*cuts, len(token_ids)]):
            chunk_ids = token_ids[a:b]
            seen.extend(chunk_ids)
            full_text = tokenizer.decode(seen, skip_special_tokens=skip_special)
            # Mimic incremental detokenizer holding back trailing replacement chars.
            if full_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = full_text[len(emitted_text) :]
                emitted_text = full_text
            r, c = parser.parse_stream_chunk(
                delta,
                output_ids=list(seen) if cumulative else chunk_ids,
                cumulative_output_ids=cumulative,
            )
            reasoning += r or ""
            content += c or ""
        end_r, end_c = parser.parse_stream_end()
        reasoning += end_r or ""
        content += end_c or ""
        return reasoning, content

    def test_spelled_think_end_ignored_when_output_ids_provided(self):
        """Ordinary tokens spelling </think> stay in reasoning; only the
        special </think> token ID closes the block, across all chunkings."""
        tok = self._FakeQwen4Tokenizer()
        cases = (
            # Spelled </think> followed by real </think> token ID.
            (
                [10, 11, 12, 13, 14, tok.THINK_END_ID, 15],
                "Let me mention </think> inside thought.",
                "Final answer.",
            ),
            # Spelled </think> immediately adjacent to real </think>.
            (
                [11, 12, 13, tok.THINK_END_ID, 11, 12, 13, 15],
                "</think>",
                "</think>Final answer.",
            ),
            # Spelled </think> split across two pieces before real </think>.
            (
                [10, 17, 18, tok.THINK_END_ID, 15],
                "Let me mention </think>",
                "Final answer.",
            ),
            # Echoed special <think> opener is stripped; spelled </think> stays.
            (
                [tok.THINK_START_ID, 11, 12, 13, tok.THINK_END_ID, 15],
                "</think>",
                "Final answer.",
            ),
            # Ordinary spelled <think> at output start is preserved as reasoning.
            (
                [16, 12, 13, 11, 12, 13, tok.THINK_END_ID, 15],
                "<think></think>",
                "Final answer.",
            ),
            # Truncated reasoning containing spelled </think> but no special close.
            (
                [23, 11, 12, 13, 14],
                "Still thinking </think> inside thought.",
                "",
            ),
            # Multi-byte UTF-8 character straddling chunk boundary before </think>.
            (
                [19, 20, 21, tok.THINK_END_ID, 22],
                "a中",
                "b",
            ),
            # Multi-byte UTF-8 + spelled </think> + real </think>.
            (
                [19, 20, 21, 11, 12, 13, tok.THINK_END_ID, 22],
                "a中</think>",
                "b",
            ),
            # Spelled </think> followed by held-back UTF-8 + real </think> + UTF-8.
            (
                [11, 12, 13, 20, 21, tok.THINK_END_ID, 20, 21, 15],
                "</think>中",
                "中Final answer.",
            ),
            # Spelled </think> before real </think> + held-back UTF-8 in answer.
            (
                [11, 12, 13, tok.THINK_END_ID, 20, 21, 15],
                "</think>",
                "中Final answer.",
            ),
            # Echoed <think> opener + split UTF-8 + spelled </think>.
            (
                [tok.THINK_START_ID, 20, 21, 11, 12, 13, tok.THINK_END_ID, 15],
                "中</think>",
                "Final answer.",
            ),
        )
        for token_ids, expected_reasoning, expected_content in cases:
            full_text = tok.decode(token_ids, skip_special_tokens=False)
            chunkings = [
                [],
                list(range(1, len(token_ids))),
                list(range(2, len(token_ids), 2)),
                *([cut] for cut in range(1, len(token_ids))),
            ]
            for stream_reasoning in (True, False):
                with self.subTest(
                    token_ids=token_ids, stream_reasoning=stream_reasoning
                ):
                    parser = ReasoningParser(
                        "qwen4",
                        stream_reasoning=stream_reasoning,
                        force_reasoning=True,
                        tokenizer=tok,
                    )
                    self.assertEqual(
                        parser.parse_non_stream(full_text, output_ids=token_ids),
                        (expected_reasoning, expected_content),
                    )
                    for cumulative in (False, True):
                        for cuts in chunkings:
                            parser = ReasoningParser(
                                "qwen4",
                                stream_reasoning=stream_reasoning,
                                force_reasoning=True,
                                tokenizer=tok,
                            )
                            self.assertEqual(
                                self._stream_with_ids(
                                    parser,
                                    tok,
                                    token_ids,
                                    cuts,
                                    cumulative=cumulative,
                                ),
                                (expected_reasoning, expected_content),
                                (cumulative, cuts),
                            )

    def test_token_id_split_survives_skip_special_tokens(self):
        """Even if skip_special_tokens=True omitted </think> from text, token IDs
        still locate the reasoning boundary."""
        tok = self._FakeQwen4Tokenizer()
        token_ids = [19, 20, 21, 11, 12, 13, tok.THINK_END_ID, 22]
        text = tok.decode(token_ids, skip_special_tokens=True)
        self.assertEqual(text, "a中</think>b")
        parser = ReasoningParser("qwen4", force_reasoning=True, tokenizer=tok)
        self.assertEqual(
            parser.parse_non_stream(text, output_ids=token_ids),
            ("a中</think>", "b"),
        )
        for cuts in ([], [2], [3], [6], list(range(1, len(token_ids)))):
            parser = ReasoningParser("qwen4", force_reasoning=True, tokenizer=tok)
            self.assertEqual(
                self._stream_with_ids(
                    parser, tok, token_ids, cuts, skip_special=True
                ),
                ("a中</think>", "b"),
                cuts,
            )

    def test_spelled_think_end_streams_without_holdback(self):
        """With token IDs, ordinary </think> pieces emit immediately as reasoning."""
        tok = self._FakeQwen4Tokenizer()
        parser = ReasoningParser(
            "qwen4", stream_reasoning=True, force_reasoning=True, tokenizer=tok
        )
        self.assertEqual(parser.parse_stream_chunk("</", output_ids=[11]), ("</", ""))
        self.assertEqual(
            parser.parse_stream_chunk("think", output_ids=[12]), ("think", "")
        )
        self.assertEqual(parser.parse_stream_chunk(">", output_ids=[13]), (">", ""))
        self.assertEqual(
            parser.parse_stream_chunk("</think>", output_ids=[tok.THINK_END_ID]),
            ("", ""),
        )
        self.assertEqual(
            parser.parse_stream_chunk("Final answer.", output_ids=[15]),
            ("", "Final answer."),
        )

    def test_spelled_think_end_waits_when_output_ids_lead_text(self):
        """When output_ids run ahead of text (detokenizer holds back an
        incomplete UTF-8 character), a spelled </think> just before the real
        delimiter must wait until the real tag's text arrives."""
        tok = self._FakeQwen4Tokenizer()
        for stream_reasoning in (True, False):
            with self.subTest(
                case="id_ahead_spelled_then_real", stream=stream_reasoning
            ):
                parser = ReasoningParser(
                    "qwen4",
                    stream_reasoning=stream_reasoning,
                    force_reasoning=True,
                    tokenizer=tok,
                )
                # Chunk 1: detokenizer holds back split UTF-8 + spelled </think>.
                self.assertEqual(
                    parser.parse_stream_chunk("", output_ids=[20, 21, 11, 12, 13]),
                    ("", ""),
                )
                # Chunk 2: real </think> token ID arrives, but text only flushed through
                # the spelled </think> so far — it must wait for the real </think> text.
                self.assertEqual(
                    parser.parse_stream_chunk(
                        "中</think>", output_ids=[tok.THINK_END_ID]
                    ),
                    ("", ""),
                )
                # Chunk 3: real </think> text and answer arrive.
                self.assertEqual(
                    parser.parse_stream_chunk("</think>Final answer.", output_ids=[15]),
                    ("中</think>", "Final answer."),
                )
                self.assertEqual(parser.parse_stream_end(), ("", ""))

            with self.subTest(
                case="empty_delta_across_think_end", stream=stream_reasoning
            ):
                parser = ReasoningParser(
                    "qwen4",
                    stream_reasoning=stream_reasoning,
                    force_reasoning=True,
                    tokenizer=tok,
                )
                # Chunk 1: spelled </think> + incomplete UTF-8 held back completely.
                self.assertEqual(
                    parser.parse_stream_chunk("", output_ids=[11, 12, 13, 20]),
                    ("", ""),
                )
                # Chunk 2: UTF-8 completes + real </think> + trailing split UTF-8 in
                # the answer, so detokenizer still emits empty text.
                self.assertEqual(
                    parser.parse_stream_chunk(
                        "", output_ids=[21, tok.THINK_END_ID, 20]
                    ),
                    ("", ""),
                )
                # Chunk 3: trailing UTF-8 completes and full text flushes at once.
                self.assertEqual(
                    parser.parse_stream_chunk(
                        "</think>中</think>中Final answer.", output_ids=[21, 15]
                    ),
                    ("</think>中", "中Final answer."),
                )
                self.assertEqual(parser.parse_stream_end(), ("", ""))



class TestReasoningParser(CustomTestCase):
    def test_parse_non_stream(self):
        """Test non-streaming parsing."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think>Let me think</think>The answer is 42."
        )
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_non_stream_preserves_payload_whitespace(self):
        """Non-streaming parsing must not rewrite text inside or after reasoning."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think>\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_non_stream_strips_repeated_leading_start_tokens(self):
        """Repeated leading start tokens are markers, not reasoning payload."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think><think>Let me think</think>The answer is 42."
        )
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_stream_chunk_preserves_payload_whitespace(self):
        """Streaming parsing preserves the same generated payload whitespace."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        reasoning, normal = parser.parse_stream_chunk(
            "\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_stream_chunk(self):
        """Test streaming chunk parsing."""
        parser = ReasoningParser("qwen3")

        # First chunk with start token
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        # Second chunk with reasoning content
        reasoning, normal = parser.parse_stream_chunk("thinking...")
        self.assertEqual(reasoning, "thinking...")
        self.assertEqual(normal, "")

        # Third chunk with end token and normal text
        reasoning, normal = parser.parse_stream_chunk("</think>answer")
        self.assertEqual(reasoning, "")  # Buffer cleared when end token processed
        self.assertEqual(normal, "answer")

    def test_glm45_tool_interruption(self):
        """Test GLM45 tool interruption through ReasoningParser API."""
        parser = ReasoningParser("glm45")

        # Non-streaming: tool interrupt
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking<tool_call>tool call"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "<tool_call>tool call")

        # Streaming: tool interrupt
        parser = ReasoningParser("glm45")
        chunks = ["<think>", "reasoning", "<tool_call>", "tool args"]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertEqual(all_normal, "<tool_call>tool args")

    def test_kimik2_tool_interruption(self):
        """Test Kimi-K2 tool interruption through ReasoningParser API."""
        parser = ReasoningParser("kimi_k2")

        # Non-streaming: tool interrupt
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking<|tool_calls_section_begin|><|tool_call_begin|>"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "<|tool_calls_section_begin|><|tool_call_begin|>")

        # Streaming: tool interrupt
        parser = ReasoningParser("kimi_k2")
        chunks = [
            "<think>",
            "reasoning",
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertEqual(all_normal, "<|tool_calls_section_begin|><|tool_call_begin|>")


class TestIntegrationScenarios(CustomTestCase):
    """Integration tests for realistic usage scenarios."""

    def test_kimi_streaming_scenario(self):
        """Test Kimi streaming scenario."""
        parser = ReasoningParser("kimi")
        chunks = [
            "◁thi",
            "nk▷",
            "Let me analyze this problem.",
            " I need to consider multiple factors.",
            "◁/th",
            "ink▷",
            "The answer is 42.",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            all_reasoning += reasoning
            all_normal += normal

        self.assertIn("analyze", all_reasoning)
        self.assertIn("multiple factors", all_reasoning)
        self.assertIn("42", all_normal)

    def test_empty_reasoning_blocks(self):
        """Test handling of empty reasoning blocks."""
        parser = ReasoningParser("qwen3")
        text = "<think></think>Just the answer."

        reasoning, normal = parser.parse_non_stream(text)
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "Just the answer.")

    def test_qwen3_forced_reasoning_complete_response(self):
        """Test complete Qwen3-ForcedReasoning response parsing."""
        parser = ReasoningParser("qwen3", force_reasoning=True)
        text = "Let me solve this step by step. The equation is x + 2 = 5. Subtracting 2 from both sides gives x = 3.</think>The solution is x = 3."

        reasoning, normal = parser.parse_non_stream(text)
        self.assertIn("step by step", reasoning)
        self.assertIn("x = 3", reasoning)
        self.assertEqual(normal, "The solution is x = 3.")

    def test_qwen3_forced_reasoning_streaming_scenario(self):
        """Test Qwen3-ForcedReasoning streaming scenario."""
        parser = ReasoningParser("qwen3", force_reasoning=True)

        chunks = [
            "I need to analyze",
            " this problem carefully.",
            " Let me break it down.",
            "</think>",
            "The final answer is 42.",
        ]

        all_reasoning = ""
        all_normal = ""

        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            all_reasoning += reasoning
            all_normal += normal

        self.assertIn("analyze", all_reasoning)
        self.assertIn("break it down", all_reasoning)
        self.assertIn("final answer", all_normal)


class TestBufferLossBugFix(CustomTestCase):
    """Test cases for the buffer loss bug fix in parse_streaming_increment."""

    def test_partial_end_tag_buffer_loss_bug(self):
        """
        Test the bug where partial end tag fragments are lost when followed by normal text.

        Bug scenario:
        1. _in_reasoning is False
        2. new_text is "</" (part of closing thinking tag)
        3. Fragment is stored in buffer and empty string is returned
        4. Next step: new_text is "answer", _in_reasoning still False
        5. Buffer is cleared and "answer" is returned directly
        6. The "</" from previous step is lost

        This test verifies the fix where the return was changed from:
        return StreamingParseResult(normal_text=new_text)
        to:
        return StreamingParseResult(normal_text=current_text)
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Step 1: Send partial end tag when not in reasoning mode
        # This should be buffered since it could be start of "</think>"
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Step 2: Send normal text that doesn't complete the end tag
        # Before fix: would return only "answer", losing the "</"
        # After fix: should return the complete buffered content "</answer"
        result2 = detector.parse_streaming_increment("answer")
        self.assertEqual(result2.normal_text, "</answer")
        self.assertEqual(result2.reasoning_text, "")

    def test_partial_end_tag_in_reasoning_mode(self):
        """
        Test partial end tag handling when already in reasoning mode.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Enter reasoning mode
        detector.parse_streaming_increment("<think>")
        detector.parse_streaming_increment("some reasoning")

        # Send partial end tag
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Complete the end tag with normal text
        result2 = detector.parse_streaming_increment("think>normal text")
        self.assertEqual(result2.normal_text, "normal text")
        # The reasoning text should be empty since buffer was cleared when end tag was processed
        self.assertEqual(result2.reasoning_text, "")

    def test_edge_case_exact_token_match(self):
        """
        Test edge case where buffer content exactly matches a token.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Build up the exact start token character by character
        detector.parse_streaming_increment("<")
        detector.parse_streaming_increment("t")
        detector.parse_streaming_increment("h")
        detector.parse_streaming_increment("i")
        detector.parse_streaming_increment("n")
        result = detector.parse_streaming_increment("k>")

        # Should enter reasoning mode
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(detector._in_reasoning)
        self.assertTrue(detector.stripped_think_start)


class TestMistralDetector(CustomTestCase):
    """[THINK] is opened by the model, so reasoning is never forced, and every
    block is reasoning regardless of how the stream is chunked."""

    def _assert_parse(self, text, expected, **kwargs):
        one_shot = MistralDetector(**kwargs).detect_and_parse(text)
        self.assertEqual((one_shot.reasoning_text, one_shot.normal_text), expected)
        chunkings = {
            f"size={size}": [text[i : i + size] for i in range(0, len(text), size)]
            for size in (1, 3, 7, 1000)
        }
        for stream_reasoning in (True, False):
            for name, chunks in chunkings.items():
                with self.subTest(stream_reasoning=stream_reasoning, chunks=name):
                    detector = MistralDetector(
                        stream_reasoning=stream_reasoning, **kwargs
                    )
                    reasoning = normal = ""
                    for chunk in chunks:
                        ret = detector.parse_streaming_increment(chunk)
                        reasoning += ret.reasoning_text
                        normal += ret.normal_text
                    ret = detector.finish()
                    self.assertEqual(
                        (reasoning + ret.reasoning_text, normal + ret.normal_text),
                        expected,
                    )

    def test_repeated_and_stray_markers_are_dropped(self):
        self._assert_parse("[THINK][THINK]r[/THINK]a[/THINK]b", ("r", "ab"))

    def test_unterminated_block_is_reasoning(self):
        self._assert_parse("[THINK]still thinking [", ("still thinking [", ""))

    def test_markers_in_tool_arguments_stay_arguments(self):
        """Bug regression: [THINK]/[/THINK] inside a tool call's JSON strings were
        parsed as reasoning, emptying the arguments; a block after the payload is
        still reasoning."""
        calls = (
            '[TOOL_CALLS]echo[ARGS]{"text":"[THINK]literal[/THINK]"}',
            '[TOOL_CALLS]a[ARGS]{"k[THINK]":"v\\"[/THINK]\\\\","n":[1,{"x":"}"}]}'
            '[TOOL_CALLS]b[ARGS]{"t":"[THINK]"}',
            '[TOOL_CALLS] [{"name":"echo","arguments":{"text":"a [THINK]b"}}]',
            '[TOOL_CALLSecho[ARGS{"text":"[/THINK]"}',
        )
        for call in calls:
            with self.subTest(call=call):
                self._assert_parse(f"[THINK]checking[/THINK]{call}", ("checking", call))
                self._assert_parse(
                    f"{call}[THINK]more[/THINK]done", ("more", f"{call}done")
                )

    def test_tool_marker_text_outside_a_call_keeps_reasoning(self):
        self._assert_parse(
            "use [TOOL_CALLS] then [THINK]r[/THINK]a", ("r", "use [TOOL_CALLS] then a")
        )

    def test_continued_message_resumes_after_its_last_marker(self):
        for prefix, expected in (
            ("[THINK]a[/THINK]b[THINK]c", (" more", "answer")),
            ("[THINK]a[/THINK]b", ("", " moreanswer")),
        ):
            with self.subTest(prefix=prefix):
                self._assert_parse(
                    " more[/THINK]answer",
                    expected,
                    continue_final_message=True,
                    previous_content=prefix,
                )

    def test_think_markers_resolve_to_control_tokens(self):
        """Bug regression: markers must resolve to control-token IDs; encoding the
        marker text yields plain pieces the model never emits, so grammars never ran."""
        control = {"[THINK]": 34, "[/THINK]": 35}
        tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: {
                "[THINK]": [1091, 10339, 46300, 1093],
                "[/THINK]": [40002, 10339, 46300, 1093],
            }[text],
            convert_tokens_to_ids=lambda token: control.get(token, 0),
            convert_ids_to_tokens=lambda token_id: {
                v: k for k, v in control.items()
            }.get(token_id, "<unk>"),
        )
        detector = MistralDetector()
        self.assertEqual(detector.get_think_end_token_ids(tokenizer), [35])
        self.assertEqual(detector.get_optional_think_start_token_id(tokenizer), 34)

        control.clear()
        self.assertEqual(
            detector.get_think_end_token_ids(tokenizer), [40002, 10339, 46300, 1093]
        )
        self.assertIsNone(detector.get_optional_think_start_token_id(tokenizer))

    def test_reply_without_think_stays_content_when_forced(self):
        """Bug regression: under forced reasoning, an answer that opens no [THINK]
        block (e.g. a JSON response_format reply) must stay answer content."""
        parser = ReasoningParser("mistral", force_reasoning=True)
        self.assertEqual(
            parser.parse_non_stream('{"a": [1, 2]}'), ("", '{"a": [1, 2]}')
        )
        self._assert_parse('{"a": [1, 2]}', ("", '{"a": [1, 2]}'), force_reasoning=True)


class TestStreamingChunkSizeInvariance(CustomTestCase):
    """Accumulated (reasoning, normal) output must not depend on how the decode
    steps happen to batch tokens, and must match one-shot detect_and_parse.

    Speculative decoding and stream_interval > 1 deliver multiple tokens per
    step, which splits multi-character tokens like `</think>` across chunk
    boundaries. The two `_is_chunk_dependent` tests pin known exceptions.
    """

    CHUNK_SIZES = [1, 2, 3, 5, 7, 11, 23, 1000]
    DSML = "｜DSML｜"

    def _feed(self, detector, text, chunk_size):
        reasoning = normal = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i : i + chunk_size])
            reasoning += result.reasoning_text
            normal += result.normal_text
        result = detector.finish()
        return reasoning + result.reasoning_text, normal + result.normal_text

    def _assert_invariant(self, make_detector, text, expected):
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(make_detector(), text, chunk_size), expected
                )
        one_shot = make_detector().detect_and_parse(text)
        self.assertEqual((one_shot.reasoning_text, one_shot.normal_text), expected)

    def test_think_end_split_across_chunks(self):
        """`</think>` straddling a chunk boundary must still end the block."""
        self._assert_invariant(
            DeepSeekR1Detector,
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_think_end_split_buffered_mode(self):
        self._assert_invariant(
            lambda: DeepSeekR1Detector(stream_reasoning=False),
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_literal_angle_bracket_in_reasoning_is_not_swallowed(self):
        self._assert_invariant(
            DeepSeekR1Detector,
            "<think>a < b</think>tail",
            ("a < b", "tail"),
        )

    def test_reasoning_truncated_mid_partial_token(self):
        """Reasoning that happens to end in a `</think>` prefix must keep those
        characters: the holdback exists to recombine them with the next chunk, so
        a stream that ends first must flush rather than swallow them."""
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(DeepSeekR1Detector(), "<think>compare a <", chunk_size),
                    ("compare a <", ""),
                )

    def test_normal_text_ending_in_token_prefix_survives(self):
        """Content after the reasoning block that happens to end in a `</think>`
        prefix is buffered by the prefix check; the stream ending must flush it."""
        for text in ("<think>a</think>b<", "<think>a</think>b</thi"):
            expected = (
                text.split("</think>", 1)[0].removeprefix("<think>"),
                text.split("</think>", 1)[1],
            )
            for chunk_size in self.CHUNK_SIZES:
                with self.subTest(text=text, chunk_size=chunk_size):
                    self.assertEqual(
                        self._feed(DeepSeekR1Detector(), text, chunk_size), expected
                    )

    def test_tool_start_before_think_end_ends_reasoning(self):
        """A tool call opened inside the think block, with the think end after it,
        must end reasoning at the tool marker at every chunk width and one-shot,
        where the grammar also ends it; it must not turn into reasoning text."""
        tool_call = '<tool_call>{"x":1}</tool_call>'
        self._assert_invariant(
            Qwen3Detector,
            f"<think>thinking{tool_call}</think>answer",
            ("thinking", f"{tool_call}</think>answer"),
        )

    def test_text_before_think_token_is_chunk_dependent(self):
        """Accepted divergence, inherited from main: text before `<think>` lands
        in reasoning or content depending on where the chunk boundary falls."""
        text = "lead<think>r</think>tail"
        variants = {
            self._feed(Qwen3Detector(), text, chunk_size)
            for chunk_size in self.CHUNK_SIZES
        }

        self.assertEqual(
            variants,
            {("r", "leadtail"), ("", text), ("leadr", "tail")},
        )
        # And the non-streaming path produces yet a fourth split.
        one_shot = Qwen3Detector().detect_and_parse(text)
        self.assertEqual(
            (one_shot.reasoning_text, one_shot.normal_text), ("lead<think>r", "tail")
        )


class TestGptOssDetector(CustomTestCase):
    """Test cases for GptOssDetector which delegates to HarmonyParser."""

    def setUp(self):
        from sglang.srt.parser.reasoning_parser import GptOssDetector

        self.detector = GptOssDetector()

    def test_streaming_analysis_then_final(self):
        """Test streaming parse across multiple chunks."""
        chunks = [
            "<|start|><|channel|>analysis<|message|>",
            "reasoning part",
            "<|end|>",
            "<|channel|>final<|message|>answer",
            "<|end|>",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk)
            all_reasoning += result.reasoning_text
            all_normal += result.normal_text
        self.assertIn("reasoning part", all_reasoning)
        self.assertIn("answer", all_normal)


class TestReasoningParserAdvanced(CustomTestCase):
    """Additional tests for ReasoningParser init edge cases."""

    def test_continue_final_message_with_request(self):
        """Test continue_final_message passes previous content to detector."""
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionMessageGenericParam,
            ChatCompletionMessageUserParam,
            ChatCompletionRequest,
        )

        request = ChatCompletionRequest(
            model="test",
            messages=[
                ChatCompletionMessageUserParam(role="user", content="Hi"),
                ChatCompletionMessageGenericParam(
                    role="assistant", content="Let me think..."
                ),
            ],
            continue_final_message=True,
        )
        parser = ReasoningParser("qwen3", request=request)
        self.assertTrue(parser.detector.continue_final_message)

    def test_force_nonempty_content_via_chat_template_kwargs(self):
        """Test that force_nonempty_content is passed via chat_template_kwargs."""
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionMessageUserParam,
            ChatCompletionRequest,
        )

        request = ChatCompletionRequest(
            model="test",
            messages=[
                ChatCompletionMessageUserParam(role="user", content="Hi"),
            ],
            chat_template_kwargs={"force_nonempty_content": True},
        )
        parser = ReasoningParser("nemotron_3", request=request)
        self.assertTrue(parser.detector._force_nonempty_content)


class TestContinueFinalMessage(CustomTestCase):
    """Test continue_final_message mode for BaseReasoningFormatDetector."""

    def test_continue_with_think_start_in_previous(self):
        """Test that previous_content with <think> sets _in_reasoning=True."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>some reasoning",
        )
        self.assertTrue(detector._in_reasoning)
        self.assertEqual(detector.previous_count, len("<think>some reasoning"))

    def test_continue_with_think_end_in_previous(self):
        """Test that previous_content with </think> sets _in_reasoning=False."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>done</think>normal",
        )
        # think_end_token in previous → _in_reasoning = False
        self.assertFalse(detector._in_reasoning)

    def test_continue_detect_parse_with_end_in_previous(self):
        """Test detect_and_parse when think_end_token is in previous_content only.
        This covers the branch where think_end is NOT in current text
        but IS in previous_content, so output is treated as normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>reasoning</think>",
        )
        # _in_reasoning is False (think_end in previous)
        # But force_reasoning was True → detect_and_parse still enters the
        # reasoning path because think_start is in previous_content.
        # However, since _in_reasoning=False and no think_start in new text,
        # it returns normal_text directly.
        result = detector.detect_and_parse("new content here")
        self.assertEqual(result.normal_text, "new content here")

    def test_continue_end_in_previous_new_text_has_start_but_no_end(self):
        """Test: think_end in previous, new text has think_start but no think_end.
        This produces: in_reasoning=True (from think_start in text),
        think_end NOT in processed_text, think_end IN previous_content,
        so it falls through to the else branch that returns normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="earlier <think>old</think>old answer",
        )
        # _in_reasoning = False (think_end in previous overrides)
        self.assertFalse(detector._in_reasoning)
        # New text has <think> (triggers in_reasoning) but no </think>
        # think_end IS in previous_content → skips the truncated-reasoning branch
        # think_end NOT in processed_text → falls to else that returns normal_text
        result = detector.detect_and_parse("<think>continuing reasoning")
        self.assertEqual(result.normal_text, "continuing reasoning")
        self.assertEqual(result.reasoning_text, "")

    def test_continue_detect_parse_think_start_in_prev_but_end_also_in_prev(self):
        """Test detect_and_parse where both think tokens are in previous,
        and new text contains <think> to re-enter reasoning."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>old reasoning</think>old answer",
        )
        # _in_reasoning = False (end token in previous overrides start)
        self.assertFalse(detector._in_reasoning)
        # New text starts a fresh reasoning block
        result = detector.detect_and_parse("<think>new reasoning</think>new answer")
        self.assertEqual(result.reasoning_text, "new reasoning")
        self.assertEqual(result.normal_text, "new answer")


class TestGptOssDetectorToolCall(CustomTestCase):
    """Test GptOssDetector tool_call raw_text handling."""

    def test_detect_and_parse_tool_call_raw_text(self):
        """Test that tool_call events use raw_text when available."""
        from sglang.srt.parser.reasoning_parser import GptOssDetector

        detector = GptOssDetector()
        # Sequence with CALL...RETURN that produces tool_call events with raw_text
        text = (
            "<|start|><|channel|>analysis<|message|>think<|end|>"
            "<|call|>function_data<|return|>"
            "<|channel|>final<|message|>result<|end|>"
        )
        result = detector.detect_and_parse(text)
        self.assertIn("think", result.reasoning_text)
        # Tool call raw_text and/or final result should be in normal_text
        self.assertIn("result", result.normal_text)

    def test_streaming_tool_call_raw_text(self):
        """Test streaming parse with tool_call events preserving raw_text."""
        from sglang.srt.parser.reasoning_parser import GptOssDetector

        detector = GptOssDetector()
        chunks = [
            "<|start|><|channel|>analysis<|message|>reason<|end|>",
            "<|call|>tool_payload<|return|>",
            "<|channel|>final<|message|>done<|end|>",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk)
            all_reasoning += result.reasoning_text
            all_normal += result.normal_text
        self.assertIn("reason", all_reasoning)
        self.assertIn("done", all_normal)


class TestCohereCommand4DetectorFinish(CustomTestCase):
    """finish() flush for Cohere's custom streaming state machine.

    This detector pins _in_reasoning True for its whole run and tracks phase via
    _reasoning_done, so it overrides finish() rather than inheriting the base
    one, which keys on _in_reasoning."""

    def test_finish_flushes_truncated_reasoning(self):
        """Stream cut mid-thinking (stream_reasoning=False, no <|END_THINKING|>)
        must flush the buffered trace as reasoning instead of dropping it."""
        detector = CohereCommand4Detector(stream_reasoning=False)
        self.assertEqual(
            detector.parse_streaming_increment("partial thinking").reasoning_text,
            "",
        )
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "partial thinking")
        self.assertEqual(end.normal_text, "")

    def test_finish_flushes_answer_tail_as_normal_text(self):
        """Regression guard for the base-class fix: once reasoning has closed, a
        truncated answer tail (stream ended before <|END_TEXT|>) must be flushed
        as normal_text. The base finish() keyed on _in_reasoning would misfile it
        as reasoning because this detector never clears _in_reasoning."""
        detector = CohereCommand4Detector(stream_reasoning=False)
        detector.parse_streaming_increment("thinking<|END_THINKING|>")
        detector.parse_streaming_increment("<|START_TEXT|>the answer")
        end = detector.finish()
        self.assertEqual(end.normal_text, "the answer")
        self.assertEqual(end.reasoning_text, "")


class TestGraniteThinkingDetector(CustomTestCase):
    def setUp(self):
        self.detector = GraniteThinkingDetector()

    def test_leading_newline_stripped(self):
        text = "<think>reasoning</think>\nHello"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "Hello")

    def test_reasoning_only(self):
        text = "<think>reasoning</think>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "")

    def test_force_nonempty_no_swap_when_think_end_present(self):
        """When </think> is present, force_nonempty_content does NOT swap
        even if content is empty after lstrip. Matches HF plugin behavior."""
        detector = GraniteThinkingDetector(force_nonempty_content=True)
        text = "<think>reasoning</think>\n\n"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "")

    def test_force_nonempty_swaps_when_text_ends_at_think_end(self):
        """Content absent right after </think> (e.g. max_tokens cut there) swaps
        like the truncated case; newline-only content still does not."""
        detector = GraniteThinkingDetector(force_nonempty_content=True)
        result = detector.detect_and_parse("<think>reasoning</think>")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "reasoning")

    def test_force_nonempty_content_truncated_reasoning(self):
        detector = GraniteThinkingDetector(force_nonempty_content=True)
        text = "<think>truncated reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, "truncated reasoning")
        self.assertEqual(result.reasoning_text, "")

    def test_plain_text_no_think_tags(self):
        text = "Hello"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, "Hello")
        self.assertEqual(result.reasoning_text, "")

    def test_tool_interrupt(self):
        text = "<think>reasoning<tool_call>get_weather</tool_call>"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "<tool_call>get_weather</tool_call>")

    def test_multiline_reasoning_and_content(self):
        text = "<think>line1\nline2</think>\nresult1\nresult2"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "line1\nline2")
        self.assertEqual(result.normal_text, "result1\nresult2")

    def test_streaming_newlines_preserved_after_content_starts(self):
        self.detector.parse_streaming_increment("<think>")
        self.detector.parse_streaming_increment("r")
        self.detector.parse_streaming_increment("</think>")
        self.detector.parse_streaming_increment("\n")
        self.detector.parse_streaming_increment("Hello")
        result = self.detector.parse_streaming_increment("\nworld")
        self.assertEqual(result.normal_text, "\nworld")

    def test_streaming_no_strip_without_reasoning(self):
        result = self.detector.parse_streaming_increment("\nHello")
        self.assertEqual(result.normal_text, "\nHello")

    def test_streaming_result_is_chunking_independent(self):
        # The empty think block only trips stripped_think_start evidence:
        # reasoning text and pre/post _in_reasoning are all empty/False there.
        for text, exp_r, exp_c in (
            ("<think>r</think>\nHello", "r", "Hello"),
            ("<think></think>\nHello", "", "Hello"),
        ):
            for stream_reasoning in (True, False):
                for chunks in (
                    [text],
                    [text[: text.index("</think>") + len("</think>")], "\nHello"],
                    [
                        "<think>",
                        text[len("<think>") : text.index("</think>")],
                        "</think>",
                        "\nHello",
                    ],
                    list(text),
                ):
                    with self.subTest(
                        text=text, stream_reasoning=stream_reasoning, chunks=chunks
                    ):
                        detector = GraniteThinkingDetector(
                            stream_reasoning=stream_reasoning
                        )
                        all_r = all_c = ""
                        for chunk in chunks:
                            ret = detector.parse_streaming_increment(chunk)
                            all_r += ret.reasoning_text
                            all_c += ret.normal_text
                        end = detector.finish()
                        all_r += end.reasoning_text
                        all_c += end.normal_text
                        self.assertEqual(all_r, exp_r)
                        self.assertEqual(all_c, exp_c)

    def test_reasoning_parser_integration(self):
        parser = ReasoningParser("granite_thinking_parser")
        self.assertIsInstance(parser.detector, GraniteThinkingDetector)
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking</think>\nThe answer"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "The answer")

    def test_enable_thinking_false_swaps_truncated_reasoning(self):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="granite-4.2-30b",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"enable_thinking": False},
        )
        parser = ReasoningParser("granite_thinking_parser", request=request)
        reasoning, normal = parser.parse_non_stream("<think>truncated")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "truncated")


if __name__ == "__main__":
    unittest.main()
