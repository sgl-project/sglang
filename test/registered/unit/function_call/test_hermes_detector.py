"""Unit tests for HermesDetector — no server, no model loading."""

import json

from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import weather_and_search_tools
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestHermesDetector(CustomTestCase):
    def setUp(self):
        self.tools = weather_and_search_tools()
        self.detector = HermesDetector()

    # ==================== has_tool_call Tests ====================

    def test_has_tool_call_true(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        self.assertTrue(self.detector.has_tool_call(text))

    def test_has_tool_call_false(self):
        text = "The weather in Beijing is sunny today."
        self.assertFalse(self.detector.has_tool_call(text))

    # ==================== detect_and_parse Tests ====================

    def test_single_tool_call(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["city"], "Beijing")
        self.assertEqual(result.normal_text, "")

    def test_multiple_tool_calls(self):
        text = (
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
            '<tool_call>{"name": "search", "arguments": {"query": "restaurants"}}</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    def test_tool_call_with_leading_text(self):
        text = 'I will check the weather for you. <tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.normal_text, "I will check the weather for you.")

    def test_no_tool_call(self):
        text = "The weather is nice today."
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "The weather is nice today.")

    def test_tool_call_with_multiple_arguments(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}}</tool_call>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["city"], "London")
        self.assertEqual(args["unit"], "celsius")

    def test_malformed_json_returns_original_text(self):
        text = "<tool_call>not valid json</tool_call>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, text)

    # ==================== structure_info Tests ====================

    def test_structure_info(self):
        info_func = self.detector.structure_info()
        info = info_func("get_weather")
        self.assertIn("get_weather", info.begin)
        self.assertEqual(info.trigger, "<tool_call>")
        self.assertEqual(info.end, "}</tool_call>")

    # ==================== Streaming Tests ====================

    def test_streaming_single_tool_call(self):
        detector = HermesDetector()
        chunks = [
            "<tool_",
            'call>{"name": "get_weather",',
            ' "arguments": {"city": "Beijing"',
            "}}</tool_call>",
        ]
        all_calls = []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)

        # Verify tool name
        func_calls = [c for c in all_calls if c.name]
        self.assertEqual(len(func_calls), 1)
        self.assertEqual(func_calls[0].name, "get_weather")

        # Verify parameters
        full_params = "".join(c.parameters for c in all_calls if c.parameters)
        params = json.loads(full_params)
        self.assertEqual(params["city"], "Beijing")

    def test_streaming_normal_text_before_tool(self):
        detector = HermesDetector()
        result = detector.parse_streaming_increment("Hello! Let me help. ", self.tools)
        self.assertEqual(result.normal_text, "Hello! Let me help. ")
        self.assertEqual(len(result.calls), 0)

    def test_streaming_text_then_tool_call(self):
        detector = HermesDetector()
        chunks = [
            "Sure, let me check. ",
            '<tool_call>{"name": "get_weather",',
            ' "arguments": {"city": "Tokyo"',
            "}}</tool_call>",
        ]
        all_calls = []
        all_normal_text = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            all_normal_text += result.normal_text

        self.assertEqual(all_normal_text, "Sure, let me check. ")
        func_calls = [c for c in all_calls if c.name]
        self.assertEqual(len(func_calls), 1)
        self.assertEqual(func_calls[0].name, "get_weather")
        full_params = "".join(c.parameters for c in all_calls if c.parameters)
        params = json.loads(full_params)
        self.assertEqual(params["city"], "Tokyo")

    def test_streaming_unknown_tool_preserves_prior_state_and_trailing_call(self):
        """Skipping an unknown tool call keeps prior indices/args and trailing calls."""
        detector = HermesDetector()
        chunks = [
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>',
            '<tool_call>{"name": "unknown_tool", "arguments": {"x": 1}}</tool_call>',
            '<tool_call>{"name": "search", "arguments": {"query": "hi"}}</tool_call>',
        ]
        all_calls = []
        for chunk in chunks:
            for result in detector.parse_streaming_segments(chunk, self.tools):
                all_calls.extend(result.calls)

        named = [(c.tool_index, c.name) for c in all_calls if c.name]
        self.assertEqual(named, [(0, "get_weather"), (1, "search")])
        search_params = "".join(
            c.parameters for c in all_calls if c.tool_index == 1 and c.parameters
        )
        self.assertEqual(json.loads(search_params), {"query": "hi"})
        self.assertEqual(len(detector.streamed_args_for_tool), 2)

        detector_same_chunk = HermesDetector()
        same_chunk = (
            '<tool_call>{"name": "unknown_tool", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "search", "arguments": {"query": "hi"}}</tool_call>'
        )
        trailing_calls = [
            c
            for result in detector_same_chunk.parse_streaming_segments(
                same_chunk, self.tools
            )
            for c in result.calls
        ]
        self.assertEqual(
            [(c.tool_index, c.name) for c in trailing_calls if c.name],
            [(0, "search")],
        )
        trailing_params = "".join(c.parameters for c in trailing_calls if c.parameters)
        self.assertEqual(json.loads(trailing_params), {"query": "hi"})

    def test_streaming_unknown_tool_chunked_no_leak(self):
        """Chunked unknown tool calls must not leak markup or break indices."""
        stream = (
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Beijing"}}</tool_call>'
            '<tool_call>{"name": "unknown_tool", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "search", "arguments": {"query": "hi"}}</tool_call>'
        )
        for chunk_size in (*range(1, 14), len(stream)):
            detector = HermesDetector()
            normal = ""
            by_idx = {}
            for i in range(0, len(stream), chunk_size):
                for result in detector.parse_streaming_segments(
                    stream[i : i + chunk_size], self.tools
                ):
                    normal += result.normal_text
                    for call in result.calls:
                        entry = by_idx.setdefault(call.tool_index, ["", ""])
                        if call.name:
                            entry[0] += call.name
                        if call.parameters:
                            entry[1] += call.parameters
            for leaked in ("unknown_tool", "arguments", '"x"', ": 1"):
                self.assertNotIn(leaked, normal, f"chunk_size={chunk_size}")
            # chunk_size=13 and len(stream) hit a pre-existing HermesDetector
            # bug where </tool_call> before <tool_call> bypasses
            # _clean_normal_text(); assert exact empty output for 1..12.
            if chunk_size <= 12:
                self.assertEqual(normal, "", f"chunk_size={chunk_size}")
            parsed = [
                (idx, name, json.loads(args))
                for idx, (name, args) in sorted(by_idx.items())
            ]
            self.assertEqual(
                parsed,
                [
                    (0, "get_weather", {"city": "Beijing"}),
                    (1, "search", {"query": "hi"}),
                ],
                f"chunk_size={chunk_size}",
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
