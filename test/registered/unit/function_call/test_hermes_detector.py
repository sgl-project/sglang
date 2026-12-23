"""Unit tests for HermesDetector — no server, no model loading."""

import json

from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool, weather_and_search_tools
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

    def test_streaming_unclosed_tool_call_matches_batch(self):
        # A quoted snippet ends before the JSON object and </tool_call> are
        # complete. Batch parsing returns the whole text and no call; streaming
        # must not emit a call or drop the text after the marker.
        tools = [
            function_tool(
                name="ping", parameters={"type": "object", "properties": {}}
            )
        ]
        text = 'Snippet:\n```xml\n<tool_call>{"name": "ping"\n```\nDone.'
        batch = HermesDetector().detect_and_parse(text, tools)

        detector = HermesDetector()
        calls, normal_text = [], ""
        for i in range(0, len(text), 3):
            result = detector.parse_streaming_increment(text[i : i + 3], tools)
            calls.extend(result.calls)
            normal_text += result.normal_text
        final = detector.finish(tools)
        calls.extend(final.calls)
        normal_text += final.normal_text

        self.assertEqual(batch.calls, [])
        self.assertEqual(calls, [])
        self.assertEqual(normal_text, text)
        self.assertEqual(detector._buffer, "")

    def test_streaming_zero_argument_call_matches_batch(self):
        tools = [
            function_tool(
                name="ping", parameters={"type": "object", "properties": {}}
            )
        ]
        text = '<tool_call>{"name": "ping"}</tool_call>'
        batch = HermesDetector().detect_and_parse(text, tools)

        detector = HermesDetector()
        calls, normal_text = [], ""
        for i in range(0, len(text), 3):
            result = detector.parse_streaming_increment(text[i : i + 3], tools)
            calls.extend(result.calls)
            normal_text += result.normal_text
        final = detector.finish(tools)
        calls.extend(final.calls)
        normal_text += final.normal_text

        self.assertEqual(normal_text, "")
        self.assertEqual(batch.calls[0].name, "ping")
        self.assertEqual(json.loads(batch.calls[0].parameters), {})
        self.assertEqual(calls[0].name, "ping")
        self.assertEqual(calls[0].parameters, "")
        self.assertEqual(json.loads("".join(c.parameters for c in calls[1:])), {})
        self.assertEqual(detector._buffer, "")


if __name__ == "__main__":
    import unittest

    unittest.main()
