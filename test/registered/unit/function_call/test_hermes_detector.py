"""Unit tests for HermesDetector — no server, no model loading."""

import json

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


class TestHermesDetector(CustomTestCase):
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
                            "unit": {
                                "type": "string",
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
                    description="Search the web",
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
        ]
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

    def test_argument_containing_end_token_keeps_sibling_calls(self):
        """A literal end token inside a string argument is part of that call.

        The closer inside the JSON string must not end the span, and a later
        valid call in the same message must still be returned.
        """
        text = (
            '<tool_call>{"name": "search", "arguments": {"query": "explain the </tool_call> token"}}</tool_call>'
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(
            [call.name for call in result.calls], ["search", "get_weather"]
        )
        self.assertEqual(
            json.loads(result.calls[0].parameters)["query"],
            "explain the </tool_call> token",
        )
        self.assertEqual(
            json.loads(result.calls[1].parameters)["city"],
            "Beijing",
        )
        self.assertEqual(result.normal_text, "")

    def test_newline_wrapped_call_with_end_token_in_argument(self):
        """A newline after the marker is still one JSON value.

        Models emit ``<tool_call>`` and ``</tool_call>`` on their own lines.
        Whitespace there must not hide a string that contains the closer.
        """
        text = (
            '<tool_call>\n{"name": "search", "arguments": {"query": "see </tool_call> here"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(
            [call.name for call in result.calls], ["search", "get_weather"]
        )
        self.assertEqual(
            json.loads(result.calls[0].parameters)["query"],
            "see </tool_call> here",
        )
        self.assertEqual(result.normal_text, "")

    def test_malformed_call_does_not_drop_valid_sibling(self):
        """One span that is not JSON stays in content; a valid sibling is kept."""
        bad = "<tool_call>not valid json</tool_call>"
        good = '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        for label, text in (
            ("bad-then-good", bad + good),
            ("good-then-bad", good + bad),
        ):
            with self.subTest(order=label):
                result = HermesDetector().detect_and_parse(text, self.tools)
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].name, "get_weather")
                self.assertEqual(
                    json.loads(result.calls[0].parameters)["city"], "Beijing"
                )
                self.assertEqual(result.normal_text, bad)

    def test_final_call_without_closer(self):
        """A finished JSON value with no closer is still a call.

        ``</tool_call>`` is a stop sequence, and generation can end on the
        JSON. Whitespace after the value is the same case. Other trailing
        text is not.
        """
        open_weather = (
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        )
        closed_search = (
            '<tool_call>{"name": "search", "arguments": {"query": "restaurants"}}'
            "</tool_call>"
        )
        cases = {
            "single": (open_weather, ["get_weather"]),
            "last-open": (closed_search + open_weather, ["search", "get_weather"]),
        }
        for name, (text, names) in cases.items():
            direct = HermesDetector().detect_and_parse(text, self.tools)
            self.assertEqual([call.name for call in direct.calls], names)
            self.assertEqual(json.loads(direct.calls[-1].parameters)["city"], "Beijing")
            self.assertEqual(direct.normal_text, "")
            for chunking in ("chars", "whole"):
                with self.subTest(case=name, chunking=chunking):
                    normal, streamed = self._streamed(text, chunking)
                    self.assertEqual(normal, "")
                    self.assertEqual(
                        streamed,
                        [(call.name, call.parameters) for call in direct.calls],
                    )

        padded = HermesDetector().detect_and_parse(open_weather + " \n", self.tools)
        self.assertEqual([call.name for call in padded.calls], ["get_weather"])
        self.assertEqual(padded.normal_text, "")

        junk = open_weather + " trailing"
        rejected = HermesDetector().detect_and_parse(junk, self.tools)
        self.assertEqual(rejected.calls, [])
        self.assertEqual(rejected.normal_text, junk)

    def _streamed(self, text: str, chunking: str):
        detector = HermesDetector()
        chunks = [text] if chunking == "whole" else list(text)
        normal = ""
        calls = []
        for chunk in chunks:
            for result in detector.parse_streaming_segments(chunk, self.tools):
                normal += result.normal_text
                calls.extend(result.calls)
        finished = detector.finish(self.tools)
        normal += finished.normal_text
        calls.extend(finished.calls)

        assembled = {}
        order = []
        for call in calls:
            slot = assembled.get(call.tool_index)
            if slot is None:
                slot = {"name": None, "parameters": ""}
                assembled[call.tool_index] = slot
                order.append(call.tool_index)
            if call.name:
                slot["name"] = call.name
            if call.parameters:
                slot["parameters"] += call.parameters
        return normal, [
            (assembled[i]["name"], assembled[i]["parameters"]) for i in order
        ]

    def test_streaming_matches_non_streaming(self):
        """Character-sized and whole-buffer streams match one-shot parsing."""
        bad = "<tool_call>not valid json</tool_call>"
        weather = '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        search = '<tool_call>{"name": "search", "arguments": {"query": "explain the </tool_call> token"}}</tool_call>'
        cases = {
            "end-token-in-argument": search + weather,
            "two-valid-calls": weather
            + search.replace("explain the </tool_call> token", "restaurants"),
            "bad-then-good": bad + weather,
            "good-then-bad": weather + bad,
        }
        for name, text in cases.items():
            direct = HermesDetector().detect_and_parse(text, self.tools)
            expected = [(call.name, call.parameters) for call in direct.calls]
            for chunking in ("chars", "whole"):
                with self.subTest(case=name, chunking=chunking):
                    normal, streamed = self._streamed(text, chunking)
                    self.assertEqual(normal, direct.normal_text)
                    self.assertEqual(streamed, expected)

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

    def test_streaming_split_closer_before_next_call(self):
        """A closer split before the next call is not content.

        ``</tool_call>`` may break as ``</tool`` then ``_call><tool_call>...``.
        The parked prefix and the tail must be stripped together.
        """
        chunks = [
            "Sure. ",
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}',
            "</tool",
            '_call><tool_call>{"name": "search", "arguments": {"query": "news"}}',
            "</tool_call>",
        ]
        normal, calls = self._parse_stream_chunks(chunks)
        self.assertEqual(normal, "Sure. ")
        self.assertEqual(
            calls,
            [
                ("get_weather", {"city": "Paris"}),
                ("search", {"query": "news"}),
            ],
        )

    def test_streaming_closer_split_at_other_positions(self):
        """Other breaks of ``</tool_call>`` are stripped the same way."""
        weather = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}'
        search_tail = '<tool_call>{"name": "search", "arguments": {"query": "news"}}'
        expected = [
            ("get_weather", {"city": "Paris"}),
            ("search", {"query": "news"}),
        ]
        splits = {
            "lt": ("<", "/tool_call>" + search_tail),
            "tool-c": ("</tool_c", "all>" + search_tail),
            "after-note": ("Note </tool", "_call>" + search_tail),
        }
        for name, (left, right) in splits.items():
            with self.subTest(split=name):
                normal, calls = self._parse_stream_chunks(
                    ["Sure. ", weather, left, right, "</tool_call>"]
                )
                prefix = "Sure. Note " if name == "after-note" else "Sure. "
                self.assertEqual(normal, prefix)
                self.assertEqual(calls, expected)

    def test_streaming_partial_marker_then_plain_text(self):
        """A parked prefix that the next chunk does not close is still text."""
        normal, calls = self._parse_stream_chunks(["See ", "</to", "ol is fun"])
        self.assertEqual(normal, "See </tool is fun")
        self.assertEqual(calls, [])

    def test_streaming_partial_marker_then_text_and_call(self):
        """Text that merely starts like a closer stays in front of the call."""
        chunks = [
            "</to",
            'ol is fun <tool_call>{"name": "search", "arguments": {"query": "news"}}',
            "</tool_call>",
        ]
        normal, calls = self._parse_stream_chunks(chunks)
        self.assertEqual(normal, "</tool is fun ")
        self.assertEqual(calls, [("search", {"query": "news"})])

    def test_streaming_unfinished_closer_prefix_before_call_is_content(self):
        """``</`` directly before ``<tool_call>`` cannot finish the closer."""
        chunks = [
            'hello </<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}',
        ]
        normal, calls = self._parse_stream_chunks(chunks)
        self.assertEqual(normal, "hello </")
        self.assertEqual(calls, [("get_weather", {"city": "Paris"})])

    def _parse_stream_chunks(self, chunks):
        parser = FunctionCallParser(tools=self.tools, tool_call_parser="hermes")
        normal = ""
        streamed = []
        for chunk in chunks:
            text, calls = parser.parse_stream_chunk(chunk)
            normal += text
            streamed.extend(calls)
        assembled = {}
        order = []
        for call in streamed:
            slot = assembled.get(call.tool_index)
            if slot is None:
                slot = {"name": None, "parameters": ""}
                assembled[call.tool_index] = slot
                order.append(call.tool_index)
            if call.name:
                slot["name"] = call.name
            if call.parameters:
                slot["parameters"] += call.parameters
        return normal, [
            (assembled[i]["name"], json.loads(assembled[i]["parameters"]))
            for i in order
        ]


if __name__ == "__main__":
    import unittest

    unittest.main()
