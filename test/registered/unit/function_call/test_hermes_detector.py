"""Unit tests for HermesDetector — no server, no model loading."""

import json
import time

from sglang.srt.environ import envs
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

    def _stream_collect(self, text: str, chunk_size: int, tools=None):
        """Feed ``text`` in fixed-size chunks and collect normal text and calls."""
        tools = self.tools if tools is None else tools
        detector = HermesDetector()
        normal_parts = []
        names = {}
        args_by_idx = {}
        max_buffer_len = 0

        for i in range(0, len(text), chunk_size):
            res = detector.parse_streaming_increment(text[i : i + chunk_size], tools)
            max_buffer_len = max(max_buffer_len, len(detector._buffer))
            if res.normal_text:
                normal_parts.append(res.normal_text)
            for call in res.calls:
                if call.name:
                    self.assertNotIn(call.tool_index, names)
                    names[call.tool_index] = call.name
                if call.parameters:
                    args_by_idx[call.tool_index] = (
                        args_by_idx.get(call.tool_index, "") + call.parameters
                    )

        end_res = detector.finish(tools)
        if end_res.normal_text:
            normal_parts.append(end_res.normal_text)
        for call in end_res.calls:
            if call.name:
                names[call.tool_index] = call.name
            if call.parameters:
                args_by_idx[call.tool_index] = (
                    args_by_idx.get(call.tool_index, "") + call.parameters
                )

        calls = [
            (names[idx], json.loads(args_by_idx[idx])) for idx in sorted(names.keys())
        ]
        return "".join(normal_parts), calls, detector, max_buffer_len

    def test_streaming_matches_batch_across_edge_cases(self):
        large_content = ('line with "quotes", \\slash\\, and spaces\n' * 200)[:8192]
        cases = [
            (
                "large_8kb_argument",
                "<tool_call>\n"
                + json.dumps(
                    {
                        "name": "search",
                        "arguments": {"query": large_content},
                    }
                )
                + "\n</tool_call>",
            ),
            (
                "escaped_chars_and_unicode",
                (
                    '<tool_call>{"name": "search", "arguments": {"query": '
                    '"quote:\\" bs:\\\\ slash:\\/ nl:\\n tab:\\t cr:\\r '
                    "lt:\\u003c cjk:\\u5317\\u4eac emoji:\\uD83D\\uDE00 raw:北京 "
                    'braces:{[}]"}}</tool_call>'
                ),
            ),
            (
                "nested_objects_arrays_and_primitives",
                (
                    '<tool_call>{"name": "get_weather", "arguments": {'
                    '"city": "Paris", "count": 42, "neg": -7, "zero": 0, '
                    '"temp": -12.5e+1, "tiny": 1E-4, "ok": true, "dry": false, '
                    '"note": null, "empty_obj": {}, "empty_arr": [], '
                    '"nested": {"items": [1, {"k": "v"}, [true, null]]}'
                    "}}</tool_call>"
                ),
            ),
            (
                "multiple_sequential_tool_calls",
                (
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "search", "arguments": {"query": "cafes"}}\n</tool_call>'
                ),
            ),
            (
                "arguments_before_name",
                (
                    '<tool_call>{"arguments": {"city": "Berlin", "unit": "celsius"}, '
                    '"name": "get_weather"}</tool_call>'
                ),
            ),
            (
                "parameters_alias_and_extra_keys",
                (
                    '<tool_call>{"id": "call_1", "type": "function", '
                    '"name": "get_weather", "parameters": {"city": "Rome"}, '
                    '"meta": [1, {"ignored": "}"}]}</tool_call>'
                ),
            ),
            (
                "missing_arguments_defaults_to_empty_object",
                '<tool_call>{"name": "get_weather"}</tool_call>',
            ),
            (
                "compact_and_spaced_formatting",
                '<tool_call> \n\t {"name":"get_weather","arguments":{"city":"Osaka","unit":"celsius"}} \n </tool_call>',
            ),
        ]

        for label, text in cases:
            batch = HermesDetector().detect_and_parse(text, self.tools)
            expected_calls = [(c.name, json.loads(c.parameters)) for c in batch.calls]
            for chunk_size in (1, 4, 13, len(text)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    normal, calls, detector, _ = self._stream_collect(text, chunk_size)
                    self.assertEqual(calls, expected_calls)
                    self.assertNotIn("<tool_call>", normal)
                    self.assertNotIn("</tool_call>", normal)
                    self.assertEqual(
                        len(detector.streamed_args_for_tool), len(expected_calls)
                    )
                    for idx, (exp_name, exp_args) in enumerate(expected_calls):
                        self.assertEqual(
                            json.loads(detector.streamed_args_for_tool[idx]), exp_args
                        )
                        self.assertEqual(
                            detector.prev_tool_call_arr[idx]["name"], exp_name
                        )
                        self.assertEqual(
                            detector.prev_tool_call_arr[idx]["arguments"], exp_args
                        )

    def test_streaming_partial_tags_trailing_text_and_tags_inside_strings(self):
        text = (
            "Check x < y and <tool_fake then "
            '<tool_call>{"name": "search", "arguments": '
            '{"query": "literal </tool_call> and <tool_call> inside"}}</tool_call>'
            " Trailing text with <"
        )
        for chunk_size in (1, 3, 7, len(text)):
            with self.subTest(chunk_size=chunk_size):
                normal, calls, _, _ = self._stream_collect(text, chunk_size)
                self.assertEqual(
                    normal,
                    "Check x < y and <tool_fake then  Trailing text with <",
                )
                self.assertEqual(
                    calls,
                    [
                        (
                            "search",
                            {"query": "literal </tool_call> and <tool_call> inside"},
                        )
                    ],
                )

    def test_streaming_segments_preserve_generation_order(self):
        text = (
            'Before <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
            ' Middle <tool_call>{"name": "search", "arguments": {"query": "food"}}</tool_call>'
            " After"
        )
        detector = HermesDetector()
        segments = detector.parse_streaming_segments(text, self.tools)
        segments.extend(detector.finish_streaming_segments(self.tools))
        non_empty = [s for s in segments if s.normal_text or s.calls]
        self.assertEqual(len(non_empty), 3)
        self.assertEqual(non_empty[0].normal_text, "Before ")
        self.assertEqual(non_empty[0].calls[0].name, "get_weather")
        self.assertEqual(non_empty[1].normal_text, " Middle ")
        self.assertEqual(non_empty[1].calls[0].name, "search")
        self.assertEqual(non_empty[2].normal_text, " After")
        self.assertEqual(non_empty[2].calls, [])

    def test_streaming_malformed_and_unknown_tool_recovery(self):
        malformed_then_valid = (
            "<tool_call>not valid json</tool_call>"
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
            " Done"
        )
        for chunk_size in (1, 5, len(malformed_then_valid)):
            with self.subTest(case="malformed", chunk_size=chunk_size):
                normal, calls, _, _ = self._stream_collect(
                    malformed_then_valid, chunk_size
                )
                self.assertEqual(normal, " Done")
                self.assertEqual(calls, [("get_weather", {"city": "Paris"})])

        unknown_then_valid = (
            '<tool_call>{"name": "undefined_fn", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"arguments": {"y": 2}, "name": "undefined_fn"}</tool_call>'
            '<tool_call>{"name": "search", "arguments": {"query": "ok"}}</tool_call>'
        )
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            for chunk_size in (1, 5, len(unknown_then_valid)):
                with self.subTest(case="unknown_dropped", chunk_size=chunk_size):
                    normal, calls, _, _ = self._stream_collect(
                        unknown_then_valid, chunk_size
                    )
                    self.assertEqual(normal, "")
                    self.assertEqual(calls, [("search", {"query": "ok"})])

        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            normal, calls, _, _ = self._stream_collect(unknown_then_valid, 5)
            self.assertEqual(normal, "")
            self.assertEqual(
                calls,
                [
                    ("undefined_fn", {"x": 1}),
                    ("undefined_fn", {"y": 2}),
                    ("search", {"query": "ok"}),
                ],
            )

    def test_streaming_linear_time_large_payload(self):
        """Regression test for O(n^2) streaming re-parse on large tool arguments."""
        content = ("word " * (8192 // 5 + 1))[:8192]
        payload = json.dumps({"name": "search", "arguments": {"query": content}})
        text = f"<tool_call>\n{payload}\n</tool_call>"

        t0 = time.perf_counter()
        normal, calls, _, max_buf_len = self._stream_collect(text, chunk_size=4)
        elapsed = time.perf_counter() - t0

        self.assertEqual(normal, "")
        self.assertEqual(calls, [("search", {"query": content})])
        # Incremental scanning consumes chunks eagerly so the pending buffer
        # stays bounded by partial-tag / escape holdback (O(1) memory).
        self.assertLessEqual(max_buf_len, 32)
        # Linear O(n) takes a few ms; generous bound avoids slow-CI flakes while
        # still catching quadratic re-parsing regressions.
        self.assertLess(elapsed, 0.5)


if __name__ == "__main__":
    import unittest

    unittest.main()
