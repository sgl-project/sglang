"""Streaming and non-streaming parsing for GigaChat3 / GigaChat3.1 tool calls."""

import json
import unittest

from sglang.srt.function_call.gigachat3_detector import GigaChat3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import weather_and_search_tools

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAYLOAD = '{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}'
EXPECTED_ARGS = {"city": "Tokyo", "unit": "celsius"}


def _parse_non_stream(text, tools):
    result = GigaChat3Detector().detect_and_parse(text, tools)
    calls = [(c.tool_index, c.name, json.loads(c.parameters)) for c in result.calls]
    return result.normal_text, calls


def _parse_stream(chunks, tools):
    detector = GigaChat3Detector()
    normal_parts = []
    calls = []
    for step in list(detector.parse_streaming_segments(c, tools) for c in chunks):
        for result in step:
            normal_parts.append(result.normal_text)
            calls.extend(result.calls)
    for result in detector.finish_streaming_segments(tools):
        normal_parts.append(result.normal_text)
        calls.extend(result.calls)

    merged = {}
    for call in calls:
        entry = merged.setdefault(call.tool_index, {"name": "", "parameters": ""})
        if call.name:
            entry["name"] += call.name
        if call.parameters:
            entry["parameters"] += call.parameters
    parsed_calls = [
        (index, entry["name"], json.loads(entry["parameters"]))
        for index, entry in sorted(merged.items())
    ]
    return "".join(normal_parts), parsed_calls, detector


class TestGigaChat3Detector(unittest.TestCase):
    def setUp(self):
        self.tools = weather_and_search_tools()

    def _assert_all_chunkings(self, text, expected_text, expected_calls):
        self.assertEqual(
            _parse_non_stream(text, self.tools), (expected_text, expected_calls)
        )
        chunkings = [[text[:i], text[i:]] for i in range(len(text) + 1)]
        chunkings.extend([[text], list(text)])
        for chunks in chunkings:
            with self.subTest(chunks=chunks):
                self.assertEqual("".join(chunks), text)
                normal, calls, _ = _parse_stream(chunks, self.tools)
                self.assertEqual((normal, calls), (expected_text, expected_calls))

    def test_gigachat3_tool_call_with_and_without_content(self):
        expected = [(0, "get_weather", EXPECTED_ARGS)]
        self._assert_all_chunkings(
            f"<|message_sep|>\n\nfunction call<|role_sep|>\n{PAYLOAD}",
            "",
            expected,
        )
        self._assert_all_chunkings(
            f"I'll check.<|message_sep|>\n\nfunction call<|role_sep|>\n{PAYLOAD}</s>",
            "I'll check.",
            expected,
        )

    def test_gigachat3_tool_call_without_message_sep(self):
        self._assert_all_chunkings(
            f"function call<|role_sep|>\n{PAYLOAD}",
            "",
            [(0, "get_weather", EXPECTED_ARGS)],
        )

    def test_gigachat31_tool_call_with_and_without_content(self):
        expected = [(0, "get_weather", EXPECTED_ARGS)]
        self._assert_all_chunkings(
            f"<|function_call|>{PAYLOAD}",
            "",
            expected,
        )
        self._assert_all_chunkings(
            f"I'll check.<|function_call|>{PAYLOAD}",
            "I'll check.",
            expected,
        )

    def test_plain_text_and_partial_marker_at_stream_end(self):
        for text in ("How can I help you today?", "Use a <|func", "abc<|message_"):
            self._assert_all_chunkings(text, text, [])

    def test_streamed_args_tracked_for_end_of_stream_flush(self):
        text = f"<|function_call|>{PAYLOAD}"
        _, _, detector = _parse_stream([text], self.tools)
        self.assertEqual(detector.prev_tool_call_arr[0]["arguments"], EXPECTED_ARGS)
        self.assertEqual(json.loads(detector.streamed_args_for_tool[0]), EXPECTED_ARGS)

    def test_arguments_with_nested_braces_and_trailing_whitespace(self):
        payload = '{\n  "name": "get_weather",\n  "arguments": {"city": "a } b"}\n}\n'
        self._assert_all_chunkings(
            f"<|function_call|>{payload}",
            "",
            [(0, "get_weather", {"city": "a } b"})],
        )

    def test_outer_name_when_arguments_come_first_with_nested_name(self):
        for outer_name, nested_name in (
            ("get_weather", "search"),
            ("search", "get_weather"),
        ):
            args = {"name": nested_name, "query": "Tokyo"}
            payload_args_first = json.dumps(
                {"arguments": args, "name": outer_name}, separators=(",", ":")
            )
            payload_name_first = json.dumps(
                {"name": outer_name, "arguments": args}, separators=(",", ":")
            )
            tool_index = next(
                i for i, tool in enumerate(self.tools) if tool.function.name == outer_name
            )
            for payload in (payload_args_first, payload_name_first):
                with self.subTest(payload=payload):
                    text = f"<|function_call|>{payload}"
                    self.assertEqual(
                        _parse_non_stream(text, self.tools),
                        ("", [(tool_index, outer_name, args)]),
                    )
                    chunkings = [[text[:i], text[i:]] for i in range(len(text) + 1)]
                    chunkings.extend([[text], list(text)])
                    for chunks in chunkings:
                        with self.subTest(chunks=chunks):
                            normal, calls, _ = _parse_stream(chunks, self.tools)
                            self.assertEqual(
                                (normal, calls), ("", [(0, outer_name, args)])
                            )

        # The outer tool name must be emitted in full before any argument delta,
        # even when the entire arguments object streams in ahead of it.
        detector = GigaChat3Detector()
        events = []
        for ch in f"<|function_call|>{payload_args_first}":
            for result in detector.parse_streaming_segments(ch, self.tools):
                events.extend(result.calls)
        self.assertEqual(events[0].name, outer_name)
        self.assertEqual(events[0].parameters, "")
        self.assertTrue(all(e.name is None for e in events[1:]))


if __name__ == "__main__":
    unittest.main()
