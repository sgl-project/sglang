"""Intern-S1 tool calls use adjacent start markers; spaced markers must still parse.

Intern-S1 / Intern-S1-mini write `<|action_start|><|plugin|>` with no space.
Detokenizers that insert a space between those special tokens still emit the
legacy `<|action_start|> <|plugin|>` form. Missing either form leaks the raw
markup into content and drops the call.
"""

import json

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="get_weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
    ),
    Tool(
        type="function",
        function=Function(
            name="get_time",
            parameters={
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        ),
    ),
]

CALL_JSON = '{"name": "get_weather", "parameters": {"city": "Paris"}}'
TIME_JSON = '{"name": "get_time", "parameters": {"timezone": "UTC"}}'
ADJACENT = "<|action_start|><|plugin|>"
SPACED = "<|action_start|> <|plugin|>"
END = "<|action_end|>"


def _call(start: str, payload: str = CALL_JSON) -> str:
    return f"{start}\n{payload}{END}"


def _stream(chunks):
    detector = InternlmDetector()
    content, names, arguments = "", [], []
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk, TOOLS)
        content += result.normal_text
        for call in result.calls:
            if call.name:
                names.append(call.name)
            if call.parameters:
                arguments.append(call.parameters)
    return content, names, arguments


class TestInternlmDetector(CustomTestCase):
    def setUp(self):
        self.detector = InternlmDetector()
        self.tools = TOOLS

    def test_adjacent_markers_parse_non_stream(self):
        """Intern-S1 output with no space between start markers must yield the
        call and keep the leading text; otherwise the markup is returned as
        content and tool_calls stays empty."""
        text = f"Hi{_call(ADJACENT)}"
        self.assertTrue(self.detector.has_tool_call(text))
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, "Hi")
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in result.calls],
            [("get_weather", {"city": "Paris"})],
        )

        parser = FunctionCallParser(tools=self.tools, tool_call_parser="interns1")
        content, calls = parser.parse_non_stream(text)
        self.assertEqual(content, "Hi")
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in calls],
            [("get_weather", {"city": "Paris"})],
        )

    def test_spaced_markers_still_parse_non_stream(self):
        """The legacy spaced start marker must keep parsing after adjacent
        markers are accepted."""
        text = f"Hi{_call(SPACED)}"
        self.assertTrue(self.detector.has_tool_call(text))
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, "Hi")
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in result.calls],
            [("get_weather", {"city": "Paris"})],
        )

    def test_adjacent_markers_parse_multiple_calls(self):
        text = f"Hi{_call(ADJACENT)}{_call(ADJACENT, TIME_JSON)}"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, "Hi")
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in result.calls],
            [
                ("get_weather", {"city": "Paris"}),
                ("get_time", {"timezone": "UTC"}),
            ],
        )

    def test_adjacent_markers_stream_across_chunk_boundaries(self):
        """Streaming must hold a start marker split inside
        `<|action_start|><|plugin|>` and still emit the call, including when
        the two tokens arrive in separate chunks."""
        body = f"\n{CALL_JSON}{END}"
        cases = {
            "token_boundary": ["Hi", "<|action_start|>", "<|plugin|>", body],
            "split_inside_plugin": ["Hi<|action_start|><|pl", f"ugin|>{body}"],
            "split_inside_action_start": ["Hi<|action_st", f"art|><|plugin|>{body}"],
            "char_by_char_marker": ["Hi", *list(ADJACENT), body],
        }
        for name, chunks in cases.items():
            with self.subTest(split=name):
                content, names, arguments = _stream(chunks)
                self.assertEqual(content, "Hi")
                self.assertEqual(names, ["get_weather"])
                self.assertEqual(json.loads("".join(arguments)), {"city": "Paris"})
                self.assertNotIn("<|action_start|>", content)
                self.assertNotIn("<|plugin|>", content)

    def test_spaced_markers_stream_across_chunk_boundaries(self):
        """A streamed spaced marker, including a chunk that ends on the space
        between the two tokens, must still produce the call."""
        body = f"\n{CALL_JSON}{END}"
        cases = {
            "token_boundary": ["Hi", "<|action_start|>", " ", "<|plugin|>", body],
            "chunk_ends_on_space": ["Hi<|action_start|> ", f"<|plugin|>{body}"],
        }
        for name, chunks in cases.items():
            with self.subTest(split=name):
                content, names, arguments = _stream(chunks)
                self.assertEqual(content, "Hi")
                self.assertEqual(names, ["get_weather"])
                self.assertEqual(json.loads("".join(arguments)), {"city": "Paris"})

    def test_structure_info_matches_adjacent_start_marker(self):
        """Constrained decoding must trigger on the adjacent markers Intern-S1
        emits, and a call built from that structure must parse."""
        info = self.detector.structure_info()("get_weather")
        self.assertTrue(info.begin.startswith(ADJACENT))
        self.assertEqual(info.trigger, ADJACENT)
        self.assertTrue(self.detector.has_tool_call(info.begin))
        text = info.begin + '{"city": "Paris"}' + info.end
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in result.calls],
            [("get_weather", {"city": "Paris"})],
        )

    def test_plain_text_is_unchanged(self):
        text = "The weather in Paris is sunny."
        self.assertFalse(self.detector.has_tool_call(text))
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.calls, [])
        content, names, _ = _stream(["The weather", " in Paris", " is sunny."])
        self.assertEqual(content, text)
        self.assertEqual(names, [])


if __name__ == "__main__":
    import unittest

    unittest.main()
