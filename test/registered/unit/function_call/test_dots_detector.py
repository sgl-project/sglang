import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.dots_detector import DotsToolDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tool(name: str, properties: dict) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description="test tool",
            parameters={"type": "object", "properties": properties},
        ),
    )


class TestDotsToolDetector(unittest.TestCase):
    def test_streaming_buffers_partial_marker_and_emits_all_complete_calls(self):
        tools = [_tool("search", {"query": {"type": "string"}})]
        detector = DotsToolDetector()
        chunks = [
            "visible<dots_func",
            (
                "tion_call>"
                '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
                "</dots_function_call>"
                "<dots_function_call>"
                '<invoke name="search"><parameter name="query">tables</parameter></invoke>'
                "</dots_function_call>"
            ),
        ]

        results = [detector.parse_streaming_increment(chunk, tools) for chunk in chunks]

        self.assertEqual("".join(result.normal_text for result in results), "visible")
        calls = [call for result in results for call in result.calls]
        self.assertEqual([call.tool_index for call in calls], [0, 1])
        self.assertEqual(
            [json.loads(call.parameters) for call in calls],
            [
                {"query": "chairs"},
                {"query": "tables"},
            ],
        )

    def test_streaming_filters_unknown_tools_and_surfaces_the_content(self):
        tools = [_tool("search", {"query": {"type": "string"}})]
        detector = DotsToolDetector()
        text = (
            "<dots_function_call>"
            '<invoke name="ghost"><parameter name="query">chairs</parameter></invoke>'
            "</dots_function_call>"
        )

        result = detector.parse_streaming_increment(text, tools)

        self.assertEqual(result.calls, [])
        self.assertIn("ghost", result.normal_text)
        self.assertEqual(detector._buffer, "")

    def test_streaming_malformed_block_does_not_block_a_later_valid_call(self):
        tools = [_tool("search", {"query": {"type": "string"}})]
        detector = DotsToolDetector()

        malformed = detector.parse_streaming_increment(
            "<dots_function_call>garbage</dots_function_call>", tools
        )
        valid = detector.parse_streaming_increment(
            "<dots_function_call>"
            '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
            "</dots_function_call>",
            tools,
        )

        self.assertEqual(malformed.calls, [])
        self.assertEqual(malformed.normal_text, "garbage")
        self.assertEqual([call.name for call in valid.calls], ["search"])

    def test_closing_markers_inside_parameter_value_are_text(self):
        """Closing markers in a string argument must not end the call early."""
        tools = [_tool("search", {"query": {"type": "string"}})]
        for value in (
            "a </invoke> b",
            "a </dots_function_call> b",
            "a </parameter> b",
            "a </invoke> b </dots_function_call> c",
        ):
            with self.subTest(value=value):
                text = (
                    "<dots_function_call>"
                    f'<invoke name="search"><parameter name="query">{value}'
                    "</parameter></invoke>"
                    '<invoke name="search"><parameter name="query">tables'
                    "</parameter></invoke>"
                    "</dots_function_call>"
                )
                result = DotsToolDetector().detect_and_parse(text, tools)
                self.assertEqual(
                    [json.loads(call.parameters) for call in result.calls],
                    [{"query": value}, {"query": "tables"}],
                )

    def test_streaming_closing_marker_inside_value_split_across_chunks(self):
        """An in-value end marker split across chunks emits nothing early."""
        tools = [_tool("search", {"query": {"type": "string"}})]
        detector = DotsToolDetector()
        text = (
            "<dots_function_call>"
            '<invoke name="search"><parameter name="query">'
            "a </dots_function_call> b</parameter></invoke>"
            "</dots_function_call>"
        )
        cut = text.index("</dots") + 3

        early = detector.parse_streaming_increment(text[:cut], tools)
        rest = detector.parse_streaming_increment(text[cut:], tools)

        self.assertEqual(early.calls, [])
        self.assertEqual(early.normal_text, "")
        self.assertEqual(rest.normal_text, "")
        self.assertEqual(
            [json.loads(call.parameters) for call in rest.calls],
            [{"query": "a </dots_function_call> b"}],
        )

    def test_streaming_emits_complete_json_body_before_end_marker_without_duplication(
        self,
    ):
        tools = [_tool("search", {"query": {"type": "string"}})]
        detector = DotsToolDetector()

        opening = detector.parse_streaming_increment("<dots_function_call>", tools)
        body = detector.parse_streaming_increment(
            '{"name":"search","arguments":{"query":"chairs"}}', tools
        )
        closing = detector.parse_streaming_increment("</dots_function_call>", tools)

        self.assertEqual(opening.calls, [])
        self.assertEqual([call.name for call in body.calls], ["search", None])
        self.assertEqual(
            "".join(call.parameters for call in body.calls), '{"query": "chairs"}'
        )
        self.assertEqual(closing.calls, [])


if __name__ == "__main__":
    unittest.main()
