import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.dots_detector import DotsToolDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tool(name: str, properties: dict, defs: dict | None = None) -> Tool:
    parameters = {"type": "object", "properties": properties}
    if defs is not None:
        parameters["$defs"] = defs
    return Tool(
        type="function",
        function=Function(
            name=name,
            description="test tool",
            parameters=parameters,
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

    def test_string_argument_keeps_whitespace_beyond_template_framing(self):
        # The template frames each value with one newline on each side;
        # indentation and a final newline inside are part of the string.
        tools = [
            _tool(
                "edit",
                {"old_str": {"type": "string"}, "count": {"type": "integer"}},
            )
        ]
        old_str = "    if x:\n        return 1\n"
        text = (
            "<dots_function_call>\n"
            '<invoke name="edit">\n'
            f'<parameter name="old_str">\n{old_str}\n</parameter>'
            '<parameter name="count">\n 42 \n</parameter>\n'
            "</invoke>\n</dots_function_call>"
        )

        for result in (
            DotsToolDetector().detect_and_parse(text, tools),
            DotsToolDetector().parse_streaming_increment(text, tools),
        ):
            self.assertEqual(
                json.loads(result.calls[0].parameters),
                {"old_str": old_str, "count": 42},
            )

    def test_string_union_null_ref_first_keeps_whitespace(self):
        # A $ref to a null type listed before the string member (and a
        # description-only allOf entry) must not mask the string type.
        old_str = "    if x:\n        return 1\n"
        text = (
            "<dots_function_call>\n"
            '<invoke name="edit">\n'
            f'<parameter name="old_str">\n{old_str}\n</parameter>'
            "</invoke>\n</dots_function_call>"
        )
        schemas = [
            (
                {"anyOf": [{"$ref": "#/$defs/Null"}, {"type": "string"}]},
                {"Null": {"type": "null"}},
            ),
            ({"allOf": [{"description": "old text"}, {"type": "string"}]}, None),
        ]
        for schema, defs in schemas:
            with self.subTest(schema=schema):
                tools = [_tool("edit", {"old_str": schema}, defs)]
                result = DotsToolDetector().detect_and_parse(text, tools)
                self.assertEqual(
                    json.loads(result.calls[0].parameters), {"old_str": old_str}
                )


if __name__ == "__main__":
    unittest.main()
