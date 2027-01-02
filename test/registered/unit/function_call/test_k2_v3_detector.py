import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.k2_v3_detector import K2V3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def make_weather_tool() -> Tool:
    return Tool(
        type="function",
        function=Function(
            name="get_weather",
            description="Get weather",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "options": {"type": "object"},
                },
            },
        ),
    )


def make_reasoning_with_tool_marker(tag: str) -> str:
    return (
        f"<ifm|{tag}>Consider "
        "<ifm|tool_call>get_weather"
        "<ifm|arg_key>city</ifm|arg_key>"
        "<ifm|arg_value>Boston</ifm|arg_value>"
        "</ifm|tool_call> as hypothetical text."
        f"</ifm|{tag}>\n"
    )


def make_write_file_tool() -> Tool:
    return Tool(
        type="function",
        function=Function(
            name="write_file",
            description="Write text to a file",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["path", "text"],
            },
        ),
    )


class TestK2V3Detector(CustomTestCase):
    def setUp(self):
        self.tools = [make_weather_tool(), make_write_file_tool()]

    def test_xml_and_typed_values(self):
        text = (
            "<ifm|tool_call>get_weather\n"
            "<ifm|arg_key>city</ifm|arg_key>\n"
            "<ifm|arg_type>string</ifm|arg_type>\n"
            "<ifm|arg_value>  Boston  </ifm|arg_value>\n"
            "<ifm|arg_key>days</ifm|arg_key>\n"
            "<ifm|arg_type>integer</ifm|arg_type>\n"
            "<ifm|arg_value>3</ifm|arg_value>\n"
            "<ifm|arg_key>options</ifm|arg_key>\n"
            '<ifm|arg_value>{"units": "metric"}</ifm|arg_value>\n'
            "</ifm|tool_call>"
        )
        result = K2V3Detector().detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {
                "city": "  Boston  ",
                "days": 3,
                "options": {"units": "metric"},
            },
        )

    def test_json_content_is_detected_from_wire(self):
        wire = (
            "<ifm|tool_calls>\n<ifm|tool_call>"
            '{"name":"get_weather","arguments":{"city":"Tokyo","days":2}}'
            "</ifm|tool_call>\n</ifm|tool_calls>"
        )
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"city": "Tokyo", "days": 2},
        )

    def test_json_strings_are_not_reinterpreted_without_a_schema(self):
        wire = (
            "<ifm|tool_call>"
            '{"name":"get_weather","arguments":'
            '{"numeric":"123","boolean":"true","object":"{}"}}'
            "</ifm|tool_call>"
        )
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"numeric": "123", "boolean": "true", "object": "{}"},
        )

    def test_local_schema_ref_preserves_xml_string_value(self):
        tool = Tool(
            type="function",
            function=Function(
                name="lookup",
                parameters={
                    "type": "object",
                    "$defs": {"Identifier": {"type": "string"}},
                    "properties": {"id": {"$ref": "#/$defs/Identifier"}},
                },
            ),
        )
        wire = (
            "<ifm|tool_call>lookup"
            "<ifm|arg_key>id</ifm|arg_key>"
            "<ifm|arg_value>123</ifm|arg_value>"
            "</ifm|tool_call>"
        )
        result = K2V3Detector().detect_and_parse(wire, [tool])
        self.assertEqual(json.loads(result.calls[0].parameters), {"id": "123"})

    def test_xml_typed_union_uses_wire_value_type(self):
        tool = Tool(
            type="function",
            function=Function(
                name="lookup",
                parameters={
                    "type": "object",
                    "properties": {
                        "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                    },
                },
            ),
        )
        wire = (
            "<ifm|tool_call>lookup"
            "<ifm|arg_key>id</ifm|arg_key>"
            "<ifm|arg_type>integer</ifm|arg_type>"
            "<ifm|arg_value>123</ifm|arg_value>"
            "</ifm|tool_call>"
        )
        result = K2V3Detector().detect_and_parse(wire, [tool])
        self.assertEqual(json.loads(result.calls[0].parameters), {"id": 123})

    def test_non_string_json_function_name_is_forwarded_as_text(self):
        wire = '<ifm|tool_call>{"name":123,"arguments":{}}</ifm|tool_call>'
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(result.calls, [])
        self.assertEqual(result.normal_text, wire)

    def test_parallel_calls_keep_wire_order_and_indices(self):
        wire = (
            "<ifm|tool_calls>\n"
            "<ifm|tool_call>get_weather"
            "<ifm|arg_key>city</ifm|arg_key>"
            "<ifm|arg_value>Tokyo</ifm|arg_value>"
            "</ifm|tool_call>\n"
            "<ifm|tool_call>get_weather"
            "<ifm|arg_key>city</ifm|arg_key>"
            "<ifm|arg_value>Boston</ifm|arg_value>"
            "</ifm|tool_call>\n"
            "</ifm|tool_calls>"
        )
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual([call.tool_index for call in result.calls], [0, 1])
        self.assertEqual(
            [json.loads(call.parameters)["city"] for call in result.calls],
            ["Tokyo", "Boston"],
        )

    def test_non_streaming_preserves_reasoning_for_ordinary_answer(self):
        wire = (
            " \n" + make_reasoning_with_tool_marker("think_fast") + "The answer is 42."
        )
        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal, calls = parser.parse_non_stream(wire)
        self.assertEqual(normal, wire)
        self.assertEqual(calls, [])

    def test_streaming_preserves_reasoning_for_ordinary_answer(self):
        wire = (
            " \n"
            + make_reasoning_with_tool_marker("think_faster")
            + "The answer is 42."
        )
        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal = ""
        calls = []
        for char in wire:
            new_normal, new_calls = parser.parse_stream_chunk(char)
            normal += new_normal
            calls.extend(new_calls)
        end_normal, end_calls = parser.parse_stream_end()
        normal += end_normal
        calls.extend(end_calls)

        self.assertEqual(normal, wire)
        self.assertEqual(calls, [])

    def test_non_streaming_tool_call_preserves_reasoning_prefix(self):
        reasoning = make_reasoning_with_tool_marker("think")
        wire = reasoning + (
            "<ifm|tool_calls>\n"
            "<ifm|tool_call>get_weather"
            "<ifm|arg_key>city</ifm|arg_key>"
            "<ifm|arg_value>Tokyo</ifm|arg_value>"
            "</ifm|tool_call>\n"
            "</ifm|tool_calls>"
        )
        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal, calls = parser.parse_non_stream(wire)
        self.assertEqual(normal, reasoning)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].parameters), {"city": "Tokyo"})

    def test_streaming_tool_call_preserves_reasoning_at_every_boundary(self):
        reasoning = make_reasoning_with_tool_marker("think")
        wire = reasoning + (
            "<ifm|tool_calls>\n"
            "<ifm|tool_call>get_weather"
            "<ifm|arg_key>city</ifm|arg_key>"
            "<ifm|arg_value>東京</ifm|arg_value>"
            "</ifm|tool_call>\n"
            "</ifm|tool_calls>"
        )
        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal = ""
        calls = []
        for char in wire:
            new_normal, new_calls = parser.parse_stream_chunk(char)
            normal += new_normal
            calls.extend(new_calls)
        end_normal, end_calls = parser.parse_stream_end()
        normal += end_normal
        calls.extend(end_calls)

        self.assertEqual(normal, reasoning)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(json.loads(calls[0].parameters), {"city": "東京"})

    def test_malformed_complete_block_is_forwarded_as_text(self):
        wire = (
            "prefix<ifm|tool_call>get_weather"
            "<ifm|arg_key>city</ifm|arg_key>"
            "</ifm|tool_call>suffix"
        )
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(result.calls, [])
        self.assertEqual(result.normal_text, wire)

    def test_unknown_tool_respects_forwarding_policy(self):
        wire = "<ifm|tool_call>unknown</ifm|tool_call>"
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            dropped = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(dropped.calls, [])

        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            forwarded = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(len(forwarded.calls), 1)
        self.assertEqual(forwarded.calls[0].name, "unknown")

    def test_any_schema_preserves_json_value(self):
        tool = make_weather_tool()
        tool.function.parameters["properties"]["options"] = {"type": "any"}
        wire = (
            "<ifm|tool_call>"
            '{"name":"get_weather","arguments":{"options":{"units":"metric"}}}'
            "</ifm|tool_call>"
        )
        result = K2V3Detector().detect_and_parse(wire, [tool])
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"options": {"units": "metric"}},
        )

    def test_unterminated_stream_is_released_on_finish(self):
        wire = "prefix<ifm|tool_call>get_weather<ifm|arg_key>city"
        detector = K2V3Detector()
        streamed = detector.parse_streaming_increment(wire, self.tools)
        self.assertEqual(streamed.normal_text, "prefix")
        self.assertEqual(streamed.calls, [])
        finished = detector.finish(self.tools)
        self.assertEqual(
            finished.normal_text,
            "<ifm|tool_call>get_weather<ifm|arg_key>city",
        )
        self.assertEqual(finished.calls, [])

    def test_function_call_parser_registry(self):
        parser = FunctionCallParser(
            tools=self.tools,
            tool_call_parser="k2_horizon",
        )
        self.assertIsInstance(parser.detector, K2V3Detector)

    def _collect_stream(self, wire: str, chunk_size: int):
        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal = ""
        calls = []
        for idx in range(0, len(wire), chunk_size):
            chunk = wire[idx : idx + chunk_size]
            new_normal, new_calls = parser.parse_stream_chunk(chunk)
            normal += new_normal
            calls.extend(new_calls)
        end_normal, end_calls = parser.parse_stream_end()
        normal += end_normal
        calls.extend(end_calls)
        return normal, calls

    def test_xml_arg_value_containing_closing_tags_non_stream_and_stream(self):
        note_with_call_end = (
            "the tool call ends with </ifm|tool_call>, so the parser should stop there."
        )
        note_with_group_end = (
            "Close it with </ifm|tool_calls> and <ifm|tool_call> here, keeping spaces."
        )
        cases = [
            (
                "grouped_call_end",
                (
                    "<ifm|tool_calls>\n"
                    "<ifm|tool_call>write_file\n"
                    "<ifm|arg_key>path</ifm|arg_key>\n"
                    "<ifm|arg_value>notes.txt</ifm|arg_value>\n"
                    "<ifm|arg_key>text</ifm|arg_key>\n"
                    f"<ifm|arg_value>{note_with_call_end}</ifm|arg_value>\n"
                    "</ifm|tool_call>\n"
                    "</ifm|tool_calls>"
                ),
                {"path": "notes.txt", "text": note_with_call_end},
            ),
            (
                "grouped_group_end",
                (
                    "<ifm|tool_calls>\n"
                    "<ifm|tool_call>write_file\n"
                    "<ifm|arg_key>path</ifm|arg_key>\n"
                    "<ifm|arg_type>string</ifm|arg_type>\n"
                    "<ifm|arg_value>doc.md</ifm|arg_value>\n"
                    "<ifm|arg_key>text</ifm|arg_key>\n"
                    "<ifm|arg_type>string</ifm|arg_type>\n"
                    f"<ifm|arg_value>{note_with_group_end}</ifm|arg_value>\n"
                    "</ifm|tool_call>\n"
                    "</ifm|tool_calls>"
                ),
                {"path": "doc.md", "text": note_with_group_end},
            ),
            (
                "bare_with_group_tags_and_unmatched_quote",
                (
                    "<ifm|tool_call>write_file\n"
                    "<ifm|arg_key>path</ifm|arg_key>\n"
                    "<ifm|arg_value>bare.txt</ifm|arg_value>\n"
                    "<ifm|arg_key>text</ifm|arg_key>\n"
                    '<ifm|arg_value>Quote " and <ifm|tool_calls>...</ifm|tool_calls> '
                    "plus </ifm|tool_call> inside</ifm|arg_value>\n"
                    "</ifm|tool_call>"
                ),
                {
                    "path": "bare.txt",
                    "text": (
                        'Quote " and <ifm|tool_calls>...</ifm|tool_calls> '
                        "plus </ifm|tool_call> inside"
                    ),
                },
            ),
        ]
        for label, wire, expected_args in cases:
            with self.subTest(case=label, mode="non_stream"):
                parser = FunctionCallParser(self.tools, "k2_horizon")
                normal, calls = parser.parse_non_stream(wire)
                self.assertEqual(normal, "")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].name, "write_file")
                self.assertEqual(json.loads(calls[0].parameters), expected_args)

            for chunk_size in (1, 3, 7, 19, len(wire)):
                with self.subTest(case=label, mode="stream", chunk_size=chunk_size):
                    normal, calls = self._collect_stream(wire, chunk_size)
                    self.assertEqual(normal, "")
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0].name, "write_file")
                    self.assertEqual(json.loads(calls[0].parameters), expected_args)

    def test_json_argument_containing_closing_tags_non_stream_and_stream(self):
        expected = {
            "path": "json_notes.txt",
            "text": (
                'Literal "</ifm|tool_call>" and </ifm|tool_calls> '
                "with <ifm|arg_value> inside JSON"
            ),
        }
        payload = json.dumps({"name": "write_file", "arguments": expected})
        wire = f"<ifm|tool_calls>\n<ifm|tool_call>{payload}</ifm|tool_call>\n</ifm|tool_calls>"

        parser = FunctionCallParser(self.tools, "k2_horizon")
        normal, calls = parser.parse_non_stream(wire)
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_file")
        self.assertEqual(json.loads(calls[0].parameters), expected)

        for chunk_size in (1, 4, 11, len(wire)):
            with self.subTest(chunk_size=chunk_size):
                stream_normal, stream_calls = self._collect_stream(wire, chunk_size)
                self.assertEqual(stream_normal, "")
                self.assertEqual(len(stream_calls), 1)
                self.assertEqual(stream_calls[0].name, "write_file")
                self.assertEqual(json.loads(stream_calls[0].parameters), expected)

    def test_parallel_calls_with_closing_tags_in_arg_values(self):
        first_text = "first mentions </ifm|tool_call> and </ifm|tool_calls>"
        second_text = "second also mentions </ifm|tool_call> with spaces preserved"
        wire = (
            "<ifm|tool_calls>\n"
            "<ifm|tool_call>write_file\n"
            "<ifm|arg_key>path</ifm|arg_key>\n"
            "<ifm|arg_value>a.txt</ifm|arg_value>\n"
            "<ifm|arg_key>text</ifm|arg_key>\n"
            f"<ifm|arg_value>{first_text}</ifm|arg_value>\n"
            "</ifm|tool_call>\n"
            "<ifm|tool_call>write_file\n"
            "<ifm|arg_key>path</ifm|arg_key>\n"
            "<ifm|arg_value>b.txt</ifm|arg_value>\n"
            "<ifm|arg_key>text</ifm|arg_key>\n"
            f"<ifm|arg_value>{second_text}</ifm|arg_value>\n"
            "</ifm|tool_call>\n"
            "</ifm|tool_calls>"
        )
        result = K2V3Detector().detect_and_parse(wire, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual([c.tool_index for c in result.calls], [0, 1])
        self.assertEqual(
            [json.loads(c.parameters) for c in result.calls],
            [
                {"path": "a.txt", "text": first_text},
                {"path": "b.txt", "text": second_text},
            ],
        )
        stream_normal, stream_calls = self._collect_stream(wire, 2)
        self.assertEqual(stream_normal, "")
        self.assertEqual([c.tool_index for c in stream_calls], [0, 1])
        self.assertEqual(
            [json.loads(c.parameters) for c in stream_calls],
            [
                {"path": "a.txt", "text": first_text},
                {"path": "b.txt", "text": second_text},
            ],
        )

    def test_broken_first_call_does_not_absorb_following_valid_call(self):
        # 1. JSON with unclosed string followed by a valid JSON call
        broken_json = (
            '<ifm|tool_call>{"name":"write_file","arguments":'
            '{"path":"a.txt","text":"unclosed}</ifm|tool_call>'
        )
        good_json = (
            '<ifm|tool_call>{"name":"write_file","arguments":'
            '{"path":"b.txt","text":"bye"}}</ifm|tool_call>'
        )
        wire_json = f"<ifm|tool_calls>\n{broken_json}\n{good_json}\n</ifm|tool_calls>"
        stream_normal, stream_calls = self._collect_stream(wire_json, 4)
        self.assertIn(broken_json, stream_normal)
        self.assertEqual(len(stream_calls), 1)
        self.assertEqual(stream_calls[0].name, "write_file")
        self.assertEqual(
            json.loads(stream_calls[0].parameters),
            {"path": "b.txt", "text": "bye"},
        )

        bare_json_res = K2V3Detector().detect_and_parse(
            f"{broken_json}\n{good_json}", self.tools
        )
        self.assertIn(broken_json, bare_json_res.normal_text)
        self.assertEqual(len(bare_json_res.calls), 1)
        self.assertEqual(
            json.loads(bare_json_res.calls[0].parameters),
            {"path": "b.txt", "text": "bye"},
        )

        # 2. XML with missing </ifm|arg_value> followed by a valid XML call
        broken_xml = (
            "<ifm|tool_call>write_file\n"
            "<ifm|arg_key>path</ifm|arg_key>\n"
            "<ifm|arg_value>a.txt</ifm|arg_value>\n"
            "<ifm|arg_key>text</ifm|arg_key>\n"
            "<ifm|arg_value>hello\n"
            "</ifm|tool_call>"
        )
        good_xml = (
            "<ifm|tool_call>write_file\n"
            "<ifm|arg_key>path</ifm|arg_key>\n"
            "<ifm|arg_value>b.txt</ifm|arg_value>\n"
            "<ifm|arg_key>text</ifm|arg_key>\n"
            "<ifm|arg_value>bye</ifm|arg_value>\n"
            "</ifm|tool_call>"
        )
        wire_xml = f"<ifm|tool_calls>\n{broken_xml}\n{good_xml}\n</ifm|tool_calls>"
        xml_stream_normal, xml_stream_calls = self._collect_stream(wire_xml, 3)
        self.assertIn(broken_xml, xml_stream_normal)
        self.assertEqual(len(xml_stream_calls), 1)
        self.assertEqual(
            json.loads(xml_stream_calls[0].parameters),
            {"path": "b.txt", "text": "bye"},
        )

        # Canonical group non-stream fails atomically rather than silently
        # merging call 1's path with call 2's text; bare non-stream recovers call 2.
        xml_group_res = K2V3Detector().detect_and_parse(wire_xml, self.tools)
        self.assertEqual(xml_group_res.calls, [])
        self.assertEqual(xml_group_res.normal_text, wire_xml)

        xml_bare_res = K2V3Detector().detect_and_parse(
            f"{broken_xml}\n{good_xml}", self.tools
        )
        self.assertIn(broken_xml, xml_bare_res.normal_text)
        self.assertEqual(len(xml_bare_res.calls), 1)
        self.assertEqual(
            json.loads(xml_bare_res.calls[0].parameters),
            {"path": "b.txt", "text": "bye"},
        )

    def test_large_json_streaming_is_linear(self):
        long_val = "x" * 15000 + " </ifm|tool_call> " + "y" * 15000
        payload = json.dumps(
            {"name": "write_file", "arguments": {"path": "big.txt", "text": long_val}}
        )
        wire = f"<ifm|tool_calls>\n<ifm|tool_call>{payload}</ifm|tool_call>\n</ifm|tool_calls>"
        normal, calls = self._collect_stream(wire, 4)
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            json.loads(calls[0].parameters),
            {"path": "big.txt", "text": long_val},
        )


if __name__ == "__main__":
    unittest.main()
