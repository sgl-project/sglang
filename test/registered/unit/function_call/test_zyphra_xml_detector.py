import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestZyphraXmlDetector(CustomTestCase):
    def _tools(self, strict: bool = False):
        return [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather for a city",
                    strict=strict,
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "score": {"type": "number"},
                        },
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                ),
            )
        ]

    def test_python_none_is_null_for_nullable_parameters(self):
        tools = self._tools(strict=True)
        properties = tools[0].function.parameters["properties"]
        properties["days"] = {"type": ["integer", "null"]}
        properties["alerts"] = {"type": ["boolean", "null"]}
        parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        _, calls = parser.parse_non_stream(
            "<zyphra_tool_call><function=get_weather><parameter=city>None</parameter>"
            "<parameter=days>None</parameter><parameter=alerts>None</parameter>"
            "</function></zyphra_tool_call>"
        )
        self.assertEqual(
            json.loads(calls[0].parameters),
            {"city": "None", "days": None, "alerts": None},
        )

    def test_registry_non_streaming_and_strict_validation(self):
        parser = FunctionCallParser(
            tools=self._tools(strict=True), tool_call_parser="zyphra_xml"
        )
        normal, calls = parser.parse_non_stream(
            "Checking now."
            "<zyphra_tool_call><function=get_weather>"
            "<parameter=city>San Francisco</parameter><parameter=days>3</parameter>"
            "</function></zyphra_tool_call>"
        )
        self.assertEqual(normal.strip(), "Checking now.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(
            json.loads(calls[0].parameters), {"city": "San Francisco", "days": 3}
        )

        # Unknown tool names and oversized (>4300-digit) integer arguments drop cleanly under strict mode.
        for bad_xml in (
            "<zyphra_tool_call><function=unknown_fn><parameter=city>LA</parameter></function></zyphra_tool_call>",
            "<zyphra_tool_call><function=get_weather><parameter=city>LA</parameter>"
            f"<parameter=days>{'9' * 4301}</parameter></function></zyphra_tool_call>",
            "<zyphra_tool_call><function=get_weather><parameter=city>LA</parameter>"
            f"<parameter=score>{'9' * 4301}</parameter></function></zyphra_tool_call>",
        ):
            _, bad_calls = parser.parse_non_stream(bad_xml)
            self.assertEqual(bad_calls, [])

    def test_incomplete_or_ambiguous_calls_are_not_executed(self):
        start = "<zyphra_tool_call><function=get_weather>"
        city = "<parameter=city>LA</parameter>"
        end = "</function></zyphra_tool_call>"
        for text in (
            start + city + "</function>",
            start + city + "</zyphra_tool_call>",
            start + "<parameter=city>LA" + end,
            start + city + city + end,
        ):
            with self.subTest(text=text):
                parser = FunctionCallParser(
                    tools=self._tools(strict=True), tool_call_parser="zyphra_xml"
                )
                self.assertEqual(parser.parse_non_stream(text), (text, []))
                chunks = [parser.parse_stream_chunk(ch) for ch in text]
                chunks.append(parser.parse_stream_end())
                self.assertEqual("".join(t for t, _ in chunks), text)
                self.assertFalse(any(calls for _, calls in chunks))

    def test_local_schema_refs_and_exact_multiple(self):
        tools = self._tools(strict=True)
        schema = tools[0].function.parameters
        schema["$defs"] = {
            "rating": {"type": "number", "$anchor": "rating", "multipleOf": 0.1}
        }
        for ref in ("#/$defs/rating", "#rating"):
            schema["properties"]["score"] = {"$ref": ref}
            parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
            for score, valid in (("0.3", True), ("0.30000000000000001", False)):
                _, calls = parser.parse_non_stream(
                    "<zyphra_tool_call><function=get_weather><parameter=city>LA</parameter>"
                    f"<parameter=score>{score}</parameter></function></zyphra_tool_call>"
                )
                self.assertEqual(bool(calls), valid, (ref, score))

    def test_streaming_chunk_boundaries_and_unknown_tool_gate(self):
        tools = self._tools(strict=False)
        parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        chunks = [
            "Plain ",
            "<zyphra_tool_",
            "call><function=get_weat",
            "her><parameter=city>Tokyo</para",
            "meter></function></zyphra_tool_call>",
        ]
        normal_parts, parsed_calls = [], []
        for ch in chunks:
            nt, items = parser.parse_stream_chunk(ch)
            if nt:
                normal_parts.append(nt)
            parsed_calls.extend(items)
        self.assertEqual("".join(normal_parts), "Plain ")
        self.assertTrue(any(c.name == "get_weather" for c in parsed_calls))

        bad_parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        bad_items = []
        for ch in [
            "<zyphra_tool_call><function=not_registered>",
            "<parameter=city>X</parameter></function></zyphra_tool_call>",
        ]:
            _, items = bad_parser.parse_stream_chunk(ch)
            bad_items.extend(items)
        self.assertEqual(bad_items, [])


if __name__ == "__main__":
    unittest.main()
