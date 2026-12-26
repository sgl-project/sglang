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

    def test_combinator_and_cyclic_local_schema_refs(self):
        schema = {
            "$defs": {
                "FilterOpts": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "score": {"type": "number", "multipleOf": 0.1},
                    },
                    "required": ["enabled", "score"],
                    "additionalProperties": False,
                },
                "Flag": {"type": "boolean"},
                "Rating": {
                    "type": "number",
                    "$anchor": "rating_def",
                    "multipleOf": 0.1,
                },
                "ZipCode": {"type": "string"},
                "NullableNote": {"type": ["string", "null"]},
                "Count": {"type": "integer"},
                "Node": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                    },
                    "required": ["label", "next"],
                    "additionalProperties": False,
                },
            },
            "type": "object",
            "properties": {
                "opts": {"anyOf": [{"$ref": "#/$defs/FilterOpts"}, {"type": "null"}]},
                "flag": {"anyOf": [{"$ref": "#/$defs/Flag"}, {"type": "null"}]},
                "rating": {"oneOf": [{"$ref": "#rating_def"}, {"type": "null"}]},
                "zipcode": {"anyOf": [{"$ref": "#/$defs/ZipCode"}, {"type": "null"}]},
                "note": {"$ref": "#/$defs/NullableNote"},
                "count": {"allOf": [{"$ref": "#/$defs/Count"}]},
                "node": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
            },
            "required": ["opts", "flag", "rating", "zipcode", "note", "count", "node"],
            "additionalProperties": False,
        }
        xml = (
            "<zyphra_tool_call><function=search>"
            '<parameter=opts>{"enabled": true, "score": 0.3}</parameter>'
            "<parameter=flag>true</parameter>"
            "<parameter=rating>0.3</parameter>"
            "<parameter=zipcode>12345</parameter>"
            "<parameter=note>null</parameter>"
            "<parameter=count>7</parameter>"
            '<parameter=node>{"label": "root", "next": null}</parameter>'
            "</function></zyphra_tool_call>"
        )
        expected = {
            "opts": {"enabled": True, "score": 0.3},
            "flag": True,
            "rating": 0.3,
            "zipcode": "12345",
            "note": None,
            "count": 7,
            "node": {"label": "root", "next": None},
        }
        for strict in (False, True):
            tool = Tool(
                type="function",
                function=Function(name="search", strict=strict, parameters=schema),
            )
            parser = FunctionCallParser(tools=[tool], tool_call_parser="zyphra_xml")
            _, calls = parser.parse_non_stream(xml)
            self.assertEqual(len(calls), 1, f"strict={strict}")
            self.assertEqual(json.loads(calls[0].parameters), expected)

            stream_parser = FunctionCallParser(
                tools=[tool], tool_call_parser="zyphra_xml"
            )
            stream_calls = []
            for idx in range(0, len(xml), 19):
                _, chunk_calls = stream_parser.parse_stream_chunk(xml[idx : idx + 19])
                stream_calls.extend(chunk_calls)
            _, end_calls = stream_parser.parse_stream_end()
            stream_calls.extend(end_calls)
            self.assertEqual(len(stream_calls), 1, f"stream strict={strict}")
            self.assertEqual(json.loads(stream_calls[0].parameters), expected)

        openapi_tool = Tool(
            type="function",
            function=Function(
                name="annotate",
                strict=False,
                parameters={
                    "$defs": {"OpenApiNote": {"type": "string", "nullable": True}},
                    "type": "object",
                    "properties": {"note": {"$ref": "#/$defs/OpenApiNote"}},
                },
            ),
        )
        _, openapi_calls = FunctionCallParser(
            tools=[openapi_tool], tool_call_parser="zyphra_xml"
        ).parse_non_stream(
            "<zyphra_tool_call><function=annotate>"
            "<parameter=note>null</parameter>"
            "</function></zyphra_tool_call>"
        )
        self.assertEqual(len(openapi_calls), 1)
        self.assertEqual(json.loads(openapi_calls[0].parameters), {"note": None})

        strict_tool = Tool(
            type="function",
            function=Function(name="search", strict=True, parameters=schema),
        )
        strict_parser = FunctionCallParser(
            tools=[strict_tool], tool_call_parser="zyphra_xml"
        )
        bad_decimal_xml = xml.replace(
            "<parameter=rating>0.3</parameter>",
            "<parameter=rating>0.30000000000000001</parameter>",
        )
        _, bad_calls = strict_parser.parse_non_stream(bad_decimal_xml)
        self.assertEqual(bad_calls, [])


if __name__ == "__main__":
    unittest.main()
