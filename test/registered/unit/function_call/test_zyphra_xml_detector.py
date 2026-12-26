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

    def test_closing_tags_inside_parameter_values(self):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="write_file",
                    description="Write text to a file",
                    strict=True,
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["path", "text"],
                        "additionalProperties": False,
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="ping",
                    description="Health check without arguments",
                    strict=True,
                    parameters={
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                ),
            ),
        ]

        for marker in (
            "</function>",
            "</zyphra_tool_call>",
            "<function>x</function> and </zyphra_tool_call>",
        ):
            text_val = f"The call ends with {marker} and then stops."
            payload = (
                "Intro "
                "<zyphra_tool_call>\n"
                "<function=write_file>\n"
                "<parameter=path>\nnotes.txt\n</parameter>\n"
                f"<parameter=text>\n{text_val}\n</parameter>\n"
                "</function>\n"
                "</zyphra_tool_call>"
                " Outro"
            )
            with self.subTest(marker=marker, mode="non_stream"):
                parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
                normal, calls = parser.parse_non_stream(payload)
                self.assertEqual(normal, "Intro  Outro")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].name, "write_file")
                self.assertEqual(
                    json.loads(calls[0].parameters),
                    {"path": "notes.txt", "text": text_val},
                )

            for chunk_size in (1, 3, 7, 19):
                with self.subTest(marker=marker, chunk_size=chunk_size):
                    parser = FunctionCallParser(
                        tools=tools, tool_call_parser="zyphra_xml"
                    )
                    normal_parts, streamed_calls = [], []
                    for idx in range(0, len(payload), chunk_size):
                        nt, items = parser.parse_stream_chunk(
                            payload[idx : idx + chunk_size]
                        )
                        if nt:
                            normal_parts.append(nt)
                        streamed_calls.extend(items)
                    nt_end, items_end = parser.parse_stream_end()
                    if nt_end:
                        normal_parts.append(nt_end)
                    streamed_calls.extend(items_end)

                    self.assertEqual("".join(normal_parts), "Intro  Outro")
                    self.assertEqual(len(streamed_calls), 1)
                    self.assertEqual(streamed_calls[0].name, "write_file")
                    self.assertEqual(
                        json.loads(streamed_calls[0].parameters),
                        {"path": "notes.txt", "text": text_val},
                    )

        # Multi-function block + large streaming payload + malformed parameter key recovery.
        multi_payload = (
            "<zyphra_tool_call>"
            "<function=write_file>"
            "<parameter=path>a.xml</parameter>"
            "<parameter=text><function>1</function></parameter>"
            "</function>"
            "<function=write_file>"
            "<parameter=path>b.xml</parameter>"
            "<parameter=text>literal </zyphra_tool_call> tag</parameter>"
            "</function>"
            "</zyphra_tool_call>"
        )
        parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        normal, calls = parser.parse_non_stream(multi_payload)
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            json.loads(calls[0].parameters),
            {"path": "a.xml", "text": "<function>1</function>"},
        )
        self.assertEqual(
            json.loads(calls[1].parameters),
            {"path": "b.xml", "text": "literal </zyphra_tool_call> tag"},
        )

        malformed_then_valid = (
            "<zyphra_tool_call><function=write_file><parameter=bad</zyphra_tool_call>"
            "<zyphra_tool_call><function=write_file>"
            "<parameter=path>ok.txt</parameter><parameter=text></function></parameter>"
            "</function></zyphra_tool_call>"
        )
        s_parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        s_norm, s_calls = [], []
        for idx in range(0, len(malformed_then_valid), 4):
            nt, items = s_parser.parse_stream_chunk(malformed_then_valid[idx : idx + 4])
            if nt:
                s_norm.append(nt)
            s_calls.extend(items)
        nt_end, items_end = s_parser.parse_stream_end()
        if nt_end:
            s_norm.append(nt_end)
        s_calls.extend(items_end)
        self.assertEqual(
            "".join(s_norm),
            "<zyphra_tool_call><function=write_file><parameter=bad</zyphra_tool_call>",
        )
        self.assertEqual(len(s_calls), 1)
        self.assertEqual(
            json.loads(s_calls[0].parameters), {"path": "ok.txt", "text": "</function>"}
        )

        # Missing </parameter> in an earlier call must not swallow a following valid call.
        for first_path in ("a.txt", "a</zyphra_tool_call>.txt"):
            broken_first = (
                "<zyphra_tool_call>\n"
                "<function=write_file>\n"
                f"<parameter=path>\n{first_path}\n</parameter>\n"
                "<parameter=text>\nhello\n"
                "</function>\n"
                "</zyphra_tool_call>"
            )
            good_second = (
                "<zyphra_tool_call>\n"
                "<function=write_file>\n"
                "<parameter=path>\nb.txt\n</parameter>\n"
                "<parameter=text>\nsecond ok\n</parameter>\n"
                "</function>\n"
                "</zyphra_tool_call>"
            )
            combined = broken_first + "\n" + good_second

            with self.subTest(first_path=first_path, mode="non_stream"):
                parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
                normal, calls = parser.parse_non_stream(combined)
                self.assertEqual(normal, broken_first + "\n")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].name, "write_file")
                self.assertEqual(
                    json.loads(calls[0].parameters),
                    {"path": "b.txt", "text": "second ok"},
                )

            for chunk_size in (1, 4, 13):
                with self.subTest(first_path=first_path, chunk_size=chunk_size):
                    parser = FunctionCallParser(
                        tools=tools, tool_call_parser="zyphra_xml"
                    )
                    s_norm, s_calls = [], []
                    for idx in range(0, len(combined), chunk_size):
                        nt, items = parser.parse_stream_chunk(
                            combined[idx : idx + chunk_size]
                        )
                        if nt:
                            s_norm.append(nt)
                        s_calls.extend(items)
                    nt_end, items_end = parser.parse_stream_end()
                    if nt_end:
                        s_norm.append(nt_end)
                    s_calls.extend(items_end)
                    self.assertEqual("".join(s_norm), broken_first + "\n")
                    self.assertEqual(len(s_calls), 1)
                    self.assertEqual(s_calls[0].name, "write_file")
                    self.assertEqual(
                        json.loads(s_calls[0].parameters),
                        {"path": "b.txt", "text": "second ok"},
                    )

        # Follow-on parameterless call (no subsequent </parameter> anywhere in text).
        broken_then_ping = (
            "<zyphra_tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=text>\nhello\n"
            "</function>\n"
            "</zyphra_tool_call>\n"
            "<zyphra_tool_call>\n"
            "<function=ping>\n"
            "</function>\n"
            "</zyphra_tool_call>"
        )
        expected_broken_prefix = (
            "<zyphra_tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=text>\nhello\n"
            "</function>\n"
            "</zyphra_tool_call>\n"
        )
        parser = FunctionCallParser(tools=tools, tool_call_parser="zyphra_xml")
        normal, calls = parser.parse_non_stream(broken_then_ping)
        self.assertEqual(normal, expected_broken_prefix)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "ping")
        self.assertEqual(json.loads(calls[0].parameters), {})

        for chunk_size in (1, 4, 13):
            with self.subTest(case="broken_then_ping", chunk_size=chunk_size):
                s_parser = FunctionCallParser(
                    tools=tools, tool_call_parser="zyphra_xml"
                )
                s_norm, s_calls = [], []
                for idx in range(0, len(broken_then_ping), chunk_size):
                    nt, items = s_parser.parse_stream_chunk(
                        broken_then_ping[idx : idx + chunk_size]
                    )
                    if nt:
                        s_norm.append(nt)
                    s_calls.extend(items)
                nt_end, items_end = s_parser.parse_stream_end()
                if nt_end:
                    s_norm.append(nt_end)
                s_calls.extend(items_end)
                self.assertEqual("".join(s_norm), expected_broken_prefix)
                self.assertEqual(len(s_calls), 1)
                self.assertEqual(s_calls[0].name, "ping")
                self.assertEqual(json.loads(s_calls[0].parameters), {})


if __name__ == "__main__":
    unittest.main()
