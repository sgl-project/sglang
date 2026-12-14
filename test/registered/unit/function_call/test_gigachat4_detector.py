"""GCML streaming and non-streaming must agree when generation ends."""

import json
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OPEN = "<｜GCML｜tool_calls>"
CLOSE = "</｜GCML｜tool_calls>"
PROSE = "Checking.\n\n"


def invoke(name, value):
    return (
        f'<｜GCML｜invoke name="{name}">'
        f'<｜GCML｜parameter name="key" string="true">{value}'
        "</｜GCML｜parameter></｜GCML｜invoke>"
    )


class TestGigaChat4Detector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(type="function", function=Function(name=name, parameters={}))
            for name in ("lookup_alpha", "lookup_beta")
        ]
        self.enterContext(
            patch.object(envs.SGLANG_FORWARD_UNKNOWN_TOOLS, "get", return_value=False)
        )

    def _assert_parses(self, text, expected_text, expected_calls, extra_chunks=()):
        def normalized(calls):
            return [
                (call.tool_index, call.name, json.loads(call.parameters))
                for call in calls
            ]

        parser = FunctionCallParser(self.tools, "gigachat4")
        normal, calls = parser.parse_non_stream(text)
        self.assertEqual((normal, normalized(calls)), (expected_text, expected_calls))

        chunkings = [[text[:i], text[i:]] for i in range(len(text) + 1)]
        chunkings.extend([[text], list(text), *extra_chunks])
        for chunks in chunkings:
            with self.subTest(chunks=chunks):
                self.assertEqual("".join(chunks), text)
                parser = FunctionCallParser(self.tools, "gigachat4")
                normal, calls = "", []
                for chunk in chunks:
                    delta, emitted = parser.parse_stream_chunk(chunk)
                    normal += delta
                    calls.extend(emitted)
                delta, emitted = parser.parse_stream_end()
                normal += delta
                calls.extend(emitted)
                self.assertEqual(
                    (normal, normalized(calls)), (expected_text, expected_calls)
                )
                self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_prose_followed_by_complete_tool_block_in_last_chunk(self):
        block = OPEN + invoke("lookup_alpha", "alpha") + CLOSE
        self._assert_parses(
            PROSE + block,
            PROSE,
            [(0, "lookup_alpha", {"key": "alpha"})],
            extra_chunks=([PROSE, block], ["Checking.", "\n\n" + block]),
        )

    def test_generation_ends_inside_opening_tag(self):
        for end in range(1, len(OPEN)):
            text = PROSE + OPEN[:end]
            self._assert_parses(text, text, [])

    def test_generation_ends_inside_first_call(self):
        call = invoke("lookup_alpha", "alpha")
        for suffix in ('<｜GCML｜invoke name="lookup_', 'string="true">al'):
            end = call.index(suffix) + len(suffix)
            text = PROSE + OPEN + call[:end]
            self._assert_parses(text, text, [])

    def test_generation_ends_inside_second_call(self):
        first = invoke("lookup_alpha", "alpha")
        second = invoke("lookup_beta", "beta")
        for suffix in ('<｜GCML｜invoke name="lookup_', 'string="true">be'):
            end = second.index(suffix) + len(suffix)
            self._assert_parses(
                PROSE + OPEN + first + second[:end],
                PROSE,
                [(0, "lookup_alpha", {"key": "alpha"})],
            )

    def test_unknown_tool_name_is_not_emitted(self):
        self._assert_parses(
            PROSE + OPEN + invoke("unknown_tool", "value") + CLOSE, PROSE, []
        )

    def test_unknown_tool_preceding_valid_tool_keeps_contiguous_stream_index(self):
        text = (
            PROSE
            + OPEN
            + invoke("unknown_tool", "bad")
            + invoke("lookup_alpha", "alpha")
            + CLOSE
        )
        self._assert_parses(text, PROSE, [(0, "lookup_alpha", {"key": "alpha"})])

        two_valid_after_unknown = (
            OPEN
            + invoke("unknown_tool", "bad")
            + invoke("lookup_alpha", "alpha")
            + invoke("lookup_beta", "beta")
            + CLOSE
        )
        for parser_name in ("gigachat35", "gigachat4"):
            with self.subTest(parser_name=parser_name):
                parser = FunctionCallParser(self.tools, parser_name)
                _, calls = parser.parse_stream_chunk(two_valid_after_unknown)
                _, end_calls = parser.parse_stream_end()
                calls.extend(end_calls)
                self.assertEqual(
                    [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls],
                    [
                        (0, "lookup_alpha", {"key": "alpha"}),
                        (1, "lookup_beta", {"key": "beta"}),
                    ],
                )
                self.assertEqual(
                    parser.detector.prev_tool_call_arr,
                    [
                        {"name": "lookup_alpha", "arguments": {"key": "alpha"}},
                        {"name": "lookup_beta", "arguments": {"key": "beta"}},
                    ],
                )
                self.assertEqual(
                    parser.detector.streamed_args_for_tool,
                    ['{"key": "alpha"}', '{"key": "beta"}'],
                )

    def test_forward_unknown_tools_in_streaming(self):
        text = (
            OPEN
            + invoke("unknown_tool", "value")
            + invoke("lookup_alpha", "alpha")
            + CLOSE
        )
        with patch.object(envs.SGLANG_FORWARD_UNKNOWN_TOOLS, "get", return_value=True):
            for parser_name in ("gigachat35", "gigachat4"):
                with self.subTest(parser_name=parser_name):
                    non_stream = FunctionCallParser(self.tools, parser_name)
                    _, non_stream_calls = non_stream.parse_non_stream(text)
                    self.assertEqual(
                        [(c.name, json.loads(c.parameters)) for c in non_stream_calls],
                        [
                            ("unknown_tool", {"key": "value"}),
                            ("lookup_alpha", {"key": "alpha"}),
                        ],
                    )

                    stream = FunctionCallParser(self.tools, parser_name)
                    calls = []
                    for i in range(0, len(text), 7):
                        _, emitted = stream.parse_stream_chunk(text[i : i + 7])
                        calls.extend(emitted)
                    _, end_calls = stream.parse_stream_end()
                    calls.extend(end_calls)
                    self.assertEqual(
                        [
                            (c.tool_index, c.name, json.loads(c.parameters))
                            for c in calls
                        ],
                        [
                            (0, "unknown_tool", {"key": "value"}),
                            (1, "lookup_alpha", {"key": "alpha"}),
                        ],
                    )

    def test_non_finite_json_parameters_stay_strings(self):
        text = (
            OPEN
            + '<｜GCML｜invoke name="lookup_alpha">'
            + '<｜GCML｜parameter name="nan" string="false">NaN</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="inf" string="false">Infinity</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="neg_inf" string="false">-Infinity</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="overflow" string="false">1e999</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="nested" string="false">[1, NaN]</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="nested_overflow" string="false">{"v": 1e999}</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="valid_num" string="false">3.5</｜GCML｜parameter>'
            + '<｜GCML｜parameter name="valid_obj" string="false">{"ok": [1, true]}</｜GCML｜parameter>'
            + "</｜GCML｜invoke>"
            + CLOSE
        )
        expected_args = {
            "nan": "NaN",
            "inf": "Infinity",
            "neg_inf": "-Infinity",
            "overflow": "1e999",
            "nested": "[1, NaN]",
            "nested_overflow": '{"v": 1e999}',
            "valid_num": 3.5,
            "valid_obj": {"ok": [1, True]},
        }

        def _reject_constant(token):
            raise ValueError(f"Non-standard JSON constant: {token}")

        for parser_name in ("gigachat35", "gigachat4"):
            with self.subTest(parser_name=parser_name):
                non_stream = FunctionCallParser(self.tools, parser_name)
                _, calls = non_stream.parse_non_stream(text)
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    json.loads(calls[0].parameters, parse_constant=_reject_constant),
                    expected_args,
                )

                stream = FunctionCallParser(self.tools, parser_name)
                _, stream_calls = stream.parse_stream_chunk(text)
                _, end_calls = stream.parse_stream_end()
                stream_calls.extend(end_calls)
                self.assertEqual(len(stream_calls), 1)
                self.assertEqual(
                    json.loads(
                        stream_calls[0].parameters, parse_constant=_reject_constant
                    ),
                    expected_args,
                )


if __name__ == "__main__":
    unittest.main()
