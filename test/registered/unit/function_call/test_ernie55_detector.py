# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import json
import re
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.ernie55_detector import Ernie5_5Detector
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.utils import extract_types_from_schema
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestErnie5_5ToolCallParser(CustomTestCase):
    def test_value_is_parsed_per_schema_type(self):
        for ptype, raw, expected in (
            (["string", "null"], "sglang", "sglang"),
            ("string", "null", "null"),
            ("string", "none", "none"),
            ("string", "nil", "nil"),
        ):
            with self.subTest(ptype=ptype, raw=raw):
                tools = [
                    Tool(
                        type="function",
                        function=Function(
                            name="run",
                            parameters={
                                "type": "object",
                                "properties": {"arg": {"type": ptype}},
                            },
                        ),
                    )
                ]
                call = (
                    '<ernie:tool_call>\n<invoke name="run">\n'
                    f'<parameter name="arg">{raw}</parameter>\n'
                    "</invoke>\n</ernie:tool_call>"
                )
                _, calls = FunctionCallParser(tools, "ernie55").parse_non_stream(call)
                self.assertEqual(json.loads(calls[0].parameters), {"arg": expected})

    def test_union_and_allof_schemas_coerce_correctly(self):
        cases = (
            ({"type": ["integer", "string"]}, "42", 42),
            ({"type": ["integer", "string"]}, "hello", "hello"),
            ({"type": ["integer", "string"]}, "null", "null"),
            ({"type": ["boolean", "string"]}, "true", True),
            ({"anyOf": [{"type": "object"}, {"type": "string"}]}, '{"a": 1}', {"a": 1}),
            ({"anyOf": [{"type": "object"}, {"type": "string"}]}, "123", "123"),
            ({"anyOf": [{"type": "object"}, {"type": "string"}]}, "[1, 2]", "[1, 2]"),
            (
                {"anyOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}]},
                "123",
                "123",
            ),
            ({"anyOf": [{"type": "array"}, {"type": "string"}]}, "[1, 2]", [1, 2]),
            (
                {"anyOf": [{"type": "array"}, {"type": "string"}]},
                '{"a": 1}',
                '{"a": 1}',
            ),
            ({"anyOf": [{"type": "array"}, {"type": "string"}]}, "123", "123"),
            ({"allOf": [{"type": "integer"}, {"minimum": 1}]}, "42", 42),
            (
                {"allOf": [{"type": "object"}, {"required": ["a"]}]},
                '{"a": 1}',
                {"a": 1},
            ),
        )
        for schema, raw, expected in cases:
            with self.subTest(schema=schema, raw=raw):
                tools = [
                    Tool(
                        type="function",
                        function=Function(
                            name="run",
                            parameters={
                                "type": "object",
                                "properties": {"arg": schema},
                            },
                        ),
                    )
                ]
                call = (
                    '<ernie:tool_call>\n<invoke name="run">\n'
                    f'<parameter name="arg">{raw}</parameter>\n'
                    "</invoke>\n</ernie:tool_call>"
                )
                _, calls = FunctionCallParser(tools, "ernie55").parse_non_stream(call)
                actual = json.loads(calls[0].parameters)["arg"]
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), type(expected))

                detector, args = Ernie5_5Detector(), ""
                for chunk in _chunks(call, 3):
                    for item in detector.parse_streaming_increment(chunk, tools).calls:
                        args += item.parameters
                streamed = json.loads(args)["arg"]
                self.assertEqual(streamed, expected)
                self.assertIs(type(streamed), type(expected))

    def test_extract_types_from_schema_ignores_untyped_combinator_branches(self):
        self.assertEqual(
            set(
                extract_types_from_schema(
                    {"allOf": [{"type": "integer"}, {"minimum": 1}]}
                )
            ),
            {"integer"},
        )
        self.assertEqual(
            set(
                extract_types_from_schema(
                    {"type": "object", "allOf": [{"required": ["id"]}]}
                )
            ),
            {"object"},
        )
        self.assertEqual(
            extract_types_from_schema({"allOf": [{"minimum": 1}]}),
            ["string"],
        )


_S, _E = "<ernie:tool_call>", "</ernie:tool_call>"
_STREAM_TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="f",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "n": {"type": "integer"},
                    "x": {"type": "number"},
                },
            },
        ),
    )
]


def _block(*invokes, after=""):
    return f"{_S}\n" + "".join(invokes) + f"{_E}{after}"


def _invoke(name, *params, close=True):
    body = "".join(params)
    return f'<invoke name="{name}">\n{body}' + ("</invoke>\n" if close else "")


def _param(name, value, close=True):
    return f'<parameter name="{name}">{value}' + ("</parameter>\n" if close else "")


_STREAM_CASES = {
    "brace_in_value": _block(_invoke("f", _param("path", "\na}\n")), after="Done."),
    "no_parameters": _block(_invoke("f")),
    "parallel_calls": _block(
        _invoke("f", _param("path", "x}")), _invoke("f", _param("n", "3"))
    ),
    "undefined_then_defined": _block(
        _invoke("g", _param("a", "1")), _invoke("f", _param("n", "2")), after="after"
    ),
    "two_blocks": _block(_invoke("f", _param("n", "1")), after="mid")
    + _block(_invoke("f", _param("n", "2")), after="end"),
    "missing_invoke_end": _block(
        _invoke("f", _param("path", "x"), close=False), after="tail"
    ),
    "missing_parameter_end": _block(
        _invoke("f", _param("path", "x\n", close=False), close=False), after="tail"
    ),
    "undefined_missing_end": _block(
        _invoke("g", _param("a", "1"), close=False), after="tail"
    ),
    "null_word_string": _block(_invoke("f", _param("path", "null"))),
    "infinite_number": _block(_invoke("f", _param("x", "inf"))),
    "missing_block_end": f"{_S}\n" + _invoke("f", _param("n", "4")),
}


def _chunks(text, size):
    # The block tags are single tokens and arrive whole.
    for part in re.split(f"({re.escape(_S)}|{re.escape(_E)})", text):
        if part in (_S, _E):
            yield part
        else:
            yield from (part[i : i + size] for i in range(0, len(part), size))


def _stream(text, size):
    detector, normal, args = Ernie5_5Detector(), "", {}
    for chunk in _chunks(text, size):
        result = detector.parse_streaming_increment(chunk, _STREAM_TOOLS)
        normal += result.normal_text
        for call in result.calls:
            args[call.tool_index] = args.get(call.tool_index, "") + call.parameters
    return normal, [json.loads(a) for a in args.values()]


class TestErnie5_5ToolCallStreaming(CustomTestCase):
    def test_streaming_matches_non_streaming(self):
        for name, text in _STREAM_CASES.items():
            result = Ernie5_5Detector().detect_and_parse(text, _STREAM_TOOLS)
            expected = (
                result.normal_text,
                [json.loads(c.parameters) for c in result.calls],
            )
            for size in (1, 3, len(text)):
                with self.subTest(case=name, chunk=size):
                    self.assertEqual(_stream(text, size), expected)

    def test_string_value_streams_before_its_end_tag(self):
        detector = Ernie5_5Detector()
        sent = ""
        for chunk in (
            _S,
            '\n<invoke name="f">\n<parameter name="path">',
            "/tmp/",
            "abc",
        ):
            for call in detector.parse_streaming_increment(chunk, _STREAM_TOOLS).calls:
                sent += call.parameters
        self.assertEqual(sent, '{"path": "/tmp/abc')


if __name__ == "__main__":
    unittest.main()
