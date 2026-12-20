"""Unit tests for DeepSeekV32Detector DSML streaming — no server, no model loading."""

import json
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.deepseekv4_detector import DeepSeekV4Detector
from sglang.srt.function_call.deepseekv32_detector import DeepSeekV32Detector
from sglang.srt.function_call.deepseekv41_detector import DeepSeekV41Detector
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")

DSML = "｜DSML｜"


def _wrapped(invoke: str) -> str:
    return f"<{DSML}function_calls>\n{invoke}\n</{DSML}function_calls>"


def _invoke(name: str, params: str = "") -> str:
    return f'<{DSML}invoke name="{name}">\n{params}\n</{DSML}invoke>'


def _param(name: str, is_string: str, value: str) -> str:
    return (
        f'<{DSML}parameter name="{name}" string="{is_string}">{value}</{DSML}parameter>'
    )


def _weather_call(city: str = "SF") -> str:
    return _wrapped(_invoke("get_weather", _param("city", "true", city)))


class TestDeepSeekV32Streaming(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            )
        ]

    def _feed(self, chunks):
        """Returns (normal_text, calls) accumulated over the chunks."""
        detector = DeepSeekV32Detector()
        normal, calls = "", []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            normal += result.normal_text
            calls.extend(result.calls)
        return normal, calls

    def test_preamble_in_same_delta_as_tool_call(self):
        """Prose sharing a delta with the tool call must not be dropped, and the
        streaming and one-shot paths must agree on it."""
        text = "Let me check.\n" + _weather_call()
        normal, calls = self._feed([text])

        self.assertEqual([c.name for c in calls if c.name], ["get_weather"])
        self.assertEqual(
            normal, DeepSeekV32Detector().detect_and_parse(text, self.tools).normal_text
        )

    def test_preamble_before_bare_invoke_without_wrapper(self):
        """The bare `<｜DSML｜invoke …>` form has no function_calls wrapper to walk
        back to, so the preamble is computed from the invoke itself."""
        text = "Checking.\n" + _invoke("get_weather", _param("city", "true", "SF"))
        normal, calls = self._feed([text])

        self.assertIn("Checking.", normal)
        self.assertEqual([c.name for c in calls if c.name], ["get_weather"])

    def test_no_dsml_markers_leak_into_normal_text(self):
        text = "Prose.\n" + _weather_call()
        normal, _ = self._feed([text[i : i + 4] for i in range(0, len(text), 4)])

        self.assertNotIn(DSML, normal)

    def test_streaming_waits_for_complete_invoke(self):
        detector = DeepSeekV32Detector()
        partial = detector.parse_streaming_increment(
            f'<{DSML}function_calls>\n<{DSML}invoke name="get_weather">\n'
            f'<{DSML}parameter name="city" string="false">{{"a"',
            self.tools,
        )

        self.assertEqual(partial.calls, [])

        complete = detector.parse_streaming_increment(
            f"</{DSML}parameter></{DSML}invoke></{DSML}function_calls>",
            self.tools,
        )
        self.assertEqual(len(complete.calls), 1)
        self.assertEqual(complete.calls[0].name, "get_weather")
        self.assertEqual(complete.calls[0].parameters, '{"city": "{\\"a\\""}')
        self.assertEqual(
            detector.prev_tool_call_arr,
            [{"name": "get_weather", "arguments": complete.calls[0].parameters}],
        )
        self.assertEqual(
            detector.streamed_args_for_tool, [complete.calls[0].parameters]
        )

    def test_streaming_matches_complete_parse_at_every_chunk_width(self):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="create_tasks",
                    description="Create tasks",
                    parameters={
                        "type": "object",
                        "properties": {"tasks": {"type": "array"}},
                    },
                ),
            )
        ]
        values = (
            '[{"description":"first","priority":"medium"}]',
            '[{"description":"unterminated,"priority":"medium"}]',
            "[{]",
            "[}",
        )

        for value in values:
            text = _wrapped(_invoke("create_tasks", _param("tasks", "false", value)))
            expected = DeepSeekV32Detector().detect_and_parse(text, tools).calls[0]
            for width in range(1, len(text) + 1):
                with self.subTest(value=value, width=width):
                    chunks = [
                        text[index : index + width]
                        for index in range(0, len(text), width)
                    ]
                    normal, calls = self._feed_with_tools(chunks, tools)

                    self.assertEqual(normal.strip(), "")
                    self.assertNotIn(DSML, normal)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0].name, "create_tasks")
                    self.assertEqual(calls[0].parameters, expected.parameters)

    def test_complete_invoke_emits_name_and_arguments_together(self):
        text = _weather_call()

        _, calls = self._feed([text[:-1], text[-1:]])

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].parameters, '{"city": "SF"}')

    def test_multiple_invokes_emit_one_complete_item_each(self):
        text = _wrapped(
            _invoke("get_weather", _param("city", "true", "SF"))
            + "\n"
            + _invoke("get_weather", _param("city", "true", "NY"))
        )

        _, calls = self._feed([text])

        self.assertEqual(
            [(call.tool_index, call.name, call.parameters) for call in calls],
            [
                (0, "get_weather", '{"city": "SF"}'),
                (1, "get_weather", '{"city": "NY"}'),
            ],
        )

    def test_closed_invoke_rejects_incomplete_parameter(self):
        text = _wrapped(
            _invoke(
                "get_weather",
                f'<{DSML}parameter name="city" string="true">SF',
            )
        )

        normal, calls = self._feed([text])

        self.assertEqual((normal, calls), ("", []))

    def test_stray_prose_inside_invoke_is_ignored(self):
        """Prose around the parameter tags cannot hide a lost argument, so the
        call is still emitted, matching the one-shot parser and the previous
        streaming behavior."""
        text = _wrapped(
            _invoke(
                "get_weather",
                "thinking aloud\n" + _param("city", "true", "SF") + "\nnote to self",
            )
        )

        for width in (4, len(text)):
            with self.subTest(width=width):
                normal, calls = self._feed(
                    [text[i : i + width] for i in range(0, len(text), width)]
                )
                self.assertEqual(normal, "")
                self.assertEqual(
                    [(call.name, call.parameters) for call in calls],
                    [("get_weather", '{"city": "SF"}')],
                )

        result = DeepSeekV32Detector().detect_and_parse(text, self.tools)
        self.assertEqual(
            [(call.name, call.parameters) for call in result.calls],
            [("get_weather", '{"city": "SF"}')],
        )

    def test_closed_invoke_rejects_unmatched_parameter_tag(self):
        """Leftover text containing a DSML fragment is a parameter that failed
        to match; the call is dropped rather than emitted without it."""
        bodies = {
            "missing string attr": f'<{DSML}parameter name="city">SF</{DSML}parameter>',
            "self-closing": f'<{DSML}parameter name="city" string="true"/>',
            "unclosed after valid": _param("city", "true", "SF")
            + f'<{DSML}parameter name="units" string="true">C',
        }
        for label, body in bodies.items():
            with self.subTest(label=label):
                normal, calls = self._feed([_wrapped(_invoke("get_weather", body))])
                self.assertEqual((normal, calls), ("", []))

    def test_closed_invoke_rejects_body_without_parameters(self):
        text = _wrapped(_invoke("get_weather", "just prose, no parameters"))

        normal, calls = self._feed([text])

        self.assertEqual((normal, calls), ("", []))

    def test_closed_invoke_rejects_malformed_direct_json(self):
        text = _wrapped(_invoke("get_weather", '{"city": }'))

        normal, calls = self._feed([text])

        self.assertEqual((normal, calls), ("", []))

    def test_closed_invoke_rejects_nonstandard_json_constant(self):
        text = _wrapped(_invoke("get_weather", '{"city": NaN}'))

        normal, calls = self._feed([text])

        self.assertEqual((normal, calls), ("", []))

    def test_nonstandard_xml_constant_falls_back_to_string(self):
        text = _wrapped(_invoke("get_weather", _param("city", "false", "NaN")))

        _, calls = self._feed([text])

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].parameters, '{"city": "NaN"}')

    def test_malformed_first_invoke_does_not_create_flush_state(self):
        detector = DeepSeekV32Detector()

        result = detector.parse_streaming_increment(
            _wrapped(_invoke("get_weather", '{"city": }')), self.tools
        )

        self.assertEqual(result.calls, [])
        self.assertEqual(detector.prev_tool_call_arr, [])
        self.assertEqual(detector.streamed_args_for_tool, [])

    def test_malformed_later_invoke_preserves_completed_call(self):
        text = _wrapped(
            _invoke("get_weather", _param("city", "true", "SF"))
            + "\n"
            + _invoke("get_weather", '{"city": }')
        )

        normal, calls = self._feed([text])

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].parameters, '{"city": "SF"}')
        self.assertEqual(normal, "")

    def test_malformed_first_invoke_keeps_prose_and_later_call(self):
        """A malformed invoke is discarded on its own: the prose ahead of the
        block survives, the next well-formed invoke still becomes call 0, and
        no DSML reaches the client."""
        text = "Checking.\n\n" + _wrapped(
            _invoke("get_weather", f'<{DSML}parameter name="city">SF')
            + "\n"
            + _invoke("get_weather", _param("city", "true", "NY"))
        )

        normal, calls = self._feed([text])

        self.assertEqual(normal, "Checking.")
        self.assertEqual(
            [(call.tool_index, call.name, call.parameters) for call in calls],
            [(0, "get_weather", '{"city": "NY"}')],
        )

    def test_malformed_invoke_fails_closed_at_every_chunk_width(self):
        """Whatever the delta boundaries, a malformed invoke yields the prose,
        no call, and no DSML, including the trailing function_calls close."""
        text = "Checking.\n\n" + _wrapped(
            _invoke("get_weather", f'<{DSML}parameter name="city" string="true">SF')
        )

        for width in range(1, len(text) + 1):
            with self.subTest(width=width):
                parser = FunctionCallParser(self.tools, "deepseekv32")
                normal, calls = "", []
                for index in range(0, len(text), width):
                    chunk_normal, chunk_calls = parser.parse_stream_chunk(
                        text[index : index + width]
                    )
                    normal += chunk_normal
                    calls.extend(chunk_calls)
                end_normal, end_calls = parser.parse_stream_end()
                normal += end_normal
                calls.extend(end_calls)

                self.assertEqual(normal, "Checking.")
                self.assertEqual(calls, [])

    def test_non_streaming_drops_only_the_malformed_invoke(self):
        text = "Checking.\n\n" + _wrapped(
            _invoke("get_weather", '{"city": }')
            + "\n"
            + _invoke("get_weather", _param("city", "true", "NY"))
        )

        result = DeepSeekV32Detector().detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, "Checking.")
        self.assertEqual(
            [(call.name, call.parameters) for call in result.calls],
            [("get_weather", '{"city": "NY"}')],
        )

    def test_non_streaming_drops_unclosed_invoke_in_closed_wrapper(self):
        text = (
            f"<{DSML}function_calls>\n"
            f'<{DSML}invoke name="get_weather">\n{{"city": "SF"}}\n'
            f"</{DSML}function_calls>"
        )

        result = DeepSeekV32Detector().detect_and_parse(text, self.tools)

        self.assertEqual(result.calls, [])
        self.assertNotIn(DSML, result.normal_text)

    def test_non_streaming_parses_bare_invoke_without_wrapper(self):
        result = DeepSeekV32Detector().detect_and_parse(
            "Checking.\n\n" + _invoke("get_weather", '{"city": "SF"}'), self.tools
        )

        self.assertEqual(result.normal_text, "Checking.")
        self.assertEqual(
            [(call.name, call.parameters) for call in result.calls],
            [("get_weather", '{"city": "SF"}')],
        )

    def test_non_streaming_malformed_bare_invoke_fails_closed(self):
        result = DeepSeekV32Detector().detect_and_parse(
            _invoke("get_weather", '{"city": }'), self.tools
        )

        self.assertEqual(result.calls, [])
        self.assertNotIn(DSML, result.normal_text)

    def test_stream_end_drops_incomplete_invoke(self):
        parser = FunctionCallParser(self.tools, "deepseekv32")
        normal, calls = parser.parse_stream_chunk(
            "Checking.\n\n"
            f'<{DSML}function_calls><{DSML}invoke name="get_weather">'
            f'<{DSML}parameter name="city" string="true">SF'
        )

        self.assertEqual((normal, calls), ("", []))
        self.assertEqual(parser.parse_stream_end(), ("Checking.", []))

    def _feed_with_tools(self, chunks, tools):
        detector = DeepSeekV32Detector()
        normal, calls = "", []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, tools)
            normal += result.normal_text
            calls.extend(result.calls)
        return normal, calls

    def test_non_streaming_parses_every_function_calls_section(self):
        """A turn with two function_calls sections must yield both calls."""
        result = DeepSeekV32Detector().detect_and_parse(
            f"{_weather_call('SF')}\n{_weather_call('NY')}", self.tools
        )

        self.assertEqual(len(result.calls), 2)

    def test_unexpected_parse_error_fails_closed(self):
        """An unexpected parse error keeps the prose, drops the DSML and the
        call, and the dropped buffer must not come back on the next delta."""
        detector = DeepSeekV32Detector()

        with patch.object(
            DeepSeekV32Detector,
            "_parse_parameters_from_xml",
            side_effect=RuntimeError("boom"),
        ):
            first = detector.parse_streaming_increment(
                "Checking.\n\n" + _weather_call(), self.tools
            )
            self.assertEqual(detector._buffer, "")
            second = detector.parse_streaming_increment(" tail", self.tools)

        self.assertEqual(first.normal_text, "Checking.")
        self.assertEqual(first.calls, [])
        self.assertEqual(second.normal_text, " tail")


class TestDeepSeekClosingBlockTagInsideArgument(unittest.TestCase):
    """A literal closing block tag inside an argument must not end the
    tool-calls section early in non-streaming parsing."""

    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="echo",
                    parameters={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                    },
                ),
            )
        ]

    @staticmethod
    def _tags(detector_cls):
        detector = detector_cls()
        return detector.bot_token, detector.eot_token, detector

    def _call(self, detector, value):
        return (
            f'{detector.invoke_start_token} name="echo">\n'
            f'{{"text": "{value}"}}\n{detector.invoke_end_token}\n'
        )

    def _non_stream(self, detector_cls, text):
        result = detector_cls().detect_and_parse(text, self.tools)
        return result.normal_text, [
            (call.name, call.parameters) for call in result.calls
        ]

    def _stream(self, detector_cls, text, width):
        detector = detector_cls()
        normal, calls = "", []
        for start in range(0, len(text), width):
            result = detector.parse_streaming_increment(
                text[start : start + width], self.tools
            )
            normal += result.normal_text
            calls.extend(result.calls)
        end = detector.finish(self.tools)
        normal += end.normal_text
        calls.extend(end.calls)
        return normal, [(call.name, call.parameters) for call in calls]

    def _assert_both_modes(self, detector_cls, text, expected):
        self.assertEqual(self._non_stream(detector_cls, text), expected)
        for width in (1, 3, 8, len(text)):
            self.assertEqual(
                self._stream(detector_cls, text, width), expected, f"width={width}"
            )

    def test_closing_block_tag_inside_json_argument(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV41Detector):
            with self.subTest(detector=detector_cls.__name__):
                bot, eot, detector = self._tags(detector_cls)
                value = f"quoted {eot} inside args"
                text = f"Sure.\n\n{bot}\n{self._call(detector, value)}{eot}"
                self._assert_both_modes(
                    detector_cls,
                    text,
                    (
                        "Sure.",
                        [("echo", json.dumps({"text": value}, ensure_ascii=False))],
                    ),
                )

    def test_closing_block_tag_inside_xml_string_argument(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV41Detector):
            with self.subTest(detector=detector_cls.__name__):
                bot, eot, detector = self._tags(detector_cls)
                parameter = f"{detector.dsml_token}{detector.parameter_tag_name}"
                text = (
                    f'{bot}\n{detector.invoke_start_token} name="echo">\n'
                    f'<{parameter} name="text" string="true">x {eot} y'
                    f"</{parameter}>\n{detector.invoke_end_token}\n{eot}"
                )
                self._assert_both_modes(
                    detector_cls,
                    text,
                    (
                        "",
                        [
                            (
                                "echo",
                                json.dumps({"text": f"x {eot} y"}, ensure_ascii=False),
                            )
                        ],
                    ),
                )

    def test_closing_block_tag_inside_argument_of_first_of_two_sections(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV41Detector):
            with self.subTest(detector=detector_cls.__name__):
                bot, eot, detector = self._tags(detector_cls)
                value = f"x {eot} y"
                text = (
                    f"{bot}\n{self._call(detector, value)}{eot}\n"
                    f"{bot}\n{self._call(detector, 'b')}{eot}"
                )
                self._assert_both_modes(
                    detector_cls,
                    text,
                    (
                        "",
                        [
                            ("echo", json.dumps({"text": value}, ensure_ascii=False)),
                            ("echo", '{"text": "b"}'),
                        ],
                    ),
                )

    def test_control_plain_arguments_and_two_sections_still_parse(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV41Detector):
            with self.subTest(detector=detector_cls.__name__):
                bot, eot, detector = self._tags(detector_cls)
                plain = f"Sure.\n\n{bot}\n{self._call(detector, 'plain value')}{eot}"
                self._assert_both_modes(
                    detector_cls,
                    plain,
                    ("Sure.", [("echo", '{"text": "plain value"}')]),
                )
                two = (
                    f"{bot}\n{self._call(detector, 'a')}{eot}\n"
                    f"{bot}\n{self._call(detector, 'b')}{eot}"
                )
                self._assert_both_modes(
                    detector_cls,
                    two,
                    ("", [("echo", '{"text": "a"}'), ("echo", '{"text": "b"}')]),
                )

    def test_control_wrapper_without_closing_tag_still_yields_no_call(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV41Detector):
            with self.subTest(detector=detector_cls.__name__):
                bot, _, detector = self._tags(detector_cls)
                text = f"Sure.\n\n{bot}\n{self._call(detector, 'hi')}"
                self.assertEqual(self._non_stream(detector_cls, text), ("Sure.", []))


class TestDeepSeekV32StringArguments(CustomTestCase):
    """DSML string arguments retain indentation and trailing newlines."""

    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="write_file",
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                ),
            )
        ]
        self.content = "  def f():\n    return 1\n"

    def _output(self, detector):
        params = "\n".join(
            (_param("path", "true", "f.py"), _param("content", "true", self.content))
        )
        return f"{detector.bot_token}\n{_invoke('write_file', params)}\n{detector.eot_token}"

    def test_string_values_keep_whitespace(self):
        for detector_cls in (DeepSeekV32Detector, DeepSeekV4Detector):
            with self.subTest(detector=detector_cls.__name__):
                output = self._output(detector_cls())
                calls = detector_cls().detect_and_parse(output, self.tools).calls
                self.assertEqual(
                    json.loads(calls[0].parameters),
                    {"path": "f.py", "content": self.content},
                )

                detector = detector_cls()
                arguments = ""
                for char in output:
                    result = detector.parse_streaming_increment(char, self.tools)
                    arguments += "".join(c.parameters or "" for c in result.calls)
                self.assertEqual(
                    json.loads(arguments), {"path": "f.py", "content": self.content}
                )


if __name__ == "__main__":
    unittest.main()
