import json
import unittest

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.step3_detector import Step3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_tools():
    return [
        function_tool(
            name="write_file",
            description="Write text content to a file",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["path", "text"],
            },
        ),
        function_tool(
            name="search",
            description="Search with typed arguments",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "include_archived": {"type": "boolean"},
                },
                "required": ["query"],
            },
        ),
        function_tool(
            name="ping",
            description="Zero-argument tool",
            parameters={"type": "object", "properties": {}},
        ),
        function_tool(
            name="note",
            description="Save a short note",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                },
                "required": ["text"],
            },
        ),
    ]


def _collect_streamed(text, tools, chunk_size):
    parser = FunctionCallParser(tools=tools, tool_call_parser="step3")
    normal_parts = []
    calls = {}
    for i in range(0, len(text), chunk_size):
        chunk_text, chunk_calls = parser.parse_stream_chunk(text[i : i + chunk_size])
        normal_parts.append(chunk_text)
        for call in chunk_calls:
            entry = calls.setdefault(call.tool_index, {"name": "", "parameters": ""})
            if call.name:
                entry["name"] += call.name
            if call.parameters:
                entry["parameters"] += call.parameters
    end_text, end_calls = parser.parse_stream_end()
    normal_parts.append(end_text)
    for call in end_calls:
        entry = calls.setdefault(call.tool_index, {"name": "", "parameters": ""})
        if call.name:
            entry["name"] += call.name
        if call.parameters:
            entry["parameters"] += call.parameters
    return "".join(normal_parts), [
        {"name": calls[idx]["name"], "args": json.loads(calls[idx]["parameters"])}
        for idx in sorted(calls)
    ]


class TestStep3Detector(CustomTestCase):
    def setUp(self):
        self.tools = _make_tools()

    def test_closing_markers_and_angle_brackets_in_string_argument(self):
        cases = [
            ("plain", "the end tag"),
            ("close_invoke", "</steptml:invoke>"),
            ("tool_call_end", "<｜tool_call_end｜>"),
            ("tool_calls_end", "<｜tool_calls_end｜>"),
            ("angle_brackets", "a < b && <div>hello</div>"),
            (
                "all_markers",
                "</steptml:invoke><｜tool_call_end｜><｜tool_calls_end｜>",
            ),
        ]
        for label, marker in cases:
            text_arg = f"The call ends with {marker} and then stops."
            raw = (
                "Before <｜tool_calls_begin｜>\n"
                '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
                '<steptml:parameter name="path">notes.txt</steptml:parameter>'
                f'<steptml:parameter name="text">{text_arg}</steptml:parameter>'
                "</steptml:invoke><｜tool_call_end｜>\n"
                "<｜tool_calls_end｜> After"
            )
            expected = [
                {
                    "name": "write_file",
                    "args": {"path": "notes.txt", "text": text_arg},
                }
            ]
            with self.subTest(case=label):
                result = Step3Detector().detect_and_parse(raw, self.tools)
                self.assertEqual(result.normal_text, "Before  After")
                non_stream = [
                    {"name": c.name, "args": json.loads(c.parameters)}
                    for c in result.calls
                ]
                self.assertEqual(non_stream, expected)
                for chunk_size in (1, 7, len(raw)):
                    stream_norm, stream_calls = _collect_streamed(
                        raw, self.tools, chunk_size
                    )
                    self.assertEqual(stream_norm, "Before  After")
                    self.assertEqual(stream_calls, expected)

    def test_multiple_calls_with_embedded_markers_and_zero_arg_call(self):
        raw = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
            '<steptml:parameter name="path">a.txt</steptml:parameter>'
            '<steptml:parameter name="text">x </steptml:invoke> <｜tool_call_end｜> <｜tool_calls_end｜> y</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="search">'
            '<steptml:parameter name="query">a < b</steptml:parameter>'
            '<steptml:parameter name="limit">5</steptml:parameter>'
            '<steptml:parameter name="include_archived">true</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="ping">'
            "</steptml:invoke><｜tool_call_end｜>\n"
            "<｜tool_calls_end｜>"
        )
        expected = [
            {
                "name": "write_file",
                "args": {
                    "path": "a.txt",
                    "text": "x </steptml:invoke> <｜tool_call_end｜> <｜tool_calls_end｜> y",
                },
            },
            {
                "name": "search",
                "args": {"query": "a < b", "limit": 5, "include_archived": True},
            },
            {"name": "ping", "args": {}},
        ]
        result = Step3Detector().detect_and_parse(raw, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual(
            [{"name": c.name, "args": json.loads(c.parameters)} for c in result.calls],
            expected,
        )
        for chunk_size in (1, 7, len(raw)):
            with self.subTest(chunk_size=chunk_size):
                stream_norm, stream_calls = _collect_streamed(
                    raw, self.tools, chunk_size
                )
                self.assertEqual(stream_norm, "")
                self.assertEqual(stream_calls, expected)

    def test_truncated_block_after_embedded_eot_token_returns_normal_text(self):
        raw = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
            '<steptml:parameter name="path">notes.txt</steptml:parameter>'
            '<steptml:parameter name="text">ends with <｜tool_calls_end｜> here</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜>"
        )
        result = Step3Detector().detect_and_parse(raw, self.tools)
        self.assertEqual(result.calls, [])
        self.assertEqual(result.normal_text, raw)

    def test_invalid_call_with_embedded_marker_followed_by_valid_call(self):
        raw = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="unknown_tool">'
            '<steptml:parameter name="text">skip <｜tool_call_end｜> me</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="ping">'
            "</steptml:invoke><｜tool_call_end｜>\n"
            "<｜tool_calls_end｜>"
        )
        expected = [{"name": "ping", "args": {}}]
        result = Step3Detector().detect_and_parse(raw, self.tools)
        self.assertEqual(result.normal_text, "")
        self.assertEqual(
            [{"name": c.name, "args": json.loads(c.parameters)} for c in result.calls],
            expected,
        )
        for chunk_size in (1, 7, len(raw)):
            with self.subTest(chunk_size=chunk_size):
                stream_norm, stream_calls = _collect_streamed(
                    raw, self.tools, chunk_size
                )
                self.assertEqual(stream_norm, "")
                self.assertEqual(stream_calls, expected)

    def _assert_both_modes(self, raw, expected_norm, expected_calls):
        result = Step3Detector().detect_and_parse(raw, self.tools)
        self.assertEqual(result.normal_text, expected_norm)
        self.assertEqual(
            [{"name": c.name, "args": json.loads(c.parameters)} for c in result.calls],
            expected_calls,
        )
        for chunk_size in (1, 7, len(raw)):
            with self.subTest(chunk_size=chunk_size):
                stream_norm, stream_calls = _collect_streamed(
                    raw, self.tools, chunk_size
                )
                self.assertEqual(stream_norm, expected_norm)
                self.assertEqual(stream_calls, expected_calls)

    def test_missing_invoke_close_does_not_absorb_next_call(self):
        raw = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
            '<steptml:parameter name="path">a.txt</steptml:parameter><｜tool_call_end｜>\n'
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
            '<steptml:parameter name="text">first</steptml:parameter></steptml:invoke><｜tool_call_end｜>\n'
            "<｜tool_calls_end｜>"
        )
        expected = [
            {"name": "write_file", "args": {"path": "a.txt"}},
            {"name": "note", "args": {"text": "first"}},
        ]
        self._assert_both_modes(raw, "", expected)

    def test_missing_invoke_or_sep_preserves_surrounding_calls(self):
        cases = [
            (
                "missing_invoke",
                "<｜tool_call_begin｜>function<｜tool_sep｜>broken<｜tool_call_end｜>\n",
            ),
            (
                "missing_sep",
                "<｜tool_call_begin｜>function broken<｜tool_call_end｜>\n",
            ),
        ]
        for label, bad_call in cases:
            raw = (
                "Before <｜tool_calls_begin｜>\n"
                '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="ping">'
                "</steptml:invoke><｜tool_call_end｜>\n"
                + bad_call
                + '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
                '<steptml:parameter name="text">ok</steptml:parameter></steptml:invoke><｜tool_call_end｜>\n'
                "<｜tool_calls_end｜> After"
            )
            with self.subTest(case=label):
                self._assert_both_modes(
                    raw,
                    "Before  After",
                    [
                        {"name": "ping", "args": {}},
                        {"name": "note", "args": {"text": "ok"}},
                    ],
                )

    def test_missing_parameter_close_preserves_surrounding_calls_and_trailing_text(
        self,
    ):
        # Last call missing </steptml:parameter> (with and without <｜tool_call_end｜>)
        for label, call_end in [
            ("with_call_end", "<｜tool_call_end｜>"),
            ("no_call_end", ""),
        ]:
            raw = (
                "Before <｜tool_calls_begin｜>\n"
                '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="ping">'
                "</steptml:invoke><｜tool_call_end｜>\n"
                '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
                '<steptml:parameter name="path">a.txt</steptml:parameter>'
                '<steptml:parameter name="text">unclosed</steptml:invoke>'
                f"{call_end}\n"
                "<｜tool_calls_end｜> After"
            )
            with self.subTest(case=f"last_{label}"):
                self._assert_both_modes(
                    raw,
                    "Before  After",
                    [
                        {"name": "ping", "args": {}},
                        {"name": "write_file", "args": {"path": "a.txt"}},
                    ],
                )

        # First call missing </steptml:parameter> followed by a valid parameterized call
        raw_followed = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
            '<steptml:parameter name="path">a.txt</steptml:parameter>'
            '<steptml:parameter name="text">oops</steptml:invoke><｜tool_call_end｜>\n'
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
            '<steptml:parameter name="text">first</steptml:parameter></steptml:invoke><｜tool_call_end｜>\n'
            "<｜tool_calls_end｜> After"
        )
        with self.subTest(case="followed_by_parameterized_call"):
            self._assert_both_modes(
                raw_followed,
                " After",
                [
                    {"name": "write_file", "args": {"path": "a.txt"}},
                    {"name": "note", "args": {"text": "first"}},
                ],
            )

        # First call missing </steptml:parameter> followed by a zero-arg call
        raw_zero = (
            "<｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="write_file">'
            '<steptml:parameter name="path">a.txt</steptml:parameter>'
            '<steptml:parameter name="text">oops</steptml:invoke><｜tool_call_end｜>\n'
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="ping">'
            "</steptml:invoke><｜tool_call_end｜>\n"
            "<｜tool_calls_end｜> After"
        )
        with self.subTest(case="followed_by_zero_arg_call"):
            self._assert_both_modes(
                raw_zero,
                " After",
                [
                    {"name": "write_file", "args": {"path": "a.txt"}},
                    {"name": "ping", "args": {}},
                ],
            )

    def test_missing_call_end_before_eot_preserves_trailing_text(self):
        raw = (
            "Before <｜tool_calls_begin｜>\n"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
            '<steptml:parameter name="text">hello</steptml:parameter></steptml:invoke>\n'
            "<｜tool_calls_end｜> After"
        )
        self._assert_both_modes(
            raw,
            "Before  After",
            [{"name": "note", "args": {"text": "hello"}}],
        )

    def test_balanced_nested_example_and_literal_open_param_preserved(self):
        nested_example = (
            "</steptml:invoke><｜tool_call_end｜>"
            '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
            '<steptml:parameter name="text">inner</steptml:parameter>'
            "</steptml:invoke><｜tool_call_end｜>"
        )
        cases = [
            ("balanced_nested_call", nested_example),
            ("literal_unmatched_open_param", 'write <steptml:parameter name="x"> here'),
        ]
        for label, value in cases:
            raw = (
                "<｜tool_calls_begin｜>\n"
                '<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name="note">'
                f'<steptml:parameter name="text">{value}</steptml:parameter>'
                "</steptml:invoke><｜tool_call_end｜>\n"
                "<｜tool_calls_end｜> After"
            )
            with self.subTest(case=label):
                self._assert_both_modes(
                    raw,
                    " After",
                    [{"name": "note", "args": {"text": value}}],
                )


if __name__ == "__main__":
    unittest.main()
