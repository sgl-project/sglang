import json
import re
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.minimax_m2 import MinimaxM2Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")

TOOL_CALL_START = "<minimax:tool_call>"
TOOL_CALL_END = "</minimax:tool_call>"


class TestMinimaxM2DetectorStreaming(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="noop",
                    description="Takes no arguments",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="write_file",
                    description="Write a text file",
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "text": {"type": "string"},
                        },
                    },
                ),
            ),
        ]

    def _stream(self, chunks):
        detector = MinimaxM2Detector()
        calls, normal = {}, ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            normal += result.normal_text
            for call in result.calls:
                name, args = calls.get(call.tool_index, (None, ""))
                calls[call.tool_index] = (name or call.name, args + call.parameters)
        return [calls[i] for i in sorted(calls)], normal

    def assert_stream_matches_final(self, text):
        reference = MinimaxM2Detector().detect_and_parse(text, self.tools)
        want = [(c.name, json.loads(c.parameters)) for c in reference.calls]
        # The markers are single tokens in the MiniMax-M2 vocabulary.
        tokens = []
        for part in re.split(f"({TOOL_CALL_START}|{TOOL_CALL_END})", text):
            tokens.extend([part] if part in (TOOL_CALL_START, TOOL_CALL_END) else part)

        for label, chunks in {"whole": [text], "per_token": tokens}.items():
            with self.subTest(chunking=label):
                got, normal = self._stream(chunks)
                self.assertEqual([(name, json.loads(args)) for name, args in got], want)
                self.assertEqual(normal.strip(), reference.normal_text.strip())

    def test_closing_brace_inside_string_argument(self):
        self.assert_stream_matches_final(
            f'{TOOL_CALL_START}<invoke name="get_weather">'
            f'<parameter name="city">a}}b</parameter></invoke>{TOOL_CALL_END}'
        )

    def test_closing_tags_inside_string_argument(self):
        """Close tags in a parameter value stay text in both parse paths."""
        for marker in ("</invoke>", TOOL_CALL_END):
            with self.subTest(marker=marker):
                text = (
                    f'{TOOL_CALL_START}<invoke name="get_weather">'
                    f'<parameter name="city">see {marker} here</parameter>'
                    f"</invoke>{TOOL_CALL_END}"
                )
                reference = MinimaxM2Detector().detect_and_parse(text, self.tools)
                self.assertEqual(
                    [(c.name, json.loads(c.parameters)) for c in reference.calls],
                    [("get_weather", {"city": f"see {marker} here"})],
                )
                self.assert_stream_matches_final(text)

    def test_missing_parameter_end_keeps_calls_separate(self):
        """An unclosed parameter ends at </invoke> without absorbing the next call."""
        two_calls = (
            f'{TOOL_CALL_START}<invoke name="write_file">'
            '<parameter name="path">a.txt</parameter>'
            '<parameter name="text">hello\n</invoke>'
            '<invoke name="write_file">'
            '<parameter name="path">b.txt</parameter>'
            '<parameter name="text">bye</parameter></invoke>'
            f"{TOOL_CALL_END}"
        )
        reference = MinimaxM2Detector().detect_and_parse(two_calls, self.tools)
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in reference.calls],
            [
                ("write_file", {"path": "a.txt", "text": "hello"}),
                ("write_file", {"path": "b.txt", "text": "bye"}),
            ],
        )
        tokens = []
        for part in re.split(f"({TOOL_CALL_START}|{TOOL_CALL_END})", two_calls):
            tokens.extend([part] if part in (TOOL_CALL_START, TOOL_CALL_END) else part)
        for chunks in ([two_calls], tokens):
            got, normal = self._stream(chunks)
            self.assertEqual(
                [(name, json.loads(args)) for name, args in got],
                [
                    ("write_file", {"path": "a.txt"}),
                    ("write_file", {"path": "b.txt", "text": "bye"}),
                ],
            )
            self.assertEqual(normal, "")

        single = (
            f'{TOOL_CALL_START}<invoke name="write_file">'
            '<parameter name="path">a.txt</parameter>'
            '<parameter name="text">hello\n</invoke>'
            f"{TOOL_CALL_END} after"
        )
        reference = MinimaxM2Detector().detect_and_parse(single, self.tools)
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in reference.calls],
            [("write_file", {"path": "a.txt", "text": "hello"})],
        )
        self.assertEqual(reference.normal_text, " after")
        got, normal = self._stream([single])
        self.assertEqual(
            [(name, json.loads(args)) for name, args in got],
            [("write_file", {"path": "a.txt"})],
        )
        self.assertEqual(normal, " after")

    def test_streaming_late_parameter_close_with_nested_close_tags(self):
        """Document the streaming limit when a value contains both close tags.

        Non-streaming sees the real </parameter> later in the full text and
        keeps the whole value. Streaming must decide when the buffer ends at the
        value's own block-end token; since the real </parameter> has not
        arrived yet, it takes the tolerated missing-</parameter> path. Update
        both expectations together if the streaming boundary is reworked.
        """
        text = (
            f'{TOOL_CALL_START}\n<invoke name="write_file">\n'
            '<parameter name="path">a.txt</parameter>\n'
            '<parameter name="text">x </invoke> </minimax:tool_call> y</parameter>\n'
            f"</invoke>\n{TOOL_CALL_END}"
        )
        reference = MinimaxM2Detector().detect_and_parse(text, self.tools)
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in reference.calls],
            [
                (
                    "write_file",
                    {"path": "a.txt", "text": "x </invoke> </minimax:tool_call> y"},
                )
            ],
        )
        self.assertEqual(reference.normal_text, "")

        chunks = []
        for part in re.split(f"({TOOL_CALL_START}|{TOOL_CALL_END})", text):
            if part in (TOOL_CALL_START, TOOL_CALL_END):
                chunks.append(part)
            else:
                chunks.extend(part[i : i + 4] for i in range(0, len(part), 4))
        got, normal = self._stream(chunks)
        self.assertEqual(
            [(name, json.loads(args)) for name, args in got],
            [("write_file", {"path": "a.txt"})],
        )
        self.assertEqual(normal, " y</parameter>\n</invoke>\n</minimax:tool_call>")

    def test_two_calls_keep_their_own_arguments(self):
        self.assert_stream_matches_final(
            f'{TOOL_CALL_START}<invoke name="get_weather">'
            f'<parameter name="city">Beijing</parameter></invoke>'
            f'<invoke name="noop"></invoke>'
            f'<invoke name="get_weather">'
            f'<parameter name="days">3</parameter></invoke>{TOOL_CALL_END}'
        )

    def test_normal_text_after_tool_call(self):
        self.assert_stream_matches_final(
            f'{TOOL_CALL_START}<invoke name="get_weather"></invoke>{TOOL_CALL_END}'
            f' Then <invoke name="noop"> {TOOL_CALL_START}<invoke name="noop">'
            f"</invoke>{TOOL_CALL_END} Done."
        )

    def test_unknown_tool_is_dropped_not_leaked(self):
        self.assert_stream_matches_final(
            f'{TOOL_CALL_START}<invoke name="not_registered"></invoke>'
            f'<invoke name="noop"></invoke>{TOOL_CALL_END}'
        )


if __name__ == "__main__":
    unittest.main()
