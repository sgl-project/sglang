import json
import re
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.mimo_detector import MiMoDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tool(name: str, properties: dict) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description="test tool",
            parameters={"type": "object", "properties": properties},
        ),
    )


def _tokenize_mimo_chunks(
    text: str, chunk_size: int, split_inner_special: bool = False
) -> list[str]:
    """Split text into streaming chunks while keeping structural <tool_call> atomic.

    In MiMo-V2-Flash, ``<tool_call>`` and ``</tool_call>`` are vocabulary tokens,
    while markers inside parameter text may arrive either as whole tokens or split
    across ordinary subword tokens.
    """
    special = (
        ("<tool_call>",) if split_inner_special else ("<tool_call>", "</tool_call>")
    )
    pattern = "(" + "|".join(map(re.escape, special)) + ")"
    chunks: list[str] = []
    for part in re.split(pattern, text):
        if not part:
            continue
        if part in special:
            chunks.append(part)
        else:
            for i in range(0, len(part), chunk_size):
                chunks.append(part[i : i + chunk_size])
    return chunks


class TestMiMoDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            _tool(
                "write_file",
                {
                    "path": {"type": "string"},
                    "text": {"type": "string"},
                },
            )
        ]

    def _run_streaming(self, chunks: list[str]):
        detector = MiMoDetector()
        normal_parts = []
        calls = []
        for chunk in chunks:
            res = detector.parse_streaming_increment(chunk, self.tools)
            if res.normal_text:
                normal_parts.append(res.normal_text)
            calls.extend(res.calls)
        end_res = detector.finish(self.tools)
        if end_res.normal_text:
            normal_parts.append(end_res.normal_text)
        calls.extend(end_res.calls)
        return "".join(normal_parts), calls

    def test_closing_tags_inside_parameter_value_non_streaming_and_streaming(self):
        markers = [
            "the end tag",
            "</function>",
            "</tool_call>",
            "<function=inner>",
            '<functions>\n  <function name="f1">body</function>\n</functions>',
        ]
        for marker in markers:
            text_val = f"The call ends with {marker} and then stops."
            output = (
                "<tool_call>\n<function=write_file>\n"
                "<parameter=path>notes.txt</parameter>\n"
                f"<parameter=text>{text_val}</parameter>\n"
                "</function>\n</tool_call>"
            )
            expected = {"path": "notes.txt", "text": text_val}

            with self.subTest(marker=marker, mode="non-streaming"):
                detector = MiMoDetector()
                res = detector.detect_and_parse(output, self.tools)
                self.assertEqual(res.normal_text, "")
                self.assertEqual(len(res.calls), 1)
                self.assertEqual(res.calls[0].name, "write_file")
                self.assertEqual(json.loads(res.calls[0].parameters), expected)

            for split_inner in (False, True):
                for chunk_size in (1, 3, 7, len(output)):
                    mode = f"stream-{chunk_size}-split={split_inner}"
                    with self.subTest(marker=marker, mode=mode):
                        chunks = _tokenize_mimo_chunks(
                            output, chunk_size, split_inner_special=split_inner
                        )
                        normal, calls = self._run_streaming(chunks)
                        self.assertEqual(normal, "")
                        self.assertEqual(len(calls), 1)
                        self.assertEqual(calls[0].name, "write_file")
                        self.assertEqual(json.loads(calls[0].parameters), expected)

    def test_open_tool_call_tag_inside_parameter_value(self):
        text_val = "The call starts with <tool_call> and ends with </tool_call>."
        output = (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>notes.txt</parameter>\n"
            f"<parameter=text>{text_val}</parameter>\n"
            "</function>\n</tool_call>"
        )
        expected = {"path": "notes.txt", "text": text_val}

        detector = MiMoDetector()
        res = detector.detect_and_parse(output, self.tools)
        self.assertEqual(res.normal_text, "")
        self.assertEqual(len(res.calls), 1)
        self.assertEqual(json.loads(res.calls[0].parameters), expected)

        chunks = _tokenize_mimo_chunks(output, 1, split_inner_special=True)
        normal, calls = self._run_streaming(chunks)
        self.assertEqual(normal, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].parameters), expected)

    def test_multiple_tool_calls_with_closing_tags_in_parameter(self):
        first_text = "First has </function> and </tool_call> inside."
        second_text = "Second has </tool_call> and </function> too."
        output = (
            "Preface.\n"
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>a.txt</parameter>\n"
            f"<parameter=text>{first_text}</parameter>\n"
            "</function>\n</tool_call>"
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>b.txt</parameter>\n"
            f"<parameter=text>{second_text}</parameter>\n"
            "</function>\n</tool_call>"
        )
        expected = [
            {"path": "a.txt", "text": first_text},
            {"path": "b.txt", "text": second_text},
        ]

        detector = MiMoDetector()
        res = detector.detect_and_parse(output, self.tools)
        self.assertEqual(res.normal_text, "Preface.\n")
        self.assertEqual([c.name for c in res.calls], ["write_file", "write_file"])
        self.assertEqual([json.loads(c.parameters) for c in res.calls], expected)

        for chunk_size in (1, 5):
            with self.subTest(chunk_size=chunk_size):
                chunks = _tokenize_mimo_chunks(
                    output, chunk_size, split_inner_special=True
                )
                normal, calls = self._run_streaming(chunks)
                self.assertEqual(normal, "Preface.\n")
                self.assertEqual([c.tool_index for c in calls], [0, 1])
                self.assertEqual([json.loads(c.parameters) for c in calls], expected)

    def test_missing_parameter_close_does_not_absorb_next_call_and_recovers_value(self):
        two_calls = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.txt</parameter>\n"
            "<parameter=text>hello\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>b.txt</parameter>\n"
            "<parameter=text>bye</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        expected_two = [
            {"path": "a.txt", "text": "hello"},
            {"path": "b.txt", "text": "bye"},
        ]
        res_two = MiMoDetector().detect_and_parse(two_calls, self.tools)
        self.assertEqual(res_two.normal_text, "")
        self.assertEqual(
            [json.loads(c.parameters) for c in res_two.calls], expected_two
        )

        for chunk_size in (1, 4, len(two_calls)):
            with self.subTest(case="two_calls", chunk_size=chunk_size):
                chunks = _tokenize_mimo_chunks(
                    two_calls, chunk_size, split_inner_special=True
                )
                normal, calls = self._run_streaming(chunks)
                self.assertEqual(normal, "")
                self.assertEqual([c.tool_index for c in calls], [0, 1])
                self.assertEqual(
                    [json.loads(c.parameters) for c in calls], expected_two
                )

        single_broken = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.txt</parameter>\n"
            "<parameter=text>hello\n"
            "</function>\n"
            "</tool_call>"
        )
        res_one = MiMoDetector().detect_and_parse(single_broken, self.tools)
        self.assertEqual(res_one.normal_text, "")
        self.assertEqual(
            [json.loads(c.parameters) for c in res_one.calls],
            [{"path": "a.txt", "text": "hello"}],
        )
        for chunk_size in (1, 4, len(single_broken)):
            with self.subTest(case="single_broken", chunk_size=chunk_size):
                chunks = _tokenize_mimo_chunks(
                    single_broken, chunk_size, split_inner_special=True
                )
                normal, calls = self._run_streaming(chunks)
                self.assertEqual(normal, "")
                self.assertEqual(
                    [json.loads(c.parameters) for c in calls],
                    [{"path": "a.txt", "text": "hello"}],
                )

        sibling_broken = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.txt\n"
            "<parameter=text>hello</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        res_sibling = MiMoDetector().detect_and_parse(sibling_broken, self.tools)
        self.assertEqual(
            [json.loads(c.parameters) for c in res_sibling.calls],
            [{"path": "a.txt", "text": "hello"}],
        )

    def test_parameter_mentions_and_quoted_tool_calls_preserved_in_closed_args(self):
        def make_call(path: str, text: str) -> str:
            return (
                f"<tool_call>\n<function=write_file>\n"
                f"<parameter=path>{path}</parameter>\n"
                f"<parameter=text>{text}</parameter>\n"
                f"</function>\n</tool_call>"
            )

        cases = [
            "Use <parameter=x> here",
            "MiMo uses <function=f> and <parameter=x> tags",
            "MiMo uses <tool_call> and <parameter=x> tags",
            "MiMo uses <tool_call> and <function=f> and <parameter=x> tags",
            "Example: " + make_call("x", "1"),
            "Examples: " + make_call("x", "1") + " or " + make_call("y", "2"),
            "Example: "
            + make_call("x", "1")
            + " — MiMo uses <function=f> and <parameter=x> tags",
            "Syntax:\n<parameter=k>v</parameter>",
        ]
        for text_val in cases:
            for with_follow_on in (False, True):
                payload = make_call("a.txt", text_val)
                expected = [{"path": "a.txt", "text": text_val}]
                if with_follow_on:
                    payload = payload + "\n" + make_call("b.txt", "bye")
                    expected.append({"path": "b.txt", "text": "bye"})

                with self.subTest(
                    text_val=text_val,
                    with_follow_on=with_follow_on,
                    mode="non-streaming",
                ):
                    res = MiMoDetector().detect_and_parse(payload, self.tools)
                    self.assertEqual(res.normal_text, "")
                    self.assertEqual(
                        [json.loads(c.parameters) for c in res.calls], expected
                    )

                for chunk_size in (1, 5, len(payload)):
                    with self.subTest(
                        text_val=text_val,
                        with_follow_on=with_follow_on,
                        chunk_size=chunk_size,
                    ):
                        chunks = _tokenize_mimo_chunks(
                            payload, chunk_size, split_inner_special=True
                        )
                        normal, calls = self._run_streaming(chunks)
                        self.assertEqual(normal, "")
                        self.assertEqual(
                            [json.loads(c.parameters) for c in calls], expected
                        )


if __name__ == "__main__":
    unittest.main()
