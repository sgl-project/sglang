import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.trinity_detector import TrinityDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


class TestTrinityDetector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="run",
                    parameters={
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                    },
                ),
            )
        ]
        self.text = (
            "<think>reasoning</think>answer"
            '<tool_call>\n{"name": "run", "arguments": {"code": "x"}}\n</tool_call>'
        )

    def _stream(self, chunks):
        detector = TrinityDetector()
        normal, calls = "", []
        for chunk in chunks:
            for result in detector.parse_streaming_segments(chunk, self.tools):
                normal += result.normal_text or ""
                calls.extend(result.calls)
        tail = detector.finish(self.tools)
        normal += tail.normal_text or ""
        calls.extend(tail.calls)
        return normal, [(call.name, call.parameters) for call in calls]

    def test_detect_and_parse_strips_think_tags(self):
        result = TrinityDetector().detect_and_parse(self.text, self.tools)
        self.assertEqual(result.normal_text, "reasoninganswer")
        self.assertEqual([call.name for call in result.calls], ["run"])

    def test_streaming_output_does_not_depend_on_chunk_boundaries(self):
        reference = self._stream([self.text])
        self.assertEqual(reference[0], "reasoninganswer")
        self.assertEqual(reference[1], [("run", ""), (None, '{"code": "x"}')])
        for split in range(1, len(self.text)):
            chunked = self._stream([self.text[:split], self.text[split:]])
            self.assertEqual(
                chunked, reference, msg=f"output changed when split at {split}"
            )

    def test_streaming_strips_tags_keeps_think_content(self):
        reference = self._stream([self.text])
        chunked = self._stream(
            [
                "<",
                "think",
                ">reasoning<",
                "/think",
                '>answer<tool_call>\n{"name": "run", "arguments": {"code": "x"}}\n</tool_call>',
            ]
        )
        self.assertEqual(chunked, reference)

    def test_finish_flushes_unclosed_tag_prefix_as_text(self):
        normal, calls = self._stream(["plain<thi"])
        self.assertEqual(normal, "plain<thi")
        self.assertEqual(calls, [])

    def test_angle_bracket_in_plain_text_passes_through(self):
        normal, calls = self._stream(["1 < 2 and <unknown> stays"])
        self.assertEqual(normal, "1 < 2 and <unknown> stays")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
