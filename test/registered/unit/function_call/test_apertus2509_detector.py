"""Apertus 2509 streaming must release held-back text when generation ends."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CALL = '<|tools_prefix|>[{"get_weather": {"city": "Paris"}}]<|tools_suffix|>'


class TestApertus2509Detector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                ),
            )
        ]

    def _stream(self, chunks):
        parser = FunctionCallParser(self.tools, "apertus2509")
        normal, calls = "", []
        for chunk in chunks:
            text, emitted = parser.parse_stream_chunk(chunk)
            normal += text
            calls.extend(emitted)
        text, emitted = parser.parse_stream_end()
        normal += text
        calls.extend(emitted)
        self.assertEqual(parser.parse_stream_end(), ("", []))
        return normal, calls

    def test_generation_ends_inside_opening_marker(self):
        prefix = "<|tools_prefix|>["
        for end in range(1, len(prefix)):
            text = "Answer " + prefix[:end]
            with self.subTest(text=text):
                for chunks in ([text], list(text)):
                    self.assertEqual(self._stream(chunks), (text, []))

    def test_generation_ends_inside_tools_block(self):
        for end in (len("<|tools_prefix|>["), len(CALL) - 5):
            text = "Hi " + CALL[:end]
            with self.subTest(text=text):
                normal, calls = FunctionCallParser(
                    self.tools, "apertus2509"
                ).parse_non_stream(text)
                self.assertEqual(calls, [])
                for chunks in ([text], list(text)):
                    self.assertEqual(self._stream(chunks), (normal, []))

    def test_complete_call_is_unchanged(self):
        normal, calls = self._stream(list("Hi " + CALL))
        self.assertEqual(normal, "Hi ")
        self.assertEqual([c.name for c in calls if c.name], ["get_weather"])
        self.assertEqual(
            json.loads("".join(c.parameters for c in calls)), {"city": "Paris"}
        )


if __name__ == "__main__":
    unittest.main()
