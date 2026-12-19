import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestQwen3CoderNumbers(CustomTestCase):
    def test_number_arguments_preserve_integer_digits(self):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="lookup",
                    description="lookup",
                    parameters={
                        "type": "object",
                        "properties": {"key": {"type": "number"}},
                    },
                ),
            )
        ]
        for literal, expected in (
            ("9007199254740993", 9007199254740993),
            ("-9007199254740993", -9007199254740993),
            ("1.5", 1.5),
            ("2e3", 2000.0),
        ):
            with self.subTest(literal=literal):
                parts = [
                    "<tool_call>\n<function=lookup>\n<parameter=key>\n",
                    literal,
                    "\n</parameter>\n</function>\n</tool_call>",
                ]
                result = Qwen3CoderDetector().detect_and_parse("".join(parts), tools)
                self.assertEqual(
                    json.loads(result.calls[0].parameters), {"key": expected}
                )
                detector = Qwen3CoderDetector()
                streamed = "".join(
                    call.parameters or ""
                    for part in parts
                    for call in detector.parse_streaming_increment(part, tools).calls
                )
                self.assertEqual(json.loads(streamed), {"key": expected})
                self.assertIs(type(json.loads(streamed)["key"]), type(expected))


if __name__ == "__main__":
    unittest.main()
