import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import (
    DeepSeekV4Detector,
    InfixV1ReasoningDetector,
    ReasoningParser,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestInfixV1Reasoning(unittest.TestCase):
    def test_independent_detector_preserves_split(self):
        parser = ReasoningParser("infix_v1", force_reasoning=True)
        self.assertIs(type(parser.detector), InfixV1ReasoningDetector)
        reason, content = parser.parse_non_stream("reason</think>answer</think>")
        self.assertEqual(reason, "reason")
        self.assertEqual(content, "answer</think>")

    def test_other_detector_retains_content(self):
        parser = ReasoningParser("deepseek-v4", force_reasoning=True)
        self.assertIs(type(parser.detector), DeepSeekV4Detector)
        self.assertEqual(
            parser.parse_non_stream("reason</think>answer</think>"),
            ("reason", "answer</think>"),
        )

    def test_tool_arguments_preserve_end_marker(self):
        tools = [
            Tool.model_validate(
                {
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "parameters": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                        },
                    },
                }
            )
        ]
        tool_parser = FunctionCallParser(tools, "infix_v1")
        content, calls = tool_parser.parse_non_stream(
            "answer</think>\n\n<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="echo">\n'
            '<｜DSML｜parameter name="text" string="true"></think></｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
        )
        self.assertEqual(content, "answer</think>")
        self.assertEqual(json.loads(calls[0].parameters), {"text": "</think>"})


if __name__ == "__main__":
    unittest.main()
