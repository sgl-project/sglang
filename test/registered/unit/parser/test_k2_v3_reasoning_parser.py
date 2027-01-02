import unittest

from sglang.srt.parser.reasoning_parser import K2V3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, stage="nightly", runner_config="cpu-intel-ut")


class TestK2V3ReasoningParser(CustomTestCase):
    def test_end_only_output_preserves_newlines(self):
        result = K2V3Detector().detect_and_parse("\nreasoning\n</ifm|think>\nanswer")
        self.assertEqual(result.reasoning_text, "\nreasoning\n")
        self.assertEqual(result.normal_text, "\nanswer")

    def test_tool_group_implicitly_ends_malformed_reasoning(self):
        result = K2V3Detector().detect_and_parse(
            "reasoning\n<ifm|tool_calls><ifm|tool_call>x</ifm|tool_call>"
        )
        self.assertEqual(result.reasoning_text, "reasoning\n")
        self.assertTrue(result.normal_text.startswith("<ifm|tool_calls>"))

    def test_streaming_partial_tags(self):
        detector = K2V3Detector(reasoning_effort="medium")
        reasoning = ""
        normal = ""
        wire = "work</ifm|think_fast>\nanswer"
        for char in wire:
            result = detector.parse_streaming_increment(char)
            reasoning += result.reasoning_text
            normal += result.normal_text
        end = detector.finish()
        reasoning += end.reasoning_text
        normal += end.normal_text
        self.assertEqual(reasoning, "work")
        self.assertEqual(normal, "\nanswer")


if __name__ == "__main__":
    unittest.main()
