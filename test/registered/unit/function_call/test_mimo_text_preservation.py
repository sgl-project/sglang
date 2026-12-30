import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.mimo_detector import MiMoDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMiMoTextPreservation(CustomTestCase):
    def test_keep_text_outside_recognized_calls(self):
        """Text and unparsed blocks around calls must stay in content; framing newlines must not."""
        tools = [Tool(type="function", function=Function(name="lookup"))]
        call = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        malformed = "<tool_call>example</tool_call>"

        for text, num_calls, content in (
            (f"before{call} between {call}after", 2, "before between after"),
            (f"{malformed}{call}", 1, malformed),
            (f"{call}\n{call}\n", 2, ""),
        ):
            with self.subTest(text=text):
                result = MiMoDetector().detect_and_parse(text, tools)
                self.assertEqual(len(result.calls), num_calls)
                self.assertEqual(result.normal_text, content)


if __name__ == "__main__":
    unittest.main()
