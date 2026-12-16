import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.mimo_detector import MiMoDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMiMoDetector(CustomTestCase):
    def test_unknown_tool_forwarding(self):
        """An unknown call must appear exactly once, either as text or as a call."""
        tools = [Tool(type="function", function=Function(name="lookup"))]
        unknown = "<tool_call><function=other></function></tool_call>"
        known = "<tool_call><function=lookup></function></tool_call>"
        text = f"before{unknown} between {known}after"

        for forward, names, content in (
            (False, ["lookup"], f"before{unknown} between after"),
            (True, ["other", "lookup"], "before between after"),
        ):
            with (
                self.subTest(forward=forward),
                envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(forward),
            ):
                result = MiMoDetector().detect_and_parse(text, tools)
                self.assertEqual([item.name for item in result.calls], names)
                self.assertEqual(result.normal_text, content)

    def test_keep_text_outside_recognized_calls(self):
        """Only successfully parsed calls may disappear from assistant content."""
        tools = [Tool(type="function", function=Function(name="lookup"))]
        call = "<tool_call><function=lookup></function></tool_call>"
        malformed = "<tool_call>example</tool_call>"
        text = f"before{call} between {malformed}{call}after<tool_call>"

        result = MiMoDetector().detect_and_parse(text, tools)

        self.assertEqual([item.name for item in result.calls], ["lookup", "lookup"])
        self.assertEqual(
            result.normal_text, f"before between {malformed}after<tool_call>"
        )


if __name__ == "__main__":
    unittest.main()
