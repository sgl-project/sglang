import unittest

from sglang.srt.parser.reasoning_parser import K2V3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestK2V3ReasoningParser(CustomTestCase):
    END_TOKENS = (
        "</ifm|think>",
        "</ifm|think_fast>",
        "</ifm|think_faster>",
    )
    TOOL_CALL = (
        '<ifm|tool_calls><ifm|tool_call>ping{"text":"</ifm|think>"}'
        "</ifm|tool_call></ifm|tool_calls>"
    )

    def _stream(self, effort, chunks):
        detector = K2V3Detector(reasoning_effort=effort)
        reasoning = ""
        normal = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk)
            reasoning += result.reasoning_text
            normal += result.normal_text
        result = detector.finish()
        reasoning += result.reasoning_text
        normal += result.normal_text
        return reasoning, normal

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

    def test_any_effort_end_token_closes_reasoning(self):
        """Text after any effort's end tag is content, never part of reasoning."""
        answer = "The capital of France is **Paris**."
        for effort in ("low", "medium", "high"):
            for end_token in self.END_TOKENS:
                wire = f"Simple.{end_token}{answer}"
                with self.subTest(effort=effort, end_token=end_token):
                    result = K2V3Detector(reasoning_effort=effort).detect_and_parse(
                        wire
                    )
                    self.assertEqual(result.reasoning_text, "Simple.")
                    self.assertEqual(result.normal_text, answer)
                    self.assertEqual(self._stream(effort, [wire]), ("Simple.", answer))
                    self.assertEqual(
                        self._stream(effort, list(wire)), ("Simple.", answer)
                    )

    def test_stream_split_inside_cross_effort_end_token(self):
        """An end tag split across chunks still ends reasoning at that tag."""
        for effort in ("low", "medium"):
            for end_token in self.END_TOKENS:
                wire = f"work{end_token}answer"
                for offset in (1, len(end_token) // 2, len(end_token) - 1):
                    split = wire.index(end_token) + offset
                    with self.subTest(
                        effort=effort, end_token=end_token, offset=offset
                    ):
                        self.assertEqual(
                            self._stream(effort, [wire[:split], wire[split:]]),
                            ("work", "answer"),
                        )

    def test_earliest_boundary_wins_over_end_tag_in_tool_call(self):
        """A tool-call boundary before an end tag keeps the tool call in content."""
        for effort in ("high", "medium", "low"):
            for end_token in ("", *self.END_TOKENS):
                wire = f"plan{end_token}{self.TOOL_CALL}"
                with self.subTest(effort=effort, end_token=end_token):
                    result = K2V3Detector(reasoning_effort=effort).detect_and_parse(
                        wire
                    )
                    self.assertEqual(result.reasoning_text, "plan")
                    self.assertEqual(result.normal_text, self.TOOL_CALL)
                    self.assertEqual(
                        self._stream(effort, [wire]), ("plan", self.TOOL_CALL)
                    )
                    self.assertEqual(
                        self._stream(effort, list(wire)), ("plan", self.TOOL_CALL)
                    )


if __name__ == "__main__":
    unittest.main()
