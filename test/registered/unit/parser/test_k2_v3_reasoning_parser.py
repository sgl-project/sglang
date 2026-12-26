import unittest

from sglang.srt.parser.reasoning_parser import K2V3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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

    def test_cross_effort_end_tags_non_streaming_and_streaming(self):
        efforts = ("low", "medium", "high")
        end_tags = ("</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>")
        for effort in efforts:
            for end_tag in end_tags:
                wire = f"Simple.{end_tag}The capital of France is **Paris**."
                with self.subTest(effort=effort, end_tag=end_tag, mode="non_stream"):
                    res = K2V3Detector(reasoning_effort=effort).detect_and_parse(wire)
                    self.assertEqual(res.reasoning_text, "Simple.")
                    self.assertEqual(
                        res.normal_text, "The capital of France is **Paris**."
                    )

                for stream_reasoning in (True, False):
                    for chunk_size in (1, 4, 11):
                        with self.subTest(
                            effort=effort,
                            end_tag=end_tag,
                            stream_reasoning=stream_reasoning,
                            chunk_size=chunk_size,
                        ):
                            detector = K2V3Detector(
                                stream_reasoning=stream_reasoning,
                                reasoning_effort=effort,
                            )
                            reasoning = ""
                            normal = ""
                            for idx in range(0, len(wire), chunk_size):
                                part = detector.parse_streaming_increment(
                                    wire[idx : idx + chunk_size]
                                )
                                reasoning += part.reasoning_text
                                normal += part.normal_text
                            tail = detector.finish()
                            reasoning += tail.reasoning_text
                            normal += tail.normal_text
                            if stream_reasoning:
                                self.assertEqual(reasoning, "Simple.")
                            self.assertEqual(
                                normal, "The capital of France is **Paris**."
                            )

                # Empty reasoning block starting directly with any of the three end tags.
                empty_wire = f"{end_tag}Hello"
                with self.subTest(effort=effort, end_tag=end_tag, mode="empty_stream"):
                    detector = K2V3Detector(reasoning_effort=effort)
                    normal = ""
                    reasoning = ""
                    for ch in (empty_wire[:8], empty_wire[8:]):
                        part = detector.parse_streaming_increment(ch)
                        reasoning += part.reasoning_text
                        normal += part.normal_text
                    tail = detector.finish()
                    reasoning += tail.reasoning_text
                    normal += tail.normal_text
                    self.assertEqual(reasoning, "")
                    self.assertEqual(normal, "Hello")

    def test_continued_message_reopened_reasoning_with_tool_call_quoting_end_tag(self):
        tool_block = (
            "<ifm|tool_calls><ifm|tool_call>write"
            "<ifm|arg_key>text</ifm|arg_key>"
            "<ifm|arg_value>quote </ifm|think> inside arg</ifm|arg_value>"
            "</ifm|tool_call></ifm|tool_calls>"
        )
        for effort, start_tag in (
            ("low", "<ifm|think_faster>"),
            ("medium", "<ifm|think_fast>"),
            ("high", "<ifm|think>"),
        ):
            wire = f"{start_tag}plan\n{tool_block}"
            with self.subTest(effort=effort):
                detector = K2V3Detector(
                    continue_final_message=True,
                    previous_content="prior thinking</ifm|think>prior answer",
                    reasoning_effort=effort,
                )
                res = detector.detect_and_parse(wire)
                self.assertEqual(res.reasoning_text, "plan\n")
                self.assertEqual(res.normal_text, tool_block)

                stream_detector = K2V3Detector(
                    continue_final_message=True,
                    previous_content="prior thinking</ifm|think>prior answer",
                    reasoning_effort=effort,
                )
                s_reasoning = ""
                s_normal = ""
                for idx in range(0, len(wire), 5):
                    part = stream_detector.parse_streaming_increment(
                        wire[idx : idx + 5]
                    )
                    s_reasoning += part.reasoning_text
                    s_normal += part.normal_text
                tail = stream_detector.finish()
                s_reasoning += tail.reasoning_text
                s_normal += tail.normal_text
                self.assertEqual(s_reasoning, "plan\n")
                self.assertEqual(s_normal, tool_block)


if __name__ == "__main__":
    unittest.main()
