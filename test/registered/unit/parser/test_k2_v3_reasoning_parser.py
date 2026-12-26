"""K2 Horizon low/medium reasoning must close on the effort tag or </ifm|think>."""

import unittest

from sglang.srt.parser.reasoning_parser import K2V3Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_OWN_END_TAGS = {
    "low": "</ifm|think_faster>",
    "medium": "</ifm|think_fast>",
    "high": "</ifm|think>",
}
_GENERIC_END_TAG = "</ifm|think>"


def _accumulate_stream(detector, chunks):
    reasoning = ""
    normal = ""
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk)
        reasoning += result.reasoning_text
        normal += result.normal_text
    end = detector.finish()
    return reasoning + end.reasoning_text, normal + end.normal_text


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

    def test_effort_own_end_tag_still_splits_content(self):
        for effort, end_tag in _OWN_END_TAGS.items():
            with self.subTest(effort=effort, mode="nonstream"):
                result = K2V3Detector(reasoning_effort=effort).detect_and_parse(
                    f"work{end_tag}\nanswer"
                )
                self.assertEqual(result.reasoning_text, "work")
                self.assertEqual(result.normal_text, "\nanswer")
            with self.subTest(effort=effort, mode="stream"):
                reasoning, normal = _accumulate_stream(
                    K2V3Detector(reasoning_effort=effort),
                    list(f"work{end_tag}\nanswer"),
                )
                self.assertEqual(reasoning, "work")
                self.assertEqual(normal, "\nanswer")

    def test_low_medium_generic_end_tag_recovers_content(self):
        for effort in ("low", "medium"):
            with self.subTest(effort=effort, mode="nonstream"):
                result = K2V3Detector(reasoning_effort=effort).detect_and_parse(
                    f"work{_GENERIC_END_TAG}\nanswer"
                )
                self.assertEqual(result.reasoning_text, "work")
                self.assertEqual(result.normal_text, "\nanswer")
            with self.subTest(effort=effort, mode="stream"):
                reasoning, normal = _accumulate_stream(
                    K2V3Detector(reasoning_effort=effort),
                    list(f"work{_GENERIC_END_TAG}\nanswer"),
                )
                self.assertEqual(reasoning, "work")
                self.assertEqual(normal, "\nanswer")

    def test_high_generic_end_tag_unchanged(self):
        result = K2V3Detector(reasoning_effort="high").detect_and_parse(
            f"work{_GENERIC_END_TAG}\nanswer"
        )
        self.assertEqual(result.reasoning_text, "work")
        self.assertEqual(result.normal_text, "\nanswer")

    def test_high_does_not_accept_effort_specific_end_tags(self):
        for end_tag in ("</ifm|think_fast>", "</ifm|think_faster>"):
            with self.subTest(end_tag=end_tag, mode="nonstream"):
                result = K2V3Detector(reasoning_effort="high").detect_and_parse(
                    f"work{end_tag}\nanswer"
                )
                self.assertEqual(result.reasoning_text, f"work{end_tag}\nanswer")
                self.assertEqual(result.normal_text, "")
            with self.subTest(end_tag=end_tag, mode="stream"):
                reasoning, normal = _accumulate_stream(
                    K2V3Detector(reasoning_effort="high"),
                    list(f"work{end_tag}\nanswer"),
                )
                self.assertEqual(reasoning, f"work{end_tag}\nanswer")
                self.assertEqual(normal, "")

    def test_streaming_generic_end_tag_split_across_chunks(self):
        for effort in ("low", "medium"):
            with self.subTest(effort=effort):
                reasoning, normal = _accumulate_stream(
                    K2V3Detector(reasoning_effort=effort),
                    ["work</ifm|th", "ink>", "\nanswer"],
                )
                self.assertEqual(reasoning, "work")
                self.assertEqual(normal, "\nanswer")


if __name__ == "__main__":
    unittest.main()
