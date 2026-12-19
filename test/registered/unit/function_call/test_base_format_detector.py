"""Streaming JSON arguments shared by the base detector's callers."""

import json
import unittest
from unittest.mock import patch

from sglang.srt.function_call import base_format_detector
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.llama32_detector import Llama32Detector
from sglang.srt.function_call.mistral_detector import MistralDetector
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
from sglang.srt.function_call.trinity_detector import TrinityDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import weather_and_search_tools
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestStreamingStringArguments(CustomTestCase):
    def setUp(self):
        self.tools = weather_and_search_tools()

    def test_long_string_does_not_reparse_the_call_per_chunk(self):
        query = 'def f(x):\n    return "你好" + x\n' * 20
        encoded = json.dumps(query, ensure_ascii=False)[1:-1]
        for detector in (
            Qwen25Detector(),
            Llama32Detector(),
            MistralDetector(),
            TrinityDetector(),
            JsonArrayParser(),
        ):
            with self.subTest(detector=type(detector).__name__):
                start = detector.bot_token + '{"name":"search","arguments":{"query":"'
                results = detector.parse_streaming_segments(start, self.tools)
                with patch.object(
                    base_format_detector,
                    "_partial_json_loads",
                    wraps=base_format_detector._partial_json_loads,
                ) as loads:
                    for i in range(0, len(encoded), 4):
                        results.extend(
                            detector.parse_streaming_segments(
                                encoded[i : i + 4], self.tools
                            )
                        )
                    self.assertEqual(loads.call_count, 0)
                results.extend(
                    detector.parse_streaming_segments(
                        '"}}' + detector.eot_token, self.tools
                    )
                )
                calls = [call for result in results for call in result.calls]
                self.assertEqual([call.name for call in calls if call.name], ["search"])
                self.assertEqual(
                    json.loads("".join(call.parameters for call in calls)),
                    {"query": query},
                )

    def test_partial_string_state_and_next_call(self):
        detector = JsonArrayParser()
        for chunk, expected_delta in [
            ('[{"name":"search","parameters":{"query":"abc', ""),
            ("d  ", '{"query": "abc'),
            ("\\", "d"),
            ("n ", "  "),
        ]:
            (result,) = detector.parse_streaming_segments(chunk, self.tools)
            self.assertEqual([c.parameters for c in result.calls], [expected_delta])

        # Serving uses both fields if generation stops inside the string.
        self.assertEqual(
            detector.prev_tool_call_arr[0]["arguments"], {"query": "abcd  \n"}
        )
        self.assertEqual(detector.streamed_args_for_tool, ['{"query": "abcd  '])
        for chunk in (
            r"\u4",
            "f60",
            '"}},{"name":"search","arguments":{"query":"2"}}]',
        ):
            detector.parse_streaming_segments(chunk, self.tools)
        self.assertEqual(
            list(map(json.loads, detector.streamed_args_for_tool)),
            [{"query": "abcd  \n 你"}, {"query": "2"}],
        )

    def test_matching_string_in_another_field_is_not_an_argument(self):
        detector = JsonArrayParser()
        for chunk in [
            '[{"name":"search","arguments":{"query":"abc"},"other":{"query":"abc',
            "def",
            '"}}]',
        ]:
            detector.parse_streaming_segments(chunk, self.tools)
            self.assertEqual(
                detector.prev_tool_call_arr[0]["arguments"], {"query": "abc"}
            )

    def test_new_call_after_mistral_compact_format(self):
        detector = MistralDetector()
        start = detector.bot_token + '{"name":"search","arguments":{"query":"abc'
        for chunk in (start, '[ARGS]{}"}}]', '[TOOL_CALLS]search[ARGS]{"query":"ok"}'):
            detector.parse_streaming_segments(chunk, self.tools)
        # The same prefix now belongs to a new call, which needs its own name.
        (result,) = detector.parse_streaming_segments(start, self.tools)
        self.assertEqual([c.name for c in result.calls], ["search"])


if __name__ == "__main__":
    unittest.main()
