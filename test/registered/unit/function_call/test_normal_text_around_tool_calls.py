"""Non-streaming parsing keeps the text between and after tool-call blocks.

The streaming path emits that text, but ``detect_and_parse`` used to return
only the text before the first tool-call block, so the same model output gave
different ``message.content`` depending on ``stream=true`` or ``stream=false``.
"""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.cohere_command4_detector import CohereCommand4Detector
from sglang.srt.function_call.dots_detector import DotsToolDetector
from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.srt.function_call.lfm2_detector import Lfm2Detector
from sglang.srt.function_call.xing4_0_detector import Xing4_0Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tools():
    return [
        Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get weather information",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            ),
        )
    ]


def _hermes_block(city):
    return f'<tool_call>{{"name": "get_weather", "arguments": {{"city": "{city}"}}}}</tool_call>'


def _cohere_block(city):
    return (
        '<|START_ACTION|>[{"tool_call_id": "0", "tool_name": "get_weather", '
        f'"parameters": {{"city": "{city}"}}}}]<|END_ACTION|>'
    )


def _dots_block(city):
    return (
        "<dots_function_call>"
        f'<invoke name="get_weather"><parameter name="city">{city}</parameter></invoke>'
        "</dots_function_call>"
    )


def _lfm2_block(city):
    return (
        '<|tool_call_start|>{"name": "get_weather", '
        f'"arguments": {{"city": "{city}"}}}}<|tool_call_end|>'
    )


def _xing4_0_block(city):
    return f'<tool_call>{{"name": "get_weather", "arguments": {{"city": "{city}"}}}}</tool_call>'


# Detector class -> builder for one complete tool-call block in its format.
DETECTORS = [
    (HermesDetector, _hermes_block),
    (CohereCommand4Detector, _cohere_block),
    (DotsToolDetector, _dots_block),
    (Lfm2Detector, _lfm2_block),
    (Xing4_0Detector, _xing4_0_block),
]


class TestNormalTextAroundToolCalls(unittest.TestCase):
    def test_text_between_and_after_tool_calls_is_kept(self):
        for detector_cls, block in DETECTORS:
            with self.subTest(detector=detector_cls.__name__):
                detector = detector_cls()
                text = f"Before {block('Tokyo')} between {block('Paris')} after"

                result = detector.detect_and_parse(text, _tools())

                self.assertEqual(
                    [call.name for call in result.calls], ["get_weather", "get_weather"]
                )
                self.assertEqual(
                    [json.loads(call.parameters)["city"] for call in result.calls],
                    ["Tokyo", "Paris"],
                )
                self.assertIn("Before", result.normal_text)
                self.assertIn("between", result.normal_text)
                self.assertIn("after", result.normal_text)
                self.assertNotIn(detector.bot_token, result.normal_text)
                self.assertNotIn(detector.eot_token, result.normal_text)

    def test_tool_call_only_text_has_no_normal_text(self):
        for detector_cls, block in DETECTORS:
            with self.subTest(detector=detector_cls.__name__):
                detector = detector_cls()
                result = detector.detect_and_parse(block("Tokyo"), _tools())

                self.assertEqual(result.normal_text, "")
                self.assertEqual(len(result.calls), 1)

    def test_unterminated_trailing_block_is_not_returned_as_text(self):
        # The streaming path withholds a block until its closing token arrives,
        # so a response truncated inside a block must not leak its markup.
        truncated = {
            DotsToolDetector: "Before <dots_function_call>"
            '<invoke name="get_weather"><parameter name="city">Tok',
            Lfm2Detector: 'Before <|tool_call_start|>{"name": "get_weather", '
            '"arguments": {"city": "Tok',
            Xing4_0Detector: 'Before <tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Tok',
        }
        for detector_cls, text in truncated.items():
            with self.subTest(detector=detector_cls.__name__):
                detector = detector_cls()
                result = detector.detect_and_parse(text, _tools())

                self.assertEqual(result.normal_text, "Before")
                self.assertNotIn(detector.bot_token, result.normal_text)

    def test_truncated_cohere_block_still_yields_its_partial_call(self):
        # A response cut before <|END_ACTION|> has no closed block, so the
        # partial-JSON fallback has to run on the trailing body.
        detector = CohereCommand4Detector()
        text = (
            'Before <|START_ACTION|>[{"tool_call_id": "0", '
            '"tool_name": "get_weather", "parameters": {"city": "Tokyo"}}'
        )

        result = detector.detect_and_parse(text, _tools())

        self.assertEqual([call.name for call in result.calls], ["get_weather"])
        self.assertEqual(json.loads(result.calls[0].parameters)["city"], "Tokyo")
        self.assertEqual(result.normal_text, "Before")

    def test_text_without_tool_calls_is_returned_unchanged(self):
        for detector_cls, _ in DETECTORS:
            with self.subTest(detector=detector_cls.__name__):
                detector = detector_cls()
                result = detector.detect_and_parse("Just plain text.", _tools())

                self.assertEqual(result.normal_text, "Just plain text.")
                self.assertEqual(result.calls, [])


if __name__ == "__main__":
    unittest.main()
