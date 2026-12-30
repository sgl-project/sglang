"""Streaming unknown-tool handling in BaseFormatDetector and its subclasses."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.hermes_detector import HermesDetector
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.mistral_detector import MistralDetector
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="get_weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        ),
    )
]


def _stream_calls(detector, chunks):
    calls, normal = {}, ""
    for chunk in chunks:
        for result in detector.parse_streaming_segments(chunk, TOOLS):
            normal += result.normal_text
            for item in result.calls:
                slot = calls.setdefault(item.tool_index, {"name": None, "args": ""})
                slot["name"] = item.name or slot["name"]
                slot["args"] += item.parameters or ""
    finish_result = detector.finish(TOOLS)
    normal += finish_result.normal_text
    return normal, [
        (idx, calls[idx]["name"], json.loads(calls[idx]["args"]))
        for idx in sorted(calls)
    ]


class TestBaseFormatDetectorStreamingUnknownTools(unittest.TestCase):
    def test_dropped_unknown_tool_preserves_parallel_indices_and_does_not_leak_args(
        self,
    ):
        cases = [
            (
                "hermes",
                HermesDetector,
                [
                    '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
                    '<tool_call>{"name": "unknown_fn", ',
                    '"arguments": {"city": "Paris"}}</tool_call>',
                    '<tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>',
                ],
            ),
            (
                "qwen25",
                Qwen25Detector,
                [
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>\n',
                    '<tool_call>\n{"name": "unknown_fn", ',
                    '"arguments": {"city": "Paris"}}\n</tool_call>\n',
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>',
                ],
            ),
        ]
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            for label, detector_cls, chunks in cases:
                for variant_name, stream_chunks in (
                    ("split", chunks),
                    ("single", ["".join(chunks)]),
                ):
                    with self.subTest(detector=label, variant=variant_name):
                        detector = detector_cls()
                        normal, calls = _stream_calls(detector, stream_chunks)
                        self.assertEqual(normal.strip(), "")
                        self.assertEqual(
                            calls,
                            [
                                (0, "get_weather", {"city": "Tokyo"}),
                                (1, "get_weather", {"city": "NYC"}),
                            ],
                        )
                        self.assertEqual(len(detector.streamed_args_for_tool), 2)

    def test_dropped_first_unknown_tool_keeps_subsequent_valid_call_at_index_zero(self):
        cases = [
            (
                "hermes",
                HermesDetector,
                [
                    '<tool_call>{"name": "unknown_fn", "arguments": {"city": "Paris"}}</tool_call>',
                    '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
                ],
            ),
            (
                "qwen25",
                Qwen25Detector,
                [
                    '<tool_call>\n{"name": "unknown_fn", "arguments": {"city": "Paris"}}\n</tool_call>\n',
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>',
                ],
            ),
            (
                "json_array",
                JsonArrayParser,
                [
                    '[{"name": "unknown_fn", "arguments": {"city": "Paris"}}, ',
                    '{"name": "get_weather", "arguments": {"city": "Tokyo"}}]',
                ],
            ),
        ]
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            for label, detector_cls, chunks in cases:
                with self.subTest(detector=label):
                    normal, calls = _stream_calls(detector_cls(), chunks)
                    self.assertEqual(normal.strip(), "")
                    self.assertEqual(calls, [(0, "get_weather", {"city": "Tokyo"})])

    def test_forward_unknown_tools_streams_unknown_calls(self):
        cases = [
            (
                "hermes",
                HermesDetector,
                [
                    '<tool_call>{"name": "unknown_fn", ',
                    '"arguments": {"city": "Paris"}}</tool_call>',
                ],
            ),
            (
                "qwen25",
                Qwen25Detector,
                [
                    '<tool_call>\n{"name": "unknown_fn", ',
                    '"arguments": {"city": "Paris"}}\n</tool_call>',
                ],
            ),
            (
                "mistral_canonical",
                MistralDetector,
                [
                    '[TOOL_CALLS] [{"name": "unknown_fn", ',
                    '"arguments": {"city": "Paris"}}]',
                ],
            ),
        ]
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            for label, detector_cls, chunks in cases:
                with self.subTest(detector=label):
                    normal, calls = _stream_calls(detector_cls(), chunks)
                    self.assertEqual(normal.strip(), "")
                    self.assertEqual(calls, [(0, "unknown_fn", {"city": "Paris"})])

    def test_unhashable_tool_name_is_dropped_without_raising(self):
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            normal, calls = _stream_calls(
                HermesDetector(),
                [
                    '<tool_call>{"name": ["bad"], "arguments": {}}</tool_call>',
                    '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
                ],
            )
            self.assertEqual(normal.strip(), "")
            self.assertEqual(calls, [(0, "get_weather", {"city": "Tokyo"})])


if __name__ == "__main__":
    unittest.main()
