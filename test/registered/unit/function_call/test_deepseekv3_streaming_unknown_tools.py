import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.deepseekv31_detector import DeepSeekV31Detector
from sglang.srt.function_call.deepseekv3_detector import DeepSeekV3Detector


def _collect_streaming_calls(detector, chunks, tools):
    by_idx = {}
    for chunk in chunks:
        for seg in detector.parse_streaming_segments(chunk, tools):
            for call in seg.calls:
                entry = by_idx.setdefault(
                    call.tool_index, {"name": None, "parameters": ""}
                )
                if call.name is not None:
                    entry["name"] = call.name
                if call.parameters:
                    entry["parameters"] += call.parameters
    return by_idx


class TestDeepSeekV3StreamingUnknownTools(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather for a city",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            )
        ]

    def test_streaming_drops_undefined_tool_by_default(self):
        v3_unknown_only = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>nonexistent_tool\n"
            '```json\n{"x": 1}\n```<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>"
        )
        v3_unknown_then_valid = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>nonexistent_tool\n"
            '```json\n{"x": 1}\n```<｜tool▁call▁end｜>'
            "\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            '```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>"
        )
        v31_unknown_only = (
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>nonexistent_tool<｜tool▁sep｜>{"x": 1}'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )
        v31_unknown_then_valid = (
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>nonexistent_tool<｜tool▁sep｜>{"x": 1}'
            "<｜tool▁call▁end｜>"
            '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )

        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            for det_cls, unknown_only, unknown_then_valid in [
                (DeepSeekV3Detector, v3_unknown_only, v3_unknown_then_valid),
                (DeepSeekV31Detector, v31_unknown_only, v31_unknown_then_valid),
            ]:
                # Single-chunk unknown only: no calls and no phantom tracking slots
                det = det_cls()
                calls = _collect_streaming_calls(det, [unknown_only], self.tools)
                self.assertEqual(calls, {})
                self.assertEqual(det.prev_tool_call_arr, [])
                self.assertEqual(det.streamed_args_for_tool, [])

                # Incremental token-aligned chunks: unknown dropped, following valid gets tool_index 0
                det = det_cls()
                if det_cls is DeepSeekV3Detector:
                    chunks = [
                        "<｜tool▁calls▁begin｜>",
                        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>nonexistent_tool\n",
                        '```json\n{"x": ',
                        "1}\n```",
                        "<｜tool▁call▁end｜>\n",
                        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n",
                        '```json\n{"city": "Paris"}\n```',
                        "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                    ]
                else:
                    chunks = [
                        "<｜tool▁calls▁begin｜>",
                        "<｜tool▁call▁begin｜>nonexistent_tool<｜tool▁sep｜>",
                        '{"x": ',
                        "1}",
                        "<｜tool▁call▁end｜>",
                        "<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>",
                        '{"city": "Paris"}',
                        "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                    ]
                calls = _collect_streaming_calls(det, chunks, self.tools)
                self.assertEqual(list(calls.keys()), [0])
                self.assertEqual(calls[0]["name"], "get_weather")
                self.assertEqual(json.loads(calls[0]["parameters"]), {"city": "Paris"})

                # Single-chunk unknown followed by valid
                det = det_cls()
                calls = _collect_streaming_calls(det, [unknown_then_valid], self.tools)
                self.assertEqual(list(calls.keys()), [0])
                self.assertEqual(calls[0]["name"], "get_weather")
                self.assertEqual(json.loads(calls[0]["parameters"]), {"city": "Paris"})

    def test_streaming_forwards_undefined_tool_when_enabled(self):
        v3_unknown_only = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>nonexistent_tool\n"
            '```json\n{"x": 1}\n```<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>"
        )
        v31_unknown_only = (
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>nonexistent_tool<｜tool▁sep｜>{"x": 1}'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )

        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            for det_cls, unknown_only in [
                (DeepSeekV3Detector, v3_unknown_only),
                (DeepSeekV31Detector, v31_unknown_only),
            ]:
                det = det_cls()
                calls = _collect_streaming_calls(det, [unknown_only], self.tools)
                self.assertEqual(list(calls.keys()), [0])
                self.assertEqual(calls[0]["name"], "nonexistent_tool")
                self.assertEqual(json.loads(calls[0]["parameters"]), {"x": 1})


if __name__ == "__main__":
    unittest.main()
