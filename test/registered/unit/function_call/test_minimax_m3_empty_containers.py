import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.minimax_m3 import MINIMAX_NS_TOKEN, MinimaxM3Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMinimaxM3EmptyContainers(unittest.TestCase):
    """Streamed empty container parameters keep their schema type and match non-streaming."""

    def _assert_all_chunkings_agree(self, schema, body, expected):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="create_event",
                    parameters={"type": "object", "properties": {"payload": schema}},
                ),
            )
        ]
        segments = [
            MINIMAX_NS_TOKEN + tag
            for tag in (
                "<tool_call>",
                '<invoke name="create_event">',
                *body,
                "</invoke>",
                "</tool_call>",
            )
        ]
        wire = "".join(segments)
        parsed = MinimaxM3Detector().detect_and_parse(wire, tools)
        self.assertEqual(len(parsed.calls), 1)
        self.assertEqual(parsed.calls[0].name, "create_event")
        self.assertEqual(json.loads(parsed.calls[0].parameters), {"payload": expected})

        for mode, chunks in (
            ("single_chunk", [wire]),
            ("per_tag", segments),
            ("per_char", list(wire)),
        ):
            with self.subTest(mode=mode):
                detector = MinimaxM3Detector()
                calls = [
                    call
                    for chunk in chunks
                    for call in detector.parse_streaming_increment(chunk, tools).calls
                ]
                self.assertEqual({call.tool_index for call in calls}, {0})
                self.assertEqual(
                    [call.name for call in calls if call.name], ["create_event"]
                )
                self.assertEqual(
                    json.loads("".join(call.parameters for call in calls)),
                    {"payload": expected},
                )

    def test_empty_arrays(self):
        """Empty and whitespace-only arrays remain lists under every chunking."""
        for schema_type in ("array", ["array", "null"]):
            for whitespace in ("", "  \n\t  "):
                with self.subTest(schema_type=schema_type, whitespace=whitespace):
                    self._assert_all_chunkings_agree(
                        {"type": schema_type, "items": {"type": "string"}},
                        ("<payload>" + whitespace, "</payload>"),
                        [],
                    )

    def test_empty_object(self):
        """An empty body only becomes a list when the schema allows an array."""
        self._assert_all_chunkings_agree(
            {"type": "object"}, ("<payload>", "</payload>"), {}
        )


if __name__ == "__main__":
    unittest.main()
