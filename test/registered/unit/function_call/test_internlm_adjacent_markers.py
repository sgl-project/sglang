"""InternlmDetector (interns1) with `<|action_start|><|plugin|>` written back to back.

The Intern-S1 / Intern-S1-mini chat template writes the two start markers with
no space, and the tokenizer decodes ids 152966, 152969 the same way. Other
detokenizers put a space between them, so both forms must parse.
"""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="get_weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
    )
]

CALL_JSON = '{"name": "get_weather", "parameters": {"city": "Paris"}}'


def _token_chunks(start_marker):
    """Per-token deltas of one call, as the Intern-S1-mini tokenizer streams it."""
    return (
        ["\n", "Let", " me", " check", "."]
        + start_marker
        + ["\n", '{"', "name", '":', ' "', "get", "_weather", '",', ' "']
        + ["parameters", '":', ' {"', "city", '":', ' "', "Paris", '"}}\n']
        + ["<|action_end|>"]
    )


def _stream(chunks):
    detector = InternlmDetector()
    content, names, arguments = "", [], ""
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk, TOOLS)
        content += result.normal_text
        for call in result.calls:
            if call.name:
                names.append(call.name)
            arguments += call.parameters
    return content, names, arguments


class TestInternlmAdjacentMarkers(CustomTestCase):
    def test_non_stream_parses_adjacent_markers(self):
        """The real model output has no space between the start markers; the
        call was missed and its raw markup returned as content."""
        text = f"Let me check.<|action_start|><|plugin|>\n{CALL_JSON}\n<|action_end|>"
        detector = InternlmDetector()
        self.assertTrue(detector.has_tool_call(text))
        result = detector.detect_and_parse(text, TOOLS)
        self.assertEqual(result.normal_text, "Let me check.")
        self.assertEqual(
            [(c.name, json.loads(c.parameters)) for c in result.calls],
            [("get_weather", {"city": "Paris"})],
        )

    def test_stream_parses_adjacent_markers(self):
        """Streamed per token, the adjacent markers must start a tool call
        instead of leaking into content."""
        content, names, arguments = _stream(
            _token_chunks(["<|action_start|>", "<|plugin|>"])
        )
        self.assertEqual(content.strip(), "Let me check.")
        self.assertEqual(names, ["get_weather"])
        self.assertEqual(json.loads(arguments), {"city": "Paris"})

    def test_structure_info_uses_template_marker(self):
        """Constrained decoding must trigger on the marker as the chat template
        writes it (no space), or the structural tag never fires."""
        info = InternlmDetector().structure_info()("get_weather")
        self.assertEqual(info.trigger, "<|action_start|><|plugin|>")
        self.assertTrue(info.begin.startswith(info.trigger))

    def test_spaced_markers_still_parse(self):
        """Detokenizers that put a space between the special tokens keep working,
        in non-streaming and streaming, including a chunk that ends in the space."""
        text = f"Let me check.<|action_start|> <|plugin|>\n{CALL_JSON}<|action_end|>"
        result = InternlmDetector().detect_and_parse(text, TOOLS)
        self.assertEqual(result.normal_text, "Let me check.")
        self.assertEqual([c.name for c in result.calls], ["get_weather"])

        content, names, arguments = _stream(
            _token_chunks(["<|action_start|>", " ", "<|plugin|>"])
        )
        self.assertEqual(content.strip(), "Let me check.")
        self.assertEqual(names, ["get_weather"])
        self.assertEqual(json.loads(arguments), {"city": "Paris"})

    def test_other_action_is_not_a_tool_call(self):
        """An action that is not `<|plugin|>` (e.g. `<|interpreter|>`) is not a
        tool call and must be streamed as content, not held back."""
        text = "Run it.<|action_start|><|interpreter|>\nprint(1)"
        detector = InternlmDetector()
        self.assertFalse(detector.has_tool_call(text))
        content, names, _ = _stream(["Run it.", "<|action_start|>", "<|interpreter|>"])
        self.assertEqual(content, "Run it.<|action_start|><|interpreter|>")
        self.assertEqual(names, [])

    def test_plain_text_without_markers_is_unchanged(self):
        """Text with no start marker is returned as is, in both modes."""
        text = "The weather in Paris is sunny."
        result = InternlmDetector().detect_and_parse(text, TOOLS)
        self.assertEqual((result.normal_text, result.calls), (text, []))
        content, names, _ = _stream(["The weather", " in Paris", " is sunny."])
        self.assertEqual((content, names), (text, []))


if __name__ == "__main__":
    unittest.main()
