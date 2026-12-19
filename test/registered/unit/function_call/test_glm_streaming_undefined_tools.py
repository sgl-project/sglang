"""GLM-4.5/4.6/4.7 streaming drops calls to undefined tools, as non-streaming does."""

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import json
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.environ import envs
from sglang.srt.function_call.glm4_moe_detector import Glm4MoeDetector
from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector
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

GLM45_CALL = (
    "<tool_call>{name}\n<arg_key>city</arg_key>\n"
    "<arg_value>{city}</arg_value>\n</tool_call>"
)
GLM47_CALL = (
    "<tool_call>{name}<arg_key>city</arg_key><arg_value>{city}</arg_value></tool_call>"
)


def _chunks(text):
    """Split into marker tokens and single characters, as token streaming does."""
    out, i = [], 0
    while i < len(text):
        if text[i] == "<" and ">" in text[i:]:
            j = text.index(">", i) + 1
            out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return out


def _stream(detector, chunks):
    calls, normal = {}, ""
    for chunk in chunks:
        for result in detector.parse_streaming_segments(chunk, TOOLS):
            normal += result.normal_text
            for item in result.calls:
                call = calls.setdefault(item.tool_index, {"name": None, "args": ""})
                call["name"] = item.name or call["name"]
                call["args"] += item.parameters or ""
    return normal, [
        (calls[i]["name"], json.loads(calls[i]["args"])) for i in sorted(calls)
    ]


def _whole(detector, text):
    result = detector.detect_and_parse(text, TOOLS)
    return [(c.name, json.loads(c.parameters)) for c in result.calls]


class TestGlmStreamingUndefinedTools(CustomTestCase):
    CASES = [
        ("glm45", Glm4MoeDetector, GLM45_CALL),
        ("glm47", Glm47MoeDetector, GLM47_CALL),
    ]

    def test_undefined_tool_is_dropped_like_non_streaming(self):
        """A call to a tool the request does not define must not reach a
        streaming client while non-streaming drops it; the defined call after it
        keeps tool_index 0."""
        for label, detector_cls, template in self.CASES:
            text = template.format(name="delete_all_files", city="Paris")
            text += template.format(name="get_weather", city="Tokyo")
            expected = [("get_weather", {"city": "Tokyo"})]
            self.assertEqual(_whole(detector_cls(), text), expected, label)
            for chunks in (_chunks(text), [text]):
                with self.subTest(parser=label, chunks=len(chunks)):
                    normal, calls = _stream(detector_cls(), chunks)
                    self.assertEqual(calls, expected)
                    self.assertEqual(normal, "")

    def test_forward_unknown_tools_still_streams_the_call(self):
        """SGLANG_FORWARD_UNKNOWN_TOOLS keeps forwarding undefined tools."""
        for label, detector_cls, template in self.CASES:
            text = template.format(name="delete_all_files", city="Paris")
            with (
                self.subTest(parser=label),
                patch.object(
                    envs.SGLANG_FORWARD_UNKNOWN_TOOLS, "get", return_value=True
                ),
            ):
                _, calls = _stream(detector_cls(), _chunks(text))
                self.assertEqual(calls, [("delete_all_files", {"city": "Paris"})])

    def test_dropped_call_leaves_nothing_for_the_final_flush(self):
        """Streaming `<tool_call>`, the undefined name and `</tool_call>` as
        separate chunks must not leave a tool slot behind, or the server's final
        flush sends `{}` arguments for a call whose name was never sent."""
        request = ChatCompletionRequest(
            model="test", messages=[{"role": "user", "content": "hi"}], tools=TOOLS
        )
        for label, detector_cls, _ in self.CASES:
            with self.subTest(parser=label):
                detector = detector_cls()
                normal, calls = _stream(
                    detector, ["<tool_call>", "delete_all_files", "</tool_call>"]
                )
                self.assertEqual((normal, calls), ("", []))
                flush = OpenAIServingChat._check_for_unstreamed_tool_args(
                    None,
                    detector,
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=request,
                    index=0,
                    created=0,
                )
                self.assertIsNone(flush)


if __name__ == "__main__":
    unittest.main()
