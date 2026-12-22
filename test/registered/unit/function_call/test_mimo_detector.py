import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMiMoDetector(unittest.TestCase):
    def test_literal_ampersands(self):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="save",
                    parameters={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                    },
                ),
            )
        ]
        for text in ("?user=7&region=us&section=2&copy=1", "A &amp; B &#65; &lt;3"):
            with self.subTest(text=text):
                chunks = [
                    "<tool_call><function=save><parameter=text>",
                    text[: text.index("&") + 1],
                    text[text.index("&") + 1 :],
                    "</parameter></function></tool_call>",
                ]
                _, calls = FunctionCallParser(tools, "mimo").parse_non_stream(
                    "".join(chunks)
                )
                self.assertEqual(json.loads(calls[0].parameters), {"text": text})

                parser = FunctionCallParser(tools, "mimo")
                streamed = [
                    call
                    for chunk in chunks
                    for call in parser.parse_stream_chunk(chunk)[1]
                ]
                args = "".join(call.parameters for call in streamed)
                self.assertEqual(json.loads(args), {"text": text})
