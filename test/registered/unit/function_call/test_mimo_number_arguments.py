import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMiMoNumberArguments(unittest.TestCase):
    def test_number_literals(self):
        tool = Tool(
            type="function",
            function=Function(
                name="lookup",
                parameters={"type": "object", "properties": {"id": {"type": "number"}}},
            ),
        )
        for literal, expected in (
            ("9007199254740993", 9007199254740993),
            (" -9223372036854775807 ", -9223372036854775807),
            ("1.25", 1.25),
            ("2e3", 2000),
        ):
            for streaming in (False, True):
                with self.subTest(literal=literal, streaming=streaming):
                    parser = FunctionCallParser([tool], "mimo")
                    prefix = "<tool_call><function=lookup><parameter=id>"
                    suffix = "</parameter></function></tool_call>"
                    if streaming:
                        self.assertEqual(
                            parser.parse_stream_chunk(prefix + literal[:2])[1], []
                        )
                        _, calls = parser.parse_stream_chunk(literal[2:] + suffix)
                    else:
                        _, calls = parser.parse_non_stream(prefix + literal + suffix)
                    self.assertEqual(len(calls), 1)
                    value = json.loads(calls[0].parameters)["id"]
                    self.assertIs(type(value), type(expected))
                    self.assertEqual(value, expected)


if __name__ == "__main__":
    unittest.main()
