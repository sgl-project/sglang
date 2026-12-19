"""Apertus 2509 tool calls whose <|tools_suffix|> stop token was trimmed.

swiss-ai/Apertus-*-Instruct-2509 list <|tools_suffix|> in generation_config
eos_token_id, so a served tool call ends at the closing ``]`` of its array.
"""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ARGS = {"path": "a.txt", "content": "hi"}
BLOCK = '<|tools_prefix|>[{"write_file": {"path": "a.txt", "content": "hi"}}]'
# Detokenized Apertus-8B-Instruct-2509 output, token by token.
TOKEN_CHUNKS = [
    "Sure",
    ".",
    "<|tools_prefix|>",
    "[",
    '{"',
    "write",
    "_file",
    '":',
    ' {"',
    "path",
    '":',
    ' "',
    "a",
    ".txt",
    '",',
    ' "',
    "content",
    '":',
    ' "',
    "hi",
    '"}}',
    "]",
]


class TestApertus2509StopTokenSuffix(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="write_file",
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                ),
            )
        ]

    def _parser(self):
        return FunctionCallParser(self.tools, "apertus2509")

    def _stream(self, chunks):
        parser = self._parser()
        normal, calls = "", []
        for i, chunk in enumerate(chunks):
            for text, segment_calls in parser.parse_stream_segments(
                chunk, finished=i == len(chunks) - 1
            ):
                normal += text
                calls.extend(segment_calls)
        return normal, calls

    def _assert_one_call(self, calls):
        self.assertEqual([c.name for c in calls if c.name], ["write_file"])
        self.assertEqual(json.loads("".join(c.parameters for c in calls)), ARGS)

    def test_non_stream_call_ended_by_stop_token(self):
        normal, calls = self._parser().parse_non_stream("Sure." + BLOCK)
        self.assertEqual(normal, "Sure.")
        self._assert_one_call(calls)

    def test_stream_call_ended_by_stop_token(self):
        normal, calls = self._stream(TOKEN_CHUNKS)
        self.assertEqual(normal, "Sure.")
        self._assert_one_call(calls)

    def test_call_with_suffix_is_parsed_once(self):
        text = "Sure." + BLOCK + "<|tools_suffix|>"
        normal, calls = self._parser().parse_non_stream(text)
        self.assertEqual(normal, "Sure.")
        self._assert_one_call(calls)
        normal, calls = self._stream(list(text))
        self.assertEqual(normal, "Sure.")
        self._assert_one_call(calls)

    def test_truncated_array_is_not_a_call(self):
        text = "Sure." + BLOCK[: -len('"}}]')]
        normal, calls = self._parser().parse_non_stream(text)
        self.assertEqual((normal, calls), (text, []))
        _, calls = self._stream(list(text))
        self.assertEqual(calls, [])

    def test_array_followed_by_text_is_not_a_call(self):
        text = "Sure." + BLOCK + " done"
        normal, calls = self._parser().parse_non_stream(text)
        self.assertEqual((normal, calls), (text, []))
        _, calls = self._stream(list(text))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
