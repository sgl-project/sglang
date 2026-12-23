import json
import unittest

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOOL = function_tool(
    name="get_weather",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def _call(call_id, arguments, name="get_weather"):
    return (
        f"<|tool_call:begin|>{call_id}<|tool_call:name|>{name}<|tool_call:args|>"
        f"{json.dumps(arguments, ensure_ascii=False)}<|tool_call:end|>"
    )


class TestSolarOpenParsers(CustomTestCase):
    def _parse(self, chunks, *, stream_reasoning=True, force_reasoning=False):
        reasoning_parser = ReasoningParser(
            "solar_open",
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
        )
        tool_parser = FunctionCallParser([TOOL], "solar_open")
        reasoning, text = "", ""
        calls = []
        for chunk in chunks:
            r, normal = reasoning_parser.parse_stream_chunk(chunk)
            reasoning += r
            t, c = tool_parser.parse_stream_chunk(normal)
            text += t
            calls.extend(c)
        r, normal = reasoning_parser.parse_stream_end()
        reasoning += r
        t, c = tool_parser.parse_stream_chunk(normal)
        text += t
        calls.extend(c)
        t, c = tool_parser.parse_stream_end()
        text += t
        calls.extend(c)
        return reasoning, text, calls

    def test_two_calls_same_function_with_model_ids_and_marker_in_json(self):
        arguments = [{"city": "서울"}, {"city": "literal <|tool_call:end|>"}]
        ids = ["a1b2c3d4e5", "f6g7h8i9j0"]
        wire_calls = (
            "<|tool_calls|>"
            + "".join(_call(call_id, args) for call_id, args in zip(ids, arguments))
            + "<|calls|>"
        )
        text = "<|think|>Check two cities.<|end|><|begin|>assistant" + wire_calls
        r, normal = ReasoningParser(
            "solar_open", force_reasoning=False
        ).parse_non_stream(text)
        self.assertEqual(r, "Check two cities.")
        self.assertEqual(normal, wire_calls)
        normal, calls = FunctionCallParser([TOOL], "solar_open").parse_non_stream(
            normal
        )
        self.assertEqual(normal, "")
        self.assertEqual([call.tool_call_id for call in calls], ids)
        self.assertEqual([json.loads(call.parameters) for call in calls], arguments)
        self.assertEqual([call.tool_index for call in calls], [0, 1])
        # Every possible two-way split, including splits within reserved tags and
        # JSON arguments, must produce the same text, call indices and IDs.
        for index in range(len(text) + 1):
            with self.subTest(index=index):
                actual = self._parse([text[:index], text[index:]])
                self.assertEqual(actual, (r, "", calls))
        self.assertEqual(self._parse(list(text)), (r, "", calls))
        self.assertEqual(
            self._parse(list(text), stream_reasoning=False), (r, "", calls)
        )
        # <|calls|> can be trimmed by the stop-token path.
        self.assertEqual(self._parse([text.removesuffix("<|calls|>")]), (r, "", calls))

    def test_reasoning_and_answer_framing(self):
        text = (
            "<|think|>Plan.<|end|><|begin|>assistant<|content|>Answer.<|end|><|flush|>"
        )
        for index in range(len(text) + 1):
            with self.subTest(index=index):
                self.assertEqual(
                    self._parse([text[:index], text[index:]]), ("Plan.", "Answer.", [])
                )
        # Low effort prefills the empty think block in the prompt.
        self.assertEqual(
            self._parse(
                list("<|content|>Answer.<|end|><|flush|>"), force_reasoning=True
            ),
            ("", "Answer.", []),
        )
        self.assertEqual(
            self._parse(list("<|think|>unfinished")), ("unfinished", "", [])
        )

    def test_malformed_and_undefined_calls(self):
        parser = FunctionCallParser([TOOL], "solar_open")
        normal, calls = parser.parse_non_stream(
            "<|tool_calls|>" + _call("invalid", {}) + "<|calls|>"
        )
        self.assertEqual((normal, calls), ("", []))
        self.assertEqual(parser.detector.parse_error.error_type, "malformed_tool_call")
        parser = FunctionCallParser([TOOL], "solar_open")
        normal, calls = parser.parse_non_stream(
            "<|tool_calls|>" + _call("a1b2c3d4e5", {}, name="unknown") + "<|calls|>"
        )
        self.assertEqual((normal, calls), ("", []))
        parser = FunctionCallParser([TOOL], "solar_open")
        parser.parse_stream_chunk("<|tool_calls|><|tool_call:begin|>a1b2c3d4e5")
        self.assertEqual(parser.parse_stream_end(), ("", []))
        self.assertEqual(parser.detector.parse_error.error_type, "incomplete_tool_call")


if __name__ == "__main__":
    unittest.main()
