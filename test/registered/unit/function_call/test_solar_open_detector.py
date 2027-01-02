import json
import unittest

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import (
    ReasoningParser,
    SolarOpenReasoningDetector,
)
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

    def test_tool_call_after_closed_answer_preserves_text_and_arguments(self):
        arguments = {"city": "literal <|end|>"}
        wire_calls = "<|tool_calls|>" + _call("a1b2c3d4e5", arguments) + "<|calls|>"
        _, calls = FunctionCallParser([TOOL], "solar_open").parse_non_stream(wire_calls)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].parameters), arguments)
        for assistant_header in ("", "<|begin|>assistant"):
            text = (
                "<|think|>Plan.<|end|><|begin|>assistant<|content|>Checking.<|end|>"
                + assistant_header
                + wire_calls
            )
            reason, normal = ReasoningParser(
                "solar_open", force_reasoning=False
            ).parse_non_stream(text)
            self.assertEqual((reason, normal), ("Plan.", "Checking." + wire_calls))
            expected = ("Plan.", "Checking.", calls)
            for index in range(len(text) + 1):
                with self.subTest(assistant_header=assistant_header, index=index):
                    self.assertEqual(
                        self._parse([text[:index], text[index:]]), expected
                    )
            self.assertEqual(self._parse(list(text)), expected)

    def test_tool_opener_implicitly_ends_framed_answer(self):
        """An answer without a terminator must not strip markers from arguments."""
        for literal in ("<|end|>", "<|flush|>"):
            arguments = {"city": f"literal {literal} tail"}
            call = _call("a1b2c3d4e5", arguments)
            for wire_calls in ("<|tool_calls|>" + call + "<|calls|>", call):
                text = (
                    "<|think|>Plan.<|end|><|begin|>assistant<|content|>Checking."
                    + wire_calls
                )
                reasoning, normal = ReasoningParser("solar_open").parse_non_stream(text)
                self.assertEqual(
                    (reasoning, normal), ("Plan.", "Checking." + wire_calls)
                )
                normal, calls = FunctionCallParser(
                    [TOOL], "solar_open"
                ).parse_non_stream(normal)
                self.assertEqual(normal, "Checking.")
                self.assertEqual([json.loads(c.parameters) for c in calls], [arguments])
                expected = ("Plan.", "Checking.", calls)
                for index in range(len(text) + 1):
                    with self.subTest(wire_calls=wire_calls, index=index):
                        self.assertEqual(
                            self._parse([text[:index], text[index:]]), expected
                        )
                self.assertEqual(self._parse(list(text)), expected)

    def test_answer_or_tool_header_implicitly_ends_reasoning(self):
        # The public Solar parser recognizes the next content or tool-call
        # header as a boundary even when the model omits <|end|>.
        call = _call("a1b2c3d4e5", {"city": "Seoul"})
        wire_calls = "<|tool_calls|>" + call + "<|calls|>"
        _, expected_calls = FunctionCallParser([TOOL], "solar_open").parse_non_stream(
            wire_calls
        )
        for assistant in ("", "<|begin|>assistant"):
            for tail, expected in (
                ("<|content|>Answer.<|end|>", ("Plan.", "Answer.", [])),
                (wire_calls, ("Plan.", "", expected_calls)),
            ):
                text = "<|think|>Plan." + assistant + tail
                reasoning, normal = ReasoningParser("solar_open").parse_non_stream(text)
                normal, calls = FunctionCallParser(
                    [TOOL], "solar_open"
                ).parse_non_stream(normal)
                self.assertEqual((reasoning, normal, calls), expected)
                for index in range(len(text) + 1):
                    with self.subTest(index=index, assistant=assistant, tail=tail):
                        self.assertEqual(
                            self._parse([text[:index], text[index:]]), expected
                        )
                self.assertEqual(self._parse(list(text)), expected)

    def test_bare_calls_without_group_opener(self):
        wire = (
            _call("a1b2c3d4e5", {"city": "Seoul"})
            + _call("f6g7h8i9j0", {"city": "literal <|end|>"})
            + "<|calls|>"
        )
        reasoning, normal = ReasoningParser(
            "solar_open", force_reasoning=True
        ).parse_non_stream(wire)
        self.assertEqual((reasoning, normal), ("", wire))
        normal, calls = FunctionCallParser([TOOL], "solar_open").parse_non_stream(wire)
        self.assertEqual(normal, "")
        self.assertEqual(
            [call.tool_call_id for call in calls], ["a1b2c3d4e5", "f6g7h8i9j0"]
        )
        self.assertEqual(json.loads(calls[-1].parameters), {"city": "literal <|end|>"})
        for index in range(len(wire) + 1):
            with self.subTest(index=index):
                self.assertEqual(
                    self._parse([wire[:index], wire[index:]], force_reasoning=True),
                    ("", "", calls),
                )
        self.assertEqual(self._parse(list(wire), force_reasoning=True), ("", "", calls))

    def test_unframed_json_answer_does_not_start_reasoning(self):
        # A high-effort request may enter the JSON constraint without first
        # emitting <|think|>. Neither the arguments nor marker-like strings
        # inside them belong to reasoning.
        raw = '[{"name":"get_weather","parameters":{"city":"literal <|end|>"}}]'
        self.assertEqual(
            ReasoningParser("solar_open", force_reasoning=True).parse_non_stream(raw),
            ("", raw),
        )
        self.assertEqual(self._parse(list(raw), force_reasoning=True), ("", raw, []))
        detector = SolarOpenReasoningDetector(
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<|think|>already ",
        )
        ret = detector.parse_streaming_increment("thinking<|end|><|content|>answer")
        self.assertEqual((ret.reasoning_text, ret.normal_text), ("thinking", "answer"))

    def test_bare_call_preserves_trailing_text(self):
        call = _call("a1b2c3d4e5", {"city": "Seoul"})
        for close in ("", "\n<|calls|>"):
            suffix = "\n  Ordinary text after the tool call."
            wire = call + close + suffix
            parser = FunctionCallParser([TOOL], "solar_open")
            text, calls = parser.parse_non_stream(wire)
            self.assertIsNone(parser.detector.parse_error)
            self.assertEqual(text, suffix)
            self.assertEqual([call.tool_call_id for call in calls], ["a1b2c3d4e5"])
            for index in range(len(wire) + 1):
                with self.subTest(close=close, index=index):
                    self.assertEqual(
                        self._parse([wire[:index], wire[index:]]), ("", suffix, calls)
                    )
            self.assertEqual(self._parse(list(wire)), ("", suffix, calls))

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
        parser = FunctionCallParser([TOOL], "solar_open")
        parser.parse_stream_chunk("<|tool_call:begin|>a1b2c3d4e5")
        self.assertEqual(parser.parse_stream_end(), ("", []))
        self.assertEqual(parser.detector.parse_error.error_type, "incomplete_tool_call")

    def test_finish_ignores_call_end_inside_json_strings(self):
        close = "<|tool_call:end|>"
        call = _call("a1b2c3d4e5", {"city": f'escaped "quote" {close} tail'})
        truncated = call[: call.index(close) + len(close)]
        malformed = call.removesuffix("}" + close) + ",}" + close
        no_args = "<|tool_call:begin|>f6g7h8i9j0<|tool_call:name|>get_weather"
        for wire, error_type in (
            (truncated, "incomplete_tool_call"),
            (malformed, "malformed_tool_call"),
            (no_args + close + truncated, "malformed_tool_call"),
        ):
            with self.subTest(error_type=error_type):
                parser = FunctionCallParser([TOOL], "solar_open")
                self.assertEqual(parser.parse_non_stream(wire), ("", []))
                self.assertEqual(parser.detector.parse_error.error_type, error_type)
                parser = FunctionCallParser([TOOL], "solar_open")
                for chunk in wire:
                    self.assertEqual(parser.parse_stream_chunk(chunk), ("", []))
                self.assertEqual(parser.parse_stream_end(), ("", []))
                self.assertEqual(parser.detector.parse_error.error_type, error_type)


if __name__ == "__main__":
    unittest.main()
