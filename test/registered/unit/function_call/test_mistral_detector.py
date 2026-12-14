"""Unit tests for MistralDetector — no server, no model loading."""

import json

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.mistral_detector import MistralDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class _Vocab:
    def __init__(self, tokens):
        self._vocab = {token: i for i, token in enumerate(tokens)}
        self.get_vocab_calls = 0

    def get_vocab(self):
        self.get_vocab_calls += 1
        return self._vocab


class TestMistralDetector(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Search the web",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
        ]
        self.detector = MistralDetector()

    # ==================== has_tool_call Tests ====================

    def test_has_tool_call_json_array_format(self):
        text = (
            '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Beijing"}}]'
        )
        self.assertTrue(self.detector.has_tool_call(text))

    def test_has_tool_call_compact_format(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Beijing"}'
        self.assertTrue(self.detector.has_tool_call(text))

    def test_has_tool_call_false(self):
        text = "The weather in Beijing is sunny today."
        self.assertFalse(self.detector.has_tool_call(text))

    # ==================== JSON Array Format Tests ====================

    def test_json_array_single_tool_call(self):
        text = (
            '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Beijing"}}]'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["city"], "Beijing")
        self.assertEqual(result.normal_text, "")

    def test_json_array_multiple_tool_calls(self):
        text = '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Beijing"}}, {"name": "search", "arguments": {"query": "restaurants"}}]'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    def test_json_array_with_leading_text(self):
        text = 'I will check. [TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, "I will check.")

    # ==================== Compact Format Tests ====================

    def test_compact_format_multiple_tool_calls(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Beijing"}[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(
            [json.loads(call.parameters)["city"] for call in result.calls],
            ["Beijing", "Tokyo"],
        )
        self.assertEqual(result.normal_text, "")

    def test_compact_format_with_leading_text(self):
        text = 'Let me help. [TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, "Let me help.")

    # ==================== No Tool Call Tests ====================

    def test_no_tool_call(self):
        text = "The weather is nice today."
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "The weather is nice today.")

    # ==================== Edge Cases ====================

    def test_tool_call_with_nested_json(self):
        text = '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Beijing", "options": {"detailed": true}}}]'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["options"]["detailed"], True)

    def test_json_array_with_invalid_json(self):
        text = "[TOOL_CALLS] [not valid json]"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "")

    # ==================== Internal Methods Tests ====================

    def test_extract_json_array(self):
        text = (
            '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Beijing"}}]'
        )
        result = self.detector._extract_json_array(text)
        self.assertIsNotNone(result)
        parsed = json.loads(result)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "get_weather")

    def test_extract_json_array_nested_brackets(self):
        text = (
            '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"tags": ["a", "b"]}}]'
        )
        result = self.detector._extract_json_array(text)
        self.assertIsNotNone(result)
        parsed = json.loads(result)
        self.assertEqual(parsed[0]["arguments"]["tags"], ["a", "b"])

    def test_extract_json_array_no_marker(self):
        text = "no tool calls here"
        result = self.detector._extract_json_array(text)
        self.assertIsNone(result)

    # ==================== structure_info Tests ====================

    def test_structure_info(self):
        for detector, compact in (
            (self.detector, False),
            (MistralDetector(_Vocab({"[TOOL_CALLS]"})), False),
            (MistralDetector(_Vocab({"[TOOL_CALLS]", "[ARGS]"})), True),
        ):
            info = detector.structure_info()("get_weather")
            self.assertEqual(info.trigger, "[TOOL_CALLS]")
            if compact:
                self.assertEqual(info.begin, "[TOOL_CALLS]get_weather[ARGS]")
                self.assertEqual(info.end, "")
            else:
                self.assertIn("get_weather", info.begin)
                self.assertEqual(info.end, "}]")

    def test_vocab_read_once_per_tokenizer(self):
        """Parsers are built per request; read the full vocab once per tokenizer."""
        compact, legacy = _Vocab({"[ARGS]"}), _Vocab({"[TOOL_CALLS]"})
        for _ in range(2):
            self.assertTrue(MistralDetector(compact)._compact_format)
            self.assertFalse(MistralDetector(legacy)._compact_format)
        self.assertEqual((compact.get_vocab_calls, legacy.get_vocab_calls), (1, 1))

    # ==================== Streaming Tests ====================

    def test_streaming_compact_format(self):
        detector = MistralDetector()
        chunks = [
            "[TOOL_",
            "CALLS]get_weather",
            '[ARGS]{"city": "Beijing"}',
        ]
        all_calls = []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)

        func_calls = [c for c in all_calls if c.name]
        self.assertEqual(len(func_calls), 1)
        self.assertEqual(func_calls[0].name, "get_weather")

        full_params = "".join(c.parameters for c in all_calls if c.parameters)
        params = json.loads(full_params)
        self.assertEqual(params["city"], "Beijing")

    def test_streaming_normal_text_before_tool(self):
        detector = MistralDetector()
        result = detector.parse_streaming_increment("Let me check. ", self.tools)
        self.assertEqual(result.normal_text, "Let me check. ")
        self.assertEqual(len(result.calls), 0)

    def test_streaming_text_then_tool_call(self):
        detector = MistralDetector()
        chunks = [
            "Sure! ",
            "[TOOL_CALLS]get_weather",
            '[ARGS]{"city": "Tokyo"}',
        ]
        all_calls = []
        all_normal_text = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            all_normal_text += result.normal_text

        self.assertEqual(all_normal_text, "Sure! ")
        func_calls = [c for c in all_calls if c.name]
        self.assertEqual(len(func_calls), 1)
        self.assertEqual(func_calls[0].name, "get_weather")
        full_params = "".join(c.parameters for c in all_calls if c.parameters)
        params = json.loads(full_params)
        self.assertEqual(params["city"], "Tokyo")

    def test_streaming_content_keeps_closing_brackets(self):
        """Content streamed while tools are declared keeps every closing
        bracket, including one that starts a chunk."""
        detector = MistralDetector()
        chunks = ["See [1", "] and a[0]", " = b[1]."]
        normal_text = "".join(
            detector.parse_streaming_increment(chunk, self.tools).normal_text
            for chunk in chunks
        )
        self.assertEqual(normal_text, "See [1] and a[0] = b[1].")

    def test_streaming_json_array_consumes_only_its_closing_bracket(self):
        """The bracket that closes a JSON-array call is not content; brackets
        in the text after the call are."""
        detector = MistralDetector()
        chunks = [
            "[TOOL_CALLS] [",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Beijing"}}',
            "]",
            " Done [1].",
        ]
        all_calls = []
        normal_text = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            normal_text += result.normal_text

        self.assertEqual(normal_text, " Done [1].")
        self.assertEqual([c.name for c in all_calls if c.name], ["get_weather"])
        params = json.loads("".join(c.parameters for c in all_calls))
        self.assertEqual(params, {"city": "Beijing"})

    def test_streaming_json_array_emits_every_parallel_call(self):
        """Streaming returns every call of a [TOOL_CALLS] array, as
        detect_and_parse does, whatever whitespace surrounds the comma between
        calls and even when a later call's arguments quote the marker.
        test_streaming_chunk_boundaries covers ", " with plain arguments."""
        for separator, query in (
            (",", "x"),
            (",\n  ", "x"),
            (" , ", "x"),
            (", ", "[TOOL_CALLS] x"),
        ):
            text = (
                'Let me help.[TOOL_CALLS] [{"name": "get_weather", '
                '"arguments": {"city": "NYC"}}' + separator + '{"name": "search", '
                '"arguments": ' + json.dumps({"query": query}) + "}] Done."
            )
            for size in (1, 7, len(text)):
                with self.subTest(separator=separator, query=query, chunk=size):
                    parser = FunctionCallParser(self.tools, "mistral")
                    names, params, normal_text = {}, {}, ""
                    steps = [
                        parser.parse_stream_chunk(text[i : i + size])
                        for i in range(0, len(text), size)
                    ]
                    for chunk_text, calls in steps + [parser.parse_stream_end()]:
                        normal_text += chunk_text
                        for call in calls:
                            if call.name:
                                names[call.tool_index] = call.name
                            params[call.tool_index] = (
                                params.get(call.tool_index, "") + call.parameters
                            )

                    self.assertEqual(normal_text, "Let me help. Done.")
                    self.assertEqual(
                        [names[i] for i in sorted(names)], ["get_weather", "search"]
                    )
                    self.assertEqual(
                        [json.loads(params[i]) for i in sorted(params)],
                        [{"city": "NYC"}, {"query": query}],
                    )


if __name__ == "__main__":
    import unittest

    unittest.main()
