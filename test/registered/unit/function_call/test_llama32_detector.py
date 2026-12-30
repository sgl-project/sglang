"""Unit tests for Llama32Detector — no server, no model loading."""

import json

from sglang.srt.function_call.llama32_detector import Llama32Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool, weather_and_search_tools
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestLlama32Detector(CustomTestCase):
    def setUp(self):
        self.tools = weather_and_search_tools()
        self.detector = Llama32Detector()

    # ==================== has_tool_call Tests ====================

    def test_has_tool_call_with_python_tag(self):
        text = '<|python_tag|>{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        self.assertTrue(self.detector.has_tool_call(text))

    def test_has_tool_call_with_json_start(self):
        text = '{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        self.assertTrue(self.detector.has_tool_call(text))

    def test_has_tool_call_false(self):
        text = "The weather in Beijing is sunny today."
        self.assertFalse(self.detector.has_tool_call(text))

    # ==================== detect_and_parse Tests ====================

    def test_single_tool_call_with_python_tag(self):
        text = '<|python_tag|>{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["city"], "Beijing")

    def test_single_tool_call_without_python_tag(self):
        text = '{"name": "get_weather", "arguments": {"city": "Beijing"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")

    def test_normal_text_before_python_tag(self):
        text = 'Let me check. <|python_tag|>{"name": "get_weather", "arguments": {"city": "Tokyo"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, "Let me check. ")

    def test_no_tool_call(self):
        text = "The weather is nice today."
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "The weather is nice today.")

    def test_multiple_json_objects(self):
        text = '<|python_tag|>{"name": "get_weather", "arguments": {"city": "Beijing"}};{"name": "search", "arguments": {"query": "restaurants"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[1].name, "search")

    def test_trailing_text_without_separator_preserves_first_character(self):
        """Keep trailing text even when it starts with JSON or shows a tool example."""
        self.tools.append(function_tool(name="get_time"))
        json_call = '{"name":"search","arguments":{"query":"x"}}'
        tagged_call = "<|python_tag|>" + json_call
        python_call = "{'name': 'search', 'arguments': {'query': 'x'}}"
        example = 'Example: {"name":"search","arguments":{"query":"y"}}'
        for call, suffix in (
            (tagged_call, "Done"),
            (tagged_call, "1 result found"),
            (tagged_call, '{"count":1}'),
            (tagged_call, "{'count': 1}"),
            (json_call, "Done"),
            (json_call, "# Example\n{'name':'search','arguments':{'query':'y'}}"),
            (json_call, example),
            (tagged_call, "{status} " + example),
            (json_call, '\n{"available":true,"name":"get_time"}'),
            (json_call, '\n{"name":"get_time","arguments":null}'),
            (json_call, '\n{"name":"unknown"}'),
            (json_call, '\n\n{"available":true,"name":"search"}'),
            (json_call, '\n\n{"available":true,"name":"search","arguments":null}'),
            (
                json_call,
                '\n\n{"available":true,"name":"search","parameters":["query"]}',
            ),
            (json_call, "{'available': True, 'name': 'search'}"),
            (json_call, "{'available': True, 'name': 'search', 'arguments': None}"),
            (json_call, '{"available":true,"name":""};{"name":"search"}'),
            (python_call, "1 result found"),
        ):
            with self.subTest(call=call, suffix=suffix):
                result = self.detector.detect_and_parse(call + suffix, self.tools)
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].name, "search")
                self.assertEqual(json.loads(result.calls[0].parameters), {"query": "x"})
                self.assertEqual(result.normal_text, suffix.strip())

    def test_recover_after_invalid_tool_name(self):
        """An invalid name must not hide a call after a separator or whitespace."""
        invalid = '{"name":"","arguments":{}}'
        call = '{"name":"search","arguments":{"query":"x"}}'
        for text, expected in (
            (invalid + ";" + call, ["search"]),
            ('{"name":["search"]}; \n' + call, ["search"]),
            (invalid + "<|python_tag|>" + call, ["search"]),
            ('{"name":""};<|python_tag|>' + call, ["search"]),
            (invalid + ';{"name":null};' + call, ["search"]),
            (invalid + "\n" + call, ["search"]),
            (
                '{"name":"get_weather"};{"name":null,"arguments":{}};' + call,
                ["get_weather", "search"],
            ),
            (
                '{"name":"get_weather"};{"name":"","arguments":{}}\t'
                "{'name': 'search', 'parameters': {'query': 'x'}}",
                ["get_weather", "search"],
            ),
        ):
            with self.subTest(text=text):
                result = self.detector.detect_and_parse(
                    "<|python_tag|>" + text, self.tools
                )
                self.assertEqual([c.name for c in result.calls], expected)
                self.assertEqual(
                    json.loads(result.calls[-1].parameters), {"query": "x"}
                )
                self.assertEqual(result.normal_text, "")

    def test_invalid_name_before_trailing_text(self):
        """Keep the invalid object and suffix if no call immediately follows."""
        invalid = '{"name":"","arguments":{}}\n'
        example = 'Example: {"name":"search","arguments":{"query":"x"}}'
        for text in (
            invalid + '{"available":true,"name":"search"}',
            invalid + example,
            invalid + "{status} " + example,
            '{"name":["search"]}; ' + example,
            '{"name":["search"]}; {status} ' + example,
            '<|python_tag|>{"name":null}<|python_tag|> ' + example,
        ):
            with self.subTest(text=text):
                result = self.detector.detect_and_parse(text, self.tools)
                self.assertEqual(result.calls, [])
                self.assertEqual(
                    result.normal_text, text.removeprefix("<|python_tag|>")
                )

    def test_name_only_follow_up(self):
        """Only parameterless tools accept name-only calls without a separator."""
        first = '{"name":"search","arguments":{"query":"x"}}\n'
        second = '{"name":"get_time"}'
        for parameters in (
            None,
            {},
            {"type": "object"},
            {"type": "object", "title": "GetTime", "description": "No inputs"},
            {"type": "object", "properties": {}},
            {"type": "object", "additionalProperties": False},
            {"type": "object", "maxProperties": 0},
            {"type": "object", "maxProperties": 0.0},
        ):
            with self.subTest(parameters=parameters):
                tool = function_tool(name="get_time", parameters=parameters)
                result = self.detector.detect_and_parse(
                    first + second, self.tools + [tool]
                )
                self.assertEqual([c.name for c in result.calls], ["search", "get_time"])
                self.assertEqual(json.loads(result.calls[1].parameters), {})
                self.assertEqual(result.normal_text, "")

        zone = {"zone": {"type": "string"}}
        empty = {"type": "object", "properties": {}}
        for parameters in (
            {"type": "object", "properties": zone},
            {"type": "object", "maxProperties": 1},
            {"type": "object", "maxProperties": False},
            {"type": "object", "maxProperties": "0"},
            {"type": "object", "maxProperties": None},
            {"type": "object", "maxProperties": 0, "required": ["zone"]},
            {**empty, "allOf": [{"properties": zone, "required": ["zone"]}]},
            {**empty, "minProperties": 1},
            {**empty, "additionalProperties": {"type": "string"}},
            {**empty, "$ref": "#/$defs/TimeOptions"},
        ):
            with self.subTest(parameters=parameters):
                tool = function_tool(name="get_time", parameters=parameters)
                result = self.detector.detect_and_parse(
                    first + second, self.tools + [tool]
                )
                self.assertEqual([c.name for c in result.calls], ["search"])
                self.assertEqual(result.normal_text, second)

    def test_parameterless_tool_calls(self):
        """Empty argument objects and explicitly separated calls are valid."""
        first = '{"name":"get_weather"}'
        for second in (
            '{"name":"search","arguments":{}}',
            "\n{'name': 'search', 'parameters': {}}",
            ';{"name":"search"}',
            '<|python_tag|>{"name":"search"}',
        ):
            with self.subTest(second=second):
                result = self.detector.detect_and_parse(
                    "<|python_tag|>" + first + second, self.tools
                )
                self.assertEqual(
                    [call.name for call in result.calls], ["get_weather", "search"]
                )
                self.assertEqual(result.normal_text, "")

    def test_space_before_trailing_json_with_nested_call(self):
        """A nested example in whitespace-separated JSON must stay normal text."""
        call = '{"name":"search","arguments":{"query":"x"}}'
        suffix = '{"ok":true,"example":{"name":"search","arguments":{"query":"y"}}}'
        result = self.detector.detect_and_parse(call + " " + suffix, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "search")
        self.assertEqual(json.loads(result.calls[0].parameters), {"query": "x"})
        self.assertEqual(result.normal_text, suffix)

    def test_newline_before_pretty_printed_call(self):
        """A newline must not hide a second JSON call with a Boolean argument."""
        first = '{"name":"get_weather","arguments":{"city":"Tokyo"}}'
        args = {"query": "x", "exact": True}
        second = json.dumps({"name": "search", "arguments": args}, indent=2)
        result = self.detector.detect_and_parse(first + "\n" + second, self.tools)
        self.assertEqual(
            [call.name for call in result.calls], ["get_weather", "search"]
        )
        self.assertEqual(json.loads(result.calls[1].parameters), args)
        self.assertEqual(result.normal_text, "")

    def test_tool_call_with_multiple_arguments(self):
        text = '<|python_tag|>{"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}}'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["city"], "London")
        self.assertEqual(args["unit"], "celsius")

    # ==================== Python dict conversion Tests ====================

    def test_convert_python_dict_to_json(self):
        python_dict = "{'name': 'get_weather', 'arguments': {'city': 'Beijing'}}"
        result = self.detector._convert_python_dict_to_json(python_dict)
        parsed = json.loads(result)
        self.assertEqual(parsed["name"], "get_weather")

    def test_convert_invalid_string_returns_original(self):
        invalid = "not a dict at all"
        result = self.detector._convert_python_dict_to_json(invalid)
        self.assertEqual(result, invalid)

    # ==================== structure_info Tests ====================

    def test_structure_info(self):
        info_func = self.detector.structure_info()
        info = info_func("get_weather")
        self.assertIn("get_weather", info.begin)
        self.assertIn("<|python_tag|>", info.begin)
        self.assertEqual(info.trigger, "<|python_tag|>")

    # ==================== Streaming Tests ====================

    def test_streaming_single_tool_call(self):
        detector = Llama32Detector()
        chunks = [
            "<|python_",
            'tag|>{"name": "get_weather",',
            ' "arguments": {"city": "Beijing"',
            "}}",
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

    def test_streaming_python_dict_call_keeps_its_arguments(self):
        """A Python-dict call with True/False/None or a single-quoted list must
        stream the same arguments as non-streaming parses, however it is chunked."""
        text = (
            "<|python_tag|>{'name': 'search', 'arguments': {'query': 'it\\'s \"x\" \\x41',"
            " 'safe': True, 'cached': False, 'region': None, 'tags': ['news', 'tech'],"
            " 'limit': -1.5e3, 'by_rank': {1: 'top', None: 'rest'}}}"
        )
        expected = json.loads(
            self.detector.detect_and_parse(text, self.tools).calls[0].parameters
        )
        self.assertEqual(expected["tags"], ["news", "tech"])
        self.assertIsNone(expected["region"])
        for size in (1, 7, len(text)):
            with self.subTest(chunk_size=size):
                detector = Llama32Detector()
                calls = []
                for start in range(0, len(text), size):
                    chunk = text[start : start + size]
                    calls += detector.parse_streaming_increment(chunk, self.tools).calls
                # The name and the arguments of a call that arrives whole go out
                # in two steps.
                calls += detector.parse_streaming_increment("", self.tools).calls
                self.assertEqual([c.name for c in calls if c.name], ["search"])
                params = "".join(c.parameters for c in calls if c.parameters)
                self.assertEqual(json.loads(params), expected)

    def test_streaming_python_dict_calls_after_the_separator(self):
        """The second Python-dict call follows the separator untagged; it must
        stream as non-streaming parses it."""
        first = self.tools[0].function.name
        text = (
            f"<|python_tag|>{{'name': '{first}', 'arguments': {{'city': 'Paris'}}}};"
            f"{{'name': '{first}', 'arguments': {{'city': 'Rome'}}}}"
        )
        expected = [
            (c.name, json.loads(c.parameters))
            for c in self.detector.detect_and_parse(text, self.tools).calls
        ]
        self.assertEqual(len(expected), 2)
        for size in (1, 5, len(text)):
            with self.subTest(chunk_size=size):
                detector = Llama32Detector()
                calls = []
                for start in range(0, len(text), size):
                    chunk = text[start : start + size]
                    calls += detector.parse_streaming_increment(chunk, self.tools).calls
                # Each step sends out at most one call's name or arguments.
                for _ in range(4):
                    calls += detector.parse_streaming_increment("", self.tools).calls
                streamed = {}
                for call in calls:
                    entry = streamed.setdefault(call.tool_index, ["", ""])
                    entry[0] += call.name or ""
                    entry[1] += call.parameters or ""
                got = [(n, json.loads(p)) for n, p in streamed.values()]
                self.assertEqual(got, expected)

    def test_streaming_keeps_python_spellings_in_normal_text(self):
        for text in (
            "Here's what I found. ",
            "The set is {True, 'a'}. ",
            "; {'x': True}",
        ):
            with self.subTest(text=text):
                detector = Llama32Detector()
                result = detector.parse_streaming_increment(text, self.tools)
                self.assertEqual(result.normal_text, text)

    def test_streaming_normal_text_before_tool(self):
        detector = Llama32Detector()
        result = detector.parse_streaming_increment(
            "Let me check the weather. ", self.tools
        )
        self.assertEqual(result.normal_text, "Let me check the weather. ")
        self.assertEqual(len(result.calls), 0)

    def test_streaming_text_then_tool_call(self):
        detector = Llama32Detector()
        chunks = [
            "I'll look that up. ",
            '<|python_tag|>{"name": "get_weather",',
            ' "arguments": {"city": "Tokyo", "unit": "celsius"',
            "}}",
        ]
        all_calls = []
        all_normal_text = ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            all_normal_text += result.normal_text

        self.assertEqual(all_normal_text, "I'll look that up. ")
        func_calls = [c for c in all_calls if c.name]
        self.assertEqual(len(func_calls), 1)
        self.assertEqual(func_calls[0].name, "get_weather")
        full_params = "".join(c.parameters for c in all_calls if c.parameters)
        params = json.loads(full_params)
        self.assertEqual(params["city"], "Tokyo")
        self.assertEqual(params["unit"], "celsius")


if __name__ == "__main__":
    import unittest

    unittest.main()
