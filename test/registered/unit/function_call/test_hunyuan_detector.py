"""Unit tests for HunyuanDetector - no server, no model loading."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.srt.function_call.utils import resolve_schema_properties
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_tools():
    return [
        Tool(
            type="function",
            function=Function(
                name="get_current_date",
                description="Get the current date",
                parameters={},
            ),
        ),
        Tool(
            type="function",
            function=Function(
                name="get_weather",
                description="Get weather information",
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "date": {"type": "string", "description": "Date"},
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
                        "count": {
                            "type": "integer",
                            "description": "Number of results",
                        },
                    },
                    "required": ["query"],
                },
            ),
        ),
        Tool(
            type="function",
            function=Function(
                name="calculate",
                description="Calculate expression",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string"},
                        "precision": {"type": "number"},
                        "verbose": {"type": "boolean"},
                    },
                },
            ),
        ),
    ]


class _Hy4Tokenizer:
    def get_vocab(self):
        return {
            "<tool_calls:opensource>": 1,
            "<tool_call:opensource>": 2,
            "<arg_key:opensource>": 3,
            "<arg_value:opensource>": 4,
            "<think:opensource>": 5,
        }


class TestHunyuanDetectorDetectAndParse(CustomTestCase):
    def setUp(self):
        self.tools = _make_tools()
        self.detector = HunyuanDetector()

    def test_hy4_format_without_tool_separator(self):
        detector = HunyuanDetector(_Hy4Tokenizer())
        text = (
            "<tool_calls:opensource>"
            "<tool_call:opensource>get_weather"
            "<arg_key:opensource>city</arg_key:opensource>"
            "<arg_value:opensource>Beijing</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )

        result = detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "Beijing"})

    def test_single_string_arg(self):
        text = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args, {"city": "Beijing"})

    def test_multiple_tool_calls(self):
        text = (
            "<tool_calls>\n"
            "<tool_call>get_weather<tool_sep>\n"
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n"
            "</tool_call>\n"
            "<tool_call>get_weather<tool_sep>\n"
            "<arg_key>city</arg_key>\n<arg_value>Hangzhou</arg_value>\n"
            "</tool_call>\n"
            "</tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(json.loads(result.calls[0].parameters)["city"], "Beijing")
        self.assertEqual(json.loads(result.calls[1].parameters)["city"], "Hangzhou")

    def test_unknown_tool_skipped(self):
        text = (
            "<tool_calls><tool_call>nonexistent_func<tool_sep>"
            "<arg_key>x</arg_key><arg_value>1</arg_value>"
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)


class TestHunyuanDetectorArgDeserialization(CustomTestCase):
    """Test type-aware argument deserialization."""

    def setUp(self):
        self.tools = _make_tools()
        self.detector = HunyuanDetector()

    def test_integer_arg(self):
        text = (
            "<tool_calls><tool_call>search<tool_sep>"
            "<arg_key>query</arg_key><arg_value>restaurants</arg_value>"
            "<arg_key>count</arg_key><arg_value>5</arg_value>"
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["query"], "restaurants")
        self.assertEqual(args["count"], 5)
        self.assertIsInstance(args["count"], int)

    def test_top_level_composed_schema_args(self):
        cases = (
            ("anyOf", {"type": "integer"}, "7", 7),
            ("oneOf", {"type": "boolean"}, "true", True),
            ("allOf", {"type": "array", "items": {"type": "integer"}}, "[1,2]", [1, 2]),
        )
        for keyword, arg_schema, raw_value, expected in cases:
            with self.subTest(keyword=keyword):
                function_name = f"composed_{keyword}"
                tools = [
                    Tool(
                        type="function",
                        function=Function(
                            name=function_name,
                            description="Composed schema",
                            parameters={
                                keyword: [
                                    {
                                        "type": "object",
                                        "properties": {"value": arg_schema},
                                    }
                                ]
                            },
                        ),
                    )
                ]
                text = (
                    f"<tool_calls><tool_call>{function_name}<tool_sep>"
                    f"<arg_key>value</arg_key><arg_value>{raw_value}</arg_value>"
                    "</tool_call></tool_calls>"
                )

                result = self.detector.detect_and_parse(text, tools)
                args = json.loads(result.calls[0].parameters)

                self.assertEqual(args, {"value": expected})

    def test_string_arg_not_deserialized(self):
        """String-typed args should stay as strings even if they look like JSON."""
        text = (
            "<tool_calls><tool_call>search<tool_sep>"
            '<arg_key>query</arg_key><arg_value>{"key": "value"}</arg_value>'
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["query"], '{"key": "value"}')
        self.assertIsInstance(args["query"], str)

    def test_non_json_value_stays_string(self):
        """Non-JSON-parseable values for non-string types should fall back to string."""
        text = (
            "<tool_calls><tool_call>search<tool_sep>"
            "<arg_key>query</arg_key><arg_value>hello world</arg_value>"
            "<arg_key>count</arg_key><arg_value>not a number</arg_value>"
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        args = json.loads(result.calls[0].parameters)
        self.assertEqual(args["count"], "not a number")


def _collect_streamed_tool_calls(all_calls):
    """Accumulate streaming ToolCallItems (name + arg-JSON fragments) by tool_index."""
    tools = {}
    for c in all_calls:
        idx = c.tool_index
        if idx not in tools:
            tools[idx] = {"name": c.name or "", "parameters": c.parameters or ""}
        else:
            if c.name:
                tools[idx]["name"] += c.name
            if c.parameters:
                tools[idx]["parameters"] += c.parameters
    return [tools[i] for i in sorted(tools.keys())]


class TestHunyuanOneOf(unittest.TestCase):
    def test_discriminator_in_either_position(self):
        self._check_discriminator({})

    def test_discriminator_narrows_root_union(self):
        for keyword in ("anyOf", "oneOf"):
            with self.subTest(keyword=keyword):
                self._check_discriminator(
                    {
                        "properties": {
                            "payload": {
                                keyword: [{"type": "object"}, {"type": "string"}]
                            }
                        }
                    }
                )

    def _check_discriminator(self, schema):
        branches = [
            {"properties": {"kind": {"const": kind}, "payload": {"type": typ}}}
            for kind, typ in [("acme", "object"), ("other", "string")]
        ]
        schema["oneOf"] = branches
        tools = [Tool(function=Function(name="acme", parameters=schema))]
        plain = json.dumps({"value": "hello"})
        escaped = json.dumps(plain)[1:-1]
        for kind, raw, expected in [
            ("other", plain, plain),
            ("other", escaped, escaped),
            ("acme", plain, {"value": "hello"}),
        ]:
            for reverse in (False, True):
                with self.subTest(kind=kind, raw=raw, reverse=reverse):
                    fields = [("kind", kind), ("payload", raw)]
                    body = "".join(
                        f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
                        for key, value in (reversed(fields) if reverse else fields)
                    )
                    text = f"<tool_calls><tool_call>acme<tool_sep>{body}</tool_call></tool_calls>"
                    expected_args = {"kind": kind, "payload": expected}
                    call = HunyuanDetector().detect_and_parse(text, tools).calls[0]
                    self.assertEqual(json.loads(call.parameters), expected_args)
                    detector = HunyuanDetector()
                    calls = _collect_streamed_tool_calls(
                        item
                        for char in text
                        for item in detector.parse_streaming_increment(
                            char, tools
                        ).calls
                    )
                    self.assertEqual(json.loads(calls[0]["parameters"]), expected_args)

    def test_nullable_and_branch_only_payload(self):
        other = {
            "properties": {"kind": {"const": "other"}, "payload": {"type": "string"}}
        }
        acme = {
            "properties": {
                "kind": {"const": "acme"},
                "payload": {"type": ["object", "null"]},
            }
        }
        plain = json.dumps({"value": "hello"})
        for kind, schema, expected in [
            ("other", {"oneOf": [other, acme]}, plain),
            (
                "acme",
                {
                    "properties": {"kind": {"type": "string"}},
                    "oneOf": [
                        {"properties": {"kind": {"const": "other"}}},
                        {
                            "properties": {
                                "kind": {"const": "acme"},
                                "payload": {"type": "object"},
                            }
                        },
                    ],
                },
                {"value": "hello"},
            ),
        ]:
            with self.subTest(kind=kind):
                tools = [Tool(function=Function(name="acme", parameters=schema))]
                text = (
                    "<tool_calls><tool_call>acme<tool_sep>"
                    f"<arg_key>payload</arg_key><arg_value>{plain}</arg_value>"
                    f"<arg_key>kind</arg_key><arg_value>{kind}</arg_value>"
                    "</tool_call></tool_calls>"
                )
                call = HunyuanDetector().detect_and_parse(text, tools).calls[0]
                args = json.loads(call.parameters)
                self.assertEqual(args, {"kind": kind, "payload": expected})
                detector = HunyuanDetector()
                calls = _collect_streamed_tool_calls(
                    item
                    for char in text
                    for item in detector.parse_streaming_increment(char, tools).calls
                )
                self.assertEqual(json.loads(calls[0]["parameters"]), args)

    def test_enum_and_ambiguous_branches(self):
        branches = [
            {"properties": {"kind": {"enum": [tag]}, "value": {"type": typ}}}
            for tag, typ in [("count", "integer"), ("text", "string")]
        ]
        for order in (branches, branches[::-1]):
            schema = {"oneOf": order, "properties": {"id": {"type": "integer"}}}
            props = resolve_schema_properties(schema, {"kind": "text", "value": "7"})
            self.assertEqual(props["value"], {"type": "string"})
            self.assertEqual(props["id"], {"type": "integer"})
            self.assertEqual(resolve_schema_properties(schema, {})["value"], {})

    def test_plain_string_streams_before_call_closes(self):
        prefix = "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Paris"
        result = HunyuanDetector().parse_streaming_increment(prefix, _make_tools())
        self.assertIn(
            "Paris", _collect_streamed_tool_calls(result.calls)[0]["parameters"]
        )


class TestHunyuanDetectorStreaming(CustomTestCase):
    def setUp(self):
        self.tools = _make_tools()

    def _new_detector(self):
        return HunyuanDetector()

    def test_hy4_format_without_tool_separator_char_by_char(self):
        detector = HunyuanDetector(_Hy4Tokenizer())
        text = (
            "<tool_calls:opensource>"
            "<tool_call:opensource>get_weather"
            "<arg_key:opensource>city</arg_key:opensource>"
            "<arg_value:opensource>Tokyo</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        all_calls = []
        for char in text:
            all_calls.extend(detector.parse_streaming_increment(char, self.tools).calls)

        collected = _collect_streamed_tool_calls(all_calls)
        self.assertEqual(collected[0]["name"], "get_weather")
        self.assertEqual(json.loads(collected[0]["parameters"]), {"city": "Tokyo"})

    def test_partial_bot_token_buffered(self):
        """Partial <tool_calls> at end of chunk should be buffered, not emitted."""
        detector = self._new_detector()
        r1 = detector.parse_streaming_increment("Hello <tool_", self.tools)
        # "Hello " should be emitted, "<tool_" buffered
        self.assertIn("Hello", r1.normal_text)
        self.assertNotIn("<tool_", r1.normal_text)

    def test_streaming_name_comes_before_args(self):
        """The name delta must arrive before any arg deltas (two-phase contract)."""
        detector = self._new_detector()
        text = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>Paris</arg_value>"
            "</tool_call></tool_calls>"
        )
        all_calls = []
        for ch in text:
            all_calls.extend(detector.parse_streaming_increment(ch, self.tools).calls)

        name_indices = [i for i, c in enumerate(all_calls) if c.name]
        param_indices = [i for i, c in enumerate(all_calls) if c.parameters]
        self.assertTrue(name_indices, "expected at least one name delta")
        self.assertTrue(param_indices, "expected at least one arg delta")
        self.assertLess(min(name_indices), min(param_indices))

    def test_streaming_typed_args_coerced(self):
        """Streaming must apply schema-aware type coercion (int/float/bool)."""
        detector = self._new_detector()
        chunks = [
            "<tool_calls>",
            "<tool_call>search<tool_sep>",
            "<arg_key>query</arg_key><arg_value>pizza</arg_value>",
            "<arg_key>count</arg_key><arg_value>7</arg_value>",
            "</tool_call></tool_calls>",
        ]
        all_calls = []
        for chunk in chunks:
            all_calls.extend(
                detector.parse_streaming_increment(chunk, self.tools).calls
            )
        collected = _collect_streamed_tool_calls(all_calls)
        args = json.loads(collected[0]["parameters"])
        self.assertEqual(args["query"], "pizza")
        self.assertEqual(args["count"], 7)
        self.assertIsInstance(args["count"], int)

    def test_streaming_string_arg_holds_back_partial_end_tag(self):
        """Char-by-char string streaming must not leak `</arg_value>` into the value."""
        detector = self._new_detector()
        full = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>San Francisco</arg_value>"
            "</tool_call></tool_calls>"
        )
        all_calls = []
        for ch in full:
            all_calls.extend(detector.parse_streaming_increment(ch, self.tools).calls)

        collected = _collect_streamed_tool_calls(all_calls)
        args = json.loads(collected[0]["parameters"])
        self.assertEqual(args["city"], "San Francisco")


if __name__ == "__main__":
    unittest.main()
