"""Unit tests for HunyuanDetector - no server, no model loading."""

import json
import unittest

import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.protocol import (
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_tools():
    return [
        function_tool(
            name="get_current_date",
            description="Get the current date",
            parameters={},
        ),
        function_tool(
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
        function_tool(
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
        function_tool(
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

    def test_closing_tag_inside_open_arg_value_is_value_text(self):
        """Ending the call at the first closing tool_call tag, even inside an
        open arg_value, drops the argument; the tag must stay value text."""
        embedded = self.detector.tool_call_end_token
        text = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key>"
            f"<arg_value>docs about {embedded} tags</arg_value>"
            "</tool_call></tool_calls>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"city": "Beijing", "date": f"docs about {embedded} tags"},
        )

    def test_omitted_arg_value_close_falls_back_to_call_close(self):
        """When the model omits the value-closing tag, _find_call_end must
        still end the call at the first call-closing tag; returning -1 for
        the never-closed value drops the whole call."""
        d = self.detector
        text = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}tomorrow"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "Beijing"})

    def test_quoted_whole_call_inside_closed_value_kept(self):
        """A start tag inside a value that does close later is literal content:
        the omitted-value-close fallback must not end the call at the literal
        closing tag that precedes it."""
        d = self.detector
        quoted = f"Use {d.tool_call_start_token}ls{d.tool_call_end_token} here."
        text = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}{quoted}{d.arg_value_end_token}"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"city": "Beijing", "date": quoted},
        )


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
                    function_tool(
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

    def test_streaming_closing_tag_inside_open_arg_value_is_value_text(self):
        """Char-by-char streaming must keep a closing tool_call tag inside an
        open arg_value as value text instead of completing the call early."""
        detector = self._new_detector()
        embedded = detector.tool_call_end_token
        full = (
            "<tool_calls><tool_call>get_weather<tool_sep>"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key>"
            f"<arg_value>docs about {embedded} tags</arg_value>"
            + embedded
            + "</tool_calls>"
        )
        all_calls = []
        for ch in full:
            all_calls.extend(detector.parse_streaming_increment(ch, self.tools).calls)

        collected = _collect_streamed_tool_calls(all_calls)
        self.assertEqual(
            json.loads(collected[0]["parameters"]),
            {"city": "Beijing", "date": f"docs about {embedded} tags"},
        )

    def test_streaming_omitted_arg_value_close_completes_at_finish(self):
        """With the value-closing tag omitted, finish() must complete the
        call with the value up to the call-closing tag and closed JSON;
        treating the open value as never-ending leaks the closing tags into
        the streamed string and leaves the JSON unterminated."""
        detector = self._new_detector()
        d = detector
        full = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}tomorrow"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        all_calls = []
        for ch in full:
            all_calls.extend(detector.parse_streaming_increment(ch, self.tools).calls)
        all_calls.extend(detector.finish(self.tools).calls)

        collected = _collect_streamed_tool_calls(all_calls)
        self.assertEqual(
            json.loads(collected[0]["parameters"]),
            {"city": "Beijing", "date": "tomorrow"},
        )

    def test_streaming_omitted_arg_value_close_with_second_call(self):
        """A new call-start tag after an unclosed value must end the first
        call at its own closing tag; waiting for the value-closing tag
        merges the second call into the first call's value."""
        detector = self._new_detector()
        d = detector
        first = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}tomorrow"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        second = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Tokyo{d.arg_value_end_token}"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        all_calls = []
        for ch in first + second:
            all_calls.extend(detector.parse_streaming_increment(ch, self.tools).calls)
        all_calls.extend(detector.finish(self.tools).calls)

        collected = _collect_streamed_tool_calls(all_calls)
        self.assertEqual(len(collected), 2)
        self.assertEqual(
            json.loads(collected[0]["parameters"]),
            {"city": "Beijing", "date": "tomorrow"},
        )
        self.assertEqual(json.loads(collected[1]["parameters"]), {"city": "Tokyo"})

    def test_streaming_quoted_whole_call_inside_closed_value_kept(self):
        """The quoted-whole-call value must survive every chunking with the
        JSON closed; cutting at the literal closing tag truncated the value
        and left the streamed JSON unterminated."""
        d = self._new_detector()
        quoted = f"Use {d.tool_call_start_token}ls{d.tool_call_end_token} here."
        full = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}{quoted}{d.arg_value_end_token}"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        for chunks in ([full], list(full)):
            with self.subTest(chunks=len(chunks)):
                detector = self._new_detector()
                all_calls = []
                for chunk in chunks:
                    all_calls.extend(
                        detector.parse_streaming_increment(chunk, self.tools).calls
                    )
                all_calls.extend(detector.finish(self.tools).calls)
                collected = _collect_streamed_tool_calls(all_calls)
                self.assertEqual(len(collected), 1)
                self.assertEqual(
                    json.loads(collected[0]["parameters"]),
                    {"city": "Beijing", "date": quoted},
                )

    def test_streaming_omitted_close_after_literal_start_tag_keeps_json_prefix(self):
        """When the fallback resolves the call end while the open value holds
        a literal start tag, the committed value must not shrink below the
        already-streamed prefix, or the JSON string never closes."""
        d = self._new_detector()
        partial = f"Use {d.tool_call_start_token}ls"
        first = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Beijing{d.arg_value_end_token}"
            f"{d.arg_key_start_token}date{d.arg_key_end_token}"
            f"{d.arg_value_start_token}{partial}"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        second = (
            f"{d.bot_token}{d.tool_call_start_token}get_weather{d.tool_sep_token}"
            f"{d.arg_key_start_token}city{d.arg_key_end_token}"
            f"{d.arg_value_start_token}Tokyo{d.arg_value_end_token}"
            f"{d.tool_call_end_token}{d.eot_token}"
        )
        for chunks in ([first + second], list(first + second)):
            with self.subTest(chunks=len(chunks)):
                detector = self._new_detector()
                all_calls = []
                for chunk in chunks:
                    all_calls.extend(
                        detector.parse_streaming_increment(chunk, self.tools).calls
                    )
                all_calls.extend(detector.finish(self.tools).calls)
                collected = _collect_streamed_tool_calls(all_calls)
                self.assertEqual(len(collected), 2)
                self.assertEqual(
                    json.loads(collected[0]["parameters"]),
                    {"city": "Beijing", "date": partial},
                )
                self.assertEqual(
                    json.loads(collected[1]["parameters"]), {"city": "Tokyo"}
                )


_S = ":opensource"


def _hy4_call(name, args=()):
    pairs = "".join(
        f"<arg_key{_S}>{k}</arg_key{_S}><arg_value{_S}>{v}</arg_value{_S}>"
        for k, v in args
    )
    return f"<tool_call{_S}>{name}{pairs}</tool_call{_S}>"


def _hy4_calls(*calls):
    return f"<tool_calls{_S}>" + "".join(calls) + f"</tool_calls{_S}>"


class TestHunyuanToolContracts(CustomTestCase):
    def setUp(self):
        self.tools = _make_tools()
        self.weather = _hy4_call("get_weather", [("city", "Paris")])
        self.date = _hy4_call("get_current_date")

    def _grammar(self, tool_choice, **kwargs):
        parser = FunctionCallParser(self.tools, "hunyuan", tokenizer=_Hy4Tokenizer())
        kind, tag = parser.get_structure_constraint(tool_choice, **kwargs)
        self.assertEqual(kind, "structural_tag")
        return xgr.Grammar.from_structural_tag(tag)

    def _assert_accepts(self, grammar, accepted, rejected):
        for text in accepted:
            self.assertTrue(_is_grammar_accept_string(grammar, text), text)
        for text in rejected:
            self.assertFalse(_is_grammar_accept_string(grammar, text), text)

    def test_named_choice_forces_one_call_of_that_tool(self):
        choice = ToolChoice(function=ToolChoiceFuncName(name="get_weather"))
        self._assert_accepts(
            self._grammar(choice),
            accepted=[_hy4_calls(self.weather)],
            rejected=[
                _hy4_calls(self.date),
                _hy4_calls(self.weather, self.weather),
                "Paris is sunny.",
            ],
        )

    def test_forced_argument_cannot_inject_another_call(self):
        grammar = self._grammar("required", parallel_tool_calls=False)
        for value in (
            f"x</tool_call{_S}>{self.date}",
            f"a<think{_S}>b",
            f"a</think{_S}>b",
        ):
            call = _hy4_call("get_weather", [("city", value)])
            self.assertFalse(_is_grammar_accept_string(grammar, _hy4_calls(call)))

    def test_auto_single_call_in_both_strict_modes(self):
        for strict in (False, True):
            self.tools[0].function.strict = strict
            self._assert_accepts(
                self._grammar("auto", parallel_tool_calls=False),
                accepted=["Sunny.", self.weather, _hy4_calls(self.weather)],
                rejected=[
                    self.weather + self.date,
                    self.weather + _hy4_calls(self.date),
                    _hy4_calls(self.weather, self.date),
                ],
            )

    def test_strict_argument_grammar_for_bare_and_wrapped_calls(self):
        date, _, search = self.tools[:3]
        date.function.parameters = {"type": "object", "additionalProperties": False}
        date.function.strict = search.function.strict = True
        valid = _hy4_call("search", [("query", "q"), ("count", "2")])
        invalid = [
            _hy4_call("search"),
            _hy4_call("search", [("query", "q"), ("count", "oops")]),
            _hy4_call("get_current_date", [("extra", "x")]),
        ]
        self._assert_accepts(self._grammar("auto"), [valid + self.date], invalid)
        self._assert_accepts(
            self._grammar("required"),
            [_hy4_calls(valid, self.date)],
            [_hy4_calls(call) for call in invalid],
        )
        search.function.parameters["properties"]["query"] = {
            "type": ["string", "array"]
        }
        with self.assertRaisesRegex(ValueError, "Unsupported strict Hunyuan schema"):
            self._grammar("auto")

    def test_bare_tool_call_non_streaming(self):
        call = "<tool_call>get_current_date<tool_sep></tool_call>"
        text = f"Checking. {call}Done."
        detector = HunyuanDetector()
        self.assertTrue(detector.has_tool_call(text))
        result = detector.detect_and_parse(text, self.tools)
        self.assertEqual(result.normal_text, "Checking. Done.")
        self.assertEqual(result.calls[0].name, "get_current_date")
        self.assertEqual(json.loads(result.calls[0].parameters), {})

        wrapped = f"<tool_calls>{call}</tool_calls>"
        prefix = "The closing tag is </tool_calls>. Checking now."
        result = detector.detect_and_parse(f"{prefix} {wrapped}", self.tools)
        self.assertEqual(result.normal_text, prefix)
        result = detector.detect_and_parse(
            f"{wrapped}Between. <tool_call>u", self.tools
        )
        self.assertEqual(result.normal_text, "Between. ")

    def test_duplicate_args_keep_streamed_json_prefix_stable(self):
        detector = HunyuanDetector()
        chunks = [
            "<tool_calls><tool_call>search<tool_sep>"
            "<arg_key>query</arg_key><arg_value>first</arg_value>"
            "<arg_key>query</arg_key><arg_value>sec",
            "ond</arg_value></tool_call></tool_calls>",
        ]
        emissions = []
        for chunk in chunks:
            detector.parse_streaming_increment(chunk, self.tools)
            if detector.streamed_args_for_tool:
                emissions.append(detector.streamed_args_for_tool[0])
        final_json = emissions[-1]
        self.assertEqual(final_json.count('"query"'), 2)
        self.assertEqual(json.loads(final_json), {"query": "second"})
        for emission in emissions:
            self.assertTrue(final_json.startswith(emission), emission)

    def test_unknown_bare_call_does_not_consume_a_stream_index(self):
        unknown = "<tool_call>nonexistent_func<tool_sep>"
        known = "<tool_call>get_current_date<tool_sep></tool_call>"
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            detector = HunyuanDetector()
            self.assertFalse(
                detector.parse_streaming_increment(unknown, self.tools).calls
            )
            result = detector.parse_streaming_increment(
                "</tool_call>Between." + known, self.tools
            )
            self.assertEqual(result.normal_text, "Between.")
            self.assertEqual(
                [(c.tool_index, c.name) for c in result.calls if c.name],
                [(0, "get_current_date")],
            )
            detector.parse_streaming_increment(unknown, self.tools)
            self.assertEqual(detector.finish(self.tools).normal_text, "")

    def test_text_between_bare_and_wrapped_calls(self):
        for suffix in ("", _S):
            call = (
                _hy4_call("get_current_date")
                if suffix
                else "<tool_call>get_current_date<tool_sep></tool_call>"
            )
            wrapped = f"<tool_calls{suffix}>{call}</tool_calls{suffix}>"
            for first, second, expected in (
                (call + "Done.", wrapped, "Done."),
                (call + f"</tool_calls{suffix}>Done.", wrapped, "Done."),
                (wrapped, call + "Done.", "Done."),
                (call + "Between.", call + "Done.", "Between.Done."),
            ):
                text = first + second
                tokenizer = _Hy4Tokenizer() if suffix else None
                result = HunyuanDetector(tokenizer).detect_and_parse(text, self.tools)
                self.assertEqual(result.normal_text, expected)
                self.assertEqual(len(result.calls), 2)
                for chunks in ([text], [first, second], list(text)):
                    with self.subTest(text=text, chunks=len(chunks)):
                        detector = HunyuanDetector(tokenizer)
                        results = [
                            detector.parse_streaming_increment(chunk, self.tools)
                            for chunk in chunks
                        ]
                        results.append(detector.finish(self.tools))
                        self.assertEqual(
                            "".join(r.normal_text for r in results), expected
                        )
                        calls = _collect_streamed_tool_calls(
                            [c for r in results for c in r.calls]
                        )
                        self.assertEqual(len(calls), 2)

    def test_nested_union_ref_and_nullable_string_streaming(self):
        nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
        count = {"oneOf": [{"$ref": "#/$defs/Count"}]}
        schema = {
            "type": "object",
            "$defs": {"Count": {"type": "integer"}, "NullableText": nullable},
            "properties": {
                "query": {"$ref": "#/$defs/NullableText"},
                "count": {"anyOf": [count, {"type": "null"}]},
            },
        }
        tools = [function_tool(name="search", parameters=schema)]
        text = (
            "<tool_calls><tool_call>search<tool_sep>"
            "<arg_key>query</arg_key><arg_value>null</arg_value>"
            "<arg_key>count</arg_key><arg_value>7</arg_value>"
            "</tool_call></tool_calls>"
        )
        expected = {"query": None, "count": 7}
        result = HunyuanDetector().detect_and_parse(text, tools)
        self.assertEqual(json.loads(result.calls[0].parameters), expected)

        detector = HunyuanDetector()
        calls = []
        for char in text:
            calls.extend(detector.parse_streaming_increment(char, tools).calls)
        collected = _collect_streamed_tool_calls(calls)
        self.assertEqual(json.loads(collected[0]["parameters"]), expected)


if __name__ == "__main__":
    unittest.main()
