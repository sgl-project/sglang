"""Qwen4Detector: the calls and text a client receives, non-streaming and at
every way of chunking the same output."""

import gc
import json
import sys
import time

import pytest
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.protocol import (
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.function_call.core_types import ToolCallParseError
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _tool(name: str, properties: dict, **schema) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            parameters={"type": "object", "properties": properties, **schema},
        ),
    )


TOOLS = [
    _tool("test_fn", {"s": {"type": "string"}, "i": {"type": "integer"}}),
    _tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}}),
    _tool("ping", {}),
    _tool(
        "get_forecast",
        {"city": {"type": "string"}, "days": {"type": "integer"}},
        required=["city", "days"],
    ),
]


def _call(name: str, **params: str) -> str:
    """One call as Qwen4's chat encoder renders it."""
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _reject_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _arguments(parameters: str):
    """The arguments a strict JSON client decodes; NaN and Infinity are not JSON."""
    return json.loads(parameters, parse_constant=_reject_constant)


def _dropped(parser: FunctionCallParser):
    """Why the parser dropped a call block, as serving reads it."""
    error = parser.detector.parse_error
    return error.error_type if error is not None else None


def _non_stream(text: str, tools: list[Tool] = TOOLS):
    parser = FunctionCallParser(tools, "qwen4")
    normal_text, calls = parser.parse_non_stream(text)
    return (
        normal_text,
        [(call.name, _arguments(call.parameters)) for call in calls],
        _dropped(parser),
    )


def _stream(text: str, cuts: list[int], tools: list[Tool] = TOOLS):
    """Replay `text` cut at `cuts` the way serving consumes a stream: every chunk,
    then the stream-end flush; argument fragments concatenate per call index."""
    parser = FunctionCallParser(tools, "qwen4")
    pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
    normal_text, names, arguments = "", {}, {}
    steps = [parser.parse_stream_chunk(piece) for piece in pieces]
    for chunk_text, calls in [*steps, parser.parse_stream_end()]:
        normal_text += chunk_text
        for call in calls:
            names.setdefault(call.tool_index, call.name)
            arguments[call.tool_index] = (
                arguments.get(call.tool_index, "") + call.parameters
            )
    assert sorted(arguments) == list(range(len(arguments)))
    # What serving would still send as the last call's remaining arguments.
    detector = parser.detector
    if detector.prev_tool_call_arr:
        last = len(detector.prev_tool_call_arr) - 1
        expected = json.dumps(
            detector.prev_tool_call_arr[last]["arguments"], ensure_ascii=False
        )
        assert detector.streamed_args_for_tool[last] == expected
    return (
        normal_text,
        [(names[index], _arguments(arguments[index])) for index in sorted(arguments)],
        _dropped(parser),
    )


def _chunkings(text: str) -> list[list[int]]:
    """Whole, per character, fixed sizes 2/3/7, and every single cut."""
    return [
        [],
        *(list(range(size, len(text), size)) for size in (1, 2, 3, 7)),
        *([cut] for cut in range(1, len(text))),
    ]


_TRUNCATED_CALL = (
    "<tool_call>\n<function=test_fn>\n<parameter=s>\nhello\n</parameter>\n"
    "<parameter=i>\n12"
)

INCOMPLETE = "incomplete_tool_call"
MALFORMED = "malformed_tool_call"

# output: (content the client gets, calls the client gets, why a block was dropped)
OUTPUTS = {
    "function_tag_in_prose": (
        "Use the syntax <function=get_weather> to invoke tools.",
        "Use the syntax <function=get_weather> to invoke tools.",
        [],
        None,
    ),
    "function_close_in_prose": (
        "Close the block with </function> when done.",
        "Close the block with </function> when done.",
        [],
        None,
    ),
    "parameter_block_in_prose": (
        "Write <parameter=s>\nhello\n</parameter> inside.",
        "Write <parameter=s>\nhello\n</parameter> inside.",
        [],
        None,
    ),
    "tool_call_tag_in_prose": (
        "Use <tool_call> tags to call tools.",
        "Use <tool_call> tags to call tools.",
        [],
        None,
    ),
    "tool_call_tag_before_newline_in_prose": (
        "The tag is <tool_call>\nand then a function line.",
        "The tag is <tool_call>\nand then a function line.",
        [],
        None,
    ),
    "ends_with_angle_bracket": ("Check if x <", "Check if x <", [], None),
    "ends_with_partial_open_tag": (
        "Tag prefix is <tool",
        "Tag prefix is <tool",
        [],
        None,
    ),
    "ends_with_partial_close_tag": (
        "Closing tag starts with </",
        "Closing tag starts with </",
        [],
        None,
    ),
    "function_close_inside_value": (
        _call("write_file", path="a.py", content="xml = '</function>'\nprint(xml)"),
        "",
        [
            (
                "write_file",
                {"path": "a.py", "content": "xml = '</function>'\nprint(xml)"},
            )
        ],
        None,
    ),
    "parameter_block_inside_value": (
        _call(
            "write_file",
            path="a.py",
            content="msg = '<parameter=fake>\\nval\\n</parameter>'\nprint(msg)",
        ),
        "",
        [
            (
                "write_file",
                {
                    "path": "a.py",
                    "content": (
                        "msg = '<parameter=fake>\\nval\\n</parameter>'\nprint(msg)"
                    ),
                },
            )
        ],
        None,
    ),
    "parameter_lines_inside_value": (
        _call(
            "write_file",
            path="a.md",
            content="Write:\n<parameter=city>\n  <parameter=path>\nx </parameter>",
        ),
        "",
        [
            (
                "write_file",
                {
                    "path": "a.md",
                    "content": (
                        "Write:\n<parameter=city>\n  <parameter=path>\nx </parameter>"
                    ),
                },
            )
        ],
        None,
    ),
    "tool_call_close_inside_value": (
        _call("write_file", path="a.py", content="end = '</tool_call>'"),
        "",
        [("write_file", {"path": "a.py", "content": "end = '</tool_call>'"})],
        None,
    ),
    "crlf_line_endings": (
        _call("test_fn", s="hello", i="3").replace("\n", "\r\n"),
        "",
        [("test_fn", {"s": "hello", "i": 3})],
        None,
    ),
    "no_parameters": (_call("ping"), "", [("ping", {})], None),
    "empty_value": (_call("test_fn", s=""), "", [("test_fn", {"s": ""})], None),
    "required_parameter_not_written": (
        _call("get_forecast", city="Paris"),
        "",
        [("get_forecast", {"city": "Paris"})],
        None,
    ),
    "adjacent_calls": (
        "Checking.\n\n" + _call("test_fn", s="a") + _call("ping"),
        "Checking.\n\n",
        [("test_fn", {"s": "a"}), ("ping", {})],
        None,
    ),
    "newline_between_and_after_calls": (
        _call("test_fn", s="a") + "\n" + _call("test_fn", s="b") + "\n",
        "",
        [("test_fn", {"s": "a"}), ("test_fn", {"s": "b"})],
        None,
    ),
    "prose_between_and_after_calls": (
        "pre " + _call("test_fn", s="a") + " mid " + _call("ping") + " post",
        "pre  mid  post",
        [("test_fn", {"s": "a"}), ("ping", {})],
        None,
    ),
    # The output ends inside a call: nothing of it is content or a call.
    "ends_with_open_tag": ("text<tool_call>", "text", [], INCOMPLETE),
    "ends_inside_function_line_start": (
        "text <tool_call>\n<func",
        "text ",
        [],
        INCOMPLETE,
    ),
    "truncated_call": (_TRUNCATED_CALL, "", [], INCOMPLETE),
    "truncated_closing_line": (
        "Working on it. <tool_call>\n<function=test_fn>\n<parameter=s>\nok\n</param",
        "Working on it. ",
        [],
        INCOMPLETE,
    ),
    "truncated_call_after_complete_call": (
        _call("ping") + _TRUNCATED_CALL,
        "",
        [("ping", {})],
        INCOMPLETE,
    ),
    "function_line_without_closing_bracket": (
        "<tool_call>\n<function=test_fn\n</tool_call>",
        "",
        [],
        INCOMPLETE,
    ),
    # A closed call whose parameter lines can be read in only one way.
    "closing_line_missing_before_function_end": (
        "<tool_call>\n<function=test_fn>\n<parameter=s>\nok\n</function>\n</tool_call>",
        "",
        [("test_fn", {"s": "ok"})],
        None,
    ),
    "closing_line_missing_before_declared_parameter": (
        "<tool_call>\n<function=get_forecast>\n<parameter=city>\nBeijing\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        "",
        [("get_forecast", {"city": "Beijing", "days": 3})],
        None,
    ),
    "misspelled_closing_line": (
        "<tool_call>\n<function=get_forecast>\n<parameter=city>\n上海\n</parameter1>\n"
        "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
        "",
        [("get_forecast", {"city": "上海", "days": 2})],
        None,
    ),
    # A closed call that is not a list of parameters is dropped, not guessed.
    "blank_function_name": (
        "<tool_call>\n<function= >\n</function>\n</tool_call>",
        "",
        [],
        MALFORMED,
    ),
    "text_between_parameters": (
        "<tool_call>\n<function=test_fn>\n<parameter=s>\nok\n</parameter>\n"
        "junk\n</function>\n</tool_call>",
        "",
        [],
        MALFORMED,
    ),
    "unknown_closing_line": (
        "<tool_call>\n<function=test_fn>\n<parameter=s>\nok\n</param>\n"
        "</function>\n</tool_call>",
        "",
        [],
        MALFORMED,
    ),
    "parameter_opened_and_never_written": (
        "<tool_call>\n<function=test_fn>\n<parameter=s>\n</function>\n</tool_call>",
        "",
        [],
        MALFORMED,
    ),
    "parameter_on_one_line": (
        "<tool_call>\n<function=test_fn>\n<parameter=s>ok</parameter>\n"
        "</function>\n</tool_call>",
        "",
        [],
        MALFORMED,
    ),
    "malformed_call_between_calls": (
        "a " + _call("ping") + "<tool_call>\n<function=>\n</function>\n</tool_call>"
        " b " + _call("test_fn", s="x"),
        "a  b ",
        [("ping", {}), ("test_fn", {"s": "x"})],
        MALFORMED,
    ),
}


@pytest.mark.parametrize("case", OUTPUTS)
def test_output_parses_the_same_however_it_is_chunked(case):
    """Markup outside a call and a partial tag at the end of the stream are
    content; markers inside a parameter value stay in the value; a call the
    output ends inside, or whose body is not parameters, is neither content nor
    a call. No chunking changes any of it."""
    text, *expected = OUTPUTS[case]
    assert _non_stream(text) == tuple(expected)
    for cuts in _chunkings(text):
        assert _stream(text, cuts) == tuple(expected), cuts


def test_dropped_call_is_reported_to_serving():
    """Serving learns of a dropped block from the detector: the index an
    unfinished call would have had, and the error to raise at a natural stop."""
    parser = FunctionCallParser(TOOLS, "qwen4")
    parser.parse_non_stream(_call("ping") + _TRUNCATED_CALL)
    assert parser.detector.incomplete_tool_call_indices == {1}
    assert parser.detector.parse_error.error_type == INCOMPLETE

    parser = FunctionCallParser(TOOLS, "qwen4")
    parser.parse_stream_chunk(OUTPUTS["text_between_parameters"][0])
    parser.parse_stream_end()
    assert parser.detector.incomplete_tool_call_indices == set()
    assert parser.detector.parse_error.error_type == MALFORMED
    # Neither the payload nor the markup is in the message a client would see.
    assert "junk" not in str(parser.detector.parse_error)


@pytest.mark.parametrize(
    "finish_reason, raises",
    [
        ({"type": "stop", "matched": None}, True),
        ({"type": "stop", "matched": 248046}, True),
        ({"type": "stop", "matched": "</function>"}, False),
        ({"type": "length"}, False),
        ({"type": "abort"}, False),
        (None, False),
    ],
)
def test_dropped_call_is_an_error_only_when_the_model_stopped(finish_reason, raises):
    """A turn the model ended itself must not lose a call silently; a response
    cut by the token limit, an abort or a stop string may end inside one."""
    parser = FunctionCallParser(TOOLS, "qwen4")
    parser.parse_non_stream(_TRUNCATED_CALL)
    if raises:
        with pytest.raises(ToolCallParseError):
            parser.raise_for_unparsed_call(finish_reason)
    else:
        parser.raise_for_unparsed_call(finish_reason)

    parser = FunctionCallParser(TOOLS, "qwen4")
    parser.parse_non_stream(_call("ping"))
    parser.raise_for_unparsed_call({"type": "stop", "matched": None})


def test_repaired_calls_are_counted():
    parser = FunctionCallParser(TOOLS, "qwen4")
    parser.parse_non_stream(
        _call("ping")
        + OUTPUTS["misspelled_closing_line"][0]
        + OUTPUTS["closing_line_missing_before_function_end"][0]
    )
    assert parser.detector.repaired_tool_call_count == 2


_RUN_TOOL = _tool(
    "run",
    {"code": {"type": "string"}, "days": {"type": "integer"}},
    required=["code", "days"],
    additionalProperties=False,
)
_CODE_WITH_PARAMETER_LINE = 'print("start")\n<parameter=days>\nprint("end")'


@pytest.mark.parametrize(
    "text, arguments",
    [
        (
            _call("run", code=_CODE_WITH_PARAMETER_LINE, days="3"),
            {"code": _CODE_WITH_PARAMETER_LINE, "days": 3},
        ),
        (
            _call("run", code=_CODE_WITH_PARAMETER_LINE),
            {"code": _CODE_WITH_PARAMETER_LINE},
        ),
    ],
    ids=["with_the_parameter", "without_the_parameter"],
)
def test_closed_value_keeps_a_line_that_opens_a_declared_parameter(text, arguments):
    """A body in the checkpoint's format is read as the checkpoint reads it: a
    repair may not cut a closed value at a line that looks like the opening
    of another parameter, nor make that line an argument."""
    expected = ("", [("run", arguments)], None)
    assert _non_stream(text, [_RUN_TOOL]) == expected
    for size in (1, 2, 3, 7):
        cuts = list(range(size, len(text), size))
        assert _stream(text, cuts, [_RUN_TOOL]) == expected, size
    parser = FunctionCallParser([_RUN_TOOL], "qwen4")
    parser.parse_non_stream(text)
    assert parser.detector.repaired_tool_call_count == 0


def test_unclosed_value_is_cut_only_for_a_reading_the_schema_accepts():
    """The same lines without the first closing line: `days` is read as its own
    parameter because only that reading has every required argument."""
    text = (
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(1)\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
    )
    parser = FunctionCallParser([_RUN_TOOL], "qwen4")
    _, calls = parser.parse_non_stream(text)
    assert json.loads(calls[0].parameters) == {"code": "print(1)", "days": 3}
    assert parser.detector.repaired_tool_call_count == 1


def test_strict_function_arguments_must_match_its_schema():
    """Whatever the grammar let through or was not installed for, a strict
    function's call is published only with arguments of its schema."""
    schema = {
        "x": {"type": "string", "enum": ["safe"]},
        "n": {"type": "integer", "minimum": 1},
    }
    strict, loose = (
        [
            _tool("f", schema, required=["x"], additionalProperties=False).model_copy(
                update={
                    "function": Function(
                        name="f",
                        strict=strict,
                        parameters={
                            "type": "object",
                            "properties": schema,
                            "required": ["x"],
                            "additionalProperties": False,
                        },
                    )
                }
            )
        ]
        for strict in (True, False)
    )
    valid = _call("f", x="safe", n="2")
    assert _non_stream(valid, strict) == ("", [("f", {"x": "safe", "n": 2})], None)
    for invalid in (
        _call("f", x="danger"),
        _call("f", n="2"),
        _call("f", x="safe", n="0"),
        _call("f", x="safe", extra="1"),
    ):
        assert _non_stream(invalid, strict) == ("", [], MALFORMED)
        assert _stream(invalid, [7], strict) == ("", [], MALFORMED)
        _, calls, dropped = _non_stream(invalid, loose)
        assert len(calls) == 1 and dropped is None


def _seconds(run) -> float:
    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        run()
        return time.perf_counter() - start
    finally:
        gc.enable()


def test_many_complete_calls_parse_in_linear_time():
    """Each call is cut out of the output once, not together with all the
    output after it."""

    def parse(count: int):
        return lambda: FunctionCallParser(TOOLS, "qwen4").parse_non_stream(
            _call("ping") * count
        )

    parse(1000)()
    assert _seconds(parse(32_000)) < 8 * _seconds(parse(8000))


def test_whitespace_after_a_call_streams_in_linear_time():
    """Whitespace held back after a call is not joined and rescanned with
    every chunk."""

    def stream(count: int):
        def run():
            parser = FunctionCallParser(TOOLS, "qwen4")
            parser.parse_stream_chunk(_call("ping"))
            for _ in range(count):
                assert parser.parse_stream_chunk(" ") == ("", [])
            assert parser.parse_stream_chunk("x")[0] == " " * count + "x"

        return run

    stream(1000)()
    assert _seconds(stream(80_000)) < 8 * _seconds(stream(20_000))


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=f>\n" * 8000,
        "<tool_call>" * 8000,
        "<tool_call>x" * 8000,
        "<tool_call>\n<function=f>\n<parameter=s>\n</parameter>\n" * 4000,
        _call("test_fn", s="a" * 100_000),
    ],
    ids=["function_lines", "open_tags", "open_tags_in_prose", "parameters", "argument"],
)
def test_parsing_time_is_linear_in_the_output(text):
    """Repeated unclosed markers must not rescan the output: the checkpoint's
    regex needs seconds for 500 unclosed function lines."""
    start = time.perf_counter()
    FunctionCallParser(TOOLS, "qwen4").parse_non_stream(text)
    assert time.perf_counter() - start < 0.5

    parser = FunctionCallParser(TOOLS, "qwen4")
    start = time.perf_counter()
    for offset in range(0, len(text), 2048):
        parser.parse_stream_chunk(text[offset : offset + 2048])
    parser.parse_stream_end()
    assert time.perf_counter() - start < 0.5


_ENV_OBJECT = {
    "type": "object",
    "properties": {"env": {"type": "string"}},
    "required": ["env"],
}

_VALUE_TOOL = _tool(
    "f",
    {
        "s": {"type": "string"},
        "i": {"type": "integer"},
        "n": {"type": "number"},
        "b": {"type": "boolean"},
        "null_only": {"type": "null"},
        "nullable_b": {"type": ["boolean", "null"]},
        "nullable_i_type": {"type": ["integer", "null"]},
        "str_or_bool": {"type": ["string", "boolean"]},
        "bool_const_true": {"type": "boolean", "const": True},
        "enum_bool_str": {"enum": [True, "yes"]},
        "enum_null_str": {"enum": [None, "a"]},
        "ref_b": {"$ref": "#/$defs/MyBool"},
        "o": {"type": "object"},
        "a": {"type": "array"},
        "untyped": {},
        "nullable_s": {"type": ["string", "null"]},
        "nullable_i": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "int_or_str": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "str_or_int": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        "int_or_bool": {"anyOf": [{"type": "integer"}, {"type": "boolean"}]},
        "ref_i": {"$ref": "#/$defs/MyInt"},
        "ref_s": {"$ref": "#/definitions/MyStr"},
        "ref_loop": {"$ref": "#/$defs/Loop"},
        "all_of_i": {"allOf": [{"$ref": "#/$defs/MyInt"}]},
        "enum_s": {"enum": ["1", "2"]},
        "enum_i": {"enum": [1, 2, None]},
        "enum_mixed": {"enum": ["a", 1, None]},
        "str_or_obj": {"anyOf": [{"type": "string"}, _ENV_OBJECT]},
        "obj_or_str": {"anyOf": [_ENV_OBJECT, {"type": "string"}]},
        "str_or_arr": {"type": ["string", "array"]},
        "nullable_s_any_of": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "any_or_i": {"anyOf": [{}, {"type": "integer"}]},
        "ref_any_typed_s": {"$ref": "#/$defs/Any", "type": "string"},
        "ref_unresolved_typed_s": {"$ref": "#/$defs/Missing", "type": "string"},
        "ref_external_typed_i": {"$ref": "https://x.test/s.json", "type": "integer"},
        "ref_unresolved": {"$ref": "#/$defs/Missing"},
        "ref_s_with_enum": {"$ref": "#/definitions/MyStr", "enum": ["1", "2"]},
        "all_of_narrowed_i": {
            "allOf": [{"type": ["string", "integer"]}, {"type": "integer"}]
        },
        "all_of_narrowed_s": {
            "allOf": [{"type": "string"}, {"type": ["string", "integer"]}]
        },
        "all_of_disjoint": {"allOf": [{"type": "string"}, {"type": "integer"}]},
        "tree": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
    },
    **{
        "$defs": {
            "MyInt": {"type": "integer"},
            "MyBool": {"type": "boolean"},
            "Loop": {"$ref": "#/$defs/Loop"},
            "Any": {},
        },
        "definitions": {"MyStr": {"type": "string"}},
    },
)

# (parameter, raw value, decoded argument)
VALUES = [
    ("s", "null", "null"),
    ("s", "NULL", "NULL"),
    ("s", "True", "True"),
    ("s", "False", "False"),
    ("s", "None", "None"),
    ("s", "42", "42"),
    ("s", '{"k": 1}', '{"k": 1}'),
    # A schema that admits a string keeps "null" / "None" a string, as the checkpoint does.
    ("nullable_s", "null", "null"),
    ("nullable_s", "None", "None"),
    ("nullable_s_any_of", "null", "null"),
    ("nullable_s_any_of", "None", "None"),
    ("nullable_s", "NULL", "NULL"),
    ("nullable_s", "42", "42"),
    ("nullable_i", "null", None),
    ("nullable_i", "None", None),
    ("nullable_i", " None \n", None),
    ("nullable_i", "none", "none"),
    ("nullable_i", "7", 7),
    ("nullable_i_type", "None", None),
    ("nullable_i_type", "null", None),
    ("null_only", "None", None),
    ("null_only", "null", None),
    ("null_only", "none", "none"),
    ("i", "null", "null"),
    ("i", "None", "None"),
    ("i", "3.0", 3),
    ("i", "3.5", "3.5"),
    ("i", "true", "true"),
    ("i", "True", "True"),
    ("n", "1.5", 1.5),
    ("n", "2", 2),
    ("n", "NaN", "NaN"),
    ("n", "Infinity", "Infinity"),
    ("n", "-Infinity", "-Infinity"),
    ("n", "1e999", "1e999"),
    ("b", "true", True),
    ("b", "True", True),
    ("b", "False", False),
    ("b", "TRUE", True),
    ("b", "FALSE", False),
    ("b", " True \n", True),
    ("b", " False \n", False),
    ("b", "yes", "yes"),
    ("b", "1", "1"),
    ("nullable_b", "True", True),
    ("nullable_b", "False", False),
    ("nullable_b", "None", None),
    ("nullable_b", "null", None),
    ("ref_b", "True", True),
    ("ref_b", "False", False),
    ("bool_const_true", "True", True),
    ("bool_const_true", "False", "False"),
    ("str_or_bool", "true", True),
    ("str_or_bool", "True", "True"),
    ("str_or_bool", "False", "False"),
    ("enum_bool_str", "True", True),
    ("enum_bool_str", "False", "False"),
    ("enum_bool_str", "yes", "yes"),
    ("enum_null_str", "None", None),
    ("enum_null_str", "null", None),
    ("enum_null_str", "a", "a"),
    ("o", '{"a": [1, {"b": null}]}', {"a": [1, {"b": None}]}),
    ("o", "[1]", "[1]"),
    ("o", '{"a": NaN}', '{"a": NaN}'),
    ("a", '[1, 2.5, "x"]', [1, 2.5, "x"]),
    ("untyped", '{"k": 1}', {"k": 1}),
    ("untyped", "42", 42),
    ("untyped", "[1, 2]", [1, 2]),
    ("untyped", "plain text", "plain text"),
    ("untyped", "True", "True"),
    ("untyped", "False", "False"),
    ("untyped", "None", "None"),
    ("untyped", "NaN", "NaN"),
    ("undeclared", '{"k": 1}', {"k": 1}),
    ("undeclared", "True", "True"),
    ("undeclared", "False", "False"),
    ("undeclared", "None", "None"),
    ("int_or_str", "42", 42),
    ("int_or_str", "abc", "abc"),
    # The order a schema lists its types in does not pick the type.
    ("str_or_int", "42", 42),
    ("str_or_int", '"42"', '"42"'),
    ("str_or_int", "abc", "abc"),
    ("str_or_int", "4.5", "4.5"),
    ("str_or_obj", '{"env": "prod"}', {"env": "prod"}),
    ("obj_or_str", '{"env": "prod"}', {"env": "prod"}),
    ("str_or_obj", '{"other": 1}', '{"other": 1}'),
    ("obj_or_str", '{"other": 1}', '{"other": 1}'),
    ("str_or_obj", "[1]", "[1]"),
    ("str_or_obj", "plain", "plain"),
    ("str_or_arr", "[1, 2]", [1, 2]),
    ("str_or_arr", "7", "7"),
    ("any_or_i", "text", "text"),
    ("any_or_i", "true", True),
    ("int_or_bool", "true", True),
    ("ref_i", "99", 99),
    ("ref_s", "99", "99"),
    ("ref_loop", "99", 99),
    # A $ref is read together with its sibling keywords.
    ("ref_any_typed_s", "99", "99"),
    ("ref_unresolved_typed_s", "99", "99"),
    ("ref_external_typed_i", "99", 99),
    ("ref_external_typed_i", "x", "x"),
    ("ref_unresolved", "99", 99),
    ("ref_s_with_enum", "1", "1"),
    ("all_of_i", "5", 5),
    # allOf admits only what every branch admits.
    ("all_of_narrowed_i", "42", 42),
    ("all_of_narrowed_s", "42", "42"),
    ("all_of_disjoint", "42", "42"),
    ("tree", '{"tree": null}', {"tree": None}),
    ("tree", "null", None),
    ("tree", "7", "7"),
    ("enum_s", "1", "1"),
    ("enum_i", "1", 1),
    ("enum_i", "null", None),
    ("enum_mixed", "null", None),
    ("enum_mixed", "None", None),
    ("enum_mixed", "a", "a"),
    ("enum_mixed", "1", 1),
    ("enum_mixed", "2", "2"),
]


@pytest.mark.parametrize("key, raw, expected", VALUES)
def test_parameter_value_decodes_by_schema(key, raw, expected):
    """A value is decoded as JSON only into a type its schema admits, through
    local $refs, unions and allOf; anything else, a non-finite number included,
    stays the string the model wrote."""
    text = _call("f", **{key: raw})
    for _, calls, _ in (
        _non_stream(text, [_VALUE_TOOL]),
        _stream(text, [], [_VALUE_TOOL]),
    ):
        ((_, arguments),) = calls
        assert arguments == {key: expected}
        assert type(arguments[key]) is type(expected)


@pytest.mark.parametrize(
    "parameters", [None, {}, {"type": "object"}, {"type": "object", "properties": {}}]
)
def test_parameters_without_a_schema_decode_as_json(parameters):
    """With no schema to say a value is a string, the argument is the JSON value."""
    tools = [Tool(type="function", function=Function(name="f", parameters=parameters))]
    text = _call(
        "f",
        x='{"k": 1}',
        y="42",
        z="text",
        py_true="True",
        py_false="False",
        py_none="None",
    )
    assert _non_stream(text, tools) == (
        "",
        [
            (
                "f",
                {
                    "x": {"k": 1},
                    "y": 42,
                    "z": "text",
                    "py_true": "True",
                    "py_false": "False",
                    "py_none": "None",
                },
            )
        ],
        None,
    )
    assert _stream(text, [], tools) == _non_stream(text, tools)


def test_python_literals_decode_consistently_across_chunkings():
    """Streaming at every chunk size matches non-streaming for Python-cased
    True/False/None values across typed, nullable, string, and untyped params."""
    text = _call(
        "f",
        b="True",
        nullable_b="False",
        nullable_i_type="None",
        null_only="None",
        s="True",
        nullable_s="None",
        bool_const_true="False",
        untyped="True",
    )
    expected = (
        "",
        [
            (
                "f",
                {
                    "b": True,
                    "nullable_b": False,
                    "nullable_i_type": None,
                    "null_only": None,
                    "s": "True",
                    "nullable_s": "None",
                    "bool_const_true": "False",
                    "untyped": "True",
                },
            )
        ],
        None,
    )
    for result in _each_chunking(text, [_VALUE_TOOL]):
        assert result == expected
        ((_, args),) = result[1]
        assert type(args["b"]) is bool
        assert type(args["nullable_b"]) is bool
        assert args["nullable_i_type"] is None
        assert args["null_only"] is None
        assert type(args["s"]) is str
        assert type(args["nullable_s"]) is str
        assert type(args["bool_const_true"]) is str
        assert type(args["untyped"]) is str


def test_strict_grammar_still_enforces_json_lowercase_bool_and_null():
    """strict: true XGrammar continues to emit lowercase JSON true/false/null."""
    tools = _strict_tool(
        {
            "enabled": {"type": "boolean"},
            "count": {"type": ["integer", "null"]},
        },
        required=["enabled", "count"],
        additionalProperties=False,
    )
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    grammar = Grammar.from_structural_tag(tag)
    assert _is_grammar_accept_string(grammar, _call("f", enabled="true", count="null"))
    assert _is_grammar_accept_string(grammar, _call("f", enabled="false", count="3"))
    assert not _is_grammar_accept_string(
        grammar, _call("f", enabled="True", count="null")
    )
    assert not _is_grammar_accept_string(
        grammar, _call("f", enabled="false", count="None")
    )


def test_call_to_an_undeclared_function_is_forwarded():
    text = _call("unknown_fn", q="42")
    assert _non_stream(text) == ("", [("unknown_fn", {"q": 42})], None)
    assert _stream(text, list(range(1, len(text)))) == _non_stream(text)


def test_call_is_sent_once_complete_and_never_as_fragments():
    """Nothing of a call reaches the client before its closing lines do, so a
    stream cut mid-call leaves no half-sent call behind."""
    parser = FunctionCallParser(TOOLS, "qwen4")
    text = _call("test_fn", s="hello", i="12")
    for char in text[:-1]:
        assert parser.parse_stream_chunk(char) == ("", [])
    assert parser.detector.prev_tool_call_arr == []
    normal_text, calls = parser.parse_stream_chunk(text[-1])
    assert normal_text == ""
    assert [(call.tool_index, call.name) for call in calls] == [(0, "test_fn")]
    assert json.loads(calls[0].parameters) == {"s": "hello", "i": 12}


def _strict(tools: list[Tool], strict: bool = True) -> list[Tool]:
    return [
        tool.model_copy(
            update={"function": tool.function.model_copy(update={"strict": strict})}
        )
        for tool in tools
    ]


_GRAMMAR_TOOLS = _strict(
    [
        _tool(
            "book",
            {
                "city": {"type": "string"},
                "nights": {"type": "integer"},
                "window": {"$ref": "#/$defs/Window"},
                "next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
            },
            required=["city", "nights"],
            additionalProperties=False,
            **{
                "$defs": {
                    "Window": {
                        "type": "object",
                        "properties": {"minutes": {"type": "integer"}},
                        "required": ["minutes"],
                        "additionalProperties": False,
                    }
                }
            },
        ),
        _tool("ping", {}, additionalProperties=False),
    ]
) + [_tool("search", {"q": {"type": "string"}})]

_BOOK = {"city": "Paris\nFrance", "nights": "2"}
_NAMED_PING = ToolChoice(function=ToolChoiceFuncName(name="ping"))

# (tool_choice, parallel_tool_calls, thinking_mode, output, accepted)
GRAMMAR_CASES = {
    "no_parameters": ("required", True, False, _call("ping"), True),
    "blank_line_before_function_end": (
        "required",
        True,
        False,
        "<tool_call>\n<function=ping>\n\n</function>\n</tool_call>",
        False,
    ),
    "declared_order": ("required", True, False, _call("book", **_BOOK), True),
    "any_order": (
        "required",
        True,
        False,
        _call("book", nights="2", city="Paris"),
        True,
    ),
    "object_value": (
        "required",
        True,
        False,
        _call("book", **_BOOK, window='{"minutes": 5}'),
        True,
    ),
    "object_value_missing_required": (
        "required",
        True,
        False,
        _call("book", **_BOOK, window="{}"),
        False,
    ),
    "value_of_the_whole_schema": (
        "required",
        True,
        False,
        _call("book", **_BOOK, next='{"city": "Rome", "nights": 1, "next": null}'),
        True,
    ),
    "value_of_the_whole_schema_missing_required": (
        "required",
        True,
        False,
        _call("book", **_BOOK, next='{"city": "Rome"}'),
        False,
    ),
    "required_parameter_missing": (
        "required",
        True,
        False,
        _call("book", city="Paris"),
        False,
    ),
    "undeclared_parameter": (
        "required",
        True,
        False,
        _call("book", **_BOOK, extra="1"),
        False,
    ),
    "wrong_value_type": (
        "required",
        True,
        False,
        _call("book", city="Paris", nights="two"),
        False,
    ),
    "parameter_on_one_line": (
        "required",
        True,
        False,
        "<tool_call>\n<function=book>\n<parameter=city>Paris</parameter>\n"
        "<parameter=nights>\n2\n</parameter>\n</function>\n</tool_call>",
        False,
    ),
    "non_strict_tool_takes_any_parameters": (
        "required",
        True,
        False,
        _call("search", anything="1", q="x"),
        True,
    ),
    "undeclared_function": ("required", True, False, _call("other"), False),
    "one_newline_before_call": ("required", True, False, "\n" + _call("ping"), True),
    "two_newlines_before_call": (
        "required",
        True,
        False,
        "\n\n" + _call("ping"),
        True,
    ),
    "text_before_call": ("required", True, False, "Sure. " + _call("ping"), False),
    "no_call": ("required", True, False, "Plain answer.", False),
    "adjacent_calls": ("required", True, False, _call("ping") + _call("ping"), True),
    "calls_on_separate_lines": (
        "required",
        True,
        False,
        _call("ping") + "\n" + _call("search", q="x"),
        True,
    ),
    "second_call_without_parallel_calls": (
        "required",
        False,
        False,
        _call("ping") + _call("ping"),
        False,
    ),
    "named_call": (_NAMED_PING, True, False, "\n\n" + _call("ping"), True),
    "named_other_function": (_NAMED_PING, True, False, _call("search"), False),
    "auto_plain_text": ("auto", True, False, "Use <tool_call> tags.", True),
    "auto_text_then_call": ("auto", True, False, "Sure." + _call("ping"), True),
    "auto_call_breaking_schema": (
        "auto",
        True,
        False,
        _call("book", city="Paris"),
        False,
    ),
    "after_reasoning": (
        "required",
        True,
        True,
        "Need the tool.</think>" + _call("ping"),
        True,
    ),
    "after_reasoning_and_newlines": (
        "required",
        True,
        True,
        "Need\nthe tool.</think>\n\n" + _call("ping"),
        True,
    ),
    "reasoning_never_closed": ("required", True, True, _call("ping"), False),
}


@pytest.mark.parametrize("case", GRAMMAR_CASES)
def test_tool_choice_grammar_is_the_qwen4_call_format(case):
    """required, named and strict-auto tool choice constrain generation to the
    format the checkpoint writes and this detector parses: a call without
    parameters has no blank line, parameters come in any order, and a call may
    follow </think> or another call directly or after one or two newlines."""
    tool_choice, parallel_tool_calls, thinking_mode, text, accepted = GRAMMAR_CASES[
        case
    ]
    parser = FunctionCallParser(_GRAMMAR_TOOLS, "qwen4")
    kind, tag = parser.get_structure_constraint(
        tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        thinking_mode=thinking_mode,
    )
    assert kind == "structural_tag"
    assert _is_grammar_accept_string(Grammar.from_structural_tag(tag), text) is accepted
    if accepted and tool_choice != "auto" and not thinking_mode:
        # What the grammar lets the model write, the detector reads as calls.
        _, calls, dropped = _non_stream(text, _GRAMMAR_TOOLS)
        assert calls and dropped is None


_INT = {"type": "integer"}
_STR = {"type": "string"}


def _strict_tool(properties: dict, **schema) -> list[Tool]:
    return _strict([_tool("f", properties, **schema)])


_ONE_REQUIRED = _strict_tool(
    {"x": _INT, "optional": _STR}, required=["x"], additionalProperties=False
)
_TWO_REQUIRED = _strict_tool(
    {"x": _INT, "y": _INT}, required=["x", "y"], additionalProperties=False
)
_ALL_OF_REQUIRED = _strict_tool(
    {"x": _INT},
    allOf=[{"$ref": "#/$defs/NeedsX"}],
    additionalProperties=False,
    **{"$defs": {"NeedsX": {"required": ["x"]}}},
)
_FIVE_REQUIRED = _strict_tool(
    {key: _INT for key in "abcde"} | {"note": _STR, "tag": _STR},
    required=list("abcde"),
    additionalProperties=False,
)
_STRING_VALUES = _strict_tool(
    {
        "x": {"type": "string", "enum": ["safe", "also safe"]},
        "only": {"const": "this"},
        "mixed": {"enum": ["a", 1, None]},
        "code": {"type": "string", "pattern": "^[a-z]+-[0-9]{2}$"},
        "short": {"type": "string", "minLength": 2, "maxLength": 4},
    },
    required=["x"],
    additionalProperties=False,
)
_ADDITIONAL_STRINGS = _strict_tool(
    {"x": _INT, "xy": _INT}, additionalProperties={"type": "integer"}
)
_FALSE_PROPERTY = _strict_tool({"forbidden": False, "x": _INT})

# (tools, output, accepted)
STRICT_GRAMMAR_CASES = {
    "required_only": (_ONE_REQUIRED, _call("f", x="1"), True),
    "required_then_optional": (_ONE_REQUIRED, _call("f", x="1", optional="a"), True),
    "optional_then_required": (_ONE_REQUIRED, _call("f", optional="a", x="1"), True),
    "optional_instead_of_required": (_ONE_REQUIRED, _call("f", optional="abc"), False),
    "no_parameters_for_required": (_ONE_REQUIRED, _call("f"), False),
    "both_required": (_TWO_REQUIRED, _call("f", x="1", y="2"), True),
    "both_required_reversed": (_TWO_REQUIRED, _call("f", y="2", x="1"), True),
    "required_repeated_instead_of_the_other": (
        _TWO_REQUIRED,
        _call("f", x="1").replace(
            "</function>", "<parameter=x>\n2\n</parameter>\n</function>"
        ),
        False,
    ),
    "all_of_required_missing": (_ALL_OF_REQUIRED, _call("f"), False),
    "all_of_required_written": (_ALL_OF_REQUIRED, _call("f", x="1"), True),
    "many_required_in_schema_order": (
        _FIVE_REQUIRED,
        _call("f", note="n", a="1", b="1", tag="t", c="1", d="1", e="1"),
        True,
    ),
    "many_required_one_missing": (
        _FIVE_REQUIRED,
        _call("f", a="1", b="1", c="1", d="1"),
        False,
    ),
    "enum_value": (_STRING_VALUES, _call("f", x="also safe"), True),
    "value_outside_enum": (_STRING_VALUES, _call("f", x="danger"), False),
    "const_value": (_STRING_VALUES, _call("f", x="safe", only="this"), True),
    "value_other_than_const": (
        _STRING_VALUES,
        _call("f", x="safe", only="that"),
        False,
    ),
    "enum_of_mixed_types": (_STRING_VALUES, _call("f", x="safe", mixed="null"), True),
    "value_outside_mixed_enum": (
        _STRING_VALUES,
        _call("f", x="safe", mixed="2"),
        False,
    ),
    "pattern_value": (_STRING_VALUES, _call("f", x="safe", code="ab-12"), True),
    "value_breaking_pattern": (
        _STRING_VALUES,
        _call("f", x="safe", code="AB-12"),
        False,
    ),
    "length_within_bounds": (_STRING_VALUES, _call("f", x="safe", short="abc"), True),
    "too_short": (_STRING_VALUES, _call("f", x="safe", short="a"), False),
    "too_long": (_STRING_VALUES, _call("f", x="safe", short="abcde"), False),
    "additional_parameters": (
        _ADDITIONAL_STRINGS,
        _call("f", x="42", extra="7", xyz="1", X="2"),
        True,
    ),
    "additional_parameter_breaking_its_schema": (
        _ADDITIONAL_STRINGS,
        _call("f", x="42", extra="oops"),
        False,
    ),
    "declared_parameter_as_additional": (
        _ADDITIONAL_STRINGS,
        _call("f", x="oops"),
        False,
    ),
    "longer_declared_parameter_as_additional": (
        _ADDITIONAL_STRINGS,
        _call("f", xy="oops"),
        False,
    ),
    "false_property": (_FALSE_PROPERTY, _call("f", forbidden="anything"), False),
    "beside_false_property": (_FALSE_PROPERTY, _call("f", x="1"), True),
}


@pytest.mark.parametrize("case", STRICT_GRAMMAR_CASES)
def test_strict_grammar_enforces_the_schema(case):
    """A strict function's grammar takes each required parameter exactly once,
    by name and in any order, and holds text values to their enum, const,
    pattern and length; an undeclared name never stands in for a declared one."""
    tools, text, accepted = STRICT_GRAMMAR_CASES[case]
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    assert _is_grammar_accept_string(Grammar.from_structural_tag(tag), text) is accepted
    # The detector agrees with the grammar on what a strict call is.
    _, calls, dropped = _non_stream(text, tools)
    assert (len(calls), dropped) == ((1, None) if accepted else (0, MALFORMED))


def _each_chunking(text: str, tools: list[Tool]):
    yield _non_stream(text, tools)
    for size in (1, 2, 3, 7):
        yield _stream(text, list(range(size, len(text), size)), tools)


@pytest.mark.parametrize("strict", [False, True])
def test_closed_value_is_not_cut_to_mend_another_schema_violation(strict):
    """Every required parameter has its own block, so no closing line is
    missing: a value that is too long stays whole for a function that is not
    strict, and fails a strict one; it is never shortened into a valid call."""
    code = "print(1)\n<parameter=days>\n3"
    tools = _strict(
        [
            _tool(
                "run",
                {"code": {"type": "string", "maxLength": 8}, "days": _INT},
                required=["code", "days"],
                additionalProperties=False,
            )
        ],
        strict,
    )
    text = _call("run", code=code, days="4")
    expected = (
        ("", [], MALFORMED)
        if strict
        else ("", [("run", {"code": code, "days": 4})], None)
    )
    for result in _each_chunking(text, tools):
        assert result == expected
    parser = FunctionCallParser(tools, "qwen4")
    parser.parse_non_stream(text)
    assert parser.detector.repaired_tool_call_count == 0


@pytest.mark.parametrize(
    "const",
    ["123", "true", "null", '"hello"', '{"a":1}', "[1,2]", "", 123, 1.5, True, None],
    ids=repr,
)
def test_const_without_a_type_round_trips(const):
    """The grammar writes a constant as the checkpoint does, a string without
    quotes, and the decoder reads that text back as the constant."""
    tools = _strict_tool({"x": {"const": const}}, required=["x"])
    text = _call("f", x=const if isinstance(const, str) else json.dumps(const))
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    assert _is_grammar_accept_string(Grammar.from_structural_tag(tag), text)
    for _, calls, dropped in _each_chunking(text, tools):
        assert dropped is None
        ((_, arguments),) = calls
        assert arguments == {"x": const} and type(arguments["x"]) is type(const)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "extra", ["123", "true", "null", '"hello"', '{"a":1}', "[1,2]", "plain"]
)
def test_additional_parameter_decodes_by_the_additional_properties_schema(
    extra, strict
):
    """An undeclared parameter of a string schema keeps its text, quotes
    included, rather than being decoded as JSON."""
    tools = _strict(
        [_tool("f", {"x": _INT}, additionalProperties={"type": "string"})], strict
    )
    text = _call("f", x="42", extra=extra)
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    assert _is_grammar_accept_string(Grammar.from_structural_tag(tag), text)
    for result in _each_chunking(text, tools):
        assert result == ("", [("f", {"x": 42, "extra": extra})], None)


def test_additional_parameter_of_another_type_decodes_as_that_type():
    tools = _strict_tool({"x": _INT}, additionalProperties={"$ref": "#/$defs/Flag"})
    tools[0].function.parameters["$defs"] = {"Flag": {"type": "boolean"}}
    assert _non_stream(_call("f", extra="true"), tools)[1] == [("f", {"extra": True})]
    assert _non_stream(_call("f", extra="yes"), tools) == ("", [], MALFORMED)


def _value_grammar(pattern: str):
    tools = _strict_tool({"x": {"type": "string", "pattern": pattern}}, required=["x"])
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    return tools, tag


@pytest.mark.parametrize(
    "pattern, valid, invalid",
    [
        ("^[a-z0-9_-]+$", "ok_1", "BAD!"),
        (r"^foo\.bar$", "foo.bar", "fooxbar"),
        (r"^\d{4}-\d{2}-\d{2}$", "2026-12-03", "2026-12-3"),
        ("^(ab|cd)$", "cd", "ac"),
        ("^(a{2})+$", "aaaa", "aaa"),
        ("^prefix_[a-z0-9]+_suffix$", "prefix_a1_suffix", "prefix__suffix"),
        ("^[A-Z][a-z]*$", "Ab", "ab"),
        ("^[a-zA-Z0-9_-]{1,64}$", "a" * 64, "a" * 65),
        ("^[0-9a-f]{64}$", "0f" * 32, "0g" * 32),
    ],
)
def test_unambiguous_pattern_is_enforced_by_the_grammar(pattern, valid, invalid):
    tools, tag = _value_grammar(pattern)
    grammar = Grammar.from_structural_tag(tag)
    assert _is_grammar_accept_string(grammar, _call("f", x=valid))
    assert not _is_grammar_accept_string(grammar, _call("f", x=invalid))
    assert _non_stream(_call("f", x=invalid), tools) == ("", [], MALFORMED)


@pytest.mark.parametrize(
    "pattern, valid, invalid",
    [
        ("^(a+)+$", "a" * 2560, "b"),
        ("^(a*)*$", "a" * 2560, "b"),
        ("^(a+){2,}$", "a" * 2560, "b"),
        ("^([a-z]+b?)+$", "ab" * 1280, "A"),
        ("^a*a*a*a*$", "a" * 2560, "b"),
        # Repetitions apart from each other divide a run of characters too.
        ("^a*aa*aa*$", "a" * 5120, "a"),
        ("^a*(?:a)a*(?:a)a*$", "a" * 5120, "a"),
        ("^a*(a{0})a*(a{0})a*$", "a" * 5120, "b"),
        ("^a*aa*aa*aa*$", "a" * 5120, "aa"),
        ("^(?:a*|b*)a*$", "a" * 5120, "c"),
        ("^[a-z]+-[a-z]+$", "a-" + "a" * 5120, "a"),
        ("^(a+)?$", "a" * 5120, "b"),
        # So do an unbounded repetition and the counted characters around it.
        ("^a*a{4096}$", "a" * 5120, "a"),
        ("^a*(a{8}){8}$", "a" * 5120, "a"),
        ("^a{1000,}$", "a" * 5120, "a"),
        ("^a{0,255}a{255}$", "a" * 400, "a"),
        ("^(a|ab)+$", "ab" * 1280, "b"),
        ("^a.b$", "axb", "a\nb"),
        ("^a+?$", "aaa", "b"),
        (r"^(a)\1$", "aa", "ab"),
        ("^(?=a)a+$", "aaa", "b"),
        ("^a|b$", "ax", "xx"),
        ("a+", "xax", "x"),
    ],
)
def test_pattern_the_grammar_cannot_match_cheaply_is_left_to_validation(
    pattern, valid, invalid
):
    """The grammar tracks every way a text matches a pattern, so more than
    one variable repetition takes time that grows faster than the text,
    and other constructs do not mean what JSON Schema means. Such a pattern is
    free text for the grammar and is enforced on the decoded call."""
    tools, tag = _value_grammar(pattern)
    grammar = Grammar.from_structural_tag(tag)
    start = time.perf_counter()
    assert _is_grammar_accept_string(grammar, _call("f", x=valid))
    assert time.perf_counter() - start < 0.5
    assert _is_grammar_accept_string(grammar, _call("f", x=invalid))
    assert _non_stream(_call("f", x=valid), tools) == ("", [("f", {"x": valid})], None)
    assert _non_stream(_call("f", x=invalid), tools) == ("", [], MALFORMED)


@pytest.mark.parametrize(
    "pattern",
    [
        "^a*aa*aa*$",
        "^a*(?:a)a*(?:a)a*$",
        "^a*(a{0})a*(a{0})a*$",
        "^a*aa*aa*aa*$",
        "^(?:a*|b*)a*$",
    ],
)
def test_matching_a_pattern_left_to_validation_takes_linear_time(pattern):
    _, tag = _value_grammar(pattern)
    grammar = Grammar.from_structural_tag(tag)

    def seconds(size):
        text = _call("f", x="a" * size)
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            assert _is_grammar_accept_string(grammar, text)
            best = min(best, time.perf_counter() - start)
        return best

    assert seconds(5120) < 3 * seconds(2560) + 0.02


@pytest.mark.parametrize("minimum, enforced", [(2, True), (256, False)])
def test_large_minimum_length_without_a_maximum_is_left_to_validation(
    minimum, enforced
):
    tools = _strict_tool(
        {"x": {"type": "string", "minLength": minimum}}, required=["x"]
    )
    _, tag = FunctionCallParser(tools, "qwen4").get_structure_constraint("required")
    grammar = Grammar.from_structural_tag(tag)
    start = time.perf_counter()
    assert _is_grammar_accept_string(grammar, _call("f", x="a" * 5120))
    assert time.perf_counter() - start < 0.1
    assert _is_grammar_accept_string(grammar, _call("f", x="a")) is not enforced
    assert _non_stream(_call("f", x="a"), tools) == ("", [], MALFORMED)


def test_function_that_no_call_satisfies_gets_no_grammar():
    tools = _strict_tool({"forbidden": False}, required=["forbidden"])
    assert (
        FunctionCallParser(tools, "qwen4").get_structure_constraint("required") is None
    )


def test_auto_tool_choice_without_strict_tools_installs_no_grammar():
    parser = FunctionCallParser(_strict(TOOLS, False), "qwen4")
    assert parser.get_structure_constraint("auto") is None
    assert parser.owns_tool_format()
    # A forced call is never the JSON array of the generic fallback.
    assert parser.detector.parses_required_natively()


class _FakeQwen4Tokenizer:
    """Minimal tokenizer mirroring Qwen4's control tokens vs ordinary BPE pieces."""

    TOOL_CALL_OPEN_ID = 248058
    TOOL_CALL_CLOSE_ID = 248059
    THINK_END_ID = 248069

    def __init__(self, *, include_open: bool = True, include_close: bool = True):
        self._id_to_piece: dict[int, str | bytes] = {
            self.TOOL_CALL_OPEN_ID: "<tool_call>",
            self.TOOL_CALL_CLOSE_ID: "</tool_call>",
            self.THINK_END_ID: "</think>",
            1: "<",
            2: "tool",
            3: "_call",
            4: ">",
            5: "</",
            6: "Here is an example:\n```xml\n",
            7: "\n<function=ping>\n</function>\n",
            8: "\n```\n",
            9: "\n<function=test_fn>\n<parameter=s>\nhello\n</parameter>\n</function>\n",
            10: "\n<function=write_file>\n<parameter=path>\ndoc.md\n</parameter>\n"
            "<parameter=content>\nExample:\n",
            11: "\n</parameter>\n</function>\n",
            12: "Let me think about ",
            13: " first.",
            14: "a",
            15: b"\xe4\xb8",  # first 2 bytes of UTF-8 '中'
            16: b"\xad",  # final byte of UTF-8 '中'
            17: "b",
            18: "\n<function=ping>",
            19: "Done.",
        }
        self._special: dict[str, int] = {"</think>": self.THINK_END_ID}
        if include_open:
            self._special["<tool_call>"] = self.TOOL_CALL_OPEN_ID
        if include_close:
            self._special["</tool_call>"] = self.TOOL_CALL_CLOSE_ID

    def convert_tokens_to_ids(self, token: str):
        return self._special.get(token)

    def convert_ids_to_tokens(self, token_id: int):
        piece = self._id_to_piece.get(token_id)
        return piece if isinstance(piece, str) else None

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool = False,
    ) -> str:
        del spaces_between_special_tokens
        buf = bytearray()
        for tid in token_ids:
            if skip_special_tokens and tid in (
                self.TOOL_CALL_OPEN_ID,
                self.TOOL_CALL_CLOSE_ID,
                self.THINK_END_ID,
            ):
                continue
            piece = self._id_to_piece[tid]
            if isinstance(piece, bytes):
                buf.extend(piece)
            else:
                buf.extend(piece.encode("utf-8"))
        return buf.decode("utf-8", errors="replace")


def _stream_with_ids(
    tokenizer: _FakeQwen4Tokenizer,
    token_ids: list[int],
    cuts: list[int],
    *,
    cumulative: bool = False,
    tools: list[Tool] = TOOLS,
    strip_reasoning: bool = False,
):
    parser = FunctionCallParser(tools, "qwen4", tokenizer=tokenizer)
    seen: list[int] = []
    emitted_text = ""
    in_reasoning = strip_reasoning
    normal_text, names, arguments = "", {}, {}
    for a, b in zip([0, *cuts], [*cuts, len(token_ids)]):
        chunk_ids = token_ids[a:b]
        seen.extend(chunk_ids)
        full_text = tokenizer.decode(seen)
        # Mimic incremental detokenizer holding back trailing replacement chars.
        if full_text.endswith("\ufffd"):
            delta = ""
        else:
            delta = full_text[len(emitted_text) :]
            emitted_text = full_text
        if in_reasoning:
            if "</think>" in delta:
                _, _, delta = delta.partition("</think>")
                in_reasoning = False
            else:
                delta = ""
        chunk_text, calls = parser.parse_stream_chunk(
            delta,
            output_ids=list(seen) if cumulative else chunk_ids,
            cumulative_output_ids=cumulative,
        )
        normal_text += chunk_text
        for call in calls:
            names.setdefault(call.tool_index, call.name)
            arguments[call.tool_index] = (
                arguments.get(call.tool_index, "") + call.parameters
            )
    end_text, end_calls = parser.parse_stream_end()
    normal_text += end_text
    for call in end_calls:
        names.setdefault(call.tool_index, call.name)
        arguments[call.tool_index] = (
            arguments.get(call.tool_index, "") + call.parameters
        )
    return (
        normal_text,
        [(names[index], _arguments(arguments[index])) for index in sorted(arguments)],
        _dropped(parser),
    )


def test_quoted_tool_call_ignored_when_output_ids_provided():
    """Ordinary BPE tokens spelling <tool_call> stay normal text; only the
    control token ID opens (and closes) a real tool call across all chunkings."""
    tok = _FakeQwen4Tokenizer()
    spelled_open = [1, 2, 3, 4]
    spelled_close = [5, 2, 3, 4]

    # Negative control: without output_ids, legacy string matching parses the
    # quoted example as a real call (reproduces #57895).
    quoted_only_ids = [6, *spelled_open, 7, *spelled_close, 8]
    quoted_only_text = tok.decode(quoted_only_ids)
    assert _non_stream(quoted_only_text) == (
        "Here is an example:\n```xml\n\n```\n",
        [("ping", {})],
        None,
    )

    cases = [
        # Quoted <tool_call> in fenced block: stays prose, zero calls.
        (quoted_only_ids, quoted_only_text, [], None),
        # Real control-token <tool_call> is parsed normally.
        (
            [tok.TOOL_CALL_OPEN_ID, 9, tok.TOOL_CALL_CLOSE_ID],
            "",
            [("test_fn", {"s": "hello"})],
            None,
        ),
        # Quoted <tool_call> followed by real <tool_call>.
        (
            [
                6,
                *spelled_open,
                7,
                *spelled_close,
                8,
                tok.TOOL_CALL_OPEN_ID,
                9,
                tok.TOOL_CALL_CLOSE_ID,
            ],
            quoted_only_text,
            [("test_fn", {"s": "hello"})],
            None,
        ),
        # Spelled <tool_call> immediately adjacent to real <tool_call>.
        (
            [*spelled_open, tok.TOOL_CALL_OPEN_ID, 7, tok.TOOL_CALL_CLOSE_ID],
            "<tool_call>",
            [("ping", {})],
            None,
        ),
        # Quoted full call (including spelled </function>\n</tool_call>) inside
        # a real call's parameter value does not prematurely close the real call.
        (
            [
                tok.TOOL_CALL_OPEN_ID,
                10,
                *spelled_open,
                7,
                *spelled_close,
                11,
                tok.TOOL_CALL_CLOSE_ID,
            ],
            "",
            [
                (
                    "write_file",
                    {
                        "path": "doc.md",
                        "content": "Example:\n<tool_call>\n<function=ping>\n</function>\n</tool_call>",
                    },
                )
            ],
            None,
        ),
        # Multi-byte UTF-8 character straddling chunk boundary before real call.
        (
            [14, 15, 16, tok.TOOL_CALL_OPEN_ID, 7, tok.TOOL_CALL_CLOSE_ID, 17],
            "a中b",
            [("ping", {})],
            None,
        ),
        # Multi-byte UTF-8 character before quoted call.
        (
            [14, 15, 16, *spelled_open, 7, *spelled_close, 17],
            "a中<tool_call>\n<function=ping>\n</function>\n</tool_call>b",
            [],
            None,
        ),
        # Truncated quoted <tool_call> at end of output is prose, not incomplete.
        (
            [*spelled_open, 18],
            "<tool_call>\n<function=ping>",
            [],
            None,
        ),
        # Truncated real control <tool_call> at end of output is incomplete.
        (
            [tok.TOOL_CALL_OPEN_ID, 18],
            "",
            [],
            INCOMPLETE,
        ),
    ]

    for token_ids, expected_text, expected_calls, expected_error in cases:
        full_text = tok.decode(token_ids)
        parser = FunctionCallParser(TOOLS, "qwen4", tokenizer=tok)
        normal_text, calls = parser.parse_non_stream(full_text, output_ids=token_ids)
        assert (
            normal_text,
            [(c.name, _arguments(c.parameters)) for c in calls],
            _dropped(parser),
        ) == (expected_text, expected_calls, expected_error)

        chunkings = [
            [],
            list(range(1, len(token_ids))),
            list(range(2, len(token_ids), 2)),
            *([cut] for cut in range(1, len(token_ids))),
        ]
        for cumulative in (False, True):
            for cuts in chunkings:
                assert _stream_with_ids(
                    tok, token_ids, cuts, cumulative=cumulative
                ) == (expected_text, expected_calls, expected_error)


def test_control_token_gating_with_stripped_reasoning_prefix():
    """When reasoning_parser strips <think>...</think> before tool parsing,
    output_ids still include the reasoning tokens and alignment stays exact."""
    tok = _FakeQwen4Tokenizer()
    spelled_open = [1, 2, 3, 4]
    spelled_close = [5, 2, 3, 4]

    # Reasoning mentions <tool_call> (even a control token), then answer has
    # a quoted example followed by a real tool call.
    token_ids = [
        12,
        *spelled_open,
        tok.TOOL_CALL_OPEN_ID,
        13,
        tok.THINK_END_ID,
        6,
        *spelled_open,
        7,
        *spelled_close,
        8,
        tok.TOOL_CALL_OPEN_ID,
        9,
        tok.TOOL_CALL_CLOSE_ID,
    ]
    full_text = tok.decode(token_ids)
    _, _, answer_text = full_text.partition("</think>")
    expected_text = tok.decode([6, *spelled_open, 7, *spelled_close, 8])
    expected_calls = [("test_fn", {"s": "hello"})]

    parser = FunctionCallParser(TOOLS, "qwen4", tokenizer=tok)
    normal_text, calls = parser.parse_non_stream(answer_text, output_ids=token_ids)
    assert (
        normal_text,
        [(c.name, _arguments(c.parameters)) for c in calls],
        _dropped(parser),
    ) == (expected_text, expected_calls, None)

    for cumulative in (False, True):
        for cuts in ([], list(range(1, len(token_ids))), [4, 5, 10]):
            assert _stream_with_ids(
                tok, token_ids, cuts, cumulative=cumulative, strip_reasoning=True
            ) == (expected_text, expected_calls, None)


def test_spelled_tool_call_streams_without_holdback():
    """With output_ids, ordinary pieces spelling <tool_call> emit immediately."""
    tok = _FakeQwen4Tokenizer()
    parser = FunctionCallParser(TOOLS, "qwen4", tokenizer=tok)
    assert parser.parse_stream_chunk("<", output_ids=[1]) == ("<", [])
    assert parser.parse_stream_chunk("tool", output_ids=[2]) == ("tool", [])
    assert parser.parse_stream_chunk("_call", output_ids=[3]) == ("_call", [])
    assert parser.parse_stream_chunk(">", output_ids=[4]) == (">", [])
    assert parser.parse_stream_chunk(
        "\n<function=ping>\n</function>\n", output_ids=[7]
    ) == ("\n<function=ping>\n</function>\n", [])
    assert parser.parse_stream_end() == ("", [])


def test_control_token_gating_falls_back_gracefully():
    """Without control token IDs in the tokenizer or on mismatched text,
    Qwen4Detector falls back to legacy string matching without error."""
    tok_no_special = _FakeQwen4Tokenizer(include_open=False, include_close=False)
    spelled_ids = [1, 2, 3, 4, 7, 5, 2, 3, 4]
    text = tok_no_special.decode(spelled_ids)
    parser = FunctionCallParser(TOOLS, "qwen4", tokenizer=tok_no_special)
    normal_text, calls = parser.parse_non_stream(text, output_ids=spelled_ids)
    assert (normal_text, [(c.name, _arguments(c.parameters)) for c in calls]) == (
        "",
        [("ping", {})],
    )

    # Mismatched output_ids vs text falls back to string matching cleanly.
    tok = _FakeQwen4Tokenizer()
    parser = FunctionCallParser(TOOLS, "qwen4", tokenizer=tok)
    normal_text, calls = parser.parse_non_stream(text, output_ids=[19])
    assert (normal_text, [(c.name, _arguments(c.parameters)) for c in calls]) == (
        "",
        [("ping", {})],
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
