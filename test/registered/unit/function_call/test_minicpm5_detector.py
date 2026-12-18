import json
import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.minicpm5_detector import MiniCPM5Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2, "base-a-test-cpu")


def _tool(name: str, properties: dict, required: list[str] | None = None) -> Tool:
    return Tool(
        function=Function(
            name=name,
            parameters={
                "type": "object",
                "properties": properties,
                "required": list(required or []),
            },
        )
    )


WEATHER_TOOLS = [
    _tool(
        "get_weather",
        {"city": {"type": "string"}, "date": {"type": "string"}},
        ["city"],
    )
]
EXEC_TOOLS = [_tool("exec", {"command": {"type": "string"}}, ["command"])]


def test_detect_and_parse_calls_and_interleaved_text():
    tools = WEATHER_TOOLS + [
        _tool(
            "sum_values",
            {"nums": {"type": "array"}, "exact": {"type": "boolean"}},
            ["nums"],
        ),
        _tool("noop", {"note": {"type": "string"}}),
    ]
    text = (
        "Head\n"
        "<function name='get_weather' ><param name='city'>北京</param></function>\n"
        "TXT\n"
        '<function name="sum_values"><param name="nums">[7,8,9]</param>'
        '<param name="exact">false</param></function>\n'
        '<function name="noop"></function>'
        '<function name="noop"><param name="note"></param></function>\n'
        "Tail\n"
    )
    res = MiniCPM5Detector().detect_and_parse(text, tools)
    assert [(c.name, json.loads(c.parameters)) for c in res.calls] == [
        ("get_weather", {"city": "北京"}),
        ("sum_values", {"nums": [7, 8, 9], "exact": False}),
        ("noop", {}),
        ("noop", {"note": ""}),
    ]
    assert (
        "Head" in res.normal_text
        and "TXT" in res.normal_text
        and "Tail" in res.normal_text
    )
    assert "<tool_sep>" not in res.normal_text


def test_invalid_blocks_and_param_filtering():
    detector = MiniCPM5Detector()

    unknown = detector.detect_and_parse(
        '<function name="unknown"><param name="x">1</param></function>\n', WEATHER_TOOLS
    )
    assert unknown.calls == [] and "unknown" in unknown.normal_text

    unclosed = detector.detect_and_parse(
        '<function name="get_weather"><param name="city">北京</param>', WEATHER_TOOLS
    )
    assert unclosed.calls == [] and "get_weather" in unclosed.normal_text

    dropped = detector.detect_and_parse(
        'a<function name="get_weather"><param name="date">x</param></function>'
        '<function name="get_weather"><param>北京</param></function>'
        '<function name="get_weather"><param name="City">北京</param></function>'
        '<function name="get_weather"><param name="city">上海</param>'
        '<param name="city">深圳</param><param name="extra">ignored</param></function>b',
        WEATHER_TOOLS,
    )
    assert [json.loads(c.parameters) for c in dropped.calls] == [{"city": "上海"}]
    assert dropped.normal_text == "ab"


@pytest.mark.parametrize(
    ("schema", "raw", "expected"),
    [
        ({}, "2", "2"),
        ({"type": "string"}, "[1,2,3]", "[1,2,3]"),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "5", "5"),
        ({"type": ["string", "null"]}, "5", "5"),
        ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "true", True),
        ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
        ({"items": {"type": "integer"}}, "[1,2]", [1, 2]),
    ],
)
def test_parameter_schema_types(schema, raw, expected):
    tools = [_tool("lookup", {"value": schema})] if schema else [_tool("lookup", {})]
    opening = '<function name="lookup"><param name="value">'
    closing = "</param></function>"
    full = MiniCPM5Detector().detect_and_parse(opening + raw + closing, tools)
    detector = MiniCPM5Detector()
    assert detector.parse_streaming_increment(opening + raw, tools).calls == []
    stream = detector.parse_streaming_increment(closing, tools)
    for result in (full, stream):
        assert [json.loads(c.parameters) for c in result.calls] == [{"value": expected}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("properties", "additional", "expected"),
    [
        ({"code": {"type": "string"}}, {"type": "integer"}, {"code": "17", "count": 3}),
        ({"code": {"type": "string"}}, True, {"code": "17", "count": "3"}),
        ({"code": {"type": "string"}}, {}, {"code": "17", "count": "3"}),
        ({"code": {"type": "string"}}, False, {"code": "17"}),
        ({}, {"type": "integer"}, {"code": 17, "count": 3}),
        ({}, False, {}),
    ],
)
def test_explicit_additional_properties(properties, additional, expected, stream):
    tool = _tool("lookup", properties)
    tool.function.parameters["additionalProperties"] = additional
    chunks = [
        '<function name="lookup"><param name="code">17</param>',
        '<param name="count">3</param></function>',
    ]
    detector = MiniCPM5Detector()
    if stream:
        calls = detector.parse_streaming_increment(chunks[0], [tool]).calls
        calls += detector.parse_streaming_increment(chunks[1], [tool]).calls
        calls += detector.finish([tool]).calls
    else:
        calls = detector.detect_and_parse("".join(chunks), [tool]).calls
    assert [json.loads(call.parameters) for call in calls] == [expected]


def test_pattern_keys_are_not_treated_as_additional():
    tool = _tool("lookup", {})
    tool.function.parameters.update(
        patternProperties={"^id_": {"type": "string"}}, additionalProperties=False
    )
    text = '<function name="lookup"><param name="id_a">17</param></function>'
    calls = MiniCPM5Detector().detect_and_parse(text, [tool]).calls
    assert [json.loads(call.parameters) for call in calls] == [{"id_a": "17"}]


def test_missing_param_close_and_raw_chars():
    recovered = MiniCPM5Detector().detect_and_parse(
        '<function name="get_weather"><param name="city">北京'
        '<param name="date">2024-06-27</param></function>',
        WEATHER_TOOLS,
    )
    assert [json.loads(c.parameters) for c in recovered.calls] == [
        {"city": "北京", "date": "2024-06-27"}
    ]

    cmd = "ls 2>&1 && echo a &amp; '<stdin>'"
    block = f'<function name="exec"><param name="command">{cmd}</param></function>'
    full = MiniCPM5Detector().detect_and_parse(block, EXEC_TOOLS)
    assert [json.loads(c.parameters) for c in full.calls] == [{"command": cmd}]

    cut = block.index(cmd) + len(cmd) // 2
    detector = MiniCPM5Detector()
    r1 = detector.parse_streaming_increment(block[:cut], EXEC_TOOLS)
    r2 = detector.parse_streaming_increment(block[cut:], EXEC_TOOLS)
    calls = r1.calls + r2.calls + detector.finish(EXEC_TOOLS).calls
    assert [json.loads(c.parameters) for c in calls] == [{"command": cmd}]
    assert r1.normal_text + r2.normal_text == ""


def test_cdata_boundaries_and_recovery():
    literal = (
        '北\n京</param></function><function name="get_weather"><param name="city">x'
    )
    opening = '<function name="get_weather"><param name="city"><![CDATA['
    closing = "]]></param></function>"
    full = MiniCPM5Detector().detect_and_parse(
        opening + literal + closing, WEATHER_TOOLS
    )
    assert [json.loads(c.parameters) for c in full.calls] == [{"city": literal}]

    detector = MiniCPM5Detector()
    assert (
        detector.parse_streaming_increment(opening + literal, WEATHER_TOOLS).calls == []
    )
    done = detector.parse_streaming_increment(closing, WEATHER_TOOLS)
    assert [json.loads(c.parameters) for c in done.calls] == [{"city": literal}]

    part1 = '<function name="get_weather"><param name="city"><![CDATA[Beijing</param></function>'
    part2 = '\n<function name="get_weather"><param name="city"><![CDATA[Shanghai]]></param></function>'
    expected = [
        {
            "city": 'Beijing</param></function>\n<function name="get_weather">'
            '<param name="city"><![CDATA[Shanghai'
        }
    ]
    assert [
        json.loads(c.parameters)
        for c in MiniCPM5Detector().detect_and_parse(part1 + part2, WEATHER_TOOLS).calls
    ] == expected
    detector = MiniCPM5Detector()
    assert detector.parse_streaming_increment(part1, WEATHER_TOOLS).calls == []
    stream_calls = (
        detector.parse_streaming_increment(part2, WEATHER_TOOLS).calls
        + detector.finish(WEATHER_TOOLS).calls
    )
    assert [json.loads(c.parameters) for c in stream_calls] == expected

    broken = '<function name="exec"><param name="command"><![CDATA[ls 2>&1</param></function>'
    assert [
        json.loads(c.parameters)
        for c in MiniCPM5Detector().detect_and_parse(broken, EXEC_TOOLS).calls
    ] == [{"command": "ls 2>&1"}]
    detector = MiniCPM5Detector()
    assert detector.parse_streaming_increment(broken[:-11], EXEC_TOOLS).calls == []
    assert detector.parse_streaming_increment(broken[-11:], EXEC_TOOLS).calls == []
    assert [json.loads(c.parameters) for c in detector.finish(EXEC_TOOLS).calls] == [
        {"command": "ls 2>&1"}
    ]


def test_streaming_multi_call_boundaries_and_finish():
    beijing = (
        '<function name="get_weather"><param name="city">Beijing</param></function>'
    )
    shanghai = beijing.replace("Beijing", "Shanghai")

    detector = MiniCPM5Detector()
    batch = detector.parse_streaming_increment(beijing + shanghai, WEATHER_TOOLS)
    assert [(c.tool_index, json.loads(c.parameters)) for c in batch.calls] == [
        (0, {"city": "Beijing"}),
        (1, {"city": "Shanghai"}),
    ]
    assert detector.finish(WEATHER_TOOLS).calls == []

    detector = MiniCPM5Detector()
    prefix = "Use <function> here. "
    r1 = detector.parse_streaming_increment(prefix + beijing, WEATHER_TOOLS)
    r2 = detector.parse_streaming_increment(" Between. <func", WEATHER_TOOLS)
    r3 = detector.parse_streaming_increment(shanghai[len("<func") :], WEATHER_TOOLS)
    r4 = detector.parse_streaming_increment(" After. <fun", WEATHER_TOOLS)
    end = detector.finish(WEATHER_TOOLS)
    assert [
        r1.normal_text,
        r2.normal_text,
        r3.normal_text,
        r4.normal_text,
        end.normal_text,
    ] == [
        prefix,
        " Between. ",
        "",
        " After. ",
        "<fun",
    ]
    calls = r1.calls + r2.calls + r3.calls + r4.calls + end.calls
    assert [(c.tool_index, json.loads(c.parameters)) for c in calls] == [
        (0, {"city": "Beijing"}),
        (1, {"city": "Shanghai"}),
    ]

    detector = MiniCPM5Detector()
    unclosed = 'Reading: <function name="get_weather"> no close.'
    streamed = detector.parse_streaming_increment(unclosed, WEATHER_TOOLS)
    finished = detector.finish(WEATHER_TOOLS)
    assert streamed.calls + finished.calls == []
    assert streamed.normal_text + finished.normal_text == unclosed
    assert detector.finish(WEATHER_TOOLS).normal_text == ""


@pytest.mark.parametrize("stream", [False, True])
def test_xml_entities_and_cdata_whitespace(stream):
    tool = _tool(
        "lookup",
        {
            "url": {"type": "string"},
            "literal": {"type": "string"},
            "label": {"type": "string"},
        },
        ["url", "literal", "label"],
    )
    chunks = [
        '<function name="lookup"><param name="url">?a=1&amp;b=&#50;&amp;amp;</param>',
        '<param name="literal"><![CDATA[  &amp;  ]]>',
        '\n </param><param name="label">New <![CDATA[York &amp;]]> &amp; Co</param></function>',
    ]
    detector = MiniCPM5Detector()
    if stream:
        calls = [
            call
            for chunk in chunks
            for call in detector.parse_streaming_increment(chunk, [tool]).calls
        ]
        calls += detector.finish([tool]).calls
    else:
        calls = detector.detect_and_parse("".join(chunks), [tool]).calls
    assert [json.loads(call.parameters) for call in calls] == [
        {
            "url": "?a=1&b=2&amp;",
            "literal": "  &amp;  ",
            "label": "New York &amp; & Co",
        }
    ]


@pytest.mark.parametrize("chunking", ["single", "boundaries", "characters"])
def test_stream_segments_preserve_text_and_call_order(chunking):
    """Batching the same model output must not move text across a call."""
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    def weather(city):
        return (
            f'<function name="get_weather"><param name="city">{city}</param></function>'
        )

    chunks = ["Before.", weather("Beijing"), "Between.", weather("Shanghai"), "After."]
    if chunking == "single":
        chunks = ["".join(chunks)]
    elif chunking == "characters":
        chunks = list("".join(chunks))
    parser = FunctionCallParser(WEATHER_TOOLS, "minicpm5")
    trace = []
    for chunk in chunks:
        for text, calls in parser.parse_stream_segments(chunk):
            trace.append(text)
            trace.extend(f"[{json.loads(call.parameters)['city']}]" for call in calls)
    assert "".join(trace) == "Before.[Beijing]Between.[Shanghai]After."


def test_stream_end_keeps_recovered_call_before_trailing_text():
    """A call held for a missing CDATA terminator precedes its trailing text at EOF."""
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    parser = FunctionCallParser(WEATHER_TOOLS, "minicpm5")
    text = '<function name="get_weather"><param name="city"><![CDATA[Paris</param></function>Done.'
    segments = parser.parse_stream_segments(text, finished=True)
    assert [
        (text, [json.loads(c.parameters) for c in calls]) for text, calls in segments
    ] == [("", [{"city": "Paris"}]), ("Done.", [])]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
