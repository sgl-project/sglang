import json
import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.minicpm5_detector import MiniCPM5Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(1.0, "base-a-test-cpu")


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
        ({"anyOf": [{"const": 0}, {"type": "integer", "minimum": 1}]}, "5", 5),
        ({"oneOf": [{"enum": ["auto"]}, {"type": "integer"}]}, "5", 5),
        (
            {"type": ["array", "object"], "allOf": [{"items": {}}, {"properties": {}}]},
            "[5]",
            [5],
        ),
        ({"allOf": [{"items": {}}]}, "5", 5),
        ({"type": "string"}, "[1,2,3]", "[1,2,3]"),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "5", "5"),
        ({"type": ["string", "null"]}, "5", "5"),
        ({"type": ["integer", "string"], "pattern": "^auto$"}, "5", 5),
        ({"type": ["integer", "string"], "pattern": "^auto$"}, "auto", "auto"),
        ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "true", True),
        ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
        ({"items": {"type": "integer"}}, "[1,2]", [1, 2]),
        ({"anyOf": [{"items": {}}, {"type": "null"}]}, "[5]", [5]),
        ({"anyOf": [{"items": {}}, {"type": "null"}]}, "null", None),
        ({"oneOf": [{"const": None}, {"properties": {}}]}, '{"n":5}', {"n": 5}),
        ({"anyOf": [{"items": {}}, {"type": "string"}]}, "[5]", "[5]"),
        ({"anyOf": [{"items": {}}, {"const": "auto"}]}, "[5]", [5]),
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
def test_xml_argument_boundaries_and_local_refs(stream):
    """XML entities, CDATA whitespace, and referenced types survive parsing."""
    tool = _tool(
        "lookup",
        {
            "url": {"type": "string"},
            "literal": {"type": "string"},
            "location": {"$ref": "#/$defs/city%20record"},
            "code": {"oneOf": [{"$ref": "#Code"}, {"type": "null"}]},
            "label": {"type": "string"},
            "hours": {"$ref": "#/$defs/note", "items": {"type": "integer"}},
        },
        ["url", "literal", "location", "code"],
    )
    tool.function.parameters["$defs"] = {
        "city record": {"type": "object"},
        "code": {"$anchor": "Code", "type": "string"},
        "note": {"description": "Local forecast"},
    }
    chunks = [
        '<function name="lookup"><param name="url">?a=1&amp;b=&#50;&amp;amp;</param>',
        '<param name="literal"><![CDATA[  &amp;  ]]>',
        '\n </param><param name="location">{"city":"Paris"}</param>',
        '<param name="code">123</param>',
        '<param name="label">New <![CDATA[York &amp;]]> &amp; Co</param>',
        '<param name="hours">[2,3]</param></function>',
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
            "location": {"city": "Paris"},
            "code": "123",
            "label": "New York &amp; & Co",
            "hours": [2, 3],
        }
    ]


def test_same_anchor_in_nested_schema_resource():
    """A fragment in a nested resource uses that resource's definition."""
    tool = _tool(
        "lookup",
        {
            "outer": {"$ref": "#Code"},
            "values": {
                "$id": "values/",
                "$defs": {"code": {"$anchor": "Code", "items": {"type": "integer"}}},
                "$ref": "#Code",
            },
            "inner": {
                "$id": "regions/",
                "$defs": {"code": {"$anchor": "Code", "type": "integer"}},
                "allOf": [{"$ref": "#Code"}],
            },
        },
    )
    tool.function.parameters.update(
        {
            "$id": "https://example.org/tools/lookup",
            "$defs": {"code": {"$anchor": "Code", "type": "string"}},
        }
    )
    chunks = [
        '<function name="lookup"><param name="outer">7</param>',
        '<param name="inner">7</param>',
        '<param name="values">[5]</param></function>',
    ]
    full = MiniCPM5Detector().detect_and_parse("".join(chunks), [tool]).calls
    detector = MiniCPM5Detector()
    stream = [
        call
        for chunk in chunks
        for call in detector.parse_streaming_increment(chunk, [tool]).calls
    ]
    for calls in (full, stream):
        assert [json.loads(c.parameters) for c in calls] == [
            {"outer": "7", "inner": 7, "values": [5]}
        ]


def test_required_fields_in_referenced_parameters():
    """A referenced object and its local constraints both contribute required fields."""
    tool = _tool("weather", {})
    tool.function.parameters = {
        "$ref": "#/$defs/Weather",
        "required": ["days"],
        "$defs": {
            "Weather": {
                "allOf": [
                    {"properties": {"city": {"type": "string"}}, "required": ["city"]},
                    {"properties": {"days": {"type": "integer"}}},
                ]
            }
        },
    }
    detector = MiniCPM5Detector()
    days = '<param name="days">5</param>'
    missing_city = f'<function name="weather">{days}</function>'
    assert detector.detect_and_parse(missing_city, [tool]).calls == []
    only_city = '<function name="weather"><param name="city">Paris</param></function>'
    assert detector.detect_and_parse(only_city, [tool]).calls == []
    xml = f'<function name="weather"><param name="city">Paris</param>{days}</function>'
    calls = detector.detect_and_parse(xml, [tool]).calls
    assert [json.loads(c.parameters) for c in calls] == [{"city": "Paris", "days": 5}]


@pytest.mark.parametrize(
    ("definition", "sibling", "params", "expected"),
    [
        (
            {"properties": {"limit": {"type": "integer"}}},
            {"required": ["id"]},
            {"id": "007", "extra": "ignored"},
            {"id": "007"},
        ),
        (
            {"properties": {"count": {"description": "Number of rows"}}},
            {"allOf": [{"properties": {"count": {"type": "integer"}}}]},
            {"count": "5"},
            {"count": 5},
        ),
        (
            {"properties": {"code": {"type": ["integer", "string"]}}},
            {"allOf": [{"properties": {"code": {"type": "string"}}}]},
            {"code": "5"},
            {"code": "5"},
        ),
    ],
)
def test_composed_parameter_fields(definition, sibling, params, expected):
    """A required name or a second declaration of a field survives a root reference."""
    tool = _tool("lookup", {})
    tool.function.parameters = {
        "$defs": {"base": definition},
        "$ref": "#/$defs/base",
        **sibling,
    }
    args = "".join(
        f'<param name="{key}">{value}</param>' for key, value in params.items()
    )
    xml = f'<function name="lookup">{args}</function>'
    full = MiniCPM5Detector().detect_and_parse(xml, [tool])
    stream = MiniCPM5Detector().parse_streaming_increment(xml, [tool])
    for result in (full, stream):
        assert [json.loads(c.parameters) for c in result.calls] == [expected]


@pytest.mark.parametrize(
    ("tag", "raw"),
    [(True, "True"), (False, "False"), (None, "None"), (16, "0x10")],
)
def test_object_choice_uses_parameter_decoding(tag, raw):
    """A discriminator accepted by the value decoder must select the same branch."""
    tool = _tool("lookup", {})
    tool.function.parameters = {
        "oneOf": [
            {"properties": {"enabled": {"const": tag}}, "required": ["enabled"]},
            {"properties": {"message": {"type": "string"}}, "required": ["message"]},
        ]
    }
    start = '<function name="lookup"><param name="enabled">'
    end = "</param></function>"
    full = MiniCPM5Detector().detect_and_parse(start + raw + end, [tool])
    detector = MiniCPM5Detector()
    calls = [
        call
        for chunk in (start, raw, end)
        for call in detector.parse_streaming_increment(chunk, [tool]).calls
    ] + detector.finish([tool]).calls
    for result in (full.calls, calls):
        assert [json.loads(c.parameters) for c in result] == [{"enabled": tag}]
        assert type(json.loads(result[0].parameters)["enabled"]) is type(tag)


@pytest.mark.parametrize("typed", [False, True])
def test_count_with_alias(typed):
    properties = {"kind": {}, "value": {}, "alias": {"type": "string"}}
    alternatives = []
    for kind, value_type in (("count", "integer"), ("code", "string")):
        fields = {"kind": {"const": kind}}
        if typed:
            fields["value"] = {"type": value_type}
        alternatives.append({"properties": fields, "required": ["kind", "value"]})
    tool = _tool("lookup", properties)
    tool.function.parameters.update(
        {
            "oneOf": alternatives,
            "anyOf": [
                {"properties": {"kind": {"type": "integer"}}, "required": ["kind"]},
                {"properties": {"alias": {"type": "string"}}, "required": ["alias"]},
            ],
        }
    )
    parts = [
        '<function name="lookup"><param name="kind">count</param>',
        '<param name="value">5</param><param name="alias">work</param></function>',
    ]
    _check_full_and_stream(
        tool, parts, [{"kind": "count", "value": 5 if typed else "5", "alias": "work"}]
    )


def _check_full_and_stream(tool, chunks, expected):
    full = MiniCPM5Detector().detect_and_parse("".join(chunks), [tool]).calls
    detector = MiniCPM5Detector()
    stream = [
        c
        for part in chunks
        for c in detector.parse_streaming_increment(part, [tool]).calls
    ]
    stream.extend(detector.finish([tool]).calls)
    for calls in (full, stream):
        assert [json.loads(c.parameters) for c in calls] == expected


@pytest.mark.parametrize(
    ("target", "expected"), [({}, "[1,2]"), ({"items": {"type": "integer"}}, [1, 2])]
)
def test_field_ref_coercion(target, expected):
    tool = _tool("lookup", {"value": {"$ref": "#/$defs/Value"}})
    tool.function.parameters["$defs"] = {"Value": target}
    _check_full_and_stream(
        tool,
        ['<function name="lookup"><param name="value">', "[1,2]</param></function>"],
        [{"value": expected}],
    )


def test_lookup_with_conflicting_sibling_types_uses_main_coercion():
    tool = _tool("lookup", {"kind": {"type": "integer"}, "value": {}})
    tool.function.parameters["oneOf"] = [
        {"properties": {"kind": {"const": 1}, "value": {"type": "string"}}},
        {"properties": {"kind": {"enum": [0, "1"]}, "value": {"type": "integer"}}},
    ]
    _check_full_and_stream(
        tool,
        [
            '<function name="lookup"><param name="value">5</param>',
            '<param name="kind">1</param></function>',
        ],
        [{"kind": 1, "value": 5}],
    )


@pytest.mark.parametrize("kind", ["count", "code"])
def test_mixed_type_uses_main_coercion_for_both_tags(kind):
    tool = _tool(
        "lookup", {"kind": {"type": "string"}, "value": {"type": ["string", "integer"]}}
    )
    tool.function.parameters["oneOf"] = [
        {"properties": {"kind": {"const": tag}, "value": {"type": value_type}}}
        for tag, value_type in (("count", "integer"), ("code", "string"))
    ]
    _check_full_and_stream(
        tool,
        [
            f'<function name="lookup"><param name="kind">{kind}</param>',
            '<param name="value">5</param></function>',
        ],
        [{"kind": kind, "value": 5}],
    )


def test_optional_allof_field_alongside_root_properties():
    tool = _tool("lookup", {"query": {"type": "string"}})
    tool.function.parameters["allOf"] = [{"properties": {"limit": {"type": "integer"}}}]
    _check_full_and_stream(
        tool,
        [
            '<function name="lookup"><param name="query">weather</param>',
            '<param name="limit">5</param></function>',
        ],
        [{"query": "weather", "limit": 5}],
    )


def test_shared_integer_field_validation(monkeypatch):
    from jsonschema import Draft202012Validator

    tool = _tool(
        "lookup",
        {
            "quantity": {
                "allOf": [
                    {"$ref": "#/$defs/quantity", "minimum": 1},
                    {"$ref": "#/$defs/quantity", "maximum": 10},
                ]
            }
        },
    )
    tool.function.parameters["$defs"] = {"quantity": {"type": "integer"}}
    visits = []
    descend = Draft202012Validator.descend

    def count_shared_field(validator, instance, schema, *args, **kwargs):
        if schema is tool.function.parameters["$defs"]["quantity"]:
            visits.append(instance)
        return descend(validator, instance, schema, *args, **kwargs)

    monkeypatch.setattr(Draft202012Validator, "descend", count_shared_field)
    _check_full_and_stream(
        tool,
        ['<function name="lookup"><param name="quantity">', "5</param></function>"],
        [{"quantity": 5}],
    )
    # Each parse may validate the shared field at most once for the decoded value.
    assert visits.count(5) <= 2


def test_branch_only_required_argument_is_not_silently_removed():
    tool = _tool("lookup", {"kind": {"type": "string"}})
    tool.function.parameters["oneOf"] = [
        {
            "properties": {"kind": {"const": name}, name: {"type": "string"}},
            "required": [name],
        }
        for name in ("city", "date")
    ]
    _check_full_and_stream(
        tool,
        [
            '<function name="lookup"><param name="kind">city</param>',
            '<param name="city">Beijing</param></function>',
        ],
        [],
    )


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
