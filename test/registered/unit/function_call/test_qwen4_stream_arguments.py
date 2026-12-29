"""Qwen4Detector with SGLANG_QWEN4_STREAM_TOOL_ARGS=1: a call's arguments are
sent while they are generated, and the fragments join to exactly the call the
whole output decodes to."""

import json
import random

import pytest
from test_qwen4_detector import (
    OUTPUTS,
    TOOLS,
    _call,
    _chunkings,
    _non_stream,
    _stream,
    _tool,
)

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def stream_arguments(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN4_STREAM_TOOL_ARGS", "*")


def _fragments(text: str, cuts: list[int], tools=TOOLS):
    """Every call item as (chunk number, tool index, name, arguments fragment);
    the stream-end flush is chunk len(pieces)."""
    parser = FunctionCallParser(tools, "qwen4")
    pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
    items, normal_text = [], ""
    for number, piece in enumerate([*pieces, None]):
        chunk_text, calls = (
            parser.parse_stream_end()
            if piece is None
            else parser.parse_stream_chunk(piece)
        )
        normal_text += chunk_text
        items += [(number, c.tool_index, c.name, c.parameters) for c in calls]
    return parser, normal_text, items


VALID = [case for case, (_, _, _, dropped) in OUTPUTS.items() if dropped is None]
REJECTED = [case for case in OUTPUTS if case not in VALID]


@pytest.mark.parametrize("case", VALID)
def test_valid_output_streams_to_the_same_calls(case):
    text = OUTPUTS[case][0]
    expected = _non_stream(text)
    for cuts in _chunkings(text):
        assert _stream(text, cuts) == expected, cuts


@pytest.mark.parametrize("case", REJECTED)
def test_rejected_output_fails_as_it_always_has(case):
    """The block a whole output drops still completes no call and reports the
    same error; only the name and certain fragments went out before."""
    text, normal_text, calls, dropped = OUTPUTS[case]
    for cuts in _chunkings(text):
        parser, streamed_text, _ = _fragments(text, cuts)
        error = parser.detector.parse_error
        assert streamed_text == normal_text, cuts
        assert (error.error_type if error else None) == dropped, cuts
        completed = [
            (c["name"], c["arguments"]) for c in parser.detector.prev_tool_call_arr
        ]
        assert completed == [(name, args) for name, args in calls], cuts


def test_name_first_then_value_while_it_is_written():
    content = 'line one\nsays "hi" \\ there\n' * 20
    text = _call("write_file", path="/tmp/a.txt", content=content)
    close = text.index("\n</parameter>", text.index("<parameter=content>"))
    _, _, items = _fragments(text, list(range(1, len(text))))
    assert items[0][2] == "write_file" and items[0][3] == ""
    assert all(name is None for _, _, name, _ in items[1:])
    before_close = [i for i in items[1:] if i[0] < close]
    # The value reaches the client line by line, long before its closing line.
    assert len(before_close) > 20
    assert json.loads("".join(i[3] for i in items)) == {
        "path": "/tmp/a.txt",
        "content": content,
    }


def test_non_string_value_is_sent_once_closed():
    text = _call("get_forecast", city="Paris", days="12345")
    days_close = text.index("\n</parameter>", text.index("<parameter=days>"))
    _, _, items = _fragments(text, list(range(1, len(text))))
    sent = ""
    for number, _, _, fragment in items:
        sent += fragment
        if number <= days_close:
            assert '"days"' not in sent
    assert json.loads(sent) == {"city": "Paris", "days": 12345}


def test_whole_output_still_answers_with_whole_calls():
    text = _call("write_file", path="a", content="x\ny") + _call("ping")
    parser = FunctionCallParser(TOOLS, "qwen4")
    _, calls = parser.parse_non_stream(text)
    assert [(c.name, json.loads(c.parameters)) for c in calls] == [
        ("write_file", {"path": "a", "content": "x\ny"}),
        ("ping", {}),
    ]


def test_switch_off_sends_calls_whole(monkeypatch):
    monkeypatch.delenv("SGLANG_QWEN4_STREAM_TOOL_ARGS")
    text = _call("write_file", path="a", content="x" * 50)
    _, _, items = _fragments(text, list(range(1, len(text))))
    assert len(items) == 1 and items[0][2] == "write_file"


def test_only_listed_tools_stream(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN4_STREAM_TOOL_ARGS", " answer_directly , other")
    text = _call("write_file", path="a", content="x" * 50)
    _, _, items = _fragments(text, list(range(1, len(text))))
    assert len(items) == 1 and items[0][2] == "write_file"


def test_unlisted_call_cut_off_sends_nothing(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN4_STREAM_TOOL_ARGS", "answer_directly")
    text = _call("write_file", path="a", content="x" * 50)
    cut = text[: text.index("x" * 20)]
    _, _, items = _fragments(cut, list(range(1, len(cut))))
    assert items == []


# Every kind of schema the decoder treats differently, so the fragments sent
# before a value closes are checked against each decoding.
ANSWER = _tool("answer_directly", {"answer": {"type": "string"}}, required=["answer"])

RANDOM_TOOLS = [
    *TOOLS,
    _tool(
        "mixed",
        {
            "text": {"type": "string"},
            "n": {"type": "integer"},
            "x": {"type": "number"},
            "flag": {"type": "boolean"},
            "obj": {"type": "object"},
            "arr": {"type": "array"},
            "maybe": {"type": ["string", "null"]},
            "pick": {"enum": ["a", "b", 3]},
            "free": {},
        },
    ),
    ANSWER,
]

# Pieces a value is made of: markup the detector reads, JSON escapes, wide
# characters, and the starts of tag lines.
ATOMS = [
    "a", "Hi", " ", "\t", '"', "\\", "\\n", "/", "é", "日本", "😀", "\x01",
    "\n", "\n\n", "<", ">", "</", "</param", "</parameter", "</parameter>x",
    "<parameter=", "<parameter=s>", "<parameter=content>", "</function>",
    "<tool_call>", "{", "}", "[1, 2]", "null", "true", "12", "-3.5",
]  # fmt: skip


def _value(rng: random.Random, schema: dict) -> str:
    kind = rng.random()
    if schema.get("type") in ("integer", "number") and kind < 0.7:
        return str(rng.choice([0, 7, -12, 3.25, 1e3]))
    if schema.get("type") == "boolean" and kind < 0.7:
        return rng.choice(["true", "false", "True"])
    if schema.get("type") in ("object", "array") and kind < 0.7:
        return rng.choice(['{"a": [1, "x"]}', "[1, 2, 3]", '{"k": "v\\n"}'])
    text = "".join(rng.choice(ATOMS) for _ in range(rng.randint(0, 12)))
    # A line that is exactly </parameter> ends a value in any reading.
    return "\n".join(
        "x" + line if line.rstrip("\r") == "</parameter>" else line
        for line in text.split("\n")
    )


def _random_output(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(1, 3)):
        if rng.random() < 0.3:
            parts.append(rng.choice(["Sure. ", "\n", "ok\n\n"]))
        tool = rng.choice(RANDOM_TOOLS).function
        properties = tool.parameters.get("properties", {})
        keys = rng.sample(sorted(properties), rng.randint(0, len(properties)))
        parts.append(
            _call(tool.name, **{key: _value(rng, properties[key]) for key in keys})
        )
    text = "".join(parts)
    return text.replace("\n", "\r\n") if rng.random() < 0.15 else text


def _random_cuts(rng: random.Random, size: int) -> list[int]:
    step = rng.choice([1, 2, 3, 5, 8, 40])
    cuts, at = [], 0
    while True:
        at += rng.randint(1, step)
        if at >= size:
            return cuts
        cuts.append(at)


@pytest.mark.parametrize("seed", range(40))
def test_random_outputs_stream_to_the_whole_decoding(seed):
    rng = random.Random(seed)
    for _ in range(100):
        text = _random_output(rng)
        expected = _non_stream(text, RANDOM_TOOLS)
        for _ in range(3):
            cuts = _random_cuts(rng, len(text))
            if expected[2] is None:
                assert _stream(text, cuts, RANDOM_TOOLS) == expected, (text, cuts)
            else:
                parser, normal_text, _ = _fragments(text, cuts, RANDOM_TOOLS)
                assert normal_text == expected[0], (text, cuts)
                assert parser.detector.parse_error.error_type == expected[2]


def test_listed_tool_streams_among_unlisted(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN4_STREAM_TOOL_ARGS", "answer_directly")
    tools = [*TOOLS, ANSWER]
    text = _call("write_file", path="a", content="y") + _call(
        "answer_directly", answer="z" * 40
    )
    _, _, items = _fragments(text, list(range(1, len(text))), tools)
    write = [i for i in items if i[1] == 0]
    answer = [i for i in items if i[1] == 1]
    assert len(write) == 1 and write[0][2] == "write_file"
    assert answer[0][2] == "answer_directly" and len(answer) > 20
    assert json.loads("".join(i[3] for i in answer)) == {"answer": "z" * 40}
