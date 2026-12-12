import json
import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_tool(name: str) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description=f"{name} tool",
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
            },
        ),
    )


def _call_block(tool: str, index: int, args: dict[str, tuple[str, str]]) -> str:
    parts = [f'<|open|>call tool="{tool}" index="{index}"<|sep|>']
    for key, (arg_type, value) in args.items():
        parts.append(
            f'<|open|>argument key="{key}" type="{arg_type}"<|sep|>'
            f"{value}<|close|>argument<|sep|>"
        )
    parts.append("<|close|>call<|sep|>")
    return "".join(parts)


def _chunks(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


def _stream(
    detector: KimiK3Detector, chunks: list[str], tools: list[Tool]
) -> tuple[str, list[ToolCallItem]]:
    text = ""
    calls = []
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk, tools)
        text += result.normal_text
        calls.extend(result.calls)
    return text, calls


def test_detect_and_parse_single_call() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        f"{RESPONSE_OPEN}Let me run it.{RESPONSE_CLOSE}{TOOLS_OPEN}"
        + _call_block(
            "python",
            1,
            {"code": ("string", "print(1)"), "opts": ("object", '{"a": 1}')},
        )
        + TOOLS_CLOSE
    )
    result = detector.detect_and_parse(text, tools)
    assert result.normal_text == "Let me run it."
    assert len(result.calls) == 1
    assert result.calls[0].name == "python"
    assert json.loads(result.calls[0].parameters) == {
        "code": "print(1)",
        "opts": {"a": 1},
    }


def test_detect_and_parse_multiple_calls() -> None:
    detector = KimiK3Detector()
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, {"code": ("string", "a")})
        + _call_block("python", 2, {"code": ("string", "b")})
        + TOOLS_CLOSE
    )
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert [call.tool_index for call in result.calls] == [0, 1]
    assert json.loads(result.calls[1].parameters) == {"code": "b"}


def test_detect_and_parse_unclosed_tools_section() -> None:
    detector = KimiK3Detector()
    text = TOOLS_OPEN + _call_block("python", 1, {"code": ("string", "x")})
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert len(result.calls) == 1
    assert json.loads(result.calls[0].parameters) == {"code": "x"}


def test_attr_unescaping_and_raw_string_args() -> None:
    detector = KimiK3Detector()
    text = (
        f"{TOOLS_OPEN}"
        '<|open|>call tool="a&amp;b" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>'
        "say &quot;hi&quot;<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        f"{TOOLS_CLOSE}"
    )
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert result.calls[0].name == "a&b"
    assert json.loads(result.calls[0].parameters) == {"q": "say &quot;hi&quot;"}


def test_streaming_two_calls() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, {"code": ("string", "a")})
        + _call_block("python", 2, {"code": ("string", "b")})
        + TOOLS_CLOSE
    )
    _, calls = _stream(detector, _chunks(text, 7), tools)
    assert [call.tool_index for call in calls if call.name] == [0, 1]
    assert [
        json.loads("".join(c.parameters for c in calls if c.tool_index == i))
        for i in (0, 1)
    ] == [
        {"code": "a"},
        {"code": "b"},
    ]


def test_stream_end_reports_truncated_tools_section(caplog) -> None:
    """A tools section cut off before its closing tag used to vanish at
    end-of-stream: no call, no text, no log. It must at least be reported."""
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    truncated = TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
    text, calls = _stream(detector, _chunks(truncated, 7), tools)
    assert [c.name for c in calls] == ["python"]
    assert detector.incomplete_tool_call_indices == {0}
    with caplog.at_level("WARNING", logger="sglang.srt.function_call.kimik3_detector"):
        result = detector.finish(tools)
    assert result.calls == []
    assert TOOLS_OPEN not in (result.normal_text or "")
    assert "no complete tool call" in caplog.text


def test_stream_end_releases_held_back_text() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text, _ = _stream(detector, ["all done", "<"], tools)
    assert text == "all done"
    result = detector.finish(tools)
    assert text + (result.normal_text or "") == "all done<"


@pytest.mark.parametrize("size", [1, 7, 23, 4096])
def test_streamed_arguments_match_non_streaming(size):
    args = {
        'a"&b': ("string", '中文 "quote" \\ path\n' * 100),
        "empty": ("string", ""),
        "obj": ("object", '{"a": [1, true, null]}'),
        "bad": ("number", "not JSON"),
    }
    # Escape the attribute independently of the raw string value.
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, args).replace('key="a"&b"', 'key="a&quot;&amp;b"')
        + _call_block("python", 2, {})
        + TOOLS_CLOSE
    )
    detector = KimiK3Detector()
    _, calls = _stream(detector, _chunks(text, size), [_make_tool("python")])
    expected = detector.detect_and_parse(text, []).calls
    assert [c.name for c in calls if c.name] == ["python", "python"]
    for i in (0, 1):
        actual = "".join(c.parameters for c in calls if c.tool_index == i)
        assert json.loads(actual) == json.loads(expected[i].parameters)
        assert actual == detector.streamed_args_for_tool[i]
    assert detector.incomplete_tool_call_indices == set()


def test_arguments_are_emitted_before_argument_and_call_close():
    detector = KimiK3Detector()
    prefix = (
        TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
        '<|open|>argument key="code" type="string"<|sep|>'
    )
    first = detector.parse_streaming_increment(prefix + "first", [])
    second = detector.parse_streaming_increment("second", [])
    assert "first" in "".join(c.parameters for c in first.calls)
    assert "second" in "".join(c.parameters for c in second.calls)
    assert detector.incomplete_tool_call_indices == {0}
    assert all(c.name is None for c in second.calls)


def test_nameless_call_is_skipped_like_non_streaming():
    text = (
        TOOLS_OPEN
        + _call_block("", 1, {"x": ("string", "a")})
        + _call_block("python", 2, {"y": ("string", "b")})
        + TOOLS_CLOSE
    )
    detector = KimiK3Detector()
    _, calls = _stream(detector, _chunks(text, 5), [_make_tool("python")])
    expected = detector.detect_and_parse(text, []).calls
    assert [c.name for c in calls if c.name] == [c.name for c in expected]
    actual = "".join(c.parameters for c in calls)
    assert json.loads(actual) == json.loads(expected[0].parameters)


def test_detect_and_parse_tracks_incomplete_tool_calls() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("write_note")]

    truncated = (
        TOOLS_OPEN
        + '<|open|>call tool="write_note" index="1"<|sep|>'
        + '<|open|>argument key="text" type="string"<|sep|>alpha '
    )
    result = detector.detect_and_parse(truncated, tools)
    assert result.calls == []
    assert detector.incomplete_tool_call_indices == {0}

    mixed = (
        TOOLS_OPEN
        + _call_block("write_note", 1, {"text": ("string", "ok")})
        + '<|open|>call tool="write_note" index="2"<|sep|>'
        + '<|open|>argument key="text" type="string"<|sep|>partial '
    )
    mixed_result = detector.detect_and_parse(mixed, tools)
    assert len(mixed_result.calls) == 1
    assert detector.incomplete_tool_call_indices == {1}

    complete = (
        TOOLS_OPEN
        + _call_block("write_note", 1, {"text": ("string", "ok")})
        + TOOLS_CLOSE
    )
    complete_result = detector.detect_and_parse(complete, tools)
    assert len(complete_result.calls) == 1
    assert detector.incomplete_tool_call_indices == set()


@pytest.mark.parametrize("size", [1, 7, 4096])
@pytest.mark.parametrize(
    "trailing",
    ['<|open|>call tool="write_note" index="2"', "<|open|>", "<|open|>ca"],
)
def test_complete_first_call_with_truncated_second_header_parity(
    size: int, trailing: str
) -> None:
    """A complete first call followed by a second call header or partial opener
    must flag index 1 as incomplete in both streaming and unary."""
    tools = [_make_tool("ping"), _make_tool("write_note")]
    text = TOOLS_OPEN + _call_block("ping", 1, {}) + trailing

    unary_detector = KimiK3Detector()
    unary_result = unary_detector.detect_and_parse(text, tools)
    assert len(unary_result.calls) == 1
    assert unary_detector.incomplete_tool_call_indices == {1}

    stream_detector = KimiK3Detector()
    _, streamed_calls = _stream(stream_detector, _chunks(text, size), tools)
    stream_detector.finish(tools)
    assert [c.name for c in streamed_calls if c.name] == ["ping"]
    assert stream_detector.incomplete_tool_call_indices == {1}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
