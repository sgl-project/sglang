import json
import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function={
            "name": "echo",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
    )
]


def stream(chunks):
    parser = FunctionCallParser(TOOLS, "qwen")
    text, calls = [], []
    for chunk in chunks:
        normal, updates = parser.parse_stream_chunk(chunk)
        text.append(normal)
        calls.extend(updates)
    normal, updates = parser.parse_stream_end()
    text.append(normal)
    calls.extend(updates)
    return "".join(text), calls


def chunkings(text):
    for size in (1, 2, 3, len(text)):
        yield [text[i : i + size] for i in range(0, len(text), size)]
    for split in range(1, len(text)):
        yield [text[:split], text[split:]]


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("space", ["", "\n"])
@pytest.mark.parametrize("prefix", ["", "Use `<tool_call>` to start the call. "])
def test_quoted_closing_tag_is_argument_data(space, prefix, array):
    arguments = {"text": "literal </tool_call> and <tool_call>"}
    item = {"name": "echo", "arguments": arguments}
    payload = json.dumps([item] if array else item)
    text = prefix + "<tool_call>" + space + payload + space + "</tool_call>"
    result = Qwen25Detector().detect_and_parse(text, TOOLS)
    assert result.normal_text == prefix
    assert len(result.calls) == 1
    assert result.calls[0].name == "echo"
    assert json.loads(result.calls[0].parameters) == arguments
    for chunks in chunkings(text):
        normal, calls = stream(chunks)
        assert normal == prefix, chunks
        assert [call.name for call in calls if call.name] == ["echo"], chunks
        assert json.loads("".join(call.parameters for call in calls)) == arguments


@pytest.mark.parametrize(
    "text",
    [
        "Use `<tool_call>` to start the call.",
        "Use <tool_call>\nfollowed by JSON.",
        "An unfinished <tool_call>",
        "An unfinished <tool_call>\n",
        '<tool_call>{"name":',
        "<tool_call>{invalid}</tool_call>",
        '<tool_call>{"other":"value"}</tool_call>',
        "<tool_call>[1]</tool_call>",
        "An ordinary closing </tool_call> tag.",
    ],
)
def test_prose_and_incomplete_blocks_are_preserved(text):
    result = Qwen25Detector().detect_and_parse(text, TOOLS)
    assert result.normal_text == text
    assert not result.calls
    for chunks in chunkings(text):
        normal, calls = stream(chunks)
        assert normal == text, chunks
        assert not calls, chunks


def test_arguments_stream_before_the_closing_tag():
    parser = FunctionCallParser(TOOLS, "qwen")
    normal, calls = parser.parse_stream_chunk(
        '<tool_call>{"name":"echo","arguments":{"text":"hello'
    )
    assert not normal
    assert [call.name for call in calls if call.name] == ["echo"]
    normal, updates = parser.parse_stream_chunk(' world"}}')
    assert not normal
    calls.extend(updates)
    assert json.loads("".join(call.parameters for call in calls)) == {
        "text": "hello world"
    }
    assert parser.parse_stream_chunk("</tool_call>") == ("", [])
    assert parser.parse_stream_end() == ("", [])


def test_unclosed_complete_payload_is_not_lost_at_eos():
    text = '<tool_call>{"name":"echo","arguments":{"text":"hello"}}'
    assert Qwen25Detector().detect_and_parse(text, TOOLS).normal_text == text
    for chunks in chunkings(text):
        assert stream(chunks)[0] == text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
