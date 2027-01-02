import json
import logging

import pytest

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2, "base-a-test-cpu")
register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")


class DummyDetector(BaseFormatDetector):
    def has_tool_call(self, text: str) -> bool:
        return True

    def detect_and_parse(self, text: str, tools):
        action = json.loads(text)
        return StreamingParseResult(
            normal_text="", calls=self.parse_base_json(action, tools)
        )

    def structure_info(self):
        pass


def test_internlm_streaming_drops_unknown_tool_without_phantom_slot():
    """Dropped unknown calls emit no arguments at a tool index that never sent a name."""
    tools = [
        Tool(
            type="function",
            function=Function(
                name="get_weather",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            ),
        )
    ]
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "weather"}],
        tools=tools,
    )
    known = '<|action_start|> <|plugin|>\n{"name": "get_weather", "parameters": {"city": "Paris"}}<|action_end|>'
    unknown = '<|action_start|> <|plugin|>\n{"name": "unknown_tool", "parameters": {"city": "Rome"}}<|action_end|>'

    for text, expected_names in ((known + unknown, ["get_weather"]), (unknown, [])):
        for chunks in ([text], list(text)):
            parser = FunctionCallParser(tools=tools, tool_call_parser="interns1")
            items = []
            for chunk in chunks:
                _, emitted = parser.parse_stream_chunk(chunk)
                items.extend(emitted)
            _, emitted = parser.parse_stream_end()
            items.extend(emitted)

            deltas = [(item.tool_index, item.name, item.parameters) for item in items]
            flush = OpenAIServingChat._check_for_unstreamed_tool_args(
                None,
                parser,
                content={"meta_info": {"id": "chatcmpl-test"}},
                request=request,
                index=0,
                created=0,
            )
            if flush:
                delta = json.loads(flush[len("data: ") :])["choices"][0]["delta"]
                deltas.extend(
                    (
                        call["index"],
                        call["function"]["name"],
                        call["function"]["arguments"],
                    )
                    for call in delta["tool_calls"]
                )

            named_indices = set()
            args_by_index = {}
            for index, name, parameters in deltas:
                if name is not None:
                    named_indices.add(index)
                if parameters:
                    assert index in named_indices, (index, name, parameters)
                args_by_index[index] = args_by_index.get(index, "") + parameters
            assert sorted(args_by_index) == list(range(len(expected_names)))
            assert [name for _, name, _ in deltas if name is not None] == expected_names
            for index in range(len(expected_names)):
                assert json.loads(args_by_index[index]) == {"city": "Paris"}


def test_unknown_tool_name_dropped_default(caplog):
    """Test that unknown tools are dropped by default (legacy behavior)."""
    with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
        tools = [
            Tool(
                function=Function(
                    name="get_weather", parameters={"type": "object", "properties": {}}
                )
            )
        ]
        detector = DummyDetector()
        with caplog.at_level(
            logging.WARNING, logger="sglang.srt.function_call.base_format_detector"
        ):
            result = detector.detect_and_parse(
                '{"name":"unknown_tool","parameters":{"city":"Paris"}}', tools
            )
        assert any(
            "Model attempted to call undefined function: unknown_tool" in m
            for m in caplog.messages
        )
        assert len(result.calls) == 0  # dropped in default mode


def test_unknown_tool_name_forwarded(caplog):
    """Test that unknown tools are forwarded when env var is True."""
    with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
        tools = [
            Tool(
                function=Function(
                    name="get_weather", parameters={"type": "object", "properties": {}}
                )
            )
        ]
        detector = DummyDetector()
        with caplog.at_level(
            logging.WARNING, logger="sglang.srt.function_call.base_format_detector"
        ):
            result = detector.detect_and_parse(
                '{"name":"unknown_tool","parameters":{"city":"Paris"}}', tools
            )
        assert any(
            "Model attempted to call undefined function: unknown_tool" in m
            for m in caplog.messages
        )
        assert len(result.calls) == 1
        assert result.calls[0].name == "unknown_tool"
        assert result.calls[0].tool_index == -1
        assert json.loads(result.calls[0].parameters)["city"] == "Paris"


def test_internlm_forwards_unknown_tool_and_keeps_known_calls():
    """With forwarding on, an unknown InternLM call is forwarded with index -1
    and the known calls of the same message are still returned."""
    tools = [
        Tool(
            function=Function(
                name="get_weather", parameters={"type": "object", "properties": {}}
            )
        )
    ]
    text = (
        'Checking.<|action_start|> <|plugin|>\n{"name": "get_weather", '
        '"parameters": {"city": "Paris"}}<|action_end|>'
        '<|action_start|> <|plugin|>\n{"name": "unknown_tool", '
        '"parameters": {"city": "Rome"}}<|action_end|>'
    )
    with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
        result = InternlmDetector().detect_and_parse(text, tools)

    assert result.normal_text == "Checking."
    assert [(c.name, c.tool_index) for c in result.calls] == [
        ("get_weather", 0),
        ("unknown_tool", -1),
    ]
    assert json.loads(result.calls[1].parameters) == {"city": "Rome"}


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
