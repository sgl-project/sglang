import json
import logging

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
from sglang.srt.runtime_context import get_context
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
            "Model attempted to call undefined function: <redacted len=12>" in m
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
            "Model attempted to call undefined function: <redacted len=12>" in m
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


@pytest.mark.parametrize("flag", [False, True])
def test_parser_log_redaction_follows_flag(caplog, flag):
    canary = "canary_secret_payload"
    tools = [
        Tool(
            function=Function(
                name="get_weather", parameters={"type": "object", "properties": {}}
            )
        )
    ]
    detector = Qwen25Detector()
    with (
        get_context().override_server_args(log_request_content_on_error=flag),
        caplog.at_level(
            logging.WARNING, logger="sglang.srt.function_call.qwen25_detector"
        ),
    ):
        detector.detect_and_parse(f"<tool_call>\n{canary}\n</tool_call>", tools)
    joined = "\n".join(caplog.messages)
    assert (canary in joined) is flag
    if not flag:
        assert "JSONDecodeError(<redacted len=" in joined


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
