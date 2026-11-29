import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.granite_toolcall_detector import GraniteToolCallDetector
from sglang.srt.function_call.poolside_v1_detector import PoolsideV1Detector
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _weather_tool() -> list[Tool]:
    return [
        Tool(
            type="function",
            function=Function(
                name="weather",
                parameters={
                    "type": "object",
                    "properties": {"城市": {"type": "string"}},
                },
            ),
        )
    ]


class TestToolArgsPreserveUtf8(unittest.TestCase):
    def test_anthropic_tool_use_preserves_utf8_arguments(self):
        """Replayed /v1/messages tool_use inputs must serialize with ensure_ascii=False
        so raw-argument encoders (Kimi-K3, DeepSeek) preserve UTF-8 bytes and prefix cache."""
        serving = AnthropicServing(
            SimpleNamespace(
                supports_inline_system=False,
                supports_native_reasoning_history=lambda: False,
                supports_developer_role=False,
                native_tool_loading=False,
                chat_template_supports_reasoning_content=False,
            )
        )
        req = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [
                    {"role": "user", "content": "查一下天气"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "weather",
                                "input": {"城市": "北京"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": "晴",
                            }
                        ],
                    },
                ],
            }
        )
        converted = serving._convert_to_chat_completion_request(req)
        assistant_msg = converted.messages[1]
        tool_call = assistant_msg.tool_calls[0]
        self.assertEqual(tool_call.function.arguments, '{"城市": "北京"}')

    def test_qwen3_coder_streaming_preserves_utf8_param_key(self):
        detector = Qwen3CoderDetector()
        tools = _weather_tool()
        text = "<tool_call><function=weather><parameter=城市>北京</parameter></function></tool_call>"
        result = detector.parse_streaming_increment(text, tools)
        streamed = "".join(c.parameters for c in result.calls)
        self.assertIn('"城市": "北京"', streamed)
        self.assertNotIn("\\u", streamed)

    def test_poolside_v1_streaming_preserves_utf8_param_key(self):
        detector = PoolsideV1Detector()
        tools = _weather_tool()
        text = "<tool_call>weather<arg_key>城市</arg_key><arg_value>北京</arg_value></tool_call>"
        result = detector.parse_streaming_increment(text, tools)
        streamed = "".join(c.parameters for c in result.calls)
        self.assertIn('"城市": "北京"', streamed)
        self.assertNotIn("\\u", streamed)

    def test_granite_streaming_preserves_utf8_param_key(self):
        detector = GraniteToolCallDetector()
        tools = _weather_tool()
        text = "<tool_call><function=weather><parameter=城市>北京</parameter></function></tool_call>"
        result = detector.parse_streaming_increment(text, tools)
        streamed = "".join(c.parameters for c in result.calls)
        self.assertIn('"城市": "北京"', streamed)
        self.assertNotIn("\\u", streamed)


if __name__ == "__main__":
    unittest.main()
