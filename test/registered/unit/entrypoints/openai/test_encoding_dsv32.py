import sys

import pytest

from sglang.srt.entrypoints.openai.encoding_dsv32 import encode_messages
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _weather_calls():
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "function": {"name": "weather", "arguments": {"city": city}},
            }
            for call_id, city in [("b", "Oslo"), ("a", "Lima")]
        ],
    }


@pytest.mark.parametrize("thinking_mode", ["chat", "thinking"])
def test_parallel_tool_results_follow_call_order(thinking_mode):
    """DSML omits IDs, so reversed arrivals must still pair each city with its result."""
    history = [{"role": "user", "content": "Compare temperatures."}, _weather_calls()]
    oslo = {"role": "tool", "tool_call_id": "b", "content": "2 C"}
    lima = {"role": "tool", "tool_call_id": "a", "content": "25 C"}
    messages = [*history, lima, oslo]

    prompt = encode_messages(messages, thinking_mode=thinking_mode)

    assert "<result>2 C</result>\n<result>25 C</result>" in prompt
    assert prompt == encode_messages(
        [*history, oslo, lima], thinking_mode=thinking_mode
    )
    assert messages == [*history, lima, oslo]


def test_parallel_tool_results_after_partial_context():
    """Only the remaining calls need results when the first is already in context."""
    assistant = _weather_calls()
    assistant["tool_calls"].append(
        {"id": "c", "function": {"name": "weather", "arguments": {"city": "Tokyo"}}}
    )
    context = [assistant, {"role": "tool", "tool_call_id": "b", "content": "2 C"}]
    results = [
        {"role": "tool", "tool_call_id": "c", "content": "18 C"},
        {"role": "tool", "tool_call_id": "a", "content": "25 C"},
    ]
    prompt = encode_messages(results, thinking_mode="chat", context=context)
    assert prompt.startswith(
        "\n<result>25 C</result>\n<result>18 C</result>\n</function_results>"
    )


@pytest.mark.parametrize("second_id", [None, "a", "unknown"])
def test_ambiguous_tool_results_keep_arrival_order(second_id):
    results = [
        {"role": "tool", "tool_call_id": "a", "content": "first"},
        {"role": "tool", "tool_call_id": second_id, "content": "second"},
    ]
    prompt = encode_messages(results, thinking_mode="chat", context=[_weather_calls()])
    assert "<result>first</result>\n<result>second</result>" in prompt


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
