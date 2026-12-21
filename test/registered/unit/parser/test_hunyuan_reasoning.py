import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.parser.hunyuan_reasoning import normalize_hunyuan_reasoning_effort
from sglang.srt.parser.template_detection import ReasoningToggleConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")


@pytest.mark.parametrize(
    ("kwargs", "effort", "expected"),
    [
        ({"enable_thinking": False}, None, "no_think"),
        ({"enable_thinking": True}, None, "high"),
        ({"enable_thinking": False}, "high", "high"),
        ({"enable_thinking": False, "reasoning_effort": "high"}, None, "high"),
    ],
)
def test_hunyuan_enable_thinking_alias(kwargs, effort, expected):
    request = ChatCompletionRequest(
        model="x",
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs=kwargs,
        reasoning_effort=effort,
    )
    normalize_hunyuan_reasoning_effort(
        request, "hunyuan", ReasoningToggleConfig(special_case="hunyuan_effort")
    )
    assert request.reasoning_effort == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
