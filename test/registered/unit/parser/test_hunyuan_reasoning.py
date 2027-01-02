import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.parser.hunyuan_reasoning import normalize_hunyuan_reasoning_effort
from sglang.srt.parser.template_detection import (
    ReasoningToggleConfig,
    detect_reasoning_pattern,
)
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


def test_hunyuan_effort_matches_template():
    """Hy4.1-flash rejects the low effort that Hy3 accepts."""
    for allowed, low in (
        (["high", "low", "no_think"], "low"),
        (["no_think", "high"], "high"),
    ):
        template = (
            "{% set reasoning_mode_token = '<mode>' %}"
            "{% if reasoning_effort not in " + repr(allowed) + " %}"
            "{{ raise_exception('invalid effort') }}{% endif %}"
        )
        _, config = detect_reasoning_pattern(template)
        for effort, expected in (
            ("none", "no_think"),
            ("minimal", low),
            ("low", low),
            ("medium", "high"),
            ("high", "high"),
        ):
            request = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort=effort,
            )
            normalize_hunyuan_reasoning_effort(request, "hunyuan", config)
            assert request.reasoning_effort == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
