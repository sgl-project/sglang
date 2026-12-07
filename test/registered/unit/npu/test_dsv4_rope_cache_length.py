from types import SimpleNamespace

import pytest

from sglang.srt import runtime_context
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import get_npu_rope_cache_length
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("context", "steps", "draft", "adaptive_draft", "expected"),
    [
        (None, 0, None, None, 4096),
        (4096, 0, None, None, 4096),
        (5000, 0, None, None, 4096),
        (1000, 0, None, None, 1024),
        (1000, 10, 6, None, 1152),
        (1000, 2, 2, 10, 1280),
        (4000, 2, 2, 10, 4096),
    ],
)
def test_npu_rope_table_covers_resolved_context_and_draft_capacity(
    monkeypatch, context, steps, draft, adaptive_draft, expected
):
    spec = SimpleNamespace(
        speculative_num_steps=steps,
        speculative_num_draft_tokens=draft,
        max_speculative_num_draft_tokens=adaptive_draft,
    )
    monkeypatch.setattr(runtime_context, "get_spec", lambda: spec)
    config = SimpleNamespace(max_position_embeddings=4096, context_len=context)

    with (
        envs.SGLANG_SPEC_EXPANSION_SAFETY_FACTOR.override(2),
        envs.SGLANG_ROPE_CACHE_SAFETY_MARGIN.override(16),
        envs.SGLANG_ROPE_CACHE_ALIGN.override(128),
    ):
        assert get_npu_rope_cache_length(config) == expected
    assert config.max_position_embeddings == 4096
