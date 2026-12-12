"""Inkling2 accepts --dp-size replicas and rejects attention data parallelism, under
the parallel config that ServerArgs actually resolves for each launch spelling."""

import sys
from types import SimpleNamespace

import pytest
from torch import nn

from sglang.srt.arg_groups.model_overrides import inkling as inkling_overrides
from sglang.srt.models import inkling2, inkling2_vision
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CONFIG = SimpleNamespace(
    text_config=SimpleNamespace(hidden_size=64, num_layer_visits=1),
    vision_config=SimpleNamespace(),
)


class _Stub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(inkling2, "Inkling2CausalLLM", _Stub)
    monkeypatch.setattr(inkling2_vision, "Inkling2VisionEncoder", _Stub)

    def build(encoder_only=False, **parallel):
        reset_context()
        publish(
            ServerArgs(
                model_path="dummy", device="cpu", tp_size=4, ep_size=4, **parallel
            ),
            role="test",
        )
        get_parallel().override_permanently(pp_group=SimpleNamespace(world_size=1))
        if encoder_only:
            monkeypatch.setattr(
                inkling2,
                "get_disagg",
                lambda: SimpleNamespace(encoder_only=True, language_only=False),
            )
        return inkling2.Inkling2ForConditionalGeneration(_CONFIG)

    yield build
    reset_context()


@pytest.mark.parametrize("dp_size", [1, 2])
def test_replicas_build(build, dp_size):
    model = build(dp_size=dp_size)
    assert get_parallel().dp_size == dp_size
    assert not get_parallel().attn_dp_enabled
    assert isinstance(model.llm, _Stub)


def test_attention_dp_rejected(build):
    with pytest.raises(ValueError, match="attention data parallelism"):
        build(attn_dp_size=2)
    assert get_parallel().dp_size == 1 and get_parallel().attn_dp_size == 2


def test_encoder_builds_only_the_vision_tower_under_attention_dp(build):
    model = build(encoder_only=True, attn_dp_size=2)
    assert model.llm is None and isinstance(model.visual, _Stub)


def _override_hook(monkeypatch, arch="Inkling2ForConditionalGeneration", **args):
    """Run the Inkling arg-override hook, which runs before any process launches."""
    platform = SimpleNamespace(
        is_hip=False, is_cuda=False, is_sm90=False, is_sm100=False, is_sm120=False
    )
    monkeypatch.setattr(inkling_overrides, "get_platform", lambda: platform)
    server_args = ServerArgs(model_path="dummy", device="cpu", tp_size=4, **args)
    return inkling_overrides._inkling_overrides(
        server_args, SimpleNamespace(architectures=[arch])
    )


@pytest.mark.parametrize(
    "arch", ["Inkling2ForConditionalGeneration", "Inkling2LoopForConditionalGeneration"]
)
def test_attention_dp_fails_at_arg_resolution(monkeypatch, arch):
    with pytest.raises(ValueError, match="attention data parallelism"):
        _override_hook(monkeypatch, arch=arch, attn_dp_size=2)


@pytest.mark.parametrize(
    "args", [{}, {"dp_size": 2}, {"attn_dp_size": 2, "encoder_only": True}]
)
def test_arg_resolution_accepts_replicas_and_encoders(monkeypatch, args):
    overrides = _override_hook(monkeypatch, **args)
    assert overrides["tool_call_parser"] == "inkling2"


def test_other_inkling_archs_keep_attention_dp(monkeypatch):
    overrides = _override_hook(
        monkeypatch, arch="InklingForConditionalGeneration", attn_dp_size=2
    )
    assert "tool_call_parser" not in overrides


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_offset_joiner_fails_at_arg_resolution(monkeypatch):
    with pytest.raises(ValueError, match="attention data parallelism"):
        _override_hook(
            monkeypatch, attn_dp_size=1, ep_join_mode="recover", ep_join_rank_offset=4
        )


def test_encoder_offset_joiner_is_accepted(monkeypatch):
    overrides = _override_hook(
        monkeypatch,
        attn_dp_size=1,
        ep_join_mode="recover",
        ep_join_rank_offset=4,
        encoder_only=True,
    )
    assert overrides["tool_call_parser"] == "inkling2"
