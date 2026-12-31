"""Eligibility and dynamic fallback invariants for Qwen3_5ForCausalLM plain-eager EXTEND."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires CUDA",
)


def _tiny_qwen3_5_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        },
    )


class _DummyPPGroup:
    world_size = 1
    is_first_rank = True
    is_last_rank = True


@pytest.fixture(autouse=True)
def _runtime():
    cfg = CudaGraphConfig(
        prefill=PhaseConfig(backend=Backend.DISABLED),
        decode=PhaseConfig(backend=Backend.DISABLED),
    )
    with (
        torch.inference_mode(),
        get_context().override_server_args(cuda_graph_config=cfg),
        get_parallel().override(
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_tp_group=None,
            attn_cp_size=1,
            dcp_size=1,
            dp_size=1,
            dp_rank=0,
            pp_size=1,
            pp_rank=0,
            enable_layernorm_sp=False,
            pp_group=_DummyPPGroup(),
        ),
    ):
        yield


def test_qwen3_5_plain_eager_eligibility_and_dynamic_fallbacks():
    """Plain-eager EXTEND activates for dense Qwen3.5 and dynamically falls back on missing forward_mode, layer/norm hooks, patched layers, or subclassed norms."""
    model = Qwen3_5ForCausalLM(_tiny_qwen3_5_config()).to(
        device="cuda", dtype=torch.bfloat16
    )
    fb_extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    fb_decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)

    assert model._uses_plain_eager_layers(fb_extend, None) is True
    assert model._uses_plain_eager_layers(fb_decode, None) is False
    assert model._uses_plain_eager_layers(SimpleNamespace(), None) is False

    # Forward hook on a decoder layer must disable plain-eager dynamically.
    handle = model.layers[0].register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert model._uses_plain_eager_layers(fb_extend, None) is False
    finally:
        handle.remove()
    assert model._uses_plain_eager_layers(fb_extend, None) is True

    # Forward hooks on individual norms keep the plain-eager loop active and
    # preserve each call site's exact argument count via plain_cuda_norm():
    # (x, residual, None) on later input_layernorms, (x, residual) on
    # post_attention_layernorm and model.norm.
    x_probe = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    r_probe = torch.randn_like(x_probe)
    for norm_mod, plan_norm, call_args, expected_len in (
        (
            model.layers[1].input_layernorm,
            model._plain_eager_plan[0][1][2],
            (x_probe, r_probe, None),
            3,
        ),
        (
            model.layers[0].post_attention_layernorm,
            model._plain_eager_plan[0][0][3],
            (x_probe, r_probe),
            2,
        ),
        (model.norm, model._plain_eager_plan[1], (x_probe, r_probe), 2),
    ):
        seen = []
        handle = norm_mod.register_forward_hook(lambda _m, inp, _out: seen.append(inp))
        try:
            assert model._uses_plain_eager_layers(fb_extend, None) is True
            plan_norm(*call_args)
        finally:
            handle.remove()
        assert len(seen) == 1 and len(seen[0]) == expected_len

    # Instance-patched layer.forward must disable plain-eager dynamically.
    orig_fwd = model.layers[0].forward
    model.layers[0].forward = orig_fwd
    try:
        assert model._uses_plain_eager_layers(fb_extend, None) is False
    finally:
        del model.layers[0].__dict__["forward"]
    assert model._uses_plain_eager_layers(fb_extend, None) is True

    # Subclassed input_layernorm must disqualify plain-eager at eligibility time.
    class _SubGemmaRMSNorm(GemmaRMSNorm):
        pass

    model_sub = Qwen3_5ForCausalLM(_tiny_qwen3_5_config()).to(
        device="cuda", dtype=torch.bfloat16
    )
    model_sub.layers[0].input_layernorm = _SubGemmaRMSNorm(128).to(
        device="cuda", dtype=torch.bfloat16
    )
    assert model_sub._uses_plain_eager_layers(fb_extend, None) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
