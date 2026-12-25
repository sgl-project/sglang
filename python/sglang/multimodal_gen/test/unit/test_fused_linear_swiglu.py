# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM100 2-CTA fused BF16 linear + SwiGLU fast path."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_SWIGLU,
    can_use_linear_swiglu,
    fused_linear_swiglu,
)
from sglang.kernels.ops.diffusion.sites.fused_linear_swiglu_site import (
    can_use_linear_swiglu_static,
)
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3MLP,
    _silu_mul,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def _is_sm10x_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


requires_sm10x = pytest.mark.skipif(
    not _is_sm10x_cuda(), reason="SM100/SM103 CUDA GPU required"
)


def test_linear_swiglu_static_guards():
    linear = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=False,
        gather_output=False,
        params_dtype=torch.bfloat16,
    )
    wrapper = wrap_with_lora_layer(linear, lora_rank=4, lora_alpha=4)
    # Static check reads wrapped layer; may be False only if quack is absent.
    expected = can_use_linear_swiglu_static(linear)
    assert can_use_linear_swiglu_static(wrapper) == expected

    # Multi-rank gather_output is rejected.
    linear.gather_output, linear.tp_size = True, 2
    assert not can_use_linear_swiglu_static(wrapper)
    linear.gather_output, linear.tp_size = False, 1

    # Bias present is rejected.
    biased = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=True,
        gather_output=False,
        params_dtype=torch.bfloat16,
    )
    assert not can_use_linear_swiglu_static(biased)

    # Non-BF16 weight is rejected.
    fp16 = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=False,
        gather_output=False,
        params_dtype=torch.float16,
    )
    assert not can_use_linear_swiglu_static(fp16)


@requires_sm10x
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (1027, 5376, 14336),  # odd M, real MiniMax-H3 width
        (9472, 5376, 14336),  # MiniMax-H3 4-GPU shard
        (18944, 5376, 14336),  # MiniMax-H3 2-GPU shard
        (1024, 5376, 7168),  # MiniMax-H3 TP=2 shard
    ],
)
@torch.no_grad()
def test_fused_linear_swiglu_fp64_oracle_lossless(m: int, k: int, n: int):
    torch.manual_seed(7)
    device = torch.device("cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(2 * n, k, dtype=torch.bfloat16, device=device) * (k**-0.5)

    out_fused = fused_linear_swiglu(x, w)
    out_ref = _silu_mul(F.linear(x, w), reuse_input=True)

    assert out_fused.shape == (m, n)
    assert out_fused.dtype == torch.bfloat16

    # Check fp64 oracle on leading + trailing rows (covers misaligned tail tiles).
    probe_idx = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    x64 = x.index_select(0, probe_idx).double()
    fc1_64 = x64 @ w.double().t()
    gate64, up64 = fc1_64.chunk(2, dim=-1)
    y64 = (gate64 * torch.sigmoid(gate64)) * up64

    fused_sub = out_fused.index_select(0, probe_idx).double()
    ref_sub = out_ref.index_select(0, probe_idx).double()
    err_fused = (fused_sub - y64).abs()
    err_ref = (ref_sub - y64).abs()
    rms_fused = err_fused.square().mean().sqrt().item()
    rms_ref = err_ref.square().mean().sqrt().item()
    max_fused = err_fused.max().item()
    max_ref = err_ref.max().item()
    mean_signed = (fused_sub - y64).mean().abs().item()

    assert rms_fused <= 1.2 * rms_ref
    assert max_fused <= 1.2 * max_ref
    assert mean_signed < max(0.05 * rms_fused, 1e-4)


@requires_sm10x
@torch.no_grad()
def test_minimax_h3_mlp_mounts_unmounts_lora_and_cuda_graph():
    device = torch.device("cuda")
    arch = MiniMaxH3DiTArchConfig(
        hidden_size=1024,
        ffn_hidden_size=1024,
        num_attention_heads=8,
        attention_head_dim=128,
    )
    mlp = MiniMaxH3MLP(arch, quant_config=None, prefix="").to(
        device=device, dtype=torch.bfloat16
    )
    for p in mlp.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(512, 1024, dtype=torch.bfloat16, device=device)

    # Unmounted (quality="exact"): does not invoke fused_linear_swiglu.
    assert not FUSED_LINEAR_SWIGLU.is_enabled(mlp)
    with patch(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.fused_linear_swiglu",
        side_effect=AssertionError("must not fire when unmounted"),
    ):
        exact_out = mlp(x)

    # Small M fallback (< 512) and non-contiguous fallback.
    assert not can_use_linear_swiglu(mlp.fc1, x[:128])
    assert not can_use_linear_swiglu(mlp.fc1, x.t().t()[::2])

    # Mounted (quality="lossless"): activates on forward() and fc2_input() and
    # replays cleanly inside a CUDA graph.
    assert FUSED_LINEAR_SWIGLU.mount(mlp)
    try:
        assert can_use_linear_swiglu(mlp.fc1, x)
        calls = 0
        orig = fused_linear_swiglu

        def spy(inp, weight):
            nonlocal calls
            calls += 1
            return orig(inp, weight)

        with patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3.fused_linear_swiglu",
            side_effect=spy,
        ):
            fused_out = mlp(x)
            act = mlp.fc2_input(x)
        assert calls == 2
        assert act.shape == (512, 1024)
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        # CUDA graph capture + replay.
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = mlp(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        # Active LoRA disables fast path; disabled / merged LoRA re-enables it.
        wrapper = wrap_with_lora_layer(mlp.fc1, lora_rank=4, lora_alpha=4)
        wrapper.set_lora_weights(
            torch.randn(4, 1024, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(2048, 4, device=device, dtype=torch.bfloat16) * 0.02,
            merge_weights=False,
        )
        assert not can_use_linear_swiglu(wrapper, x)
        wrapper.disable_lora = True
        assert can_use_linear_swiglu(wrapper, x)
        wrapper.disable_lora = False
        wrapper.merge_lora_weights()
        assert can_use_linear_swiglu(wrapper, x)
    finally:
        FUSED_LINEAR_SWIGLU.unmount(mlp)
