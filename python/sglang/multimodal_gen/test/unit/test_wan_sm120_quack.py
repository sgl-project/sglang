# SPDX-License-Identifier: Apache-2.0
"""FP64/FP32 oracle parity, cold/warm CUDA graph safety, and exact-tier fallback for Wan SM120 quack dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import wan_sm120_quack as sm120_quack
from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)

pytestmark = [
    pytest.mark.usefixtures("single_process_model_parallel"),
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.version.hip is None
            and sm120_quack.is_sm120_quack_supported(0)
        ),
        reason="Requires NVIDIA Blackwell SM120 (188 SMs) with quack",
    ),
]


def _req(quality: str):
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _init_weights(module: nn.Module, seed: int = 17) -> None:
    torch.manual_seed(seed)
    for name, param in module.named_parameters():
        if "norm" in name and param.ndim == 1:
            nn.init.ones_(param)
        elif param.ndim >= 2:
            nn.init.normal_(param, std=0.02)
        else:
            nn.init.normal_(param, std=0.01)


@torch.inference_mode()
@pytest.mark.parametrize(
    "m,n,k,bias",
    [
        (4680, 4608, 1536, True),
        (4680, 1536, 1536, False),
        (14040, 1536, 8960, True),
        (4400, 9216, 3072, True),
    ],
)
def test_sm120_quack_linear_fp64_parity_and_exact_fallback(
    m: int, n: int, k: int, bias: bool
):
    torch.manual_seed(42)
    layer = ColumnParallelLinear(k, n, bias=bias, gather_output=False).cuda().bfloat16()
    _init_weights(layer, seed=42)
    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)

    key = ("linear", x.device.index, m, n, k, bias)
    sm120_quack._SM120_QUACK_WARMED.discard(key)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream), set_forward_context(None, None, _req("lossless")):
        # Warm cuBLAS handle before cold graph capture so fallback runs cleanly.
        ref_bf16 = F.linear(x, layer.weight, layer.bias)
        stream.synchronize()

        # Cold shape must bail out during CUDA graph capture and fall back to cuBLAS.
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph, stream=stream):
            cold_out = sm120_quack.try_sm120_quack_linear(layer, x)
            cold_fallback = sm120_quack.run_wan_linear(layer, x)
        cold_graph.replay()
        stream.synchronize()
        assert cold_out is None
        assert key not in sm120_quack._SM120_QUACK_WARMED
        assert torch.equal(cold_fallback, ref_bf16)

        out_quack = sm120_quack.try_sm120_quack_linear(layer, x)
        assert out_quack is not None
        stream.synchronize()

        out_buf = torch.empty_like(out_quack)
        warm_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(warm_graph, stream=stream):
            out_buf.copy_(sm120_quack.try_sm120_quack_linear(layer, x))
        warm_graph.replay()
        stream.synchronize()
        assert torch.equal(out_buf, out_quack)

    bias_fp64 = None if layer.bias is None else layer.bias.double()
    oracle = F.linear(x.double(), layer.weight.double(), bias_fp64)
    assert_error_no_worse_than_reference(
        reference_fp64=oracle,
        baseline=ref_bf16,
        candidate=out_quack,
        max_error_ratio=1.15,
    )

    with set_forward_context(None, None, _req("exact")):
        assert sm120_quack.try_sm120_quack_linear(layer, x) is None


@torch.inference_mode()
@pytest.mark.parametrize("m,n,k", [(4680, 8960, 1536), (4400, 14336, 3072)])
def test_sm120_quack_linear_gelu_tanh_fp64_parity_and_exact_fallback(
    m: int, n: int, k: int
):
    torch.manual_seed(99)
    layer = ColumnParallelLinear(k, n, bias=True, gather_output=False).cuda().bfloat16()
    _init_weights(layer, seed=99)
    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("lossless")):
        out_quack = sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x)
        assert out_quack is not None

        out_buf = torch.empty_like(out_quack)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, out_quack)

    oracle = F.gelu(
        F.linear(x.double(), layer.weight.double(), layer.bias.double()),
        approximate="tanh",
    )
    ref_bf16 = F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
    assert_error_no_worse_than_reference(
        reference_fp64=oracle,
        baseline=ref_bf16,
        candidate=out_quack,
        max_error_ratio=1.15,
    )

    with set_forward_context(None, None, _req("exact")):
        assert sm120_quack.try_sm120_quack_linear_gelu_tanh(layer, x) is None


@torch.inference_mode()
def test_sm120_quack_guards_and_wan_block_fp32_oracle_parity(monkeypatch):
    layer = RowParallelLinear(1536, 1536, bias=True).cuda().bfloat16()
    _init_weights(layer, seed=3)
    x = torch.randn(1, 4680, 1536, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(None, None, _req("lossless")):
        # Forward pre-hook must bypass fast path so hooks still execute.
        hook = layer.register_forward_pre_hook(lambda *_: None)
        try:
            assert sm120_quack.try_sm120_quack_linear(layer, x) is None
        finally:
            hook.remove()

        # Ineligible small M (512 < 3072) falls back to cuBLAS.
        assert (
            sm120_quack.try_sm120_quack_linear(layer, x[:, :512].contiguous()) is None
        )

        # Non-SM120 device capability falls back to native path.
        monkeypatch.setattr(sm120_quack, "is_sm120_quack_supported", lambda _i: False)
        assert sm120_quack.try_sm120_quack_linear(layer, x) is None
        monkeypatch.undo()

    # Full WanTransformerBlock (1.3B dims: D=1536, H=12, FFN=8960, M=4680) parity.
    block = (
        WanTransformerBlock(
            dim=1536,
            ffn_dim=8960,
            num_heads=12,
            qk_norm="rms_norm_across_heads",
            cross_attn_norm=True,
            eps=1e-6,
            added_kv_proj_dim=None,
            supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
        )
        .cuda()
        .bfloat16()
        .eval()
    )
    _init_weights(block, seed=7)
    block.fuse_qkv_weights()

    m = 4680
    hs = torch.randn(1, m, 1536, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(1, 512, 1536, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, 6, 1536, device="cuda", dtype=torch.bfloat16)
    cos = torch.ones(m, 64, device="cuda", dtype=torch.float32)
    sin = torch.zeros(m, 64, device="cuda", dtype=torch.float32)

    with set_forward_context(None, None, _req("exact")):
        out_exact = block(hs, enc, temb, (cos, sin))
    with set_forward_context(None, None, _req("lossless")):
        out_quack = block(hs, enc, temb, (cos, sin))

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        block_fp32 = (
            WanTransformerBlock(
                dim=1536,
                ffn_dim=8960,
                num_heads=12,
                qk_norm="rms_norm_across_heads",
                cross_attn_norm=True,
                eps=1e-6,
                added_kv_proj_dim=None,
                supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
            )
            .cuda()
            .float()
            .eval()
        )
        block_fp32.load_state_dict(
            {k: v.float() for k, v in block.state_dict().items()}
        )
        with set_forward_context(None, None, _req("exact")):
            out_oracle = block_fp32(hs.float(), enc.float(), temb.float(), (cos, sin))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    rms_ref = (out_exact.double() - out_oracle.double()).pow(2).mean().sqrt().item()
    rms_q = (out_quack.double() - out_oracle.double()).pow(2).mean().sqrt().item()
    cos_sim = F.cosine_similarity(
        out_exact.float().flatten(), out_quack.float().flatten(), dim=0
    ).item()
    assert rms_q <= rms_ref * 1.10 + 1e-4
    assert cos_sim > 0.9999
