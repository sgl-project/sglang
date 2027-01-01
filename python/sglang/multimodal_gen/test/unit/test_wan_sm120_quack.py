# SPDX-License-Identifier: Apache-2.0
"""FP64/FP32 oracle parity, cold/warm CUDA graph safety, mixed-precision mount respect, and hardware-first guards for Wan SM120 quack dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import FUSED_LINEAR_GELU
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import wan_sm120_quack as sm120_quack
from sglang.multimodal_gen.runtime.models.dits import wanvideo
from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
    WanTransformerBlock,
    _WanGELUMLP,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

requires_sm120_quack = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is None
        and sm120_quack.is_sm120_quack_supported(0)
    ),
    reason="Requires NVIDIA Blackwell SM120 (188 SMs) with quack",
)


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


def _eager_mlp_ref(mlp: _WanGELUMLP, x: torch.Tensor) -> torch.Tensor:
    return F.linear(
        F.gelu(F.linear(x, mlp.fc_in.weight, mlp.fc_in.bias), approximate="tanh"),
        mlp.fc_out.weight,
        mlp.fc_out.bias,
    )


def _make_wan_1_3b_block(dtype: torch.dtype) -> WanTransformerBlock:
    return (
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
        .to(device="cuda", dtype=dtype)
        .eval()
    )


@torch.inference_mode()
def test_wan_gelu_mlp_mixed_precision_ignored_fc_in_honors_unmounted_fusion(
    monkeypatch,
):
    """Mixed-precision ignored fc_in must not run QuACK GELU after FUSED_LINEAR_GELU rejects mount."""
    mlp_mixed = _WanGELUMLP(
        64,
        256,
        prefix="blocks.0.ffn",
        quant_config=Fp8Config(ignored_layers=["ffn.fc_in"]),
    ).bfloat16()
    assert type(mlp_mixed.fc_in.quant_method) is UnquantizedLinearMethod
    assert type(mlp_mixed.fc_out.quant_method) is not UnquantizedLinearMethod
    assert not FUSED_LINEAR_GELU.mount(mlp_mixed)
    assert not FUSED_LINEAR_GELU.is_enabled(mlp_mixed)

    mlp = _WanGELUMLP(
        64,
        256,
        prefix="blocks.0.ffn",
        quant_config=Fp8Config(ignored_layers=["ffn.fc_in", "ffn.fc_out"]),
    ).bfloat16()
    _init_weights(mlp, seed=11)
    assert type(mlp.fc_in.quant_method) is UnquantizedLinearMethod
    assert not FUSED_LINEAR_GELU.mount(mlp)
    assert not FUSED_LINEAR_GELU.is_enabled(mlp)

    x = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    expected = _eager_mlp_ref(mlp, x)

    def _fail_quack_gelu(*_args, **_kwargs):
        raise AssertionError(
            "QuACK GELU must not run when FUSED_LINEAR_GELU is unmounted"
        )

    monkeypatch.setattr(wanvideo, "try_sm120_quack_linear_gelu_tanh", _fail_quack_gelu)
    with set_forward_context(None, None, _req("lossless")):
        out = mlp(x)
    assert torch.equal(out, expected)


@torch.inference_mode()
def test_sm120_quack_hardware_first_and_wan_layer_guards(monkeypatch):
    """Hardware check precedes layer/tensor checks, and only biased TP=1 Wan linears pass."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    col = ColumnParallelLinear(64, 64, bias=True, gather_output=False).to(
        device=device, dtype=torch.bfloat16
    )
    row = RowParallelLinear(64, 64, bias=True).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 8, 64, device=device, dtype=torch.bfloat16)

    def _fail_after_hw(*_args, **_kwargs):
        raise AssertionError(
            "unsupported hardware must reject before layer/tensor checks"
        )

    monkeypatch.setattr(sm120_quack, "is_sm120_quack_supported", lambda _i: False)
    monkeypatch.setattr(sm120_quack, "_plain_linear_weights", _fail_after_hw)
    monkeypatch.setattr(sm120_quack, "_check_tensors", _fail_after_hw)
    with set_forward_context(None, None, _req("lossless")):
        assert sm120_quack.try_sm120_quack_linear(col, x) is None
        assert sm120_quack.try_sm120_quack_linear_gelu_tanh(col, x) is None
        assert (
            sm120_quack.try_sm120_quack_linear_weights(x, col.weight, col.bias) is None
        )
    monkeypatch.undo()

    col_weights = sm120_quack._plain_linear_weights(col)
    row_weights = sm120_quack._plain_linear_weights(row)
    assert (
        col_weights is not None
        and col_weights[0] is col.weight
        and col_weights[1] is col.bias
    )
    assert (
        row_weights is not None
        and row_weights[0] is row.weight
        and row_weights[1] is row.bias
    )

    for rejected in (
        ColumnParallelLinear(64, 64, bias=False, gather_output=False).bfloat16(),
        ColumnParallelLinear(
            64, 64, bias=True, skip_bias_add=True, gather_output=False
        ).bfloat16(),
        ColumnParallelLinear(
            64, 64, bias=True, gather_output=False, quant_config=Fp8Config()
        ).bfloat16(),
        nn.Linear(64, 64, bias=True).bfloat16(),
        ReplicatedLinear(64, 64, bias=True).bfloat16(),
    ):
        assert sm120_quack._plain_linear_weights(rejected) is None

    hook = col.register_forward_pre_hook(lambda *_: None)
    try:
        assert sm120_quack._plain_linear_weights(col) is None
    finally:
        hook.remove()

    col.tp_size = 2
    assert sm120_quack._plain_linear_weights(col) is None


@requires_sm120_quack
@torch.inference_mode()
@pytest.mark.parametrize(
    "m,n,k",
    [
        (4680, 4608, 1536),
        (4680, 1536, 1536),
        (14040, 1536, 8960),
        (4400, 9216, 3072),
    ],
)
def test_sm120_quack_linear_fp64_parity_and_exact_fallback(m: int, n: int, k: int):
    torch.manual_seed(42)
    layer = ColumnParallelLinear(k, n, bias=True, gather_output=False).cuda().bfloat16()
    _init_weights(layer, seed=42)
    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)

    key = ("linear", x.device.index, m, n, k)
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

    oracle = F.linear(x.double(), layer.weight.double(), layer.bias.double())
    assert_error_no_worse_than_reference(
        reference_fp64=oracle,
        baseline=ref_bf16,
        candidate=out_quack,
        max_error_ratio=1.15,
    )

    with set_forward_context(None, None, _req("exact")):
        assert sm120_quack.try_sm120_quack_linear(layer, x) is None


@requires_sm120_quack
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


@requires_sm120_quack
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

        # Mixed-precision ignored fc_in must stay on eager reference after rejected mount.
        mixed_mlp = (
            _WanGELUMLP(
                1536,
                8960,
                prefix="blocks.0.ffn",
                quant_config=Fp8Config(ignored_layers=["ffn.fc_in", "ffn.fc_out"]),
            )
            .cuda()
            .bfloat16()
            .eval()
        )
        _init_weights(mixed_mlp, seed=13)
        assert not FUSED_LINEAR_GELU.mount(mixed_mlp)
        gelu_key = ("gelu_tanh_approx", x.device.index, 4680, 8960, 1536)
        sm120_quack._SM120_QUACK_WARMED.discard(gelu_key)
        mixed_out = mixed_mlp(x)
        assert gelu_key not in sm120_quack._SM120_QUACK_WARMED
        assert torch.equal(mixed_out, _eager_mlp_ref(mixed_mlp, x))

    # Full WanTransformerBlock (1.3B dims: D=1536, H=12, FFN=8960, M=4680) parity.
    block = _make_wan_1_3b_block(torch.bfloat16)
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
    assert FUSED_LINEAR_GELU.mount(block)
    try:
        with set_forward_context(None, None, _req("lossless")):
            out_quack = block(hs, enc, temb, (cos, sin))
    finally:
        FUSED_LINEAR_GELU.unmount(block)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        block_fp32 = _make_wan_1_3b_block(torch.float32)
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
