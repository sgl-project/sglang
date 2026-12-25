# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wan2.2 online FP8 / MXFP8 QKV fusion, prequant tuple unpack,
MXFP8 online ignored_layers registration, and safe MXFP8 bias handling."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import fp8 as fp8_mod
from sglang.multimodal_gen.runtime.layers.quantization import (
    mxfp8_online as mxfp8_online_mod,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    online_fp8_takes_prequant,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import (
    ComfyMXFP8LinearMethod,
    MXFP8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8_online import (
    MXFP8OnlineLinearMethod,
    mxfp8_scaled_mm,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)


def _swizzled_scale_numel(rows: int, k: int) -> int:
    n_groups = k // 32
    n_row_blocks = (rows + 127) // 128
    n_col_blocks = (n_groups + 3) // 4
    return n_row_blocks * 128 * n_col_blocks * 4


def _reference_swizzled_scales(raw_u8: torch.Tensor) -> torch.Tensor:
    """Reference CPU implementation of mxfp8_swizzled_triton's SWIZZLE_32_4_4 layout."""
    rows, n_groups = raw_u8.shape
    n_col_blocks = (n_groups + 3) // 4
    out = torch.zeros(_swizzled_scale_numel(rows, n_groups * 32), dtype=torch.uint8)
    for r in range(rows):
        for c in range(n_groups):
            tile = (r // 128) * n_col_blocks + (c // 4)
            offset = tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
            out[offset] = raw_u8[r, c]
    return out


def _make_wan_block(
    dim: int,
    num_heads: int,
    quant_config,
) -> WanTransformerBlock:
    return WanTransformerBlock(
        dim=dim,
        ffn_dim=dim * 2,
        num_heads=num_heads,
        qk_norm="rms_norm_across_heads",
        cross_attn_norm=True,
        eps=1e-6,
        added_kv_proj_dim=None,
        supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
        prefix="blocks.0",
        quant_config=quant_config,
    )


def _populate_fp8_layer(
    layer: ColumnParallelLinear,
    *,
    seed: int,
    scale_2d: bool = True,
    cutlass_supported: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n, k = layer.output_size_per_partition, layer.input_size
    w_nk = (torch.randn(n, k, generator=g) * 0.25).to(torch.float8_e4m3fn)
    scale = torch.rand(n, generator=g, dtype=torch.float32) * 0.1 + 0.01
    if scale_2d:
        scale = scale.view(1, n)
    bias = (torch.randn(n, generator=g) * 0.05).to(torch.bfloat16)

    layer.quant_method.cutlass_fp8_supported = cutlass_supported
    layer.quant_method.use_marlin = False
    layer.quant_method.use_gfx1250_triton_fp8 = False
    layer.quant_method.block_quant = False
    layer.quant_method.per_channel_serialized = False
    layer.weight = torch.nn.Parameter(w_nk.t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.contiguous(), requires_grad=False)
    layer.input_scale = None
    layer.bias = torch.nn.Parameter(bias, requires_grad=False)
    return w_nk.t().clone(), scale.clone(), bias.clone()


@pytest.mark.parametrize("scale_2d", [True, False])
def test_wan_fp8_qkv_fusion_packs_dispatches_once_and_invalidates(
    single_process_model_parallel, monkeypatch, scale_2d: bool
) -> None:
    dim = 128
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=Fp8Config())
    layers = (block.to_q, block.to_k, block.to_v)
    orig = [
        _populate_fp8_layer(layer, seed=10 + i, scale_2d=scale_2d)
        for i, layer in enumerate(layers)
    ]

    device = torch.device("cpu")
    assert block._fused_qkv(device) is None
    assert block._fused_qkv_quantized(device) is None
    assert not block._has_fused_qkv(device)

    block.fuse_qkv_weights()
    assert block.qkv_fusable
    assert block._qkv_fusion_kind == "fp8"
    assert block._fused_qkv(device) is None
    assert block._has_fused_qkv(device)

    fused = block._fused_qkv_quantized(device)
    assert fused is not None
    kind, fused_w, fused_s, fused_b = fused
    assert kind == "fp8"
    assert fused_w.shape == (dim, 3 * dim)
    assert fused_w.t().is_contiguous()
    assert torch.equal(
        fused_w.view(torch.uint8),
        torch.cat([w for w, _, _ in orig], dim=1).view(torch.uint8),
    )
    expected_s = torch.cat([s for _, s, _ in orig], dim=-1)
    assert fused_s.shape == expected_s.shape
    assert torch.equal(fused_s, expected_s)
    assert torch.equal(fused_b, torch.cat([b for _, _, b in orig], dim=0))

    # Each individual layer keeps its exact values as views into the packed buffer.
    for layer, (w, s, b) in zip(layers, orig):
        assert torch.equal(layer.weight.view(torch.uint8), w.view(torch.uint8))
        assert torch.equal(layer.weight_scale, s)
        assert torch.equal(layer.bias, b)

    # _project_qkv must invoke apply_fp8_linear exactly once and match 3 separate GEMMs.
    calls = []

    def fake_apply_fp8_linear(
        *,
        input,
        weight,
        weight_scale,
        input_scale=None,
        bias=None,
        cutlass_fp8_supported=True,
        use_per_token_if_dynamic=False,
        pre_quant_output_dtype=None,
    ):
        calls.append((input.shape, weight.shape, weight_scale.shape, bias.shape))
        # float64 here and in the references: the CPU BLAS may sum the packed
        # [K, 3N] GEMM in another order than the three [K, N] ones, and in
        # float32 that can round an output to a different bf16 value.
        w_deq = weight.double() * weight_scale.reshape(1, -1).double()
        out = input.double() @ w_deq
        if bias is not None:
            out = out + bias.double()
        return out.to(pre_quant_output_dtype or input.dtype)

    monkeypatch.setattr(
        "sglang.srt.layers.quantization.fp8_utils.apply_fp8_linear",
        fake_apply_fp8_linear,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: True,
    )

    x = torch.randn(1, 6, dim, dtype=torch.bfloat16)
    q, k, v = block._project_qkv(x)
    assert len(calls) == 1
    assert calls[0][1] == (dim, 3 * dim)

    refs = []
    for w, s, b in orig:
        refs.append(
            (x.double() @ (w.double() * s.reshape(1, -1).double()) + b.double()).to(
                torch.bfloat16
            )
        )
    for got, ref in zip((q, k, v), refs):
        assert torch.equal(got, ref)

    # Replacing any layer's weight, weight_scale, or bias invalidates the fused view.
    block.to_k.weight.data = block.to_k.weight.data.clone()
    assert block._fused_qkv_quantized(device) is None

    block.fuse_qkv_weights()
    assert block._fused_qkv_quantized(device) is not None
    block.to_k.weight_scale.data = block.to_k.weight_scale.data.clone()
    assert block._fused_qkv_quantized(device) is None

    block.fuse_qkv_weights()
    assert block._fused_qkv_quantized(device) is not None
    block.to_k.bias.data = block.to_k.bias.data.clone()
    assert block._fused_qkv_quantized(device) is None


def test_wan_fp8_qkv_large_m_falls_back_to_shared_quant(
    single_process_model_parallel, monkeypatch
) -> None:
    dim = 128
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=Fp8Config())
    for i, layer in enumerate((block.to_q, block.to_k, block.to_v)):
        _populate_fp8_layer(layer, seed=80 + i)
    block.fuse_qkv_weights()
    assert block._fused_qkv_quantized(torch.device("cpu")) is not None

    monkeypatch.setattr(fp8_mod, "_is_cuda", True)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._FP8_FUSED_QKV_MAX_TOKENS",
        4,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._FP8_FUSED_QKV_MIN_LOCAL_N",
        dim,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: True,
    )

    quant_calls = []
    linear_shapes = []
    fused_q_calls = 0
    orig_fused_qkv_quantized = block._fused_qkv_quantized

    def spy_fused_qkv_quantized(device):
        nonlocal fused_q_calls
        fused_q_calls += 1
        return orig_fused_qkv_quantized(device)

    monkeypatch.setattr(block, "_fused_qkv_quantized", spy_fused_qkv_quantized)

    def fake_per_token_quant(x_2d):
        quant_calls.append(x_2d.shape)
        return x_2d.to(torch.float8_e4m3fn), torch.ones(x_2d.shape[0], 1)

    def fake_apply_fp8_linear(**kwargs):
        linear_shapes.append(kwargs["weight"].shape)
        return torch.zeros(
            *kwargs["input"].shape[:-1], kwargs["weight"].shape[1], dtype=torch.bfloat16
        )

    monkeypatch.setattr(
        "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
        fake_per_token_quant,
    )
    monkeypatch.setattr(fp8_mod, "apply_fp8_linear", fake_apply_fp8_linear)
    monkeypatch.setattr(
        "sglang.srt.layers.quantization.fp8_utils.apply_fp8_linear",
        fake_apply_fp8_linear,
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    # 1. SM100 + local N >= min_n + M > threshold -> skips _fused_qkv_quantized()
    # completely and shares 1x activation quant across 3 GEMMs.
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._is_sm100_device",
        lambda _dev: True,
    )
    x = torch.randn(1, 6, dim, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    q, k, v = block._project_qkv(x)
    assert fused_q_calls == 0
    assert len(quant_calls) == 1
    assert linear_shapes == [(dim, dim)] * 3
    assert q.shape == k.shape == v.shape == (1, 6, dim)

    # 2. Non-SM100 (e.g. Hopper H100/H200) at M > threshold -> keeps 1x fused GEMM.
    quant_calls.clear()
    linear_shapes.clear()
    fused_q_calls = 0
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._is_sm100_device",
        lambda _dev: False,
    )
    q2, k2, v2 = block._project_qkv(x)
    assert fused_q_calls == 1
    assert len(quant_calls) == 0
    assert linear_shapes == [(dim, 3 * dim)]
    assert q2.shape == k2.shape == v2.shape == (1, 6, dim)

    # 3. SM100 with narrower / TP-sharded local N < min_n -> keeps 1x fused GEMM.
    quant_calls.clear()
    linear_shapes.clear()
    fused_q_calls = 0
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._is_sm100_device",
        lambda _dev: True,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo._FP8_FUSED_QKV_MIN_LOCAL_N",
        dim * 2,
    )
    q3, k3, v3 = block._project_qkv(x)
    assert fused_q_calls == 1
    assert len(quant_calls) == 0
    assert linear_shapes == [(dim, 3 * dim)]
    assert q3.shape == k3.shape == v3.shape == (1, 6, dim)


def test_wan_fp8_qkv_declines_per_tensor_and_static_input_scale(
    single_process_model_parallel,
) -> None:
    dim = 128
    # Per-tensor weight scale
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=Fp8Config())
    for i, layer in enumerate((block.to_q, block.to_k, block.to_v)):
        _populate_fp8_layer(layer, seed=20 + i)
        layer.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    block.fuse_qkv_weights()
    assert not block.qkv_fusable
    assert block._fused_qkv_quantized(torch.device("cpu")) is None

    # Static activation input_scale
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=Fp8Config())
    for i, layer in enumerate((block.to_q, block.to_k, block.to_v)):
        _populate_fp8_layer(layer, seed=30 + i)
        layer.input_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    block.fuse_qkv_weights()
    assert not block.qkv_fusable


def test_wan_mxfp8_qkv_fusion_packs_exact_swizzled_scales_and_guards_128_alignment(
    single_process_model_parallel, monkeypatch
) -> None:
    # 1. N = 128 (divisible by 128): concatenating swizzled scales is byte-exact.
    dim = 128
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=MXFP8Config())
    layers = (block.to_q, block.to_k, block.to_v)
    raw_scales = []
    orig_weights = []
    orig_biases = []
    for i, layer in enumerate(layers):
        g = torch.Generator().manual_seed(50 + i)
        w = (torch.randn(dim, dim, generator=g) * 0.25).to(torch.float8_e4m3fn)
        raw_s = torch.randint(
            120, 134, (dim, dim // 32), generator=g, dtype=torch.uint8
        )
        swizzled_s = _reference_swizzled_scales(raw_s).view(torch.float8_e8m0fnu)
        b = (torch.randn(dim, generator=g) * 0.05).to(torch.bfloat16)
        layer.mxfp8 = True
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(swizzled_s, requires_grad=False)
        layer.bias = torch.nn.Parameter(b, requires_grad=False)
        layer.input_scale = None
        raw_scales.append(raw_s)
        orig_weights.append(w.clone())
        orig_biases.append(b.clone())

    block.fuse_qkv_weights()
    assert block.qkv_fusable
    assert block._qkv_fusion_kind == "mxfp8"
    fused = block._fused_qkv_quantized(torch.device("cpu"))
    assert fused is not None
    kind, fused_w, fused_s, fused_b = fused
    assert kind == "mxfp8"
    assert fused_w.shape == (3 * dim, dim)
    assert torch.equal(
        fused_w.view(torch.uint8),
        torch.cat(orig_weights, dim=0).view(torch.uint8),
    )
    # Mathematical identity: concat of 3 swizzled 128-row-aligned scale buffers equals
    # direct SWIZZLE_32_4_4 of the stacked [3*N, K/32] raw scale matrix.
    expected_swizzled_3n = _reference_swizzled_scales(torch.cat(raw_scales, dim=0))
    assert torch.equal(fused_s.view(torch.uint8), expected_swizzled_3n)
    assert torch.equal(fused_b, torch.cat(orig_biases, dim=0))

    quant_calls = []
    mm_calls = []

    def fake_mxfp8_quant(x_2d):
        quant_calls.append(x_2d.shape)
        a = x_2d.to(torch.float8_e4m3fn)
        s = torch.full(
            (_swizzled_scale_numel(x_2d.shape[0], x_2d.shape[1]),),
            127,
            dtype=torch.uint8,
        )
        return a, s

    def fake_mxfp8_mm(a, a_scale, weight, weight_scale, *, bias, output_dtype):
        mm_calls.append((a.shape, weight.shape, bias.shape))
        out = a.float() @ weight.float().t()
        if bias is not None:
            out = out + bias.float()
        return out.to(output_dtype)

    fake_triton_mod = types.ModuleType(
        "sglang.kernels.ops.quantization.mxfp8_swizzled_triton"
    )
    fake_triton_mod.can_use_mxfp8_swizzled = lambda t: True
    fake_triton_mod.mxfp8_quantize_swizzled = fake_mxfp8_quant
    monkeypatch.setitem(
        __import__("sys").modules,
        "sglang.kernels.ops.quantization.mxfp8_swizzled_triton",
        fake_triton_mod,
    )
    monkeypatch.setattr(mxfp8_online_mod, "mxfp8_scaled_mm", fake_mxfp8_mm)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: True,
    )

    x = torch.randn(1, 5, dim, dtype=torch.bfloat16)
    q, k, v = block._project_qkv(x)
    assert len(quant_calls) == 1
    assert len(mm_calls) == 1
    assert mm_calls[0][1] == (3 * dim, dim)
    a_ref = x.reshape(-1, dim).to(torch.float8_e4m3fn).float()
    for got, w, b in zip((q, k, v), orig_weights, orig_biases):
        ref = (a_ref @ w.float().t() + b.float()).to(torch.bfloat16).view(1, 5, dim)
        assert torch.equal(got, ref)

    # Cloning one layer's weight_scale invalidates fusion.
    block.to_v.weight_scale.data = block.to_v.weight_scale.data.clone()
    assert block._fused_qkv_quantized(torch.device("cpu")) is None

    # 2. N = 192 (NOT divisible by 128): declines weight packing, but still shares
    # 1x mxfp8_quantize_swizzled across the 3 projections.
    dim_unaligned = 192
    block2 = _make_wan_block(dim=dim_unaligned, num_heads=3, quant_config=MXFP8Config())
    for layer in (block2.to_q, block2.to_k, block2.to_v):
        layer.mxfp8 = True
        layer.weight = torch.nn.Parameter(
            torch.zeros(dim_unaligned, dim_unaligned, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.full(
                (_swizzled_scale_numel(dim_unaligned, dim_unaligned),),
                127,
                dtype=torch.uint8,
            ).view(torch.float8_e8m0fnu),
            requires_grad=False,
        )
        layer.bias = torch.nn.Parameter(
            torch.zeros(dim_unaligned, dtype=torch.bfloat16), requires_grad=False
        )
        layer.input_scale = None

    block2.fuse_qkv_weights()
    assert not block2.qkv_fusable
    assert block2._fused_qkv_quantized(torch.device("cpu")) is None

    quant_calls.clear()
    mm_calls.clear()
    x2 = torch.randn(1, 4, dim_unaligned, dtype=torch.bfloat16)
    q2, k2, v2 = block2._project_qkv(x2)
    assert len(quant_calls) == 1
    assert len(mm_calls) == 3
    assert q2.shape == k2.shape == v2.shape == (1, 4, dim_unaligned)


def test_fp8_prequant_tuple_unpack(monkeypatch) -> None:
    monkeypatch.setattr(fp8_mod, "_is_cuda", True)
    config = Fp8Config()
    method = Fp8LinearMethod(config)
    method.cutlass_fp8_supported = True
    method.use_marlin = False
    method.use_gfx1250_triton_fp8 = False

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.zeros(64, 32, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.ones(1, 32, dtype=torch.float32), requires_grad=False
    )
    layer.input_scale = None

    assert online_fp8_takes_prequant(method, layer)

    method.cutlass_fp8_supported = False
    assert not online_fp8_takes_prequant(method, layer)
    method.cutlass_fp8_supported = True

    layer.input_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    assert not online_fp8_takes_prequant(method, layer)
    layer.input_scale = None

    # Clean 2-tuple and 3-tuple unpacking, including non-contiguous qx and
    # bias-inferred FP16 output dtype.
    seen = []

    def fake_apply_fp8_linear(**kwargs):
        seen.append(kwargs)
        return torch.zeros(
            *kwargs["input"].shape[:-1], 32, dtype=kwargs["pre_quant_output_dtype"]
        )

    monkeypatch.setattr(fp8_mod, "apply_fp8_linear", fake_apply_fp8_linear)

    qx_noncontig = torch.zeros(64, 4, dtype=torch.float8_e4m3fn).t()
    assert not qx_noncontig.is_contiguous()
    sx = torch.ones(4, 1, dtype=torch.float32)

    out_bf16 = method.apply(layer, (qx_noncontig, sx), bias=None)
    assert out_bf16.dtype == torch.bfloat16
    assert seen[-1]["input"].is_contiguous()
    assert seen[-1]["pre_quant_output_dtype"] == torch.bfloat16

    fp16_bias = torch.zeros(32, dtype=torch.float16)
    out_fp16 = method.apply(layer, (qx_noncontig, sx), bias=fp16_bias)
    assert out_fp16.dtype == torch.float16
    assert seen[-1]["pre_quant_output_dtype"] == torch.float16

    out_explicit = method.apply(layer, (qx_noncontig, sx, torch.float16), bias=None)
    assert out_explicit.dtype == torch.float16
    assert seen[-1]["pre_quant_output_dtype"] == torch.float16

    with pytest.raises(ValueError, match="length 2 or 3"):
        method.apply(layer, (qx_noncontig,), bias=None)


def test_wan_unfused_fp8_qkv_shares_activation_quant_in_exact_mode(
    single_process_model_parallel, monkeypatch
) -> None:
    dim = 128
    block = _make_wan_block(dim=dim, num_heads=4, quant_config=Fp8Config())
    for i, layer in enumerate((block.to_q, block.to_k, block.to_v)):
        _populate_fp8_layer(layer, seed=70 + i)

    monkeypatch.setattr(fp8_mod, "_is_cuda", True)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: False,
    )

    quant_calls = []
    linear_calls = []

    def fake_per_token_quant(x_2d):
        quant_calls.append(x_2d.shape)
        return x_2d.to(torch.float8_e4m3fn), torch.ones(x_2d.shape[0], 1)

    def fake_apply_fp8_linear(**kwargs):
        linear_calls.append(kwargs["input"].dtype)
        return torch.zeros(
            *kwargs["input"].shape[:-1], kwargs["weight"].shape[1], dtype=torch.bfloat16
        )

    monkeypatch.setattr(
        "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
        fake_per_token_quant,
    )
    monkeypatch.setattr(fp8_mod, "apply_fp8_linear", fake_apply_fp8_linear)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    x = torch.randn(1, 4, dim, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    q, k, v = block._project_qkv(x)
    assert len(quant_calls) == 1
    assert linear_calls == [torch.float8_e4m3fn] * 3
    assert q.shape == k.shape == v.shape == (1, 4, dim)


def test_mxfp8_config_ignored_layers_and_online_loader_forwarding(monkeypatch) -> None:
    from sglang.multimodal_gen.runtime.loader import transformer_load_utils as tlu

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.current_platform.is_mps",
        lambda: False,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.current_platform.is_npu",
        lambda: False,
    )

    cfg = MXFP8Config(ignored_layers=["proj_out", "adaln_proj"])
    layer = LinearBase(input_size=64, output_size=32)
    assert isinstance(cfg.get_quant_method(layer, "proj_out"), UnquantizedLinearMethod)
    assert isinstance(
        cfg.get_quant_method(layer, "blocks.0.adaln_proj.linear"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        cfg.get_quant_method(layer, "blocks.0.to_q"),
        MXFP8OnlineLinearMethod,
    )

    # Serialized MXFP8 checkpoints must ignore SGLANG_FP8_IGNORED_LAYERS /
    # ignored_layers here so checkpoint markers remain authoritative and
    # scaled FP8 weights are never silently loaded as raw BF16 without scales.
    with monkeypatch.context() as mp:
        mp.setenv("SGLANG_FP8_IGNORED_LAYERS", "blocks.0.attn.out_proj")
        serialized_cfg = MXFP8Config(
            is_checkpoint_fp8_serialized=True,
            ignored_layers=["blocks.0.attn.out_proj"],
        )
        assert isinstance(
            serialized_cfg.get_quant_method(layer, "blocks.0.attn.out_proj"),
            ComfyMXFP8LinearMethod,
        )

    arch_config = SimpleNamespace(
        param_names_mapping={},
        reverse_param_names_mapping={},
        quant_ignore_remap={},
    )
    server_args = SimpleNamespace(
        quantization="mxfp8",
        quantization_ignored_layers=["proj_out"],
        quantization_overrides=None,
        transformer_weights_path=None,
        pipeline_config=SimpleNamespace(
            dit_config=SimpleNamespace(arch_config=arch_config)
        ),
    )
    resolved = tlu._resolve_quant_config(
        hf_config={},
        server_args=server_args,
        safetensors_list=[],
        component_model_path="/unused",
    )
    assert isinstance(resolved, MXFP8Config)
    assert resolved.ignored_layers == ["proj_out"]


def test_mxfp8_scaled_mm_safe_bias_handling(monkeypatch) -> None:
    fake_scaling = SimpleNamespace(BlockWise1x32="BlockWise1x32")
    fake_swizzle = SimpleNamespace(SWIZZLE_32_4_4="SWIZZLE_32_4_4")
    monkeypatch.setattr(torch.nn.functional, "ScalingType", fake_scaling, raising=False)
    monkeypatch.setattr(torch.nn.functional, "SwizzleType", fake_swizzle, raising=False)
    monkeypatch.setattr(mxfp8_online_mod, "_is_cuda_graph_capturing", lambda: False)

    a = torch.ones(4, 32, dtype=torch.float8_e4m3fn)
    a_scale = torch.full((_swizzled_scale_numel(4, 32),), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    w = torch.ones(16, 32, dtype=torch.float8_e4m3fn)
    w_scale = torch.full((_swizzled_scale_numel(16, 32),), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    bias_bf16 = torch.arange(16, dtype=torch.bfloat16)

    # Case 1: Native fused bias succeeds -> latches True and keeps fusing.
    seen_biases = []

    def ok_scaled_mm(mat_a, mat_b, *, bias=None, output_dtype=torch.bfloat16, **_kw):
        seen_biases.append(bias)
        base = torch.ones(mat_a.shape[0], mat_b.shape[1], dtype=output_dtype)
        return base + bias if bias is not None else base

    monkeypatch.setattr(torch.nn.functional, "scaled_mm", ok_scaled_mm, raising=False)
    monkeypatch.setattr(mxfp8_online_mod, "_MXFP8_FUSED_BIAS_SUPPORTED", None)
    out1 = mxfp8_scaled_mm(
        a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.bfloat16
    )
    assert mxfp8_online_mod._MXFP8_FUSED_BIAS_SUPPORTED is True
    assert seen_biases[-1] is not None
    assert torch.equal(out1, torch.ones(4, 16, dtype=torch.bfloat16) + bias_bf16)

    # Case 2: Incompatible output_dtype (float32) or bias dtype -> bypasses fused bias cleanly.
    seen_biases.clear()
    out_f32 = mxfp8_scaled_mm(
        a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.float32
    )
    assert seen_biases == [None]
    assert out_f32.dtype == torch.float32
    assert torch.equal(
        out_f32, torch.ones(4, 16, dtype=torch.float32) + bias_bf16.float()
    )

    # Case 3: cuBLASLt rejects fused bias -> latches False and falls back cleanly.
    seen_biases.clear()

    def rejecting_scaled_mm(
        mat_a, mat_b, *, bias=None, output_dtype=torch.bfloat16, **_kw
    ):
        seen_biases.append(bias)
        if bias is not None:
            raise RuntimeError("Bias not supported yet")
        return torch.ones(mat_a.shape[0], mat_b.shape[1], dtype=output_dtype)

    monkeypatch.setattr(
        torch.nn.functional, "scaled_mm", rejecting_scaled_mm, raising=False
    )
    monkeypatch.setattr(mxfp8_online_mod, "_MXFP8_FUSED_BIAS_SUPPORTED", None)
    out_fb1 = mxfp8_scaled_mm(
        a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.bfloat16
    )
    assert mxfp8_online_mod._MXFP8_FUSED_BIAS_SUPPORTED is False
    assert (
        len(seen_biases) == 2 and seen_biases[0] is not None and seen_biases[1] is None
    )
    assert torch.equal(out_fb1, torch.ones(4, 16, dtype=torch.bfloat16) + bias_bf16)

    # Subsequent call skips the failing probe completely.
    seen_biases.clear()
    out_fb2 = mxfp8_scaled_mm(
        a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.bfloat16
    )
    assert seen_biases == [None]
    assert torch.equal(out_fb2, out_fb1)

    # Case 4: Unrelated transient errors (e.g. OOM) must propagate without
    # permanently disabling fused bias.
    def oom_scaled_mm(mat_a, mat_b, *, bias=None, output_dtype=torch.bfloat16, **_kw):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch.nn.functional, "scaled_mm", oom_scaled_mm, raising=False)
    monkeypatch.setattr(mxfp8_online_mod, "_MXFP8_FUSED_BIAS_SUPPORTED", None)
    with pytest.raises(torch.OutOfMemoryError, match="out of memory"):
        mxfp8_scaled_mm(
            a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.bfloat16
        )
    assert mxfp8_online_mod._MXFP8_FUSED_BIAS_SUPPORTED is None

    def generic_cuda_err_scaled_mm(
        mat_a, mat_b, *, bias=None, output_dtype=torch.bfloat16, **_kw
    ):
        raise RuntimeError("CUDA error: misaligned address")

    monkeypatch.setattr(
        torch.nn.functional, "scaled_mm", generic_cuda_err_scaled_mm, raising=False
    )
    with pytest.raises(RuntimeError, match="misaligned address"):
        mxfp8_scaled_mm(
            a, a_scale, w, w_scale, bias=bias_bf16, output_dtype=torch.bfloat16
        )
    assert mxfp8_online_mod._MXFP8_FUSED_BIAS_SUPPORTED is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_wan_fp8_qkv_fusion_cuda_parity(
    single_process_model_parallel, monkeypatch
) -> None:
    from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

    if not current_platform.is_cuda() or not cutlass_fp8_supported():
        pytest.skip("CUDA CUTLASS FP8 GEMM required for FP8 QKV fusion")
    dim = 512
    block = _make_wan_block(dim=dim, num_heads=8, quant_config=Fp8Config()).to(
        device="cuda", dtype=torch.bfloat16
    )
    g = torch.Generator(device="cpu").manual_seed(123)
    for layer in (block.to_q, block.to_k, block.to_v):
        layer.weight.copy_(
            (torch.randn(dim, dim, generator=g) * 0.02).to("cuda", torch.bfloat16)
        )
        layer.bias.copy_(
            (torch.randn(dim, generator=g) * 0.02).to("cuda", torch.bfloat16)
        )
        layer.quant_method.process_weights_after_loading(layer)

    x = torch.randn(1, 256, dim, generator=g).to("cuda", torch.bfloat16)
    ref_q, _ = block.to_q(x)
    ref_k, _ = block.to_k(x)
    ref_v, _ = block.to_v(x)

    # Exact mode (unfused GEMM + 1x shared activation quant) must be bit-identical.
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: False,
    )
    ex_q, ex_k, ex_v = block._project_qkv(x)
    assert torch.equal(ex_q, ref_q)
    assert torch.equal(ex_k, ref_k)
    assert torch.equal(ex_v, ref_v)

    # Fused 1-GEMM FP8 projection matches unfused 3-GEMM within tiny accumulation rounding.
    block.fuse_qkv_weights()
    assert block._fused_qkv_quantized(x.device) is not None
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: True,
    )
    fq, fk, fv = block._project_qkv(x)
    for got, ref in zip((fq, fk, fv), (ref_q, ref_k, ref_v)):
        rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 1e-2, f"fused FP8 QKV relative diff too large: {rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_wan_mxfp8_qkv_fusion_sm100_parity(
    single_process_model_parallel, monkeypatch
) -> None:
    if not current_platform.is_cuda() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuBLASLt MXFP8 block scaling requires NVIDIA Blackwell or newer")

    dim = 512
    block = _make_wan_block(dim=dim, num_heads=8, quant_config=MXFP8Config()).to(
        device="cuda", dtype=torch.bfloat16
    )
    g = torch.Generator(device="cpu").manual_seed(456)
    bf16_weights = []
    bf16_biases = []
    for layer in (block.to_q, block.to_k, block.to_v):
        w = (torch.randn(dim, dim, generator=g) * 0.02).to("cuda", torch.bfloat16)
        b = (torch.randn(dim, generator=g) * 0.02).to("cuda", torch.bfloat16)
        layer.weight.copy_(w)
        layer.bias.copy_(b)
        bf16_weights.append(w)
        bf16_biases.append(b)
        layer.quant_method.process_weights_after_loading(layer)
        assert layer.mxfp8

    x = torch.randn(1, 256, dim, generator=g).to("cuda", torch.bfloat16)
    ref_q, _ = block.to_q(x)
    ref_k, _ = block.to_k(x)
    ref_v, _ = block.to_v(x)

    block.fuse_qkv_weights()
    assert block._qkv_fusion_kind == "mxfp8"
    assert block._fused_qkv_quantized(x.device) is not None
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.dits.wanvideo.request_allows_lossless",
        lambda: True,
    )
    fq, fk, fv = block._project_qkv(x)
    for got, ref, w, b in zip(
        (fq, fk, fv), (ref_q, ref_k, ref_v), bf16_weights, bf16_biases
    ):
        rel_unfused = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel_unfused < 1e-2, f"fused MXFP8 QKV vs unfused diff: {rel_unfused}"
        bf16_ref = x.float() @ w.float().t() + b.float()
        rel_bf16 = ((got.float() - bf16_ref).norm() / bf16_ref.norm()).item()
        assert rel_bf16 < 0.05, f"fused MXFP8 QKV vs BF16 ref diff: {rel_bf16}"
