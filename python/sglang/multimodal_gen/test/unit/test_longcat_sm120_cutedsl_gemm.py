# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LongCat-Image SM120 CuTe-DSL GEMMs, direct-cat GELU, and gated residual."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.longcat_sm120_gemm_site import (
    _WARMED_KEYS,
    LONGCAT_SM120_GEMM,
    _load_quack_longcat_sm120,
    _select_gated_residual_tag,
    _select_gelu_tag,
    _select_qkv_tag,
    can_use_longcat_sm120_linear_gated_residual,
    can_use_longcat_sm120_linear_gelu,
    can_use_longcat_sm120_linear_gelu_into_cat,
    can_use_longcat_sm120_packed_qkv,
    longcat_sm120_bf16_linear,
    longcat_sm120_linear_gated_residual,
    longcat_sm120_linear_gelu_tanh,
    longcat_sm120_linear_gelu_tanh_into_cat,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)


def _requires_sm120_quack() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    arch = current_arch()
    if arch.cuda is None or not arch.cuda.is_sm(12, 0):
        return False
    return _load_quack_longcat_sm120() is not None


class _FakeLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_dim, in_dim, device=device, dtype=torch.bfloat16) * 0.02,
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.randn(out_dim, device=device, dtype=torch.bfloat16) * 0.01,
            requires_grad=False,
        )
        self.tp_size = 1
        self.lora_active = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight, self.bias), None


def test_tile_selectors_cover_longcat_buckets():
    assert _select_qkv_tag(512, 3072, 9216) is None
    assert _select_qkv_tag(4096, 3072, 9216) == "128x160"
    assert _select_qkv_tag(4608, 3072, 9216) == "cublas"
    assert _select_qkv_tag(16384, 3072, 9216) == "128x192"
    assert _select_qkv_tag(16896, 3072, 9216) == "128x192_sw"

    assert _select_gelu_tag(64, 3072, 12288) is None
    assert _select_gelu_tag(512, 3072, 12288) == "128x160"
    assert _select_gelu_tag(4096, 3072, 12288) == "128x192"
    assert _select_gelu_tag(4608, 3072, 12288) == "128x160"
    assert _select_gelu_tag(16896, 3072, 12288) == "128x192_sw"

    assert _select_gated_residual_tag(512, 3072, 3072) is None
    assert _select_gated_residual_tag(4096, 3072, 3072) == "128x192_sw"
    assert _select_gated_residual_tag(16384, 3072, 3072) == "128x192"
    assert _select_gated_residual_tag(4096, 12288, 3072) == "128x192"
    assert _select_gated_residual_tag(4608, 15360, 3072) is None
    assert _select_gated_residual_tag(16896, 15360, 3072) == "128x160_sw"


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
@torch.inference_mode()
def test_fp64_oracle_and_direct_cat_exactness():
    torch.manual_seed(17)
    dev = torch.device("cuda")

    # 1. Zero-copy strided TMA D direct-cat GELU-tanh
    x_sgl = torch.randn(1, 4608, 3072, device=dev, dtype=torch.bfloat16) * 0.1
    attn_out = torch.randn(1, 4608, 3072, device=dev, dtype=torch.bfloat16) * 0.1
    w_mlp = torch.randn(12288, 3072, device=dev, dtype=torch.bfloat16) * 0.02
    b_mlp = torch.randn(12288, device=dev, dtype=torch.bfloat16) * 0.01

    cat_buf = longcat_sm120_linear_gelu_tanh_into_cat(x_sgl, w_mlp, b_mlp, 3072)
    cat_buf[..., :3072].copy_(attn_out)
    ref_mlp = longcat_sm120_linear_gelu_tanh(x_sgl, w_mlp, b_mlp)
    assert torch.equal(cat_buf[..., 3072:], ref_mlp)
    assert torch.equal(cat_buf[..., :3072], attn_out)

    ref64_g = F.gelu(
        x_sgl.double() @ w_mlp.double().t() + b_mlp.double(), approximate="tanh"
    )
    base_g = F.gelu(F.linear(x_sgl, w_mlp, b_mlp), approximate="tanh")
    rms_base_g = (base_g.double() - ref64_g).pow(2).mean().sqrt().item()
    rms_cand_g = (cat_buf[..., 3072:].double() - ref64_g).pow(2).mean().sqrt().item()
    assert rms_cand_g <= rms_base_g * 0.70

    # 2. Packed QKV shared storage (zero extra VRAM)
    to_q = _FakeLinear(3072, 3072, dev).eval()
    to_k = _FakeLinear(3072, 3072, dev).eval()
    to_v = _FakeLinear(3072, 3072, dev).eval()
    x_img = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16) * 0.1
    q_ref = F.linear(x_img, to_q.weight, to_q.bias)
    k_ref = F.linear(x_img, to_k.weight, to_k.bias)
    v_ref = F.linear(x_img, to_v.weight, to_v.bias)
    packed = can_use_longcat_sm120_packed_qkv(to_q, to_k, to_v, x_img)
    assert packed is not None
    w_qkv, b_qkv = packed
    assert (
        to_q.weight.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()
    )
    assert (
        to_k.weight.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()
    )
    assert (
        to_v.weight.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()
    )
    # Exact individual linears stay bit-identical after packing
    assert torch.equal(F.linear(x_img, to_q.weight, to_q.bias), q_ref)
    assert torch.equal(F.linear(x_img, to_k.weight, to_k.bias), k_ref)
    assert torch.equal(F.linear(x_img, to_v.weight, to_v.bias), v_ref)
    qkv = longcat_sm120_bf16_linear(x_img, w_qkv, b_qkv)
    ref64_qkv = x_img.double() @ w_qkv.double().t() + b_qkv.double()
    rms_base_q = (
        (torch.cat([q_ref, k_ref, v_ref], dim=-1).double() - ref64_qkv)
        .pow(2)
        .mean()
        .sqrt()
        .item()
    )
    rms_cand_q = (qkv.double() - ref64_qkv).pow(2).mean().sqrt().item()
    assert rms_cand_q <= rms_base_q * 1.05

    # 3. Gated residual epilogue
    w_out = torch.randn(3072, 3072, device=dev, dtype=torch.bfloat16) * 0.02
    b_out = torch.randn(3072, device=dev, dtype=torch.bfloat16) * 0.01
    res = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(1, 3072, device=dev, dtype=torch.bfloat16) * 0.2
    ref64_r = (
        res.double()
        + (x_img.double() @ w_out.double().t() + b_out.double())
        * gate.unsqueeze(1).double()
    )
    base_r = torch.addcmul(res, F.linear(x_img, w_out, b_out), gate.unsqueeze(1))
    cand_r = longcat_sm120_linear_gated_residual(x_img, w_out, b_out, res, gate)
    rms_base_r = (base_r.double() - ref64_r).pow(2).mean().sqrt().item()
    rms_cand_r = (cand_r.double() - ref64_r).pow(2).mean().sqrt().item()
    assert rms_cand_r <= rms_base_r * 1.05


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
def test_guards_and_quality_toggle():
    dev = torch.device("cuda")
    proj_mlp = _FakeLinear(3072, 12288, dev).eval()
    to_out = _FakeLinear(3072, 3072, dev).eval()
    to_q = _FakeLinear(3072, 3072, dev).eval()
    to_k = _FakeLinear(3072, 3072, dev).eval()
    to_v = _FakeLinear(3072, 3072, dev).eval()
    LONGCAT_SM120_GEMM.mark(proj_mlp)

    x = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16)
    res = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(1, 3072, device=dev, dtype=torch.bfloat16)

    # Grad enabled must reject
    assert not can_use_longcat_sm120_linear_gelu(proj_mlp, x)
    assert not can_use_longcat_sm120_linear_gelu_into_cat(proj_mlp, x, 3072)
    assert not can_use_longcat_sm120_linear_gated_residual(to_out, x, res, gate)
    assert can_use_longcat_sm120_packed_qkv(to_q, to_k, to_v, x) is None

    with torch.inference_mode():
        assert can_use_longcat_sm120_linear_gelu(proj_mlp, x)
        assert can_use_longcat_sm120_linear_gelu_into_cat(proj_mlp, x, 3072)
        assert can_use_longcat_sm120_linear_gated_residual(to_out, x, res, gate)

        # B > 1 must reject gated residual
        x2 = torch.randn(2, 4096, 3072, device=dev, dtype=torch.bfloat16)
        res2 = torch.randn(2, 4096, 3072, device=dev, dtype=torch.bfloat16)
        g2 = torch.randn(2, 3072, device=dev, dtype=torch.bfloat16)
        assert not can_use_longcat_sm120_linear_gated_residual(to_out, x2, res2, g2)

        # LoRA / TP / forward hooks must reject
        proj_mlp.lora_active = True
        assert not can_use_longcat_sm120_linear_gelu_into_cat(proj_mlp, x, 3072)
        proj_mlp.lora_active = False

        to_out.tp_size = 2
        assert not can_use_longcat_sm120_linear_gated_residual(to_out, x, res, gate)
        to_out.tp_size = 1

        handle = to_k.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert can_use_longcat_sm120_packed_qkv(to_q, to_k, to_v, x) is None
        finally:
            handle.remove()

        # Quality toggle isolation
        toggle_quality_fusions([proj_mlp], "exact")
        assert not LONGCAT_SM120_GEMM.is_enabled(proj_mlp)
        toggle_quality_fusions([proj_mlp], "lossless")
        assert LONGCAT_SM120_GEMM.is_enabled(proj_mlp)
        toggle_quality_fusions([proj_mlp], "exact")
        assert not LONGCAT_SM120_GEMM.is_enabled(proj_mlp)


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
@torch.inference_mode()
def test_cuda_graph_capture_guard_and_replay_exactness():
    torch.manual_seed(23)
    dev = torch.device("cuda")
    proj_mlp = _FakeLinear(3072, 12288, dev).eval()
    to_out = _FakeLinear(3072, 3072, dev).eval()

    x = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16) * 0.1
    attn_out = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16) * 0.1
    res = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(1, 3072, device=dev, dtype=torch.bfloat16) * 0.2

    saved = set(_WARMED_KEYS)
    _WARMED_KEYS.clear()
    try:
        g_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cold):
            cold_ok = can_use_longcat_sm120_linear_gelu_into_cat(proj_mlp, x, 3072)
        assert not cold_ok
    finally:
        _WARMED_KEYS.update(saved)

    # Warm outside capture, then capture and replay with mutated inputs
    longcat_sm120_linear_gelu_tanh_into_cat(x, proj_mlp.weight, proj_mlp.bias, 3072)
    longcat_sm120_linear_gated_residual(x, to_out.weight, to_out.bias, res, gate)

    x_buf = x.clone()
    attn_buf = attn_out.clone()
    res_buf = res.clone()
    gate_buf = gate.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cb = longcat_sm120_linear_gelu_tanh_into_cat(
            x_buf, proj_mlp.weight, proj_mlp.bias, 3072
        )
        cb[..., :3072].copy_(attn_buf)
        y_res = longcat_sm120_linear_gated_residual(
            x_buf, to_out.weight, to_out.bias, res_buf, gate_buf
        )

    x_new = torch.randn_like(x) * 0.1
    attn_new = torch.randn_like(attn_out) * 0.1
    res_new = torch.randn_like(res) * 0.5
    gate_new = torch.randn_like(gate) * 0.2
    x_buf.copy_(x_new)
    attn_buf.copy_(attn_new)
    res_buf.copy_(res_new)
    gate_buf.copy_(gate_new)
    g.replay()

    ref_cb = longcat_sm120_linear_gelu_tanh_into_cat(
        x_new, proj_mlp.weight, proj_mlp.bias, 3072
    )
    ref_cb[..., :3072].copy_(attn_new)
    ref_res = longcat_sm120_linear_gated_residual(
        x_new, to_out.weight, to_out.bias, res_new, gate_new
    )
    assert torch.equal(cb, ref_cb)
    assert torch.equal(y_res, ref_res)
