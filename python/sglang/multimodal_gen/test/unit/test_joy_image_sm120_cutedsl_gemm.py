# SPDX-License-Identifier: Apache-2.0
"""Unit tests for JoyImage SM120 CuTe-DSL GEMMs, GELU-tanh, and gated residual."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.joy_image_sm120_gemm_site import (
    _WARMED_KEYS,
    JOY_IMAGE_SM120_GEMM,
    _load_quack_joy_image_sm120,
    _select_gated_residual_tag,
    _select_gelu_tag,
    _select_qkv_tag,
    can_use_joy_image_sm120_linear,
    can_use_joy_image_sm120_linear_gated_residual,
    can_use_joy_image_sm120_linear_gelu,
    joy_image_sm120_bf16_linear,
    joy_image_sm120_linear_gated_residual,
    joy_image_sm120_linear_gelu_tanh,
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
    return _load_quack_joy_image_sm120() is not None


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


class _FakeMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, device: torch.device) -> None:
        super().__init__()
        self.fc_in = _FakeLinear(dim, hidden, device)
        self.act = nn.GELU(approximate="tanh")
        self.fc_out = _FakeLinear(hidden, dim, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.act(self.fc_in(x)[0]))[0]


def test_tile_selectors_cover_joy_image_buckets():
    assert _select_qkv_tag(128, 4096, 12288) is None
    assert _select_qkv_tag(1047, 4096, 12288) == "128x160"
    assert _select_qkv_tag(1024, 4096, 12288) == "128x192"
    assert _select_qkv_tag(8192, 4096, 12288) == "128x192"
    assert _select_qkv_tag(8192, 4096, 4096) is None

    assert _select_gelu_tag(64, 4096, 16384) is None
    assert _select_gelu_tag(512, 4096, 16384) == "128x192"
    assert _select_gelu_tag(1047, 4096, 16384) == "128x160_sw"
    assert _select_gelu_tag(1024, 4096, 16384) == "128x128_pp"
    assert _select_gelu_tag(8192, 4096, 16384) == "128x128_pp"
    assert _select_gelu_tag(12288, 4096, 16384) == "128x192"

    assert _select_gated_residual_tag(1047, 4096, 4096) is None
    assert _select_gated_residual_tag(2048, 4096, 4096) == "128x128_pp"
    assert _select_gated_residual_tag(8192, 4096, 4096) == "128x128_pp"
    assert _select_gated_residual_tag(4096, 16384, 4096) is None
    assert _select_gated_residual_tag(8192, 16384, 4096) == "128x128_pp"


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
@torch.inference_mode()
def test_fp64_oracle_accuracy_all_three_ops():
    torch.manual_seed(42)
    dev = torch.device("cuda")

    # 1. QKV Linear + Bias (non-multiple-of-128 M=1047)
    x_qkv = torch.randn(1, 1047, 4096, device=dev, dtype=torch.bfloat16) * 0.1
    w_qkv = torch.randn(12288, 4096, device=dev, dtype=torch.bfloat16) * 0.02
    b_qkv = torch.randn(12288, device=dev, dtype=torch.bfloat16) * 0.01
    ref_qkv = x_qkv.double() @ w_qkv.double().t() + b_qkv.double()
    base_qkv = F.linear(x_qkv, w_qkv, b_qkv)
    cand_qkv = joy_image_sm120_bf16_linear(x_qkv, w_qkv, b_qkv)
    assert cand_qkv.shape == base_qkv.shape
    rms_base = (base_qkv.double() - ref_qkv).pow(2).mean().sqrt().item()
    rms_cand = (cand_qkv.double() - ref_qkv).pow(2).mean().sqrt().item()
    assert rms_cand <= rms_base * 1.05

    # 2. Text MLP Linear + Bias + GELU-tanh (eliminates intermediate BF16 cast)
    w_ff = torch.randn(16384, 4096, device=dev, dtype=torch.bfloat16) * 0.02
    b_ff = torch.randn(16384, device=dev, dtype=torch.bfloat16) * 0.01
    ref_gelu = F.gelu(
        x_qkv.double() @ w_ff.double().t() + b_ff.double(), approximate="tanh"
    )
    base_gelu = F.gelu(F.linear(x_qkv, w_ff, b_ff), approximate="tanh")
    cand_gelu = joy_image_sm120_linear_gelu_tanh(x_qkv, w_ff, b_ff)
    rms_base_g = (base_gelu.double() - ref_gelu).pow(2).mean().sqrt().item()
    rms_cand_g = (cand_gelu.double() - ref_gelu).pow(2).mean().sqrt().item()
    assert rms_cand_g <= rms_base_g * 0.70

    # 3. Gated Residual + Linear + Bias (B=1, M=2048, K=4096, N=4096)
    x_proj = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16) * 0.1
    w_proj = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16) * 0.02
    b_proj = torch.randn(4096, device=dev, dtype=torch.bfloat16) * 0.01
    res = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16) * 0.2
    ref_res = (
        res.double()
        + (x_proj.double() @ w_proj.double().t() + b_proj.double())
        * gate.unsqueeze(1).double()
    )
    base_res = torch.addcmul(res, F.linear(x_proj, w_proj, b_proj), gate.unsqueeze(1))
    cand_res = joy_image_sm120_linear_gated_residual(x_proj, w_proj, b_proj, res, gate)
    assert cand_res.shape == res.shape
    rms_base_r = (base_res.double() - ref_res).pow(2).mean().sqrt().item()
    rms_cand_r = (cand_res.double() - ref_res).pow(2).mean().sqrt().item()
    assert rms_cand_r <= rms_base_r * 1.05


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
def test_guards_and_quality_toggle():
    dev = torch.device("cuda")
    qkv = _FakeLinear(4096, 12288, dev).eval()
    proj = _FakeLinear(4096, 4096, dev).eval()
    mlp = _FakeMLP(4096, 16384, dev).eval()
    JOY_IMAGE_SM120_GEMM.mark(mlp)

    x_img = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16)
    res_img = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)

    # Grad enabled must reject
    assert not can_use_joy_image_sm120_linear(qkv, x_img)
    assert not can_use_joy_image_sm120_linear_gelu(mlp, x_img)
    assert not can_use_joy_image_sm120_linear_gated_residual(proj, x_img, res_img, gate)

    with torch.inference_mode():
        assert can_use_joy_image_sm120_linear(qkv, x_img)
        assert can_use_joy_image_sm120_linear_gelu(mlp, x_img)
        assert can_use_joy_image_sm120_linear_gated_residual(proj, x_img, res_img, gate)

        # B > 1 must reject gated residual (gate varies per batch element)
        x_b2 = torch.randn(2, 2048, 4096, device=dev, dtype=torch.bfloat16)
        res_b2 = torch.randn(2, 2048, 4096, device=dev, dtype=torch.bfloat16)
        gate_b2 = torch.randn(2, 4096, device=dev, dtype=torch.bfloat16)
        assert not can_use_joy_image_sm120_linear_gated_residual(
            proj, x_b2, res_b2, gate_b2
        )

        # LoRA active must reject
        qkv.lora_active = True
        assert not can_use_joy_image_sm120_linear(qkv, x_img)
        qkv.lora_active = False

        # TP > 1 must reject
        proj.tp_size = 2
        assert not can_use_joy_image_sm120_linear_gated_residual(
            proj, x_img, res_img, gate
        )
        proj.tp_size = 1

        # Forward hook must reject
        handle = mlp.fc_in.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert not can_use_joy_image_sm120_linear_gelu(mlp, x_img)
        finally:
            handle.remove()

        # Quality toggle isolation ("exact" unmounts, "lossless" mounts)
        toggle_quality_fusions([mlp], "exact")
        assert not JOY_IMAGE_SM120_GEMM.is_enabled(mlp)
        toggle_quality_fusions([mlp], "lossless")
        assert JOY_IMAGE_SM120_GEMM.is_enabled(mlp)
        toggle_quality_fusions([mlp], "exact")
        assert not JOY_IMAGE_SM120_GEMM.is_enabled(mlp)


@pytest.mark.skipif(not _requires_sm120_quack(), reason="requires SM120 + quack")
@torch.inference_mode()
def test_cuda_graph_capture_guard_and_replay_exactness():
    torch.manual_seed(7)
    dev = torch.device("cuda")
    qkv = _FakeLinear(4096, 12288, dev).eval()
    proj = _FakeLinear(4096, 4096, dev).eval()
    mlp = _FakeMLP(4096, 16384, dev).eval()

    x = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16) * 0.1
    res = torch.randn(1, 2048, 4096, device=dev, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16) * 0.2

    # Cold stream-capture guard must reject unwarmed keys
    saved = set(_WARMED_KEYS)
    _WARMED_KEYS.clear()
    try:
        g_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cold):
            cold_ok = can_use_joy_image_sm120_linear_gated_residual(proj, x, res, gate)
        assert not cold_ok
    finally:
        _WARMED_KEYS.update(saved)

    # Warm all three ops outside capture, then capture and replay with mutated inputs
    joy_image_sm120_bf16_linear(x, qkv.weight, qkv.bias)
    joy_image_sm120_linear_gelu_tanh(x, mlp.fc_in.weight, mlp.fc_in.bias)
    joy_image_sm120_linear_gated_residual(x, proj.weight, proj.bias, res, gate)

    x_buf = x.clone()
    res_buf = res.clone()
    gate_buf = gate.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_qkv = joy_image_sm120_bf16_linear(x_buf, qkv.weight, qkv.bias)
        out_gelu = joy_image_sm120_linear_gelu_tanh(
            x_buf, mlp.fc_in.weight, mlp.fc_in.bias
        )
        out_res = joy_image_sm120_linear_gated_residual(
            x_buf, proj.weight, proj.bias, res_buf, gate_buf
        )

    x_new = torch.randn_like(x) * 0.1
    res_new = torch.randn_like(res) * 0.5
    gate_new = torch.randn_like(gate) * 0.2
    x_buf.copy_(x_new)
    res_buf.copy_(res_new)
    gate_buf.copy_(gate_new)
    g.replay()

    ref_qkv = joy_image_sm120_bf16_linear(x_new, qkv.weight, qkv.bias)
    ref_gelu = joy_image_sm120_linear_gelu_tanh(x_new, mlp.fc_in.weight, mlp.fc_in.bias)
    ref_res = joy_image_sm120_linear_gated_residual(
        x_new, proj.weight, proj.bias, res_new, gate_new
    )
    assert torch.equal(out_qkv, ref_qkv)
    assert torch.equal(out_gelu, ref_gelu)
    assert torch.equal(out_res, ref_res)
