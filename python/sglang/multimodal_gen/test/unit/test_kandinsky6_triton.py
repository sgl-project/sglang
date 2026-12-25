# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kandinsky6 fused Triton QK-norm+RoPE, residual+LayerNorm, and FFN GELU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    KANDINSKY6_FUSED_OPS,
    apply_matrix_rope,
    can_use_linear_gelu,
    residual_gate_fp32,
)
from sglang.kernels.ops.diffusion.norm.kandinsky6_triton import (
    can_use_kandinsky6_block_triton,
    can_use_kandinsky6_head_rmsnorm_rope,
    kandinsky6_gate_residual_and_layernorm_scale_shift_,
    kandinsky6_head_rmsnorm_rope_,
    kandinsky6_layernorm_scale_shift,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.kandinsky6 import (
    Kandinsky6FeedForward,
    Kandinsky6RoPE1D,
    Kandinsky6RoPE3D,
    _extract_cos_sin,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
_FP32_EPS = float(torch.finfo(torch.float32).eps)


def test_kandinsky6_triton_guards():
    x_cpu = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    w_cpu = torch.ones(64, dtype=torch.bfloat16)
    assert not can_use_kandinsky6_head_rmsnorm_rope(x_cpu, w_cpu)
    assert not can_use_kandinsky6_block_triton(
        torch.randn(1, 8, 64, dtype=torch.bfloat16)
    )
    if not CUDA_AVAILABLE:
        return
    x4 = torch.randn(1, 8, 4, 128, device="cuda", dtype=torch.bfloat16)
    w4 = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    x3 = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
    # Must reject while grad is enabled
    assert not can_use_kandinsky6_head_rmsnorm_rope(x4, w4)
    assert not can_use_kandinsky6_block_triton(x3)
    with torch.no_grad():
        assert can_use_kandinsky6_head_rmsnorm_rope(x4, w4)
        assert not can_use_kandinsky6_head_rmsnorm_rope(x4.transpose(1, 2), w4)
        assert not can_use_kandinsky6_head_rmsnorm_rope(
            torch.randn(1, 8, 4, 96, device="cuda", dtype=torch.bfloat16),
            torch.ones(96, device="cuda", dtype=torch.bfloat16),
        )
        assert can_use_kandinsky6_block_triton(x3)
        assert not can_use_kandinsky6_block_triton(x3.transpose(1, 2))
        assert not can_use_kandinsky6_block_triton(
            torch.empty(1, 2, 16384, device="cuda", dtype=torch.bfloat16)
        )


@requires_cuda
@pytest.mark.parametrize(
    "batch,seq,heads,head_dim", [(1, 64, 32, 128), (2, 37, 12, 128), (1, 23, 16, 64)]
)
@pytest.mark.parametrize("use_rope", [True, False])
def test_kandinsky6_head_rmsnorm_rope_matches_fp64_and_ref(
    batch, seq, heads, head_dim, use_rope
):
    torch.manual_seed(0)
    x = (
        torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16)
        * 2.0
    )
    w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) + 1.0
    cos = sin = rope_mat = None
    if use_rope:
        ang = torch.randn(batch, seq, head_dim // 2, device="cuda", dtype=torch.float32)
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        rope_mat = (
            torch.stack([cos, -sin, sin, cos], dim=-1)
            .view(batch, seq, 1, head_dim // 2, 2, 2)
            .contiguous()
        )

    # FP64 oracle
    xd = x.double()
    yd = xd * torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + _FP32_EPS) * w.double()
    if use_rope:
        cd, sd = cos.double().unsqueeze(2), sin.double().unsqueeze(2)
        ye, yo = yd[..., 0::2], yd[..., 1::2]
        oracle = torch.stack([ye * cd - yo * sd, ye * sd + yo * cd], dim=-1).flatten(-2)
        ref = apply_matrix_rope(
            F.rms_norm(x.float(), (head_dim,), w.float(), _FP32_EPS),
            rope_mat,
            torch.bfloat16,
        )
    else:
        oracle = yd
        ref = F.rms_norm(x.float(), (head_dim,), w.float(), _FP32_EPS).to(
            torch.bfloat16
        )

    with torch.no_grad():
        out = x.clone()
        kandinsky6_head_rmsnorm_rope_(out, w, cos, sin, _FP32_EPS)

    rms_trit = (out.double() - oracle).pow(2).mean().sqrt().item()
    rms_ref = (ref.double() - oracle).pow(2).mean().sqrt().item()
    assert rms_trit <= rms_ref * 1.05 + 1e-6
    torch.testing.assert_close(out, oracle.to(torch.bfloat16), atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("batch,seq,dim", [(1, 64, 4096), (2, 33, 2048), (1, 19, 384)])
@pytest.mark.parametrize("gate_scale", [1.0, 0.35])
def test_kandinsky6_gate_residual_and_ln_scale_shift(batch, seq, dim, gate_scale):
    torch.manual_seed(1)
    x = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16) * 1.5
    upd = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    gate = torch.randn(batch, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.25
    shift = torch.randn(batch, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    scale = torch.randn(batch, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    eps = 1e-5

    x_ref = residual_gate_fp32(x, upd, gate * gate_scale)
    xf = x_ref.double()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y_oracle = (xf - mean) * torch.rsqrt(var + eps) * (
        scale.double() + 1.0
    ) + shift.double()

    with torch.no_grad():
        x_in = x.clone()
        y_fused = kandinsky6_gate_residual_and_layernorm_scale_shift_(
            x_in, upd, gate, shift, scale, eps, gate_scalar_mult=gate_scale
        )
        y_standalone = kandinsky6_layernorm_scale_shift(x_in, shift, scale, eps)

    torch.testing.assert_close(x_in, x_ref, atol=1e-2, rtol=1e-2)
    if gate_scale == 1.0:
        assert torch.equal(x_in, x_ref)
    assert torch.equal(y_fused, y_standalone)
    torch.testing.assert_close(
        y_fused, y_oracle.to(torch.bfloat16), atol=2e-2, rtol=2e-2
    )


def test_kandinsky6_rope_cos_sin_matches_matrix():
    rope1d = Kandinsky6RoPE1D(dim=64, max_pos=64)
    pos1d = torch.arange(16)
    mat1 = rope1d(pos1d).unsqueeze(0)
    c1, s1 = rope1d.forward_cos_sin(pos1d)
    ec1, es1 = _extract_cos_sin(mat1)
    assert torch.equal(c1.unsqueeze(0), ec1)
    assert torch.equal(s1.unsqueeze(0), es1)

    rope3d = Kandinsky6RoPE3D(axes_dims=(16, 24, 24), max_pos=(8, 8, 8))
    pos3d = [torch.arange(2), torch.arange(3), torch.arange(4)]
    mat3 = rope3d((1, 2, 3, 4), pos3d, (1.0, 2.0, 2.0)).flatten(1, 3)
    c3, s3 = rope3d.forward_cos_sin((1, 2, 3, 4), pos3d, (1.0, 2.0, 2.0))
    ec3, es3 = _extract_cos_sin(mat3)
    assert torch.equal(c3.flatten(1, 3), ec3)
    assert torch.equal(s3.flatten(1, 3), es3)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_kandinsky6_feedforward_fused_gelu_and_lora_safety():
    torch.manual_seed(2)
    ffn = Kandinsky6FeedForward(256, 512).cuda().to(torch.bfloat16).eval()
    for p in ffn.parameters():
        p.normal_(mean=0.0, std=0.02)
    x = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16)

    # Exact mode (unmounted): bit-exact with unfused reference
    FUSED_LINEAR_GELU.unmount(ffn)
    assert not FUSED_LINEAR_GELU.is_enabled(ffn.mlp)
    y_exact = ffn(x)
    h, _ = ffn.mlp.fc_in(x)
    y_ref, _ = ffn.mlp.fc_out(ffn.mlp.act(h))
    assert torch.equal(y_exact, y_ref)

    # Mounted: uses fused cublasLt path closely matching reference
    assert FUSED_LINEAR_GELU.mount(ffn)
    assert FUSED_LINEAR_GELU.is_enabled(ffn.mlp)
    y_fused = ffn(x)
    torch.testing.assert_close(y_fused, y_ref, atol=2e-2, rtol=2e-2)

    # Dynamic LoRA on fc_in must disable the fused epilogue and preserve exact adapter delta
    wrapper = wrap_with_lora_layer(ffn.mlp.fc_in, lora_rank=4, lora_alpha=4)
    wrapper.set_lora_weights(
        torch.randn(4, 256, device="cuda", dtype=torch.bfloat16),
        torch.randn(512, 4, device="cuda", dtype=torch.bfloat16) * 0.1,
        merge_weights=False,
    )
    ffn.mlp.register_module("fc_in", wrapper)
    assert not can_use_linear_gelu(wrapper, x)
    FUSED_LINEAR_GELU.unmount(ffn)
    y_lora_ref = ffn(x)
    FUSED_LINEAR_GELU.mount(ffn)
    assert torch.equal(ffn(x), y_lora_ref)


def test_kandinsky6_quality_fusion_markers():
    dummy = torch.nn.Linear(4, 4)
    KANDINSKY6_FUSED_OPS.mark(dummy)
    assert KANDINSKY6_FUSED_OPS.mount(dummy)
    assert KANDINSKY6_FUSED_OPS.is_enabled(dummy)
    KANDINSKY6_FUSED_OPS.unmount(dummy)
    assert not KANDINSKY6_FUSED_OPS.is_enabled(dummy)
