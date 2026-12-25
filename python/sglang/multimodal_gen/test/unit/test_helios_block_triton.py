# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Helios SM100/CUDA fused block kernels and model fast paths."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    HELIOS_GATED_RESIDUAL,
)
from sglang.kernels.ops.diffusion.norm.helios_block_triton import (
    can_use_helios_block_triton,
    helios_cross_residual_and_modulated_norm_,
    helios_gate_residual_and_cross_norm_,
    helios_gate_residual_and_next_modulated_norm_,
    helios_two_span_gate_residual_,
    helios_two_span_layernorm_scale_shift,
)
from sglang.multimodal_gen.runtime.models.dits.helios import (
    HeliosOutputNorm,
    _HeliosGELUMLP,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")


def _ref_two_span_ln_scale_shift_fp64(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    split_idx: int,
    eps: float,
) -> torch.Tensor:
    xf = x.double()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    normed = (xf - mean) * torch.rsqrt(var + eps)
    if split_idx > 0:
        out0 = (
            normed[:, :split_idx] * (1.0 + scale[:, 0:1].double())
            + shift[:, 0:1].double()
        )
        out1 = (
            normed[:, split_idx:] * (1.0 + scale[:, 1:2].double())
            + shift[:, 1:2].double()
        )
        return torch.cat([out0, out1], dim=1)
    return normed * (1.0 + scale[:, 0:1].double()) + shift[:, 0:1].double()


def _ref_two_span_gate_residual_fp64(
    x: torch.Tensor,
    upd: torch.Tensor,
    gate: torch.Tensor,
    split_idx: int,
) -> torch.Tensor:
    xf = x.double()
    uf = upd.double()
    if split_idx > 0:
        out0 = xf[:, :split_idx] + uf[:, :split_idx] * gate[:, 0:1].double()
        out1 = xf[:, split_idx:] + uf[:, split_idx:] * gate[:, 1:2].double()
        return torch.cat([out0, out1], dim=1)
    return xf + uf * gate[:, 0:1].double()


def test_can_use_helios_block_triton_guards():
    x_cpu = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    assert not can_use_helios_block_triton(x_cpu, (16,))
    if not CUDA_AVAILABLE:
        return
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    assert not can_use_helios_block_triton(x, (16,))
    with torch.no_grad():
        assert can_use_helios_block_triton(x, (16,))
        assert can_use_helios_block_triton(x, (4, 12))
        assert not can_use_helios_block_triton(x, (0, 16))
        assert not can_use_helios_block_triton(x, (4, 4, 8))
        assert not can_use_helios_block_triton(x.transpose(1, 2), (16,))
        assert not can_use_helios_block_triton(x.to(torch.int32), (16,))
        x_big = torch.empty(1, 2, 16384, device="cuda", dtype=torch.bfloat16)
        assert not can_use_helios_block_triton(x_big, (2,))


@requires_cuda
@pytest.mark.parametrize(
    "batch,split_idx,s_cur,dim", [(1, 0, 64, 128), (2, 19, 45, 5120)]
)
def test_helios_two_span_layernorm_scale_shift(batch, split_idx, s_cur, dim):
    torch.manual_seed(0)
    s_tot = split_idx + s_cur
    num_spans = 2 if split_idx > 0 else 1
    x = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16) * 2.0 + 0.5
    shift = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    scale = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    eps = 1e-6

    out = helios_two_span_layernorm_scale_shift(x, shift, scale, split_idx, eps)
    ref = _ref_two_span_ln_scale_shift_fp64(x, shift, scale, split_idx, eps).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("split_idx,cross_start", [(0, 0), (17, 17), (17, 0)])
@pytest.mark.parametrize("has_affine", [True, False])
def test_helios_gate_residual_and_cross_norm(split_idx, cross_start, has_affine):
    torch.manual_seed(1)
    batch, s_cur, dim = 2, 31, 256
    s_tot = split_idx + s_cur
    num_spans = 2 if split_idx > 0 else 1
    x = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16) * 1.5
    upd = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.3
    w = (
        (torch.randn(dim, device="cuda", dtype=torch.bfloat16) + 1.0)
        if has_affine
        else None
    )
    b = (
        (torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1)
        if has_affine
        else None
    )
    eps = 1e-6

    x_ref = _ref_two_span_gate_residual_fp64(x, upd, gate, split_idx).to(torch.bfloat16)
    c_in = x_ref[:, cross_start:].float()
    c_ref = F.layer_norm(
        c_in,
        (dim,),
        w.float() if has_affine else None,
        b.float() if has_affine else None,
        eps,
    ).to(torch.bfloat16)

    x_in = x.clone()
    c_out = helios_gate_residual_and_cross_norm_(
        x_in, upd, gate, split_idx, cross_start, w, b, eps
    )
    torch.testing.assert_close(x_in, x_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(c_out, c_ref, atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("split_idx,cross_start", [(0, 0), (15, 15), (15, 0)])
def test_helios_cross_residual_and_modulated_norm(split_idx, cross_start):
    torch.manual_seed(2)
    batch, s_cur, dim = 2, 29, 256
    s_tot = split_idx + s_cur
    num_spans = 2 if split_idx > 0 else 1
    x = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16)
    attn2 = (
        torch.randn(
            batch, s_tot - cross_start, dim, device="cuda", dtype=torch.bfloat16
        )
        * 0.5
    )
    shift = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    scale = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    eps = 1e-6

    x_ref = x.clone()
    x_ref[:, cross_start:] = (x_ref[:, cross_start:].float() + attn2.float()).to(
        torch.bfloat16
    )
    ffn_ref = _ref_two_span_ln_scale_shift_fp64(x_ref, shift, scale, split_idx, eps).to(
        torch.bfloat16
    )

    x_in = x.clone()
    ffn_out = helios_cross_residual_and_modulated_norm_(
        x_in, attn2, shift, scale, split_idx, cross_start, eps
    )
    if cross_start > 0:
        assert torch.equal(x_in[:, :cross_start], x[:, :cross_start])
    assert torch.equal(x_in, x_ref)
    torch.testing.assert_close(ffn_out, ffn_ref, atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("split_idx", [0, 23])
def test_helios_gate_residual_and_next_modulated_norm_and_final_gate(split_idx):
    torch.manual_seed(3)
    batch, s_cur, dim = 2, 37, 256
    s_tot = split_idx + s_cur
    num_spans = 2 if split_idx > 0 else 1
    x = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(batch, s_tot, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    gate = torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.25
    next_shift = (
        torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    )
    next_scale = (
        torch.randn(batch, num_spans, dim, device="cuda", dtype=torch.float32) * 0.2
    )
    eps = 1e-6

    x_ref = _ref_two_span_gate_residual_fp64(x, upd, gate, split_idx).to(torch.bfloat16)
    next_ref = _ref_two_span_ln_scale_shift_fp64(
        x_ref, next_shift, next_scale, split_idx, eps
    ).to(torch.bfloat16)

    x_in = x.clone()
    next_out = helios_gate_residual_and_next_modulated_norm_(
        x_in, upd, gate, next_shift, next_scale, split_idx, eps
    )
    torch.testing.assert_close(x_in, x_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(next_out, next_ref, atol=2e-2, rtol=2e-2)

    x_in2 = x.clone()
    helios_two_span_gate_residual_(x_in2, upd, gate, split_idx)
    assert torch.equal(x_in2, x_in)


@requires_cuda
def test_helios_output_norm_broadcast_matches_expanded():
    torch.manual_seed(4)
    dim, s_hist, s_cur = 256, 16, 48
    norm_out = HeliosOutputNorm(dim, eps=1e-6).cuda().to(torch.bfloat16)
    hs = torch.randn(2, s_hist + s_cur, dim, device="cuda", dtype=torch.bfloat16)
    temb_1 = torch.randn(2, 1, dim, device="cuda", dtype=torch.float32)
    temb_full = torch.cat(
        [
            torch.zeros(2, s_hist, dim, device="cuda", dtype=torch.float32),
            temb_1.expand(-1, s_cur, -1),
        ],
        dim=1,
    )
    out_broadcast = norm_out(hs, temb_1, s_cur)
    out_expanded = norm_out(hs, temb_full, s_cur)
    assert torch.equal(out_broadcast, out_expanded)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
def test_helios_gelu_mlp_quality_gating():
    torch.manual_seed(5)
    mlp = _HeliosGELUMLP(256, 512).cuda().to(torch.bfloat16).eval()
    with torch.no_grad():
        for param in mlp.parameters():
            param.normal_(mean=0.0, std=0.02)
    x = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        FUSED_LINEAR_GELU.unmount(mlp)
        assert not FUSED_LINEAR_GELU.is_enabled(mlp)
        y_exact = mlp(x)
        h, _ = mlp.fc_in(x)
        y_ref, _ = mlp.fc_out(mlp.act(h))
        assert torch.equal(y_exact, y_ref)

        FUSED_LINEAR_GELU.mount(mlp)
        assert FUSED_LINEAR_GELU.is_enabled(mlp)
        y_fused = mlp(x)
        torch.testing.assert_close(y_fused, y_ref, atol=2e-2, rtol=2e-2)


def test_helios_quality_fusion_markers_present():
    dummy = torch.nn.Linear(4, 4)
    HELIOS_GATED_RESIDUAL.mark(dummy)
    HELIOS_GATED_RESIDUAL.mount(dummy)
    assert HELIOS_GATED_RESIDUAL.is_enabled(dummy)
    HELIOS_GATED_RESIDUAL.unmount(dummy)
    assert not HELIOS_GATED_RESIDUAL.is_enabled(dummy)
