# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LTX-2 Hopper SM90 QuACK WGMMA GEMM and GELU fast paths."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.ltx2_sm90_quack_site import (
    LTX2_SM90_QUACK_FUSIONS,
    _is_sm90_cuda,
    _load_quack_sm90,
    can_use_ltx2_sm90_quack_linear_gelu,
    ltx2_sm90_quack_gemm,
    ltx2_sm90_quack_linear_gelu,
    select_ltx2_sm90_quack_down_kind,
    select_ltx2_sm90_quack_packed_qkv_kind,
    select_ltx2_sm90_quack_proj_kind,
)

requires_sm90_quack = pytest.mark.skipif(
    not (_is_sm90_cuda() and _load_quack_sm90() is not None),
    reason="Requires Hopper SM90 CUDA GPU with quack-kernels installed",
)


@requires_sm90_quack
@pytest.mark.parametrize("seq_len", [6144, 15360])
def test_ltx2_sm90_quack_linear_gelu_matches_fp32_oracle(seq_len: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, seq_len, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(16384, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(16384, device="cuda", dtype=torch.bfloat16) * 0.02

    ref_fp32 = F.gelu(F.linear(x.float(), w.float(), b.float()), approximate="tanh")
    cublas_out = torch._addmm_activation(
        b, x.reshape(2 * seq_len, 4096), w.t(), use_gelu=True
    ).view(2, seq_len, 16384)
    quack_out = ltx2_sm90_quack_linear_gelu(x, w, b)

    assert quack_out.shape == (2, seq_len, 16384)
    assert quack_out.dtype == torch.bfloat16

    quack_err = (quack_out.float() - ref_fp32).abs()
    cublas_err = (cublas_out.float() - ref_fp32).abs()
    assert quack_err.max().item() <= max(cublas_err.max().item() * 1.5, 0.03)
    assert quack_err.mean().item() <= max(cublas_err.mean().item() * 1.5, 2e-3)


@requires_sm90_quack
@pytest.mark.parametrize(
    ("m", "k", "n", "kind"),
    [
        (12288, 16384, 4096, "down_med"),
        (30720, 16384, 4096, "down_large"),
        (30720, 4096, 4096, "proj_large"),
        (12288, 4096, 12288, "qkv_med"),
        (30720, 4096, 12288, "qkv_large"),
    ],
)
def test_ltx2_sm90_quack_gemm_matches_fp32_oracle(
    m: int, k: int, n: int, kind: str
) -> None:
    torch.manual_seed(1)
    x = torch.randn(2, m // 2, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.02

    ref_fp32 = F.linear(x.float(), w.float(), b.float())
    cublas_out = F.linear(x, w, b)
    quack_out = ltx2_sm90_quack_gemm(x, w, b, kind)

    assert quack_out.shape == (2, m // 2, n)
    assert quack_out.dtype == torch.bfloat16

    quack_err = (quack_out.float() - ref_fp32).abs()
    cublas_err = (cublas_out.float() - ref_fp32).abs()
    assert quack_err.max().item() <= max(cublas_err.max().item() * 1.5, 0.04)
    assert quack_err.mean().item() <= max(cublas_err.mean().item() * 1.5, 3e-3)


@requires_sm90_quack
def test_ltx2_sm90_quack_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(2)
    x = torch.randn(2, 6144, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    w_up = torch.randn(16384, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    b_up = torch.randn(16384, device="cuda", dtype=torch.bfloat16) * 0.02
    w_dn = torch.randn(4096, 16384, device="cuda", dtype=torch.bfloat16) * 0.02
    b_dn = torch.randn(4096, device="cuda", dtype=torch.bfloat16) * 0.02

    eager_mid = ltx2_sm90_quack_linear_gelu(x, w_up, b_up)
    eager_out = ltx2_sm90_quack_gemm(eager_mid, w_dn, b_dn, "down_med")
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mid = ltx2_sm90_quack_linear_gelu(x, w_up, b_up)
        out = ltx2_sm90_quack_gemm(mid, w_dn, b_dn, "down_med")
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out)


@requires_sm90_quack
def test_ltx2_sm90_quack_shape_and_hook_guards() -> None:
    lin_up = torch.nn.Linear(
        4096, 16384, bias=True, device="cuda", dtype=torch.bfloat16
    )
    lin_dn = torch.nn.Linear(
        16384, 4096, bias=True, device="cuda", dtype=torch.bfloat16
    )
    lin_pr = torch.nn.Linear(4096, 4096, bias=True, device="cuda", dtype=torch.bfloat16)
    w_qkv = torch.empty(12288, 4096, device="cuda", dtype=torch.bfloat16)
    b_qkv = torch.empty(12288, device="cuda", dtype=torch.bfloat16)

    assert can_use_ltx2_sm90_quack_linear_gelu(
        lin_up, torch.empty(2, 6144, 4096, device="cuda", dtype=torch.bfloat16)
    )
    assert not can_use_ltx2_sm90_quack_linear_gelu(
        lin_up, torch.empty(2, 121, 4096, device="cuda", dtype=torch.bfloat16)
    )
    assert (
        select_ltx2_sm90_quack_down_kind(
            lin_dn, torch.empty(2, 6144, 16384, device="cuda", dtype=torch.bfloat16)
        )
        == "down_med"
    )
    assert (
        select_ltx2_sm90_quack_down_kind(
            lin_dn, torch.empty(2, 15360, 16384, device="cuda", dtype=torch.bfloat16)
        )
        == "down_large"
    )
    assert (
        select_ltx2_sm90_quack_proj_kind(
            lin_pr, torch.empty(2, 6144, 4096, device="cuda", dtype=torch.bfloat16)
        )
        is None
    )
    assert (
        select_ltx2_sm90_quack_proj_kind(
            lin_pr, torch.empty(2, 15360, 4096, device="cuda", dtype=torch.bfloat16)
        )
        == "proj_large"
    )
    assert (
        select_ltx2_sm90_quack_packed_qkv_kind(
            torch.empty(2, 6144, 4096, device="cuda", dtype=torch.bfloat16),
            w_qkv,
            b_qkv,
        )
        == "qkv_med"
    )
    assert (
        select_ltx2_sm90_quack_packed_qkv_kind(
            torch.empty(2, 15360, 4096, device="cuda", dtype=torch.bfloat16),
            w_qkv,
            b_qkv,
        )
        == "qkv_large"
    )

    # Forward hook must bypass custom kernel cleanly.
    handle = lin_pr.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert (
            select_ltx2_sm90_quack_proj_kind(
                lin_pr, torch.empty(2, 15360, 4096, device="cuda", dtype=torch.bfloat16)
            )
            is None
        )
    finally:
        handle.remove()

    # QualityGatedFusion mount/unmount contract.
    mod = torch.nn.Linear(4, 4)
    LTX2_SM90_QUACK_FUSIONS.mark(mod)
    assert not LTX2_SM90_QUACK_FUSIONS.is_enabled(mod)
    assert LTX2_SM90_QUACK_FUSIONS.mount(mod)
    assert LTX2_SM90_QUACK_FUSIONS.is_enabled(mod)
    LTX2_SM90_QUACK_FUSIONS.unmount(mod)
    assert not LTX2_SM90_QUACK_FUSIONS.is_enabled(mod)
