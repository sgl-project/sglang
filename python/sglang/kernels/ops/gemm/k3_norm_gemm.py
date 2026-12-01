# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 ROCm KDA gated o_norm fused into the o_proj GEMM prologue (M <= 16).

The normalized operand follows layer_norm_gated_fwd_kernel's op sequence and
bf16 rounding (an identity-weight test checks it bit for bit); the output
differs from the unfused pair only by GEMM summation order. The cross-wave sum
runs in a fixed order, so results are deterministic.
"""

from __future__ import annotations

import functools

import torch

_MODE_GATED_HEAD = 0
HIP_MAX_M = 16

# (waves, n_tiles_per_block); K fixes the per-wave K blocks
HIP_ONORM_CFG = (12, 2)


@functools.cache
def _hip_module(mode: int, waves: int, nt: int, kb: int):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(mode, waves, nt, kb)
    return load_jit(
        f"k3_norm_gemm_{mode}_{waves}_{nt}_{kb}",
        *args,
        cuda_files=["kimi_k3/norm_gemm_hip.cuh"],
        cuda_wrappers=[("run", f"k3_norm_gemm::NormGemm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def hip_onorm_supported(M: int, K: int, N: int, D: int) -> bool:
    waves, nt = HIP_ONORM_CFG
    return 1 <= M <= HIP_MAX_M and D == 128 and K == waves * 128 and N % (16 * nt) == 0


def onorm_oproj_supported(
    x: torch.Tensor, gate: torch.Tensor, norm_weight: torch.Tensor, w: torch.Tensor
) -> bool:
    """Whether kda_onorm_oproj_hip takes these operands: bf16 on one device,
    x [M, K] contiguous (any view of it), gate [M, K] with unit inner stride and
    16-byte aligned rows, norm_weight [D] and w [N, K] contiguous."""
    tensors = (x, gate, norm_weight, w)
    if any(t.dtype != torch.bfloat16 or t.device != x.device for t in tensors):
        return False
    if gate.dim() != 2 or norm_weight.dim() != 1 or w.dim() != 2:
        return False
    M, K = gate.shape
    return (
        type(w.data) is torch.Tensor
        and x.is_contiguous()
        and x.numel() == M * K
        and gate.stride(1) == 1
        and gate.stride(0) % 8 == 0
        and norm_weight.is_contiguous()
        and w.is_contiguous()
        and w.shape[1] == K
        and hip_onorm_supported(M, K, w.shape[0], norm_weight.shape[0])
    )


def kda_onorm_oproj_hip(
    x: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    w: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """bf16(gated_rmsnorm(x, gate) @ w.T) for the operands onorm_oproj_supported
    accepts; per head of D = norm_weight.numel() columns."""
    assert onorm_oproj_supported(x, gate, norm_weight, w)
    M, K = gate.shape
    waves, nt = HIP_ONORM_CFG
    out = torch.empty((M, w.shape[0]), dtype=x.dtype, device=x.device)
    flags = 1 | 4
    _hip_module(_MODE_GATED_HEAD, waves, nt, 4).run(
        x.view(M, K), gate, norm_weight, w, out, flags, float(eps)
    )
    return out
