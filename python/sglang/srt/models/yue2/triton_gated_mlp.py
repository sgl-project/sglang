# SPDX-License-Identifier: Apache-2.0
"""Gated gate/up + SiLU sub-kernel for the YuE2 NAR MLP.

This is the first MLP-fusion prototype: one Triton GEMM computes

    silu(x @ gate.T) * (x @ up.T)

from a packed ``[gate; up]`` weight, instead of two PyTorch GEMMs plus two
elementwise kernels.  The kernel is borrowed from AITER's MIT-licensed
``gemm_a16w16_gated`` implementation; the wrapper fixes the launch arguments
for the Triton version shipped in this environment.
"""
from __future__ import annotations

import torch

try:
    import triton

    from aiter.ops.triton._triton_kernels.activation import _silu
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16_gated import (
        _gemm_a16_w16_gated_kernel,
    )

    _HAS_GATED = True
except Exception:  # pragma: no cover
    triton = None
    _silu = None
    _gemm_a16_w16_gated_kernel = None
    _HAS_GATED = False


# Tuned for the gfx1151 shapes used by YuE2; a full autotune can replace this.
_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 32
_GROUP_M = 8


def available() -> bool:
    return _HAS_GATED and torch.cuda.is_available()


def gated_silu_mul(x: torch.Tensor, gate_up_weight: torch.Tensor,
                   out: torch.Tensor | None = None) -> torch.Tensor:
    """Return ``silu(x @ gate.T) * (x @ up.T)``.

    ``x`` is ``[T, H]`` bf16, ``gate_up_weight`` is ``[2*I, H]`` with gate in
    the first half and up in the second.  Output is ``[T, I]`` bf16.
    """
    if not available():
        raise RuntimeError("gated MLP kernel is unavailable")
    if x.ndim != 2 or not x.is_contiguous():
        x = x.reshape(-1, x.shape[-1]).contiguous()
    rows, hidden = x.shape
    packed, width = gate_up_weight.shape
    if packed != 2 * (packed // 2) or width != hidden:
        raise ValueError("gate_up_weight must be [2*I, H]")
    inter = packed // 2
    if out is None:
        out = torch.empty((rows, inter), device=x.device, dtype=x.dtype)
    # The kernel expects B as [K, N] and reads B[k, n]; a transposed view of
    # the packed [N, K] weight is the natural layout and avoids a copy.
    weight_t = gate_up_weight.T
    grid = (
        triton.cdiv(rows, _BLOCK_M) * triton.cdiv(packed, _BLOCK_N),
    )
    _gemm_a16_w16_gated_kernel[grid](
        x,
        weight_t,
        out,
        rows,
        packed,
        hidden,
        x.stride(0),
        x.stride(1),
        weight_t.stride(0),
        weight_t.stride(1),
        out.stride(0),
        out.stride(1),
        cache_modifier="",
        activation=_silu,
        use_activation=True,
        BLOCK_SIZE_M=_BLOCK_M,
        BLOCK_SIZE_N=_BLOCK_N,
        BLOCK_SIZE_K=_BLOCK_K,
        GROUP_SIZE_M=_GROUP_M,
    )
    return out
