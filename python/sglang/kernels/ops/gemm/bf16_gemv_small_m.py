"""Single-row BF16 GEMV on SM100 with 512-byte warp-coalesced loads and PDL.

Computes ``out[M, N] = x[M, K] @ w[N, K].T`` in a single launch (no split-K
reduction kernel, no shared memory, no ``__syncthreads()``) with FP32
accumulation and non-allocating streaming weight loads for ``lm_head`` and
NextN ``eh_proj``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm, is_cuda_sm_at_least

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Gated to M == 1: at M >= 2, cuBLASLt tensor-core GEMM beats SIMT FP32 FMAs.
MAX_ROWS = 1
_STEP_K = 256
_MIN_WEIGHT_ELEMS = 8 * 1024 * 1024  # 16 MiB BF16 weight floor

# (num_warps, rows_per_warp) tuned on SM103 (B300) in rotating cold-HBM CUDA graphs.
_SHAPE_CONFIGS: dict[Tuple[int, int], Tuple[int, int]] = {
    (19360, 6144): (4, 2),  # TP8 lm_head: 2420 CTAs
    (6144, 12288): (8, 1),  # NextN eh_proj: 768 CTAs
}


def gemv_small_m_config(m: int, n: int, k: int) -> Optional[Tuple[int, int]]:
    """Return ``(num_warps, rows_per_warp)`` for ``(m, n, k)`` or None."""
    if not 1 <= m <= MAX_ROWS or n <= 0 or k <= 0 or k % _STEP_K != 0:
        return None
    if n * k < _MIN_WEIGHT_ELEMS:
        return None
    cfg = _SHAPE_CONFIGS.get((n, k))
    if cfg is not None:
        num_warps, rpw = cfg
        if n % (num_warps * rpw) == 0:
            return cfg
    for num_warps in (8, 4):
        for rpw in (2, 1):
            if n % (num_warps * rpw) == 0 and (n // (num_warps * rpw)) >= 128:
                return (num_warps, rpw)
    return None


@cache_once
def _jit_bf16_gemv_module(
    m: int, num_warps: int, tiles_per_cta: int, out_fp32: bool
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_gemv_small_m requires SM90+")
    params = (m, num_warps, tiles_per_cta, out_fp32, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_gemv_small_m",
        *args,
        cuda_files=["gemm/bf16_gemv_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16GemvSmallM<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_bf16_gemv_small_m(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> bool:
    """Whether ``x[M, K] @ w[N, K].T`` qualifies for single-launch SM100 BF16 GEMV."""
    if (
        not x.is_cuda
        or not w.is_cuda
        or x.device != w.device
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 2
        or w.ndim != 2
    ):
        return False
    if not is_cuda_sm(10, x.device):
        return False
    m, k = x.shape
    n, wk = w.shape
    if wk != k:
        return False
    if gemv_small_m_config(m, n, k) is None:
        return False
    if x.stride(1) != 1 or (x.stride(0) * 2) % 16 != 0:
        return False
    if w.stride(1) != 1 or w.stride(0) != k:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    target_dtype = (
        out.dtype
        if out is not None
        else (out_dtype if out_dtype is not None else torch.bfloat16)
    )
    if target_dtype not in (torch.bfloat16, torch.float32):
        return False
    if out is not None:
        if (
            not out.is_cuda
            or out.device != x.device
            or out.ndim != 2
            or out.shape != (m, n)
            or out.stride(1) != 1
        ):
            return False
    return True


def bf16_gemv_small_m(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    config: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Compute ``out[M, N] = x[M, K] @ w[N, K].T`` with single-launch SIMT FP32 FMAs."""
    m, k = x.shape
    n = w.shape[0]
    cfg = gemv_small_m_config(m, n, k) if config is None else config
    if cfg is None:
        raise ValueError(f"Unsupported bf16_gemv_small_m shape: M={m}, N={n}, K={k}")
    target_dtype = (
        out.dtype
        if out is not None
        else (out_dtype if out_dtype is not None else torch.bfloat16)
    )
    if out is None:
        out = torch.empty((m, n), dtype=target_dtype, device=x.device)
    out_fp32 = target_dtype == torch.float32
    _jit_bf16_gemv_module(m, cfg[0], cfg[1], out_fp32).run(x, w, out)
    return out
