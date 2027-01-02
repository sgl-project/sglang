"""CUDA JIT top-k expert-output sum: out[M, K] = in[M, topk, K].sum(dim=1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_THREADS: int = 256
_MAX_THREADS: int = 1024
_SUPPORTED_IDX_DTYPES = (torch.int32, torch.int64)


@cache_once
def _jit_topk_sum_module(threads: int) -> Module:
    if not (1 <= threads <= _MAX_THREADS):
        raise ValueError(f"threads must be in [1, {_MAX_THREADS}], got {threads!r}")
    args = make_cpp_args(threads, is_arch_support_pdl())
    return load_jit(
        "moe_topk_sum",
        *args,
        cuda_files=["moe/topk_sum.cuh"],
        cuda_wrappers=[("run", f"TopkSumKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def moe_topk_sum(
    x: torch.Tensor, out: torch.Tensor, scale: float = 1.0, threads: int = _THREADS
) -> torch.Tensor:
    """out[M, K] = x[M, topk, K].sum(dim=1) * scale for contiguous bf16 tensors.

    ``threads`` sets the block width; the grid is ``(ceil(K / 8 / threads), M)``. More CTAs stop
    paying well before the SM count: at decode ([8, 10, 2560], one A100) 16 CTAs (256 threads) take
    3.45 us, 24 (128) 3.14, 40 (64) 3.02 and 80 (32) 3.06, so the Marlin runner keeps 64.
    """
    _jit_topk_sum_module(threads).run(x, out, scale)
    return out


@cache_once
def _jit_topk_sum_masked_module(threads: int, idx_dtype: torch.dtype) -> Module:
    if not (1 <= threads <= _MAX_THREADS):
        raise ValueError(f"threads must be in [1, {_MAX_THREADS}], got {threads!r}")
    if idx_dtype not in _SUPPORTED_IDX_DTYPES:
        raise ValueError(
            f"Unsupported topk_ids dtype {idx_dtype}. Supported: int32, int64"
        )
    args = make_cpp_args(threads, is_arch_support_pdl(), idx_dtype)
    return load_jit(
        "moe_topk_sum_masked",
        *args,
        cuda_files=["moe/topk_sum.cuh"],
        cuda_wrappers=[("run", f"TopkSumMaskedKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def moe_topk_sum_masked(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    scale: float = 1.0,
    threads: int = _THREADS,
) -> torch.Tensor:
    """out[M, K] = sum_{j: topk_ids[m, j] >= 0} x[m, j, K] * scale for contiguous bf16 tensors."""
    _jit_topk_sum_masked_module(threads, topk_ids.dtype).run(x, topk_ids, out, scale)
    return out
