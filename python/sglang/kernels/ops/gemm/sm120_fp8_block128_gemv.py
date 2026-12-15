from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    device_guard,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Small-M W8A16 GEMV for 128x128 block-scaled FP8 linears on SM120
# (see csrc/gemm/sm120_fp8_block128_gemv.cuh).
#
# On SM120, CUTLASS blockwise FP8 GEMM quantizes activations, zero-pads M < 4
# rows/scales, and launches small CTA grids for narrow N (e.g., 8-16 CTAs on a
# 188-SM RTX PRO 6000). Keeping activations in bf16 in shared memory and
# streaming FP8 weights once with evict-first loads avoids both quantization
# overhead and wave underutilization for M <= 8 when N <= 2048, M <= 4 when
# N <= 4096, M <= 2 when N <= 10240, and M == 1 when N > 10240 (within 47 KB
# dynamic SMEM so dynamic + 1 KB static fits the 48 KB default limit).

SM120_FP8_BLOCK128_GEMV_MAX_M = 8
_SMALL_N_MAX_M_CUTOFF = 2048
_MEDIUM_N_MAX_M_CUTOFF = 4096
_WIDE_N_MAX_M_CUTOFF = 10240
_FP8_BLOCK_SIZE = 128
_MAX_SMEM_BYTES = 47 * 1024


def _config(n: int, k: int) -> tuple[int, int, int]:
    """(row_warps, k_split, rows_per_warp); tuned DRAM-cold on RTX PRO 6000."""
    if n <= 1024 and k >= 2048:
        return (2, 4, 1)
    if n <= 2048:
        return (4, 1, 1)
    return (8, 1, 2)


def _smem_bytes(m: int, k: int, row_warps: int, k_split: int, rows: int) -> int:
    sx_bytes = (m * k * 2 + 15) & ~15
    sred_bytes = (row_warps * k_split * rows * m * 4) if k_split > 1 else 0
    return sx_bytes + sred_bytes


@cache_once
def _jit_sm120_fp8_block128_gemv_module(
    row_warps: int, k_split: int, rows: int
) -> Module:
    if not current_arch().is_sm(12):
        raise RuntimeError("sm120_fp8_block128_gemv requires NVIDIA SM12x")
    args = make_cpp_args(row_warps, k_split, rows, is_arch_support_pdl())
    return load_jit(
        "sm120_fp8_block128_gemv",
        *args,
        cuda_files=["gemm/sm120_fp8_block128_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm120Fp8Block128GemvKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_sm120_fp8_block128_gemv(
    m: int, n: int, k: int, block_size: Optional[Sequence[int]]
) -> bool:
    if not (
        1 <= m <= SM120_FP8_BLOCK128_GEMV_MAX_M
        and block_size is not None
        and len(block_size) == 2
        and block_size[0] == _FP8_BLOCK_SIZE
        and block_size[1] == _FP8_BLOCK_SIZE
        and k >= _FP8_BLOCK_SIZE
        and k % _FP8_BLOCK_SIZE == 0
        and n >= 16
    ):
        return False
    if m > 4 and n > _SMALL_N_MAX_M_CUTOFF:
        return False
    if m > 2 and n > _MEDIUM_N_MAX_M_CUTOFF:
        return False
    if m > 1 and n > _WIDE_N_MAX_M_CUTOFF:
        return False
    row_warps, k_split, rows = _config(n, k)
    return _smem_bytes(m, k, row_warps, k_split, rows) <= _MAX_SMEM_BYTES


@register_custom_op(
    op_name="sm120_fp8_block128_gemv",
    mutates_args=["out"],
)
def _sm120_fp8_block128_gemv_custom_op(
    x: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
) -> None:
    if not x.is_cuda:
        raise RuntimeError(
            f"sm120_fp8_block128_gemv requires CUDA tensors, got {x.device}"
        )
    k = x.shape[1]
    n = w.shape[0]
    row_warps, k_split, rows = _config(n, k)
    with device_guard(x):
        module = _jit_sm120_fp8_block128_gemv_module(row_warps, k_split, rows)
        module.run(x, w, ws, out)


def sm120_fp8_block128_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM120 small-M W8A16 GEMV for 128x128 block-scaled FP8 weights.

    Computes ``out[M, N] = x[M, K] @ dequant(w[N, K], ws[ceil(N/128), K/128]).T``
    with contiguous ``bf16`` activations, ``float8_e4m3fn`` weights, and
    ``float32`` block scales.
    """
    m = x.shape[0]
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _sm120_fp8_block128_gemv_custom_op(x, w, ws, out)
    return out
