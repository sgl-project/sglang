from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import (
    _max_smem_per_block_optin,
    _resolve_device_index,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 16
_MAX_K = 5120


def _config_b32(m: int, n: int, k: int) -> tuple[int, int, int, int]:
    """(max_m, row_tiles_per_block, k_split_warps, k_pair_unroll)."""
    max_m = 8 if m <= 8 else 16
    npairs = k // 64
    tiles = (n + 15) // 16
    row_tiles = 2 if tiles >= 256 else 1
    k_split = 1
    for cand in (8, 5, 4, 3, 2):
        if npairs % cand == 0 and npairs // cand >= 2 and cand * row_tiles <= 8:
            k_split = cand
            break
    rem_pairs = npairs // k_split
    pair_unroll = 2 if rem_pairs % 2 == 0 else 1
    return max_m, row_tiles, k_split, pair_unroll


@cache_once
def _jit_hopper_fp8_block32_gemv_module(
    max_m: int, row_tiles: int, k_split: int, pair_unroll: int
) -> Module:
    args = make_cpp_args(max_m, row_tiles, k_split, pair_unroll)
    return load_jit(
        "hopper_fp8_block32_gemv",
        *args,
        cuda_files=["gemm/hopper_fp8_block32_gemv.cuh"],
        cuda_wrappers=[
            ("run_bf16", f"sglang::HopperFp8Block32GemvKernel<{args}>::run_bf16"),
            ("run_fp8", f"sglang::HopperFp8Block32GemvKernel<{args}>::run_fp8"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _smem_bytes_b32(max_m: int, row_tiles: int, k_split: int, k: int) -> int:
    rem = k & 127
    pad = (32 - rem) if rem <= 32 else (160 - rem)
    sx_stride = k + pad
    nkb = k // 32
    sred = (k_split * row_tiles * 32 * (max_m // 2) * 4) if k_split > 1 else 0
    return max_m * sx_stride + max_m * nkb * 4 + sred


@functools.lru_cache(maxsize=None)
def _fits_smem_b32(max_m: int, n: int, k: int, device_index: int) -> bool:
    _, row_tiles, k_split, _ = _config_b32(max_m, n, k)
    return _smem_bytes_b32(max_m, row_tiles, k_split, k) <= _max_smem_per_block_optin(
        device_index
    )


def use_hopper_fp8_block32_gemv(
    m: int,
    n: int,
    k: int,
    block_size: Optional[Sequence[int]] = None,
    *,
    device: Optional[torch.device | int] = None,
) -> bool:
    if not (
        1 <= m <= _MAX_M
        and (block_size is None or tuple(block_size) == (32, 32))
        and 128 <= k <= _MAX_K
        and k % 64 == 0
        and n >= 16
    ):
        return False
    # On H200, mid-K wide-N (e.g. 4096x1280, 8192x1280) favors DeepGEMM past M=4.
    if m > 4 and 576 < k <= 1280 and n >= 4096:
        return False
    # Past M=8 a second MMA column group doubles compute and shared memory;
    # on H200 it beats DeepGEMM only on narrow-N, wide-K shapes with enough row tiles.
    if not (m <= 8 or (1280 <= n <= 2048 and k >= 4096)):
        return False
    if torch.version.hip is not None:
        return False
    if not torch.cuda.is_available():
        return True
    return _fits_smem_b32(8 if m <= 8 else 16, n, k, _resolve_device_index(device))


def hopper_fp8_block32_gemv_bf16(
    x: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused group-32 UE8M0 quant + block-32 FP8 GEMV: bf16 x [M, K] -> bf16 out [M, N]."""
    m, k = x.shape
    n = wq.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    module = _jit_hopper_fp8_block32_gemv_module(*_config_b32(m, n, k))
    module.run_bf16(x, wq, ws, out)
    return out


def hopper_fp8_block32_gemv_fp8(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pre-quantized block-32 FP8 GEMV with row-major fp32 xs [M, K/32]."""
    m, k = xq.shape
    n = wq.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    module = _jit_hopper_fp8_block32_gemv_module(*_config_b32(m, n, k))
    module.run_fp8(xq, xs, wq, ws, out)
    return out
