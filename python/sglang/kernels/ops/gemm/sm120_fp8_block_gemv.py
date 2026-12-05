"""Small-M FP8 block-scaled linear for SM120 decode: W8A16 with 32x32 power-of-two scales.

``out[M, N] = x[M, K] @ (w * ws)[N, K]^T`` for M <= 8, bf16 activations and output, fp8 e4m3
weights with one fp32 power-of-two scale per 32x32 block (``weight_scale_inv`` of a block-fp8
layer whose block is [32, 32]). The activations stay bf16: the MXFP8 path quantizes them with a
separate kernel and loses about 3% (relative norm) to that rounding.

Coverage: SM120 / SM121, M in [1, 8], K % 32 == 0, N % 16 == 0. Other implementations of
this contract: none; ``hopper_fp8_block_gemv`` takes fp8 activations and 128x128 blocks,
``sm120_fp8_gemv`` M = 1 with per-tensor scales, FP8 Marlin has no 32-wide group.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_M = 8
# 256-bit weight loads (one per lane per row and step) pay at long rows and lose at short K:
# M=6 on RTX PRO 6000, [1792, 5120] 8.2 -> 7.8 us, [4096, 1280] 4.9 -> 5.2, [5120, 288] 2.5 -> 2.8.
_WIDE_LOAD_MIN_K = 4096
# Warps per SM the K split aims for, so enough 16-byte weight loads are in flight to cover
# DRAM latency. From a (row tiles, warps, unroll) sweep at M=6 on RTX PRO 6000 over the
# DeepSeek V4.1 TP8 shapes: 16-row blocks, about 16 warps per SM, no unroll were best or
# within 0.4 us of it; retune with the kernel.
_TARGET_WARPS_PER_SM = 16
_UNROLL = 1


@functools.lru_cache(maxsize=1)
def _sm_count() -> int:
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


@cache_once
def _module(row_tiles: int, unroll: int, max_warps: int, lane_bytes: int) -> Module:
    args = make_cpp_args(row_tiles, unroll, max_warps, lane_bytes)
    return load_jit(
        "sm120_fp8_block_gemv",
        *args,
        cuda_files=["gemm/sm120_fp8_block_gemv.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::Sm120Fp8BlockGemvKernel<{args}>::run"),
            ("run_fp8x", f"sglang::Sm120Fp8BlockGemvKernel<{args}>::run_fp8x"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def lane_bytes_for(k: int) -> int:
    return 32 if k >= _WIDE_LOAD_MIN_K else 16


def config(n: int, k: int, lane_bytes: Optional[int] = None) -> tuple[int, int]:
    """(row_tiles, num_warps): 16-row blocks, and enough warps per block that the whole grid
    keeps about ``_TARGET_WARPS_PER_SM`` warps per SM, without warps that own no K step."""
    row_tiles = 1
    blocks = n // 16
    steps = -(-k // (4 * (lane_bytes or lane_bytes_for(k))))
    want = -(-(_sm_count() * _TARGET_WARPS_PER_SM) // blocks)
    num_warps = max(1, min(32, want, steps))
    return row_tiles, num_warps


def use_sm120_fp8_block_gemv(m: int, n: int, k: int) -> bool:
    return 1 <= m <= MAX_M and k % 32 == 0 and n % 16 == 0


def sm120_fp8_block_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    x_sf: Optional[torch.Tensor] = None,
    row_tiles: Optional[int] = None,
    num_warps: Optional[int] = None,
    unroll: int = _UNROLL,
    lane_bytes: Optional[int] = None,
) -> torch.Tensor:
    """x bf16 [M, K] (rows 16-byte aligned), w float8_e4m3fn [N, K], ws fp32 [ceil(N/32), K/32].

    With ``x_sf``, x is float8_e4m3fn MXFP8 data and ``x_sf`` its flat uint8 UE8M0 scales in
    FlashInfer's 128x4 swizzled layout (``mxfp8_quantize(..., is_sf_swizzled_layout=True)``).
    """
    m = x.shape[0]
    n, k = w.shape
    lane_bytes = lane_bytes or lane_bytes_for(k)
    tiles, warps = config(n, k, lane_bytes)
    tiles = row_tiles or tiles
    warps = num_warps or warps
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    module = _module(tiles, unroll, 16 if warps <= 16 else 32, lane_bytes)
    if x_sf is None:
        module.run(x, w, ws, out, warps)
    else:
        module.run_fp8x(x, x_sf.view(torch.uint8).view(-1), w, ws, out, warps)
    return out
