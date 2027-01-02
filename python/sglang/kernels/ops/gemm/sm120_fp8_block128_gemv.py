from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_BLOCK = 128
_NUM_WARPS = 4
# Tuned on Qwen3-8B shapes (RTX 5090, cold L2), then extended to other wide or
# long reductions; re-tune when the kernel changes.
_SPLIT_MIN_N = 16384
_SPLIT_MIN_K = 8192
_GROUPS_PER_SPLIT = 8


def _config(n: int, k: int) -> tuple[int, int]:
    """(num_warps, groups_per_split)."""
    groups = k // _BLOCK
    if n >= _SPLIT_MIN_N or k >= _SPLIT_MIN_K:
        return _NUM_WARPS, min(groups, _GROUPS_PER_SPLIT)
    return _NUM_WARPS, groups


@cache_once
def _jit_sm120_fp8_block128_gemv_module(
    num_warps: int, groups_per_split: int
) -> Module:
    args = make_cpp_args(num_warps, groups_per_split)
    return load_jit(
        "sm120_fp8_block128_gemv",
        *args,
        cuda_files=["gemm/sm120_fp8_block128_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm120Fp8Block128GemvKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_sm120_fp8_block128_gemv(
    m: int, n: int, k: int, block_size: Sequence[int]
) -> bool:
    return (
        m == 1
        and tuple(block_size) == (_BLOCK, _BLOCK)
        and n > 0
        and n % _BLOCK == 0
        and k > 0
        and k % _BLOCK == 0
    )


def sm120_fp8_block128_gemv(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """out[1, N] (bf16) = xq[1, K] @ wq[N, K]^T with 1x128 / 128x128 fp8 block scales.

    Covers M == 1 with N and K multiples of 128, on SM120. xq / wq are
    float8_e4m3fn, xs is fp32 [1, K/128], ws is fp32 [N/128, K/128]; all
    contiguous. Large shapes split K and sum the splits in a fixed order, so the
    result is deterministic.
    """
    n, k = wq.shape
    if out is None:
        out = torch.empty((1, n), dtype=torch.bfloat16, device=xq.device)
    module = _jit_sm120_fp8_block128_gemv_module(*_config(n, k))
    module.run(xq, xs, wq, ws, out)
    return out
