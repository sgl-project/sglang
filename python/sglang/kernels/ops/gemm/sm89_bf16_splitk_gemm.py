# SPDX-License-Identifier: Apache-2.0
"""Small-(M, N), large-K BF16 2-stage Triton Split-K GEMM for NVIDIA SM89 (Ada).

On Ada Lovelace (SM89, e.g. RTX 4090 / L4 / L40S), cuBLASLt's BF16 GEMM
heuristic disables Split-K for ``2 <= M <= 16`` whenever ``M * N <= 512``,
launching only 1-2 CTAs serially across ``K``. That regime is hit on every
decode step by Gated DeltaNet ``in_proj_ba`` projections (e.g. ``N=16/24/32``,
``K=2048/5120``) under speculative decoding, causing a 3.5-6.9x latency cliff
against ``M=1`` and ``M>=17``.

This module dispatches a 2-stage Triton Split-K kernel with deterministic
FP32 partial reduction and an SM-count-aware ``split_k`` heuristic so both
smaller SM89 SKUs (e.g. 58-SM L4) and larger ones (e.g. 128-SM RTX 4090)
saturate the GPU without over-splitting stage-2 reduction.
"""

from functools import lru_cache
from typing import Optional

import torch

from sglang.kernels.jit.utils import device_guard

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments without Triton installed
    triton = None
    tl = None

MIN_M = 2
MAX_M = 16
MIN_N = 4
MAX_N = 128
MAX_MN = 512
MIN_K = 1024

_BLOCK_M = 16
_BLOCK_K = 128
_MAX_BLOCK_N = 64
_MAX_SPLIT_K = 40
_MIN_SPLIT_K = 8


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


@lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def select_sm89_block_n(n: int) -> int:
    return min(_MAX_BLOCK_N, max(16, _next_power_of_2(n)))


def select_sm89_split_k(n: int, k: int, num_sms: int) -> int:
    """Choose a balanced, non-empty Split-K factor scaled to the GPU's SM count."""
    block_n = select_sm89_block_n(n)
    num_n_tiles = _cdiv(n, block_n)
    total_k_blocks = _cdiv(k, _BLOCK_K)
    # Target roughly num_sms // 2 total CTAs (capped at 40) so 128-SM cards
    # use up to 40 splits on K=5120 while 58-SM cards (L4) land on ~20 splits.
    target_ctas = min(_MAX_SPLIT_K, max(_MIN_SPLIT_K, num_sms // 2))
    target_splits = max(1, target_ctas // num_n_tiles)
    k_blocks_per_split = max(1, _cdiv(total_k_blocks, target_splits))
    return _cdiv(total_k_blocks, k_blocks_per_split)


if triton is not None:

    @triton.jit
    def _sm89_bf16_splitk_stage1(
        X,
        W,
        P,
        M,
        N,
        K,
        SX,
        SW,
        K_BLOCKS_PER_SPLIT,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        rows = tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        rows_i64 = rows[:, None].to(tl.int64)
        cols_i64 = cols[None, :].to(tl.int64)
        m_mask = rows[:, None] < M
        n_mask = cols[None, :] < N

        k_start = pid_k * K_BLOCKS_PER_SPLIT * BK
        k_end = tl.minimum(k_start + K_BLOCKS_PER_SPLIT * BK, K)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for k_off in range(k_start, k_end, BK):
            ks = k_off + tl.arange(0, BK)
            ks_i64 = ks.to(tl.int64)
            if EVEN_K:
                a = tl.load(X + rows_i64 * SX + ks_i64[None, :], mask=m_mask, other=0.0)
                b = tl.load(W + cols_i64 * SW + ks_i64[:, None], mask=n_mask, other=0.0)
            else:
                k_mask = ks < K
                a = tl.load(
                    X + rows_i64 * SX + ks_i64[None, :],
                    mask=m_mask & k_mask[None, :],
                    other=0.0,
                )
                b = tl.load(
                    W + cols_i64 * SW + ks_i64[:, None],
                    mask=n_mask & k_mask[:, None],
                    other=0.0,
                )
            acc = tl.dot(a, b, acc)

        p_base = pid_k.to(tl.int64) * M * N
        tl.store(
            P + p_base + rows_i64 * N + cols_i64,
            acc,
            mask=m_mask & n_mask,
        )

    @triton.jit
    def _sm89_bf16_splitk_reduce(
        P,
        B,
        Y,
        M,
        N,
        SY,
        SPLIT_K,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0)

        rows = tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        rows_i64 = rows[:, None].to(tl.int64)
        cols_i64 = cols[None, :].to(tl.int64)
        mask = (rows[:, None] < M) & (cols[None, :] < N)

        stride_split = M.to(tl.int64) * N
        offset_mn = rows_i64 * N + cols_i64
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for split_id in range(SPLIT_K):
            acc += tl.load(
                P + split_id * stride_split + offset_mn,
                mask=mask,
                other=0.0,
            )

        if HAS_BIAS:
            bias = tl.load(B + cols, mask=cols < N, other=0.0).to(tl.float32)
            acc += bias[None, :]

        tl.store(
            Y + rows_i64 * SY + cols_i64,
            acc.to(tl.bfloat16),
            mask=mask,
        )


def use_sm89_bf16_splitk_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Whether ``sm89_bf16_splitk_gemm`` applies to these BF16 operands."""
    if (
        not x.is_cuda
        or x.ndim < 2
        or weight.dim() != 2
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.stride(1) != 1
    ):
        return False
    if x.ndim == 2:
        if x.stride(1) != 1:
            return False
    elif not x.is_contiguous():
        return False
    k = x.shape[-1]
    n = weight.shape[0]
    if k < MIN_K or weight.shape[1] != k or n < MIN_N or n > MAX_N:
        return False
    m = x.numel() // k
    if m < MIN_M or m > MAX_M or m * n > MAX_MN:
        return False
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != torch.bfloat16
        or bias.device != x.device
        or bias.stride(0) != 1
    ):
        return False
    return True


def sm89_bf16_splitk_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``x[..., K] @ weight[N, K]^T (+ bias)`` via 2-stage Triton Split-K."""
    if triton is None:
        raise RuntimeError("sm89_bf16_splitk_gemm requires triton")
    if not use_sm89_bf16_splitk_gemm(x, weight, bias):
        raise ValueError(
            f"unsupported operands for sm89_bf16_splitk_gemm: "
            f"x={tuple(x.shape)}/{x.dtype}, weight={tuple(weight.shape)}/{weight.dtype}"
        )
    lead = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x if x.ndim == 2 else x.view(-1, k)
    m = x_2d.shape[0]
    n = weight.shape[0]

    if out is None:
        out_2d = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    else:
        if out.ndim != 2 or out.shape != (m, n):
            raise ValueError(
                f"expected 2D out of shape {(m, n)}, got {tuple(out.shape)}"
            )
        if out.dtype != torch.bfloat16 or out.device != x.device or out.stride(1) != 1:
            raise ValueError("out must be a unit-column-stride BF16 tensor on x.device")
        if m > 1 and out.stride(0) < n:
            raise ValueError(
                f"out row stride {out.stride(0)} overlaps columns for N={n}"
            )
        out_2d = out

    block_n = select_sm89_block_n(n)
    num_n_tiles = _cdiv(n, block_n)
    total_k_blocks = _cdiv(k, _BLOCK_K)
    if split_k is None:
        device_index = (
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
        num_sms = _device_sm_count(device_index)
        split_k = select_sm89_split_k(n, k, num_sms)
    else:
        split_k = max(1, min(split_k, total_k_blocks))
    k_blocks_per_split = max(1, _cdiv(total_k_blocks, split_k))
    actual_split_k = _cdiv(total_k_blocks, k_blocks_per_split)

    partials = torch.empty((actual_split_k, m, n), device=x.device, dtype=torch.float32)
    with device_guard(x):
        _sm89_bf16_splitk_stage1[(num_n_tiles, actual_split_k)](
            x_2d,
            weight,
            partials,
            m,
            n,
            k,
            x_2d.stride(0),
            weight.stride(0),
            k_blocks_per_split,
            BM=_BLOCK_M,
            BN=block_n,
            BK=_BLOCK_K,
            EVEN_K=(k % _BLOCK_K == 0),
            num_warps=4,
            num_stages=3,
        )
        _sm89_bf16_splitk_reduce[(num_n_tiles,)](
            partials,
            bias,
            out_2d,
            m,
            n,
            out_2d.stride(0),
            actual_split_k,
            HAS_BIAS=bias is not None,
            BM=_BLOCK_M,
            BN=block_n,
            num_warps=4,
            num_stages=1,
        )
    return out_2d if out is not None else out_2d.view(*lead, n)
