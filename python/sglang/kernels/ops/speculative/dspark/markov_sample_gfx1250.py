"""BF16 W2 projection and local candidate selection for gfx1250 DSpark."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.speculative.dspark.markov_sample import (
    _BLOCK,
    _NO_INDEX,
    _PHILOX_ROUNDS,
    _ROUND_CODE,
    _best_candidate,
    _finish_candidates,
    _select_block,
)

_M = 16
_N = 128
_K = 64
_RANK = 256


@triton.jit
def _w2_tile(
    X,
    W,
    r,
    i,
    WIDTH,
    ROWS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RANK: tl.constexpr,
):
    acc = tl.zeros((M, N), tl.float32)
    for k in range(RANK // K):
        j = k * K + tl.arange(0, K)
        a = tl.load(X + r[:, None] * RANK + j[None, :], r[:, None] < ROWS, 0)
        b = tl.load(W + i[None, :] * RANK + j[:, None], i[None, :] < WIDTH, 0)
        acc = tl.dot(a, b, acc)
    # F.linear rounds W2 to BF16 before the FP32 add. The FP32 accumulation
    # order can still differ from the framework GEMM.
    return acc.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _w2_kernel(
    X,
    W,
    Y,
    WIDTH,
    ROWS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RANK: tl.constexpr,
):
    r = tl.program_id(1) * M + tl.arange(0, M)
    i = tl.program_id(0) * N + tl.arange(0, N)
    bias = _w2_tile(X, W, r, i, WIDTH, ROWS, M, N, K, RANK)
    tl.store(
        Y + r[:, None] * WIDTH + i[None, :],
        bias,
        (r[:, None] < ROWS) & (i[None, :] < WIDTH),
    )


@triton.jit
def _refine_logits(
    value, bias, valid, ids, cap, limit, HAS_CAP: tl.constexpr, HAS_LIMIT: tl.constexpr
):
    value += tl.where(valid, bias, 0.0)
    if HAS_CAP:
        value = libdevice.tanh(value / cap) * cap
    if HAS_LIMIT:
        value = tl.where(ids < limit, value, -float("inf"))
    return value


@triton.jit
def _w2_select_kernel(
    X,
    W,
    Base,
    T,
    Offset,
    Logits,
    Partial,
    WIDTH,
    PADDED,
    XS,
    LS,
    PARTS,
    START,
    KEY,
    STEP,
    CAP,
    LIMIT,
    ROWS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RANK: tl.constexpr,
    STORE: tl.constexpr,
    HAS_CAP: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    PHILOX: tl.constexpr,
):
    part = tl.program_id(0)
    first = tl.program_id(1) * M
    r = first + tl.arange(0, M)
    i = part * N + tl.arange(0, N)
    valid = i < WIDTH
    in_shard = i < PADDED
    bias_tile = _w2_tile(X, W, r, i, WIDTH, ROWS, M, N, K, RANK).to(tl.float32)
    if STORE:
        for m in range(tl.minimum(M, ROWS - first)):
            row = first + m
            bias = tl.gather(bias_tile, tl.full((1, N), m, tl.int32), 0).reshape((N,))
            value = tl.load(Base + row * XS + i, in_shard, 0).to(tl.float32)
            value = _refine_logits(
                value, bias, valid, i + START, CAP, LIMIT, HAS_CAP, HAS_LIMIT
            )
            tl.store(Logits + row * LS + i, value, in_shard)
            _select_block(
                value,
                T,
                Offset,
                Partial,
                row,
                part,
                i,
                valid,
                PARTS,
                KEY,
                STEP,
                START,
                N,
                True,
                PHILOX,
            )
    else:
        value = tl.load(
            Base + r[:, None] * XS + i[None, :],
            (r[:, None] < ROWS) & in_shard[None, :],
            0,
        ).to(tl.float32)
        ids = (i + START)[None, :]
        value = _refine_logits(
            value, bias_tile, valid[None, :], ids, CAP, LIMIT, HAS_CAP, HAS_LIMIT
        )
        best, winner = _best_candidate(value, ids, valid[None, :], 1)
        pair = Partial + (r * PARTS + part) * 2
        tl.store(pair, best, r < ROWS)
        tl.store(pair + 1, winner.to(tl.float32, bitcast=True), r < ROWS)


@triton.jit
def _compact_candidates(
    P,
    Out,
    IN_PARTS: tl.constexpr,
    OUT_PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    i = part[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    pair = P + (row * IN_PARTS + i) * 2
    valid = i < IN_PARTS
    value = tl.load(pair, valid, -float("inf"))
    idx = tl.load(pair + 1, valid, 0).to(tl.int32, bitcast=True)
    best, winner = _best_candidate(value, idx, valid & (idx != _NO_INDEX), 1)
    out = Out + (row * OUT_PARTS + part) * 2
    tl.store(out, best, part < OUT_PARTS)
    tl.store(out + 1, winner.to(tl.float32, bitcast=True), part < OUT_PARTS)


def _supported_w2(latent: torch.Tensor, weight: torch.Tensor, *, sampled: bool):
    return (
        latent.is_cuda
        and latent.device == weight.device
        and latent.dtype == weight.dtype == torch.bfloat16
        and latent.ndim == weight.ndim == 2
        and 0 < latent.shape[0] <= (64 if sampled else _M)
        and latent.shape[1] == weight.shape[1] == _RANK
        and 128 <= weight.shape[0] <= (65536 if sampled else 131072)
        and latent.is_contiguous()
        and weight.is_contiguous()
    )


def try_w2_bias(latent: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    if not _supported_w2(latent, weight, sampled=True):
        return None

    rows = latent.shape[0]
    width = weight.shape[0]
    bias = latent.new_empty((rows, width))
    _w2_kernel[(triton.cdiv(width, _N), triton.cdiv(rows, _M))](
        latent, weight, bias, width, rows, _M, _N, _K, _RANK, num_warps=4, num_stages=2
    )
    return bias


def try_w2_select(
    latent,
    weight,
    *,
    base_logits,
    temperatures,
    key,
    offset,
    step,
    vocab_start,
    gather,
    logits_out,
    softcap,
    vocab_limit,
) -> torch.Tensor | None:
    """Keep local FP32 logits when requested; gather the stock candidate layout."""
    sampled = logits_out is not None
    if not (
        _supported_w2(latent, weight, sampled=sampled)
        and base_logits.device == temperatures.device == offset.device == latent.device
        and base_logits.ndim == 2
        and base_logits.shape[0] == latent.shape[0]
        and weight.shape[0] <= base_logits.shape[1] <= (65536 if sampled else 131072)
        and base_logits.dtype in _ROUND_CODE
        and base_logits.stride(1) == 1
        and temperatures.shape == (latent.shape[0],)
        and temperatures.dtype == torch.float32
        and temperatures.is_contiguous()
        and offset.numel() == 1
        and offset.dtype == torch.int64
        and vocab_start % 4 == 0
        and (
            not sampled
            or (
                logits_out.device == latent.device
                and logits_out.shape == base_logits.shape
                and logits_out.dtype == torch.float32
                and logits_out.stride(1) == 1
            )
        )
    ):
        return None

    rows, padded = base_logits.shape
    width = weight.shape[0]
    parts = triton.cdiv(padded, _N)
    partial = torch.empty((rows, parts * 2), device=latent.device, dtype=torch.float32)
    _w2_select_kernel[(parts, triton.cdiv(rows, _M))](
        latent,
        weight,
        base_logits,
        temperatures,
        offset,
        logits_out if sampled else base_logits,
        partial,
        width,
        padded,
        base_logits.stride(0),
        logits_out.stride(0) if sampled else 0,
        parts,
        vocab_start,
        key,
        step,
        float(softcap or 0.0),
        int(vocab_limit or 0),
        rows,
        _M,
        _N,
        _K,
        _RANK,
        sampled,
        softcap is not None,
        vocab_limit is not None,
        _PHILOX_ROUNDS,
        num_warps=4,
        num_stages=2,
    )
    if gather is not None:
        # Keep the stock partial's 1024-column grouping and row alignment. A
        # rank falling back locally (e.g. a short tail) can join the same gather.
        stock_parts = triton.cdiv(padded, _BLOCK)
        if sampled:
            stock_parts = triton.cdiv(stock_parts, 2) * 2
        compact = partial.new_empty((rows, stock_parts * 2))
        _compact_candidates[(rows,)](
            partial,
            compact,
            parts,
            stock_parts,
            triton.next_power_of_2(stock_parts),
            _BLOCK // _N,
            num_warps=4,
        )
        partial = gather(compact)
    return _finish_candidates(partial, rows, latent.device)
