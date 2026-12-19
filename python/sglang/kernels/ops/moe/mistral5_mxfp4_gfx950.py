# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 expert GEMMs using gfx950's native microscaling MFMA.

Adapted from vLLM's mxfp4_routed_experts.py and mxfp8_utils.py at
3d4a881807c1b9823d5b8a194482c058f55037b4.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)


@triton.jit(do_not_specialize=["M"])
def _quantize_mxfp8(
    X,
    Q,
    SCALE,
    M,
    K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    TINY: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    groups = tl.program_id(1) * (BK // 32) + tl.arange(0, BK // 32)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    offsets = rows[:, None] * K + cols[None, :]
    x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
    x = tl.reshape(x, (BM, BK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), TINY)
    sb = tl.clamp(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0, 254.0)
    # Multiply by the reciprocal: the scale for zero blocks can flush to zero
    # on CDNA, but the reciprocal stays finite at 2**127.
    q = tl.reshape(x * tl.exp2(127.0 - sb)[:, :, None], (BM, BK))
    tl.store(Q + offsets, q.to(Q.dtype.element_ty), mask)
    tl.store(
        SCALE + rows[:, None] * (K // 32) + groups[None, :],
        sb.to(tl.uint8),
        (rows[:, None] < M) & (groups[None, :] < K // 32),
    )


@triton.jit
def _expert_gemm(
    A,
    A_SCALE,
    W,
    W_SCALE,
    OUT,
    SORTED_IDS,
    EXPERT_IDS,
    NUM_PADDED,
    ROUTE_IDS,
    ROUTE_WEIGHTS,
    NUM_ROUTES,
    N: tl.constexpr,
    K: tl.constexpr,
    A_DIV: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    if pm * BM >= tl.load(NUM_PADDED):
        return
    r = tl.load(SORTED_IDS + pm * BM + tl.arange(0, BM)).to(tl.int64)
    live = r < NUM_ROUTES
    e = tl.load(EXPERT_IDS + pm).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    ak = tl.arange(0, BK)
    wk = tl.arange(0, BK // 2)
    sk = tl.arange(0, BK // 32)
    ar = r // A_DIV
    wr = e * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        ka = k * BK + ak
        kw = k * (BK // 2) + wk
        ks = k * (BK // 32) + sk
        a = tl.load(
            A + ar[:, None] * K + ka[None, :],
            live[:, None] & (ka[None, :] < K),
            other=0,
        )
        a_s = tl.load(
            A_SCALE + ar[:, None] * (K // 32) + ks[None, :],
            live[:, None] & (ks[None, :] < K // 32),
            other=127,
        )
        w = tl.load(
            W + wr[:, None] * (K // 2) + kw[None, :],
            (n[:, None] < N) & (kw[None, :] < K // 2),
            other=0,
        )
        w_s = tl.load(
            W_SCALE + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        )
        acc = tl.dot_scaled(a, a_s, "e4m3", w.T, w_s, "e2m1", acc=acc)

    if APPLY_WEIGHTS:
        p = tl.load(ROUTE_WEIGHTS + r, live, other=0.0)
        route = tl.load(ROUTE_IDS + r, live, other=-1)
        acc = tl.where(route[:, None] >= 0, acc * p[:, None], 0.0)
    tl.store(OUT + r[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


def fused_mxfp4_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp: float,
) -> torch.Tensor:
    """Run one TP shard. The caller does the TP reduction."""
    tokens, hidden = x.shape
    if not tokens:
        return torch.empty_like(x)
    num_experts, intermediate, _ = w1.shape
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    block_m = 16 if tokens <= 64 else 32
    # Send dropped routes to expert zero so GEMM2 writes an explicit zero for
    # them, even if the accumulator is NaN.
    sorted_ids, expert_ids, num_padded = moe_align_block_size(
        topk_ids.clamp_min(0), block_m, num_experts
    )

    def gemm(a, w, scale, n, k, a_div, apply_weights, out_dtype):
        rows = a.shape[0]
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=a.device)
        a_scale = torch.empty((rows, k // 32), dtype=torch.uint8, device=a.device)
        qm, qk = (1 if rows == 1 else 4), 512
        _quantize_mxfp8[(triton.cdiv(rows, qm), triton.cdiv(k, qk))](
            a.contiguous(),
            q,
            a_scale,
            rows,
            k,
            qm,
            qk,
            torch.finfo(torch.float32).tiny,
            num_warps=2,
        )
        out = torch.empty((routes, n), dtype=out_dtype, device=a.device)
        block_n, block_k = 64, 128
        _expert_gemm[(expert_ids.numel(), triton.cdiv(n, block_n))](
            q.view(torch.uint8),
            a_scale,
            w,
            scale,
            out,
            sorted_ids,
            expert_ids,
            num_padded,
            topk_ids,
            topk_weights,
            routes,
            n,
            k,
            a_div,
            apply_weights,
            block_m,
            block_n,
            block_k,
            num_warps=4,
        )
        return out

    gate = gemm(x, w1, s1, intermediate, hidden, topk, False, x.dtype)
    # Preserve the routed experts' BF16 rounding point before squaring.
    clamped = (clamp * torch.tanh(gate.float() / clamp)).to(x.dtype)
    act = clamped.float().relu().square().to(x.dtype)
    down = gemm(act, w2, s2, hidden, intermediate, 1, True, torch.float32)
    return down.view(tokens, topk, hidden).sum(dim=1).to(x.dtype)
