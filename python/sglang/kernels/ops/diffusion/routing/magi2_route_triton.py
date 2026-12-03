# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 multi-head MoE routing: the gate GEMM fused with sigmoid top-k
selection (expert bias steers selection only), L1-normalized weights, and the
per-expert histogram the grouped expert GEMMs sort by."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def magi2_split_bf16x3(w):
    """fp32 [..] -> bf16 [3, ..] with w == hi + mid + lo to fp32 precision."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo]).contiguous()


# --------------------------------------------------------------------------- #
# Fused router: the bf16 tokens [T, H, D] against the fp32 gate [H*E, D] split
# into three bf16 terms, so the dot runs on tensor cores at fp32 precision (no
# TF32), then sigmoid, +bias for selection, top-k, gather, L1 norm and scale on
# the tile in registers, so logits never reach memory.
# --------------------------------------------------------------------------- #
@triton.jit
def _route_tokens_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    cnt_ptr,
    rank_ptr,
    tokens,
    heads,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GSTRIDE: tl.constexpr,
    RANK: tl.constexpr = False,
):
    head = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < tokens
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_ptr + (t[:, None] * heads + head) * D + d0 + dd[None, :],
            mask=tmask[:, None],
            other=0.0,
        )
        off = (head * E + e[None, :]) * D + d0 + dd[:, None]
        # fp32 gate as three bf16 terms (8 + 8 + 8 mantissa bits): bf16 tokens are
        # exact, each product is exact in the fp32 accumulator.
        acc = tl.dot(x, tl.load(gate_ptr + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + 2 * GSTRIDE + off), acc)
    score = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + head * E + e)
    biased = score + bias[None, :]
    kk = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros([BT, BLOCK_K], dtype=tl.int32)
    sel_w = tl.zeros([BT, BLOCK_K], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)
        if RANK:
            # Histogram for the MoE sort: the slot takes a distinct position in its expert.
            rank = tl.atomic_add(cnt_ptr + head * E + idx, 1, mask=tmask, sem="relaxed")
            tl.store(rank_ptr + (t * heads + head) * TOP_K + k, rank, mask=tmask)
    if NORM:
        total = tl.sum(tl.abs(sel_w), axis=1)
        sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
    sel_w = sel_w * route_scale
    row = t * heads + head
    m = tmask[:, None] & (kk[None, :] < TOP_K)
    tl.store(
        ids_ptr + row[:, None] * TOP_K + kk[None, :],
        (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=m)


def magi2_route_tokens(
    tokens,
    gate3,
    expert_bias,
    top_k,
    route_scale,
    route_norm,
    norm_eps,
    ids_dtype=torch.int64,
    with_ranks=False,
):
    """``tokens`` [T, H, D] bf16; ``gate3`` = ``magi2_split_bf16x3(gate)`` of the fp32
    [H * E, D] gate. Returns token-major [T * H, k], or None for non-bf16 tokens.

    ``with_ranks`` also returns int32 ``ranks`` [T * H, k] and ``counts`` [H * E]:
    the per-expert histogram, and for each slot a distinct position below its
    expert's count (atomic order, so not deterministic; the output of
    ``magi2_moe_bf16_ranked`` does not depend on it)."""
    num_tokens, heads, dim = tokens.shape
    experts = gate3.shape[1] // heads
    tokens = tokens.contiguous()
    if tokens.dtype != torch.bfloat16:
        return None  # the split below is exact only for bf16 tokens
    if dim % 64 or experts < 16 or experts & (experts - 1):
        return None  # 64-wide unmasked D steps; tl.arange over a power-of-2 E
    ids = torch.empty(
        (num_tokens * heads, top_k), dtype=ids_dtype, device=tokens.device
    )
    weights = torch.empty(
        (num_tokens * heads, top_k), dtype=torch.float32, device=tokens.device
    )
    if with_ranks:
        counts = torch.zeros(
            (heads * experts,), dtype=torch.int32, device=tokens.device
        )
        ranks = torch.empty(
            (num_tokens * heads, top_k), dtype=torch.int32, device=tokens.device
        )
    else:
        counts = ranks = ids
    BT = 64
    _route_tokens_kernel[(heads, triton.cdiv(num_tokens, BT))](
        tokens,
        gate3,
        expert_bias,
        ids,
        weights,
        counts,
        ranks,
        num_tokens,
        heads,
        route_scale,
        norm_eps,
        D=dim,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BT=BT,
        BD=64,
        BLOCK_K=triton.next_power_of_2(top_k),
        GSTRIDE=gate3[0].numel(),
        RANK=with_ranks,
        num_warps=8,
    )
    if with_ranks:
        return ids, weights, ranks, counts
    return ids, weights
