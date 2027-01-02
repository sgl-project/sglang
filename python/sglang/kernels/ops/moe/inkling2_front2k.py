"""Two-launch MoE front for Inkling2's experts on AITER's fused MoE, for batches above the fused front's 1-16 tokens.

inkling2_aiter_front does the router's top-k, AITER's sort and the MX activation quantization in one launch whose
token programs wait for each other, which holds up to 16 tokens. Here the same outputs come from two launches with no
wait inside either: kernel A (_front2k_rows) runs one program per token for the top-8 (inkling2_route._topk_row, as
route_topk) and one per 512-value chunk of x for the quantization (as inkling2_aiter_front._quantize_chunk), which
also keeps each 32-value block's e8m0 exponent in a [T, H / 32] row-scale buffer and zeroes the output that AITER's
atomic stage 2 accumulates into. Kernel B (_front2k_sort) runs one program per local expert: it counts every local
expert's routed rows from the [T, 8] ids (one histogram), places its expert's blocks (experts ascending, ceil(n / 32)
blocks each), and writes its rows of the sorted layout (tokens ascending), their weights, their scales, its padding
rows and its blocks' expert ids; program 0 writes num_valid_ids. No atomics, flags or state between the launches.

Coverage: 1-512 tokens, top-8, block_m 32, hidden a multiple of 512, at most 64 local experts; MXFP4 (A4W4) or MXFP8
(a8w8) activations; gfx950. Layouts as inkling2_aiter_front (AITER's moe_sorting and fused_dynamic_mx*_quant_moe_sort):
entries token | (slot << 24), padding token_num | (topk << 24) with weight 0, sorted_expert_ids = local expert index per
block, num_valid_ids = [blocks * 32, token_num], the scale of sorted row r, column c at mx_scale_shuffle_idx. Unlike
AITER, every row of q is written, also rows routed to no local expert (stage 1 does not read them).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.inkling2_aiter_front import (
    MAX_LOCAL_EXPERTS,
    QUANT_CHUNK,
    _e2m1_codes,
    _e8m0,
    _shuffle_idx,
)
from sglang.kernels.ops.moe.inkling2_route import _topk_row

MAX_TOKENS = 512
BLOCK_M = 32
_BM = tl.constexpr(BLOCK_M)


@triton.jit
def _quantize_chunk_scales(
    X, Q, MoeBuf, RowScales, q, H: tl.constexpr, CHUNK: tl.constexpr, FP8: tl.constexpr
):
    """inkling2_aiter_front._quantize_chunk, plus the chunk's e8m0 exponents (one byte per 32 values) in RowScales."""
    chunks: tl.constexpr = H // CHUNK
    row = (q // chunks).to(tl.int64)
    c0 = (q % chunks) * CHUNK
    cols = c0 + tl.arange(0, CHUNK)
    x = tl.load(X + row * H + cols).to(tl.float32)
    blocks = tl.reshape(x, (CHUNK // 32, 32))
    e, inv = _e8m0(tl.max(tl.abs(blocks), 1), FP8)
    tl.store(
        RowScales + row * (H // 32) + c0 // 32 + tl.arange(0, CHUNK // 32),
        e.to(tl.uint8),
    )
    if FP8:
        v = tl.minimum(tl.maximum(blocks * inv[:, None], -448.0), 448.0)
        f8 = tl.reshape(v, (CHUNK,)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        tl.store(Q + row * H + cols, f8.to(tl.uint8, bitcast=True))
    else:
        codes = _e2m1_codes(blocks * inv[:, None]).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(codes, (CHUNK // 2, 2)))
        qcols = c0 // 2 + tl.arange(0, CHUNK // 2)
        tl.store(Q + row * (H // 2) + qcols, lo | (hi << 4))
    tl.store(MoeBuf + row * H + cols, tl.zeros((CHUNK,), tl.bfloat16))


@triton.jit
def _front2k_rows(
    P, Bias, GlobalScale, route_scale, Logits, Ids, Weights, X, Q, MoeBuf, RowScales, T,
    E: tl.constexpr, E_POW2: tl.constexpr, GROUPS: tl.constexpr, TOPK: tl.constexpr, H: tl.constexpr,
    CHUNK: tl.constexpr, FP8: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    if pid >= T:
        _quantize_chunk_scales(X, Q, MoeBuf, RowScales, pid - T, H, CHUNK, FP8)
        return
    _topk_row(P, Bias, Logits, Ids, Weights, GlobalScale, route_scale, T, pid,
              E, GROUPS, True, TOPK, TOPK, E_POW2, True)  # fmt: skip


@triton.jit
def _front2k_sort(
    Ids, Weights, RowScales, SortedIds, SortedW, SortedE, NValid, SortedScales, T, start,
    TOPK: tl.constexpr, NUM_LOCAL: tl.constexpr, BINS: tl.constexpr, NPAD: tl.constexpr, SCALE_COLS: tl.constexpr,
    SCALE_POW2: tl.constexpr, TP: tl.constexpr, WMAX: tl.constexpr,
):  # fmt: skip
    """Program e: local expert e's rows. Every program loads all [T, 8] ids once and counts all local experts, so
    each knows where its blocks start without waiting for the others. Its scale rows are gathered 32 sorted rows at a
    time: the token at sorted row k of block j is the number of tokens whose inclusive hit count c is <= 32 j + k, a
    cumsum of a 64-bin histogram of c - 32 j clamped to [0, 63]."""
    e = tl.program_id(0)
    slots = tl.arange(0, TOPK)
    t = tl.arange(0, TP)
    offs = t[:, None] * TOPK + slots[None, :]
    ids = tl.load(Ids + offs, mask=(t < T)[:, None], other=-1)
    w_all = tl.load(Weights + offs, mask=(t < T)[:, None], other=0.0)
    loc = ids - start
    # bin NUM_LOCAL: other ranks' experts and the masked tail; a token's top-8 ids are distinct
    loc = tl.reshape(
        tl.where((loc >= 0) & (loc < NUM_LOCAL), loc, NUM_LOCAL), (TP * TOPK,)
    )
    experts = tl.arange(0, BINS)
    counts = tl.where(experts < NUM_LOCAL, tl.histogram(loc, BINS), 0)
    nblk = (counts + _BM - 1) // _BM
    block_of = tl.cumsum(nblk, 0) - nblk
    if e == 0:
        tl.store(NValid, tl.sum(nblk, 0) * _BM)
        tl.store(NValid + 1, T)
    my_count = tl.sum(tl.where(experts == e, counts, 0), 0)
    my_block = tl.sum(tl.where(experts == e, block_of, 0), 0)
    if my_count > 0:
        hit = ids == start + e
        hit_t = tl.max(hit.to(tl.int32), 1)
        hm = hit_t > 0
        slot = tl.sum(tl.where(hit, slots[None, :], 0), 1)
        w = tl.sum(tl.where(hit, w_all, 0.0), 1)  # one nonzero term: exact
        c = tl.cumsum(hit_t, 0)
        tl.store(SortedIds + my_block * _BM + c - 1, t | (slot << 24), mask=hm)
        tl.store(SortedW + my_block * _BM + c - 1, w, mask=hm)
        scols = tl.arange(0, SCALE_POW2)
        cmask = scols < SCALE_COLS
        r = tl.arange(0, _BM)
        my_nblk = (my_count + _BM - 1) // _BM
        for j in range(0, my_nblk):
            ck = tl.minimum(tl.maximum(c - j * _BM, 0), 2 * _BM - 1)
            below = tl.cumsum(tl.histogram(ck, 2 * _BM), 0)
            tok, _ = tl.split(
                tl.permute(tl.reshape(below, (2, _BM)), (1, 0))
            )  # below[0:32]
            k = j * _BM + r
            sm = (k < my_count)[:, None] & cmask[None, :]
            sc = tl.load(
                RowScales + tok[:, None].to(tl.int64) * SCALE_COLS + scols[None, :],
                mask=sm,
                other=0,
            )
            tl.store(
                SortedScales
                + _shuffle_idx(NPAD, (my_block * _BM + k)[:, None], scols[None, :]),
                sc,
                mask=sm,
            )
        prow = my_block * _BM + my_count + r
        pm = r < my_nblk * _BM - my_count
        tl.store(SortedIds + prow, (T | (TOPK << 24)) + r * 0, mask=pm)
        tl.store(SortedW + prow, tl.zeros((_BM,), tl.float32), mask=pm)
        jb = tl.arange(0, WMAX)
        tl.store(SortedE + my_block + jb, e + jb * 0, mask=jb < my_nblk)


def fused_front_2k(
    partials,
    bias,
    global_scale,
    route_scale,
    x,
    start,
    num_experts,
    num_local,
    topk=8,
    fp8=False,
):
    """inkling2_aiter_front.fused_front's contract at 1-512 tokens: router partials (GROUPS, T, E) + bf16 x (T, H) ->
    (weights, ids, sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, q, sorted_scales, moe_buf) in AITER's
    layouts for block_m 32; experts [start, start + num_local) are local."""
    groups, t, e = partials.shape
    h = x.shape[1]
    assert (
        1 <= t <= MAX_TOKENS and e == num_experts and topk == 8 and h % QUANT_CHUNK == 0
    )
    assert num_local <= MAX_LOCAL_EXPERTS and partials.is_contiguous()
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    dev = x.device
    padded = t * topk + num_experts * BLOCK_M - topk
    padded = (padded + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    npad = ((h // 32) + 7) // 8 * 8
    logits = torch.empty((t, e), dtype=torch.float32, device=dev)
    ids = torch.empty((t, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((t, topk), dtype=torch.float32, device=dev)
    sorted_ids = torch.empty(padded, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(padded, dtype=torch.float32, device=dev)
    sorted_e = torch.empty(padded // BLOCK_M, dtype=torch.int32, device=dev)
    nvalid = torch.empty(2, dtype=torch.int32, device=dev)
    q = torch.empty((t, h if fp8 else h // 2), dtype=torch.uint8, device=dev)
    row_scales = torch.empty((t, h // 32), dtype=torch.uint8, device=dev)
    scales = torch.empty(
        ((padded + 31) // 32 * 32, npad), dtype=torch.uint8, device=dev
    )
    moe_buf = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
    _front2k_rows[(t + t * (h // QUANT_CHUNK),)](
        partials, bias, global_scale, route_scale, logits, ids, weights, x, q, moe_buf, row_scales, t,
        e, triton.next_power_of_2(e), groups, topk, h, QUANT_CHUNK, fp8,
        num_warps=4,
        enable_fp_fusion=False,  # as route_topk, for bitwise routing
    )  # fmt: skip
    _front2k_sort[(num_local,)](
        ids, weights, row_scales, sorted_ids, sorted_w, sorted_e, nvalid, scales, t, start,
        topk, num_local, triton.next_power_of_2(num_local + 1), npad, h // 32, triton.next_power_of_2(h // 32),
        triton.next_power_of_2(max(t, 16)), triton.next_power_of_2(triton.cdiv(MAX_TOKENS, BLOCK_M)),
        num_warps=8,
    )  # fmt: skip
    return weights, ids, sorted_ids, sorted_w, sorted_e, nvalid, q, scales, moe_buf
