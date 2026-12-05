"""Grouped linear-verify sparse decode over FP8 (e4m3) KV and index-K caches for SM90.

Contract: a linear-chain target verify laid out as consecutive groups of 8 draft
rows per request (one req_to_token row per group, row j seeing one more token than
row j - 1); bf16 Q / index Q; float8_e4m3fn main K / V and index K with unit
per-tensor scales (the stored value is the value); 8 Q heads sharing 1 KV head, 1
index head, head dims 128, page = sparse block = 128 tokens (a selected block is one
contiguous page), top-16 with the local block forced (init 0, local 1), max block
score, no sinks, no index V. Caches are widened to fp16 in registers (exact), P is
rounded to fp16 before P.V, as the generic WIDEN_F16 decode kernels do. Verified on
H200 for 1..48 requests (plus CUDA-graph padding requests) at contexts up to 140k.
Precondition shared with the generic kernels: cache slots below a row's length
hold finite values (zero-initialised pool, saturating fp8 store); slots past the
request's longest row are masked on load.

A request is "trivial" when every draft row has <= 16 blocks: every block is
selected and the top-k does not read its scores. Launches:
  1. Index scores, the request's 8 index-q rows sharing the MMA M dimension so each
     index-K block is read once per request (fp16 x fp16, fp32 accumulation: exact
     on the integer grid; local block -> 1e29). Rows R = 8 * B:
       R <= SMs / 2  ``_verify_score_kernel``, one CTA per (request, chunk); its CTAs
                     trigger PDL at once so the top-k launches early (latency regime).
       R >  SMs / 2  ``_verify_score_flat_kernel``, one resident wave over the
                     flattened (request, block) list of non-trivial requests.
     With the union attention (B >= 16) both also zero the union bitmap words of the
     blocks they cover (non-trivial requests only).
  2. ``minimax_decode_topk`` (the generic decode path's JIT radix top-k), with
     ``early_release`` up to ``early_release_max_reqs`` requests: trivial rows skip
     the wait on the scores, selecting CTAs release the attention grid right after it.
  3. Attention, by batch size (graph-constant):
       B >= 16  ``_verify_union_attn_kernel``: one CTA per (request, split); the
                union of the 8 x 16 selections with an 8-bit draft-row membership
                mask per block (atomic-OR bitmap), each union block's K / V read
                once for all 64 (row, head) MMA rows; ``_verify_merge_rows_kernel``
                merges the splits.
       B < 16   ``_verify_attn_item_kernel``: one program per (row, top-k entry); the
                first draft row selecting a block computes it for every row that
                selected it; ``_verify_merge_items_kernel`` merges each row's slots.
Attention and merge use programmatic dependent launch where the architecture
supports it. Everything is CUDA-graph capturable: scratch lives in caller-owned
buffers (``grouped_verify_fp8_buffer_numels``), every host choice depends on the
batch size only, length-dependent choices are made on the device.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.minimax_decode_topk import minimax_decode_topk

NUM_DRAFT = 8
NUM_Q_HEADS = 8  # heads per attention tile (8 draft rows x 8 heads = 64 MMA rows)
SUPPORTED_Q_HEADS = (8, 16)  # per KV head: attention TP8, and TP4 as two groups of 8
HEAD_DIM = 128
BLOCK = 128
TOPK = 16
LOG2E = 1.4426950408889634
# Launch configuration (tuned on H200 on MiniMax-M3.1 TP8 FP8-KV verify shapes).
_CFG = {
    "attn_warps": 4,
    "attn_stages": 2,
    "attn_sub": 128,
    "score_target": 4096,
    "score_cap": 256,
    "score_stages": 3,
    "score_warps": 4,
    "union_min_reqs": 16,
    "attn_pf": 1,
    "flat_cmax": 32,
    "max_splits": 16,
    # Measured on H200: the early release wins up to 32 requests; on mixed-length batches
    # above 40 it moves the chain by -4% to +5% depending on the lengths, so it stays off there.
    "early_release_max_reqs": 32,
}


@triton.jit
def _verify_score_kernel(
    idx_q_ptr,
    idx_k_ptr,
    r2t_ptr,
    score_ptr,
    row_lens_ptr,
    row_slot_ptr,
    bm_ptr,  # [num_reqs, ncols] int32 union bitmap of the attention kernel, zeroed here (ZERO_BM)
    num_reqs,
    ncols,
    stride_q_r,
    stride_k_s,
    stride_r2t,
    stride_s_r,
    ND: tl.constexpr,
    BM: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    TOPK_C: tl.constexpr,
    NCH: tl.constexpr,
    STAGES: tl.constexpr,
    EARLY_TRIGGER: tl.constexpr,  # small top-k grid: let the (PDL-aware) radix top-k launch while scores are computed
    ZERO_BM: tl.constexpr,
    ZB: tl.constexpr,
    CMAX: tl.constexpr,
):
    pid = tl.program_id(0)
    req = pid % num_reqs
    ch = pid // num_reqs
    if EARLY_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    off_m = tl.arange(0, BM)
    m_valid = off_m < ND
    rows = req * ND + tl.minimum(off_m, ND - 1)
    lens = tl.load(row_lens_ptr + rows).to(tl.int32)
    sid = tl.load(row_slot_ptr + req * ND).to(
        tl.int64
    )  # issued with the lengths (one round trip, not two)
    nbs = (lens + BLK - 1) // BLK
    nb_max = tl.max(tl.where(m_valid, nbs, 0), axis=0)
    if nb_max <= TOPK_C:
        return  # every row's selection is trivial; the radix top-k does not read the scores
    csz = tl.cdiv(nb_max, NCH)
    b0 = ch * csz
    b1 = tl.minimum(b0 + csz, nb_max)
    if b0 >= b1:
        return
    if ZERO_BM:
        # the CTAs of a non-trivial request cover its blocks 0..nb_max-1 exactly once: zero their bitmap words
        for z0 in range(b0, b1, ZB):
            zo = z0 + tl.arange(0, ZB)
            tl.store(bm_ptr + req * ncols + zo, tl.zeros((ZB,), tl.int32), mask=zo < b1)
    off_n = tl.arange(0, BLK)
    off_d = tl.arange(0, D)
    r2t_base = r2t_ptr + sid * stride_r2t
    s_base = score_ptr + rows * stride_s_r
    if csz <= 2:
        q = tl.load(
            idx_q_ptr + rows[:, None] * stride_q_r + off_d[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        q = q.to(tl.float16)
        for blk in tl.range(b0, b1, num_stages=STAGES):
            slot0 = tl.load(r2t_base + blk * BLK).to(tl.int64)
            k = tl.load(
                idx_k_ptr + (slot0 + off_n)[:, None] * stride_k_s + off_d[None, :]
            ).to(tl.float16)
            s = tl.dot(
                q, tl.trans(k)
            )  # [BM, BLK] fp32 accumulation of exact fp16 products
            s = tl.where((blk * BLK + off_n)[None, :] < lens[:, None], s, float("-inf"))
            sc = tl.max(s, axis=1)
            sc = tl.where(blk == nbs - 1, 1e29, sc)
            tl.store(s_base + blk, sc, mask=m_valid & (blk < nbs))
    else:
        # longer chunks (long rows at C=1..8): the chunk's first-token slots are gathered up front, CMAX blocks per
        # gather (one req_to_token round trip per CMAX blocks instead of one ahead of each index-K load); the first
        # gather is issued before the q load, whose staging for the MMA waits on q's data
        off_c = tl.arange(0, CMAX)
        slot_v = tl.load(r2t_base + (b0 + off_c) * BLK, mask=b0 + off_c < b1, other=0)
        q = tl.load(
            idx_q_ptr + rows[:, None] * stride_q_r + off_d[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        q = q.to(tl.float16)
        for c0 in range(b0, b1, CMAX):
            c1 = tl.minimum(c0 + CMAX, b1)
            cur = slot_v
            slot_v = tl.load(
                r2t_base + (c1 + off_c) * BLK, mask=c1 + off_c < b1, other=0
            )  # next gather
            for blk in tl.range(c0, c1, num_stages=STAGES):
                slot0 = tl.sum(tl.where(off_c == blk - c0, cur, 0), axis=0).to(tl.int64)
                k = tl.load(
                    idx_k_ptr + (slot0 + off_n)[:, None] * stride_k_s + off_d[None, :]
                ).to(tl.float16)
                s = tl.dot(q, tl.trans(k))
                s = tl.where(
                    (blk * BLK + off_n)[None, :] < lens[:, None], s, float("-inf")
                )
                sc = tl.max(s, axis=1)
                sc = tl.where(blk == nbs - 1, 1e29, sc)
                tl.store(s_base + blk, sc, mask=m_valid & (blk < nbs))


@triton.jit
def _verify_score_flat_kernel(
    idx_q_ptr,
    idx_k_ptr,
    r2t_ptr,
    score_ptr,
    row_lens_ptr,
    row_slot_ptr,
    bm_ptr,  # [num_reqs, ncols] int32 union bitmap of the attention kernel, zeroed here (ZERO_BM)
    num_reqs,
    ncols,
    stride_q_r,
    stride_k_s,
    stride_r2t,
    stride_s_r,
    ND: tl.constexpr,
    BM: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    TOPK_C: tl.constexpr,
    NREQ: tl.constexpr,  # power of 2 >= num_reqs
    STAGES: tl.constexpr,
    ZERO_BM: tl.constexpr,
    ZB: tl.constexpr,
    CMAX: tl.constexpr,
):
    # One resident wave of CTAs over the flattened list of (request, block) score work. A request contributes its
    # nb_max blocks when it has a real selection (nb_max > TOPK) and nothing when it is trivial (the radix top-k does
    # not read its scores), so trivial batches cost one wave of near-empty CTAs instead of thousands of early exits,
    # and long / mixed batches are split evenly by blocks (every CTA streams an equal contiguous share).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    off_r = tl.arange(0, NREQ)
    off_w = tl.arange(0, ND)
    r_ok = off_r < num_reqs
    lens2 = tl.load(
        row_lens_ptr + off_r[:, None] * ND + off_w[None, :], mask=r_ok[:, None], other=0
    ).to(tl.int32)
    nbr = tl.max((lens2 + BLK - 1) // BLK, axis=1)
    work = tl.where(nbr > TOPK_C, nbr, 0)
    cum = tl.cumsum(work, axis=0)  # inclusive
    total = tl.sum(work, axis=0)
    start = (pid * total) // nprog
    end = ((pid + 1) * total) // nprog
    off_m = tl.arange(0, BM)
    m_valid = off_m < ND
    off_n = tl.arange(0, BLK)
    off_d = tl.arange(0, D)
    r = tl.sum(
        (cum <= start).to(tl.int32), axis=0
    )  # request holding flat block `start`
    g = start
    while (g < end) & (r < num_reqs):
        base = tl.sum(tl.where(off_r == r, cum - work, 0), axis=0)
        nb_r = tl.sum(tl.where(off_r == r, work, 0), axis=0)
        b0 = g - base
        b1 = tl.minimum(end - base, nb_r)
        if b1 > b0:
            if ZERO_BM:
                # the CTAs of a non-trivial request cover its blocks 0..nb_max-1 exactly once: zero their bitmap
                # words (trivial requests do not use the bitmap)
                for z0 in range(b0, b1, ZB):
                    zo = z0 + tl.arange(0, ZB)
                    tl.store(
                        bm_ptr + r * ncols + zo, tl.zeros((ZB,), tl.int32), mask=zo < b1
                    )
            rows = r * ND + tl.minimum(off_m, ND - 1)
            lens = tl.load(row_lens_ptr + rows).to(tl.int32)
            nbs = (lens + BLK - 1) // BLK
            sid = tl.load(row_slot_ptr + r * ND).to(tl.int64)
            q = tl.load(
                idx_q_ptr + rows[:, None] * stride_q_r + off_d[None, :],
                mask=m_valid[:, None],
                other=0.0,
            )
            q = q.to(tl.float16)
            r2t_base = r2t_ptr + sid * stride_r2t
            s_base = score_ptr + rows * stride_s_r
            # first-token slots gathered CMAX blocks at a time: the index-K loads do not wait on req_to_token loads
            off_c = tl.arange(0, CMAX)
            for c0 in range(b0, b1, CMAX):
                c1 = tl.minimum(c0 + CMAX, b1)
                slot_v = tl.load(
                    r2t_base + (c0 + off_c) * BLK, mask=c0 + off_c < c1, other=0
                )
                for blk in tl.range(c0, c1, num_stages=STAGES):
                    slot0 = tl.sum(tl.where(off_c == blk - c0, slot_v, 0), axis=0).to(
                        tl.int64
                    )
                    k = tl.load(
                        idx_k_ptr
                        + (slot0 + off_n)[:, None] * stride_k_s
                        + off_d[None, :]
                    ).to(tl.float16)
                    s = tl.dot(
                        q, tl.trans(k)
                    )  # [BM, BLK] fp32 accumulation of exact fp16 products
                    s = tl.where(
                        (blk * BLK + off_n)[None, :] < lens[:, None], s, float("-inf")
                    )
                    sc = tl.max(s, axis=1)
                    sc = tl.where(blk == nbs - 1, 1e29, sc)
                    tl.store(s_base + blk, sc, mask=m_valid & (blk < nbs))
        g = base + tl.maximum(b1, b0)
        r += 1


@triton.jit
def _prefetch_l2(ptrs, pred):
    # prefetch.global.L2 of one 128-byte line per element (pred != 0); the result is a dummy
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
        "=r,l,r",
        [ptrs, pred],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _prefetch_kv_slot(
    k_ptr, v_ptr, slot0, ok, stride_k_s, stride_v_s, BLK: tl.constexpr
):
    # L2 prefetch of the K and V pages (BLK tokens x 128 B each) starting at cache slot slot0, if ok
    off = tl.arange(0, 2 * BLK)
    tok = slot0 + (off % BLK)
    ptrs = tl.where(off < BLK, k_ptr + tok * stride_k_s, v_ptr + tok * stride_v_s)
    _prefetch_l2(ptrs, tl.full((2 * BLK,), 0, tl.int32) + ok.to(tl.int32))


@triton.jit
def _union_tile(
    q,
    k_ptr,
    v_ptr,
    slot0,
    x,
    memb,
    t0,
    lens_m,
    kv_len,
    m_i,
    l_i,
    acc,
    off_n,
    off_d,
    stride_k_s,
    stride_v_s,
    qk_scale,
    BLK: tl.constexpr,
    SUB: tl.constexpr,
):
    # one SUB-token tile of union block x (first cache slot slot0) for the 64 (draft row, head) MMA rows
    slots = slot0 + t0 + off_n
    # tokens past the request's longest row (kv_len) hold unwritten cache memory: loaded as zeros
    kv_ok = (x * BLK + t0 + off_n) < kv_len
    k = tl.load(
        k_ptr + slots[:, None] * stride_k_s + off_d[None, :],
        mask=kv_ok[:, None],
        other=0.0,
    ).to(tl.float16)
    v = tl.load(
        v_ptr + slots[:, None] * stride_v_s + off_d[None, :],
        mask=kv_ok[:, None],
        other=0.0,
    ).to(tl.float16)
    # raw logits; the positive qk_scale (incl. log2 e) is folded into the exp2 argument (one FMA)
    s = tl.dot(q, tl.trans(k))
    # rows whose draft row did not select the block are dropped through the exp2 bias (+inf -> p = 0) and keep
    # their running max; token masking is only needed on a tile that holds some member row's causal end
    lim = tl.where(memb, lens_m - (x * BLK + t0), SUB)
    if tl.min(lim, axis=0) < SUB:
        s = tl.where(off_n[None, :] < lim[:, None], s, float("-inf"))
    m_new = tl.where(memb, tl.maximum(m_i, tl.max(s, axis=1)), m_i)
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2((m_i - m_use) * qk_scale)
    bias = tl.where(memb, m_use * qk_scale, float("inf"))
    p = tl.exp2(s * qk_scale - bias[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
    return m_new, l_i, acc


@triton.jit
def _verify_union_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    r2t_ptr,
    topk_ptr,
    row_lens_ptr,
    row_slot_ptr,
    ul_ptr,  # [grid, ND * TOPK] int32 scratch: compacted union (block id << 8 | draft-row membership mask)
    us_ptr,  # [grid, ND * TOPK] int64 scratch: first-token cache slot of each union block
    bm_ptr,  # [num_reqs, ncols] int32 union bitmap (zeroed by the score kernel for non-trivial requests)
    op_ptr,  # [num_reqs, NS, ND * H, D] bf16 split partials (normalised)
    lse_ptr,  # [num_reqs, NS, ND * H] fp32 log2-sum-exp, -inf when the split saw nothing for that row
    o_ptr,
    stride_q_r,
    stride_q_h,
    stride_k_s,
    stride_v_s,
    stride_r2t,
    stride_t_r,
    stride_o_r,
    stride_o_h,
    ncols,
    qk_scale,
    ND: tl.constexpr,
    H: tl.constexpr,
    TOPK_C: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
    USE_PDL: tl.constexpr,
    STAGES: tl.constexpr,
    SUB: tl.constexpr,
    PF: tl.constexpr,
    GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    if GROUPS > 1:
        # axis 1: group of H heads with its own partials and union lists (attention TP4 runs two over one
        # bitmap: both OR the same bits); one group (attention TP8) compiles without any of this
        hg = tl.program_id(1)
        q_ptr += hg * H * stride_q_h
        o_ptr += hg * H * stride_o_h
        op_ptr += hg * (tl.num_programs(0) * (ND * H) * D)
        lse_ptr += hg * (tl.num_programs(0) * (ND * H))
        ul_ptr += hg * (tl.num_programs(0) * (ND * TOPK_C))
        us_ptr += hg * (tl.num_programs(0) * (ND * TOPK_C))
    req = pid // NS
    split = pid % NS
    M: tl.constexpr = ND * H
    NE: tl.constexpr = ND * TOPK_C
    off_m = tl.arange(0, M)
    m_draft = off_m // H
    m_head = off_m % H
    m_rows = req * ND + m_draft
    off_d = tl.arange(0, D)
    off_n = tl.arange(0, SUB)
    # inputs not produced by the previous kernel: load before the PDL wait
    sid = tl.load(row_slot_ptr + req * ND).to(tl.int64)
    lens_m = tl.load(row_lens_ptr + m_rows).to(tl.int32)
    nbs_m = (lens_m + BLK - 1) // BLK
    nb_max = tl.max(nbs_m, axis=0)
    kv_len = tl.max(lens_m, axis=0)
    # trivial request (every row has <= TOPK blocks): every row selects all its blocks, so the union is 0..nb_max-1
    # and block x belongs to the rows with nb > x. Derived from the row lengths: no top-k read, no scratch round trip.
    trivial = nb_max <= TOPK_C
    # a trivial request's split is known to be empty before the wait (same split rule as below): no q load
    q_need = (nb_max > TOPK_C) | (split * tl.cdiv(nb_max, NS) < nb_max)
    q = tl.load(
        q_ptr
        + m_rows[:, None] * stride_q_r
        + m_head[:, None] * stride_q_h
        + off_d[None, :],
        mask=q_need,
        other=0.0,
    ).to(tl.float16)
    if USE_PDL:
        if (
            trivial
        ):  # reads no top-k output (and not the bitmap): no wait on the top-k grid
            tl.extra.cuda.gdc_launch_dependents()
        else:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
    ul = ul_ptr + pid * NE
    us = us_ptr + pid * NE
    r2t_row = r2t_ptr + sid * stride_r2t
    m_i = tl.full((M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, D), dtype=tl.float32)
    NSUB: tl.constexpr = BLK // SUB
    if trivial:
        # union 0..nb_max-1, block i read from the token table, membership from the row lengths (no scratch)
        csz = tl.cdiv(nb_max, NS)
        i0 = split * csz
        i1 = tl.minimum(i0 + csz, nb_max)
        for pi in tl.static_range(PF):
            pslot = tl.load(r2t_row + (i0 + pi) * BLK, mask=i0 + pi < i1, other=0).to(
                tl.int64
            )
            _prefetch_kv_slot(
                k_ptr, v_ptr, pslot, i0 + pi < i1, stride_k_s, stride_v_s, BLK
            )
        for it in tl.range(i0 * NSUB, i1 * NSUB, num_stages=STAGES):
            i = it // NSUB
            t0 = (it % NSUB) * SUB
            if PF > 0:
                if it % NSUB == 0:
                    pslot = tl.load(
                        r2t_row + (i + PF) * BLK, mask=i + PF < i1, other=0
                    ).to(tl.int64)
                    _prefetch_kv_slot(
                        k_ptr, v_ptr, pslot, i + PF < i1, stride_k_s, stride_v_s, BLK
                    )
            slot0 = tl.load(r2t_row + i * BLK).to(tl.int64)
            m_i, l_i, acc = _union_tile(
                q,
                k_ptr,
                v_ptr,
                slot0,
                i,
                i < nbs_m,
                t0,
                lens_m,
                kv_len,
                m_i,
                l_i,
                acc,
                off_n,
                off_d,
                stride_k_s,
                stride_v_s,
                qk_scale,
                BLK,
                SUB,
            )
    else:
        # union of the request's selections with per-block draft-row membership bits: every entry ORs its row's bit
        # into the request's bitmap (zeroed by the score kernel; all splits of the request OR the same bits, so
        # after this CTA's own ORs the word is complete), then reads the word back with an atomic (L2-coherent)
        off_e = tl.arange(0, NE)
        d_e = off_e // TOPK_C
        e = tl.load(topk_ptr + (req * ND + d_e) * stride_t_r + (off_e % TOPK_C))
        valid_e = e >= 0
        # the first-token slot of every valid entry is loaded up front, beside the atomics (not after the owner test,
        # which waits on the bitmap read-back: one serial round trip fewer)
        slot_e = tl.load(r2t_row + tl.maximum(e, 0) * BLK, mask=valid_e, other=0).to(
            tl.int64
        )
        bmp = bm_ptr + req * ncols + tl.maximum(e, 0)
        tl.atomic_or(bmp, (1 << d_e).to(tl.int32), mask=valid_e, sem="relaxed")
        tl.debug_barrier()
        bits = tl.atomic_or(bmp, tl.zeros((NE,), tl.int32), mask=valid_e, sem="relaxed")
        owner = (e >= 0) & ((bits & ((1 << d_e) - 1)) == 0)
        oi = owner.to(tl.int32)
        rank = tl.cumsum(oi, axis=0) - 1
        n_u = tl.sum(oi, axis=0)
        tl.store(ul + rank, e * 256 + bits, mask=owner)
        tl.store(us + rank, slot_e, mask=owner)
        tl.debug_barrier()  # the CTA's own scratch writes are visible to all its threads after the barrier
        csz = tl.cdiv(n_u, NS)
        i0 = split * csz
        i1 = tl.minimum(i0 + csz, n_u)
        # the pipelined K / V copies of item i+1 are issued at the end of item i (behind the ul / us index loads),
        # so pull the pages PF items ahead into L2 explicitly to take DRAM latency off the per-item chain
        for pi in tl.static_range(PF):
            pslot = tl.load(us + i0 + pi, mask=i0 + pi < i1, other=0)
            _prefetch_kv_slot(
                k_ptr, v_ptr, pslot, i0 + pi < i1, stride_k_s, stride_v_s, BLK
            )
        for it in tl.range(i0 * NSUB, i1 * NSUB, num_stages=STAGES):
            i = it // NSUB
            t0 = (it % NSUB) * SUB
            if PF > 0:
                if it % NSUB == 0:
                    pslot = tl.load(us + i + PF, mask=i + PF < i1, other=0)
                    _prefetch_kv_slot(
                        k_ptr, v_ptr, pslot, i + PF < i1, stride_k_s, stride_v_s, BLK
                    )
            ev = tl.load(ul + i)
            slot0 = tl.load(us + i)
            m_i, l_i, acc = _union_tile(
                q,
                k_ptr,
                v_ptr,
                slot0,
                ev >> 8,
                ((ev >> m_draft) & 1) != 0,
                t0,
                lens_m,
                kv_len,
                m_i,
                l_i,
                acc,
                off_n,
                off_d,
                stride_k_s,
                stride_v_s,
                qk_scale,
                BLK,
                SUB,
            )
    m_i = m_i * qk_scale  # back to the scaled log2 domain for the lse
    inv = tl.where(l_i > 0, 1.0 / l_i, 0.0)
    out = acc * inv[:, None]
    if NS == 1:
        tl.store(
            o_ptr
            + m_rows[:, None] * stride_o_r
            + m_head[:, None] * stride_o_h
            + off_d[None, :],
            out.to(o_ptr.dtype.element_ty),
        )
    else:
        # an empty split stores only its -inf lse (the merge does not read partials whose lse is -inf)
        tl.store(
            op_ptr + (pid * M + off_m)[:, None] * D + off_d[None, :],
            out.to(op_ptr.dtype.element_ty),
            mask=i1 > i0,
        )
        tl.store(
            lse_ptr + pid * M + off_m,
            tl.where(l_i > 0, m_i + tl.log2(l_i), float("-inf")),
        )


@triton.jit
def _verify_merge_rows_kernel(
    op_ptr,
    lse_ptr,
    o_ptr,
    stride_o_r,
    stride_o_h,
    ND: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
    NS_P2: tl.constexpr,
    USE_PDL: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # one program per (row, group of H heads): its NS x H x D split partials
    row = tl.program_id(0)
    if GROUPS > 1:
        hg = tl.program_id(1)
        grid_g = (tl.num_programs(0) // ND) * NS  # attention programs per group
        o_ptr += hg * H * stride_o_h
        op_ptr += hg * (grid_g * (ND * H) * D)
        lse_ptr += hg * (grid_g * (ND * H))
    req = row // ND
    d = row % ND
    off_s = tl.arange(0, NS_P2)
    off_h = tl.arange(0, H)
    off_d = tl.arange(0, D)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    th = ((req * NS + off_s[:, None]) * ND + d) * H + off_h[None, :]  # [NS_P2, H]
    lse = tl.load(lse_ptr + th, mask=(off_s < NS)[:, None], other=float("-inf"))
    ok = lse > float("-inf")
    m = tl.max(lse, axis=0)  # [H]; every row selects >= 1 block (its local block)
    w = tl.where(ok, tl.exp2(lse - m[None, :]), 0.0)
    o = tl.load(
        op_ptr + th[:, :, None] * D + off_d[None, None, :],
        mask=ok[:, :, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(o * w[:, :, None], axis=0) / tl.sum(w, axis=0)[:, None]
    tl.store(
        o_ptr + row * stride_o_r + off_h[:, None] * stride_o_h + off_d[None, :],
        out.to(o_ptr.dtype.element_ty),
    )


@triton.jit
def _verify_attn_item_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    r2t_ptr,
    topk_ptr,
    row_lens_ptr,
    row_slot_ptr,
    op_ptr,  # [R, TOPK, H, D] partial outputs (normalised), slot = position of the block in the row's top-k list
    lse_ptr,  # [R, TOPK, H] log2-sum-exp of each partial, -inf for empty slots
    num_reqs,
    stride_q_r,
    stride_q_h,
    stride_k_s,
    stride_v_s,
    stride_r2t,
    stride_t_r,
    qk_scale,
    ND: tl.constexpr,
    H: tl.constexpr,
    TOPK_C: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    USE_PDL: tl.constexpr,
    SUB: tl.constexpr,
    SUB_STAGES: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # One program per (row, top-k entry). Entry (d, j) = block x is owned by the first draft row that selected x;
    # the owner computes block x once for every draft row that selected it (8 rows x 8 heads = 64 MMA rows, other
    # rows masked) and writes each such row's partial into that row's own slot (the position of x in its list).
    # Non-owner entries exit: their slot is written by the owner. Empty (-1) entries mark their slot empty.
    # Entry-major program order (draft row, slot) with the request minor: draft row 0's entries of every request,
    # which own most blocks, are dispatched first instead of trailing behind other requests' mostly non-owner programs.
    pid = tl.program_id(0)
    if GROUPS > 1:
        # axis 1: group of H heads (attention TP4 runs two groups over the same selection)
        hg = tl.program_id(1)
        q_ptr += hg * H * stride_q_h
        op_ptr += hg * (num_reqs * ND * TOPK_C * H * D)
        lse_ptr += hg * (num_reqs * ND * TOPK_C * H)
    req = pid % num_reqs
    p_e = pid // num_reqs
    d = p_e // TOPK_C
    j = p_e % TOPK_C
    row = req * ND + d
    off_h = tl.arange(0, H)
    off_m = tl.arange(0, ND * H)
    m_draft = off_m // H
    m_head = off_m % H
    off_j = tl.arange(0, TOPK_C)
    m_rows = req * ND + m_draft
    # independent loads first (latency-bound at small batch); topk comes from the previous kernel (PDL wait)
    sid = tl.load(row_slot_ptr + row).to(tl.int64)
    lens_m = tl.load(row_lens_ptr + m_rows).to(tl.int32)
    nbs_m = (lens_m + BLK - 1) // BLK
    if tl.max(nbs_m, axis=0) <= TOPK_C:
        # trivial request: every row's list is 0..nb-1, -1 tail (what the top-k emits), derived from the row lengths
        # without waiting on the top-k grid
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        nb_d = tl.max(tl.where(m_draft == d, nbs_m, 0), axis=0)
        x = tl.where(j < nb_d, j, -1)
        t64 = tl.where(off_j[None, :] < nbs_m[:, None], off_j[None, :], -1)
    else:
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        x = tl.load(topk_ptr + row * stride_t_r + j)
        t64 = tl.load(topk_ptr + m_rows[:, None] * stride_t_r + off_j[None, :])
    slot0 = tl.load(r2t_ptr + sid * stride_r2t + tl.maximum(x, 0) * BLK).to(tl.int64)
    if x < 0:
        tl.store(
            lse_ptr + (row * TOPK_C + j) * H + off_h,
            tl.full((H,), float("-inf"), tl.float32),
        )
        return
    eq = t64 == x
    mem = tl.max(eq.to(tl.int32), axis=1)
    pos = tl.sum(tl.where(eq, off_j[None, :], 0), axis=1)
    prev = tl.max(tl.where(m_draft < d, mem, 0), axis=0)
    if prev != 0:
        return
    inrun = (m_draft >= d) & (mem != 0)
    off_d = tl.arange(0, D)
    kv_end = (
        tl.max(lens_m, axis=0) - x * BLK
    )  # past it: unwritten page tail, loaded as zeros
    q_ptrs = (
        q_ptr
        + m_rows[:, None] * stride_q_r
        + m_head[:, None] * stride_q_h
        + off_d[None, :]
    )
    if SUB == BLK:
        off_n = tl.arange(0, BLK)
        slots = slot0 + off_n
        # K, V and q loads are all issued before any of them is converted / staged for the MMA (each staging has a
        # CTA barrier that waits for its data): one memory round trip instead of three
        kv_ok = off_n < kv_end
        k8 = tl.load(
            k_ptr + slots[:, None] * stride_k_s + off_d[None, :],
            mask=kv_ok[:, None],
            other=0.0,
        )
        v8 = tl.load(
            v_ptr + slots[:, None] * stride_v_s + off_d[None, :],
            mask=kv_ok[:, None],
            other=0.0,
        )
        q = tl.load(q_ptrs).to(tl.float16)
        k = k8.to(tl.float16)
        v = v8.to(tl.float16)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = inrun[:, None] & ((x * BLK + off_n)[None, :] < lens_m[:, None])
        s = tl.where(valid, s, float("-inf"))
        mx = tl.max(s, axis=1)
        m_safe = tl.where(mx == float("-inf"), 0.0, mx)
        p = tl.exp2(s - m_safe[:, None])
        l = tl.sum(p, axis=1)
        acc = tl.dot(p.to(v.dtype), v)
    else:
        q = tl.load(q_ptrs).to(tl.float16)
        off_n = tl.arange(0, SUB)
        m_safe = tl.full((ND * H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((ND * H,), dtype=tl.float32)
        acc = tl.zeros((ND * H, D), dtype=tl.float32)
        for t0 in tl.range(0, BLK, SUB, num_stages=SUB_STAGES):
            slots = slot0 + t0 + off_n
            kv_ok = (t0 + off_n) < kv_end
            k = tl.load(
                k_ptr + slots[:, None] * stride_k_s + off_d[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + slots[:, None] * stride_v_s + off_d[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )
            k = k.to(tl.float16)
            v = v.to(tl.float16)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            valid = inrun[:, None] & ((x * BLK + t0 + off_n)[None, :] < lens_m[:, None])
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_safe, tl.max(s, axis=1))
            m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_safe - m_new)
            p = tl.exp2(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_safe = m_new
    inv = tl.where(l > 0, 1.0 / l, 0.0)
    out = acc * inv[:, None]
    dst = (m_rows * TOPK_C + pos) * H + m_head
    tl.store(
        op_ptr + dst[:, None] * D + off_d[None, :],
        out.to(op_ptr.dtype.element_ty),
        mask=inrun[:, None],
    )
    tl.store(lse_ptr + dst, m_safe + tl.log2(l), mask=inrun)


@triton.jit
def _verify_merge_items_kernel(
    op_ptr,
    lse_ptr,
    o_ptr,
    stride_o_r,
    stride_o_h,
    H: tl.constexpr,
    D: tl.constexpr,
    TOPK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # one program per (row, group of H heads): the row's [TOPK, H, D] slot partials are contiguous (32 KB bf16)
    row = tl.program_id(0)
    if GROUPS > 1:
        hg = tl.program_id(1)
        o_ptr += hg * H * stride_o_h
        op_ptr += hg * (tl.num_programs(0) * TOPK_C * H * D)
        lse_ptr += hg * (tl.num_programs(0) * TOPK_C * H)
    off_t = tl.arange(0, TOPK_C)
    off_h = tl.arange(0, H)
    off_d = tl.arange(0, D)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    th = (row * TOPK_C + off_t[:, None]) * H + off_h[None, :]  # [TOPK, H]
    lse = tl.load(lse_ptr + th)
    ok = lse > float("-inf")
    m = tl.max(lse, axis=0)  # [H]; every row has >= 1 non-empty slot
    w = tl.where(ok, tl.exp2(lse - m[None, :]), 0.0)
    o = tl.load(
        op_ptr + th[:, :, None] * D + off_d[None, None, :],
        mask=ok[:, :, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(o * w[:, :, None], axis=0) / tl.sum(w, axis=0)[:, None]
    tl.store(
        o_ptr + row * stride_o_r + off_h[:, None] * stride_o_h + off_d[None, :],
        out.to(o_ptr.dtype.element_ty),
    )


def _pow2floor(x: int) -> int:
    return 1 << (max(1, x).bit_length() - 1)


def _score_chunks(num_reqs: int) -> int:
    # ~4096 programs (8 blocks each at 48 requests x 32k); empty chunks exit at once
    return min(_CFG["score_cap"], _pow2floor(max(1, _CFG["score_target"] // num_reqs)))


def _attn_splits(num_reqs: int, num_sms: int) -> int:
    # one wave of 2 resident CTAs per SM over the requests' unions (batch only)
    return max(1, min(_CFG["max_splits"], (2 * num_sms) // num_reqs))


_NUM_SMS: dict = {}
_FLAT_GRID: dict = {}  # (device, NREQ, union) -> resident CTAs of the flat score kernel


def _num_sms(dev: torch.device) -> int:
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _NUM_SMS:
        _NUM_SMS[key] = torch.cuda.get_device_properties(key).multi_processor_count
    return _NUM_SMS[key]


def _resident_ctas(kernel, num_warps: int, dev_index: int) -> int:
    """CTAs of a compiled kernel resident per SM (CUDA occupancy API, else a formula)."""
    shared = int(kernel.metadata.shared)
    try:
        from cuda.bindings import driver as cu

        err, n = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cu.CUfunction(kernel.function), num_warps * 32, shared
        )
        if int(err) == 0 and int(n) > 0:
            return int(n)
    except ImportError:
        pass
    props = torch.cuda.get_device_properties(dev_index)
    by_thr = props.max_threads_per_multi_processor // (num_warps * 32)
    per_warp = ((int(kernel.n_regs) * 32 + 255) // 256) * 256
    by_reg = (props.regs_per_multiprocessor // max(1, per_warp)) // num_warps
    by_smem = (
        props.shared_memory_per_multiprocessor // (shared + 1024) if shared else 32
    )
    return max(1, min(by_thr, by_reg, by_smem, 32))


def grouped_verify_fp8_score_cols(max_seqlen: int, row_width: int) -> int:
    """Score columns a call with this ``max_seqlen`` needs (one per 128-token block)."""
    return triton.cdiv(min(max_seqlen, row_width), BLOCK)


def grouped_verify_fp8_buffer_numels(
    num_rows: int, score_cols: int, num_sms: int, num_q_heads: int = NUM_Q_HEADS
) -> Tuple[int, ...]:
    """Element counts of the caller-owned scratch of a call with ``num_rows`` rows:
    (score fp32, topk int32, partial_o bf16, partial_lse fp32, union bitmap int32,
    union list int32, union slots int64)."""
    num_reqs = num_rows // NUM_DRAFT
    # both paths run every group of 8 heads in one launch, with partials per group
    n_item_o = num_rows * TOPK * num_q_heads * HEAD_DIM
    n_item_lse = num_rows * TOPK * num_q_heads
    if num_reqs < _CFG["union_min_reqs"]:
        return (num_rows * score_cols, num_rows * TOPK, n_item_o, n_item_lse, 1, 1, 1)
    groups = num_q_heads // NUM_Q_HEADS
    grid = num_reqs * _attn_splits(num_reqs, num_sms)
    m_rows = NUM_DRAFT * NUM_Q_HEADS
    n_entries = NUM_DRAFT * TOPK
    return (
        num_rows * score_cols,
        num_rows * TOPK,
        groups * grid * m_rows * HEAD_DIM,
        groups * grid * m_rows,
        num_reqs * score_cols,
        groups * grid * n_entries,
        groups * grid * n_entries,
    )


def _check_inputs(q, idx_q, k_cache, v_cache, idx_k_cache, seq_lens, slot_ids):
    if (
        q.dtype != torch.bfloat16
        or q.dim() != 3
        or q.shape[1] not in SUPPORTED_Q_HEADS
        or q.shape[2] != HEAD_DIM
    ):
        raise ValueError(
            f"q: expected bf16 [R, 8 or 16, 128], got {q.dtype} {tuple(q.shape)}"
        )
    if idx_q.dtype != torch.bfloat16 or idx_q.shape[1:] != (1, HEAD_DIM):
        raise ValueError(
            f"idx_q: expected bf16 [R, 1, 128], got {idx_q.dtype} {tuple(idx_q.shape)}"
        )
    if q.stride(2) != 1 or idx_q.stride(2) != 1 or idx_q.shape[0] != q.shape[0]:
        raise ValueError("q / idx_q need unit last stride and equal row counts")
    if q.shape[0] % NUM_DRAFT != 0:
        raise ValueError(f"rows {q.shape[0]} are not groups of {NUM_DRAFT} draft rows")
    for name, t in (
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("idx_k_cache", idx_k_cache),
    ):
        if (
            t.dtype != torch.float8_e4m3fn
            or t.shape[1:] != (1, HEAD_DIM)
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"{name}: expected a contiguous float8_e4m3fn [S, 1, 128] cache, "
                f"got {t.dtype} {tuple(t.shape)}"
            )
    if seq_lens.shape != (q.shape[0],) or slot_ids.shape != (q.shape[0],):
        raise ValueError("seq_lens / slot_ids must hold one entry per row")
    if not seq_lens.is_contiguous():
        raise ValueError("seq_lens must be contiguous")


def _scores(
    idx_q,
    idx_k_cache,
    req_to_token,
    score,
    seq_lens,
    slot_ids,
    bitmap,
    num_reqs,
    union,
    num_sms,
):
    rows = idx_q.shape[0]
    ncols = score.shape[2]
    common = (
        idx_q,
        idx_k_cache,
        req_to_token,
        score,
        seq_lens,
        slot_ids,
        bitmap,
        num_reqs,
        ncols,
        idx_q.stride(0),
        idx_k_cache.stride(0),
        req_to_token.stride(0),
        score.stride(1),
    )
    if rows <= num_sms // 2:
        # latency regime: (request, chunk) grid; the top-k launches early (PDL)
        nch = _score_chunks(num_reqs)
        _verify_score_kernel[(num_reqs * nch,)](
            *common,
            ND=NUM_DRAFT,
            BM=16,
            BLK=BLOCK,
            D=HEAD_DIM,
            TOPK_C=TOPK,
            NCH=nch,
            STAGES=_CFG["score_stages"],
            EARLY_TRIGGER=is_arch_support_pdl(),
            ZERO_BM=union,
            ZB=32,
            CMAX=16,
            num_warps=_CFG["score_warps"],
        )
        return
    # one resident wave over the flattened non-trivial (request, block) work
    dev = idx_q.device
    nreq_p2 = triton.next_power_of_2(num_reqs)
    key = (dev.index, nreq_p2, union)
    grid = _FLAT_GRID.get(key, 2 * num_sms)
    kernel = _verify_score_flat_kernel[(grid,)](
        *common,
        ND=NUM_DRAFT,
        BM=16,
        BLK=BLOCK,
        D=HEAD_DIM,
        TOPK_C=TOPK,
        NREQ=nreq_p2,
        STAGES=_CFG["score_stages"],
        ZERO_BM=union,
        ZB=32,
        CMAX=_CFG["flat_cmax"],
        num_warps=_CFG["score_warps"],
    )
    if key not in _FLAT_GRID:
        _FLAT_GRID[key] = num_sms * _resident_ctas(
            kernel, _CFG["score_warps"], dev.index if dev.index is not None else 0
        )


def grouped_verify_sparse_decode_fp8_sm90(
    q: torch.Tensor,  # [R, 8 or 16, 128] bf16, R = 8 * requests, draft rows consecutive
    idx_q: torch.Tensor,  # [R, 1, 128] bf16
    k_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn, contiguous, 128-token pages
    v_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn
    idx_k_cache: torch.Tensor,  # [S, 1, 128] float8_e4m3fn
    req_to_token: torch.Tensor,  # [max_reqs, row_width] int32
    seq_lens: torch.Tensor,  # [R] int32/int64 causal length of each row
    slot_ids: torch.Tensor,  # [R] int64, equal within a request's group
    max_seqlen: int,
    sm_scale: float,
    buffers: Tuple[torch.Tensor, ...],  # see grouped_verify_fp8_buffer_numels
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse attention of a grouped linear verify over FP8 caches and its selection.

    Returns ``o`` [R, H, 128] bf16 (freshly allocated) and ``topk_idx`` [1, R, 16]
    int32 (a view of the topk buffer: ascending block ids, -1 tail).
    """
    _check_inputs(q, idx_q, k_cache, v_cache, idx_k_cache, seq_lens, slot_ids)
    rows = q.shape[0]
    num_reqs = rows // NUM_DRAFT
    dev = q.device
    num_sms = _num_sms(dev)
    ncols = grouped_verify_fp8_score_cols(max_seqlen, req_to_token.shape[1])
    need = grouped_verify_fp8_buffer_numels(rows, ncols, num_sms, q.shape[1])
    if len(buffers) != len(need) or any(b.numel() < n for b, n in zip(buffers, need)):
        raise ValueError(f"scratch buffers too small for {rows} rows x {ncols} blocks")
    score_buf, topk_buf, _, _, bm_buf, _, _ = buffers
    score = score_buf[: need[0]].view(1, rows, ncols)
    topk_idx = topk_buf[: need[1]].view(1, rows, TOPK)
    o = torch.empty((rows, q.shape[1], HEAD_DIM), dtype=torch.bfloat16, device=dev)
    if rows == 0:
        return o, topk_idx
    union = num_reqs >= _CFG["union_min_reqs"]
    _scores(
        idx_q,
        idx_k_cache,
        req_to_token,
        score,
        seq_lens,
        slot_ids,
        bm_buf,
        num_reqs,
        union,
        num_sms,
    )
    minimax_decode_topk(
        score,
        seq_lens,
        BLOCK,
        TOPK,
        out=topk_idx,
        early_release=num_reqs <= _CFG["early_release_max_reqs"],
    )
    tk = topk_idx[0]
    use_pdl = is_arch_support_pdl()
    qk_scale = sm_scale * LOG2E
    _verify_attention(
        q=q,
        o=o,
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        tk=tk,
        seq_lens=seq_lens,
        slot_ids=slot_ids,
        buffers=buffers,
        need=need,
        num_reqs=num_reqs,
        num_sms=num_sms,
        ncols=ncols,
        union=union,
        qk_scale=qk_scale,
        use_pdl=use_pdl,
    )
    return o, topk_idx


def _verify_attention(
    *,
    q,
    o,
    k_cache,
    v_cache,
    req_to_token,
    tk,
    seq_lens,
    slot_ids,
    buffers,
    need,
    num_reqs,
    num_sms,
    ncols,
    union,
    qk_scale,
    use_pdl,
):
    """Attention over the selection in ``tk``, in groups of 8 heads (attention TP4
    serves 16 heads per KV head): every kernel takes the group as grid axis 1
    (GROUPS); with 8 heads they compile and launch as without the axis."""
    rows = q.shape[0]
    groups = q.shape[1] // NUM_Q_HEADS
    _, _, op_buf, lse_buf, bm_buf, ul_buf, us_buf = buffers
    pdl_launch = {"launch_pdl": True} if use_pdl else {}
    if not union:
        # small batches: one program per (row, top-k entry), latency-bound regime
        op = op_buf[: need[2]].view(groups, rows, TOPK, NUM_Q_HEADS, HEAD_DIM)
        lse = lse_buf[: need[3]].view(groups, rows, TOPK, NUM_Q_HEADS)
        sub, sub_stages = (BLOCK, 1) if num_reqs < 8 else (32, 2)
        _verify_attn_item_kernel[
            (rows * TOPK,) if groups == 1 else (rows * TOPK, groups)
        ](
            q,
            k_cache,
            v_cache,
            req_to_token,
            tk,
            seq_lens,
            slot_ids,
            op,
            lse,
            num_reqs,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            v_cache.stride(0),
            req_to_token.stride(0),
            tk.stride(0),
            qk_scale,
            ND=NUM_DRAFT,
            H=NUM_Q_HEADS,
            TOPK_C=TOPK,
            BLK=BLOCK,
            D=HEAD_DIM,
            USE_PDL=use_pdl,
            GROUPS=groups,
            SUB=sub,
            SUB_STAGES=sub_stages,
            num_warps=4,
            num_stages=1,
            **pdl_launch,
        )
        _verify_merge_items_kernel[(rows,) if groups == 1 else (rows, groups)](
            op,
            lse,
            o,
            o.stride(0),
            o.stride(1),
            H=NUM_Q_HEADS,
            D=HEAD_DIM,
            TOPK_C=TOPK,
            USE_PDL=use_pdl,
            GROUPS=groups,
            num_warps=4,
            **pdl_launch,
        )
        return
    ns = _attn_splits(num_reqs, num_sms)
    grid = num_reqs * ns
    m_rows = NUM_DRAFT * NUM_Q_HEADS
    op = op_buf[: need[2]].view(groups, grid, m_rows, HEAD_DIM)
    lse = lse_buf[: need[3]].view(groups, grid, m_rows)
    ul = ul_buf[: need[5]].view(groups, grid, NUM_DRAFT * TOPK)
    us = us_buf[: need[6]].view(groups, grid, NUM_DRAFT * TOPK)
    _verify_union_attn_kernel[(grid,) if groups == 1 else (grid, groups)](
        q,
        k_cache,
        v_cache,
        req_to_token,
        tk,
        seq_lens,
        slot_ids,
        ul,
        us,
        bm_buf,
        op,
        lse,
        o,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        v_cache.stride(0),
        req_to_token.stride(0),
        tk.stride(0),
        o.stride(0),
        o.stride(1),
        ncols,
        qk_scale,
        ND=NUM_DRAFT,
        H=NUM_Q_HEADS,
        TOPK_C=TOPK,
        BLK=BLOCK,
        D=HEAD_DIM,
        NS=ns,
        USE_PDL=use_pdl,
        GROUPS=groups,
        STAGES=_CFG["attn_stages"],
        SUB=_CFG["attn_sub"],
        PF=_CFG["attn_pf"],
        num_warps=_CFG["attn_warps"],
        **pdl_launch,
    )
    if ns > 1:
        _verify_merge_rows_kernel[(rows,) if groups == 1 else (rows, groups)](
            op,
            lse,
            o,
            o.stride(0),
            o.stride(1),
            ND=NUM_DRAFT,
            H=NUM_Q_HEADS,
            D=HEAD_DIM,
            NS=ns,
            NS_P2=triton.next_power_of_2(ns),
            USE_PDL=use_pdl,
            GROUPS=groups,
            num_warps=4,
            **pdl_launch,
        )
