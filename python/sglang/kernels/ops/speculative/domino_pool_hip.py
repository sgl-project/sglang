"""BF16 radix top-k for the Domino candidate pool on ROCm.

``bf16_pool_positions`` returns exactly ``scores.sort(dim=-1, descending=True,
stable=True).indices[:, :k]``: a radix select keeps the top k, ties at the k-th
score going to the lowest index, and a sort of those k order keys (score
descending, index ascending) lists them. The TP helpers select the same pool from
one all-gather of packed (score, position) pairs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The HIP kernels hold a row of at most this many scores in registers.
_HIP_MAX_ROW = 32768


@cache_once
def _jit_domino_pool_topk() -> Module:
    return load_jit(
        "domino_pool_topk_hip",
        cuda_files=["speculative/domino_pool_topk_hip.cuh"],
        cuda_wrappers=[
            ("run_local", "domino_pool_topk::DominoPoolTopKKernel::run_local"),
            ("run_tp_packed", "domino_pool_topk::DominoPoolTopKKernel::run_tp_packed"),
        ],
    )


@triton.jit
def _bf16_u16_to_sort_key(u_i32):
    # torch.sort's order as a 16-bit key: -inf 0x007F, +-0.0 0x8000, +inf 0xFF80,
    # every NaN 0xFFFF.
    u = tl.where(u_i32 == 0x8000, 0, u_i32)
    is_nan = (u & 0x7FFF) > 0x7F80
    is_neg = (u & 0x8000) != 0
    return tl.where(is_nan, 0xFFFF, tl.where(is_neg, u ^ 0xFFFF, u ^ 0x8000))


@triton.jit
def _find_cutoff_bin(hist, k_rem):
    # The bin holding the k_rem-th largest key, and the count above it.
    bins = tl.arange(0, 256)
    total = tl.sum(hist, axis=0)
    prefix = tl.cumsum(hist, axis=0)
    gt = total - prefix
    ge = gt + hist
    is_cut = (gt < k_rem) & (ge >= k_rem)
    b_cut = tl.sum(tl.where(is_cut, bins, 0), axis=0)
    gt_at_cut = tl.sum(tl.where(is_cut, gt, 0), axis=0)
    return b_cut, gt_at_cut


@triton.jit
def _order_key(sort_key, index):
    # Ascending order of these keys is (score descending, index ascending).
    return ((0xFFFF - sort_key).to(tl.int64) << 32) | index.to(tl.int64)


@triton.jit
def _bf16_topk_pack_kernel(
    SCORES_U16,  # [bs, N] uint16 view of BF16 scores
    OUT,  # [bs, K] int32: score bits | position << 16
    stride_s0,
    N,
    NUM_VALID,  # elements with col >= NUM_VALID are treated as -inf
    K,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row_ptr = SCORES_U16 + row * stride_s0
    neg_inf_u16: tl.constexpr = 0xFF80

    # Pass 1: coarse 256-bin histogram on upper 8 bits of sort key
    coarse = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        coarse += tl.histogram(sk >> 8, 256, mask=valid)

    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    k_rem = K - gt_hi

    # Pass 2: fine 256-bin histogram on lower 8 bits within hi_cut
    fine = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        in_hi = valid & ((sk >> 8) == hi_cut)
        fine += tl.histogram(sk & 0xFF, 256, mask=in_hi)

    lo_cut, gt_lo = _find_cutoff_bin(fine, k_rem)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = k_rem - gt_lo

    # Pass 3: deterministic ascending-index compaction
    out_pos = 0
    eq_taken = 0
    out_row = OUT + row * K
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        is_gt = valid & (sk > sk_cut)
        is_eq = valid & (sk == sk_cut)
        eq_rank = eq_taken + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        take = is_gt | (is_eq & (eq_rank < need_eq))
        dst = out_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
        packed = (raw & 0xFFFF) | ((offs & 0xFFFF) << 16)
        tl.store(out_row + dst, packed, mask=take)
        out_pos += tl.sum(take.to(tl.int32), axis=0)
        eq_taken += tl.sum(is_eq.to(tl.int32), axis=0)


@triton.jit
def _bf16_tp_packed_topk_1blk_kernel(
    GATHERED_I32,  # [tp_size, bs, local_k] int32 view of packed (bf16_u16 | (pos_u16 << 16))
    OUT_KEYS,  # [bs, K] int64 order keys of the global token ids
    bs,
    local_k,
    local_vocab_size,
    N,  # tp_size * local_k
    K,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    neg_inf_u16: tl.constexpr = 0xFF80
    rank_stride = bs * local_k
    row_off = row * local_k

    # Pass 1: coarse histogram
    coarse = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        coarse += tl.histogram(sk >> 8, 256, mask=valid)

    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    k_rem = K - gt_hi

    # Pass 2: fine histogram
    fine = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        in_hi = valid & ((sk >> 8) == hi_cut)
        fine += tl.histogram(sk & 0xFF, 256, mask=in_hi)

    lo_cut, gt_lo = _find_cutoff_bin(fine, k_rem)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = k_rem - gt_lo

    # Pass 3: ascending-index compaction to the global token ids' order keys
    out_pos = 0
    eq_taken = 0
    out_row = OUT_KEYS + row * K
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        is_gt = valid & (sk > sk_cut)
        is_eq = valid & (sk == sk_cut)
        eq_rank = eq_taken + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        take = is_gt | (is_eq & (eq_rank < need_eq))
        dst = out_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
        local_pos = (packed >> 16) & 0xFFFF
        global_id = r.to(tl.int64) * local_vocab_size + local_pos.to(tl.int64)
        tl.store(out_row + dst, _order_key(sk, global_id), mask=take)
        out_pos += tl.sum(take.to(tl.int32), axis=0)
        eq_taken += tl.sum(is_eq.to(tl.int32), axis=0)


# Rows above _HIP_MAX_ROW: four launches over CHUNK-wide slices of each row.


@triton.jit
def _bf16_topk_coarse_kernel(
    SCORES_U16,
    COARSE_HIST,  # [bs, 256] int32, pre-zeroed
    stride_s0,
    N,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    h = tl.histogram(sk >> 8, 256, mask=valid)
    bins = tl.arange(0, 256)
    tl.atomic_add(COARSE_HIST + row * 256 + bins, h)


@triton.jit
def _bf16_topk_fine_kernel(
    SCORES_U16,
    COARSE_HIST,  # [bs, 256] int32
    FINE_HIST,  # [bs, 256] int32, pre-zeroed
    stride_s0,
    N,
    K,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, _ = _find_cutoff_bin(coarse, K)

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    in_hi = valid & ((sk >> 8) == hi_cut)
    h = tl.histogram(sk & 0xFF, 256, mask=in_hi)
    tl.atomic_add(FINE_HIST + row * 256 + bins, h)


@triton.jit
def _bf16_topk_count_chunks_kernel(
    SCORES_U16,
    COARSE_HIST,
    FINE_HIST,
    CHUNK_GT,  # [bs, NUM_CHUNKS_P2] int32
    CHUNK_EQ,  # [bs, NUM_CHUNKS_P2] int32
    stride_s0,
    N,
    K,
    NUM_CHUNKS_P2: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    fine = tl.load(FINE_HIST + row * 256 + bins)
    lo_cut, _ = _find_cutoff_bin(fine, K - gt_hi)
    sk_cut = (hi_cut << 8) | lo_cut

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    n_gt = tl.sum((valid & (sk > sk_cut)).to(tl.int32), axis=0)
    n_eq = tl.sum((valid & (sk == sk_cut)).to(tl.int32), axis=0)
    tl.store(CHUNK_GT + row * NUM_CHUNKS_P2 + cid, n_gt)
    tl.store(CHUNK_EQ + row * NUM_CHUNKS_P2 + cid, n_eq)


@triton.jit
def _bf16_topk_emit_chunks_kernel(
    SCORES_U16,
    COARSE_HIST,
    FINE_HIST,
    CHUNK_GT,  # [bs, NUM_CHUNKS_P2] int32
    CHUNK_EQ,  # [bs, NUM_CHUNKS_P2] int32
    OUT_KEYS,  # [bs, K] int64 order keys
    stride_s0,
    N,
    K,
    num_chunks,
    NUM_CHUNKS_P2: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    fine = tl.load(FINE_HIST + row * 256 + bins)
    lo_cut, gt_lo = _find_cutoff_bin(fine, K - gt_hi)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = (K - gt_hi) - gt_lo

    c_idx = tl.arange(0, NUM_CHUNKS_P2)
    c_valid = c_idx < num_chunks
    all_gt = tl.load(CHUNK_GT + row * NUM_CHUNKS_P2 + c_idx, mask=c_valid, other=0)
    all_eq = tl.load(CHUNK_EQ + row * NUM_CHUNKS_P2 + c_idx, mask=c_valid, other=0)
    total_gt = tl.sum(all_gt, axis=0)
    base_gt = tl.sum(tl.where(c_idx < cid, all_gt, 0), axis=0)
    base_eq = tl.sum(tl.where(c_idx < cid, all_eq, 0), axis=0)

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    is_gt = valid & (sk > sk_cut)
    is_eq = valid & (sk == sk_cut)

    gt_dst = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
    eq_rank = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
    take_eq = is_eq & (eq_rank < need_eq)

    out_row = OUT_KEYS + row * K
    keys = _order_key(sk, offs)
    tl.store(out_row + gt_dst, keys, mask=is_gt)
    tl.store(out_row + total_gt + eq_rank, keys, mask=take_eq)


@triton.jit
def _pool_order_kernel(KEYS, OUT, K, BLOCK: tl.constexpr):
    # The keys are distinct, so any sort lists them one way.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    keys = tl.load(KEYS + row * K + offs, mask=mask, other=0x7FFFFFFFFFFFFFFF)
    keys = tl.sort(keys)
    tl.store(OUT + row * K + offs, keys & 0xFFFFFFFF, mask=mask)


@triton.jit
def _gather_owned_candidate_base_kernel(
    LOGITS,  # [num_steps, bs, local_vocab]
    CAND_IDS,  # [bs, K] int64
    OUT,  # [bs, num_steps, K]
    org_vocab_start,
    num_org,
    logits_s0,
    logits_s1,
    cand_s0,
    num_steps,
    K,
    BLOCK_K: tl.constexpr,
):
    step = tl.program_id(0)
    b = tl.program_id(1)
    k_tile = tl.program_id(2)
    offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < K
    cid = tl.load(CAND_IDS + b * cand_s0 + offs, mask=mask, other=0)
    local_pos = cid - org_vocab_start
    owned = mask & (local_pos >= 0) & (local_pos < num_org)
    val = tl.load(
        LOGITS + step * logits_s0 + b * logits_s1 + tl.where(owned, local_pos, 0),
        mask=owned,
        other=0.0,
    )
    tl.store(OUT + (b * num_steps + step) * K + offs, val, mask=mask)


def _order_pool(keys: torch.Tensor) -> torch.Tensor:
    bs, k = keys.shape
    out = torch.empty_like(keys)
    if bs:
        _pool_order_kernel[(bs,)](
            keys, out, k, BLOCK=triton.next_power_of_2(k), num_warps=8
        )
    return out


def bf16_pool_positions(scores: torch.Tensor, k: int) -> torch.Tensor:
    """``scores.sort(dim=-1, descending=True, stable=True).indices[:, :k]`` for
    2-D BF16 ``scores`` with a unit last stride."""
    bs, n = scores.shape
    assert scores.dtype == torch.bfloat16 and scores.stride(1) == 1
    assert 0 < k <= n
    keys = torch.empty((bs, k), dtype=torch.int64, device=scores.device)
    if bs == 0:
        return keys
    scores_u16 = scores.view(torch.uint16)
    if n <= _HIP_MAX_ROW:
        _jit_domino_pool_topk().run_local(scores_u16, keys, n, k, False)
        return _order_pool(keys)

    chunk = 2048
    num_chunks = triton.cdiv(n, chunk)
    num_chunks_p2 = triton.next_power_of_2(num_chunks)
    hists = torch.zeros((2, bs, 256), dtype=torch.int32, device=scores.device)
    coarse_hist, fine_hist = hists[0], hists[1]
    chunk_counts = torch.empty(
        (2, bs, num_chunks_p2), dtype=torch.int32, device=scores.device
    )
    chunk_gt, chunk_eq = chunk_counts[0], chunk_counts[1]
    grid = (bs, num_chunks)
    _bf16_topk_coarse_kernel[grid](
        scores_u16, coarse_hist, scores_u16.stride(0), n, CHUNK=chunk, num_warps=4
    )
    _bf16_topk_fine_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        scores_u16.stride(0),
        n,
        k,
        CHUNK=chunk,
        num_warps=4,
    )
    _bf16_topk_count_chunks_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        chunk_gt,
        chunk_eq,
        scores_u16.stride(0),
        n,
        k,
        NUM_CHUNKS_P2=num_chunks_p2,
        CHUNK=chunk,
        num_warps=4,
    )
    _bf16_topk_emit_chunks_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        chunk_gt,
        chunk_eq,
        keys,
        scores_u16.stride(0),
        n,
        k,
        num_chunks,
        NUM_CHUNKS_P2=num_chunks_p2,
        CHUNK=chunk,
        num_warps=8,
    )
    return _order_pool(keys)


def bf16_local_topk_pack_f32(
    pool_scores: torch.Tensor, num_org: int, local_k: int
) -> torch.Tensor:
    """A shard's top ``local_k`` of ``pool_scores`` [bs, local_vocab], columns from
    ``num_org`` on counting as -inf, in position order: [bs, local_k] int32 words
    of (BF16 score bits | position << 16), viewed as float32 for the all-gather."""
    bs, local_vocab = pool_scores.shape
    assert pool_scores.dtype == torch.bfloat16 and pool_scores.stride(1) == 1
    assert local_vocab <= 65535 and 0 < local_k <= local_vocab
    packed = torch.empty((bs, local_k), dtype=torch.int32, device=pool_scores.device)
    if bs:
        scores_u16 = pool_scores.view(torch.uint16)
        if local_vocab <= _HIP_MAX_ROW:
            _jit_domino_pool_topk().run_local(
                scores_u16, packed, num_org, local_k, True
            )
        else:
            _bf16_topk_pack_kernel[(bs,)](
                scores_u16,
                packed,
                scores_u16.stride(0),
                local_vocab,
                num_org,
                local_k,
                BLOCK=2048,
                num_warps=8,
            )
    return packed.view(torch.float32)


def bf16_tp_packed_pool_ids(
    gathered_packed: torch.Tensor,
    *,
    tp_size: int,
    batch_size: int,
    local_k: int,
    local_vocab_size: int,
    pool_size: int,
) -> torch.Tensor:
    """The global pool [batch_size, pool_size] (int64 token ids, stable-sort order)
    from the rank-major all-gather [tp_size * batch_size, local_k] of
    ``bf16_local_topk_pack_f32``. Rank r's shard starts at r * ``local_vocab_size``."""
    n = tp_size * local_k
    assert gathered_packed.is_contiguous() and 0 < pool_size <= n
    keys = torch.empty(
        (batch_size, pool_size), dtype=torch.int64, device=gathered_packed.device
    )
    if batch_size == 0:
        return keys
    gathered_i32 = gathered_packed.view(torch.int32)
    if n <= _HIP_MAX_ROW:
        _jit_domino_pool_topk().run_tp_packed(
            gathered_i32, keys, batch_size, local_k, local_vocab_size, n, pool_size
        )
    else:
        _bf16_tp_packed_topk_1blk_kernel[(batch_size,)](
            gathered_i32,
            keys,
            batch_size,
            local_k,
            local_vocab_size,
            n,
            pool_size,
            BLOCK=2048,
            num_warps=8,
        )
    return _order_pool(keys)


def gather_owned_candidate_base(
    local_feedback_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    org_vocab_start: int,
    num_org: int,
) -> torch.Tensor:
    """This shard's base logits of the candidates, 0 for those it does not own:
    [bs, num_steps, K] from ``local_feedback_logits`` [num_steps, bs, local_vocab]."""
    num_steps, bs, _ = local_feedback_logits.shape
    k = candidate_ids.shape[1]
    assert local_feedback_logits.stride(2) == 1 and candidate_ids.stride(1) == 1
    out = local_feedback_logits.new_empty((bs, num_steps, k))
    if num_steps and bs and k:
        block_k = 256
        _gather_owned_candidate_base_kernel[(num_steps, bs, triton.cdiv(k, block_k))](
            local_feedback_logits,
            candidate_ids,
            out,
            org_vocab_start,
            num_org,
            local_feedback_logits.stride(0),
            local_feedback_logits.stride(1),
            candidate_ids.stride(0),
            num_steps,
            k,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return out
