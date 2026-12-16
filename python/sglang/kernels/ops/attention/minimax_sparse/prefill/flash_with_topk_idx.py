# Copyright 2025 XunhaoLai. All rights reserved.

import logging
from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx95_supported

from ..common.nvfp4 import Nvfp4Cache
from ..common.tile_ptr import tile_ptrs_2d
from ..common.utils import (
    _bitonic_merge,
    _sort_ids_ascending,
    check_sparse_kv_fp8,
    get_cu_seqblocks,
    robust_allocator,
    sparse_out_dtype,
    unit_scale,
)

# gfx950 MI350X: per-page wins at <=2 pages/block, loses at >=8
_MAX_PER_PAGE_SLOT_UNROLL = 2

logger = logging.getLogger(__name__)
_flashinfer_index_topk_warned = False


@triton.heuristics(
    {
        "BLOCK_SIZE_KD": lambda args: triton.next_power_of_2(args["qk_head_dim"]),
        "BLOCK_SIZE_VD": lambda args: triton.next_power_of_2(args["v_head_dim"]),
        "HAS_SINK": lambda args: args["sink_ptr"] is not None,
    }
)
@triton.autotune(
    configs=[
        # Small block (64x64): low shared mem, can use higher num_stages
        triton.Config(
            {"BLOCK_SIZE_Q": 64, "BLOCK_SIZE_K": 64}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 64, "BLOCK_SIZE_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 64, "BLOCK_SIZE_K": 64}, num_warps=4, num_stages=4
        ),
        # Medium block (64x128, 128x64): moderate shared mem, ns=2,3
        triton.Config(
            {"BLOCK_SIZE_Q": 64, "BLOCK_SIZE_K": 128}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 64, "BLOCK_SIZE_K": 128}, num_warps=8, num_stages=3
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 128, "BLOCK_SIZE_K": 64}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 128, "BLOCK_SIZE_K": 64}, num_warps=8, num_stages=3
        ),
        # Large block (128x128): high shared mem, ns=2,3 only, nw=8
        triton.Config(
            {"BLOCK_SIZE_Q": 128, "BLOCK_SIZE_K": 128}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BLOCK_SIZE_Q": 128, "BLOCK_SIZE_K": 128}, num_warps=8, num_stages=3
        ),
    ],
    key=[
        "qk_head_dim",
        "v_head_dim",
        "block_size",
        "use_gumbel_topk",
        "SCORE_TYPE",
        "DISABLE_INDEX_VALUE",
    ],
)
@triton.jit
def _flash_attn_fwd_with_block_score_kernel(
    q_ptr,  # Q: n x h x d
    k_cache_ptr,  # K paged: max_slots x kh x d
    v_cache_ptr,  # V paged: max_slots x kh x d
    sink_ptr,  # Sink: h x d
    o_ptr,  # O: n x h x d
    score_ptr,  # Score: h x n x max_seqblock
    req_to_token_ptr,  # req_to_token: max_reqs x max_kv_len
    # seqlens
    cu_seqlens,
    seq_lens,
    prefix_lens,
    slot_ids,
    # shape
    max_slots,
    num_heads,
    gqa_group_size,
    qk_head_dim,
    v_head_dim,
    block_size: tl.constexpr,
    # sm_scale
    sm_scale,
    # per-tensor KV dequant scales (1.0 when the cache is unit-scaled)
    k_scale,
    v_scale,
    # gumbel topk
    use_gumbel_topk: tl.constexpr,
    gumbel_seed,
    # stride
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_s,
    stride_k_h,
    stride_k_d,
    stride_v_s,
    stride_v_h,
    stride_v_d,
    stride_sink_h,
    stride_sink_d,
    stride_o_n,
    stride_o_h,
    stride_o_d,
    stride_s_h,
    stride_s_q,
    stride_s_k,
    stride_r2t_b,
    # META parameters
    BLOCK_SIZE_Q: tl.constexpr,  # q block size
    BLOCK_SIZE_K: tl.constexpr,  # k block size
    BLOCK_SIZE_KD: tl.constexpr,
    BLOCK_SIZE_VD: tl.constexpr,
    # has sink
    HAS_SINK: tl.constexpr,
    SCORE_TYPE: tl.constexpr,
    DISABLE_INDEX_VALUE: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tl.static_assert(SCORE_TYPE == "max" or SCORE_TYPE == "lse")
    sm_scale_log2e = sm_scale * 1.4426950409
    tl.static_assert(BLOCK_SIZE_K >= block_size)
    BLOCKS_PER_K_BLOCK: tl.constexpr = BLOCK_SIZE_K // block_size
    # get batch id and head id
    pid_q, pid_bh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bh // num_heads
    pid_h = pid_bh % num_heads
    pid_kh = pid_h // gqa_group_size
    # get q k start and len after rmpad
    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    sid = (
        tl.load(slot_ids + pid_b).to(tl.int64) + max_slots
    ) % max_slots  # safety against negative
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return
    block_num = (seq_len + block_size - 1) // block_size
    # init qkv pointer
    q_ptrs, q_ptrs_mask = tile_ptrs_2d(
        q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        q_len,
        qk_head_dim,
        stride_q_n,
        stride_q_d,
        pid_q * BLOCK_SIZE_Q,
        0,
        BLOCK_SIZE_Q,
        BLOCK_SIZE_KD,
    )
    s_ptrs_col = 0
    s_ptrs, s_ptrs_mask = tile_ptrs_2d(
        score_ptr + seq_start * stride_s_q + pid_h * stride_s_h,
        q_len,
        block_num,
        stride_s_q,
        stride_s_k,
        pid_q * BLOCK_SIZE_Q,
        s_ptrs_col,
        BLOCK_SIZE_Q,
        BLOCKS_PER_K_BLOCK,
    )
    # load q
    q = tl.load(q_ptrs, mask=q_ptrs_mask, other=0.0)
    if HAS_SINK:
        off_d = tl.arange(0, BLOCK_SIZE_KD)
        sink = tl.load(
            sink_ptr + pid_h * stride_sink_h + off_d * stride_sink_d,
            mask=off_d < qk_head_dim,
            other=0,
        )
    # init statistics
    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_kd = tl.arange(0, BLOCK_SIZE_KD)
    off_vd = tl.arange(0, BLOCK_SIZE_VD)
    off_bpk = tl.arange(0, BLOCKS_PER_K_BLOCK)
    kd_mask = off_kd < qk_head_dim
    vd_mask = off_vd < v_head_dim
    if HAS_SINK:
        m_i = tl.zeros((BLOCK_SIZE_Q,), dtype=tl.float32)
        lse_i = tl.zeros((BLOCK_SIZE_Q,), dtype=tl.float32)
        qsink = (
            tl.sum(q.to(tl.float32) * sink[None, :].to(tl.float32), axis=1)
            * sm_scale_log2e
        )  # (BLOCK_SIZE_Q,)
        m_i += qsink
        lse_i += qsink
    else:
        m_i = tl.full((BLOCK_SIZE_Q,), float("-inf"), dtype=tl.float32)
        lse_i = tl.full((BLOCK_SIZE_Q,), float("-inf"), dtype=tl.float32)
    acc_o = tl.full((BLOCK_SIZE_Q, BLOCK_SIZE_VD), 0, dtype=tl.float32)
    # attention
    diag_start = (prefix_len + pid_q * BLOCK_SIZE_Q) // BLOCK_SIZE_K * BLOCK_SIZE_K
    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)
    for i in tl.range(0, hi, BLOCK_SIZE_K):
        # paged load K via req_to_token: pos -> slot -> k_cache
        pos = i + off_k
        pos_mask = pos < seq_len
        slots = tl.load(
            req_to_token_ptr + sid * stride_r2t_b + pos,
            mask=pos_mask,
            other=0,
        ).to(tl.int64)
        slots = (slots + max_slots) % max_slots  # safety against negative
        # k shape: [BLOCK_SIZE_KD, BLOCK_SIZE_K] (transposed for tl.dot)
        k = tl.load(
            k_cache_ptr
            + slots[None, :] * stride_k_s
            + pid_kh * stride_k_h
            + off_kd[:, None] * stride_k_d,
            mask=kd_mask[:, None] & pos_mask[None, :],
            other=0.0,
        )
        if IS_FP8:
            # fp8 index K cache: widening cast with bf16/fp16 Q, no-op with fp8
            # Q (fp8 attn-GEMM mode; tl.dot runs fp8x8). Compiled out for bf16.
            k = k.to(q.dtype)
        # compute qk
        qk = tl.dot(q, k) * (sm_scale_log2e * k_scale)
        if i >= diag_start:
            qk = tl.where(off_q[:, None] >= (i + off_k)[None, :], qk, float("-inf"))
        # K boundary mask: positions beyond seq_len contribute -inf
        qk += tl.where(pos_mask[None, :], 0, float("-inf"))
        # save score
        score = tl.reshape(
            qk, (BLOCK_SIZE_Q, BLOCKS_PER_K_BLOCK, block_size), can_reorder=False
        )
        sub_max = tl.max(score, axis=2)
        if SCORE_TYPE == "max":
            score = sub_max
        else:  # "lse"
            # fully-masked sub-blocks produce NaN via -inf - (-inf); clamp
            # back to -inf so downstream bitonic sort sees a clean sentinel.
            score = sub_max + tl.log2(
                tl.sum(tl.exp2(score - sub_max[:, :, None]), axis=2)
            )
            score = tl.where(score != score, float("-inf"), score)
        if use_gumbel_topk:
            # generate non-conflicting offset for random generation
            # noise_offset shape: (BLOCK_SIZE_Q, BLOCKS_PER_K_BLOCK)
            # random seed include head id, batch id and gumbel seed
            # (Head low 7 bits | Batch middle 12 bits | Other high bits)
            local_seed = (pid_h | (pid_b << 7) | (gumbel_seed << 19)).to(tl.int32)
            # noise offset include q index and k block index
            # [31-13: Q (19bits)] | [12-0: K_Block (13bits)]
            noise_offset = (off_q << 13)[:, None] | (off_bpk + i // block_size)[None, :]
            # gumbel noise (scaled to log2 scale to match sm_scale_log2e)
            noise = tl.rand(local_seed, offset=noise_offset)
            noise = tl.clamp(noise, min=1e-9, max=1 - 1e-9)  # avoid log(0)
            noise = -tl.log(-tl.log(noise)) * 1.4426950409
            score += noise
        tl.store(s_ptrs, score.to(score_ptr.dtype.element_ty), mask=s_ptrs_mask)
        if not DISABLE_INDEX_VALUE:
            # compute m_ij and l_ij
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            # scale acc_o
            acc_o_scale = tl.exp2(m_i - m_ij)
            acc_o = acc_o * acc_o_scale[:, None]
            # paged load V
            v = tl.load(
                v_cache_ptr
                + slots[:, None] * stride_v_s
                + pid_kh * stride_v_h
                + off_vd[None, :] * stride_v_d,
                mask=pos_mask[:, None] & vd_mask[None, :],
                other=0.0,
            )
            if IS_FP8:
                # Cast V to the compute dtype (widening for bf16/fp16 Q; no-op
                # for fp8 Q where P is quantized to e4m3 for the fp8 PV MMA).
                v = v.to(q.dtype)
            p = p.to(v.dtype)
            acc_o += tl.dot(p, v) * v_scale
            # update statistics
            m_i = m_ij
            lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        # update ptrs
        s_ptrs_col = s_ptrs_col + BLOCKS_PER_K_BLOCK
        s_ptrs, s_ptrs_mask = tile_ptrs_2d(
            score_ptr + seq_start * stride_s_q + pid_h * stride_s_h,
            q_len,
            block_num,
            stride_s_q,
            stride_s_k,
            pid_q * BLOCK_SIZE_Q,
            s_ptrs_col,
            BLOCK_SIZE_Q,
            BLOCKS_PER_K_BLOCK,
        )
    if not DISABLE_INDEX_VALUE:
        # final scale
        acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
        # save output
        o_ptrs, o_ptrs_mask = tile_ptrs_2d(
            o_ptr + seq_start * stride_o_n + pid_h * stride_o_h,
            q_len,
            v_head_dim,
            stride_o_n,
            stride_o_d,
            pid_q * BLOCK_SIZE_Q,
            0,
            BLOCK_SIZE_Q,
            BLOCK_SIZE_VD,
        )
        tl.store(o_ptrs, acc_o.to(o_ptr.dtype.element_ty), mask=o_ptrs_mask)


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.autotune(
    configs=[
        # Large configs for H200/B200 to support larger topk
        triton.Config({"BLOCK_SIZE_K": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE_K": 64}, num_warps=2, num_stages=2),
    ],
    key=[
        "BLOCK_SIZE_T"
    ],  # use BLOCK_SIZE_T instead of topk to reduce autotune frequency
)
@triton.jit
def _topk_index_kernel(
    s_ptr,  # Score: h x n x max_seqblock
    ti_ptr,  # topk_idx: h x n x topk
    # size
    sample_interval: tl.constexpr,
    block_size: tl.constexpr,
    # seqlens
    cu_seqlens,
    cu_seqblocks_q,
    prefix_lens,
    # shape
    topk,  # not constexpr to avoid recompilation when topk changes
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    # stride
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    # META parameters
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MASK_INIT: tl.constexpr,
    MASK_LOCAL: tl.constexpr,
):
    tl.static_assert(
        BLOCK_SIZE_K > BLOCK_SIZE_T
    )  # use BLOCK_SIZE_T instead of topk (stricter but safe)
    # get batch id and head id
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    # get q k start and len after rmpad
    seq_start = tl.load(cu_seqlens + pid_b)
    block_start = tl.load(cu_seqblocks_q + pid_b)
    block_num = tl.load(cu_seqblocks_q + pid_b + 1) - block_start
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q >= block_num:
        return
    # offsets
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_t = tl.arange(0, BLOCK_SIZE_T)
    # init qkv pointer
    s_ptrs = (
        s_ptr
        + (seq_start + pid_q * sample_interval) * stride_s_n
        + pid_h * stride_s_h
        + off_k * stride_s_k
    )
    # init statistics
    topk_score = tl.full((BLOCK_SIZE_K,), -1e30, dtype=tl.float32)
    topk_idx = tl.full((BLOCK_SIZE_K,), 0, dtype=tl.int32)
    left_half_mask = tl.arange(0, BLOCK_SIZE_K) < BLOCK_SIZE_K // 2
    # compute topk
    valid_blocks = (prefix_len + pid_q * sample_interval + block_size) // block_size
    for i in tl.range(0, valid_blocks, BLOCK_SIZE_K):
        # masks
        causal_mask = i + off_k < valid_blocks
        local_mask = i + off_k >= max(0, valid_blocks - local_blocks)
        init_mask = i + off_k < init_blocks
        # load score
        score = tl.load(s_ptrs, mask=causal_mask, other=-1e30).to(tl.float32)
        # handle NaN: NaN inputs cause bitonic sort to fail, resulting in invalid indices (-2)
        # appearing in the topk list. We replace NaN with -inf to maintain sort order.
        score = tl.where(score != score, -1e30, score)
        s_ptrs = s_ptrs + stride_s_k * BLOCK_SIZE_K
        # fill init and local part, make sure init part is always in topk
        # and at the first position. Note: must use causal_mask to protect
        # init_mask to avoid selecting blocks outside causal window
        if MASK_INIT:
            score = tl.where(causal_mask & init_mask, score - 1e29, score)
        else:
            score = tl.where(causal_mask & init_mask, 1e30, score)
        if MASK_LOCAL:
            score = tl.where(causal_mask & local_mask, score - 1e28, score)
        else:
            score = tl.where(causal_mask & local_mask, 1e29, score)
        # bitonic merge
        topk_score, last_topk_score = score, topk_score
        topk_idx, last_topk_idx = (tl.where(causal_mask, i + off_k + 1, 0), topk_idx)
        n_dims: tl.constexpr = tl.standard._log2(BLOCK_SIZE_K)
        for j in tl.static_range(1, n_dims):
            topk_score, topk_idx = _bitonic_merge(
                topk_score, topk_idx.to(tl.int32), j, 2, n_dims
            )
        if i != 0:
            topk_score, topk_idx = _bitonic_merge(
                topk_score, topk_idx.to(tl.int32), n_dims, False, n_dims
            )
            topk_score_new = last_topk_score * left_half_mask + topk_score * (
                1 - left_half_mask
            )
            topk_idx_new = last_topk_idx * left_half_mask + topk_idx * (
                1 - left_half_mask
            )
            topk_score, topk_idx = _bitonic_merge(
                topk_score_new, topk_idx_new.to(tl.int32), n_dims, True, n_dims
            )
        else:
            topk_score, topk_idx = _bitonic_merge(
                topk_score, topk_idx.to(tl.int32), n_dims, True, n_dims
            )
    # get topk, shape: [BLOCK_SIZE_T,]
    topk_mask = tl.arange(0, BLOCK_SIZE_K // BLOCK_SIZE_T) == 0
    topk_idx = tl.sum(
        topk_mask[:, None]
        * tl.reshape(topk_idx - 1, [BLOCK_SIZE_K // BLOCK_SIZE_T, BLOCK_SIZE_T]),
        axis=0,
    )
    # Ascending by block id, -1 tail: the MSA fmha_sm100 consumer requires
    # sorted kv_block_indexes (the bitonic pass above orders by score).
    topk_idx = _sort_ids_ascending(topk_idx, min(topk, valid_blocks), BLOCK_SIZE_T)
    # save topk
    ti_ptrs = (
        ti_ptr
        + (block_start + pid_q) * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t
    )
    topk_mask = tl.arange(0, BLOCK_SIZE_T) < min(topk, valid_blocks)
    tl.store(ti_ptrs, topk_idx.to(ti_ptrs.dtype.element_ty), mask=topk_mask)


@triton.heuristics(
    {"BLOCK_SIZE_KD": lambda args: triton.next_power_of_2(args["qk_head_dim"])}
)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_Q": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_Q": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE_Q": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_Q": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE_Q": 128}, num_warps=8, num_stages=3),
    ],
    key=["qk_head_dim", "block_size"],
)
@triton.jit
def _index_block_score_only_kernel(
    q_ptr,  # Q: [total_q, h, d]
    k_cache_ptr,  # K paged: [max_slots, kh, d]
    score_ptr,  # Score: [h, total_q, max_seqblock]
    req_to_token_ptr,  # [max_reqs, max_kv_len]
    cu_seqlens,
    seq_lens,
    prefix_lens,
    slot_ids,
    max_slots,
    num_heads,
    gqa_group_size,
    qk_head_dim,
    sm_scale,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_s,
    stride_k_h,
    stride_k_d,
    stride_s_h,
    stride_s_q,
    stride_s_k,
    stride_r2t_b,
    BLOCK_SIZE_Q: tl.constexpr,
    block_size: tl.constexpr,  # sparse K block size (== 128)
    page_size: tl.constexpr,  # paged-cache page size; block_size % page_size == 0
    PER_PAGE_SLOTS: tl.constexpr,  # derive slots from one base slot per page
    BLOCK_SIZE_KD: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Causal max index score per query and KV block, without the index-value output.

    With PER_PAGE_SLOTS, each token's slot is derived as base_slot + in-page offset
    from one req_to_token load per page, relying on the allocator's contiguous pages.
    """
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q, pid_bh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bh // num_heads
    pid_h = pid_bh % num_heads
    pid_kh = pid_h // gqa_group_size
    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return
    sid = (tl.load(slot_ids + pid_b).to(tl.int64) + max_slots) % max_slots

    q_ptrs, q_ptrs_mask = tile_ptrs_2d(
        q_ptr + seq_start * stride_q_n + pid_h * stride_q_h,
        q_len,
        qk_head_dim,
        stride_q_n,
        stride_q_d,
        pid_q * BLOCK_SIZE_Q,
        0,
        BLOCK_SIZE_Q,
        BLOCK_SIZE_KD,
    )
    q = tl.load(q_ptrs, mask=q_ptrs_mask, other=0.0)

    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, block_size)
    off_kd = tl.arange(0, BLOCK_SIZE_KD)
    q_row = pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    q_store_mask = q_row < q_len
    pages_per_block: tl.constexpr = block_size // page_size
    # Within a sparse block, each token's page index and in-page offset are fixed.
    page_of = off_k // page_size  # [block_size] which physical page (0..pages-1)
    in_page = off_k % page_size  # [block_size] offset inside that page

    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)
    for i in tl.range(0, hi, block_size):
        blk = i // block_size
        pos = i + off_k
        pos_mask = pos < seq_len
        # One base-slot load per page instead of one per token.
        if PER_PAGE_SLOTS:
            slots = tl.zeros([block_size], dtype=tl.int64)
            for p in tl.static_range(0, pages_per_block):
                page_tok0 = i + p * page_size
                base_slot = tl.load(
                    req_to_token_ptr + sid * stride_r2t_b + page_tok0,
                    mask=page_tok0 < seq_len,
                    other=0,
                ).to(tl.int64)
                base_slot = (base_slot + max_slots) % max_slots
                slots = tl.where(page_of == p, base_slot + in_page, slots)
        else:
            slots = tl.load(
                req_to_token_ptr + sid * stride_r2t_b + pos,
                mask=pos_mask,
                other=0,
            ).to(tl.int64)
            slots = (slots + max_slots) % max_slots
        # head_dim (128) is a power of 2 == BLOCK_SIZE_KD, so the dim mask is
        # always true -> only mask the K (token) dimension.
        k = tl.load(
            k_cache_ptr
            + slots[None, :] * stride_k_s
            + pid_kh * stride_k_h
            + off_kd[:, None] * stride_k_d,
            mask=pos_mask[None, :],
            other=0.0,
        )
        if IS_FP8:
            # Widening dequant for an fp8 index-K cache with bf16 Q; exact
            # no-op cast when Q is fp8 too. Compiled out for bf16 K.
            k = k.to(q.dtype)
        qk = tl.dot(q, k) * sm_scale_log2e
        # single fused causal + K-boundary mask
        qk = tl.where(
            (off_q[:, None] >= pos[None, :]) & pos_mask[None, :], qk, float("-inf")
        )
        score = tl.max(qk, axis=1)  # [BLOCK_SIZE_Q]
        s_ptrs = (
            score_ptr
            + pid_h * stride_s_h
            + (seq_start + q_row) * stride_s_q
            + blk * stride_s_k
        )
        tl.store(s_ptrs, score, mask=q_store_mask)


def _use_fused_index_topk(
    q: torch.Tensor,
    k_cache: Union[torch.Tensor, Nvfp4Cache],
    *,
    disable_index_value: bool,
    score_type: str,
    sink: Optional[torch.Tensor],
    q_scale: Optional[float],
    k_scale: float,
    topk: int,
    local_blocks: int,
    page_size: int,
    block_size_q: int,
    block_size_k: int,
) -> bool:
    # Scale-free max scores: a positive sm_scale cannot change which blocks win.
    if not (
        is_gfx95_supported()
        and disable_index_value
        and score_type == "max"
        and sink is None
        and q_scale in (None, 1.0)
        and k_scale == 1.0
        and block_size_q == 1
    ):
        return False
    try:
        from .index_topk_gfx950 import can_fuse_index_topk
    except ImportError:  # Gluon without the CDNA4 MFMA op
        return False
    return can_fuse_index_topk(q, k_cache, topk, local_blocks, page_size, block_size_k)


def _use_flashinfer_index_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    disable_index_value: bool,
    score_type: str,
    sink: Optional[torch.Tensor],
    k_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    page_size: int,
    block_size_q: int,
    block_size_k: int,
) -> bool:
    # Scale-free max scores: a positive sm_scale or q_scale cannot change which blocks win.
    if not (
        disable_index_value and score_type == "max" and sink is None and k_scale == 1.0
    ):
        return False
    from .index_topk_sm107 import index_topk_available, supports_index_topk

    return index_topk_available(q.device) and supports_index_topk(
        q,
        k_cache,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        block_size_q=block_size_q,
        block_size_k=block_size_k,
        page_size=page_size,
    )


def _warn_flashinfer_index_topk_fallback(err: Exception) -> None:
    global _flashinfer_index_topk_warned
    if _flashinfer_index_topk_warned:
        return
    logger.warning(
        "FlashInfer index top-k is unavailable (%s); using the Triton indexer.", err
    )
    _flashinfer_index_topk_warned = True


@torch.no_grad()
def flash_prefill_with_topk_index(
    q: torch.Tensor,
    k_cache: Union[torch.Tensor, Nvfp4Cache],  # paged
    v_cache: Optional[torch.Tensor],  # paged; ignored when disable_index_value=True
    sink: Optional[torch.Tensor],
    req_to_token: torch.Tensor,
    slot_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_size_q: int,
    block_size_k: int,
    topk: int,
    init_blocks: int = 1,
    local_blocks: int = 2,
    sm_scale: Optional[float] = None,
    score_type: str = "max",
    disable_index_value: bool = False,
    cu_seqblocks_q: Optional[torch.Tensor] = None,
    max_seqblock_q: Optional[int] = None,
    all_seqblock_q: Optional[int] = None,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    page_size: int = 1,
    # IndexTopkPlan of this forward (index_topk_sm107); None keeps the Triton indexer.
    index_topk_plan=None,
):
    assert score_type in (
        "max",
        "lse",
    ), f"score_type must be 'max' or 'lse', got {score_type!r}"
    triton.set_allocator(robust_allocator)
    is_nvfp4 = isinstance(k_cache, Nvfp4Cache)
    if is_nvfp4:
        assert disable_index_value and score_type == "max" and sink is None, (
            "the NVFP4 index-K cache serves only the score-only max indexer "
            "(no index V, no sink)"
        )
        is_fp8 = False
        max_slots, num_kv_heads = 0, k_cache.num_heads
    else:
        # dtype check (v_cache is None under disable_index_value)
        is_fp8 = check_sparse_kv_fp8(
            q,
            k_cache,
            None if disable_index_value else v_cache,
            label="prefill indexer",
        )
        max_slots, num_kv_heads, _ = k_cache.shape
    k_scale = unit_scale(k_scale)
    v_scale = unit_scale(v_scale)
    assert cu_seqlens.dtype == torch.int32
    # shape
    total_q, num_heads, qk_head_dim = q.shape
    if disable_index_value:
        # placeholder for BLOCK_SIZE_VD; V is never loaded
        v_head_dim = qk_head_dim
    else:
        assert v_cache is not None
        assert v_cache.shape[1] == k_cache.shape[1]
        v_head_dim = v_cache.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    batch_size = cu_seqlens.shape[0] - 1
    assert qk_head_dim <= 256 and v_head_dim <= 256, "head_dim must be less than 256"
    if sink is not None:
        assert sink.shape[0] == num_heads and sink.shape[1] == qk_head_dim
    assert init_blocks + local_blocks <= topk, (
        "init_blocks + local_blocks must be less than topk"
    )
    if sm_scale is None:
        sm_scale = qk_head_dim**-0.5
    # q_scale multiplies every Q-side logit (QK dot and sink), so it folds into
    # sm_scale; k_scale must not touch the sink term and stays a kernel arg.
    sm_scale = sm_scale * unit_scale(q_scale)
    if cu_seqblocks_q is None or max_seqblock_q is None or all_seqblock_q is None:
        cu_seqblocks_q, max_seqblock_q, all_seqblock_q, _, _, _ = get_cu_seqblocks(
            cu_seqlens, max_seqlen_q, block_size_q, block_size_k
        )
    max_seqblock_k = triton.cdiv(max_seqlen_k, block_size_k)
    if _use_fused_index_topk(
        q,
        k_cache,
        disable_index_value=disable_index_value,
        score_type=score_type,
        sink=sink,
        q_scale=q_scale,
        k_scale=k_scale,
        topk=topk,
        local_blocks=local_blocks,
        page_size=page_size,
        block_size_q=block_size_q,
        block_size_k=block_size_k,
    ):
        from .index_topk_gfx950 import fused_index_topk

        return None, fused_index_topk(
            q,
            k_cache,
            req_to_token,
            slot_ids,
            cu_seqlens,
            prefix_lens,
            max_seqlen_q,
            max_seqlen_k,
            topk,
            init_blocks,
            local_blocks,
            block_size_k,
        )
    if is_nvfp4:
        raise NotImplementedError(
            "an NVFP4 index K is scored only by the fused gfx950 index top-k"
        )
    if index_topk_plan is not None and _use_flashinfer_index_topk(
        q,
        k_cache,
        disable_index_value=disable_index_value,
        score_type=score_type,
        sink=sink,
        k_scale=k_scale,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        page_size=page_size,
        block_size_q=block_size_q,
        block_size_k=block_size_k,
    ):
        from .index_topk_sm107 import flashinfer_index_topk

        # NotImplementedError: FlashInfer declines the call. RuntimeError: a
        # launch FlashInfer could not submit, or out of memory in the key gather.
        # Either way this call is served by the Triton kernels below.
        try:
            return None, flashinfer_index_topk(q, k_cache, index_topk_plan)
        except (NotImplementedError, RuntimeError) as err:
            _warn_flashinfer_index_topk_fallback(err)
    if disable_index_value:
        o = None
    else:
        o = torch.empty(
            total_q, num_heads, v_head_dim, dtype=sparse_out_dtype(q), device=q.device
        )
    score = torch.full(
        (num_heads, total_q, max_seqblock_k),
        float("-inf"),
        dtype=torch.float32,
        device=q.device,
    )

    # launch kernel
    def grid(META):
        return (triton.cdiv(max_seqlen_q, META["BLOCK_SIZE_Q"]), batch_size * num_heads)

    if (
        is_gfx95_supported()
        and disable_index_value
        and score_type == "max"
        and sink is None
        and q_scale in (None, 1.0)
        and k_scale == 1.0
        and qk_head_dim == 128
        and block_size_k == 128
        and page_size > 0
        and block_size_k % page_size == 0
    ):
        # Source layers do not use idx_o, so run the score-only kernel.
        _index_block_score_only_kernel[grid](
            q,
            k_cache,
            score,
            req_to_token,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            slot_ids,
            max_slots,
            num_heads,
            gqa_group_size,
            qk_head_dim,
            sm_scale,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            score.stride(0),
            score.stride(1),
            score.stride(2),
            req_to_token.stride(0),
            block_size=block_size_k,
            page_size=page_size,
            PER_PAGE_SLOTS=(block_size_k // page_size <= _MAX_PER_PAGE_SLOT_UNROLL),
            IS_FP8=is_fp8,
        )
    else:
        _flash_attn_fwd_with_block_score_kernel[grid](
            q,
            k_cache,
            v_cache,
            sink,
            o,
            score,
            req_to_token,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            slot_ids,
            max_slots,
            num_heads,
            gqa_group_size,
            qk_head_dim,
            v_head_dim,
            block_size_k,
            sm_scale,
            k_scale,
            v_scale,
            False,
            1,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0) if v_cache is not None else 0,
            v_cache.stride(1) if v_cache is not None else 0,
            v_cache.stride(2) if v_cache is not None else 0,
            sink.stride(0) if sink is not None else 0,
            sink.stride(1) if sink is not None else 0,
            o.stride(0) if o is not None else 0,
            o.stride(1) if o is not None else 0,
            o.stride(2) if o is not None else 0,
            score.stride(0),
            score.stride(1),
            score.stride(2),
            req_to_token.stride(0),
            SCORE_TYPE=score_type,
            DISABLE_INDEX_VALUE=disable_index_value,
            IS_FP8=is_fp8,
        )

    # topk extraction kernel
    topk_idx = torch.full(
        (num_heads, all_seqblock_q, topk),
        fill_value=-1,
        device=score.device,
        dtype=torch.int32,
    )
    # launch kernel
    grid = (max_seqblock_q, batch_size, num_heads)
    _topk_index_kernel[grid](
        score,
        topk_idx,
        block_size_q,
        block_size_k,
        cu_seqlens,
        cu_seqblocks_q,
        prefix_lens,
        topk,
        init_blocks,
        local_blocks,
        score.stride(0),
        score.stride(1),
        score.stride(2),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        MASK_INIT=False,
        MASK_LOCAL=False,
    )
    return o, topk_idx
