"""
Grouped-head split-KV attention for speculative *verify* (topk==1).
Following the pattern of ``python/sglang/kernels/ops/attention/verify_splitkv.py``.

Grid is ``(bs, n_head_blocks, split)``; each program handles ``BLOCK_H`` query
heads x ALL ``L_EXT`` draft queries. It supports absorbed MLA and ordinary
MHA/GQA when exactly one TP-local KV head is shared by all local query heads.

Correctness matches ``extend_attention_fwd`` for the topk==1 causal verify case.

score(h,i,t) = q_nope[i,h] · c_KV[t]  +  q_pe[i,h] · k_pe[t]      # 512 dot + 64 dot
out(h,i)     = Σ_t softmax_t · c_KV[t]                            # V = c_KV
"""

from typing import NamedTuple, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.verify_splitkv import _AMD_LAUNCH_KWARGS, _IS_HIP

MAX_N_SPLITS = 64  # Grid split dim upper bound
# FP32 values (splits x padded v_head_dim) one per-row combine program merges at once
COMBINE_ROW_MAX_ELEMENTS = 16384
TARGET_PROGRAMS = 512  # Target total stage-1 programs
# Causal windows longer than this many keys (the DSpark draft's, not Ergo's 511-key
# window layers) run on their own instance: split by the program budget like
# full-context layers, with the probabilities meeting V as two bf16 parts (P_HI_LO).
SHORT_WINDOW_KEYS = 512


class _Launch(NamedTuple):
    """The prefix kernel's launch at a batch size."""

    num_warps: int
    num_stages: int
    waves_per_eu: int
    # one split count a request: the program budget and the split cap
    target_programs: int
    max_splits: int
    # 0, or token-proportional chunks: the batch's keys cut into about this many
    # chunks of one length (each request rounds up to whole chunks), one program per
    # (chunk, head block); for full-context layers only
    chunks: int
    # window layers: 0 (the program budget above), or this split count a request; one
    # split writes each row's output in stage 1 and runs no combine
    window_splits: int = 0
    # the one-split window launch: (BLOCK_H, BLOCK_N, warps, stages, waves per EU), or ()
    # for the prefix launch above
    window_final: Tuple[int, ...] = ()


# HIP launch by batch, per head_dim: ((largest bs or None, _Launch), ...), first
# match. Ergo GQA (head_dim 128), 7 draft rows a request, 50-900k keys on MI355X:
# 4 warps, two pipeline stages at two waves per EU. One or two requests: one split
# count a request, a 1024-program budget of up to 128 splits. Three or more: 512
# token-proportional chunks, so a batch of mixed context lengths reads keys as
# evenly as one of equal lengths; window layers (512 keys) keep 512 programs / 64
# up to 16 requests and take one split a request from 17 on (no combine launch), in
# programs of 2 query heads up to 32 requests and of 4 from 33 on (about one program
# a compute unit), each over the rail in 128-key tiles.
_LAUNCH_BY_BATCH = {
    128: (
        (2, _Launch(4, 2, 2, 1024, 128, 0)),
        (16, _Launch(4, 2, 2, 512, 64, 512)),
        (32, _Launch(4, 2, 2, 512, 64, 512, 1, (2, 128, 4, 2, 1))),
        (None, _Launch(4, 2, 2, 512, 64, 512, 1, (4, 128, 4, 2, 1))),
    )
}
# combine: chunk partials one per-row program merges at once
_CHUNK_TILE = 64

DEFAULT_BLOCK_H = (
    4  # BLOCK_H must be a power of 2 (tl.arange); heads beyond H_Q are masked.
)
DEFAULT_BLOCK_N = 64
DEFAULT_NUM_WARPS = 8
_BLOCK_CONFIG = {
    # head_dim: (BLOCK_H, BLOCK_N, num_warps)
    256: (4, 64, 8),  # Qwen3.5 TP2 / TP4 / TP8
    576: (4, 64, 8),  # K3 MLA (kv_lora_rank 512 + qk_rope 64)
    64: (4, 256, 4),  # K3 GQA (dspark draft attention)
    128: (8, 64, 8),  # Ergo GQA TP4 (8 query heads a KV head)
}


def block_config(head_dim):
    """
    Return (BLOCK_H, BLOCK_N, num_warps) for a head_dim; default for untuned
    dims. BLOCK_H must be a power of 2 (heads beyond H_Q are masked).
    """
    return _BLOCK_CONFIG.get(
        head_dim, (DEFAULT_BLOCK_H, DEFAULT_BLOCK_N, DEFAULT_NUM_WARPS)
    )


@triton.jit
def _active_splits(seqlen, num_splits, BLOCK_N: tl.constexpr):
    """
    The launched split count, capped by ``seqlen // BLOCK_N``.
    Floor partitioning keeps every active split non-empty.
    """
    return tl.maximum(1, tl.minimum(num_splits, seqlen // BLOCK_N))


_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _prefix_keys(
    K_Buffer,
    kv_loc,
    stride_buf_kbs,
    kv_head_off_k,
    offs_dn,
    offs_dp,
    NOPE_DIM: tl.constexpr,
    PE_DIM: tl.constexpr,
    BLOCK_DNOPE: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
):
    """K^T of the keys at kv_loc: [BLOCK_DNOPE, BLOCK_N] and, with PE_DIM, [BLOCK_DPE, BLOCK_N]."""
    base = kv_loc[None, :] * stride_buf_kbs + kv_head_off_k
    if BLOCK_DNOPE == NOPE_DIM:
        k_nope = tl.load(K_Buffer + base + offs_dn[:, None])
    else:
        k_nope = tl.load(
            K_Buffer + base + offs_dn[:, None],
            mask=offs_dn[:, None] < NOPE_DIM,
            other=0.0,
        )
    k_pe = 0
    if PE_DIM > 0:
        if BLOCK_DPE == PE_DIM:
            k_pe = tl.load(K_Buffer + base + (NOPE_DIM + offs_dp)[:, None])
        else:
            k_pe = tl.load(
                K_Buffer + base + (NOPE_DIM + offs_dp)[:, None],
                mask=offs_dp[:, None] < PE_DIM,
                other=0.0,
            )
    return k_nope, k_pe


@triton.jit
def _prefix_values(
    V_Buffer,
    kv_loc,
    stride_buf_vbs,
    kv_head_off_v,
    offs_dv,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    """V of the keys at kv_loc: [BLOCK_N, BLOCK_DV]."""
    # MLA exposes its latent V through V_Buffer; ordinary shared-KV attention has an
    # independent V cache. Both use this same load.
    v_ptr = V_Buffer + kv_loc[:, None] * stride_buf_vbs + kv_head_off_v
    if BLOCK_DV == V_HEAD_DIM:
        return tl.load(v_ptr + offs_dv[None, :])
    return tl.load(
        v_ptr + offs_dv[None, :],
        mask=offs_dv[None, :] < V_HEAD_DIM,
        other=0.0,
    )


@triton.jit
def _split_query(q, dtype: tl.constexpr):
    """q in dtype as two parts, q ~= hi + lo / 16: hi is q rounded to dtype, lo is 16
    times what that rounding dropped, so a narrow dtype keeps about twice its bits."""
    hi = q.to(dtype)
    lo = ((q.to(tl.float32) - hi.to(tl.float32)) * 16.0).to(dtype)
    return hi, lo


@triton.jit
def _query_part(q, dtype: tl.constexpr, Q_LO: tl.constexpr, Q_BF16: tl.constexpr):
    """A query part for the dots with keys of dtype: (main, low part or 0)."""
    lo = 0
    if Q_BF16:
        main = q.to(tl.bfloat16)
    elif Q_LO:
        main, lo = _split_query(q, dtype)
    else:
        main = q.to(dtype)
    return main, lo


@triton.jit
def _prefix_scores(
    q_nope,
    q_pe,
    q_nope_lo,
    q_pe_lo,
    k_nope,
    k_pe,
    qk_scale,
    PE_DIM: tl.constexpr,
    Q_LO: tl.constexpr,
):
    """Scaled scores [R, BLOCK_N] of the rows against one tile of keys, the keys in the
    query's dtype. Q_LO: the query is q + q_lo / 16 (_split_query); the low part's dots
    accumulate first, then the main part's on top of them."""
    if Q_LO:
        qk = tl.dot(q_nope_lo, k_nope)
        if PE_DIM > 0:
            qk = tl.dot(q_pe_lo, k_pe, qk)
        qk = tl.dot(q_nope, k_nope, qk * 0.0625)
    else:
        qk = tl.dot(q_nope, k_nope.to(q_nope.dtype))
    if PE_DIM > 0:
        qk += tl.dot(q_pe, k_pe.to(q_pe.dtype))
    # The scaled score is rounded on its own (fma with a zero addend), so the
    # compiler cannot fuse the scale into the softmax's subtraction and the
    # scores round the same with or without an end mask in between.
    return tl.fma(qk, qk_scale, 0.0)


@triton.jit
def _prefix_fold(
    acc,
    e_max,
    e_sum,
    qk,
    v,
    offs_n,
    split_end,
    window_start,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    PARTIAL: tl.constexpr,
    P_SCALED: tl.constexpr = False,
    P_HI_LO: tl.constexpr = False,
):
    """Fold one tile of base-2 scores and values into the online softmax. In a PARTIAL tile,
    keys at or past split_end add nothing; for windows, keys before a row's window
    add nothing. On window layers probabilities and values meet in bf16, otherwise in
    the cache dtype. P_SCALED (an 8-bit cache dtype): the probabilities are 2^8 times
    their value (at most 256), so small ones stay in range when rounded to the cache
    dtype for the dot; acc and e_sum both carry the 2^8. P_HI_LO (window layers): the
    probabilities enter as a bf16 part and its bf16 remainder, two dots with V."""
    if PARTIAL:
        qk = tl.where(offs_n[None, :] < split_end, qk, float("-inf"))
    if SLIDING_WINDOW_SIZE > 0:
        qk = tl.where(offs_n[None, :] >= window_start[:, None], qk, float("-inf"))
    n_e_max = tl.maximum(tl.max(qk, 1), e_max)
    if SLIDING_WINDOW_SIZE > 0:
        # a row whose keys so far are all outside the window stays at -inf
        n_e_max_safe = tl.where(n_e_max == float("-inf"), 0.0, n_e_max)
    else:
        n_e_max_safe = n_e_max
    re_scale = tl.exp2(e_max - n_e_max_safe)
    if P_SCALED:
        p = tl.exp2(qk - (n_e_max_safe - 8.0)[:, None])
    else:
        p = tl.exp2(qk - n_e_max_safe[:, None])
    acc *= re_scale[:, None]
    if SLIDING_WINDOW_SIZE > 0 and P_HI_LO:
        p_hi = p.to(tl.bfloat16)
        v_bf16 = v.to(tl.bfloat16)
        acc += tl.dot(p_hi, v_bf16)
        acc += tl.dot((p - p_hi.to(tl.float32)).to(tl.bfloat16), v_bf16)
    elif SLIDING_WINDOW_SIZE > 0:
        acc += tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
    else:
        acc += tl.dot(p.to(v.dtype), v)
    e_sum = e_sum * re_scale + tl.sum(p, 1)
    return acc, n_e_max, e_sum


@triton.jit
def _verify_mla_prefix_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    k_scale,
    v_scale,
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, H_Q, num_splits, L_EXT, Dv] fp32
    Att_Lse,  # [BS, H_Q, num_splits, L_EXT]     fp32
    num_splits,  # launched split count
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_vbs,
    stride_buf_kh,
    stride_buf_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    H_Q: tl.constexpr,
    L_EXT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    PE_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DNOPE: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    Chunk_Start=None,  # CHUNKED: [bs + 1] int32, a request's first chunk (exclusive scan)
    Chunk_Len=None,  # CHUNKED: [1] int32, keys a chunk
    bs=0,
    CHUNKED: tl.constexpr = False,
    BS_P2: tl.constexpr = 1,
    # FINAL (one split a request): the draft keys join the softmax here and the
    # row's output is written to O_Out instead of a partial
    K_Extend=None,
    V_Extend=None,
    O_Out=None,
    stride_kebs=0,
    stride_vebs=0,
    stride_keh=0,
    stride_veh=0,
    stride_oobs=0,
    stride_ooh=0,
    FINAL: tl.constexpr = False,
    # the cache dtype is narrow (8-bit): on full-context layers the query enters the dots
    # as two parts in it (Q_LO), on window layers in bf16 against keys upcast to bf16
    # (Q_BF16)
    Q_LO: tl.constexpr = False,
    Q_BF16: tl.constexpr = False,
    # full-context layers with an 8-bit V cache: the probabilities meet V in it, scaled
    # by 2^8 (not with FINAL, whose draft keys fold unscaled probabilities)
    P_SCALED: tl.constexpr = False,
    # long causal windows: the probabilities meet V as two bf16 parts
    P_HI_LO: tl.constexpr = False,
):
    tl.static_assert(not (FINAL and P_SCALED))
    head_block = tl.program_id(1)
    if CHUNKED:
        # One program per (chunk, head block): chunks of Chunk_Len keys over all
        # requests, so every program reads about the same number of keys.
        chunk = tl.program_id(0)
        offs_b = tl.arange(0, BS_P2)
        ends = tl.load(Chunk_Start + 1 + offs_b, mask=offs_b < bs, other=2147483647)
        cur_batch = tl.sum((ends <= chunk).to(tl.int32), 0)
        valid_chunk = cur_batch < bs
        cur_batch = tl.minimum(cur_batch, bs - 1)
        split_kv_id = chunk - tl.load(Chunk_Start + cur_batch)
        # partials are indexed by the chunk alone
        part_b = 0
        part_s = chunk
    else:
        cur_batch = tl.program_id(0)
        split_kv_id = tl.program_id(2)
        part_b = cur_batch
        part_s = split_kv_id

    # row tile size for each workgroup
    R: tl.constexpr = BLOCK_H * L_EXT

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    if CHUNKED:
        run = valid_chunk
    else:
        active = _active_splits(cur_batch_seq_len, num_splits, BLOCK_N)
        run = split_kv_id < active

    # skip idle workgroups
    if run:
        head_start = head_block * BLOCK_H
        offs_h = head_start + tl.arange(0, BLOCK_H)
        # The caller guarantees KV_GROUP_NUM % BLOCK_H == 0, so every query head
        # in this block maps to the same KV head and the K/V tiles stay 2D loads.
        # MLA has a single latent head; keeping the offset out of that path
        # entirely preserves the original address arithmetic in the inner loop.
        if HAS_KV_HEADS:
            kv_head_off_k = (head_start // KV_GROUP_NUM) * stride_buf_kh
            kv_head_off_v = (head_start // KV_GROUP_NUM) * stride_buf_vh
        else:
            kv_head_off_k = 0
            kv_head_off_v = 0
        offs_l = tl.arange(0, L_EXT)
        offs_dn = tl.arange(0, BLOCK_DNOPE)
        offs_dp = tl.arange(0, BLOCK_DPE)
        offs_dv = tl.arange(0, BLOCK_DV)

        cur_q_start = tl.load(qo_indptr + cur_batch)
        l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
        row_mask = tl.reshape((offs_h[:, None] < H_Q) & (offs_l[None, :] < l_ext), (R,))

        if CHUNKED:
            chunk_len = tl.load(Chunk_Len)
            split_start = chunk_len * split_kv_id
            split_end = tl.minimum(split_start + chunk_len, cur_batch_seq_len)
        else:
            # the last kv split completes the remaining
            kv_len_per_split = cur_batch_seq_len // active
            split_start = kv_len_per_split * split_kv_id
            split_end = tl.where(
                split_kv_id == active - 1,
                cur_batch_seq_len,
                split_start + kv_len_per_split,
            )

        # For absorbed MLA, NOPE_DIM is the latent width and PE_DIM is the
        # appended RoPE width. For ordinary shared-KV attention (Qwen3.5),
        # NOPE_DIM is the complete already-rotated Q/K head and PE_DIM is zero.
        q_row = tl.reshape(
            (cur_q_start + offs_l)[None, :] * stride_qbs + offs_h[:, None] * stride_qh,
            (R,),
        )
        q_nope = tl.load(
            Q + q_row[:, None] + offs_dn[None, :],
            mask=row_mask[:, None] & (offs_dn[None, :] < NOPE_DIM),
            other=0.0,
        )
        q_nope, q_nope_lo = _query_part(q_nope, K_Buffer.dtype.element_ty, Q_LO, Q_BF16)
        q_pe_lo = 0
        if PE_DIM > 0:
            q_pe = tl.load(
                Q + q_row[:, None] + (NOPE_DIM + offs_dp)[None, :],
                mask=row_mask[:, None] & (offs_dp[None, :] < PE_DIM),
                other=0.0,
            )
            q_pe, q_pe_lo = _query_part(q_pe, K_Buffer.dtype.element_ty, Q_LO, Q_BF16)

        if SLIDING_WINDOW_SIZE > 0:
            # extend_attention_fwd's rule on the pre-windowed prefix list: draft query
            # l sees prefix key n iff seq_len + l <= n + SLIDING_WINDOW_SIZE
            row_l = tl.reshape(offs_h[:, None] * 0 + offs_l[None, :], (R,))
            window_start = cur_batch_seq_len + row_l - SLIDING_WINDOW_SIZE

        e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, BLOCK_DV], dtype=tl.float32)

        # scores in base 2: log2(e) folded into the scale, so the softmax uses exp2
        qk_scale = sm_scale * k_scale * _LOG2E
        if SLIDING_WINDOW_SIZE <= 0:
            window_start = 0
        if PE_DIM == 0:
            q_pe = 0
        # Whole tiles run without per-key end checks. Only a split's last, partial
        # tile reads past its end: those keys read the split's last key unmasked and
        # their scores are set to -inf, so they add exact zeros. Masked loads are slow
        # once a layer's K/V buffer spans more than 2 GiB.
        kv_idx = kv_indices + cur_batch_kv_start_idx
        last_key = split_end - 1
        whole_end = split_end - (split_end - split_start) % BLOCK_N
        offs_t = tl.arange(0, BLOCK_N)
        if CHUNKED:
            # Two tiles in flight: each iteration loads the next tile's keys and
            # values, and the key locations of the tile after it, before computing
            # its own tile. Look-ahead loads past the split's end read its last key.
            kv_loc = tl.load(kv_idx + tl.minimum(split_start + offs_t, last_key))
            k_nope, k_pe = _prefix_keys(
                K_Buffer,
                kv_loc,
                stride_buf_kbs,
                kv_head_off_k,
                offs_dn,
                offs_dp,
                NOPE_DIM,
                PE_DIM,
                BLOCK_DNOPE,
                BLOCK_DPE,
            )
            v = _prefix_values(
                V_Buffer,
                kv_loc,
                stride_buf_vbs,
                kv_head_off_v,
                offs_dv,
                V_HEAD_DIM,
                BLOCK_DV,
            )
            next_loc = tl.load(
                kv_idx + tl.minimum(split_start + BLOCK_N + offs_t, last_key)
            )
            for start_n in tl.range(split_start, whole_end, BLOCK_N):
                offs_n = start_n + offs_t
                kv_loc = next_loc
                next_loc = tl.load(kv_idx + tl.minimum(offs_n + 2 * BLOCK_N, last_key))
                next_k_nope, next_k_pe = _prefix_keys(
                    K_Buffer,
                    kv_loc,
                    stride_buf_kbs,
                    kv_head_off_k,
                    offs_dn,
                    offs_dp,
                    NOPE_DIM,
                    PE_DIM,
                    BLOCK_DNOPE,
                    BLOCK_DPE,
                )
                next_v = _prefix_values(
                    V_Buffer,
                    kv_loc,
                    stride_buf_vbs,
                    kv_head_off_v,
                    offs_dv,
                    V_HEAD_DIM,
                    BLOCK_DV,
                )
                qk = _prefix_scores(
                    q_nope,
                    q_pe,
                    q_nope_lo,
                    q_pe_lo,
                    k_nope,
                    k_pe,
                    qk_scale,
                    PE_DIM,
                    Q_LO,
                )
                acc, e_max, e_sum = _prefix_fold(
                    acc,
                    e_max,
                    e_sum,
                    qk,
                    v,
                    offs_n,
                    split_end,
                    window_start,
                    SLIDING_WINDOW_SIZE,
                    False,
                    P_SCALED=P_SCALED,
                    P_HI_LO=P_HI_LO,
                )
                k_nope, k_pe, v = next_k_nope, next_k_pe, next_v
            if whole_end < split_end:
                # the partial tile's keys and values came with the last iteration
                qk = _prefix_scores(
                    q_nope,
                    q_pe,
                    q_nope_lo,
                    q_pe_lo,
                    k_nope,
                    k_pe,
                    qk_scale,
                    PE_DIM,
                    Q_LO,
                )
                acc, e_max, e_sum = _prefix_fold(
                    acc,
                    e_max,
                    e_sum,
                    qk,
                    v,
                    whole_end + offs_t,
                    split_end,
                    window_start,
                    SLIDING_WINDOW_SIZE,
                    True,
                    P_SCALED=P_SCALED,
                    P_HI_LO=P_HI_LO,
                )
        else:
            for start_n in tl.range(split_start, whole_end, BLOCK_N):
                offs_n = start_n + offs_t
                kv_loc = tl.load(kv_idx + offs_n)
                k_nope, k_pe = _prefix_keys(
                    K_Buffer,
                    kv_loc,
                    stride_buf_kbs,
                    kv_head_off_k,
                    offs_dn,
                    offs_dp,
                    NOPE_DIM,
                    PE_DIM,
                    BLOCK_DNOPE,
                    BLOCK_DPE,
                )
                qk = _prefix_scores(
                    q_nope,
                    q_pe,
                    q_nope_lo,
                    q_pe_lo,
                    k_nope,
                    k_pe,
                    qk_scale,
                    PE_DIM,
                    Q_LO,
                )
                v = _prefix_values(
                    V_Buffer,
                    kv_loc,
                    stride_buf_vbs,
                    kv_head_off_v,
                    offs_dv,
                    V_HEAD_DIM,
                    BLOCK_DV,
                )
                acc, e_max, e_sum = _prefix_fold(
                    acc,
                    e_max,
                    e_sum,
                    qk,
                    v,
                    offs_n,
                    split_end,
                    window_start,
                    SLIDING_WINDOW_SIZE,
                    False,
                    P_SCALED,
                    P_HI_LO,
                )
            if whole_end < split_end:
                offs_n = whole_end + offs_t
                kv_loc = tl.load(kv_idx + tl.minimum(offs_n, last_key))
                k_nope, k_pe = _prefix_keys(
                    K_Buffer,
                    kv_loc,
                    stride_buf_kbs,
                    kv_head_off_k,
                    offs_dn,
                    offs_dp,
                    NOPE_DIM,
                    PE_DIM,
                    BLOCK_DNOPE,
                    BLOCK_DPE,
                )
                qk = _prefix_scores(
                    q_nope,
                    q_pe,
                    q_nope_lo,
                    q_pe_lo,
                    k_nope,
                    k_pe,
                    qk_scale,
                    PE_DIM,
                    Q_LO,
                )
                v = _prefix_values(
                    V_Buffer,
                    kv_loc,
                    stride_buf_vbs,
                    kv_head_off_v,
                    offs_dv,
                    V_HEAD_DIM,
                    BLOCK_DV,
                )
                acc, e_max, e_sum = _prefix_fold(
                    acc,
                    e_max,
                    e_sum,
                    qk,
                    v,
                    offs_n,
                    split_end,
                    window_start,
                    SLIDING_WINDOW_SIZE,
                    True,
                    P_SCALED,
                    P_HI_LO,
                )

        # fp8 dequant of prefix V: scale the accumulated (pre-normalised) output.
        acc *= v_scale
        if FINAL:
            # the draft keys: row l sees draft keys 0..l, scores in fp32 as the combine,
            # in base 2 as the prefix
            offs_e = tl.arange(0, 16)
            e_mask = offs_e < l_ext
            kv_head = head_start // KV_GROUP_NUM
            ke = tl.load(
                K_Extend
                + (cur_q_start + offs_e)[None, :] * stride_kebs
                + kv_head * stride_keh
                + offs_dn[:, None],
                mask=e_mask[None, :] & (offs_dn[:, None] < NOPE_DIM),
                other=0.0,
            ).to(tl.float32)
            ve = tl.load(
                V_Extend
                + (cur_q_start + offs_e)[:, None] * stride_vebs
                + kv_head * stride_veh
                + offs_dv[None, :],
                mask=e_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                other=0.0,
            ).to(tl.float32)
            q_full = tl.load(
                Q + q_row[:, None] + offs_dn[None, :],
                mask=row_mask[:, None] & (offs_dn[None, :] < NOPE_DIM),
                other=0.0,
            ).to(tl.float32)
            qk = tl.dot(q_full, ke, input_precision="ieee") * (sm_scale * _LOG2E)
            row_l = tl.reshape(offs_h[:, None] * 0 + offs_l[None, :], (R,))
            visible = e_mask[None, :] & (offs_e[None, :] <= row_l[:, None])
            qk = tl.where(visible, qk, float("-inf"))
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            acc = acc * re_scale[:, None] + tl.dot(p, ve, input_precision="ieee")
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            o_out_row = tl.reshape(
                (cur_q_start + offs_l)[None, :] * stride_oobs
                + offs_h[:, None] * stride_ooh,
                (R,),
            )
            tl.store(
                O_Out + o_out_row[:, None] + offs_dv[None, :],
                (acc / e_sum[:, None]).to(O_Out.dtype.element_ty),
                mask=row_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
            )
        else:
            o_row = tl.reshape(
                part_b * stride_ob
                + offs_h[:, None] * stride_oh
                + part_s * stride_os
                + offs_l[None, :] * stride_ol,
                (R,),
            )
            if SLIDING_WINDOW_SIZE > 0:
                # a split with no key inside the window contributes nothing (lse -inf)
                out = tl.where(e_sum[:, None] > 0, acc / e_sum[:, None], 0.0)
            else:
                out = acc / e_sum[:, None]
            tl.store(
                Att_Out + o_row[:, None] + offs_dv[None, :],
                out.to(Att_Out.dtype.element_ty),
                mask=row_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
            )
            lse_row = tl.reshape(
                part_b * stride_lb
                + offs_h[:, None] * stride_lh
                + part_s * stride_ls
                + offs_l[None, :],
                (R,),
            )
            # the lse in natural log, as the combine expects (without P_SCALED's 2^8)
            if P_SCALED:
                lse = (e_max - 8.0) * _LN2 + tl.log(e_sum)
            else:
                lse = e_max * _LN2 + tl.log(e_sum)
            tl.store(Att_Lse + lse_row, lse, mask=row_mask)


@triton.jit
def _verify_chunk_plan(
    kv_indptr,
    bs,
    chunks,
    Chunk_Start,
    Chunk_Len,
    BLOCK_N: tl.constexpr,
    BS_P2: tl.constexpr,
):
    """Cut the batch's keys into about `chunks` chunks of one length (a multiple of
    BLOCK_N): Chunk_Len[0] = that length, Chunk_Start[b] = request b's first chunk
    (an exclusive scan, Chunk_Start[bs] = the chunk count)."""
    offs = tl.arange(0, BS_P2)
    in_batch = offs < bs
    lens = tl.load(kv_indptr + offs + 1, mask=in_batch, other=0) - tl.load(
        kv_indptr + offs, mask=in_batch, other=0
    )
    per_chunk = tl.cdiv(tl.sum(lens, 0), chunks)
    chunk_len = tl.maximum(tl.cdiv(per_chunk, BLOCK_N), 1) * BLOCK_N
    counts = tl.where(in_batch, tl.maximum(tl.cdiv(lens, chunk_len), 1), 0)
    tl.store(Chunk_Start + 1 + offs, tl.cumsum(counts, 0), mask=in_batch)
    first = tl.arange(0, 1)
    tl.store(Chunk_Start + first, tl.zeros([1], dtype=tl.int32))
    tl.store(Chunk_Len + first, tl.zeros([1], dtype=tl.int32) + chunk_len)


@triton.jit
def _verify_mla_combine_stage2(
    Att_Out,
    Att_Lse,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    sm_scale,
    qo_indptr,
    kv_indptr,
    num_splits,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_vebs,
    stride_keh,
    stride_veh,
    stride_oobs,
    stride_ooh,
    L_EXT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    if HAS_KV_HEADS:
        kv_head_off_ke = (cur_head // KV_GROUP_NUM) * stride_keh
        kv_head_off_ve = (cur_head // KV_GROUP_NUM) * stride_veh
    else:
        kv_head_off_ke = 0
        kv_head_off_ve = 0

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_l = tl.arange(0, L_EXT)

    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    mask_l = offs_l < l_ext

    # ---- (a) combine prefix splits (online logsumexp over active splits) ---
    seqlen = tl.load(kv_indptr + cur_batch + 1) - tl.load(kv_indptr + cur_batch)
    active = _active_splits(seqlen, num_splits, BLOCK_N)

    m = tl.zeros([L_EXT], dtype=tl.float32) - float("inf")
    l_acc = tl.zeros([L_EXT], dtype=tl.float32)
    acc = tl.zeros([L_EXT, BLOCK_DV], dtype=tl.float32)
    for s in range(active):
        lse_s = tl.load(
            Att_Lse
            + cur_batch * stride_lb
            + cur_head * stride_lh
            + s * stride_ls
            + offs_l,
            mask=mask_l,
            other=float("-inf"),
        )
        o_s = tl.load(
            Att_Out
            + cur_batch * stride_ob
            + cur_head * stride_oh
            + s * stride_os
            + offs_l[:, None] * stride_ol
            + offs_dv[None, :],
            mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        new_m = tl.maximum(m, lse_s)
        alpha = tl.exp(m - new_m)
        beta = tl.exp(lse_s - new_m)
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        l_acc = l_acc * alpha + beta
        m = new_m
    o_prefix = acc / l_acc[:, None]
    lse_prefix = m + tl.log(l_acc)

    # ---- (b) draft-draft causal attention (L_EXT x L_EXT) -----------------
    # load draft queries [L_EXT, D], draft K/V [L_EXT, D]/[L_EXT, Dv]
    offs_q = (
        (cur_q_start + offs_l)[:, None] * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(
        Q + offs_q, mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0
    ).to(tl.float32)
    offs_ke = (
        (cur_q_start + offs_l)[:, None] * stride_kebs + kv_head_off_ke + offs_d[None, :]
    )
    ke = tl.load(
        K_Extend + offs_ke,
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    offs_ve = (
        (cur_q_start + offs_l)[:, None] * stride_vebs
        + kv_head_off_ve
        + offs_dv[None, :]
    )
    ve = tl.load(
        V_Extend + offs_ve,
        mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    # scores[i,j] = q_i . k_j  (i query, j key)  -> [L_EXT, L_EXT]
    qk = tl.sum(q[:, None, :] * ke[None, :, :], 2) * sm_scale
    # causal: query i sees key j iff j <= i
    # non-causal: query i sees all keys
    both_valid = mask_l[None, :] & mask_l[:, None]
    if IS_CAUSAL:
        vis = (offs_l[None, :] <= offs_l[:, None]) & both_valid
    else:
        vis = both_valid
    qk = tl.where(vis, qk, float("-inf"))
    m_d = tl.max(qk, 1)
    pd = tl.exp(qk - m_d[:, None])
    denom_d = tl.sum(pd, 1)
    o_draft = tl.sum(pd[:, :, None] * ve[None, :, :], 1) / denom_d[:, None]
    lse_draft = m_d + tl.log(denom_d)

    # ---- (c) final LSE merge (prefix vs draft) ----------------------------
    mm = tl.maximum(lse_prefix, lse_draft)
    wp = tl.exp(lse_prefix - mm)
    wd = tl.exp(lse_draft - mm)
    o = (o_prefix * wp[:, None] + o_draft * wd[:, None]) / (wp + wd)[:, None]

    offs_oo = (
        (cur_q_start + offs_l)[:, None] * stride_oobs
        + cur_head * stride_ooh
        + offs_dv[None, :]
    )
    tl.store(
        O_Out + offs_oo,
        o.to(O_Out.dtype.element_ty),
        mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
    )


@triton.jit
def _verify_mla_combine_rows(
    Att_Out,
    Att_Lse,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    sm_scale,
    qo_indptr,
    kv_indptr,
    num_splits,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_vebs,
    stride_keh,
    stride_veh,
    stride_oobs,
    stride_ooh,
    L_EXT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SPLITS_P2: tl.constexpr,
    Chunk_Start=None,
    CHUNKED: tl.constexpr = False,
):
    """_verify_mla_combine_stage2 for one draft row per program, merging its prefix
    splits SPLITS_P2 at a time (all at once unless CHUNKED) instead of one after
    another. CHUNKED: the request's splits are its chunks [Chunk_Start[b],
    Chunk_Start[b + 1]) of partials indexed by chunk."""
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    row = tl.program_id(2)
    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    if row >= l_ext:
        return
    if HAS_KV_HEADS:
        kv_head_off_ke = (cur_head // KV_GROUP_NUM) * stride_keh
        kv_head_off_ve = (cur_head // KV_GROUP_NUM) * stride_veh
    else:
        kv_head_off_ke = 0
        kv_head_off_ve = 0
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_l = tl.arange(0, L_EXT)
    mask_l = offs_l < l_ext
    mask_dv = offs_dv < V_HEAD_DIM

    # ---- (a) the prefix splits of this row ---------------------------------
    if CHUNKED:
        lo = tl.load(Chunk_Start + cur_batch)
        hi = tl.load(Chunk_Start + cur_batch + 1)
        part_b = 0
    else:
        seqlen = tl.load(kv_indptr + cur_batch + 1) - tl.load(kv_indptr + cur_batch)
        lo = 0
        hi = _active_splits(seqlen, num_splits, BLOCK_N)
        part_b = cur_batch
    # fp32 scalars, so the loop carries one type
    m = tl.max(tl.full([SPLITS_P2], float("-inf"), tl.float32), 0)
    l_acc = tl.sum(tl.zeros([SPLITS_P2], dtype=tl.float32), 0)
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
    for tile in range(lo, hi, SPLITS_P2):
        splits = tile + tl.arange(0, SPLITS_P2)
        valid = splits < hi
        lse_s = tl.load(
            Att_Lse
            + part_b * stride_lb
            + cur_head * stride_lh
            + splits * stride_ls
            + row,
            mask=valid,
            other=float("-inf"),
        )
        o_s = tl.load(
            Att_Out
            + part_b * stride_ob
            + cur_head * stride_oh
            + splits[:, None] * stride_os
            + row * stride_ol
            + offs_dv[None, :],
            mask=valid[:, None] & mask_dv[None, :],
            other=0.0,
        ).to(tl.float32)
        new_m = tl.maximum(m, tl.max(lse_s, 0))
        w = tl.exp(lse_s - new_m)
        alpha = tl.exp(m - new_m)
        acc = acc * alpha + tl.sum(w[:, None] * o_s, 0)
        l_acc = l_acc * alpha + tl.sum(w, 0)
        m = new_m
    o_prefix = acc / l_acc
    lse_prefix = m + tl.log(l_acc)

    # ---- (b) this row against the draft keys -------------------------------
    q = tl.load(
        Q + (cur_q_start + row) * stride_qbs + cur_head * stride_qh + offs_d,
        mask=offs_d < HEAD_DIM,
        other=0.0,
    ).to(tl.float32)
    ke = tl.load(
        K_Extend
        + (cur_q_start + offs_l)[:, None] * stride_kebs
        + kv_head_off_ke
        + offs_d[None, :],
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    ve = tl.load(
        V_Extend
        + (cur_q_start + offs_l)[:, None] * stride_vebs
        + kv_head_off_ve
        + offs_dv[None, :],
        mask=mask_l[:, None] & mask_dv[None, :],
        other=0.0,
    ).to(tl.float32)
    qk = tl.sum(q[None, :] * ke, 1) * sm_scale
    if IS_CAUSAL:
        vis = mask_l & (offs_l <= row)
    else:
        vis = mask_l
    qk = tl.where(vis, qk, float("-inf"))
    m_d = tl.max(qk, 0)
    pd = tl.exp(qk - m_d)
    denom_d = tl.sum(pd, 0)
    o_draft = tl.sum(pd[:, None] * ve, 0) / denom_d
    lse_draft = m_d + tl.log(denom_d)

    # ---- (c) prefix vs draft ------------------------------------------------
    mm = tl.maximum(lse_prefix, lse_draft)
    wp = tl.exp(lse_prefix - mm)
    wd = tl.exp(lse_draft - mm)
    o = (o_prefix * wp + o_draft * wd) / (wp + wd)
    tl.store(
        O_Out + (cur_q_start + row) * stride_oobs + cur_head * stride_ooh + offs_dv,
        o.to(O_Out.dtype.element_ty),
        mask=mask_dv,
    )


class VerifyMLA:
    block_config = staticmethod(block_config)
    prefix_num_stages = 1

    def __init__(
        self,
        max_bs,
        h_q,
        head_dim,
        v_head_dim,
        l_ext,
        device="cuda",
        block_h=DEFAULT_BLOCK_H,
        block_n=DEFAULT_BLOCK_N,
        num_warps=DEFAULT_NUM_WARPS,
        kv_group_num=None,
        long_window=False,
    ):
        self.h_q = h_q
        # every call is a causal window longer than SHORT_WINDOW_KEYS: split by the
        # program budget, probabilities as two bf16 parts
        self.long_window = long_window
        # MLA is the h_kv == 1 case (kv_group_num == h_q); a GQA draft passes a
        # smaller group. block_h must divide it so a head block maps to one KV
        # head -- can_handle enforces that before this is constructed.
        self.kv_group_num = h_q if kv_group_num is None else kv_group_num
        # h_kv == 1 (MLA / MQA) needs no KV-head offset at all; making that a
        # constexpr keeps the inner-loop addressing identical to the original.
        self.has_kv_heads = self.kv_group_num < h_q
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.nope_dim = v_head_dim
        self.pe_dim = head_dim - v_head_dim
        self.l_ext = l_ext
        # tl.dot requires BLOCK_H * L_EXT to cover at least 16 rows.
        min_l_pad = triton.next_power_of_2(triton.cdiv(16, block_h))
        self.l_pad = max(min_l_pad, triton.next_power_of_2(l_ext))
        self.device = device
        self.block_h = block_h
        self.block_n = block_n
        self.num_warps = num_warps
        self.n_head_blocks = triton.cdiv(h_q, block_h)
        # One combine program per draft row merges all its splits at once when a
        # row's partials fit; otherwise one program per head walks the splits.
        # the tuned (chunked) launch serves this class's own combine only
        tuned = _IS_HIP and type(self) is VerifyMLA
        self.launches = _LAUNCH_BY_BATCH.get(head_dim) if tuned else None
        self.chunked = False  # the current launch's mode, set per call
        self.combine_by_row = (
            triton.next_power_of_2(MAX_N_SPLITS) * triton.next_power_of_2(v_head_dim)
            <= COMBINE_ROW_MAX_ELEMENTS
        )
        self._alloc(max_bs)

    def _alloc(self, max_bs):
        self.max_bs = max_bs
        # (request, split) pairs a launch can need: bs x _num_splits(bs), or a chunked
        # launch's chunks, peak well below max_bs x MAX_N_SPLITS, so the partials are
        # flat and viewed per call. FP32 preserves cancellation residuals until the
        # final prefix/draft merge.
        pairs = max(self._pairs(bs) for bs in range(1, max_bs + 1))
        # a chunked launch's plan: each request's first chunk, and keys a chunk
        self.chunk_start = torch.zeros(
            max_bs + 1, dtype=torch.int32, device=self.device
        )
        self.chunk_len = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.att_out_flat = torch.empty(
            pairs * self.h_q * self.l_pad * self.v_head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.att_lse_flat = torch.empty(
            pairs * self.h_q * self.l_pad, dtype=torch.float32, device=self.device
        )

    def _bind_partials(self, bs, num_splits):
        """Point att_out [bs, H_Q, num_splits, L_PAD, Dv] and att_lse
        [bs, H_Q, num_splits, L_PAD] at the flat partials for one launch."""
        n = bs * self.h_q * num_splits * self.l_pad
        self.att_out = self.att_out_flat[: n * self.v_head_dim].view(
            bs, self.h_q, num_splits, self.l_pad, self.v_head_dim
        )
        self.att_lse = self.att_lse_flat[:n].view(bs, self.h_q, num_splits, self.l_pad)

    def grow_buffers(self, max_bs):
        if max_bs > self.max_bs:
            self._alloc(max_bs)

    def _launch(self, bs):
        """This head_dim's tuned launch at bs, or None for the default one."""
        if self.launches is None:
            return None
        return next(
            launch for max_bs, launch in self.launches if max_bs is None or bs <= max_bs
        )

    def _chunked(self, bs, windowed):
        """Whether a launch at bs cuts the keys into token-proportional chunks."""
        launch = self._launch(bs)
        return launch is not None and launch.chunks > 0 and not windowed

    def _num_splits(self, bs, chunked=False, windowed=False):
        """Splits a request at bs, or the most chunks of the batch when chunked."""
        launch = self._launch(bs)
        if chunked:
            return launch.chunks + bs
        if (
            windowed
            and not self.long_window
            and launch is not None
            and launch.window_splits
        ):
            return launch.window_splits
        target = TARGET_PROGRAMS if launch is None else launch.target_programs
        cap = MAX_N_SPLITS if launch is None else launch.max_splits
        return max(1, min(cap, target // max(1, bs * self.n_head_blocks)))

    def _pairs(self, bs):
        """Partials a launch at bs can write: requests x splits, or chunks."""
        pairs = bs * self._num_splits(bs)
        if self._chunked(bs, windowed=False):
            pairs = max(pairs, self._num_splits(bs, chunked=True))
        return pairs

    def _prefix_launch(self, bs):
        """The prefix kernel's warps, pipeline stages and (HIP) launch hints at bs."""
        launch = self._launch(bs)
        if launch is None:
            return dict(
                num_warps=self.num_warps,
                num_stages=self.prefix_num_stages,
                **_AMD_LAUNCH_KWARGS,
            )
        return dict(
            num_warps=launch.num_warps,
            num_stages=launch.num_stages,
            **{**_AMD_LAUNCH_KWARGS, "waves_per_eu": launch.waves_per_eu},
        )

    def _run_prefix_kernel(
        self,
        bs,
        num_splits,
        q_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        k_scale,
        v_scale,
        sliding_window_size=-1,
        final=None,
    ):
        """final: (k_extend, v_extend, o_out) when one split writes the output."""
        if final is not None:
            k_extend, v_extend, o_out = final
            final = dict(
                K_Extend=k_extend,
                V_Extend=v_extend,
                O_Out=o_out,
                stride_kebs=k_extend.stride(0),
                stride_vebs=v_extend.stride(0),
                stride_keh=k_extend.stride(1),
                stride_veh=v_extend.stride(1),
                stride_oobs=o_out.stride(0),
                stride_ooh=o_out.stride(1),
                FINAL=True,
            )
        if self.chunked:
            grid = (num_splits, self.n_head_blocks, 1)
            plan = dict(
                Chunk_Start=self.chunk_start,
                Chunk_Len=self.chunk_len,
                bs=bs,
                CHUNKED=True,
                BS_P2=triton.next_power_of_2(bs),
            )
        else:
            grid = (bs, self.n_head_blocks, num_splits)
            plan = {}
        block_h, block_n = self.block_h, self.block_n
        launch = self._prefix_launch(bs)
        window_final = self._launch(bs).window_final if final is not None else ()
        if window_final:
            block_h, block_n, num_warps, num_stages, waves = window_final
            grid = (bs, triton.cdiv(self.h_q, block_h), num_splits)
            launch = dict(
                num_warps=num_warps,
                num_stages=num_stages,
                **{**_AMD_LAUNCH_KWARGS, "waves_per_eu": waves},
            )
        _verify_mla_prefix_stage1[grid](
            q_extend,
            k_buffer,
            v_buffer,
            sm_scale,
            k_scale,
            v_scale,
            qo_indptr,
            kv_indptr,
            kv_indices,
            self.att_out,
            self.att_lse,
            num_splits,
            q_extend.stride(0),
            q_extend.stride(1),
            k_buffer.stride(0),
            v_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(1),
            self.att_out.stride(0),
            self.att_out.stride(1),
            self.att_out.stride(2),
            self.att_out.stride(3),
            self.att_lse.stride(0),
            self.att_lse.stride(1),
            self.att_lse.stride(2),
            H_Q=self.h_q,
            L_EXT=self.l_pad,
            BLOCK_H=block_h,
            KV_GROUP_NUM=self.kv_group_num,
            HAS_KV_HEADS=self.has_kv_heads,
            NOPE_DIM=self.nope_dim,
            PE_DIM=self.pe_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DNOPE=triton.next_power_of_2(self.nope_dim),
            BLOCK_DPE=max(1, triton.next_power_of_2(self.pe_dim)),
            BLOCK_DV=triton.next_power_of_2(self.v_head_dim),
            BLOCK_N=block_n,
            SLIDING_WINDOW_SIZE=sliding_window_size,
            Q_LO=k_buffer.element_size() == 1 and sliding_window_size <= 0,
            Q_BF16=k_buffer.element_size() == 1 and sliding_window_size > 0,
            P_SCALED=v_buffer.element_size() == 1 and sliding_window_size <= 0,
            P_HI_LO=self.long_window,
            **plan,
            **(final or {}),
            **launch,
        )

    def _run_combine_kernel(
        self,
        bs,
        num_splits,
        q_extend,
        k_extend,
        v_extend,
        o_out,
        qo_indptr,
        kv_indptr,
        sm_scale,
        is_causal=True,
    ):
        if self.chunked:
            kernel = _verify_mla_combine_rows
            grid = (bs, self.h_q, self.l_pad)
            by_row = dict(
                SPLITS_P2=_CHUNK_TILE, Chunk_Start=self.chunk_start, CHUNKED=True
            )
        elif self.combine_by_row:
            kernel = _verify_mla_combine_rows
            grid = (bs, self.h_q, self.l_pad)
            by_row = {"SPLITS_P2": triton.next_power_of_2(num_splits)}
        else:
            kernel = _verify_mla_combine_stage2
            grid = (bs, self.h_q)
            by_row = {}
        kernel[grid](
            self.att_out,
            self.att_lse,
            q_extend,
            k_extend,
            v_extend,
            o_out,
            sm_scale,
            qo_indptr,
            kv_indptr,
            num_splits,
            self.att_out.stride(0),
            self.att_out.stride(1),
            self.att_out.stride(2),
            self.att_out.stride(3),
            self.att_lse.stride(0),
            self.att_lse.stride(1),
            self.att_lse.stride(2),
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            v_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(1),
            o_out.stride(0),
            o_out.stride(1),
            L_EXT=self.l_pad,
            HEAD_DIM=self.head_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DMODEL=triton.next_power_of_2(self.head_dim),
            BLOCK_DV=triton.next_power_of_2(self.v_head_dim),
            BLOCK_N=self.block_n,
            KV_GROUP_NUM=self.kv_group_num,
            HAS_KV_HEADS=self.has_kv_heads,
            IS_CAUSAL=is_causal,
            num_warps=4,
            num_stages=1,
            **by_row,
        )

    def __call__(
        self,
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        o_out=None,
        k_scale=1.0,
        v_scale=1.0,
        is_causal=True,
        sliding_window_size=-1,
    ):
        if o_out is None:
            o_out = torch.empty(
                (q_extend.shape[0], self.h_q, self.v_head_dim),
                dtype=q_extend.dtype,
                device=q_extend.device,
            )
        bs = qo_indptr.shape[0] - 1
        # One split count for both stages (they must agree on the active count).
        self.chunked = self._chunked(bs, windowed=sliding_window_size > 0)
        windowed = sliding_window_size > 0
        num_splits = self._num_splits(bs, self.chunked, windowed)
        # one window split: stage 1 adds the draft keys and writes the output
        final = (
            windowed
            and is_causal
            and num_splits == 1
            and self.launches is not None
            and not self.long_window
        )
        if self.chunked:
            _verify_chunk_plan[(1,)](
                kv_indptr,
                bs,
                self._launch(bs).chunks,
                self.chunk_start,
                self.chunk_len,
                BLOCK_N=self.block_n,
                BS_P2=triton.next_power_of_2(bs),
            )
            self._bind_partials(1, num_splits)
        else:
            self._bind_partials(bs, num_splits)
        self._run_prefix_kernel(
            bs,
            num_splits,
            q_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            k_scale,
            v_scale,
            sliding_window_size=sliding_window_size,
            final=(k_extend, v_extend, o_out) if final else None,
        )
        if not final:
            self._run_combine_kernel(
                bs,
                num_splits,
                q_extend,
                k_extend,
                v_extend,
                o_out,
                qo_indptr,
                kv_indptr,
                sm_scale,
                is_causal=is_causal,
            )
        return o_out


_VMLA_CACHE = {}


def _get_vmla(
    max_bs,
    h_q,
    head_dim,
    v_head_dim,
    l_ext,
    device,
    kv_group_num=None,
    vmla_cls=VerifyMLA,
    long_window=False,
):
    key = (
        h_q, head_dim, v_head_dim, l_ext, str(device), kv_group_num, vmla_cls,
        long_window,
    )  # fmt: skip
    vk = _VMLA_CACHE.get(key)
    if vk is None:
        block_h, block_n, num_warps = vmla_cls.block_config(head_dim)
        if (
            kv_group_num is not None
            and kv_group_num < h_q  # i.e. h_kv > 1, so the offset is live
            and kv_group_num % block_h != 0
        ):
            # Shrink the head block so it stays inside one KV head. can_handle
            # only admits power-of-two groups in that case, so this stays valid
            # for tl.arange(0, BLOCK_H).
            block_h = kv_group_num
        vk = vmla_cls(
            max_bs,
            h_q,
            head_dim,
            v_head_dim,
            l_ext,
            device=device,
            block_h=block_h,
            block_n=block_n,
            num_warps=num_warps,
            kv_group_num=kv_group_num,
            long_window=long_window,
        )
        _VMLA_CACHE[key] = vk
    else:
        vk.grow_buffers(max_bs)
    return vk


def can_handle(
    q_extend,
    k_extend,
    v_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    sliding_window_size=-1,
    sinks=None,
    logit_cap=0.0,
    xai_temperature_len=-1,
    allow_sliding_window=False,
    allow_causal_window=False,
):
    """Return True iff the grouped-head split-KV verify path can serve this
    exact problem with the same result as extend_attention_fwd. Conservative:
    anything not explicitly handled -> False -> caller falls back to the
    baseline.

    IMPORTANT: ``custom_mask`` is intentionally NOT inspected (its values can't
    be read inside a captured HIP graph without a host sync). Every draft query
    sees the whole committed prefix and, when ``is_causal``, only its own
    predecessors among the draft tokens -- that is the tree mask ONLY at
    speculative topk == 1. The caller therefore MUST gate enablement on topk == 1
    (TritonAttnBackend does: ``use_verify_shared_kv = ... and self.topk == 1``).
    At topk > 1 the tree is not causal and this path must stay disabled."""
    # No exotic features.
    if sinks is not None:
        return False
    has_window = sliding_window_size is not None and sliding_window_size > 0
    # A causal window (allow_causal_window) masks the prefix in stage 1 and leaves the
    # draft block to the causal combine (the drafts sit inside any window longer than
    # the block); the windowed combine (allow_sliding_window) serves the DSpark draft's
    # non-causal block.
    if has_window and not (allow_causal_window if is_causal else allow_sliding_window):
        return False
    if logit_cap and logit_cap > 0:
        return False
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return False
    if not is_causal and custom_mask is not None:
        return False
    # q layout must be [tokens, H_Q, D]; head dims handled by power-of-2 pad.
    if q_extend.dim() != 3 or k_extend.dim() != 3 or v_extend.dim() != 3:
        return False
    # GQA group must divide evenly.
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    if h_kv == 0 or h_q % h_kv != 0:
        return False
    kv_group_num = h_q // h_kv
    if h_kv > 1 and (kv_group_num & (kv_group_num - 1)) != 0:
        return False
    # head dims must match buffers.
    if k_buffer.shape[1] != h_kv or v_buffer.shape[1] != h_kv:
        return False
    if q_extend.shape[2] != k_extend.shape[2]:
        return False
    if q_extend.shape[2] != k_buffer.shape[2]:
        return False
    if v_extend.shape[2] != v_buffer.shape[2]:
        return False
    # NOTE: must NOT read any tensor *values* here (no .item()/.cpu()): the
    # target-verify step runs inside a captured CUDA/HIP graph, where a
    # device->host sync raises hipErrorStreamCaptureUnsupported. We therefore
    # gate purely on static shapes/dtypes/python scalars.
    bs = qo_indptr.shape[0] - 1
    if bs < 1:
        return False
    # max_len_extend must be a known positive python int (it is the static
    # server_args.speculative_num_draft_tokens for the verify path). For
    # topk=1 the per-seq extend len is constant == num_draft_tokens ==
    # max_len_extend by construction of qo_indptr (arange with that step), so
    # the L_EXT row-tile mask is exactly right and the tree custom_mask equals
    # causal -- no value inspection required.
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    if mle < 1:
        return False
    # The packed extend tensor must hold exactly bs * max_len_extend rows
    # (constant extend len). This is a pure shape check (no sync) and rejects
    # any ragged/variable-extend batch -> falls back to the baseline.
    if q_extend.shape[0] != bs * mle:
        return False
    # the window is applied to the prefix only; draft-draft pairs must all be inside it
    if has_window and sliding_window_size < mle:
        return False
    return True


def _unit_stride_rows(x: torch.Tensor) -> torch.Tensor:
    # the kernels index draft K/V rows and heads by stride, elements by 1
    return x if x.stride(-1) == 1 else x.contiguous()


def verify_shared_kv_fwd(
    q_extend,
    k_extend,
    v_extend,
    o_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    k_scale,
    v_scale,
    sm_scale=None,
    logit_cap=0.0,
    skip_prefix_custom_mask=True,
    sliding_window_size=-1,
    sinks=None,
    window_kv_offsets=None,
    xai_temperature_len=-1,
    max_bs=None,
    allow_sliding_window=False,
    allow_causal_window=False,
):
    """
    Grouped-head drop-in for extend_attention_fwd on a topk==1 target-verify
    shape. Returns True if it ran (o_extend written), False if unsupported
    (caller falls back). A single TP-local KV head needs no offset at all;
    several are served when the group size is a power of two.
    """
    if not can_handle(
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        is_causal,
        mask_indptr,
        max_len_extend,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        allow_sliding_window=allow_sliding_window,
        allow_causal_window=allow_causal_window,
    ):
        return False
    if q_extend.shape[2] < v_extend.shape[2]:
        return False
    if kv_indices.numel() == 0:
        return False

    bs = qo_indptr.shape[0] - 1
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    v_head_dim = v_extend.shape[2]
    l_ext = int(max_len_extend)
    kv_group_num = h_q // h_kv

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim**0.5)
    try:
        k_scale = float(k_scale)
    except (TypeError, ValueError):
        k_scale = 1.0
    try:
        v_scale = float(v_scale)
    except (TypeError, ValueError):
        v_scale = 1.0

    if max_bs is None or max_bs < bs:
        max_bs = bs
    windowed = sliding_window_size is not None and sliding_window_size > 0
    if windowed and not is_causal:
        # verify_mla_window subclasses VerifyMLA, so it imports this module
        from sglang.kernels.ops.attention.verify_mla_window import WindowedVerifyMLA

        vmla_cls = WindowedVerifyMLA
    else:
        vmla_cls = VerifyMLA
    vk = _get_vmla(
        max_bs,
        h_q,
        head_dim,
        v_head_dim,
        l_ext,
        q_extend.device,
        kv_group_num,
        vmla_cls,
        long_window=windowed and is_causal and sliding_window_size > SHORT_WINDOW_KEYS,
    )
    vk(
        q_extend,
        _unit_stride_rows(k_extend),
        _unit_stride_rows(v_extend),
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        o_out=o_extend,
        k_scale=k_scale,
        v_scale=v_scale,
        is_causal=is_causal,
        sliding_window_size=sliding_window_size if windowed else -1,
    )
    return True
