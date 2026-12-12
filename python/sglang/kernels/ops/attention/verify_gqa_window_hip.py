"""ROCm gfx950 split-KV windowed verify kernel for GQA DSpark drafts.

Serves topk==1 causal and non-causal target-verify batches on ROCm gfx950
(single-KV-head or even GQA groups, optional sliding window, no custom mask,
BF16/FP16 queries over same-dtype caches with unit v_scale or FP8-E4M3FN caches
with bf16_dot=True and finite FP32 scales). Unsupported inputs return False so
callers fall back to extend_attention_fwd.

Numerical contract: like other split-KV kernels (``verify_mla.py``), each
prefix split computes Q*K logits in FP32 via ``tl.dot``, then runs softmax and
IEEE FP64 ``tl.dot`` P*V in parallel before stage 2 merges partials and draft
rows in FP64. Outputs match exact FP64 softmax and P*V over FP32 Q*K logits
(and ``extend_attention_fwd`` within BF16/FP16 tolerance except where the
baseline's lower-precision BF16/FP16 probability rounding or FP32 accumulation
differs, e.g. flushing tiny probabilities, rounding opposite-signed weights, or
overflowing intermediate sums); because split counts vary with batch size and
FP64 addition is non-associative,
bit-identical results across batch sizes are not guaranteed under catastrophic
cancellation (>53-bit dynamic range between cancelling terms and residuals) or
non-finite V values (``+inf`` rescaled by an underflowing split factor may
become ``NaN``).
"""

from __future__ import annotations

import contextlib
import functools
import math
import struct
import threading

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.verify_splitkv import _AMD_LAUNCH_KWARGS
from sglang.srt.utils import is_hip


@functools.lru_cache(maxsize=None)
def _is_gfx950_device(device_index: int) -> bool:
    if not is_hip():
        return False
    arch = torch.cuda.get_device_properties(device_index).gcnArchName.split(":")[0]
    return arch == "gfx950"


MAX_N_SPLITS = 32
TARGET_PROGRAMS = 512

DEFAULT_BLOCK_H = 4
DEFAULT_BLOCK_N = 64
DEFAULT_NUM_WARPS = 8

# Static bounds that keep Triton tile sizes within hardware limits and guarantee
# per-request prefix lengths fit in non-negative int32.
MAX_EXTEND_LEN = 64
_INT32_MAX = (1 << 31) - 1
_FP32_MAX = float(torch.finfo(torch.float32).max)

_BLOCK_CONFIG = {
    # Kimi-K3.1 DSpark draft, 6 q heads per KV head, head_dim 64, window 2047
    64: (2, 64, 4),
    # M3.1 DSpark draft, 16 q heads per KV head; measured on gfx950 at bs 8 / 32
    128: (8, 32, 4),
}


def _combine_rows(bs: int, l_pad: int) -> int:
    # Draft rows per combine program, measured on gfx950 at 1-64 requests;
    # capped at l_pad so small L_EXT avoids dead padded lanes.
    return min(2 if bs <= 16 else 8, l_pad)


@triton.jit
def _active_tile_splits(seqlen, num_splits, BLOCK_N: tl.constexpr):
    num_tiles = tl.where(seqlen > 0, (seqlen - 1) // BLOCK_N + 1, 0)
    tiles_per_split = tl.where(num_tiles > 0, (num_tiles - 1) // num_splits + 1, 1)
    return tl.where(num_tiles > 0, (num_tiles - 1) // tiles_per_split + 1, 1)


@triton.jit
def _verify_gqa_window_prefix_stage1_hip(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    k_scale,
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, H_Q, num_splits, L_EXT, Dv] fp64
    Att_Max,  # [BS, H_Q, num_splits, L_EXT] fp32
    Att_Sum,  # [BS, H_Q, num_splits, L_EXT] fp64
    num_splits,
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
    BF16_DOT: tl.constexpr = False,
    TILES_PER_GROUP: tl.constexpr = 0,
):
    cur_batch = tl.program_id(0)
    head_block = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_batch_i64 = cur_batch.to(tl.int64)
    split_kv_id_i64 = split_kv_id.to(tl.int64)

    R: tl.constexpr = BLOCK_H * L_EXT

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch_i64).to(tl.int64)
    # Workaround for Triton 3.7.0 / ROCm 7.2 on gfx950: num_stages=2 software
    # pipelining miscompiles (or asserts in LLVM) loops with int64 IVs once
    # tiles_per_split >= 4 (repro: test_int64_kv_indptr_large_batch_parity_and_graph_replay).
    # can_handle enforces kv_indices.numel() <= INT32_MAX so valid per-request
    # lengths fit in non-negative int32; drop this cast once Triton > 3.7.0 passes
    # that test with int64 seqlen.
    seqlen_i64 = tl.maximum(
        0, tl.load(kv_indptr + cur_batch_i64 + 1).to(tl.int64) - cur_batch_kv_start_idx
    )
    cur_batch_seq_len = tl.minimum(seqlen_i64, 2147483647).to(tl.int32)
    kv_indices = kv_indices + cur_batch_kv_start_idx

    num_tiles = tl.where(
        cur_batch_seq_len > 0, (cur_batch_seq_len - 1) // BLOCK_N + 1, 0
    )
    tiles_per_split = tl.where(num_tiles > 0, (num_tiles - 1) // num_splits + 1, 1)
    active = tl.where(num_tiles > 0, (num_tiles - 1) // tiles_per_split + 1, 1)

    if split_kv_id < active:
        if TILES_PER_GROUP > 0:
            group_id = head_block // TILES_PER_GROUP
            group_start = group_id * KV_GROUP_NUM
            head_start = group_start + (head_block % TILES_PER_GROUP) * BLOCK_H
            head_end = tl.minimum(H_Q, group_start + KV_GROUP_NUM)
        else:
            head_start = head_block * BLOCK_H
            head_end = H_Q
        offs_h = head_start + tl.arange(0, BLOCK_H)
        offs_h_i64 = offs_h.to(tl.int64)
        if HAS_KV_HEADS:
            kv_head = (
                group_id if TILES_PER_GROUP > 0 else (head_start // KV_GROUP_NUM)
            ).to(tl.int64)
            kv_head_off_k = kv_head * stride_buf_kh
            kv_head_off_v = kv_head * stride_buf_vh
        else:
            kv_head_off_k = 0
            kv_head_off_v = 0
        offs_l = tl.arange(0, L_EXT)
        offs_l_i64 = offs_l.to(tl.int64)
        offs_dn = tl.arange(0, BLOCK_DNOPE)
        offs_dp = tl.arange(0, BLOCK_DPE)
        offs_dv = tl.arange(0, BLOCK_DV)

        cur_q_start_i64 = tl.load(qo_indptr + cur_batch_i64).to(tl.int64)
        l_ext = (
            tl.load(qo_indptr + cur_batch_i64 + 1).to(tl.int64) - cur_q_start_i64
        ).to(tl.int32)
        row_mask = tl.reshape(
            (offs_h[:, None] < head_end) & (offs_l[None, :] < l_ext), (R,)
        )

        split_stride_i64 = tiles_per_split.to(tl.int64) * BLOCK_N
        split_start_i64 = split_kv_id_i64 * split_stride_i64
        split_start = tl.minimum(cur_batch_seq_len.to(tl.int64), split_start_i64).to(
            tl.int32
        )
        split_end = tl.minimum(
            cur_batch_seq_len.to(tl.int64), split_start_i64 + split_stride_i64
        ).to(tl.int32)

        q_row = tl.reshape(
            (cur_q_start_i64 + offs_l_i64)[None, :] * stride_qbs
            + offs_h_i64[:, None] * stride_qh,
            (R,),
        )
        q_nope = tl.load(
            Q + q_row[:, None] + offs_dn[None, :],
            mask=row_mask[:, None] & (offs_dn[None, :] < NOPE_DIM),
            other=0.0,
        )
        if not BF16_DOT:
            q_nope = q_nope.to(K_Buffer.dtype.element_ty)
        if PE_DIM > 0:
            q_pe = tl.load(
                Q + q_row[:, None] + (NOPE_DIM + offs_dp)[None, :],
                mask=row_mask[:, None] & (offs_dp[None, :] < PE_DIM),
                other=0.0,
            )
            if not BF16_DOT:
                q_pe = q_pe.to(K_Buffer.dtype.element_ty)

        orig_split_start = split_start
        if SLIDING_WINDOW_SIZE > 0:
            # Main loop skips tiles strictly left of full_vis_start so out-of-window
            # nonfinite V entries are never loaded; each split handles any straddling
            # keys within its own [orig_split_start, split_end) range first.
            min_window_start = tl.maximum(0, cur_batch_seq_len - SLIDING_WINDOW_SIZE)
            full_vis_start = tl.minimum(
                cur_batch_seq_len.to(tl.int64),
                tl.maximum(
                    0,
                    cur_batch_seq_len.to(tl.int64) + l_ext - 1 - SLIDING_WINDOW_SIZE,
                ),
            ).to(tl.int32)
            aligned_vis_start = (full_vis_start // BLOCK_N) * BLOCK_N
            split_start = tl.maximum(split_start, aligned_vis_start)

        e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([R], dtype=tl.float64)
        acc = tl.zeros([R, BLOCK_DV], dtype=tl.float64)

        if SLIDING_WINDOW_SIZE > 0:
            local_b_start = tl.maximum(orig_split_start, min_window_start)
            local_b_end = tl.minimum(split_end, full_vis_start)
            if local_b_end > local_b_start:
                row_l = tl.reshape(offs_h[:, None] * 0 + offs_l[None, :], (R,))
                window_start = (
                    cur_batch_seq_len.to(tl.int64) + row_l - SLIDING_WINDOW_SIZE
                )
                offs_16 = tl.arange(0, 16)
                for key_n in tl.range(local_b_start, local_b_end, 1, num_stages=1):
                    kv_loc_s = tl.load(kv_indices + key_n).to(tl.int64)
                    k_base_s = kv_loc_s * stride_buf_kbs + kv_head_off_k
                    k_s = tl.load(
                        K_Buffer + k_base_s + offs_dn,
                        mask=offs_dn < NOPE_DIM,
                        other=0.0,
                    )
                    if BF16_DOT:
                        k_s = k_s.to(q_nope.dtype)
                    k_pad = tl.where(offs_16[None, :] == 0, k_s[:, None], 0.0).to(
                        q_nope.dtype
                    )
                    qk_pad = tl.dot(q_nope, k_pad)
                    if PE_DIM > 0:
                        k_pe_s = tl.load(
                            K_Buffer + k_base_s + NOPE_DIM + offs_dp,
                            mask=offs_dp < PE_DIM,
                            other=0.0,
                        )
                        if BF16_DOT:
                            k_pe_s = k_pe_s.to(q_pe.dtype)
                        k_pe_pad = tl.where(
                            offs_16[None, :] == 0, k_pe_s[:, None], 0.0
                        ).to(q_pe.dtype)
                        qk_pad += tl.dot(q_pe, k_pe_pad)
                    qk_s = tl.sum(tl.where(offs_16[None, :] == 0, qk_pad, 0.0), 1)
                    qk_s *= sm_scale * k_scale
                    vis_s = key_n.to(tl.int64) >= window_start
                    qk_s = tl.where(vis_s, qk_s, float("-inf"))
                    v_s = tl.load(
                        V_Buffer + kv_loc_s * stride_buf_vbs + kv_head_off_v + offs_dv,
                        mask=offs_dv < V_HEAD_DIM,
                        other=0.0,
                    )
                    if BF16_DOT and V_Buffer.dtype.element_ty == tl.float8e4nv:
                        v_s = v_s.to(q_nope.dtype)
                    n_e_max = tl.maximum(qk_s, e_max)
                    n_e_max_safe = tl.where(n_e_max == float("-inf"), 0.0, n_e_max)
                    re_scale_f64 = tl.exp(
                        e_max.to(tl.float64) - n_e_max_safe.to(tl.float64)
                    )
                    p_s_f64 = tl.exp(qk_s.to(tl.float64) - n_e_max_safe.to(tl.float64))
                    acc = acc * re_scale_f64[:, None] + tl.where(
                        vis_s[:, None],
                        p_s_f64[:, None] * v_s.to(tl.float64)[None, :],
                        0.0,
                    )
                    e_sum = e_sum * re_scale_f64 + p_s_f64
                    e_max = n_e_max

        start_tile = split_start // BLOCK_N
        end_tile = tl.where(split_end > 0, (split_end - 1) // BLOCK_N + 1, 0)
        for tile_id in tl.range(start_tile, end_tile, 1):
            start_n = tile_id * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            if SLIDING_WINDOW_SIZE > 0:
                n_mask = (offs_n < split_end) & (offs_n >= full_vis_start)
            else:
                n_mask = offs_n < split_end
            kv_loc = tl.load(kv_indices + offs_n, mask=n_mask, other=0).to(tl.int64)
            base = kv_loc[None, :] * stride_buf_kbs + kv_head_off_k
            k_nope = tl.load(
                K_Buffer + base + offs_dn[:, None],
                mask=(offs_dn[:, None] < NOPE_DIM) & n_mask[None, :],
                other=0.0,
            )
            if BF16_DOT:
                k_nope = k_nope.to(q_nope.dtype)
            qk = tl.dot(q_nope, k_nope)
            if PE_DIM > 0:
                k_pe = tl.load(
                    K_Buffer + base + (NOPE_DIM + offs_dp)[:, None],
                    mask=(offs_dp[:, None] < PE_DIM) & n_mask[None, :],
                    other=0.0,
                )
                if BF16_DOT:
                    k_pe = k_pe.to(q_pe.dtype)
                qk += tl.dot(q_pe, k_pe)
            qk *= sm_scale * k_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            v = tl.load(
                V_Buffer
                + kv_loc[:, None] * stride_buf_vbs
                + kv_head_off_v
                + offs_dv[None, :],
                mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                other=0.0,
            )
            if BF16_DOT and V_Buffer.dtype.element_ty == tl.float8e4nv:
                v = v.to(q_nope.dtype)
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            n_e_max_safe = tl.where(n_e_max == float("-inf"), 0.0, n_e_max)
            re_scale_f64 = tl.exp(e_max.to(tl.float64) - n_e_max_safe.to(tl.float64))
            p_f64 = tl.exp(qk.to(tl.float64) - n_e_max_safe.to(tl.float64)[:, None])
            acc = acc * re_scale_f64[:, None] + tl.dot(p_f64, v.to(tl.float64))
            e_sum = e_sum * re_scale_f64 + tl.sum(p_f64, 1)
            e_max = n_e_max

        o_row = tl.reshape(
            cur_batch_i64 * stride_ob
            + offs_h_i64[:, None] * stride_oh
            + split_kv_id_i64 * stride_os
            + offs_l_i64[None, :] * stride_ol,
            (R,),
        )
        has_keys = e_sum != 0.0
        tl.store(
            Att_Out + o_row[:, None] + offs_dv[None, :],
            acc.to(Att_Out.dtype.element_ty),
            mask=row_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        )
        lse_row = tl.reshape(
            cur_batch_i64 * stride_lb
            + offs_h_i64[:, None] * stride_lh
            + split_kv_id_i64 * stride_ls
            + offs_l_i64[None, :],
            (R,),
        )
        is_nan = (e_max != e_max) | (e_sum != e_sum)
        max_val = tl.where(
            is_nan, float("nan"), tl.where(has_keys, e_max, float("-inf"))
        )
        sum_val = tl.where(is_nan, float("nan"), tl.where(has_keys, e_sum, 0.0))
        tl.store(Att_Max + lse_row, max_val, mask=row_mask)
        tl.store(Att_Sum + lse_row, sum_val.to(Att_Sum.dtype.element_ty), mask=row_mask)


@triton.jit
def _verify_gqa_window_combine_stage2_hip(
    Att_Out,
    Att_Max,
    Att_Sum,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    sm_scale,
    v_scale,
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
    ROWS: tl.constexpr,
    M_DOT: tl.constexpr,
    N_DOT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    IS_CAUSAL: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_batch_i64 = cur_batch.to(tl.int64)
    cur_head_i64 = cur_head.to(tl.int64)
    offs_r = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    offs_r_i64 = offs_r.to(tl.int64)
    cur_q_start_i64 = tl.load(qo_indptr + cur_batch_i64).to(tl.int64)
    l_ext = (tl.load(qo_indptr + cur_batch_i64 + 1).to(tl.int64) - cur_q_start_i64).to(
        tl.int32
    )
    if tl.program_id(2) * ROWS < l_ext:
        if HAS_KV_HEADS:
            kv_head_i64 = (cur_head // KV_GROUP_NUM).to(tl.int64)
            kv_head_off_ke = kv_head_i64 * stride_keh
            kv_head_off_ve = kv_head_i64 * stride_veh
        else:
            kv_head_off_ke = 0
            kv_head_off_ve = 0
        offs_d = tl.arange(0, BLOCK_DMODEL)
        offs_dv = tl.arange(0, BLOCK_DV)
        offs_l = tl.arange(0, L_EXT)
        offs_l_i64 = offs_l.to(tl.int64)
        mask_r = offs_r < l_ext
        mask_l = offs_l < l_ext
        mask_dv = offs_dv < V_HEAD_DIM

        seqlen_i64 = tl.maximum(
            0,
            tl.load(kv_indptr + cur_batch_i64 + 1).to(tl.int64)
            - tl.load(kv_indptr + cur_batch_i64).to(tl.int64),
        )
        seqlen = tl.minimum(seqlen_i64, 2147483647).to(tl.int32)
        offs_s = tl.arange(0, BLOCK_SPLITS)
        offs_s_i64 = offs_s.to(tl.int64)
        mask_s = offs_s < _active_tile_splits(seqlen, num_splits, BLOCK_N)
        stat_off = (
            cur_batch_i64 * stride_lb
            + cur_head_i64 * stride_lh
            + offs_s_i64[:, None] * stride_ls
            + offs_r_i64[None, :]
        )
        m_s = tl.load(
            Att_Max + stat_off,
            mask=mask_s[:, None] & mask_r[None, :],
            other=float("-inf"),
        )
        l_s = tl.load(
            Att_Sum + stat_off,
            mask=mask_s[:, None] & mask_r[None, :],
            other=0.0,
        )
        has_nan = tl.sum(((m_s != m_s) | (l_s != l_s)).to(tl.int32), axis=0) > 0
        m_p = tl.where(has_nan, float("nan"), tl.max(m_s, axis=0))
        m_p_safe = tl.where(m_p == float("-inf"), 0.0, m_p)
        exp_s = tl.exp(m_s.to(tl.float64) - m_p_safe.to(tl.float64)[None, :])
        o_s = tl.load(
            Att_Out
            + cur_batch_i64 * stride_ob
            + cur_head_i64 * stride_oh
            + offs_s_i64[:, None, None] * stride_os
            + offs_r_i64[None, :, None] * stride_ol
            + offs_dv[None, None, :],
            mask=mask_s[:, None, None] & mask_r[None, :, None] & mask_dv[None, None, :],
            other=0.0,
        ).to(tl.float64)
        l_p = tl.sum(l_s.to(tl.float64) * exp_s, axis=0)
        has_prefix = l_p != 0.0
        sum_prefix = tl.sum(o_s * exp_s[:, :, None], axis=0)
        m_p = tl.where(has_nan, float("nan"), tl.where(has_prefix, m_p, float("-inf")))
        l_p = tl.where(has_nan, float("nan"), tl.where(has_prefix, l_p, 0.0))

        offs_m_dot = tl.arange(0, M_DOT)
        offs_r_dot = tl.program_id(2) * ROWS + offs_m_dot
        mask_r_dot = (offs_m_dot < ROWS) & (offs_r_dot < l_ext)
        offs_n_dot = tl.arange(0, N_DOT)
        mask_n_dot = (offs_n_dot < L_EXT) & (offs_n_dot < l_ext)
        q_dot = tl.load(
            Q
            + (cur_q_start_i64 + offs_r_dot.to(tl.int64))[:, None] * stride_qbs
            + cur_head_i64 * stride_qh
            + offs_d[None, :],
            mask=mask_r_dot[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        ke_dot = tl.load(
            K_Extend
            + (cur_q_start_i64 + offs_n_dot.to(tl.int64))[None, :] * stride_kebs
            + kv_head_off_ke
            + offs_d[:, None],
            mask=mask_n_dot[None, :] & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )
        ve = tl.load(
            V_Extend
            + (cur_q_start_i64 + offs_l_i64)[:, None] * stride_vebs
            + kv_head_off_ve
            + offs_dv[None, :],
            mask=mask_l[:, None] & mask_dv[None, :],
            other=0.0,
        ).to(tl.float64)
        # Use the same tl.dot K-reduction as stage 1 so equal prefix and draft keys
        # produce identical logits even at extreme magnitudes.
        qk_dot = tl.dot(q_dot, ke_dot)
        if M_DOT > ROWS:
            qk_m = tl.where(offs_m_dot[:, None] < ROWS, qk_dot, 0.0)
            qk_dot = tl.sum(tl.reshape(qk_m, (M_DOT // ROWS, ROWS, N_DOT)), axis=0)
        if N_DOT > L_EXT:
            qk_n = tl.where(offs_n_dot[None, :] < L_EXT, qk_dot, 0.0)
            qk_dot = tl.sum(tl.reshape(qk_n, (ROWS, N_DOT // L_EXT, L_EXT)), axis=1)
        qk = qk_dot * sm_scale
        if IS_CAUSAL:
            vis = (
                mask_l[None, :] & mask_r[:, None] & (offs_l[None, :] <= offs_r[:, None])
            )
        else:
            vis = mask_l[None, :] & mask_r[:, None]
        qk = tl.where(vis, qk, float("-inf"))
        has_nan_d = tl.sum((qk != qk).to(tl.int32), 1) > 0
        m_d = tl.where(has_nan_d, float("nan"), tl.max(qk, 1))
        # Compute draft probabilities relative to the combined maximum mm = max(m_p, m_d)
        # before rounding for the numerator, matching extend_attention_fwd's draft pass.
        mm = tl.where(
            (m_p != m_p) | (m_d != m_d) | (l_p != l_p),
            float("nan"),
            tl.maximum(m_p, m_d),
        )
        mm_safe = tl.where(mm == float("-inf"), 0.0, mm)
        pd = tl.exp(qk.to(tl.float64) - mm_safe.to(tl.float64)[:, None])
        l_d = tl.sum(pd, 1)
        pv_d = tl.where(vis[:, :, None], pd[:, :, None] * ve[None, :, :], 0.0)
        sum_draft = tl.sum(pv_d, 1)

        # Form unnormalized prefix and draft numerators in FP64 (including v_scale
        # and exp_p), add them so opposite-signed terms cancel before dividing once.
        exp_p = tl.exp(m_p.to(tl.float64) - mm_safe.to(tl.float64))
        w_sum = l_p * exp_p + l_d
        has_any = w_sum != 0.0
        safe_w_sum = tl.where(has_any, w_sum, 1.0)
        num = sum_prefix * (exp_p[:, None] * v_scale.to(tl.float64)) + sum_draft
        o = tl.where(
            has_any[:, None] | (num != num),
            num / safe_w_sum[:, None],
            0.0,
        )
        tl.store(
            O_Out
            + (cur_q_start_i64 + offs_r_i64)[:, None] * stride_oobs
            + cur_head_i64 * stride_ooh
            + offs_dv[None, :],
            o.to(O_Out.dtype.element_ty),
            mask=mask_r[:, None] & mask_dv[None, :],
        )


class GqaWindowVerifyHip:
    """ROCm gfx950 split-KV verify runner with padded GQA head tiles,
    tile-aligned split partitioning, and compact flat partial buffers."""

    @staticmethod
    def select_block_config(
        head_dim: int,
        bs: int = 1,
        kv_group_num: int | None = None,
        l_ext: int = 1,
    ):
        # For bs >= 2 on a 6-head GQA group (Kimi-K3.1 DSpark, head_dim 64),
        # one padded 8-head tile per KV group avoids visiting each KV head 3x
        # while staying within MI355X's 160 KiB LDS (l_ext <= 32 keeps R <= 256);
        # cold-L2 MI355X FP8 vs extend_attention_fwd: 80.6 vs 318.6 us at bs=32,
        # 128.5 vs 488.5 us at bs=64 (2047-token window, l_ext=7).
        if head_dim == 64 and kv_group_num == 6 and bs >= 2 and l_ext <= 32:
            return (8, 64, 4)
        return _BLOCK_CONFIG.get(
            head_dim, (DEFAULT_BLOCK_H, DEFAULT_BLOCK_N, DEFAULT_NUM_WARPS)
        )

    @staticmethod
    def buffer_max_bs(
        max_bs: int, head_dim: int, bs: int, kv_group_num: int | None
    ) -> int:
        # The bs==1 2-head tile variant never runs at bs >= 2; cap its scratch
        # workspace at 1 request so serving does not retain a second full buffer.
        if head_dim == 64 and kv_group_num == 6 and bs == 1:
            return 1
        return max_bs

    def __init__(
        self,
        max_bs: int,
        h_q: int,
        head_dim: int,
        v_head_dim: int,
        l_ext: int,
        device="cuda",
        block_h: int = DEFAULT_BLOCK_H,
        block_n: int = DEFAULT_BLOCK_N,
        num_warps: int = DEFAULT_NUM_WARPS,
        kv_group_num: int | None = None,
        att_out_dtype: torch.dtype = torch.float64,
    ):
        self.h_q = h_q
        self.kv_group_num = h_q if kv_group_num is None else kv_group_num
        self.has_kv_heads = self.kv_group_num < h_q
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.nope_dim = v_head_dim
        self.pe_dim = head_dim - v_head_dim
        self.l_ext = l_ext
        # tl.dot requires BLOCK_H * L_EXT >= 16 rows.
        min_l_pad = triton.next_power_of_2(triton.cdiv(16, block_h))
        self.l_pad = max(min_l_pad, triton.next_power_of_2(l_ext))
        self.device = device
        self.block_h = block_h
        self.block_n = block_n
        self.num_warps = num_warps
        self.tiles_per_group = (
            triton.cdiv(self.kv_group_num, block_h)
            if (self.has_kv_heads and self.kv_group_num % block_h != 0)
            else 0
        )
        self.n_head_blocks = (
            (h_q // self.kv_group_num) * self.tiles_per_group
            if self.tiles_per_group > 0
            else triton.cdiv(h_q, block_h)
        )
        self.att_out_dtype = att_out_dtype
        # Serializes eager prefix+combine enqueue pairs (and buffer growth) per
        # runner so concurrent host threads sharing one HIP stream cannot
        # interleave their partial writes before stage 2 consumes them.
        self._enqueue_lock = threading.Lock()
        self.max_bs = 0
        self.max_pairs = 0
        if max_bs > 0:
            self.att_out, self.att_max, self.att_sum, self.max_pairs = (
                self._allocate_buffers(max_bs)
            )
            self.max_bs = max_bs
        else:
            self.att_out = self.att_max = self.att_sum = None

    def _required_pairs(self, max_bs: int) -> int:
        # Size flat partials by the maximum reachable bs * _num_splits(bs) rather
        # than max_bs * MAX_N_SPLITS (up to 8x smaller at large max_bs). Above
        # TARGET_PROGRAMS, _num_splits is at its constant floor so b * splits peaks
        # at max_bs.
        scan_limit = min(max_bs, TARGET_PROGRAMS)
        pairs = max(b * self._num_splits(b) for b in range(1, scan_limit + 1))
        return max(pairs, max_bs * self._num_splits(max_bs))

    def _allocate_buffers(
        self, max_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        pairs = self._required_pairs(max_bs)
        stat_numel = pairs * self.h_q * self.l_pad
        att_out = torch.empty(
            stat_numel * self.v_head_dim,
            dtype=self.att_out_dtype,
            device=self.device,
        )
        att_max = torch.empty(stat_numel, dtype=torch.float32, device=self.device)
        att_sum = torch.empty(stat_numel, dtype=torch.float64, device=self.device)
        return att_out, att_max, att_sum, pairs

    def grow_buffers(self, max_bs: int) -> None:
        with self._enqueue_lock:
            if max_bs <= self.max_bs:
                return
            needed_pairs = self._required_pairs(max_bs)
            if needed_pairs <= self.max_pairs and self.att_out is not None:
                self.max_bs = max_bs
                return
            new_out, new_max, new_sum, new_pairs = self._allocate_buffers(max_bs)
            self.att_out = new_out
            self.att_max = new_max
            self.att_sum = new_sum
            self.max_pairs = new_pairs
            self.max_bs = max_bs

    def _partials(
        self, bs: int, num_splits: int, *, capturing: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if capturing:
            # Allocate exact-sized scratch from the active HIP graph's capture
            # pool so graph partials are released automatically on teardown.
            # Concurrent replay of multiple graphs requires distinct pools; graphs
            # sharing an explicit pool must replay sequentially per CUDAGraph rules.
            stat_shape = (bs, self.h_q, num_splits, self.l_pad)
            att_out = torch.empty(
                (*stat_shape, self.v_head_dim),
                dtype=self.att_out_dtype,
                device=self.device,
            )
            att_max = torch.empty(stat_shape, dtype=torch.float32, device=self.device)
            att_sum = torch.empty(stat_shape, dtype=torch.float64, device=self.device)
            return att_out, att_max, att_sum
        n = bs * self.h_q * num_splits * self.l_pad
        stat_shape = (bs, self.h_q, num_splits, self.l_pad)
        att_out = self.att_out[: n * self.v_head_dim].view(*stat_shape, self.v_head_dim)
        att_max = self.att_max[:n].view(*stat_shape)
        att_sum = self.att_sum[:n].view(*stat_shape)
        return att_out, att_max, att_sum

    def _num_splits(self, bs: int) -> int:
        budget = TARGET_PROGRAMS // max(1, bs * self.n_head_blocks)
        splits = max(1, min(MAX_N_SPLITS, budget))
        if self.head_dim == 64:
            return max(4, splits)
        return splits

    def _run_prefix_kernel(
        self,
        bs: int,
        num_splits: int,
        att_out: torch.Tensor,
        att_max: torch.Tensor,
        att_sum: torch.Tensor,
        q_extend: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float,
        k_scale: float,
        sliding_window_size: int = -1,
        bf16_dot: bool = False,
    ) -> None:
        grid = (bs, self.n_head_blocks, num_splits)
        _verify_gqa_window_prefix_stage1_hip[grid](
            q_extend,
            k_buffer,
            v_buffer,
            sm_scale,
            k_scale,
            qo_indptr,
            kv_indptr,
            kv_indices,
            att_out,
            att_max,
            att_sum,
            num_splits,
            q_extend.stride(0),
            q_extend.stride(1),
            k_buffer.stride(0),
            v_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(1),
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_max.stride(0),
            att_max.stride(1),
            att_max.stride(2),
            H_Q=self.h_q,
            L_EXT=self.l_pad,
            BLOCK_H=self.block_h,
            KV_GROUP_NUM=self.kv_group_num,
            HAS_KV_HEADS=self.has_kv_heads,
            NOPE_DIM=self.nope_dim,
            PE_DIM=self.pe_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DNOPE=triton.next_power_of_2(self.nope_dim),
            BLOCK_DPE=max(1, triton.next_power_of_2(self.pe_dim)),
            BLOCK_DV=triton.next_power_of_2(self.v_head_dim),
            BLOCK_N=self.block_n,
            SLIDING_WINDOW_SIZE=sliding_window_size,
            BF16_DOT=bf16_dot,
            TILES_PER_GROUP=self.tiles_per_group,
            num_warps=self.num_warps,
            num_stages=1,
            **_AMD_LAUNCH_KWARGS,
        )

    def _run_combine_kernel(
        self,
        bs: int,
        num_splits: int,
        att_out: torch.Tensor,
        att_max: torch.Tensor,
        att_sum: torch.Tensor,
        q_extend: torch.Tensor,
        k_extend: torch.Tensor,
        v_extend: torch.Tensor,
        o_out: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        sm_scale: float,
        v_scale: float = 1.0,
        is_causal: bool = True,
    ) -> None:
        rows = _combine_rows(bs, self.l_pad)
        _verify_gqa_window_combine_stage2_hip[
            (bs, self.h_q, triton.cdiv(self.l_pad, rows))
        ](
            att_out,
            att_max,
            att_sum,
            q_extend,
            k_extend,
            v_extend,
            o_out,
            sm_scale,
            v_scale,
            qo_indptr,
            kv_indptr,
            num_splits,
            att_out.stride(0),
            att_out.stride(1),
            att_out.stride(2),
            att_out.stride(3),
            att_max.stride(0),
            att_max.stride(1),
            att_max.stride(2),
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            v_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(1),
            o_out.stride(0),
            o_out.stride(1),
            L_EXT=self.l_pad,
            ROWS=rows,
            M_DOT=max(16, rows),
            N_DOT=max(16, self.l_pad),
            HEAD_DIM=self.head_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DMODEL=triton.next_power_of_2(self.head_dim),
            BLOCK_DV=triton.next_power_of_2(self.v_head_dim),
            BLOCK_N=self.block_n,
            BLOCK_SPLITS=max(1, triton.next_power_of_2(num_splits)),
            KV_GROUP_NUM=self.kv_group_num,
            HAS_KV_HEADS=self.has_kv_heads,
            IS_CAUSAL=is_causal,
            num_warps=4,
            num_stages=1,
        )

    def __call__(
        self,
        q_extend: torch.Tensor,
        k_extend: torch.Tensor,
        v_extend: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float,
        o_out: torch.Tensor | None = None,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        is_causal: bool = True,
        sliding_window_size: int = -1,
        bf16_dot: bool = False,
    ) -> torch.Tensor:
        if o_out is None:
            o_out = torch.empty(
                (q_extend.shape[0], self.h_q, self.v_head_dim),
                dtype=q_extend.dtype,
                device=q_extend.device,
            )
        bs = qo_indptr.shape[0] - 1
        num_splits = self._num_splits(bs)
        capturing = torch.cuda.is_current_stream_capturing()
        lock_ctx = contextlib.nullcontext() if capturing else self._enqueue_lock
        with lock_ctx:
            att_out, att_max, att_sum = self._partials(
                bs, num_splits, capturing=capturing
            )
            self._run_prefix_kernel(
                bs,
                num_splits,
                att_out,
                att_max,
                att_sum,
                q_extend,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                sm_scale,
                k_scale,
                sliding_window_size=sliding_window_size,
                bf16_dot=bf16_dot,
            )
            self._run_combine_kernel(
                bs,
                num_splits,
                att_out,
                att_max,
                att_sum,
                q_extend,
                k_extend,
                v_extend,
                o_out,
                qo_indptr,
                kv_indptr,
                sm_scale,
                v_scale=v_scale,
                is_causal=is_causal,
            )
        return o_out


def _get_runner(
    max_bs: int,
    h_q: int,
    head_dim: int,
    v_head_dim: int,
    l_ext: int,
    device,
    kv_group_num: int | None = None,
    bs: int = 1,
    att_out_dtype: torch.dtype = torch.float64,
    runner_cache: dict[tuple, GqaWindowVerifyHip] | None = None,
) -> GqaWindowVerifyHip | None:
    block_h, block_n, num_warps = GqaWindowVerifyHip.select_block_config(
        head_dim, bs=bs, kv_group_num=kv_group_num, l_ext=l_ext
    )
    if (
        kv_group_num is not None
        and kv_group_num < h_q
        and kv_group_num % block_h != 0
        and block_h <= kv_group_num
    ):
        # Largest power-of-two divisor keeps every head in the block on one KV head.
        block_h = kv_group_num & -kv_group_num
    alloc_bs = GqaWindowVerifyHip.buffer_max_bs(max_bs, head_dim, bs, kv_group_num)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        # Graph captures allocate exact-sized partials from the active capture
        # pool in _partials(capturing=True), isolated from eager scratch and from
        # graphs captured in distinct pools (shared-pool graphs replay sequentially).
        return GqaWindowVerifyHip(
            0,
            h_q,
            head_dim,
            v_head_dim,
            l_ext,
            device=device,
            block_h=block_h,
            block_n=block_n,
            num_warps=num_warps,
            kv_group_num=kv_group_num,
            att_out_dtype=att_out_dtype,
        )
    if runner_cache is None:
        return GqaWindowVerifyHip(
            alloc_bs,
            h_q,
            head_dim,
            v_head_dim,
            l_ext,
            device=device,
            block_h=block_h,
            block_n=block_n,
            num_warps=num_warps,
            kv_group_num=kv_group_num,
            att_out_dtype=att_out_dtype,
        )
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (
        h_q,
        head_dim,
        v_head_dim,
        l_ext,
        str(device),
        stream_id,
        kv_group_num,
        block_h,
        att_out_dtype,
    )
    runner = runner_cache.get(key)
    if runner is None:
        # Insert a zero-capacity runner first so concurrent callers on the same
        # stream serialize the initial scratch allocation inside grow_buffers
        # instead of speculatively allocating duplicate buffers before setdefault.
        runner = runner_cache.setdefault(
            key,
            GqaWindowVerifyHip(
                0,
                h_q,
                head_dim,
                v_head_dim,
                l_ext,
                device=device,
                block_h=block_h,
                block_n=block_n,
                num_warps=num_warps,
                kv_group_num=kv_group_num,
                att_out_dtype=att_out_dtype,
            ),
        )
    if alloc_bs > runner.max_bs:
        runner.grow_buffers(alloc_bs)
    return runner


def _parse_host_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _parse_host_int(value, *, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool) or isinstance(value, torch.Tensor):
        return None
    if isinstance(value, int):
        return value
    return None


def _round_fp32(value: float) -> float | None:
    try:
        return struct.unpack("!f", struct.pack("!f", value))[0]
    except OverflowError:
        return None


def _parse_host_finite_float(value, *, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, bool) or isinstance(value, torch.Tensor):
        return None
    if isinstance(value, (int, float)):
        try:
            out = float(value)
        except OverflowError:
            return None
        return out if (math.isfinite(out) and abs(out) <= _FP32_MAX) else None
    return None


def can_handle(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask,
    is_causal: bool,
    mask_indptr,
    max_len_extend,
    k_scale=1.0,
    v_scale=1.0,
    sm_scale=None,
    sliding_window_size: int = -1,
    sinks=None,
    logit_cap: float = 0.0,
    xai_temperature_len: int = -1,
    max_bs: int | None = None,
    allow_sliding_window: bool = False,
    bf16_dot: bool = False,
) -> bool:
    """Static shape/dtype/scalar gate (no D2H sync; safe inside HIP graph capture)."""
    del mask_indptr
    if not is_hip():
        return False
    if sinks is not None or custom_mask is not None:
        return False
    is_causal_b = _parse_host_bool(is_causal)
    allow_swa_b = _parse_host_bool(allow_sliding_window)
    bf16_dot_b = _parse_host_bool(bf16_dot)
    if is_causal_b is None or allow_swa_b is None or bf16_dot_b is None:
        return False
    swa_i = _parse_host_int(sliding_window_size, default=-1)
    xai_i = _parse_host_int(xai_temperature_len, default=-1)
    max_bs_i = None if max_bs is None else _parse_host_int(max_bs)
    if swa_i is None or xai_i is None or (max_bs is not None and max_bs_i is None):
        return False
    logit_cap_f = _parse_host_finite_float(logit_cap, default=0.0)
    k_scale_f = _parse_host_finite_float(k_scale, default=1.0)
    v_scale_f = _parse_host_finite_float(v_scale, default=1.0)
    sm_scale_f = None if sm_scale is None else _parse_host_finite_float(sm_scale)
    if (
        logit_cap_f is None
        or k_scale_f is None
        or v_scale_f is None
        or (sm_scale is not None and sm_scale_f is None)
    ):
        return False
    if swa_i > _INT32_MAX or xai_i > _INT32_MAX:
        return False
    if max_bs_i is not None and (max_bs_i < 1 or max_bs_i > _INT32_MAX):
        return False
    has_window = swa_i > 0
    if has_window and not allow_swa_b:
        return False
    if logit_cap_f > 0.0 or xai_i > 0:
        return False
    if (
        q_extend.dim() != 3
        or k_extend.dim() != 3
        or v_extend.dim() != 3
        or o_extend.dim() != 3
        or k_buffer.dim() != 3
        or v_buffer.dim() != 3
        or qo_indptr.dim() != 1
        or kv_indptr.dim() != 1
        or kv_indices.dim() != 1
    ):
        return False
    device = q_extend.device
    if device.type != "cuda":
        return False
    device_index = torch.cuda.current_device() if device.index is None else device.index
    if not _is_gfx950_device(device_index):
        return False
    if any(
        t.device != device
        for t in (
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
        )
    ):
        return False
    if q_extend.dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        k_extend.dtype != q_extend.dtype
        or v_extend.dtype != q_extend.dtype
        or o_extend.dtype != q_extend.dtype
    ):
        return False
    if (
        k_buffer.dtype not in (q_extend.dtype, torch.float8_e4m3fn)
        or v_buffer.dtype != k_buffer.dtype
    ):
        return False
    if k_buffer.dtype == torch.float8_e4m3fn and not bf16_dot_b:
        return False
    if k_buffer.dtype != torch.float8_e4m3fn and v_scale_f != 1.0:
        return False
    if (
        qo_indptr.dtype not in (torch.int32, torch.int64)
        or kv_indptr.dtype not in (torch.int32, torch.int64)
        or kv_indices.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        q_extend.stride(-1) != 1
        or o_extend.stride(-1) != 1
        or k_buffer.stride(-1) != 1
        or v_buffer.stride(-1) != 1
    ):
        return False
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    v_head_dim = v_extend.shape[2]
    # Restrict to validated gfx950 tile configs whose shared memory fits in 160 KB LDS.
    if h_q <= 0 or h_kv <= 0 or head_dim != v_head_dim or head_dim not in _BLOCK_CONFIG:
        return False
    eff_sm_scale = (
        1.0 / (head_dim**0.5)
        if (sm_scale_f is None or sm_scale_f == 0.0)
        else sm_scale_f
    )
    sm_f32 = _round_fp32(eff_sm_scale)
    ks_f32 = _round_fp32(k_scale_f)
    if sm_f32 is None or ks_f32 is None:
        return False
    prod_f32 = _round_fp32(sm_f32 * ks_f32)
    if prod_f32 is None or not math.isfinite(prod_f32):
        return False
    if h_q % h_kv != 0 or v_extend.shape[1] != h_kv:
        return False
    kv_group_num = h_q // h_kv
    if h_kv > 1 and kv_group_num != 1 and (kv_group_num & 1) != 0:
        return False
    if k_buffer.shape[0] <= 0 or v_buffer.shape[0] != k_buffer.shape[0]:
        return False
    if k_buffer.shape[1] != h_kv or v_buffer.shape[1] != h_kv:
        return False
    if k_extend.shape[0] != q_extend.shape[0] or v_extend.shape[0] != q_extend.shape[0]:
        return False
    if k_extend.shape[2] != head_dim or k_buffer.shape[2] != head_dim:
        return False
    if v_buffer.shape[2] != v_head_dim or head_dim < v_head_dim:
        return False
    if o_extend.shape != (q_extend.shape[0], h_q, v_head_dim):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs < 1 or kv_indptr.shape[0] != bs + 1:
        return False
    if kv_indices.numel() == 0 or kv_indices.numel() > _INT32_MAX:
        return False
    mle = _parse_host_int(max_len_extend)
    if mle is None or mle < 1 or mle > MAX_EXTEND_LEN or q_extend.shape[0] != bs * mle:
        return False
    if has_window and swa_i < mle:
        return False
    return True


def _unit_stride_last(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def verify_gqa_window_hip_fwd(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask,
    is_causal: bool,
    mask_indptr,
    max_len_extend,
    k_scale,
    v_scale,
    sm_scale: float | None = None,
    logit_cap: float = 0.0,
    skip_prefix_custom_mask: bool = True,
    sliding_window_size: int = -1,
    sinks=None,
    window_kv_offsets=None,
    xai_temperature_len: int = -1,
    max_bs: int | None = None,
    allow_sliding_window: bool = True,
    bf16_dot: bool = False,
    runner_cache: dict[tuple, GqaWindowVerifyHip] | None = None,
) -> bool:
    """Drop-in grouped-head split-KV verify for ROCm gfx950 GQA DSpark drafts."""
    del skip_prefix_custom_mask, window_kv_offsets
    if not can_handle(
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
        k_scale=k_scale,
        v_scale=v_scale,
        sm_scale=sm_scale,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        max_bs=max_bs,
        allow_sliding_window=allow_sliding_window,
        bf16_dot=bf16_dot,
    ):
        return False

    bs = qo_indptr.shape[0] - 1
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    head_dim = q_extend.shape[2]
    v_head_dim = v_extend.shape[2]
    l_ext = _parse_host_int(max_len_extend)
    assert l_ext is not None
    kv_group_num = h_q // h_kv

    k_scale_f = _parse_host_finite_float(k_scale, default=1.0)
    v_scale_f = _parse_host_finite_float(v_scale, default=1.0)
    sm_scale_f = None if sm_scale is None else _parse_host_finite_float(sm_scale)
    assert k_scale_f is not None and v_scale_f is not None
    # Match extend_attention_fwd (`sm_scale = sm_scale or 1.0 / sqrt(D)`).
    if sm_scale_f is None or sm_scale_f == 0.0:
        sm_scale_f = 1.0 / (head_dim**0.5)

    swa_i = _parse_host_int(sliding_window_size, default=-1)
    assert swa_i is not None
    windowed = swa_i > 0

    with torch.cuda.device(q_extend.device):
        # Size eager scratch from observed live batch size rather than pool
        # capacity (max_bs), growing on demand as larger batches arrive.
        runner = _get_runner(
            bs,
            h_q,
            head_dim,
            v_head_dim,
            l_ext,
            q_extend.device,
            kv_group_num,
            bs=bs,
            att_out_dtype=(torch.float64),
            runner_cache=runner_cache,
        )
        if runner is None:
            return False
        runner(
            q_extend,
            _unit_stride_last(k_extend),
            _unit_stride_last(v_extend),
            k_buffer,
            v_buffer,
            _unit_stride_last(qo_indptr),
            _unit_stride_last(kv_indptr),
            _unit_stride_last(kv_indices),
            sm_scale_f,
            o_out=o_extend,
            k_scale=k_scale_f,
            v_scale=v_scale_f,
            is_causal=is_causal,
            sliding_window_size=swa_i if windowed else -1,
            bf16_dot=bf16_dot,
        )
    return True
