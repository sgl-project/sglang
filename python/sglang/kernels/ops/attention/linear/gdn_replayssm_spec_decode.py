# SPDX-License-Identifier: Apache-2.0
"""ReplaySSM speculative-decode verify kernel for GDN (Gated DeltaNet).

Ported from the vLLM ReplaySSM reference implementation
(github.com/Johnny-Liou/ReplaySSM, commit ``3c85112``,
``vllm/model_executor/layers/fla/ops/gdn_replayssm_spec_decode.py``) and the Dao
AI Lab ReplaySSM blog (dao-lab.ai/blog/2026/replayssm). Part B of SGLang RFC
#28511.

Adapted to SGLang's GDN verify path: the recurrent intermediate-state snapshot
(full ``[V, K]`` state written per draft token to ``intermediate_ssm``) is
replaced by a per-slot **circular cache** of the last ``L`` committed steps'
``(d, k, g)`` records plus a frozen checkpoint ``h0``. The verify output for the
whole draft window is reconstructed *output-only* (never materialising the state)
via the chunked delta-rule ``(I + A)^{-1}`` UT-transform, and the full state is
flushed back only every ``L`` committed tokens. Rejected drafts roll back by a
pointer move on the cursors -- no state write-back.

Compact materialization keeps the update vector and normalized key as high/low
activation-dtype parts. The commit kernel reconstructs both parts before the
update reaches the recurrent checkpoint, while the scalar decay stays fp32.
For output reconstruction, a fp32 checkpoint keeps the pre-existing fp32/TF32
dot operands; a 16-bit checkpoint uses the activation tensor-core path plus the
normalized-key residual terms. ``DOT_PRECISION`` remains selectable for
ablations.

Differences from the vLLM reference:
  * SGLang passes **split** ``q`` / ``k`` / ``v`` tensors (already split + post
    causal-conv1d in the GDN backend) rather than a packed ``mixed_qkv``.
  * State / cache layouts and ``(I + A)^{-1}`` math are unchanged
    (SGLang ``ssm_states`` is ``[slots, HV, V, K]`` with ``K`` contiguous, which
    matches the reference checkpoint exactly).

Linear-chain only: the intra-window interaction uses a strictly-lower causal
mask, so this kernel is valid only for linear draft chains
(``speculative_eagle_topk <= 1``, i.e. MTP / frozen-KV-MTP). Tree verify
(topk > 1), KDA, and NPU/CPU fall back to the recurrent verify kernel.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.attention.fla.utils import is_tf32_supported
from sglang.srt.utils import is_gfx95_supported

_IS_GFX95 = is_gfx95_supported()


# The bit-identical tiled compact commit, for the shapes it supports.
_TILED_COMMIT_BV = 32
_TILED_COMMIT_HEADS_PER_PROGRAM = 4
_TILED_COMMIT_STAGES = 2
_TILED_COMMIT_WARPS = 1
# Checked and timed with this ring only; the single-warp program spills larger rings.
_TILED_COMMIT_RING = 16
# Each single-warp program folds its heads in series; with fewer programs per SM than
# this (small batches, few heads per rank) the stock commit is faster. The stock kernel
# built with the track snapshot is heavier, so with track rows the bound is lower.
_TILED_COMMIT_MIN_PROGRAMS_PER_SM = 16
_TILED_COMMIT_MIN_PROGRAMS_PER_SM_TRACK = 4


@functools.lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=8)
def _bitwise_checked_arch(device_index: int) -> bool:
    # Checked bit for bit against the stock commit on SM 10.x only; tl.dot lowers per arch.
    return torch.cuda.get_device_capability(device_index)[0] == 10


def _use_tiled_commit(
    checkpoint_state, d_cache, k_cache, H, HV, V, K, B, has_track
) -> bool:
    min_programs_per_sm = (
        _TILED_COMMIT_MIN_PROGRAMS_PER_SM_TRACK
        if has_track
        else _TILED_COMMIT_MIN_PROGRAMS_PER_SM
    )
    return (
        # FP32 state keeps the stock commit (the tiled fold differs there by an ULP).
        checkpoint_state.dtype in (torch.bfloat16, torch.float16)
        and d_cache.is_cuda
        and torch.version.hip is None
        and _bitwise_checked_arch(d_cache.device.index)
        # The stock no-track fold is an FMA only through Triton's FP fusion.
        and triton.knobs.language.default_fp_fusion
        and d_cache.shape[-2] == _TILED_COMMIT_RING
        and d_cache.dtype in (torch.bfloat16, torch.float16)
        and k_cache.dtype == d_cache.dtype
        and K >= 16
        and K == triton.next_power_of_2(K)
        and V % _TILED_COMMIT_BV == 0
        and HV % H == 0
        and HV % _TILED_COMMIT_HEADS_PER_PROGRAM == 0
        and (V // _TILED_COMMIT_BV)
        * B
        * (checkpoint_state.shape[0] * HV // _TILED_COMMIT_HEADS_PER_PROGRAM)
        >= min_programs_per_sm * _sm_count(d_cache.device.index)
    )


@triton.jit
def gdn_replayssm_spec_circular_kernel(
    q,  # [total_tokens, H, K]
    k,  # [total_tokens, H, K]
    v,  # [total_tokens, HV, V]
    a,  # [total_tokens, HV]
    b,  # [total_tokens, HV]
    A_log,  # [HV] fp32
    dt_bias,  # [HV] fp32
    o,  # [total_tokens, HV, V]  preallocated output
    h0,  # [num_slots, HV, V, K]  checkpoint (read-only in verify)
    d_cache,  # [num_slots, HV, L, V]  chunked deltas (output reconstruction only)
    k_cache,  # [num_slots, H, L, K]  L2-normalized keys (output reconstruction only)
    g_cache,  # [num_slots, HV, L]  fp32
    rawv_cache,  # exact raw v or compact D low part
    rawk_cache,  # exact raw k or normalized-K low part
    beta_cache,  # fp32 beta for exact replay
    query_start_loc,  # [B+1] int  packed cu_seqlens
    ssm_state_indices,  # [B] int  physical block per request
    replay_indices,  # [B] int ring row: the request row, or its request sub-pool unit
    write_pos,  # [num_replay_slots] int32
    cache_base,  # [num_replay_slots] int32
    is_flush_flags,  # [num_replay_slots] int8
    scale,
    stride_q_t: tl.constexpr,  # per-token stride of q (= H*K)
    stride_k_t: tl.constexpr,  # per-token stride of k (= H*K)
    stride_v_t: tl.constexpr,  # per-token stride of v (= HV*V)
    stride_a_t: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_o_t: tl.constexpr,  # per-token stride of o (= HV*V)
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    STATE_FP32: tl.constexpr,
    STORE_EXACT_RAW: tl.constexpr,
    STORE_D_RESIDUAL: tl.constexpr,
    STORE_K_RESIDUAL: tl.constexpr,
    IS_FLUSH: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    # Element strides between the replay rows of each cursor: 1 when the
    # cursors are their own arrays, a whole entry when they sit in one.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
    SKIP_PREFOLD_WIDTH: tl.constexpr = 0,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    o_v = i_v * BV + tl.arange(0, BV)
    o_s = tl.arange(0, BS)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V

    # --- per-request packed window ---
    bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
    spec_len = eos - bos  # full window length
    # Clamp the token index for padding lanes (o_s >= spec_len, which exist when
    # BS = max(bs_min, npow2(max_spec_len)) > spec_len) so masked loads/stores
    # never form out-of-bounds token addresses into the packed varlen buffers.
    # mask_s still zeroes the *values* of those lanes, so this is numerically a
    # no-op -- it only keeps the computed pointers in-bounds.
    mask_s = o_s < spec_len
    o_s_safe = tl.where(mask_s, o_s, 0)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)

    # output pointer (packed): token (bos + o_s), value-head i_hv, dim o_v
    p_o = o + (bos + o_s_safe[:, None]) * stride_o_t + i_hv * V + o_v[None, :]

    if IS_FLUSH:
        if state_idx <= NULL_BLOCK_ID:
            return
        b_is_flush = tl.load(is_flush_flags + replay_idx * STRIDE_FL) != 0
        if not b_is_flush:
            return
    else:
        if state_idx <= NULL_BLOCK_ID:
            full_mask = (o_s < spec_len)[:, None] & mask_v[None, :]
            tl.store(
                p_o,
                tl.zeros([BS, BV], dtype=tl.float32).to(p_o.dtype.element_ty),
                mask=full_mask,
            )
            return
        b_is_flush = tl.load(is_flush_flags + replay_idx * STRIDE_FL) != 0
        if b_is_flush:
            return

    b_write_pos = tl.load(write_pos + replay_idx * STRIDE_WP).to(tl.int64)
    b_cache_base = tl.load(cache_base + replay_idx * STRIDE_CB).to(tl.int32)

    out_mask = mask_s[:, None] & mask_v[None, :]

    b_wp_i = b_write_pos.to(tl.int32)
    if SKIP_PREFOLD_WIDTH > 0 and not IS_FLUSH:
        PREFOLD_THRESH: tl.constexpr = MAX_CACHE_LEN - 2 * SKIP_PREFOLD_WIDTH + 1
        if (b_wp_i >= PREFOLD_THRESH) & (b_wp_i + SKIP_PREFOLD_WIDTH <= MAX_CACHE_LEN):
            return
    cache_valid = o_c < b_write_pos
    # A row folded at its last commit has no committed history to replay; its
    # history terms would add exact zeros, so they are skipped.
    has_history = b_write_pos > 0

    # CIRCULAR physical slots (addresses only; masks/cumsums stay logical).
    phys_c = (b_cache_base + o_c) & (MAX_CACHE_LEN - 1)  # [BC] history
    phys_spec = (b_cache_base + b_wp_i + o_s) & (MAX_CACHE_LEN - 1)  # [BS] spec

    # ------------------------------------------------------------------
    # Block 0: gates / beta / local cumsum.
    # ------------------------------------------------------------------
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    a_s = tl.load(a + (bos + o_s_safe) * stride_a_t + i_hv, mask=mask_s, other=0.0).to(
        tl.float32
    )
    b_s = tl.load(b + (bos + o_s_safe) * stride_b_t + i_hv, mask=mask_s, other=0.0).to(
        tl.float32
    )
    x = a_s + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_s = tl.where(mask_s, -tl.exp(A_log_val) * softplus_x, 0.0)
    # Explicit sigmoid expression (NOT tl.sigmoid): bitwise clone of
    # fused_sigmoid_gating_delta_rule_update_kernel's beta so the fp32 value
    # stored to beta_cache is exactly what the recurrent baseline would compute.
    beta_s = tl.where(mask_s, 1.0 / (1.0 + tl.exp(-b_s)), 0.0)
    G_s = tl.cumsum(g_s, axis=0)
    expG_s = tl.exp(G_s)

    if USE_QK_L2NORM_IN_KERNEL:
        qnorm_acc = tl.zeros([BS], dtype=tl.float32)
        knorm_acc = tl.zeros([BS], dtype=tl.float32)
        for kk in range(NK):
            o_kt = kk * BKT + tl.arange(0, BKT)
            mask_kt = o_kt < K
            ld = mask_s[:, None] & mask_kt[None, :]
            qn = tl.load(
                q + (bos + o_s_safe[:, None]) * stride_q_t + i_h * K + o_kt[None, :],
                mask=ld,
                other=0.0,
            ).to(tl.float32)
            knn = tl.load(
                k + (bos + o_s_safe[:, None]) * stride_k_t + i_h * K + o_kt[None, :],
                mask=ld,
                other=0.0,
            ).to(tl.float32)
            qnorm_acc += tl.sum(qn * qn, axis=1)
            knorm_acc += tl.sum(knn * knn, axis=1)
        q_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(qnorm_acc + 1e-6), 0.0)
        k_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(knorm_acc + 1e-6), 0.0)
    else:
        q_rnorm = tl.where(mask_s, 1.0, 0.0)
        k_rnorm = tl.where(mask_s, 1.0, 0.0)

    # ------------------------------------------------------------------
    # K-Tiled Fused Projection and Intra-Spec Matrices (+ flush)
    # ------------------------------------------------------------------
    hw_q = tl.zeros([BV, BS], dtype=tl.float32)
    hw_k = tl.zeros([BV, BS], dtype=tl.float32)
    if not IS_FLUSH:
        scores_q = tl.zeros([BC, BS], dtype=tl.float32)
        scores_k = tl.zeros([BC, BS], dtype=tl.float32)
    kk_mat = tl.zeros([BS, BS], dtype=tl.float32)
    kq_mat = tl.zeros([BS, BS], dtype=tl.float32)

    write_k = (i_v == 0) and (i_hv == i_h * (HV // H))

    for kk in range(NK):
        o_kt = kk * BKT + tl.arange(0, BKT)
        mask_kt = o_kt < K
        # NOTE: do NOT mask the token (o_s) dimension on these loads. With the
        # o_s_safe clamp the padding-row addresses are in-bounds (they read
        # token `bos`), and `q_rnorm`/`k_rnorm` are already 0 on padding rows
        # (line above), so the multiply below zeroes them. Masking the token
        # dimension here instead leaves the tl.dot shared-memory staging of the
        # padding rows uninitialised -- on this Triton/MMA path that stale
        # staging leaks into the *valid* output columns (manifests at
        # spec_len=2). Loading the full (token-unmasked) tile keeps staging
        # fully written; the result is numerically identical.
        q_tile = tl.load(
            q + (bos + o_s_safe[:, None]) * stride_q_t + i_h * K + o_kt[None, :],
            mask=mask_kt[None, :],
            other=0.0,
        ).to(tl.float32)
        k_tile = tl.load(
            k + (bos + o_s_safe[:, None]) * stride_k_t + i_h * K + o_kt[None, :],
            mask=mask_kt[None, :],
            other=0.0,
        ).to(tl.float32)
        k_raw_tile = k_tile
        q_precise = q_tile * (q_rnorm * scale)[:, None]
        k_precise = k_tile * k_rnorm[:, None]
        k_store_tile = k_precise.to(k_cache.dtype.element_ty)
        k_residual_tile = (k_precise - k_store_tile.to(tl.float32)).to(
            k.dtype.element_ty
        )
        if STATE_FP32:
            # Do not lower the fp32-checkpoint output path to activation dtype.
            q_tile = q_precise
            k_tile = k_precise
        else:
            q_tile = q_precise.to(q.dtype.element_ty)
            k_tile = k_store_tile

        p_h0 = (
            h0
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[:, None] * K
            + o_kt[None, :]
        )
        sc_tile = tl.load(p_h0, mask=mask_v[:, None] & mask_kt[None, :], other=0.0)

        qT = tl.trans(q_tile)
        kT = tl.trans(k_tile)
        kk_mat += tl.dot(k_tile, kT, input_precision=DOT_PRECISION)
        kq_mat += tl.dot(k_tile, qT, input_precision=DOT_PRECISION)
        if STORE_K_RESIDUAL and not STATE_FP32:
            k_residual_T = tl.trans(k_residual_tile)
            kk_mat += tl.dot(k_tile, k_residual_T, input_precision=DOT_PRECISION)
            kk_mat += tl.dot(k_residual_tile, kT, input_precision=DOT_PRECISION)
            kk_mat += tl.dot(
                k_residual_tile, k_residual_T, input_precision=DOT_PRECISION
            )
            kq_mat += tl.dot(k_residual_tile, qT, input_precision=DOT_PRECISION)

        # Checkpoint projection. On flush steps the exact-fold kernel (launched
        # first) has already folded the committed history into h0, so this is
        # the whole non-window contribution and no d-fold happens here anymore.
        if STATE_FP32:
            sc_tile = sc_tile.to(tl.float32)
            hw_q += tl.dot(sc_tile, qT, input_precision=DOT_PRECISION)
            hw_k += tl.dot(sc_tile, kT, input_precision=DOT_PRECISION)
        else:
            sc_tile = sc_tile.to(k_tile.dtype)
            hw_q += tl.dot(sc_tile, qT)
            hw_k += tl.dot(sc_tile, kT)
            if STORE_K_RESIDUAL:
                hw_k += tl.dot(sc_tile, k_residual_T)

        if not IS_FLUSH:
            if has_history:
                # cached-key history load -> phys_c (output reconstruction only)
                p_k = k_cache + (
                    replay_idx * stride_k_slot
                    + (i_h * MAX_CACHE_LEN + phys_c[:, None]) * K
                    + o_kt[None, :]
                )
                khist_tile = tl.load(
                    p_k, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
                )
                if STATE_FP32:
                    khist_tile = khist_tile.to(tl.float32)
                else:
                    khist_tile = khist_tile.to(k_cache.dtype.element_ty)
                scores_q += tl.dot(khist_tile, qT, input_precision=DOT_PRECISION)
                scores_k += tl.dot(khist_tile, kT, input_precision=DOT_PRECISION)

        if write_k:
            spec_kt_mask = (
                mask_s[:, None]
                & mask_kt[None, :]
                & ((b_write_pos + o_s[:, None]) < MAX_CACHE_LEN)
            )
            if STORE_EXACT_RAW or STORE_K_RESIDUAL:
                p_cur_rawk = rawk_cache + (
                    replay_idx * stride_rawk_slot
                    + (i_h * MAX_CACHE_LEN + phys_spec[:, None]) * K
                    + o_kt[None, :]
                )
                if STORE_EXACT_RAW:
                    tl.store(
                        p_cur_rawk,
                        k_raw_tile.to(p_cur_rawk.dtype.element_ty),
                        mask=spec_kt_mask,
                    )
                else:
                    tl.store(p_cur_rawk, k_residual_tile, mask=spec_kt_mask)
            # normalized spec key store -> phys_spec (circular)
            p_cur_k = k_cache + (
                replay_idx * stride_k_slot
                + (i_h * MAX_CACHE_LEN + phys_spec[:, None]) * K
                + o_kt[None, :]
            )
            tl.store(
                p_cur_k,
                k_store_tile,
                mask=spec_kt_mask,
            )

    if not IS_FLUSH:
        if has_history:
            # Committed-history replay decay from cached g (history loads ->
            # phys_c). Output reconstruction only; built after the K loop so
            # its tiles are not live across it. On flush steps the history is
            # folded into the checkpoint by the exact-fold kernel (launched
            # first), so none of this is needed there.
            p_g_main = (
                g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c
            )
            b_g_all = tl.load(p_g_main, mask=cache_valid, other=0.0).to(tl.float32)
            b_g_prefix = tl.cumsum(b_g_all, axis=0)
            b_g_total = tl.sum(b_g_all, axis=0)
            b_replay_decay = tl.where(cache_valid, tl.exp(b_g_total - b_g_prefix), 0.0)
            b_total_decay = tl.exp(b_g_total)

            p_d_main = d_cache + (
                replay_idx * stride_d_slot
                + (i_hv * MAX_CACHE_LEN + phys_c[None, :]) * V
                + o_v[:, None]
            )
            b_d_all = tl.load(
                p_d_main, mask=mask_v[:, None] & cache_valid[None, :], other=0.0
            ).to(tl.float32)
            b_d_scaled_fp32 = b_d_all * b_replay_decay[None, :]
            if STATE_FP32:
                # Preserve the pre-existing fp32-checkpoint path: these dots
                # use fp32 operands with DOT_PRECISION (TF32 by default).
                b_d_scaled = b_d_scaled_fp32
            else:
                b_d_scaled = b_d_scaled_fp32.to(d_cache.dtype.element_ty)
            hw_q = b_total_decay * hw_q + tl.dot(
                b_d_scaled,
                scores_q.to(b_d_scaled.dtype),
                input_precision=DOT_PRECISION,
            )
            hw_k = b_total_decay * hw_k + tl.dot(
                b_d_scaled,
                scores_k.to(b_d_scaled.dtype),
                input_precision=DOT_PRECISION,
            )

    # ------------------------------------------------------------------
    # strictly-lower A and T = (I + A)^{-1}.
    # Position i depends only on positions <= i. The causal terms below are
    # selected, not multiplied by zero, so a non-finite later (rejected) draft
    # cannot reach an earlier position's output or ring record. A select
    # around a product would split its fused multiply-add, so the updates use
    # tl.fma and the T reduction masks an operand instead.
    # ------------------------------------------------------------------
    lower = (o_s[:, None] > o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
    diff_ij = G_s[:, None] - G_s[None, :]
    A_mat = tl.where(lower, beta_s[:, None] * tl.exp(diff_ij) * kk_mat, 0.0)

    b_Ai = -A_mat
    for ii in range(2, BS):
        row = tl.sum(tl.where((o_s == ii)[:, None], -A_mat, 0.0), axis=0)
        row = tl.where(o_s < ii, row, 0.0)
        row = row + tl.sum(
            row[:, None] * tl.where((o_s < ii)[:, None], b_Ai, 0.0), axis=0
        )
        b_Ai = tl.where((o_s == ii)[:, None], row, b_Ai)
    T_mat = b_Ai + (o_s[:, None] == o_s[None, :]).to(tl.float32)

    # ------------------------------------------------------------------
    # R and D_spec = R @ T^T.
    # ------------------------------------------------------------------
    p_v = v + (bos + o_s_safe[None, :]) * stride_v_t + i_hv * V + o_v[:, None]
    v_tile = tl.load(p_v, mask=mask_v[:, None] & mask_s[None, :], other=0.0).to(
        tl.float32
    )
    R_mat = beta_s[None, :] * (v_tile - expG_s[None, :] * hw_k)
    D_spec = tl.zeros([BV, BS], dtype=tl.float32)
    for j in tl.static_range(BS):
        Rj = tl.sum(tl.where((o_s == j)[None, :], R_mat, 0.0), axis=1)
        Tj = tl.sum(tl.where((o_s == j)[None, :], T_mat, 0.0), axis=1)
        D_spec = tl.where(
            (o_s >= j)[None, :], tl.fma(Rj[:, None], Tj[None, :], D_spec), D_spec
        )

    # ------------------------------------------------------------------
    # outputs.
    # ------------------------------------------------------------------
    causalF = (o_s[:, None] <= o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
    diff_ji = G_s[None, :] - G_s[:, None]
    F_mat = tl.where(causalF, tl.exp(diff_ji) * kq_mat, 0.0)
    DF = tl.zeros([BV, BS], dtype=tl.float32)
    for j in tl.static_range(BS):
        Dj = tl.sum(tl.where((o_s == j)[None, :], D_spec, 0.0), axis=1)
        Fj = tl.sum(tl.where((o_s == j)[:, None], F_mat, 0.0), axis=0)
        DF = tl.where((o_s >= j)[None, :], tl.fma(Dj[:, None], Fj[None, :], DF), DF)
    O_tile = expG_s[None, :] * hw_q + DF

    tl.store(p_o, tl.trans(O_tile).to(p_o.dtype.element_ty), mask=out_mask)

    # ------------------------------------------------------------------
    # write speculative d / raw-v / g / beta at circular positions (phys_spec).
    # ------------------------------------------------------------------
    spec_pos = b_write_pos + o_s
    spec_store_mask = mask_s & (spec_pos < MAX_CACHE_LEN)
    p_cur_d = d_cache + (
        replay_idx * stride_d_slot
        + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
        + o_v[:, None]
    )
    d_hi = D_spec.to(p_cur_d.dtype.element_ty)
    tl.store(
        p_cur_d,
        d_hi,
        mask=mask_v[:, None] & spec_store_mask[None, :],
    )
    if STORE_EXACT_RAW or STORE_D_RESIDUAL:
        p_cur_v = rawv_cache + (
            replay_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
            + o_v[:, None]
        )
        if STORE_EXACT_RAW:
            tl.store(
                p_cur_v,
                v_tile.to(p_cur_v.dtype.element_ty),
                mask=mask_v[:, None] & spec_store_mask[None, :],
            )
        else:
            tl.store(
                p_cur_v,
                (D_spec - d_hi.to(tl.float32)).to(p_cur_v.dtype.element_ty),
                mask=mask_v[:, None] & spec_store_mask[None, :],
            )
    if i_v == 0:
        p_cur_g = (
            g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_spec
        )
        tl.store(p_cur_g, g_s, mask=spec_store_mask)
        if STORE_EXACT_RAW:
            p_cur_beta = (
                beta_cache
                + replay_idx * stride_beta_slot
                + i_hv * MAX_CACHE_LEN
                + phys_spec
            )
            tl.store(p_cur_beta, beta_s, mask=spec_store_mask)


@triton.jit
def gdn_replayssm_exact_fold_kernel(
    h0,  # [num_slots, HV, V, K]  fp32 checkpoint (in-place)
    rawv_cache,  # [num_slots, HV, L, V]  raw v
    rawk_cache,  # [num_slots, H, L, K]  raw pre-norm k
    g_cache,  # [num_slots, HV, L]  fp32
    beta_cache,  # [num_slots, HV, L]  fp32
    ssm_state_indices,  # [B] int  physical block per request
    replay_indices,  # [B] int ring row: the request row, or its request sub-pool unit
    write_pos,
    cache_base,
    is_flush_flags,
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    # Element strides between the replay rows of each cursor: 1 when the
    # cursors are their own arrays, a whole entry when they sit in one.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
):
    """Closed-loop exact fold: sequentially replay the committed ring window
    into the fp32 checkpoint on flush rows.

    BITWISE CLONE of ``fused_sigmoid_gating_delta_rule_update_kernel``'s state
    recurrence (fused_sigmoid_gating_recurrent.py) -- same [BK, BV] register
    tile with the K axis as rows, same 1-D full-K reductions, the same
    division-form L2 norm with eps inside the sqrt, and the same
    decay -> delta -> rank-1-update op order. Given identical inputs the
    committed state matches the recurrent baseline bit-for-bit, which is the
    whole point: do NOT "optimize" this into tl.dot / reciprocal-multiply /
    reordered expressions, and keep the launch config (BV=32, num_warps=1)
    identical to the recurrent kernel so the reduction trees agree.

    Replaces the previous open-loop d-fold, whose per-flush error (chunked
    (I+A)^{-1} cancellation + d-storage quantization) fed forward across
    flushes undamped and grew with generation length.
    """
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    if tl.load(is_flush_flags + replay_idx * STRIDE_FL) == 0:
        return
    b_write_pos = tl.load(write_pos + replay_idx * STRIDE_WP).to(tl.int32)
    if b_write_pos <= 0:
        return
    b_cache_base = tl.load(cache_base + replay_idx * STRIDE_CB).to(tl.int32)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # [BK, BV] tile, K rows / V columns -- the recurrent kernel's layout
    # (memory offset v * K + k, K contiguous).
    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for t in range(0, b_write_pos):
        phys = ((b_cache_base + t) & (MAX_CACHE_LEN - 1)).to(tl.int64)
        b_k = tl.load(
            rawk_cache
            + replay_idx * stride_rawk_slot
            + (i_h * MAX_CACHE_LEN + phys) * K
            + o_k,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        b_v = tl.load(
            rawv_cache
            + replay_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys) * V
            + o_v,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
        b_g = tl.load(
            g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)
        b_beta = tl.load(
            beta_cache + replay_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)

        # --- verbatim recurrent update (see the clone note above) ---
        if USE_QK_L2NORM_IN_KERNEL:
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

    tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


@triton.jit
def gdn_replayssm_compact_commit_kernel(
    h0,
    d_cache,
    k_cache,
    g_cache,
    d_residual_cache,
    k_residual_cache,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    accept_lens,
    mamba_track_indices,
    mamba_steps_to_track,
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_d_residual_slot: tl.constexpr,
    stride_k_residual_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_d_layer: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_d_residual_layer: tl.constexpr,
    stride_k_residual_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    # Element strides between the replay rows of each cursor: 1 when the
    # cursors are their own arrays, a whole entry when they sit in one.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
):
    """Materialize the checkpoint directly from compact ReplaySSM D/K/G."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hvl = tl.program_id(2)
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_history = tl.load(write_pos + replay_idx * STRIDE_WP).to(tl.int32)
    fold_active = tl.load(is_flush_flags + replay_idx * STRIDE_FL) != 0
    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
        has_track = (track_idx > NULL_BLOCK_ID) & (track_step >= 0)
        n_accepted = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
        track_len = n_history - n_accepted + track_step + 1
    else:
        track_idx = NULL_BLOCK_ID
        has_track = False
        track_len = 0
    if (not fold_active) and (not has_track):
        return

    h0 += i_layer * stride_state_layer
    d_cache += i_layer * stride_d_layer
    k_cache += i_layer * stride_k_layer
    g_cache += i_layer * stride_g_layer
    d_residual_cache += i_layer * stride_d_residual_layer
    k_residual_cache += i_layer * stride_k_residual_layer
    base = tl.load(cache_base + replay_idx * STRIDE_CB).to(tl.int32)
    o_t = tl.arange(0, MAX_CACHE_LEN)
    # Read only the committed history. Rejected drafts past it are never
    # loaded: a zero decay cannot cancel a non-finite record.
    history_mask = o_t < n_history
    phys = (base + o_t) & (MAX_CACHE_LEN - 1)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    old_state = tl.load(p_h0, mask=mask_v[None, :], other=0.0).to(tl.float32)
    keys = tl.load(
        k_cache
        + replay_idx * stride_k_slot
        + (i_h * MAX_CACHE_LEN + phys[:, None]) * K
        + o_k[None, :],
        mask=history_mask[:, None],
        other=0.0,
    )
    if HAS_RESIDUAL:
        key_residual = tl.load(
            k_residual_cache
            + replay_idx * stride_k_residual_slot
            + (i_h * MAX_CACHE_LEN + phys[:, None]) * K
            + o_k[None, :],
            mask=history_mask[:, None],
            other=0.0,
        )
    updates = tl.load(
        d_cache
        + replay_idx * stride_d_slot
        + (i_hv * MAX_CACHE_LEN + phys[:, None]) * V
        + o_v[None, :],
        mask=history_mask[:, None] & mask_v[None, :],
        other=0.0,
    ).to(tl.float32)
    if HAS_RESIDUAL:
        updates += tl.load(
            d_residual_cache
            + replay_idx * stride_d_residual_slot
            + (i_hv * MAX_CACHE_LEN + phys[:, None]) * V
            + o_v[None, :],
            mask=history_mask[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
    gates = tl.load(
        g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys,
        mask=history_mask,
        other=0.0,
    ).to(tl.float32)

    if fold_active:
        active_prefix = tl.cumsum(gates, axis=0)
        active_total = tl.sum(gates, axis=0)
        active_decay = tl.where(history_mask, tl.exp(active_total - active_prefix), 0.0)
        active_updates = updates * active_decay[:, None]
        active_hi = active_updates.to(k_cache.dtype.element_ty)
        active_lo = (active_updates - active_hi.to(tl.float32)).to(
            k_cache.dtype.element_ty
        )
        active_delta = tl.dot(tl.trans(keys), active_hi)
        active_delta += tl.dot(tl.trans(keys), active_lo)
        if HAS_RESIDUAL:
            active_delta += tl.dot(tl.trans(key_residual), active_hi)
            active_delta += tl.dot(tl.trans(key_residual), active_lo)
        tl.store(
            p_h0,
            (old_state * tl.exp(active_total) + active_delta).to(p_h0.dtype.element_ty),
            mask=mask_v[None, :],
        )

    if HAS_TRACK:
        if has_track:
            track_mask = o_t < track_len
            track_g = tl.where(track_mask, gates, 0.0)
            track_prefix = tl.cumsum(track_g, axis=0)
            track_total = tl.sum(track_g, axis=0)
            track_decay = tl.where(track_mask, tl.exp(track_total - track_prefix), 0.0)
            track_keys = tl.where(track_mask[:, None], keys, 0.0)
            track_updates = tl.where(track_mask[:, None], updates, 0.0)
            track_updates *= track_decay[:, None]
            track_hi = track_updates.to(k_cache.dtype.element_ty)
            track_lo = (track_updates - track_hi.to(tl.float32)).to(
                k_cache.dtype.element_ty
            )
            track_delta = tl.dot(tl.trans(track_keys), track_hi)
            track_delta += tl.dot(tl.trans(track_keys), track_lo)
            if HAS_RESIDUAL:
                track_key_residual = tl.where(track_mask[:, None], key_residual, 0.0)
                track_delta += tl.dot(tl.trans(track_key_residual), track_hi)
                track_delta += tl.dot(tl.trans(track_key_residual), track_lo)
            tl.store(
                h0
                + track_idx * stride_state_slot
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None],
                (old_state * tl.exp(track_total) + track_delta).to(h0.dtype.element_ty),
                mask=mask_v[None, :],
            )


@triton.jit
def _compact_commit_tile(
    old_state,  # [BV, K] checkpoint tile (h0 dtype)
    dst,  # [BV, K] destination pointers
    gates,  # [MAX_CACHE_LEN] fp32 ring gates in logical order
    o_t,
    n_active,
    phys,
    k_base,
    k_residual_base,
    d_base,
    d_residual_base,
    o_k,
    o_v,
    mask_v,
    K: tl.constexpr,
    V: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    SEPARATE_MUL: tl.constexpr,
):
    """Fold the first ``n_active`` ring records into one checkpoint tile with the
    stock compact-commit math (same dots, order, decay and rounding)."""
    ring = o_t < n_active
    keys = tl.load(
        k_base + phys[:, None] * K + o_k[None, :], mask=ring[:, None], other=0.0
    )
    if HAS_RESIDUAL:
        key_residual = tl.load(
            k_residual_base + phys[:, None] * K + o_k[None, :],
            mask=ring[:, None],
            other=0.0,
        )
    upd_mask = ring[:, None] & mask_v[None, :]
    updates = tl.load(
        d_base + phys[:, None] * V + o_v[None, :], mask=upd_mask, other=0.0
    ).to(tl.float32)
    if HAS_RESIDUAL:
        updates += tl.load(
            d_residual_base + phys[:, None] * V + o_v[None, :],
            mask=upd_mask,
            other=0.0,
        ).to(tl.float32)
    active_g = tl.where(ring, gates, 0.0)
    active_prefix = tl.cumsum(active_g, axis=0)
    active_total = tl.sum(active_g, axis=0)
    active_decay = tl.where(ring, tl.exp(active_total - active_prefix), 0.0)
    active_updates = updates * active_decay[:, None]
    active_hi = active_updates.to(keys.dtype)
    active_lo = (active_updates - active_hi.to(tl.float32)).to(keys.dtype)
    # [BV, K] = D^T K: the stock dots with the operands swapped (same products, same
    # k16 accumulation order), so the tile comes out in the checkpoint's row layout.
    active_delta = tl.dot(tl.trans(active_hi), keys)
    active_delta += tl.dot(tl.trans(active_lo), keys)
    if HAS_RESIDUAL:
        active_delta += tl.dot(tl.trans(active_hi), key_residual)
        active_delta += tl.dot(tl.trans(active_lo), key_residual)
    # As in the stock kernel: HAS_TRACK rounds the product separately; no-track
    # contracts the fold's product/add.
    if SEPARATE_MUL:
        combined = (
            mul_rn_f32(
                old_state.to(tl.float32),
                tl.zeros_like(active_delta) + tl.exp(active_total),
            )
            + active_delta
        )
    else:
        combined = tl.fma(old_state.to(tl.float32), tl.exp(active_total), active_delta)
    tl.store(dst, combined.to(dst.dtype.element_ty), mask=mask_v[:, None])


@triton.jit
def gdn_replayssm_compact_commit_tiled_kernel(
    h0,
    d_cache,
    k_cache,
    g_cache,
    d_residual_cache,
    k_residual_cache,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    accept_lens,
    mamba_track_indices,
    mamba_steps_to_track,
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_d_residual_slot: tl.constexpr,
    stride_k_residual_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_d_layer: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_d_residual_layer: tl.constexpr,
    stride_k_residual_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    # Element strides between the replay rows of each cursor, as in the stock kernel.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
):
    """Bit-identical ``gdn_replayssm_compact_commit_kernel``: one program per (V tile,
    request, layer x HEADS_PER_PROGRAM heads), reading only the active ring prefix."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_g = tl.program_id(2)
    i_layer = (i_g // (HV // HEADS_PER_PROGRAM)).to(tl.int64)
    hv0 = (i_g % (HV // HEADS_PER_PROGRAM)) * HEADS_PER_PROGRAM

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_history = tl.load(write_pos + replay_idx * STRIDE_WP).to(tl.int32)
    fold_active = tl.load(is_flush_flags + replay_idx * STRIDE_FL) != 0
    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
        has_track = (track_idx > NULL_BLOCK_ID) & (track_step >= 0)
        n_accepted = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
        track_len = n_history - n_accepted + track_step + 1
    else:
        track_idx = NULL_BLOCK_ID
        has_track = False
        track_len = 0
    if (not fold_active) and (not has_track):
        return

    h0 += i_layer * stride_state_layer
    state_base = h0 + state_idx * stride_state_slot
    d_cache += i_layer * stride_d_layer + replay_idx * stride_d_slot
    k_cache += i_layer * stride_k_layer + replay_idx * stride_k_slot
    g_cache += i_layer * stride_g_layer + replay_idx * stride_g_slot
    d_residual_cache += (
        i_layer * stride_d_residual_layer + replay_idx * stride_d_residual_slot
    )
    k_residual_cache += (
        i_layer * stride_k_residual_layer + replay_idx * stride_k_residual_slot
    )
    base = tl.load(cache_base + replay_idx * STRIDE_CB).to(tl.int32)
    o_t = tl.arange(0, MAX_CACHE_LEN)
    phys = (base + o_t) & (MAX_CACHE_LEN - 1)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    tile = o_v[:, None] * K + o_k[None, :]

    if HAS_TRACK:
        if has_track:
            track_base = h0 + track_idx * stride_state_slot
            for j in range(HEADS_PER_PROGRAM):
                i_hv = hv0 + j
                i_h = i_hv // (HV // H)
                gates = tl.load(g_cache + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)
                old_state = tl.load(
                    state_base + i_hv * V * K + tile, mask=mask_v[:, None], other=0.0
                )
                _compact_commit_tile(
                    old_state,
                    track_base + i_hv * V * K + tile,
                    gates,
                    o_t,
                    track_len,
                    phys,
                    k_cache + i_h * MAX_CACHE_LEN * K,
                    k_residual_cache + i_h * MAX_CACHE_LEN * K,
                    d_cache + i_hv * MAX_CACHE_LEN * V,
                    d_residual_cache + i_hv * MAX_CACHE_LEN * V,
                    o_k,
                    o_v,
                    mask_v,
                    K,
                    V,
                    HAS_RESIDUAL,
                    True,
                )
    if fold_active:
        # Software-pipelined over the program's heads: the next head's checkpoint
        # tile and ring records load while this one folds.
        for j in tl.range(0, HEADS_PER_PROGRAM, num_stages=NUM_STAGES):
            i_hv = hv0 + j
            i_h = i_hv // (HV // H)
            gates = tl.load(g_cache + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)
            old_state = tl.load(
                state_base + i_hv * V * K + tile, mask=mask_v[:, None], other=0.0
            )
            _compact_commit_tile(
                old_state,
                state_base + i_hv * V * K + tile,
                gates,
                o_t,
                n_history,
                phys,
                k_cache + i_h * MAX_CACHE_LEN * K,
                k_residual_cache + i_h * MAX_CACHE_LEN * K,
                d_cache + i_hv * MAX_CACHE_LEN * V,
                d_residual_cache + i_hv * MAX_CACHE_LEN * V,
                o_k,
                o_v,
                mask_v,
                K,
                V,
                HAS_RESIDUAL,
                HAS_TRACK,
            )


@triton.jit
def _prepare_prefold_rows(
    h,
    d,
    k,
    g,
    dr,
    kr,
    slots,
    units,
    wp,
    base,
    flags,
    pending_slot,
    fold_rows,
    fold_count,
    ss: tl.constexpr,
    su: tl.constexpr,
    sw: tl.constexpr,
    sb: tl.constexpr,
    sf: tl.constexpr,
    sp: tl.constexpr,
    hl: tl.constexpr,
    hs: tl.constexpr,
    dl: tl.constexpr,
    ds: tl.constexpr,
    kl: tl.constexpr,
    ks: tl.constexpr,
    gl: tl.constexpr,
    gs: tl.constexpr,
    drl: tl.constexpr,
    drs: tl.constexpr,
    krl: tl.constexpr,
    krs: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    LIMIT: tl.constexpr,
    PREFOLD_THRESH: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    TRACK_PENDING_SLOT: tl.constexpr,
):
    """Build the compact inline-prefold worklist and drain oversized/flushed rows."""
    i = tl.program_id(0)
    s = tl.load(slots + i * ss).to(tl.int64)
    if s <= NULL_BLOCK_ID:
        return
    r = tl.load(units + i * su).to(tl.int64)
    if r < 0:
        return
    n = tl.load(wp + r * sw)
    flag = tl.load(flags + r * sf)
    if (n <= LIMIT) & (flag == 0):
        if fold_rows is not None:
            if n >= PREFOLD_THRESH:
                pos = tl.atomic_add(fold_count, 1)
                tl.store(fold_rows + pos, i)
        return

    # Drain all GDN layers before verify overwrites or a non-verify path reads
    # the checkpoint state.
    if n > 0:
        b = tl.load(base + r * sb)
        t = tl.arange(0, L)
        phys = (b + t) & (L - 1)
        ok = tl.arange(0, K)
        NV: tl.constexpr = tl.cdiv(V, 32)
        for j in range(N * HV * NV):
            layer = (j // (NV * HV)).to(tl.int64)
            hv = j // NV % HV
            head = hv // (HV // H)
            ov = j % NV * 32 + tl.arange(0, 32)
            dst = h + layer * hl + s * hs + hv * V * K + ov[:, None] * K + ok[None, :]
            gates = tl.load(g + layer * gl + r * gs + hv * L + phys, t < n, 0.0)
            _compact_commit_tile(
                tl.load(dst, ov[:, None] < V, 0.0),
                dst,
                gates,
                t,
                n,
                phys,
                k + layer * kl + r * ks + head * L * K,
                kr + layer * krl + r * krs + head * L * K,
                d + layer * dl + r * ds + hv * L * V,
                dr + layer * drl + r * drs + hv * L * V,
                ok,
                ov,
                ov < V,
                K,
                V,
                HAS_RESIDUAL,
                False,
            )
        tl.store(base + r * sb, (b + n) & (L - 1))
    tl.store(wp + r * sw, 0)
    tl.store(flags + r * sf, 0)
    if TRACK_PENDING_SLOT:
        tl.store(pending_slot + r * sp, -1)


def prepare_prefold_rows(
    state,
    slots: torch.Tensor,
    units: torch.Tensor,
    wp: torch.Tensor,
    base: torch.Tensor,
    flags: torch.Tensor,
    width: int,
    fold_rows: torch.Tensor | None = None,
    fold_count: torch.Tensor | None = None,
    pending_slot: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Partition rows into inline-prefold worklist vs. exceptional pre-verify drains."""
    if slots.numel() == 0:
        if fold_count is not None:
            fold_count.zero_()
        return
    has_residual = state.replayssm_rawv is not None and state.replayssm_rawk is not None
    rawv = state.replayssm_rawv if has_residual else state.replayssm_d
    rawk = state.replayssm_rawk if has_residual else state.replayssm_k
    pending_buf = pending_slot if pending_slot is not None else wp
    arrays = (
        state.temporal,
        state.replayssm_d,
        state.replayssm_k,
        state.replayssm_g,
        rawv,
        rawk,
    )
    cursors = (slots, units, wp, base, flags, pending_buf)
    strides = tuple(x.stride(0) for x in cursors) + tuple(
        n for x in arrays for n in x.stride()[:2]
    )
    layers, _, hv, v, k = state.temporal.shape
    _, _, heads, length, _ = state.replayssm_k.shape
    collect_fold_rows = fold_rows is not None
    if collect_fold_rows:
        assert fold_count is not None
        assert fold_rows.numel() >= len(slots) and fold_count.numel() == 1
        fold_count.zero_()
    threshold = length - 2 * width + 1
    limit = length - width if collect_fold_rows else threshold - 1
    _prepare_prefold_rows[(len(slots),)](
        *arrays,
        *cursors,
        fold_rows,
        fold_count,
        *strides,
        layers,
        heads,
        hv,
        v,
        k,
        length,
        limit,
        threshold,
        null_block_id,
        HAS_RESIDUAL=has_residual,
        TRACK_PENDING_SLOT=pending_slot is not None,
        num_warps=4,
        num_stages=1,
    )


def drain_gdn_replayssm_rows(
    state,
    slots: torch.Tensor,
    units: torch.Tensor,
    wp: torch.Tensor,
    base: torch.Tensor,
    flags: torch.Tensor,
    pending_slot: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Materialize any pending ReplaySSM ring entries into ``state.temporal``."""
    if slots.numel() == 0:
        return
    has_residual = state.replayssm_rawv is not None and state.replayssm_rawk is not None
    rawv = state.replayssm_rawv if has_residual else state.replayssm_d
    rawk = state.replayssm_rawk if has_residual else state.replayssm_k
    pending_buf = pending_slot if pending_slot is not None else wp
    arrays = (
        state.temporal,
        state.replayssm_d,
        state.replayssm_k,
        state.replayssm_g,
        rawv,
        rawk,
    )
    cursors = (slots, units, wp, base, flags, pending_buf)
    strides = tuple(x.stride(0) for x in cursors) + tuple(
        n for x in arrays for n in x.stride()[:2]
    )
    layers, _, hv, v, k = state.temporal.shape
    _, _, heads, length, _ = state.replayssm_k.shape
    _prepare_prefold_rows[(len(slots),)](
        *arrays,
        *cursors,
        None,
        None,
        *strides,
        layers,
        heads,
        hv,
        v,
        k,
        length,
        0,
        length + 1,
        null_block_id,
        HAS_RESIDUAL=has_residual,
        TRACK_PENDING_SLOT=pending_slot is not None,
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _gdn_replayssm_prefold_verify_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    d_cache,
    k_cache,
    g_cache,
    rawv_cache,
    rawk_cache,
    query_start_loc,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    scale,
    fold_rows,
    fold_count,
    stride_q_t: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_a_t: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    STRIDE_WP: tl.constexpr,
    STRIDE_CB: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    STORE_D_RESIDUAL: tl.constexpr,
    STORE_K_RESIDUAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Persistent inline pre-fold + verify kernel for near-full BF16 circular rows.

    Folds each compacted row's committed ring prefix into ``h0`` in place and
    immediately projects the draft window against the freshly folded checkpoint
    tile while it is live in registers. Keeping ``BV=32`` and computing window
    gates after the K-loop eliminates register spills across SM80-SM120.
    """
    i_v = tl.program_id(0)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)
    o_v = i_v * BV + tl.arange(0, BV)
    o_s = tl.arange(0, BS)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V
    n_fold = tl.load(fold_count)
    for pos in range(tl.program_id(1), n_fold, tl.num_programs(1)):
        i_n = tl.load(fold_rows + pos)
        bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
        eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
        spec_len = eos - bos
        mask_s = o_s < spec_len
        o_s_safe = tl.where(mask_s, o_s, 0)

        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)

        p_o = o + (bos + o_s_safe[:, None]) * stride_o_t + i_hv * V + o_v[None, :]
        b_write_pos = tl.load(write_pos + replay_idx * STRIDE_WP).to(tl.int64)
        b_cache_base = tl.load(cache_base + replay_idx * STRIDE_CB).to(tl.int32)
        out_mask = mask_s[:, None] & mask_v[None, :]
        b_wp_i = b_write_pos.to(tl.int32)

        if USE_QK_L2NORM_IN_KERNEL:
            qnorm_acc = tl.zeros([BS], dtype=tl.float32)
            knorm_acc = tl.zeros([BS], dtype=tl.float32)
            for kk in range(NK):
                o_kt = kk * BKT + tl.arange(0, BKT)
                mask_kt = o_kt < K
                ld = mask_s[:, None] & mask_kt[None, :]
                qn = tl.load(
                    q
                    + (bos + o_s_safe[:, None]) * stride_q_t
                    + i_h * K
                    + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
                knn = tl.load(
                    k
                    + (bos + o_s_safe[:, None]) * stride_k_t
                    + i_h * K
                    + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
                qnorm_acc += tl.sum(qn * qn, axis=1)
                knorm_acc += tl.sum(knn * knn, axis=1)
            q_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(qnorm_acc + 1e-6), 0.0)
            k_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(knorm_acc + 1e-6), 0.0)
        else:
            q_rnorm = tl.where(mask_s, 1.0, 0.0)
            k_rnorm = tl.where(mask_s, 1.0, 0.0)

        cache_valid = o_c < b_write_pos
        phys_c = (b_cache_base + o_c) & (MAX_CACHE_LEN - 1)
        phys_spec = (b_cache_base + b_wp_i + o_s) & (MAX_CACHE_LEN - 1)
        gates = tl.load(
            g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c,
            mask=cache_valid,
            other=0.0,
        ).to(tl.float32)
        total = tl.sum(gates, axis=0)
        decay = tl.where(cache_valid, tl.exp(total - tl.cumsum(gates, axis=0)), 0.0)
        total_decay = tl.exp(total)
        off_d = (i_hv * MAX_CACHE_LEN + phys_c[:, None]) * V + o_v[None, :]
        valid_d = cache_valid[:, None] & mask_v[None, :]
        updates = tl.load(
            d_cache + replay_idx * stride_d_slot + off_d,
            mask=valid_d,
            other=0.0,
        ).to(tl.float32)
        if STORE_D_RESIDUAL:
            updates += tl.load(
                rawv_cache + replay_idx * stride_rawv_slot + off_d,
                mask=valid_d,
                other=0.0,
            ).to(tl.float32)
        scaled = updates * decay[:, None]
        active_hi = scaled.to(k_cache.dtype.element_ty)
        active_lo = (scaled - active_hi.to(tl.float32)).to(k_cache.dtype.element_ty)

        hw_q = tl.zeros([BV, BS], dtype=tl.float32)
        hw_k = tl.zeros([BV, BS], dtype=tl.float32)
        kk_mat = tl.zeros([BS, BS], dtype=tl.float32)
        kq_mat = tl.zeros([BS, BS], dtype=tl.float32)
        write_k = (i_v == 0) and (i_hv == i_h * (HV // H))

        for kk in range(NK):
            o_kt = kk * BKT + tl.arange(0, BKT)
            mask_kt = o_kt < K
            # Finish D^T K before loading the checkpoint so only the rounded
            # BF16 tile stays live during the draft window projections.
            off_k = (i_h * MAX_CACHE_LEN + phys_c[:, None]) * K + o_kt[None, :]
            valid_k = cache_valid[:, None] & mask_kt[None, :]
            keys = tl.load(
                k_cache + replay_idx * stride_k_slot + off_k,
                mask=valid_k,
                other=0.0,
            )
            delta = tl.dot(tl.trans(active_hi), keys)
            delta += tl.dot(tl.trans(active_lo), keys)
            if STORE_K_RESIDUAL:
                low = tl.load(
                    rawk_cache + replay_idx * stride_rawk_slot + off_k,
                    mask=valid_k,
                    other=0.0,
                )
                delta += tl.dot(tl.trans(active_hi), low)
                delta += tl.dot(tl.trans(active_lo), low)
            p_h0 = (
                h0
                + state_idx * stride_state_slot
                + i_hv * V * K
                + o_v[:, None] * K
                + o_kt[None, :]
            )
            valid_h = mask_v[:, None] & mask_kt[None, :]
            sc_tile = tl.load(p_h0, mask=valid_h, other=0.0)
            sc_tile = tl.fma(sc_tile.to(tl.float32), total_decay, delta).to(
                p_h0.dtype.element_ty
            )
            tl.store(p_h0, sc_tile, mask=valid_h)

            q_tile = tl.load(
                q + (bos + o_s_safe[:, None]) * stride_q_t + i_h * K + o_kt[None, :],
                mask=mask_kt[None, :],
                other=0.0,
            ).to(tl.float32)
            k_tile = tl.load(
                k + (bos + o_s_safe[:, None]) * stride_k_t + i_h * K + o_kt[None, :],
                mask=mask_kt[None, :],
                other=0.0,
            ).to(tl.float32)
            q_precise = q_tile * (q_rnorm * scale)[:, None]
            k_precise = k_tile * k_rnorm[:, None]
            k_store_tile = k_precise.to(k_cache.dtype.element_ty)
            k_residual_tile = (k_precise - k_store_tile.to(tl.float32)).to(
                k.dtype.element_ty
            )
            q_tile = q_precise.to(q.dtype.element_ty)
            k_tile = k_store_tile

            qT = tl.trans(q_tile)
            kT = tl.trans(k_tile)
            kk_mat += tl.dot(k_tile, kT, input_precision=DOT_PRECISION)
            kq_mat += tl.dot(k_tile, qT, input_precision=DOT_PRECISION)
            if STORE_K_RESIDUAL:
                k_residual_T = tl.trans(k_residual_tile)
                kk_mat += tl.dot(k_tile, k_residual_T, input_precision=DOT_PRECISION)
                kk_mat += tl.dot(k_residual_tile, kT, input_precision=DOT_PRECISION)
                kk_mat += tl.dot(
                    k_residual_tile, k_residual_T, input_precision=DOT_PRECISION
                )
                kq_mat += tl.dot(k_residual_tile, qT, input_precision=DOT_PRECISION)

            hw_q += tl.dot(sc_tile, qT)
            hw_k += tl.dot(sc_tile, kT)
            if STORE_K_RESIDUAL:
                hw_k += tl.dot(sc_tile, k_residual_T)

            if write_k:
                # The folded prefix and draft window occupy disjoint slots mod L.
                dst_k = (i_h * MAX_CACHE_LEN + phys_spec[:, None]) * K + o_kt[None, :]
                valid = (
                    mask_s[:, None]
                    & mask_kt[None, :]
                    & ((b_write_pos + o_s[:, None]) < MAX_CACHE_LEN)
                )
                if STORE_K_RESIDUAL:
                    tl.store(
                        rawk_cache + replay_idx * stride_rawk_slot + dst_k,
                        k_residual_tile,
                        valid,
                    )
                tl.store(
                    k_cache + replay_idx * stride_k_slot + dst_k, k_store_tile, valid
                )

        # Compute window gates after the K-loop to avoid keeping them live across it.
        A_log_val = tl.load(A_log + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
        a_s = tl.load(
            a + (bos + o_s_safe) * stride_a_t + i_hv, mask=mask_s, other=0.0
        ).to(tl.float32)
        b_s = tl.load(
            b + (bos + o_s_safe) * stride_b_t + i_hv, mask=mask_s, other=0.0
        ).to(tl.float32)
        x = a_s + dt_bias_val
        softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
        g_s = tl.where(mask_s, -tl.exp(A_log_val) * softplus_x, 0.0)
        beta_s = tl.where(mask_s, 1.0 / (1.0 + tl.exp(-b_s)), 0.0)
        G_s = tl.cumsum(g_s, axis=0)
        expG_s = tl.exp(G_s)

        lower = (o_s[:, None] > o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
        diff_ij = G_s[:, None] - G_s[None, :]
        A_mat = tl.where(lower, beta_s[:, None] * tl.exp(diff_ij) * kk_mat, 0.0)

        b_Ai = -A_mat
        for ii in range(2, BS):
            row = tl.sum(tl.where((o_s == ii)[:, None], -A_mat, 0.0), axis=0)
            row = tl.where(o_s < ii, row, 0.0)
            row = row + tl.sum(
                row[:, None] * tl.where((o_s < ii)[:, None], b_Ai, 0.0), axis=0
            )
            b_Ai = tl.where((o_s == ii)[:, None], row, b_Ai)
        T_mat = b_Ai + (o_s[:, None] == o_s[None, :]).to(tl.float32)

        p_v = v + (bos + o_s_safe[None, :]) * stride_v_t + i_hv * V + o_v[:, None]
        v_tile = tl.load(p_v, mask=mask_v[:, None] & mask_s[None, :], other=0.0).to(
            tl.float32
        )
        R_mat = beta_s[None, :] * (v_tile - expG_s[None, :] * hw_k)
        D_spec = tl.zeros([BV, BS], dtype=tl.float32)
        for j in tl.static_range(BS):
            Rj = tl.sum(tl.where((o_s == j)[None, :], R_mat, 0.0), axis=1)
            Tj = tl.sum(tl.where((o_s == j)[None, :], T_mat, 0.0), axis=1)
            D_spec = tl.where(
                (o_s >= j)[None, :], tl.fma(Rj[:, None], Tj[None, :], D_spec), D_spec
            )

        causalF = (o_s[:, None] <= o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
        diff_ji = G_s[None, :] - G_s[:, None]
        F_mat = tl.where(causalF, tl.exp(diff_ji) * kq_mat, 0.0)
        DF = tl.zeros([BV, BS], dtype=tl.float32)
        for j in tl.static_range(BS):
            Dj = tl.sum(tl.where((o_s == j)[None, :], D_spec, 0.0), axis=1)
            Fj = tl.sum(tl.where((o_s == j)[:, None], F_mat, 0.0), axis=0)
            DF = tl.where((o_s >= j)[None, :], tl.fma(Dj[:, None], Fj[None, :], DF), DF)
        O_tile = expG_s[None, :] * hw_q + DF

        tl.store(p_o, tl.trans(O_tile).to(p_o.dtype.element_ty), mask=out_mask)

        spec_pos = b_write_pos + o_s
        spec_store_mask = mask_s & (spec_pos < MAX_CACHE_LEN)
        p_cur_d = d_cache + (
            replay_idx * stride_d_slot
            + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
            + o_v[:, None]
        )
        d_hi = D_spec.to(p_cur_d.dtype.element_ty)
        tl.store(
            p_cur_d,
            d_hi,
            mask=mask_v[:, None] & spec_store_mask[None, :],
        )
        if STORE_D_RESIDUAL:
            p_cur_v = rawv_cache + (
                replay_idx * stride_rawv_slot
                + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
                + o_v[:, None]
            )
            tl.store(
                p_cur_v,
                (D_spec - d_hi.to(tl.float32)).to(p_cur_v.dtype.element_ty),
                mask=mask_v[:, None] & spec_store_mask[None, :],
            )
        if i_v == 0:
            p_cur_g = (
                g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_spec
            )
            tl.store(p_cur_g, g_s, mask=spec_store_mask)


@triton.jit
def _finish_gdn_replayssm_circular_fold_kernel(
    write_pos,
    cache_base,
    is_flush,
    state_batch_indices,
    replay_indices,
    n_rows,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    # Element strides between the replay rows of each cursor: 1 when the
    # cursors are their own arrays, a whole entry when they sit in one.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    state_idx = tl.load(
        state_batch_indices + offs * stride_indices,
        mask=row_mask,
        other=NULL_BLOCK_ID,
    ).to(tl.int64)
    replay_idx = tl.load(
        replay_indices + offs * stride_replay_indices,
        mask=row_mask,
        other=0,
    ).to(tl.int64)
    valid = row_mask & (state_idx > NULL_BLOCK_ID)
    do_fold = tl.load(is_flush + replay_idx * STRIDE_FL, mask=valid, other=0) != 0
    n_history = tl.load(write_pos + replay_idx * STRIDE_WP, mask=valid, other=0).to(
        tl.int32
    )
    base = tl.load(cache_base + replay_idx * STRIDE_CB, mask=valid, other=0).to(
        tl.int32
    )
    mask = valid & do_fold
    tl.store(
        cache_base + replay_idx * STRIDE_CB,
        (base + n_history) & (MAX_CACHE_LEN - 1),
        mask=mask,
    )
    tl.store(write_pos + replay_idx * STRIDE_WP, 0, mask=mask)
    tl.store(is_flush + replay_idx * STRIDE_FL, 0, mask=mask)


@triton.jit
def _advance_gdn_spec_cursors_kernel(
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    pending_slot_ptr,
    num_accepted_ptr,
    replay_indices_ptr,
    state_indices_ptr,
    n_rows,
    stride_replay_indices: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_na: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    MAX_SPEC_LEN: tl.constexpr,
    CACHE_BUF_LEN: tl.constexpr,
    FOLD_EVERY_COMMIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    # Element strides between the replay rows of each cursor: 1 when the
    # cursors are their own arrays, a whole entry when they sit in one.
    STRIDE_WP: tl.constexpr = 1,
    STRIDE_CB: tl.constexpr = 1,
    STRIDE_FL: tl.constexpr = 1,
    STRIDE_PS: tl.constexpr = 1,
    INLINE_PREFOLD: tl.constexpr = False,
    TRACK_PENDING_SLOT: tl.constexpr = False,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    state_idx = tl.load(
        state_indices_ptr + offs * stride_state_indices,
        mask=row_mask,
        other=NULL_BLOCK_ID,
    ).to(tl.int64)
    # A row without a state slot neither wrote the ring in the verify nor gets
    # folded or finished by the commit, so its cursors must not move either.
    valid = row_mask & (state_idx > NULL_BLOCK_ID)
    blk = tl.load(
        replay_indices_ptr + offs * stride_replay_indices, mask=valid, other=0
    ).to(tl.int64)

    write_pos = tl.load(write_pos_ptr + blk * STRIDE_WP, mask=valid, other=0).to(
        tl.int32
    )
    cache_base = tl.load(cache_base_ptr + blk * STRIDE_CB, mask=valid, other=0).to(
        tl.int32
    )
    is_flush_cur = tl.load(is_flush_ptr + blk * STRIDE_FL, mask=valid, other=0).to(
        tl.int32
    )
    num_acc = tl.load(num_accepted_ptr + offs * stride_na, mask=valid, other=0).to(
        tl.int32
    )

    total_commit = num_acc
    flush_now = (total_commit > 0) & (is_flush_cur != 0)

    new_base = tl.where(
        flush_now, (cache_base + write_pos) & (CACHE_BUF_LEN - 1), cache_base
    )
    new_wp = tl.where(is_flush_cur != 0, total_commit, write_pos + total_commit).to(
        tl.int32
    )
    # EARLY-FLUSH (margin = 2 * max_spec_len, strict '>'): flush one window early
    # so that on every verify step write_pos + spec_len <= max_cache_len holds,
    # i.e. the spec window NEVER overflows the circular cache. This is required
    # for e2e correctness: the proposer (n-gram / MTP) cannot be told to cap its
    # draft count, and the rejection sampler reads logits for EVERY window
    # position -- so an overflowing position would feed the sampler an
    # uninitialized-`out` garbage logit (emitting a wrong token) and desync the
    # committed state. The strict '>' uses the buffer exactly (max write_pos at a
    # flush step = max_cache_len - max_spec_len, zero headroom); usable committed
    # history is max_cache_len - 2*max_spec_len + 1; raise the cache length
    # for more. The pool enforces max_cache_len >= max_spec_len; below
    # 2 * max_spec_len every commit folds.
    if INLINE_PREFOLD:
        # Rows at or above PREFOLD_THRESH were folded inline during verify, so
        # advance cache_base past the folded prefix and keep only this step's
        # accepted records; rows below threshold stay within L - MAX_SPEC_LEN.
        PREFOLD_THRESH: tl.constexpr = MAX_CACHE_LEN - 2 * MAX_SPEC_LEN + 1
        folded = (
            (write_pos >= PREFOLD_THRESH)
            & (write_pos + MAX_SPEC_LEN <= MAX_CACHE_LEN)
            & (is_flush_cur == 0)
        )
        new_base = tl.where(
            folded, (cache_base + write_pos) & (CACHE_BUF_LEN - 1), cache_base
        )
        new_wp = tl.where(folded, total_commit, write_pos + total_commit)
        next_is_flush = tl.zeros([BLOCK], tl.int8)
    elif FOLD_EVERY_COMMIT:
        next_is_flush = (new_wp > 0).to(tl.int8)
    else:
        next_is_flush = ((new_wp + 2 * MAX_SPEC_LEN) > MAX_CACHE_LEN).to(tl.int8)

    tl.store(write_pos_ptr + blk * STRIDE_WP, new_wp, mask=valid)
    tl.store(cache_base_ptr + blk * STRIDE_CB, new_base, mask=valid)
    tl.store(is_flush_ptr + blk * STRIDE_FL, next_is_flush, mask=valid)
    if TRACK_PENDING_SLOT:
        pending_slot = tl.where(new_wp > 0, state_idx.to(tl.int32), -1)
        tl.store(pending_slot_ptr + blk * STRIDE_PS, pending_slot, mask=valid)


# ---------------------------------------------------------------------------
# Python wrappers.
# ---------------------------------------------------------------------------
def _launch_gdn_spec(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    out,
    checkpoint_state,
    d_cache,
    k_cache,
    g_cache,
    rawv_cache,
    rawk_cache,
    beta_cache,
    query_start_loc,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    scale,
    max_cache_len,
    max_spec_len,
    use_qk_l2norm_in_kernel,
    is_flush_kernel,
    block_v,
    num_warps,
    num_stages,
    nk,
    bs_min,
    null_block_id,
    dot_precision,
    prefold_width=0,
    fold_rows=None,
    fold_count=None,
):
    num_slots, HV, V, K = checkpoint_state.shape
    H = k.shape[1]
    B = query_start_loc.shape[0] - 1
    assert max_cache_len & (max_cache_len - 1) == 0, (
        "circular cache requires power-of-two max_cache_len"
    )
    assert d_cache.shape[2] == max_cache_len

    BK = triton.next_power_of_2(K)
    if triton.cdiv(K, BK) != 1:
        raise ValueError(f"only NK_global=1 supported (K={K}, BK={BK}).")
    if BK % nk != 0:
        raise ValueError(f"nk={nk} must divide BK={BK}.")
    BKT = BK // nk
    if BKT < 16:
        raise ValueError(f"BKT={BKT} must be >=16 for tl.dot.")
    BV = block_v if block_v is not None else min(triton.next_power_of_2(V), 64)
    BS = max(bs_min, triton.next_power_of_2(max_spec_len))
    BC = max(16, triton.next_power_of_2(max_cache_len))
    store_exact_raw = (
        rawv_cache is not None and rawk_cache is not None and beta_cache is not None
    )
    store_residual = (
        rawv_cache is not None and rawk_cache is not None and beta_cache is None
    )
    rawv_buf = rawv_cache if rawv_cache is not None else d_cache
    rawk_buf = rawk_cache if rawk_cache is not None else k_cache
    beta_buf = beta_cache if beta_cache is not None else g_cache

    grid = (triton.cdiv(V, BV), B, HV)
    gdn_replayssm_spec_circular_kernel[grid](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        rawv_buf,
        rawk_buf,
        beta_buf,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        scale,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        out.stride(0),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        rawv_buf.stride(0),
        rawk_buf.stride(0),
        beta_buf.stride(0),
        query_start_loc.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BS=BS,
        BC=BC,
        NK=nk,
        BKT=BKT,
        MAX_CACHE_LEN=max_cache_len,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        STATE_FP32=checkpoint_state.dtype == torch.float32,
        STORE_EXACT_RAW=store_exact_raw,
        STORE_D_RESIDUAL=store_residual,
        STORE_K_RESIDUAL=store_residual,
        IS_FLUSH=is_flush_kernel,
        NULL_BLOCK_ID=null_block_id,
        DOT_PRECISION=dot_precision,
        num_warps=num_warps,
        num_stages=num_stages,
        STRIDE_WP=write_pos.stride(0),
        STRIDE_CB=cache_base.stride(0),
        STRIDE_FL=is_flush.stride(0),
        SKIP_PREFOLD_WIDTH=prefold_width,
    )
    if prefold_width and B > 0:
        grid_y = min(B, max(64, triton.cdiv(B, 4)))
        _gdn_replayssm_prefold_verify_kernel[(triton.cdiv(V, 32), grid_y, HV)](
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            rawv_buf,
            rawk_buf,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            scale,
            fold_rows,
            fold_count,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            a.stride(0),
            b.stride(0),
            out.stride(0),
            checkpoint_state.stride(0),
            d_cache.stride(0),
            k_cache.stride(0),
            g_cache.stride(0),
            rawv_buf.stride(0),
            rawk_buf.stride(0),
            query_start_loc.stride(0),
            ssm_state_indices.stride(0),
            replay_indices.stride(0),
            write_pos.stride(0),
            cache_base.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=32,
            BS=BS,
            BC=BC,
            NK=2,
            BKT=BKT,
            MAX_CACHE_LEN=max_cache_len,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            STORE_D_RESIDUAL=store_residual,
            STORE_K_RESIDUAL=store_residual,
            DOT_PRECISION=dot_precision,
            num_warps=1,
            num_stages=1,
        )


def _launch_gdn_exact_fold(
    checkpoint_state,
    rawv_cache,
    rawk_cache,
    g_cache,
    beta_cache,
    query_start_loc,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    max_cache_len,
    use_qk_l2norm_in_kernel,
    null_block_id,
    num_k_heads,
):
    """Launch the closed-loop exact fold (flush rows only; device-routed).

    Tiling clones the recurrent kernel exactly (full-K rows, BV = min(np2(V), 32)
    columns, num_warps=1, num_stages=3) so every reduction tree matches
    ``fused_sigmoid_gating_delta_rule_update`` and the folded checkpoint is
    bit-identical to the recurrent baseline's committed state.
    """
    num_slots, HV, V, K = checkpoint_state.shape
    B = query_start_loc.shape[0] - 1
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), B, HV)
    gdn_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        g_cache,
        beta_cache,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        g_cache.stride(0),
        beta_cache.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        NULL_BLOCK_ID=null_block_id,
        num_warps=1,
        num_stages=3,
        STRIDE_WP=write_pos.stride(0),
        STRIDE_CB=cache_base.stride(0),
        STRIDE_FL=is_flush.stride(0),
    )


def gdn_replayssm_spec_decode(
    q: torch.Tensor,  # [total_tokens, H, K]  post-conv
    k: torch.Tensor,  # [total_tokens, H, K]  post-conv
    v: torch.Tensor,  # [total_tokens, HV, V] post-conv
    a: torch.Tensor,  # [total_tokens, HV]
    b: torch.Tensor,  # [total_tokens, HV]
    A_log: torch.Tensor,  # [HV] fp32
    dt_bias: torch.Tensor,  # [HV] fp32
    checkpoint_state: torch.Tensor,  # [num_slots, HV, V, K]  fp32 (folded in-place)
    d_cache: torch.Tensor,  # [num_slots, HV, L, V]
    k_cache: torch.Tensor,  # [num_slots, H, L, K]
    g_cache: torch.Tensor,  # [num_slots, HV, L]  fp32
    rawv_cache: torch.Tensor | None,
    rawk_cache: torch.Tensor | None,
    beta_cache: torch.Tensor | None,
    out: torch.Tensor,  # [total_tokens, HV, V]  preallocated
    query_start_loc: torch.Tensor,  # [B+1] int
    ssm_state_indices: torch.Tensor,  # [B] int  physical block per request
    replay_indices: torch.Tensor,  # [B] int ring row: request row or request unit
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    block_v: int = 64,
    num_warps: int = 1,
    num_stages: int = 2,
    nk: int = 2,
    bs_min: int = 4,
    block_v_flush: int = 64,
    num_warps_flush: int = 1,
    num_stages_flush: int = 2,
    nk_flush: int = 2,
    launch_mode: str = "both",
    # Triton only accepts TF32 input precision on Ampere-or-newer NVIDIA GPUs.
    dot_precision: str = "tf32" if is_tf32_supported else "ieee",
    prefold_width: int = 0,
    fold_rows: torch.Tensor | None = None,
    fold_count: torch.Tensor | None = None,
):
    """GDN cached speculative-decode on a CIRCULAR ring cache (split-qkv varlen).

    Three launches, all device-routed per row so the step stays CUDA-graph
    capturable:
      1. exact fold (flush rows): sequentially replay the committed ring window
         (raw v / raw k / g / beta) into the fp32 checkpoint, bit-identical to
         the recurrent baseline (closed loop -- no accumulating state error);
      2. verify (non-flush rows): chunked output from checkpoint + d/k history;
      3. flush-output (flush rows): chunked output from the freshly folded
         checkpoint (statically empty history).
    The circular history and cursors are request-keyed by ``replay_indices``;
    the checkpoint remains keyed by physical ``ssm_state_indices``.
    """
    if prefold_width:
        assert launch_mode == "verify" and nk == 2 and beta_cache is None
        assert (
            checkpoint_state.dtype == torch.bfloat16
            and d_cache.dtype == torch.bfloat16
            and k_cache.dtype == torch.bfloat16
            and max_spec_len <= prefold_width
        )
        assert 0 < 2 * prefold_width <= max_cache_len and max_cache_len >= 16
        assert fold_rows is not None and fold_count is not None
    if scale is None:
        scale = checkpoint_state.shape[-1] ** -0.5
    batch_size = query_start_loc.shape[0] - 1
    # At the Qwen3.5 MTP shape, one wide V tile avoids duplicating q/k and gate
    # work across two programs on gfx950.
    if (
        _IS_GFX95
        and batch_size >= 32
        and max_cache_len == 16
        and max_spec_len == 4
        and q.shape[-1] == 128
        and v.shape[-1] == 128
    ):
        block_v, num_stages = 128, 1
    if is_flush.dtype != torch.int8:
        is_flush = is_flush.to(torch.int8)

    if launch_mode in ("both", "flush"):
        if rawv_cache is None or rawk_cache is None or beta_cache is None:
            raise ValueError("raw replay buffers are required for exact-fold launch")
        # Must precede the flush-output launch: it reads the folded checkpoint.
        _launch_gdn_exact_fold(
            checkpoint_state,
            rawv_cache,
            rawk_cache,
            g_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            max_cache_len,
            use_qk_l2norm_in_kernel,
            null_block_id,
            k.shape[1],
        )
    if launch_mode in ("both", "verify"):
        _launch_gdn_spec(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            rawv_cache,
            rawk_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            scale,
            max_cache_len,
            max_spec_len,
            use_qk_l2norm_in_kernel,
            False,
            block_v,
            num_warps,
            num_stages,
            nk,
            bs_min,
            null_block_id,
            dot_precision,
            prefold_width,
            fold_rows,
            fold_count,
        )
    if launch_mode in ("both", "flush"):
        _launch_gdn_spec(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            rawv_cache,
            rawk_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            scale,
            max_cache_len,
            max_spec_len,
            use_qk_l2norm_in_kernel,
            True,
            block_v_flush,
            num_warps_flush,
            num_stages_flush,
            nk_flush,
            bs_min,
            null_block_id,
            dot_precision,
        )
    return out


def commit_gdn_replayssm_spec(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    num_accepted: torch.Tensor,  # [n_rows] int  (already includes the bonus token)
    replay_indices: torch.Tensor,  # [n_rows] int ring row: request row or request unit
    state_batch_indices: torch.Tensor,  # [n_rows] int physical mamba slot
    max_cache_len: int,
    max_spec_len: int | None,  # early-flush margin; unused under the fold
    fold_every_commit: bool = False,
    cache_buf_len: int | None = None,
    null_block_id: int = 0,
    inline_prefold: bool = False,
    pending_slot: torch.Tensor | None = None,
):
    """Advance request-keyed cursors once per verify step (device-only).

    Rows whose state slot is ``<= null_block_id`` keep their cursors, like the
    verify, commit and finish kernels skip them.
    """
    if max_spec_len is None and not fold_every_commit:
        raise ValueError("the lazy fold needs max_spec_len for its early flush")
    if cache_buf_len is None:
        cache_buf_len = max_cache_len
    n_rows = replay_indices.shape[0]
    BLOCK = triton.next_power_of_2(max(1, n_rows))
    pending_buf = pending_slot if pending_slot is not None else write_pos
    _advance_gdn_spec_cursors_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        pending_buf,
        num_accepted,
        replay_indices,
        state_batch_indices,
        n_rows,
        stride_replay_indices=replay_indices.stride(0),
        stride_state_indices=state_batch_indices.stride(0),
        stride_na=num_accepted.stride(0),
        MAX_CACHE_LEN=max_cache_len,
        MAX_SPEC_LEN=0 if fold_every_commit else max_spec_len,
        CACHE_BUF_LEN=cache_buf_len,
        FOLD_EVERY_COMMIT=fold_every_commit,
        BLOCK=BLOCK,
        NULL_BLOCK_ID=null_block_id,
        STRIDE_WP=write_pos.stride(0),
        STRIDE_CB=cache_base.stride(0),
        STRIDE_FL=is_flush.stride(0),
        STRIDE_PS=pending_buf.stride(0),
        INLINE_PREFOLD=inline_prefold,
        TRACK_PENDING_SLOT=pending_slot is not None,
    )


def commit_gdn_replayssm_circular(
    *,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    d_residual_cache: torch.Tensor | None,
    k_residual_cache: torch.Tensor | None,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Materialize circular history only for capacity and track rows.

    ``write_pos`` must already include this step's accepted prefix. Capacity
    rows update their active checkpoint and reset the ring; track rows snapshot
    the exact state at the requested accepted step without disturbing the active
    checkpoint.
    """
    num_layers, _, HV, V, K = checkpoint_state.shape
    H = k_cache.shape[2]
    max_cache_len = d_cache.shape[-2]
    B = state_batch_indices.shape[0]
    has_residual = d_residual_cache is not None and k_residual_cache is not None
    d_residual_buf = d_residual_cache if has_residual else d_cache
    k_residual_buf = k_residual_cache if has_residual else k_cache
    BV = min(triton.next_power_of_2(V), 64)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    # The tiled commit takes the shapes it supports, given enough programs per SM.
    tiled = _use_tiled_commit(
        checkpoint_state, d_cache, k_cache, H, HV, V, K, B, has_track
    )
    if has_track:
        track_indices = mamba_track_indices
        track_steps = mamba_steps_to_track
        stride_track = track_indices.stride(0)
        stride_steps = track_steps.stride(0)
    else:
        track_indices = state_batch_indices
        track_steps = accept_lens
        stride_track = 0
        stride_steps = 0
    if tiled:
        grid = (
            V // _TILED_COMMIT_BV,
            B,
            HV * num_layers // _TILED_COMMIT_HEADS_PER_PROGRAM,
        )
        kernel = gdn_replayssm_compact_commit_tiled_kernel
        extra = dict(
            HEADS_PER_PROGRAM=_TILED_COMMIT_HEADS_PER_PROGRAM,
            NUM_STAGES=_TILED_COMMIT_STAGES,
        )
    else:
        grid = (triton.cdiv(V, BV), B, HV * num_layers)
        kernel = gdn_replayssm_compact_commit_kernel
        extra = {}
    kernel[grid](
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        d_residual_buf,
        k_residual_buf,
        state_batch_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        track_indices,
        track_steps,
        checkpoint_state.stride(1),
        d_cache.stride(1),
        k_cache.stride(1),
        g_cache.stride(1),
        d_residual_buf.stride(1),
        k_residual_buf.stride(1),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        d_residual_buf.stride(0),
        k_residual_buf.stride(0),
        state_batch_indices.stride(0),
        replay_indices.stride(0),
        accept_lens.stride(0),
        stride_track,
        stride_steps,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=_TILED_COMMIT_BV if tiled else BV,
        MAX_CACHE_LEN=max_cache_len,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        HAS_RESIDUAL=has_residual,
        num_warps=_TILED_COMMIT_WARPS if tiled else 4,
        num_stages=1 if tiled else 2,
        STRIDE_WP=write_pos.stride(0),
        STRIDE_CB=cache_base.stride(0),
        STRIDE_FL=is_flush.stride(0),
        **extra,
    )
    block = triton.next_power_of_2(max(1, B))
    _finish_gdn_replayssm_circular_fold_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        state_batch_indices,
        replay_indices,
        B,
        stride_indices=state_batch_indices.stride(0),
        stride_replay_indices=replay_indices.stride(0),
        MAX_CACHE_LEN=max_cache_len,
        BLOCK=block,
        NULL_BLOCK_ID=null_block_id,
        STRIDE_WP=write_pos.stride(0),
        STRIDE_CB=cache_base.stride(0),
        STRIDE_FL=is_flush.stride(0),
    )


def commit_gdn_replayssm_after_verify(
    *,
    spec_state,  # MambaPool.SpeculativeState (all layers)
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    state_batch_indices: torch.Tensor,  # [B] physical mamba slot
    replay_indices: torch.Tensor,  # [B] ring row: request row or request unit
    accept_lens: torch.Tensor,  # [B] committed verify positions, incl. the bonus
    last_correct_step_indices: torch.Tensor,  # [B] conv rollback step
    fold_every_commit: bool,
    max_spec_len: int | None = None,  # needed only without fold_every_commit
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
    null_block_id: int = -1,
    inline_prefold: bool = False,
    pending_slot: torch.Tensor | None = None,
) -> None:
    """Commit one verify step of the compact GDN ring.

    Shared by the generic spec commit and the DSPARK/DFLASH backend commit.
    Advances the request cursors by the accepted count, materializes capacity
    rows (every row with ``fold_every_commit``) and track rows into
    ``temporal``, and rolls back the conv state. Rejected drafts are never
    read: the next verify overwrites them.
    """
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    inline_prefold = (
        inline_prefold
        and not fold_every_commit
        and mamba_track_indices is None
        and spec_state.temporal.dtype == torch.bfloat16
        and max_spec_len is not None
        and 0 < 2 * max_spec_len <= spec_state.replayssm_d.shape[-2]
    )
    commit_gdn_replayssm_spec(
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        num_accepted=accept_lens,
        replay_indices=replay_indices,
        state_batch_indices=state_batch_indices,
        max_cache_len=spec_state.replayssm_d.shape[-2],
        max_spec_len=max_spec_len,
        fold_every_commit=fold_every_commit,
        null_block_id=null_block_id,
        inline_prefold=inline_prefold,
        pending_slot=pending_slot,
    )
    if not inline_prefold:
        # Capacity rows fold all layers in one launch; track rows snapshot the
        # exact crossing state without disturbing the active circular history.
        commit_gdn_replayssm_circular(
            checkpoint_state=spec_state.temporal,
            d_cache=spec_state.replayssm_d,
            k_cache=spec_state.replayssm_k,
            g_cache=spec_state.replayssm_g,
            d_residual_cache=spec_state.replayssm_rawv,
            k_residual_cache=spec_state.replayssm_rawk,
            state_batch_indices=state_batch_indices,
            replay_indices=replay_indices,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=is_flush,
            accept_lens=accept_lens,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=null_block_id,
        )
    # Roll back the active conv state and snapshot its interval-crossing window.
    for conv_states, intermediate_conv_window in zip(
        spec_state.conv, spec_state.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            intermediate_conv_window,
            state_batch_indices,
            last_correct_step_indices,
            src_indices_raw,
        )
        if mamba_track_indices is not None:
            fused_conv_window_scatter_with_mask(
                conv_states,
                intermediate_conv_window,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
            )
