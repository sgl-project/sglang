# SPDX-License-Identifier: Apache-2.0
"""GDN ReplaySSM fold-every-commit: replay the ring-written raw inputs of the
accepted draft prefix into the fp32 checkpoint on commit (replaces the
per-draft ``intermediate_ssm`` snapshots).

Replay raw keys with the same reciprocal-multiply normalization as
``fused_sigmoid_gating_delta_rule_update_kernel``. Keep one warp so the
FP32 reduction trees match during verify and commit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def gdn_replayssm_exact_fold_kernel(
    h0,  # [layers, slots, HV, V, K] fp32 checkpoint (folded in place)
    rawv_cache,  # [layers, rows, HV, RL, V] raw v
    rawk_cache,  # [layers, rows, H, RL, K] raw pre-norm k
    g_cache,  # [layers, rows, HV, RL] fp32 scalar log-decay gate
    beta_cache,  # [layers, rows, HV, RL] fp32 beta
    ssm_state_indices,  # [B] int  physical slot per request
    accept_lens,  # [B] int  committed prefix length per request (incl. bonus)
    mamba_track_indices,  # [B] int  extra_buffer track slot (or NULL) per request
    mamba_steps_to_track,  # [B] int  crossing step (or -1) per request
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_beta_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    decode_write_pos=None,
    stride_write_pos: tl.constexpr = 0,
    ring_indices=None,
    accept_index=None,
    stride_ring: tl.constexpr = 0,
    stride_path_row: tl.constexpr = 0,
    stride_path_step: tl.constexpr = 0,
    DRAFT_TOKEN_NUM: tl.constexpr = 0,
    PATH_WIDTH: tl.constexpr = 0,
    BLOCK_PATH: tl.constexpr = 1,
    NUM_SLOTS: tl.constexpr = 0,
    NUM_RING_ROWS: tl.constexpr = 0,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1).to(tl.int64)
    i_hvl = tl.program_id(2)
    # int64: layer stride * i_layer can overflow an int32 index product.
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)
    h0 = h0 + i_layer * stride_state_layer
    rawv_cache = rawv_cache + i_layer * stride_rawv_layer
    rawk_cache = rawk_cache + i_layer * stride_rawk_layer
    g_cache = g_cache + i_layer * stride_g_layer
    if beta_cache is not None:
        beta_cache = beta_cache + i_layer * stride_beta_layer

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    if (state_idx <= NULL_BLOCK_ID) | (state_idx >= NUM_SLOTS):
        return
    n_commit = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
    if (n_commit <= 0) | (n_commit > MAX_CACHE_LEN):
        return
    ring_idx = state_idx
    if ring_indices is not None:
        ring_idx = tl.load(ring_indices + i_n * stride_ring).to(tl.int64)
    if (ring_idx < 0) | (ring_idx >= NUM_RING_ROWS):
        return

    if accept_index is not None:
        # Reject the entire row before writing even an intermediate track state.
        if (n_commit > PATH_WIDTH) | (n_commit > DRAFT_TOKEN_NUM):
            return
        path = accept_index + i_n * stride_path_row
        base = i_n * DRAFT_TOKEN_NUM
        steps = tl.arange(0, BLOCK_PATH)
        nodes = (
            tl.load(path + steps * stride_path_step, mask=steps < n_commit, other=0).to(
                tl.int64
            )
            - base
        )
        invalid = (steps < n_commit) & ((nodes < 0) | (nodes >= DRAFT_TOKEN_NUM))
        if tl.sum(invalid.to(tl.int32), 0) != 0:
            return

    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
    else:
        track_idx = NULL_BLOCK_ID
        track_step = -1

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # Checkpoint-bandwidth bound. Tuning tried and rejected: num_stages (no-op),
    # num_warps > 1 (breaks the bitwise clone), evict_first (loses cold-L2).
    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * K * V
        + o_v[None, :] * K
        + o_k[:, None]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    for t in range(0, n_commit):
        if accept_index is not None:
            phys = tl.load(path + t * stride_path_step).to(tl.int64) - base
        else:
            phys = tl.cast(t, tl.int64)
        b_k = tl.load(
            rawk_cache
            + ring_idx * stride_rawk_slot
            + (i_h * MAX_CACHE_LEN + phys) * K
            + o_k,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        b_v = tl.load(
            rawv_cache
            + ring_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys) * V
            + o_v,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
        b_g = tl.load(
            g_cache + ring_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)
        # Decode already stored the normalized key and corrected delta.
        if beta_cache is not None:
            b_beta = tl.load(
                beta_cache + ring_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN + phys
            ).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_k *= 1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= tl.exp(b_g)
        if beta_cache is not None:
            b_v -= tl.sum(b_h * b_k[:, None], 0)
            b_v *= b_beta
            # Match the recurrent update even when a BF16 store follows it.
            b_h = tl.fma(b_k[:, None], b_v[None, :], b_h)
        else:
            b_h += b_k[:, None] * b_v[None, :]

        if HAS_TRACK:
            if (
                (phys == track_step)
                & (track_idx > NULL_BLOCK_ID)
                & (track_idx < NUM_SLOTS)
            ):
                tl.store(
                    h0
                    + track_idx * stride_state_slot
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None],
                    b_h.to(h0.dtype.element_ty),
                    mask=mask_h,
                )

    tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)
    if decode_write_pos is not None:
        # Every tile reads the immutable per-row snapshot in accept_lens.
        if (i_hvl == 0) & (i_v == 0):
            tl.store(decode_write_pos + state_idx * stride_write_pos, 0)


def commit_gdn_replayssm_fold_all_layers(
    checkpoint_state: torch.Tensor,  # [num_layers, num_slots, HV, V, K], in place
    rawv_cache: torch.Tensor,  # [num_layers, ring_rows, HV, RL, V]
    rawk_cache: torch.Tensor,  # [num_layers, ring_rows, H,  RL, K]
    g_cache: torch.Tensor,  # [num_layers, ring_rows, HV, RL] fp32
    beta_cache: torch.Tensor | None,  # None for precomputed decode deltas
    ssm_state_indices: torch.Tensor,  # [B] int   (shared across layers)
    accept_lens: torch.Tensor,  # [B] int, incl. the bonus token
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    decode_write_pos: torch.Tensor | None = None,
    *,
    ring_indices: torch.Tensor | None = None,
    accept_index: torch.Tensor | None = None,
    draft_token_num: int = 0,
) -> None:
    """Fold every layer's accepted window in one launch (layer packed into
    grid axis 2); bit-identical to a per-layer loop. With no beta cache,
    rawv_cache and rawk_cache hold decode deltas and normalized keys.
    Tree paths contain global verify indices, while track steps are local
    node IDs. Request-scoped rings use ring_indices instead of state slots.
    """
    num_layers, num_slots, HV = checkpoint_state.shape[:3]
    K = rawk_cache.shape[-1]
    V = rawv_cache.shape[-1]
    B = ssm_state_indices.shape[0]
    if B == 0:
        return
    path_width = 0
    if accept_index is not None:
        if beta_cache is None or not 0 < draft_token_num <= max_cache_len:
            raise ValueError("Tree replay requires a raw ring covering all draft nodes")
        if accept_index.ndim != 2 or accept_index.shape[0] < B:
            raise ValueError("accept_index must contain one path per request")
        path_width = min(accept_index.shape[1], draft_token_num)
    if ring_indices is not None and (
        ring_indices.ndim != 1 or ring_indices.shape[0] < B
    ):
        raise ValueError("ring_indices must contain one ring row per request")
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), B, HV * num_layers)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_idx_t = mamba_track_indices
        steps_t = mamba_steps_to_track
        stride_track = track_idx_t.stride(0)
        stride_steps = steps_t.stride(0)
    else:
        # Unused when HAS_TRACK is False; pass a valid pointer.
        track_idx_t = ssm_state_indices
        steps_t = accept_lens
        stride_track = 0
        stride_steps = 0
    gdn_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        g_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        track_idx_t,
        steps_t,
        checkpoint_state.stride(1),
        rawv_cache.stride(1),
        rawk_cache.stride(1),
        g_cache.stride(1),
        beta_cache.stride(1) if beta_cache is not None else 0,
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        g_cache.stride(0),
        beta_cache.stride(0) if beta_cache is not None else 0,
        ssm_state_indices.stride(0),
        accept_lens.stride(0),
        stride_track,
        stride_steps,
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        decode_write_pos=decode_write_pos,
        stride_write_pos=decode_write_pos.stride(0)
        if decode_write_pos is not None
        else 0,
        ring_indices=ring_indices,
        accept_index=accept_index,
        stride_ring=ring_indices.stride(0) if ring_indices is not None else 0,
        stride_path_row=accept_index.stride(0) if accept_index is not None else 0,
        stride_path_step=accept_index.stride(1) if accept_index is not None else 0,
        DRAFT_TOKEN_NUM=draft_token_num,
        PATH_WIDTH=path_width,
        BLOCK_PATH=triton.next_power_of_2(max(path_width, 1)),
        NUM_SLOTS=num_slots,
        NUM_RING_ROWS=rawv_cache.shape[1],
        num_warps=1,
        num_stages=3,
    )


def commit_gdn_replayssm_fold_after_verify(
    *,
    spec_state,  # MambaPool.SpeculativeState (all layers)
    state_batch_indices: torch.Tensor,  # [B] per-req mamba slot
    accept_lens: torch.Tensor,  # [B] int, incl. the bonus token
    last_correct_step_indices: torch.Tensor,  # [B] conv rollback target step
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
    null_block_id: int = -1,
    ring_indices: torch.Tensor | None = None,
    accept_index: torch.Tensor | None = None,
    draft_token_num: int = 0,
) -> None:
    """Fold each layer's accepted window into ``temporal``, then do the usual
    conv accept-rollback (+ the track-slot conv scatter under extra_buffer)."""
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    max_cache_len = spec_state.replayssm_rawv.shape[-2]
    num_k_heads = spec_state.replayssm_rawk.shape[2]
    commit_gdn_replayssm_fold_all_layers(
        checkpoint_state=spec_state.temporal,
        rawv_cache=spec_state.replayssm_rawv,
        rawk_cache=spec_state.replayssm_rawk,
        g_cache=spec_state.replayssm_g,
        beta_cache=spec_state.replayssm_beta,
        ssm_state_indices=state_batch_indices,
        accept_lens=accept_lens,
        max_cache_len=max_cache_len,
        num_k_heads=num_k_heads,
        mamba_track_indices=mamba_track_indices,
        mamba_steps_to_track=mamba_steps_to_track,
        null_block_id=null_block_id,
        ring_indices=ring_indices,
        accept_index=accept_index,
        draft_token_num=draft_token_num,
    )
    for conv_states, interm_conv in zip(
        spec_state.conv, spec_state.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            interm_conv,
            state_batch_indices,
            last_correct_step_indices,
            src_indices_raw,
        )
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            fused_conv_window_scatter_with_mask(
                conv_states,
                interm_conv,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
            )
