# SPDX-License-Identifier: Apache-2.0
"""ReplaySSM speculative-decode state commit for KDA (Kimi Delta Attention).

KDA keeps its own recurrent verify kernel for the per-step OUTPUT (unchanged),
so — unlike the GDN spec kernel (gdn_replayssm_spec_decode.py) — this module does
NOT reconstruct the verify output. It only replaces the per-draft-token full-SSM
snapshot cache (``intermediate_ssm``, ``max_running×(γ+1)×[HV,V,K]``, the memory
hog that collapses dspark concurrency) with a small per-request input window +
an exact-fold on commit.

Scheme (fold-every-commit, no circular ring / periodic flush):
  * during verify, the KDA backend stores the draft window's raw inputs
    (raw v, raw pre-norm k, per-K log-decay gate ``gk`` (fp32), beta (fp32)) into
    the per-slot ring at positions ``0..spec_len``;
  * on commit, :func:`commit_kda_replayssm_spec` replays the *accepted* prefix
    ``0..accept_len`` from the persistent checkpoint ``h0`` into ``h0`` in place —
    ``h0`` is always the current committed state, so the next verify reads it
    directly as its initial state (no lag, no chunked reconstruction).

The exact-fold is a BITWISE CLONE of ``fused_recurrent_gated_delta_rule_fwd_kernel``'s
``IS_KDA`` branch (fused_recurrent.py): same full-K fp32 rows with num_warps=1, so
each V column's K reduction matches; BV only partitions independent V columns
across programs and need not match the recurrent kernel's. Same division-form L2
norm (eps inside sqrt), same per-K gate decay ``h *= exp(gk)``, same
decay -> delta -> rank-1 op order. Given identical inputs the folded checkpoint
is bit-identical to the recurrent baseline's committed state (the delta-rule
recurrence is contractive, so no length-dependent error). Do NOT reorder into
tl.dot / reciprocal-multiply; keep num_warps=1 so the reduction trees match.

Linear chain only (dspark γ chain, topk<=1).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

# Measured on GB300 = 8, SM107 (VR200) = 16 (K=V=128). On gfx950 (MI355X), BV=32
# with num_warps=2 + streaming (.cs) h0 load/store and cached (.ca) ring reads
# halves redundant k/gk/beta traffic and avoids MALL write-allocate thrashing
# (~95% of raw HBM3e RMW ceiling, -106..-248 us/step at B=64..120, max_diff <= 1 ULP).
KDA_FOLD_BLOCK_V = 8
KDA_FOLD_BLOCK_V_SM107 = 16
KDA_FOLD_BLOCK_V_HIP = 32


def _fold_launch_config() -> tuple[int, bool, int]:
    """(block_v, transposed_tile, num_stages) of the fold launch on this arch."""
    arch = current_arch()
    if arch.hip:
        # V-major tile: stride-1 K is the inner axis, so gfx950 loads 16 B vectors
        return KDA_FOLD_BLOCK_V_HIP, True, 2
    if arch.is_sm(10, 7):
        return KDA_FOLD_BLOCK_V_SM107, False, 3
    return KDA_FOLD_BLOCK_V, False, 3


@triton.jit
def kda_replayssm_exact_fold_kernel(
    h0,  # [num_slots, HV, V, K] fp32 checkpoint (folded in place)
    rawv_cache,  # [num_slots, HV, L, V]  raw v
    rawk_cache,  # [num_slots, H,  L, K]  raw pre-norm k
    gk_cache,  # [num_slots, HV, L, K]  fp32 per-K log-decay gate
    beta_cache,  # [num_slots, HV, L]     fp32 beta
    ssm_state_indices,  # [B] int  physical slot per request
    accept_lens,  # [B] int  committed prefix length per request
    mamba_track_indices,  # [B] int  extra_buffer track slot (or NULL) per request
    mamba_steps_to_track,  # [B] int  crossing step (or -1) per request
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_gk_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_gk_layer: tl.constexpr,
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
    ring_indices,
    stride_ring: tl.constexpr,
    SEPARATE_RING_INDEX: tl.constexpr,
    TRANSPOSED_TILE: tl.constexpr = False,
    ONLY_TRACK_CROSSING: tl.constexpr = False,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    # program_id(2) packs (layer, v-head): layer-major so a single launch folds
    # all KDA layers. num_layers=1 launches (per-layer entry) keep i_layer == 0.
    i_hvl = tl.program_id(2)
    # int64: layer stride * i_layer overflows int32 at K3 scale (69 layers x
    # ~34M-element per-layer stride > 2^31).
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)
    # Shift the layer-indexed bases once; every pointer below is layer-relative.
    h0 = h0 + i_layer * stride_state_layer
    rawv_cache = rawv_cache + i_layer * stride_rawv_layer
    rawk_cache = rawk_cache + i_layer * stride_rawk_layer
    gk_cache = gk_cache + i_layer * stride_gk_layer
    beta_cache = beta_cache + i_layer * stride_beta_layer

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    if SEPARATE_RING_INDEX:
        ring_idx = tl.load(ring_indices + i_n * stride_ring).to(tl.int64)
        # Padding rows are -1. A negative slot aliases request 0's ring.
        if ring_idx < 0:
            return
    else:
        ring_idx = state_idx
    n_commit = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
    if n_commit <= 0:
        return

    # extra_buffer: snapshot the interval-crossing state into the track ping-pong
    # slot on the step it crosses (mask-gated: -1 track step / NULL slot = skip).
    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
        if ONLY_TRACK_CROSSING:
            if (track_step < 0) or (track_idx <= NULL_BLOCK_ID):
                return
    else:
        if ONLY_TRACK_CROSSING:
            return
        track_idx = NULL_BLOCK_ID
        track_step = -1

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    if TRANSPOSED_TILE:
        # [BV, BK] tile: V rows / K cols so stride-1 K is the inner contiguous
        # Triton axis for coalesced 16-byte vector loads/stores on gfx950.
        mask_h = mask_v[:, None] & mask_k[None, :]
        p_h0 = (
            h0
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[:, None] * K
            + o_k[None, :]
        )
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]
        # [BK, BV] tile: K rows / V cols, matching the recurrent baseline's memory
        # offset (v * K + k, K contiguous).
        p_h0 = (
            h0
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[None, :] * K
            + o_k[:, None]
        )
    if TRANSPOSED_TILE:
        b_h = tl.load(p_h0, mask=mask_h, other=0.0, cache_modifier=".cs").to(tl.float32)
    else:
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    p_k = rawk_cache + ring_idx * stride_rawk_slot + i_h * MAX_CACHE_LEN * K + o_k
    p_v = rawv_cache + ring_idx * stride_rawv_slot + i_hv * MAX_CACHE_LEN * V + o_v
    p_g = gk_cache + ring_idx * stride_gk_slot + i_hv * MAX_CACHE_LEN * K + o_k
    p_b = beta_cache + ring_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN
    if TRANSPOSED_TILE:
        nxt_k = tl.load(p_k, mask=mask_k, other=0.0, cache_modifier=".ca")
        nxt_v = tl.load(p_v, mask=mask_v, other=0.0, cache_modifier=".ca")
        nxt_g = tl.load(p_g, mask=mask_k, other=0.0, cache_modifier=".ca")
        nxt_b = tl.load(p_b, cache_modifier=".ca")
    else:
        nxt_k = tl.load(p_k, mask=mask_k, other=0.0)
        nxt_v = tl.load(p_v, mask=mask_v, other=0.0)
        nxt_g = tl.load(p_g, mask=mask_k, other=0.0)
        nxt_b = tl.load(p_b)
    for t in range(0, n_commit):
        b_k = nxt_k.to(tl.float32)
        b_v = nxt_v.to(tl.float32)
        b_gk = nxt_g.to(tl.float32)
        b_beta = nxt_b.to(tl.float32)
        has_next = t + 1 < n_commit
        if TRANSPOSED_TILE:
            nxt_k = tl.load(
                p_k + (t + 1) * K,
                mask=mask_k & has_next,
                other=0.0,
                cache_modifier=".ca",
            )
            nxt_v = tl.load(
                p_v + (t + 1) * V,
                mask=mask_v & has_next,
                other=0.0,
                cache_modifier=".ca",
            )
            nxt_g = tl.load(
                p_g + (t + 1) * K,
                mask=mask_k & has_next,
                other=0.0,
                cache_modifier=".ca",
            )
            nxt_b = tl.load(
                p_b + (t + 1), mask=has_next, other=0.0, cache_modifier=".ca"
            )
        else:
            nxt_k = tl.load(p_k + (t + 1) * K, mask=mask_k & has_next, other=0.0)
            nxt_v = tl.load(p_v + (t + 1) * V, mask=mask_v & has_next, other=0.0)
            nxt_g = tl.load(p_g + (t + 1) * K, mask=mask_k & has_next, other=0.0)
            nxt_b = tl.load(p_b + (t + 1), mask=has_next, other=0.0)

        # --- verbatim recurrent update, IS_KDA branch (see module docstring) ---
        if USE_QK_L2NORM_IN_KERNEL:
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        if TRANSPOSED_TILE:
            b_h *= tl.exp(b_gk[None, :])  # per-K gate decay, broadcast over V
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]
        else:
            b_h *= tl.exp(b_gk[:, None])  # per-K gate decay, broadcast over V
            b_v -= tl.sum(b_h * b_k[:, None], 0)
            b_v *= b_beta
            b_h += b_k[:, None] * b_v[None, :]

        # Interval-crossing snapshot -> track slot (state AFTER step `track_step`).
        if HAS_TRACK:
            if (t == track_step) and (track_idx > NULL_BLOCK_ID):
                if TRANSPOSED_TILE:
                    p_track = (
                        h0
                        + track_idx * stride_state_slot
                        + i_hv * V * K
                        + o_v[:, None] * K
                        + o_k[None, :]
                    )
                else:
                    p_track = (
                        h0
                        + track_idx * stride_state_slot
                        + i_hv * V * K
                        + o_v[None, :] * K
                        + o_k[:, None]
                    )
                if TRANSPOSED_TILE:
                    tl.store(
                        p_track,
                        b_h.to(h0.dtype.element_ty),
                        mask=mask_h,
                        cache_modifier=".cs",
                    )
                else:
                    tl.store(
                        p_track,
                        b_h.to(h0.dtype.element_ty),
                        mask=mask_h,
                    )

    if TRANSPOSED_TILE:
        tl.store(
            p_h0,
            b_h.to(p_h0.dtype.element_ty),
            mask=mask_h,
            cache_modifier=".cs",
        )
    else:
        tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


def commit_kda_replayssm_spec(
    checkpoint_state: torch.Tensor,  # [num_slots, HV, V, K] fp32, folded in place
    rawv_cache: torch.Tensor,  # [num_slots, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_slots, H,  L, K]
    gk_cache: torch.Tensor,  # [num_slots, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_slots, HV, L]    fp32
    ssm_state_indices: torch.Tensor,  # [B] int
    accept_lens: torch.Tensor,  # [B] int  (incl. the bonus token)
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,  # [B] extra_buffer track slot
    mamba_steps_to_track: torch.Tensor | None = None,  # [B] crossing step (or -1)
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    ring_indices: torch.Tensor | None = None,
    only_track_crossing: bool = False,
) -> None:
    """Replay each request's accepted window into its fp32 checkpoint in place.

    Full-K rows with num_warps=1 keep each V column's K reduction identical to the
    recurrent kernel, so the folded checkpoint is bit-identical to the recurrent
    baseline's committed state for any BV. With extra_buffer (mamba_track_indices
    given) the same replay snapshots the interval-crossing state into the track
    slot in one pass, so no separate track scatter / force-flush is needed.
    """
    num_slots, HV, V, K = checkpoint_state.shape
    B = ssm_state_indices.shape[0]
    BK = triton.next_power_of_2(K)
    block_v, transposed_tile, num_stages = _fold_launch_config()
    BV = min(triton.next_power_of_2(V), block_v)
    grid = (triton.cdiv(V, BV), B, HV)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_idx_t = mamba_track_indices
        steps_t = mamba_steps_to_track
        stride_track = track_idx_t.stride(0)
        stride_steps = steps_t.stride(0)
    else:
        track_idx_t = ssm_state_indices  # unused (HAS_TRACK False); pass a valid ptr
        steps_t = accept_lens
        stride_track = 0
        stride_steps = 0
    kda_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        track_idx_t,
        steps_t,
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        gk_cache.stride(0),
        beta_cache.stride(0),
        0,  # stride_*_layer unused: single-layer entry, i_layer == 0
        0,
        0,
        0,
        0,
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
        ring_indices=ssm_state_indices if ring_indices is None else ring_indices,
        stride_ring=0 if ring_indices is None else ring_indices.stride(0),
        SEPARATE_RING_INDEX=ring_indices is not None,
        TRANSPOSED_TILE=transposed_tile,
        num_warps=2 if (transposed_tile and BV >= 32) else 1,
        num_stages=num_stages,
    )


@triton.jit
def _kda_replayssm_track_crossing_fold_kernel(
    h0,  # [num_layers, num_slots, HV, V, K]
    rawv_cache,  # [num_layers, num_slots, HV, L, V]
    rawk_cache,  # [num_layers, num_slots, H,  L, K]
    gk_cache,  # [num_layers, num_slots, HV, L, K]
    beta_cache,  # [num_layers, num_slots, HV, L]
    ssm_state_indices,  # [B] int
    accept_lens,  # [B] int
    mamba_track_indices,  # [B] int
    mamba_steps_to_track,  # [B] int
    num_layers,
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_gk_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_gk_layer: tl.constexpr,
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
    LAYER_CHUNKS: tl.constexpr,
    TRANSPOSED_TILE: tl.constexpr = False,
):
    """Low-CTA-count fold for lazy-fold mode when only track-crossing requests (~0.5%)
    need eager folding across all layers. Non-crossing requests exit before touching any
    layer, slashing empty-CTA dispatch overhead by ~17x vs a full (NL*B*HV) grid."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_ch_hv = tl.program_id(2)
    i_chunk = i_ch_hv // HV
    i_hv = i_ch_hv % HV
    i_h = i_hv // (HV // H)

    track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
    track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
    if (track_step < 0) or (track_idx <= NULL_BLOCK_ID):
        return
    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_commit = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
    if n_commit <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    if TRANSPOSED_TILE:
        mask_h = mask_v[:, None] & mask_k[None, :]
        h_off = state_idx * stride_state_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        tr_off = track_idx * stride_state_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]
        h_off = state_idx * stride_state_slot + i_hv * V * K + o_v[None, :] * K + o_k[:, None]
        tr_off = track_idx * stride_state_slot + i_hv * V * K + o_v[None, :] * K + o_k[:, None]

    k_off = state_idx * stride_rawk_slot + i_h * MAX_CACHE_LEN * K + o_k
    v_off = state_idx * stride_rawv_slot + i_hv * MAX_CACHE_LEN * V + o_v
    g_off = state_idx * stride_gk_slot + i_hv * MAX_CACHE_LEN * K + o_k
    b_off = state_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN

    for i_l in range(i_chunk, num_layers, LAYER_CHUNKS):
        l64 = i_l.to(tl.int64)
        p_h0 = h0 + l64 * stride_state_layer + h_off
        p_tr = h0 + l64 * stride_state_layer + tr_off
        p_k = rawk_cache + l64 * stride_rawk_layer + k_off
        p_v = rawv_cache + l64 * stride_rawv_layer + v_off
        p_g = gk_cache + l64 * stride_gk_layer + g_off
        p_b = beta_cache + l64 * stride_beta_layer + b_off
        if TRANSPOSED_TILE:
            b_h = tl.load(p_h0, mask=mask_h, other=0.0, cache_modifier=".cs").to(tl.float32)
        else:
            b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
        for t in range(0, n_commit):
            b_k = tl.load(p_k + t * K, mask=mask_k, other=0.0).to(tl.float32)
            b_v = tl.load(p_v + t * V, mask=mask_v, other=0.0).to(tl.float32)
            b_gk = tl.load(p_g + t * K, mask=mask_k, other=0.0).to(tl.float32)
            b_beta = tl.load(p_b + t).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
            if TRANSPOSED_TILE:
                b_h *= tl.exp(b_gk[None, :])
                b_v -= tl.sum(b_h * b_k[None, :], 1)
                b_v *= b_beta
                b_h += b_v[:, None] * b_k[None, :]
            else:
                b_h *= tl.exp(b_gk[:, None])
                b_v -= tl.sum(b_h * b_k[:, None], 0)
                b_v *= b_beta
                b_h += b_k[:, None] * b_v[None, :]
            if t == track_step:
                if TRANSPOSED_TILE:
                    tl.store(p_tr, b_h.to(h0.dtype.element_ty), mask=mask_h, cache_modifier=".cs")
                else:
                    tl.store(p_tr, b_h.to(h0.dtype.element_ty), mask=mask_h)
        if TRANSPOSED_TILE:
            tl.store(p_h0, b_h.to(h0.dtype.element_ty), mask=mask_h, cache_modifier=".cs")
        else:
            tl.store(p_h0, b_h.to(h0.dtype.element_ty), mask=mask_h)


def commit_kda_replayssm_spec_all_layers(
    checkpoint_state: torch.Tensor,  # [num_layers, num_slots, HV, V, K] fp32, in place
    rawv_cache: torch.Tensor,  # [num_layers, num_slots, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_layers, num_slots, H,  L, K]
    gk_cache: torch.Tensor,  # [num_layers, num_slots, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_layers, num_slots, HV, L]    fp32
    ssm_state_indices: torch.Tensor,  # [B] int   (shared across layers)
    accept_lens: torch.Tensor,  # [B] int
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    ring_indices: torch.Tensor | None = None,
    only_track_crossing: bool = False,
) -> None:
    """Fold every layer's accepted window in a single launch.

    Replaces the per-layer Python loop over commit_kda_replayssm_spec (one launch
    per KDA layer -> ~69 tiny eager launches at bs=1, dispatch-bound). The layer
    is packed into the head grid axis (program_id(2) = layer * HV + head), so the
    result is bit-identical to the loop -- each (layer, head, v-tile) block runs
    the same per-slot recurrent replay. ssm_state_indices / accept_lens / track
    are per-request and shared across layers.
    """
    num_layers, num_slots, HV, V, K = checkpoint_state.shape
    B = ssm_state_indices.shape[0]
    BK = triton.next_power_of_2(K)
    block_v, transposed_tile, num_stages = _fold_launch_config()
    BV = min(triton.next_power_of_2(V), block_v)
    grid = (triton.cdiv(V, BV), B, HV * num_layers)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_idx_t = mamba_track_indices
        steps_t = mamba_steps_to_track
        stride_track = track_idx_t.stride(0)
        stride_steps = steps_t.stride(0)
    else:
        track_idx_t = ssm_state_indices  # unused (HAS_TRACK False); valid ptr
        steps_t = accept_lens
        stride_track = 0
        stride_steps = 0
    if only_track_crossing:
        if not has_track or num_layers == 0 or B == 0:
            return
        layer_chunks = min(4, num_layers)
        grid_tc = (triton.cdiv(V, BV), B, HV * layer_chunks)
        _kda_replayssm_track_crossing_fold_kernel[grid_tc](
            checkpoint_state,
            rawv_cache,
            rawk_cache,
            gk_cache,
            beta_cache,
            ssm_state_indices,
            accept_lens,
            track_idx_t,
            steps_t,
            num_layers,
            checkpoint_state.stride(1),
            rawv_cache.stride(1),
            rawk_cache.stride(1),
            gk_cache.stride(1),
            beta_cache.stride(1),
            checkpoint_state.stride(0),
            rawv_cache.stride(0),
            rawk_cache.stride(0),
            gk_cache.stride(0),
            beta_cache.stride(0),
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
            LAYER_CHUNKS=layer_chunks,
            TRANSPOSED_TILE=transposed_tile,
            num_warps=2 if (transposed_tile and BV >= 32) else 1,
            num_stages=num_stages,
        )
        return
    kda_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        track_idx_t,
        steps_t,
        checkpoint_state.stride(1),
        rawv_cache.stride(1),
        rawk_cache.stride(1),
        gk_cache.stride(1),
        beta_cache.stride(1),
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        gk_cache.stride(0),
        beta_cache.stride(0),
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
        ring_indices=ssm_state_indices if ring_indices is None else ring_indices,
        stride_ring=0 if ring_indices is None else ring_indices.stride(0),
        SEPARATE_RING_INDEX=ring_indices is not None,
        TRANSPOSED_TILE=transposed_tile,
        ONLY_TRACK_CROSSING=only_track_crossing,
        num_warps=2 if (transposed_tile and BV >= 32) else 1,
        num_stages=num_stages,
    )


@triton.jit
def _kda_replayssm_record_pending_kernel(
    ssm_state_indices,
    accept_lens,
    mamba_track_indices,
    mamba_steps_to_track,
    pending_accept_len,
    B,
    stride_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < B
    state_idx = tl.load(
        ssm_state_indices + offs * stride_indices, mask=mask, other=NULL_BLOCK_ID
    ).to(tl.int64)
    n_commit = tl.load(accept_lens + offs * stride_accept, mask=mask, other=0).to(
        tl.int32
    )
    valid = mask & (state_idx > NULL_BLOCK_ID) & (n_commit > 0)
    if HAS_TRACK:
        track_idx = tl.load(
            mamba_track_indices + offs * stride_track, mask=mask, other=NULL_BLOCK_ID
        ).to(tl.int64)
        track_step = tl.load(
            mamba_steps_to_track + offs * stride_steps, mask=mask, other=-1
        ).to(tl.int32)
        crossing = (track_step >= 0) & (track_idx > NULL_BLOCK_ID)
        val = tl.where(crossing, 0, n_commit)
    else:
        val = n_commit
    tl.store(pending_accept_len + state_idx, val, mask=valid)


@triton.jit
def _kda_replayssm_take_pending_kernel(
    slot_indices,
    pending_accept_len,
    out_lens,
    B,
    stride_slots: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < B
    s = tl.load(slot_indices + offs * stride_slots, mask=mask, other=NULL_BLOCK_ID).to(
        tl.int64
    )
    valid = mask & (s > NULL_BLOCK_ID)
    taken = tl.atomic_xchg(pending_accept_len + tl.where(valid, s, 0), 0, mask=valid)
    tl.store(out_lens + offs, tl.where(valid, taken, 0), mask=mask)


@triton.jit
def _kda_replayssm_clear_pending_kernel(
    slot_indices,
    pending_accept_len,
    B,
    stride_slots: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < B
    s = tl.load(slot_indices + offs * stride_slots, mask=mask, other=NULL_BLOCK_ID).to(
        tl.int64
    )
    valid = mask & (s > NULL_BLOCK_ID)
    tl.store(pending_accept_len + s, 0, mask=valid)


def clear_kda_replayssm_pending(
    pending_accept_len: torch.Tensor,
    slot_indices: torch.Tensor,
    *,
    null_block_id: int = -1,
) -> None:
    """Zero pending lazy-fold lengths for all valid slots in ``slot_indices`` (graph-safe)."""
    flat = slot_indices.reshape(-1)
    B = flat.shape[0]
    if B == 0:
        return
    if flat.device != pending_accept_len.device:
        flat = flat.to(device=pending_accept_len.device, non_blocking=True)
    BLOCK = 64
    _kda_replayssm_clear_pending_kernel[(triton.cdiv(B, BLOCK),)](
        flat,
        pending_accept_len,
        B,
        flat.stride(0),
        NULL_BLOCK_ID=null_block_id,
        BLOCK=BLOCK,
    )


def flush_kda_replayssm_pending_all_layers(
    spec_state,
    slot_indices: torch.Tensor,
    pending_accept_len: torch.Tensor,
    *,
    start_layer: int = 0,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
) -> None:
    """Atomically claim and fold any pending lazy-fold steps for ``slot_indices``.

    Graph-safe (no host sync) and duplicate-slot-safe via ``atomic_xchg(..., 0)``.
    Slots whose pending length is 0 return immediately without touching ``temporal``.
    """
    flat = slot_indices.reshape(-1)
    B = flat.shape[0]
    if B == 0 or start_layer >= spec_state.temporal.shape[0]:
        return
    if flat.device != pending_accept_len.device:
        flat = flat.to(device=pending_accept_len.device, non_blocking=True)
    taken_lens = torch.empty((B,), dtype=torch.int32, device=pending_accept_len.device)
    BLOCK = 64
    _kda_replayssm_take_pending_kernel[(triton.cdiv(B, BLOCK),)](
        flat,
        pending_accept_len,
        taken_lens,
        B,
        flat.stride(0),
        NULL_BLOCK_ID=null_block_id,
        BLOCK=BLOCK,
    )
    L = spec_state.replayssm_rawv.shape[-2]
    num_k_heads = spec_state.replayssm_rawk.shape[2]
    commit_kda_replayssm_spec_all_layers(
        checkpoint_state=spec_state.temporal[start_layer:],
        rawv_cache=spec_state.replayssm_rawv[start_layer:],
        rawk_cache=spec_state.replayssm_rawk[start_layer:],
        gk_cache=spec_state.replayssm_g[start_layer:],
        beta_cache=spec_state.replayssm_beta[start_layer:],
        ssm_state_indices=flat,
        accept_lens=taken_lens,
        max_cache_len=L,
        num_k_heads=num_k_heads,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        null_block_id=null_block_id,
    )


def commit_kda_replayssm_after_verify(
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
    pending_accept_len: torch.Tensor | None = None,
    lazy_start_layer: int = 0,
    ssm_committed_in_verify: bool = False,
    conv_raw_indices: bool = False,
) -> None:
    """Fold each layer's accepted window into `temporal` and roll back conv.

    ``ssm_committed_in_verify``: the verify already updated `temporal` in place
    (see the srt predicate ``kda_replayssm_verify_commits_in_place``), so only
    the track snapshot is still due.

    Single commit entry point shared by the generic spec_utils commit and the
    dspark/dflash direct `update_mamba_state_after_mtp_verify` path. The SSM state
    lives in the per-slot ring (written during verify); the fold replays the
    accepted prefix into the fp32 checkpoint, so `temporal` stays current. Conv
    still needs its usual accept-rollback.

    When ``pending_accept_len`` is provided (and the ring is slot-scoped),
    layers ``lazy_start_layer:`` defer their fold into ``pending_accept_len[slot]``
    for the next wide verify step's ``kda_wide`` launch to fold in-register while
    overlapping the writeback; any request crossing a radix track boundary still
    folds eagerly so its track slot is immediately current for radix/HiCache.
    """
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
        track_ssm_states_all_layers,
    )

    L = spec_state.replayssm_rawv.shape[-2]
    num_k_heads = spec_state.replayssm_rawk.shape[2]
    if ssm_committed_in_verify:
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            # One-token verify: step 0 = snapshot, -1 = skip. Slots <= null_block_id
            # (-1 padding) are skipped by check_freed_slots.
            track_ssm_states_all_layers(
                spec_state.temporal,
                state_batch_indices,
                mamba_steps_to_track == 0,
                mamba_track_indices,
                state_batch_indices.shape[0],
                check_freed_slots=True,
            )
    elif pending_accept_len is not None and ring_indices is None:
        num_layers = spec_state.temporal.shape[0]
        sl = max(0, min(int(lazy_start_layer), num_layers))
        if sl > 0:
            # Uncovered prefix layers (e.g. Kimi-K3.1 layer 0 dense-MLP KDA)
            # fold eagerly so they are immediately up to date on the next step.
            commit_kda_replayssm_spec_all_layers(
                checkpoint_state=spec_state.temporal[:sl],
                rawv_cache=spec_state.replayssm_rawv[:sl],
                rawk_cache=spec_state.replayssm_rawk[:sl],
                gk_cache=spec_state.replayssm_g[:sl],
                beta_cache=spec_state.replayssm_beta[:sl],
                ssm_state_indices=state_batch_indices,
                accept_lens=accept_lens,
                max_cache_len=L,
                num_k_heads=num_k_heads,
                mamba_track_indices=mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                null_block_id=null_block_id,
            )
        if sl < num_layers:
            B = state_batch_indices.shape[0]
            has_track = (
                mamba_track_indices is not None and mamba_steps_to_track is not None
            )
            if B > 0:
                track_idx_t = (
                    mamba_track_indices if has_track else state_batch_indices
                )
                steps_t = mamba_steps_to_track if has_track else accept_lens
                BLOCK = 64
                _kda_replayssm_record_pending_kernel[(triton.cdiv(B, BLOCK),)](
                    state_batch_indices,
                    accept_lens,
                    track_idx_t,
                    steps_t,
                    pending_accept_len,
                    B,
                    state_batch_indices.stride(0),
                    accept_lens.stride(0),
                    track_idx_t.stride(0) if has_track else 0,
                    steps_t.stride(0) if has_track else 0,
                    NULL_BLOCK_ID=null_block_id,
                    HAS_TRACK=has_track,
                    BLOCK=BLOCK,
                )
                if has_track:
                    commit_kda_replayssm_spec_all_layers(
                        checkpoint_state=spec_state.temporal[sl:],
                        rawv_cache=spec_state.replayssm_rawv[sl:],
                        rawk_cache=spec_state.replayssm_rawk[sl:],
                        gk_cache=spec_state.replayssm_g[sl:],
                        beta_cache=spec_state.replayssm_beta[sl:],
                        ssm_state_indices=state_batch_indices,
                        accept_lens=accept_lens,
                        max_cache_len=L,
                        num_k_heads=num_k_heads,
                        mamba_track_indices=mamba_track_indices,
                        mamba_steps_to_track=mamba_steps_to_track,
                        null_block_id=null_block_id,
                        only_track_crossing=True,
                    )
    else:
        commit_kda_replayssm_spec_all_layers(
            checkpoint_state=spec_state.temporal,
            rawv_cache=spec_state.replayssm_rawv,
            rawk_cache=spec_state.replayssm_rawk,
            gk_cache=spec_state.replayssm_g,
            beta_cache=spec_state.replayssm_beta,
            ssm_state_indices=state_batch_indices,
            accept_lens=accept_lens,
            max_cache_len=L,
            num_k_heads=num_k_heads,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=null_block_id,
            ring_indices=ring_indices,
        )
    # Conv rollback + track-slot conv snapshot, per conv group (fold already did
    # the ssm side via HAS_TRACK). Loop mirrors the recurrent commit's zip; track
    # scatter is mask-gated (step -1 => skip).
    for conv_states, interm_conv in zip(
        spec_state.conv, spec_state.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            interm_conv,
            state_batch_indices,
            last_correct_step_indices,
            src_indices_raw,
            raw_indices=conv_raw_indices,
        )
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            fused_conv_window_scatter_with_mask(
                conv_states,
                interm_conv,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
                raw_indices=conv_raw_indices,
            )
