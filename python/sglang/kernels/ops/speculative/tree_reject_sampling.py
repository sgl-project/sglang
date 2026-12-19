"""Triton rejection sampling and fused draft proposal sampling for sampled EAGLE trees.

Implements:
1. ``softmax_gumbel_topk_triton``: Fused two-pass temperature softmax +
   positive-support-aligned log-space Gumbel without-replacement top-k
   (``2 <= k <= 8``) using PyTorch's CUDA-graph-safe Philox RNG state,
   eliminating intermediate ``(rows, V_d)`` allocations and running 4-6x
   faster than unfused ops.
2. ``tree_speculative_sampling_triton``: Exact token-level recursive rejection
   sampling without replacement (RRSw, ``block_verification=False``) and exact
   tree block verification (Tree HSD, Algorithm 3 of Hierarchical Speculative
   Decoding, ICLR 2026 Oral / arXiv:2601.05724, ``block_verification=True``)
   on sampled draft trees with:
   - Zero-scatter reduced-vocabulary lookup (``USE_T2D``) over compact
     ``(bs, R, V_d)`` draft probabilities.
   - Zero ``residual_buf`` in-register residual recurrence over ``<= k`` scalar
     triples ``(inv_S, inv_Z, rej_tok)``.
   - Decoupled walk and final bonus sampling with low-batch vocabulary tiling
     (``batch_size < num_SMs``) bit-for-bit equal to single-CTA sampling.
   - Low-batch first-spine parallel residual mass precomputation for Tree HSD
     (``batch_size < min(num_SMs, 32)``) with early exit on full-spine accepts,
     upper ``rho >= 1``, and ``coin >= rho``.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_gumbel_topk_kernel(
    Logits,
    Temps,
    TopKs,
    SeedPtr,
    OffsetPtr,
    OutProbs,
    OutTopkP,
    OutTopkIdx,
    seed_scalar,
    offset_scalar,
    stride_l_b,
    stride_p_b,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SAMPLES: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    HAS_TOP_KS: tl.constexpr,
    GRAPH_RNG: tl.constexpr,
):
    """Fused temperature softmax + positive-support Gumbel top-k (2 <= k <= 8).

    Pass 1 computes exact online row max and sum_exp of scaled logits.
    Pass 2 writes fp32 ``probs`` once and merges the top-``NUM_SAMPLES``
    without-replacement draws (or deterministic top-k for ``top_k <= 1`` rows)
    directly in registers using PyTorch's CUDA-graph-safe Philox RNG state.
    """
    row = tl.program_id(0).to(tl.int64)
    temp = tl.load(Temps + row).to(tl.float32)
    safe_temp = tl.where(temp > 0.0, temp, 1.0)
    inv_temp = 1.0 / safe_temp

    is_greedy = tl.zeros((), dtype=tl.int1)
    if HAS_TOP_KS:
        is_greedy = tl.load(TopKs + row) <= 1

    zero64 = tl.zeros((), dtype=tl.int64)
    if GRAPH_RNG:
        rng_seed = tl.load(SeedPtr).to(tl.int64)
        rng_off = tl.load(OffsetPtr).to(tl.int64) + (zero64 + offset_scalar)
    else:
        rng_seed = zero64 + seed_scalar
        rng_off = zero64 + offset_scalar

    # Distinct 64-bit Philox key per (call, row); element offset stays in [0, V).
    row_key = rng_seed ^ (rng_off * 0x517CC1B727220A95) ^ (row * 0x2545F4914F6CDD1D)

    l_base = Logits + row * stride_l_b
    p_base = OutProbs + row * stride_p_b

    # Pass 1: online max and sum_exp over scaled logits.
    row_max = tl.full((), float("-inf"), dtype=tl.float32)
    row_sum = tl.zeros((), dtype=tl.float32)
    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        offs = v_start + tl.arange(0, BLOCK_V)
        mask = offs < VOCAB_SIZE
        x = (
            tl.load(l_base + offs, mask=mask, other=float("-inf")).to(tl.float32)
            * inv_temp
        )
        tile_max = tl.max(x, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        safe_old = tl.where(row_max == float("-inf"), 0.0, row_max - new_max)
        safe_x = tl.where(mask & (x > float("-inf")), x - new_max, float("-inf"))
        row_sum = row_sum * tl.where(
            row_max == float("-inf"), 0.0, tl.exp(safe_old)
        ) + tl.sum(tl.where(mask, tl.exp(safe_x), 0.0), axis=0)
        row_max = new_max

    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    neg_inf = tl.full((), float("-inf"), dtype=tl.float32)

    b0 = neg_inf
    b1 = neg_inf
    b2 = neg_inf
    b3 = neg_inf
    i0 = tl.zeros((), dtype=tl.int32)
    i1 = tl.zeros((), dtype=tl.int32)
    i2 = tl.zeros((), dtype=tl.int32)
    i3 = tl.zeros((), dtype=tl.int32)
    p0 = tl.zeros((), dtype=tl.float32)
    p1 = tl.zeros((), dtype=tl.float32)
    p2 = tl.zeros((), dtype=tl.float32)
    p3 = tl.zeros((), dtype=tl.float32)
    if MAX_SLOTS == 8:
        b4 = neg_inf
        b5 = neg_inf
        b6 = neg_inf
        b7 = neg_inf
        i4 = tl.zeros((), dtype=tl.int32)
        i5 = tl.zeros((), dtype=tl.int32)
        i6 = tl.zeros((), dtype=tl.int32)
        i7 = tl.zeros((), dtype=tl.int32)
        p4 = tl.zeros((), dtype=tl.float32)
        p5 = tl.zeros((), dtype=tl.float32)
        p6 = tl.zeros((), dtype=tl.float32)
        p7 = tl.zeros((), dtype=tl.float32)

    # Pass 2: store fp32 probs once and maintain streaming top-k in registers.
    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        offs = v_start + tl.arange(0, BLOCK_V)
        mask = offs < VOCAB_SIZE
        raw_l = tl.load(l_base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        scaled = raw_l * inv_temp
        shifted = tl.where(
            mask & (scaled > float("-inf")) & (row_max > float("-inf")),
            scaled - row_max,
            float("-inf"),
        )
        prob = tl.where(mask, tl.exp(shifted) * inv_sum, 0.0)
        tl.store(p_base + offs, prob, mask=mask)

        u = tl.rand(row_key, offs)
        u_safe = tl.maximum(u, 2.9802322e-8)  # 2^-25 -> strictly in (0, 1)
        exp_n = tl.maximum(-tl.log(u_safe), 5.9604645e-8)  # 2^-24 clamp
        # Zero-prob tokens get exact distinct tie-break scores below any positive
        # support Gumbel key (shifted >= -104, -log(exp_n) >= -4.3 >> -1e6).
        fallback_score = -1000000.0 - offs.to(tl.float32)
        gumbel_score = tl.where(prob > 0.0, shifted - tl.log(exp_n), fallback_score)
        greedy_score = tl.where(raw_l > float("-inf"), shifted, fallback_score)
        cur_score = tl.where(
            mask, tl.where(is_greedy, greedy_score, gumbel_score), neg_inf
        )

        for _ in tl.static_range(NUM_SAMPLES):
            cand_val = tl.max(cur_score, axis=0)
            cand_pos = tl.argmax(cur_score, axis=0)
            cand_id = v_start + cand_pos
            cand_p = tl.sum(tl.where(offs == cand_id, prob, 0.0), axis=0)
            cur_score = tl.where(offs == cand_id, neg_inf, cur_score)

            if MAX_SLOTS == 4:
                if cand_val > b0:
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = b1, i1, p1
                    b1, i1, p1 = b0, i0, p0
                    b0, i0, p0 = cand_val, cand_id, cand_p
                elif cand_val > b1:
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = b1, i1, p1
                    b1, i1, p1 = cand_val, cand_id, cand_p
                elif cand_val > b2:
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = cand_val, cand_id, cand_p
                elif cand_val > b3:
                    b3, i3, p3 = cand_val, cand_id, cand_p
            else:
                if cand_val > b0:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = b4, i4, p4
                    b4, i4, p4 = b3, i3, p3
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = b1, i1, p1
                    b1, i1, p1 = b0, i0, p0
                    b0, i0, p0 = cand_val, cand_id, cand_p
                elif cand_val > b1:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = b4, i4, p4
                    b4, i4, p4 = b3, i3, p3
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = b1, i1, p1
                    b1, i1, p1 = cand_val, cand_id, cand_p
                elif cand_val > b2:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = b4, i4, p4
                    b4, i4, p4 = b3, i3, p3
                    b3, i3, p3 = b2, i2, p2
                    b2, i2, p2 = cand_val, cand_id, cand_p
                elif cand_val > b3:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = b4, i4, p4
                    b4, i4, p4 = b3, i3, p3
                    b3, i3, p3 = cand_val, cand_id, cand_p
                elif cand_val > b4:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = b4, i4, p4
                    b4, i4, p4 = cand_val, cand_id, cand_p
                elif cand_val > b5:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = b5, i5, p5
                    b5, i5, p5 = cand_val, cand_id, cand_p
                elif cand_val > b6:
                    b7, i7, p7 = b6, i6, p6
                    b6, i6, p6 = cand_val, cand_id, cand_p
                elif cand_val > b7:
                    b7, i7, p7 = cand_val, cand_id, cand_p

    out_off = row * NUM_SAMPLES
    tl.store(OutTopkP + out_off + 0, p0)
    tl.store(OutTopkIdx + out_off + 0, i0.to(tl.int64))
    if NUM_SAMPLES >= 2:
        tl.store(OutTopkP + out_off + 1, p1)
        tl.store(OutTopkIdx + out_off + 1, i1.to(tl.int64))
    if NUM_SAMPLES >= 3:
        tl.store(OutTopkP + out_off + 2, p2)
        tl.store(OutTopkIdx + out_off + 2, i2.to(tl.int64))
    if NUM_SAMPLES >= 4:
        tl.store(OutTopkP + out_off + 3, p3)
        tl.store(OutTopkIdx + out_off + 3, i3.to(tl.int64))
    if MAX_SLOTS == 8:
        if NUM_SAMPLES >= 5:
            tl.store(OutTopkP + out_off + 4, p4)
            tl.store(OutTopkIdx + out_off + 4, i4.to(tl.int64))
        if NUM_SAMPLES >= 6:
            tl.store(OutTopkP + out_off + 5, p5)
            tl.store(OutTopkIdx + out_off + 5, i5.to(tl.int64))
        if NUM_SAMPLES >= 7:
            tl.store(OutTopkP + out_off + 6, p6)
            tl.store(OutTopkIdx + out_off + 6, i6.to(tl.int64))
        if NUM_SAMPLES >= 8:
            tl.store(OutTopkP + out_off + 7, p7)
            tl.store(OutTopkIdx + out_off + 7, i7.to(tl.int64))


def can_softmax_gumbel_topk_triton(logits: torch.Tensor, num_samples: int) -> bool:
    """Whether ``softmax_gumbel_topk_triton`` supports ``(logits, num_samples)``."""
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.stride(1) == 1
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 2 <= num_samples <= 8
        and num_samples <= logits.shape[1] <= 15_000_000
    )


def softmax_gumbel_topk_triton(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
    *,
    num_samples: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused temperature softmax + without-replacement Gumbel top-k on CUDA/ROCm.

    Returns ``(probs, topk_p, topk_index)`` with shapes ``(rows, V)``,
    ``(rows, num_samples)``, ``(rows, num_samples)``. Advances PyTorch's default
    CUDA generator via ``philox_state``, so it is reproducible under
    ``torch.manual_seed`` and draws fresh samples on every CUDA Graph replay.
    """
    rows, vocab_size = logits.shape
    device = logits.device
    out_probs = torch.empty((rows, vocab_size), dtype=torch.float32, device=device)
    out_p = torch.empty((rows, num_samples), dtype=torch.float32, device=device)
    out_idx = torch.empty((rows, num_samples), dtype=torch.int64, device=device)
    if rows == 0:
        return out_probs, out_p, out_idx

    temps_1d = temperatures.reshape(-1).contiguous()
    has_tk = top_ks is not None
    tk_arg = top_ks.reshape(-1).contiguous() if has_tk else out_idx

    generator = torch.cuda.default_generators[device.index]
    seed_t, offset_t, intragraph_t = generator.philox_state(4)
    is_graph_rng = seed_t.is_cuda
    if is_graph_rng:
        seed_ptr = seed_t
        offset_ptr = offset_t
        seed_scalar = 0
        offset_scalar = int(intragraph_t.item())
    else:
        seed_ptr = out_idx  # unused when GRAPH_RNG=False
        offset_ptr = out_idx
        seed_scalar = int(seed_t.item())
        offset_scalar = int(offset_t.item())

    block_v = min(4096, max(triton.next_power_of_2(vocab_size), 64))
    num_warps = 8 if block_v >= 2048 else 4
    max_slots = 4 if num_samples <= 4 else 8

    _fused_softmax_gumbel_topk_kernel[(rows,)](
        logits,
        temps_1d,
        tk_arg,
        seed_ptr,
        offset_ptr,
        out_probs,
        out_p,
        out_idx,
        seed_scalar,
        offset_scalar,
        logits.stride(0),
        out_probs.stride(0),
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        NUM_SAMPLES=num_samples,
        MAX_SLOTS=max_slots,
        HAS_TOP_KS=has_tk,
        GRAPH_RNG=is_graph_rng,
        num_warps=num_warps,
    )
    return out_probs, out_p, out_idx


@triton.jit
def _load_q_tile(
    DraftProbs,
    T2D,
    pid64,
    qrow64,
    v_offsets,
    mask,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    USE_T2D: tl.constexpr,
):
    """Load one vocabulary tile of Q[pid, qrow, :], optionally via target->draft map."""
    dp_base = DraftProbs + pid64 * stride_dp_b + qrow64 * stride_dp_r
    if USE_T2D:
        d_idx = tl.load(T2D + v_offsets, mask=mask, other=-1)
        valid_q = mask & (d_idx >= 0)
        d_safe = tl.where(valid_q, d_idx, 0)
        q_val = tl.load(dp_base + d_safe * stride_dp_v, mask=valid_q, other=0.0).to(
            tl.float32
        )
    else:
        q_val = tl.load(dp_base + v_offsets * stride_dp_v, mask=mask, other=0.0).to(
            tl.float32
        )
    # Treat any non-probability q (NaN, +-inf, <0, >1) as 0 so residual falls back to p.
    return tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)


@triton.jit
def _load_q_scalar(
    DraftProbs,
    T2D,
    pid64,
    qrow64,
    tok64,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    USE_T2D: tl.constexpr,
):
    """Load scalar Q[pid, qrow, tok], returning 0.0 if tok is outside the draft vocab."""
    dp_base = DraftProbs + pid64 * stride_dp_b + qrow64 * stride_dp_r
    if USE_T2D:
        d_idx = tl.load(T2D + tok64)
        valid = d_idx >= 0
        d_safe = tl.where(valid, d_idx, 0).to(tl.int64)
        q_val = tl.load(dp_base + d_safe * stride_dp_v, mask=valid, other=0.0).to(
            tl.float32
        )
    else:
        q_val = tl.load(dp_base + tok64 * stride_dp_v).to(tl.float32)
    return q_val


@triton.jit
def _eval_residual_tile_impl(
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    pid64,
    u64,
    qrow64,
    rho_start,
    sib_idx,
    v_start,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
    COMPUTE_REM_Q: tl.constexpr,
):
    """Evaluate active residual tile R^{(sib_idx)}(v) in registers (zero HBM writes).

    When ``sib_idx == 0`` (leaf or no rejections at ``u``), ``DraftProbs`` is
    not dereferenced and this returns ``rho_start * P[pid, u, v]``.
    When ``COMPUTE_REM_Q=True`` (requires ``sib_idx > 0``), also returns the
    unmasked remaining draft probability mass on this tile so ``z_q`` stays
    free of fp32 cancellation when ``q(top0) == 1.0``.
    """
    v_offsets = v_start + tl.arange(0, BLOCK_V)
    mask = v_offsets < VOCAB_SIZE
    tp_base = TargetProbs + pid64 * stride_tp_b + u64 * stride_tp_s
    p_val = tl.load(tp_base + v_offsets * stride_tp_v, mask=mask, other=0.0).to(
        tl.float32
    )

    r_val = rho_start * p_val
    rem_q = tl.zeros((), dtype=tl.float32)
    if sib_idx > 0:
        q_val = _load_q_tile(
            DraftProbs,
            T2D,
            pid64,
            qrow64,
            v_offsets,
            mask,
            stride_dp_b,
            stride_dp_r,
            stride_dp_v,
            USE_T2D,
        )
        masked = tl.zeros([BLOCK_V], dtype=tl.int1)
        state_base = pid64 * MAX_TOPK
        for m in tl.static_range(MAX_TOPK):
            if m < sib_idx:
                inv_s_m = tl.load(StateInvS + state_base + m)
                inv_z_m = tl.load(StateInvZ + state_base + m)
                rej_m = tl.load(StateRejTok + state_base + m)
                q_m = tl.where(masked, 0.0, q_val) * inv_z_m
                r_val = tl.maximum(r_val - q_m, 0.0) * inv_s_m
                masked = masked | (v_offsets == rej_m)
        if COMPUTE_REM_Q:
            rem_q = tl.sum(tl.where(masked, 0.0, q_val), axis=0)
    return r_val, rem_q


@triton.jit
def _eval_residual_tile(
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    pid64,
    u64,
    qrow64,
    rho_start,
    sib_idx,
    v_start,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    r_val, _ = _eval_residual_tile_impl(
        TargetProbs,
        DraftProbs,
        T2D,
        StateInvS,
        StateInvZ,
        StateRejTok,
        pid64,
        u64,
        qrow64,
        rho_start,
        sib_idx,
        v_start,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_r,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        MAX_TOPK,
        USE_T2D,
        False,
    )
    return r_val


@triton.jit
def _eval_residual_scalar(
    p_x,
    q_x,
    tok32,
    StateInvS,
    StateInvZ,
    StateRejTok,
    pid64,
    rho_start,
    sib_idx,
    MAX_TOPK: tl.constexpr,
):
    """Evaluate R^{(sib_idx)}(tok) and whether tok duplicates a prior rejected sibling."""
    r_val = rho_start * p_x
    is_dup = tl.zeros((), dtype=tl.int1)
    state_base = pid64 * MAX_TOPK
    for m in tl.static_range(MAX_TOPK):
        if m < sib_idx:
            inv_s_m = tl.load(StateInvS + state_base + m)
            inv_z_m = tl.load(StateInvZ + state_base + m)
            rej_m = tl.load(StateRejTok + state_base + m)
            q_m = tl.where(is_dup, 0.0, q_x) * inv_z_m
            r_val = tl.maximum(r_val - q_m, 0.0) * inv_s_m
            is_dup = is_dup | (tok32 == rej_m)
    return r_val, is_dup


@triton.jit
def _tree_rrsw_walk_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    RetriveNextToken,
    RetriveNextSibling,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    DraftProbsRow,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    FinalU,
    FinalQRow,
    FinalLastIdx,
    FinalRho,
    FinalSibIdx,
    FinalNormSum,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_acc_b,
    stride_acc_s,
    stride_nt_b,
    stride_nt_s,
    stride_ns_b,
    stride_ns_s,
    stride_uni_b,
    stride_uni_s,
    stride_row_b,
    stride_row_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Walk one request's sampled draft tree with exact token-level RRSw.

    Commits accepted tokens into ``Predicts``, ``AcceptIndex``, and
    ``AcceptTokenNum``, and publishes the compact final residual state for the
    bonus sampling pass.
    """
    pid64 = tl.program_id(0).to(tl.int64)
    cand_base = Candidates + pid64 * stride_cand_b
    idx_base = RetriveIndex + pid64 * stride_idx_b
    acc_base = AcceptIndex + pid64 * stride_acc_b
    nt_base = RetriveNextToken + pid64 * stride_nt_b
    ns_base = RetriveNextSibling + pid64 * stride_ns_b
    uni_base = UniformSamples + pid64 * stride_uni_b
    row_base = DraftProbsRow + pid64 * stride_row_b
    state_base = pid64 * MAX_TOPK

    root_global_idx = tl.load(idx_base)
    tl.store(acc_base, root_global_idx.to(AcceptIndex.dtype.element_ty))
    last_accepted_global_idx = root_global_idx.to(tl.int64)

    u = tl.zeros((), dtype=tl.int64)
    num_accept = tl.zeros((), dtype=tl.int32)
    sib = tl.load(nt_base).to(tl.int64)
    qrow = tl.load(row_base).to(tl.int64)
    sib_idx = tl.zeros((), dtype=tl.int32)
    z_q = tl.full((), 1.0, dtype=tl.float64)
    rho_start = tl.full((), 1.0, dtype=tl.float32)

    keep_going = ((sib >= 0) & (qrow >= 0)).to(tl.int32)
    one_f32 = tl.full((), 1.0, dtype=tl.float32)
    while keep_going == 1:
        tl.debug_barrier()
        tok = tl.load(cand_base + sib * stride_cand_s).to(tl.int64)
        tok32 = tok.to(tl.int32)
        coin = tl.load(uni_base + sib * stride_uni_s).to(tl.float32)
        p_x = tl.load(
            TargetProbs + pid64 * stride_tp_b + u * stride_tp_s + tok * stride_tp_v
        ).to(tl.float32)
        q_raw = _load_q_scalar(
            DraftProbs,
            T2D,
            pid64,
            qrow,
            tok,
            stride_dp_b,
            stride_dp_r,
            stride_dp_v,
            USE_T2D,
        )
        r_x, is_dup = _eval_residual_scalar(
            p_x,
            q_raw,
            tok32,
            StateInvS,
            StateInvZ,
            StateRejTok,
            pid64,
            rho_start,
            sib_idx,
            MAX_TOPK,
        )
        q_valid = (~is_dup) & (q_raw > 0.0) & (q_raw <= 1.0) & (z_q > 1e-35)
        if q_valid:
            inv_z_cur = (1.0 / z_q).to(tl.float32)
            q_cur = q_raw * inv_z_cur
            if (coin * q_cur) < r_x:
                # Accept child `sib` and descend to its subtree.
                tl.store(
                    Predicts + last_accepted_global_idx,
                    tok.to(Predicts.dtype.element_ty),
                )
                num_accept += 1
                child_global_idx = tl.load(idx_base + sib * stride_idx_s)
                tl.store(
                    acc_base + num_accept.to(tl.int64) * stride_acc_s,
                    child_global_idx.to(AcceptIndex.dtype.element_ty),
                )
                last_accepted_global_idx = child_global_idx.to(tl.int64)
                u = sib
                sib = tl.load(nt_base + u * stride_nt_s).to(tl.int64)
                qrow = tl.load(row_base + u * stride_row_s).to(tl.int64)
                sib_idx = tl.zeros((), dtype=tl.int32)
                z_q = tl.full((), 1.0, dtype=tl.float64)
                keep_going = ((sib >= 0) & (qrow >= 0)).to(tl.int32)
            else:
                # Reject sibling `sib`: advance without-replacement residual.
                next_sib = tl.load(ns_base + sib * stride_ns_s).to(tl.int64)
                if sib_idx < MAX_TOPK:
                    tl.store(StateInvS + state_base + sib_idx.to(tl.int64), one_f32)
                    tl.store(StateInvZ + state_base + sib_idx.to(tl.int64), inv_z_cur)
                    tl.store(StateRejTok + state_base + sib_idx.to(tl.int64), tok32)
                    tl.debug_barrier()
                    if (next_sib >= 0) & (sib_idx + 1 < MAX_TOPK):
                        s_cur = tl.zeros((), dtype=tl.float32)
                        z_q_next = tl.zeros((), dtype=tl.float64)
                        for v_start in range(0, VOCAB_SIZE, BLOCK_REDUCE):
                            val, rem_q_tile = _eval_residual_tile_impl(
                                TargetProbs,
                                DraftProbs,
                                T2D,
                                StateInvS,
                                StateInvZ,
                                StateRejTok,
                                pid64,
                                u,
                                qrow,
                                rho_start,
                                sib_idx + 1,
                                v_start,
                                stride_tp_b,
                                stride_tp_s,
                                stride_tp_v,
                                stride_dp_b,
                                stride_dp_r,
                                stride_dp_v,
                                VOCAB_SIZE,
                                BLOCK_REDUCE,
                                MAX_TOPK,
                                USE_T2D,
                                True,
                            )
                            s_cur += tl.sum(val, axis=0)
                            z_q_next += rem_q_tile.to(tl.float64)
                        if s_cur > 0.0:
                            tl.store(
                                StateInvS + state_base + sib_idx.to(tl.int64),
                                (1.0 / s_cur).to(tl.float32),
                            )
                            sib_idx += 1
                            z_q = z_q_next
                            sib = next_sib
                            keep_going = (z_q > 1e-35).to(tl.int32)
                        else:
                            # Degenerate R == q: keep current well-normalized R.
                            keep_going = tl.zeros((), dtype=tl.int32)
                    else:
                        # Last sibling rejected: leave inv_S=1.0 and let final
                        # bonus sampling compute the normalizer once.
                        sib_idx += 1
                        keep_going = tl.zeros((), dtype=tl.int32)
                else:
                    keep_going = tl.zeros((), dtype=tl.int32)
        else:
            keep_going = tl.zeros((), dtype=tl.int32)
        tl.debug_barrier()

    tl.store(AcceptTokenNum + pid64, num_accept.to(AcceptTokenNum.dtype.element_ty))
    tl.store(FinalU + pid64, u)
    tl.store(FinalQRow + pid64, qrow)
    tl.store(FinalLastIdx + pid64, last_accepted_global_idx)
    tl.store(FinalRho + pid64, rho_start)
    tl.store(FinalSibIdx + pid64, sib_idx)
    tl.store(FinalNormSum + pid64, tl.full((), -1.0, dtype=tl.float32))


@triton.jit
def _sample_final_token_single(
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    pid64,
    u64,
    qrow64,
    rho_start,
    sib_idx,
    coin_final,
    precomputed_norm_sum,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Two-pass CDF inversion of the active final residual inside a single CTA."""
    norm_sum = precomputed_norm_sum
    if norm_sum < 0.0:
        norm_sum = tl.zeros((), dtype=tl.float32)
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            val = _eval_residual_tile(
                TargetProbs,
                DraftProbs,
                T2D,
                StateInvS,
                StateInvZ,
                StateRejTok,
                pid64,
                u64,
                qrow64,
                rho_start,
                sib_idx,
                v_start,
                stride_tp_b,
                stride_tp_s,
                stride_tp_v,
                stride_dp_b,
                stride_dp_r,
                stride_dp_v,
                VOCAB_SIZE,
                BLOCK_V,
                MAX_TOPK,
                USE_T2D,
            )
            norm_sum += tl.sum(val, axis=0)

    eff_sib_idx = sib_idx
    eff_rho = rho_start
    if norm_sum <= 0.0:
        # Degenerate last-sibling residual (R == q): step back to the prior
        # normalized residual (or pure P[u] if sib_idx <= 1).
        eff_sib_idx = tl.maximum(sib_idx - 1, 0).to(tl.int32)
        eff_rho = tl.where(
            eff_sib_idx == 0, tl.full((), 1.0, dtype=tl.float32), rho_start
        )
        norm_sum = tl.zeros((), dtype=tl.float32)
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            val = _eval_residual_tile(
                TargetProbs,
                DraftProbs,
                T2D,
                StateInvS,
                StateInvZ,
                StateRejTok,
                pid64,
                u64,
                qrow64,
                eff_rho,
                eff_sib_idx,
                v_start,
                stride_tp_b,
                stride_tp_s,
                stride_tp_v,
                stride_dp_b,
                stride_dp_r,
                stride_dp_v,
                VOCAB_SIZE,
                BLOCK_V,
                MAX_TOPK,
                USE_T2D,
            )
            norm_sum += tl.sum(val, axis=0)

    # Pass 2: CDF scan (matching _tree_final_tile_kernel + _tree_final_sample_kernel).
    target_u = coin_final * norm_sum
    cum_sum = tl.zeros((), dtype=tl.float32)
    final_token = tl.full((), -1, dtype=tl.int32)
    last_valid_id = tl.full((), -1, dtype=tl.int32)
    found = tl.zeros((), dtype=tl.int32)

    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            val = _eval_residual_tile(
                TargetProbs,
                DraftProbs,
                T2D,
                StateInvS,
                StateInvZ,
                StateRejTok,
                pid64,
                u64,
                qrow64,
                eff_rho,
                eff_sib_idx,
                v_start,
                stride_tp_b,
                stride_tp_s,
                stride_tp_v,
                stride_dp_b,
                stride_dp_r,
                stride_dp_v,
                VOCAB_SIZE,
                BLOCK_V,
                MAX_TOPK,
                USE_T2D,
            )
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            pos = val > 0.0
            tile_last_valid = tl.max(tl.where(pos, v_offsets, -1), axis=0)
            last_valid_id = tl.maximum(last_valid_id, tile_last_valid)
            total_cumsum = cum_sum + tl.cumsum(val, axis=0)
            above = (total_cumsum > target_u) & pos
            if tl.max(above.to(tl.int32), axis=0) > 0:
                final_token = v_start + tl.argmax(above.to(tl.int32), axis=0)
                found = tl.full((), 1, dtype=tl.int32)
            cum_sum += tl.sum(val, axis=0)

    if found == 0:
        final_token = tl.where(last_valid_id >= 0, last_valid_id, VOCAB_SIZE - 1)
    return final_token


@triton.jit
def _tree_final_single_kernel(
    Predicts,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    FinalU,
    FinalQRow,
    FinalLastIdx,
    FinalRho,
    FinalSibIdx,
    FinalNormSum,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """High-batch final bonus sampler (1 CTA per request)."""
    pid64 = tl.program_id(0).to(tl.int64)
    u = tl.load(FinalU + pid64)
    qrow = tl.load(FinalQRow + pid64)
    last_idx = tl.load(FinalLastIdx + pid64)
    rho_start = tl.load(FinalRho + pid64)
    sib_idx = tl.load(FinalSibIdx + pid64)
    pre_norm = tl.load(FinalNormSum + pid64)
    coin_final = tl.load(UniformSamplesFinal + pid64).to(tl.float32)

    final_token = _sample_final_token_single(
        TargetProbs,
        DraftProbs,
        T2D,
        StateInvS,
        StateInvZ,
        StateRejTok,
        pid64,
        u,
        qrow,
        rho_start,
        sib_idx,
        coin_final,
        pre_norm,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_r,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        MAX_TOPK,
        USE_T2D,
    )
    tl.store(Predicts + last_idx, final_token.to(Predicts.dtype.element_ty))


@triton.jit
def _tree_final_tile_kernel(
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    FinalU,
    FinalQRow,
    FinalRho,
    FinalSibIdx,
    TileStats,
    TileLastValid,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Split path step 2: compute per-tile (sum, max_cumsum, last_valid_id) across SMs."""
    pid64 = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    u = tl.load(FinalU + pid64)
    qrow = tl.load(FinalQRow + pid64)
    rho_start = tl.load(FinalRho + pid64)
    sib_idx = tl.load(FinalSibIdx + pid64)

    v_start = tile * BLOCK_V
    val = _eval_residual_tile(
        TargetProbs,
        DraftProbs,
        T2D,
        StateInvS,
        StateInvZ,
        StateRejTok,
        pid64,
        u,
        qrow,
        rho_start,
        sib_idx,
        v_start,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_r,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        MAX_TOPK,
        USE_T2D,
    )
    v_offsets = v_start + tl.arange(0, BLOCK_V)
    pos = val > 0.0
    tile_last_valid = tl.max(tl.where(pos, v_offsets, -1), axis=0)

    tile_idx = pid64 * NUM_TILES + tile.to(tl.int64)
    stats_ptr = TileStats + tile_idx * 2
    tl.store(stats_ptr, tl.sum(val, axis=0))
    tl.store(stats_ptr + 1, tl.max(tl.cumsum(val, axis=0), axis=0))
    tl.store(TileLastValid + tile_idx, tile_last_valid)


@triton.jit
def _tree_final_sample_kernel(
    Predicts,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    FinalU,
    FinalQRow,
    FinalLastIdx,
    FinalRho,
    FinalSibIdx,
    TileStats,
    TileLastValid,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Split path step 3: pick the crossing tile and rescan only that 1 tile."""
    pid64 = tl.program_id(0).to(tl.int64)
    u = tl.load(FinalU + pid64)
    qrow = tl.load(FinalQRow + pid64)
    last_idx = tl.load(FinalLastIdx + pid64)
    rho_start = tl.load(FinalRho + pid64)
    sib_idx = tl.load(FinalSibIdx + pid64)
    coin_final = tl.load(UniformSamplesFinal + pid64).to(tl.float32)

    stats_base = TileStats + pid64 * NUM_TILES * 2
    lv_base = TileLastValid + pid64 * NUM_TILES

    norm_sum = tl.zeros((), dtype=tl.float32)
    last_valid_id = tl.full((), -1, dtype=tl.int32)
    for t in range(NUM_TILES):
        norm_sum += tl.load(stats_base + t * 2)
        last_valid_id = tl.maximum(last_valid_id, tl.load(lv_base + t))

    if norm_sum <= 0.0:
        # Rare degenerate last-sibling residual (R == q): fallback to prior R.
        final_token = _sample_final_token_single(
            TargetProbs,
            DraftProbs,
            T2D,
            StateInvS,
            StateInvZ,
            StateRejTok,
            pid64,
            u,
            qrow,
            rho_start,
            sib_idx,
            coin_final,
            tl.full((), -1.0, dtype=tl.float32),
            stride_tp_b,
            stride_tp_s,
            stride_tp_v,
            stride_dp_b,
            stride_dp_r,
            stride_dp_v,
            VOCAB_SIZE,
            BLOCK_V,
            MAX_TOPK,
            USE_T2D,
        )
    else:
        target_u = coin_final * norm_sum
        cum_sum = tl.zeros((), dtype=tl.float32)
        match_tile = tl.full((), -1, dtype=tl.int32)
        match_base = tl.zeros((), dtype=tl.float32)
        for t in range(NUM_TILES):
            if match_tile < 0:
                t_lv = tl.load(lv_base + t)
                t_max_cs = tl.load(stats_base + t * 2 + 1)
                if (t_lv >= 0) & (cum_sum + t_max_cs > target_u):
                    match_tile = t
                    match_base = cum_sum
                cum_sum += tl.load(stats_base + t * 2)

        final_token = tl.where(last_valid_id >= 0, last_valid_id, VOCAB_SIZE - 1)
        if match_tile >= 0:
            v_start = match_tile * BLOCK_V
            val = _eval_residual_tile(
                TargetProbs,
                DraftProbs,
                T2D,
                StateInvS,
                StateInvZ,
                StateRejTok,
                pid64,
                u,
                qrow,
                rho_start,
                sib_idx,
                v_start,
                stride_tp_b,
                stride_tp_s,
                stride_tp_v,
                stride_dp_b,
                stride_dp_r,
                stride_dp_v,
                VOCAB_SIZE,
                BLOCK_V,
                MAX_TOPK,
                USE_T2D,
            )
            above = (match_base + tl.cumsum(val, axis=0) > target_u) & (val > 0.0)
            if tl.max(above.to(tl.int32), axis=0) > 0:
                final_token = v_start + tl.argmax(above.to(tl.int32), axis=0)

    tl.store(Predicts + last_idx, final_token.to(Predicts.dtype.element_ty))


@triton.jit
def _hsd_single_residual_tile_sum(
    TargetProbs,
    DraftProbs,
    T2D,
    pid64,
    w64,
    w_qrow64,
    rho_f32,
    v_start,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Sum of one tile of max(rho * P[pid, w, v] - Q[pid, w_qrow, v], 0)."""
    v_offsets = v_start + tl.arange(0, BLOCK_V)
    mask = v_offsets < VOCAB_SIZE
    tp_base = TargetProbs + pid64 * stride_tp_b + w64 * stride_tp_s
    p_val = tl.load(tp_base + v_offsets * stride_tp_v, mask=mask, other=0.0).to(
        tl.float32
    )
    q_val = _load_q_tile(
        DraftProbs,
        T2D,
        pid64,
        w_qrow64,
        v_offsets,
        mask,
        stride_dp_b,
        stride_dp_r,
        stride_dp_v,
        USE_T2D,
    )
    return tl.sum(tl.maximum(rho_f32 * p_val - q_val, 0.0), axis=0)


@triton.jit
def _tree_hsd_first_spine_mass_kernel(
    Candidates,
    RetriveNextToken,
    RetriveNextSibling,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    DraftProbsRow,
    T2D,
    FirstSpineMass,
    stride_cand_b,
    stride_cand_s,
    stride_nt_b,
    stride_nt_s,
    stride_ns_b,
    stride_ns_s,
    stride_uni_b,
    stride_uni_s,
    stride_row_b,
    stride_row_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    MASS_TILES: tl.constexpr,
    USE_T2D: tl.constexpr,
):
    """Parallel precomputation of first-spine residual masses S_1 .. S_{g-1}.

    Grid: ``(batch_size, MAX_DEPTH - 1, MASS_TILES)``.
    Each CTA traces the short first-child spine from root in scalar registers
    and early-exits with zero vocabulary HBM reads whenever ``prefix`` cannot
    be queried (full spine accepts, an upper level has ``rho >= 1.0``,
    ``coin >= rho``, or ``rho >= 1.0`` with no remaining sibling).
    """
    pid64 = tl.program_id(0).to(tl.int64)
    prefix = tl.program_id(1) + 1  # 1 .. MAX_DEPTH - 1
    tile = tl.program_id(2)

    cand_base = Candidates + pid64 * stride_cand_b
    nt_base = RetriveNextToken + pid64 * stride_nt_b
    ns_base = RetriveNextSibling + pid64 * stride_ns_b
    uni_base = UniformSamples + pid64 * stride_uni_b
    row_base = DraftProbsRow + pid64 * stride_row_b

    zero_f64 = tl.zeros((), dtype=tl.float64)
    one_f64 = tl.full((), 1.0, dtype=tl.float64)

    cur = tl.load(nt_base).to(tl.int64)
    qrow0 = tl.load(row_base).to(tl.int64)
    valid_start = ((cur >= 0) & (qrow0 >= 0)).to(tl.int32)

    cs = zero_f64
    mx = zero_f64
    rho = zero_f64
    alive = tl.zeros((), dtype=tl.int32)
    q0_valid = tl.zeros((), dtype=tl.int32)
    g = tl.zeros((), dtype=tl.int32)
    prev = tl.zeros((), dtype=tl.int64)
    last_node = tl.zeros((), dtype=tl.int64)
    w_node = tl.zeros((), dtype=tl.int64)
    tried_node = tl.full((), -1, dtype=tl.int64)
    rho_prefix = zero_f64
    has_upper_one = tl.zeros((), dtype=tl.int32)

    if valid_start == 1:
        tok0 = tl.load(cand_base + cur * stride_cand_s).to(tl.int64)
        p0 = tl.load(TargetProbs + pid64 * stride_tp_b + tok0 * stride_tp_v).to(
            tl.float32
        )
        q0 = _load_q_scalar(
            DraftProbs,
            T2D,
            pid64,
            qrow0,
            tok0,
            stride_dp_b,
            stride_dp_r,
            stride_dp_v,
            USE_T2D,
        )
        q0_ok = (q0 > 0.0) & (q0 <= 1.0)
        q0_valid = q0_ok.to(tl.int32)
        v0 = q0_ok & (p0 > 0.0)
        p0_safe = tl.where(v0, p0.to(tl.float64), one_f64)
        q0_safe = tl.where(v0, q0.to(tl.float64), one_f64)
        cs = tl.where(v0, tl.log(p0_safe) - tl.log(q0_safe), zero_f64)
        mx = tl.maximum(zero_f64, cs)
        rho = tl.where(v0, tl.exp(cs - mx), zero_f64)
        alive = v0.to(tl.int32)
        prev = cur
        last_node = cur
        g = tl.full((), 1, dtype=tl.int32)
        if prefix == 1:
            w_node = cur
            rho_prefix = rho
        cur = tl.load(nt_base + cur * stride_nt_s).to(tl.int64)
        if prefix == 1:
            tried_node = cur

    if MAX_DEPTH > 1:
        for m in range(1, MAX_DEPTH):
            if (valid_start == 1) & (q0_valid == 1) & (cur >= 0):
                tok_m = tl.load(cand_base + cur * stride_cand_s).to(tl.int64)
                qrow_prev = tl.load(row_base + prev * stride_row_s).to(tl.int64)
                p_m = tl.load(
                    TargetProbs
                    + pid64 * stride_tp_b
                    + prev * stride_tp_s
                    + tok_m * stride_tp_v
                ).to(tl.float32)
                has_qr = qrow_prev >= 0
                q_m_raw = _load_q_scalar(
                    DraftProbs,
                    T2D,
                    pid64,
                    tl.where(has_qr, qrow_prev, tl.zeros((), dtype=tl.int64)),
                    tok_m,
                    stride_dp_b,
                    stride_dp_r,
                    stride_dp_v,
                    USE_T2D,
                )
                q_m = tl.where(has_qr, q_m_raw, tl.zeros((), dtype=tl.float32))
                vm = (alive == 1) & (p_m > 0.0) & (q_m > 0.0) & (q_m <= 1.0)
                p_safe = tl.where(vm, p_m.to(tl.float64), one_f64)
                q_safe = tl.where(vm, q_m.to(tl.float64), one_f64)
                cs = tl.where(vm, cs + tl.log(p_safe) - tl.log(q_safe), cs)
                mx = tl.where(vm, tl.maximum(mx, cs), mx)
                rho = tl.where(vm, tl.exp(cs - mx), zero_f64)
                alive = vm.to(tl.int32)

                j = m + 1
                last_node = cur
                g = tl.full((), j, dtype=tl.int32)
                if j == prefix:
                    w_node = cur
                    rho_prefix = rho
                next_cur = tl.load(nt_base + cur * stride_nt_s).to(tl.int64)
                if j == prefix:
                    tried_node = next_cur
                if (j > prefix) & (next_cur >= 0) & (rho >= 1.0):
                    has_upper_one = tl.full((), 1, dtype=tl.int32)
                prev = cur
                cur = next_cur

    if (
        (valid_start == 1)
        & (q0_valid == 1)
        & (prefix < g)
        & (has_upper_one == 0)
        & (rho_prefix > 0.0)
    ):
        coin_g = tl.load(uni_base + last_node * stride_uni_s).to(tl.float64)
        if coin_g >= rho:
            coin_p = tl.load(uni_base + w_node * stride_uni_s).to(tl.float64)
            next_sib_p = tl.load(ns_base + tried_node * stride_ns_s).to(tl.int64)
            w_qrow = tl.load(row_base + w_node * stride_row_s).to(tl.int64)
            want = (w_qrow >= 0) & (
                ((rho_prefix < 1.0) & (coin_p < rho_prefix))
                | ((rho_prefix >= 1.0) & (next_sib_p >= 0))
            )
            if want:
                tile_sum = _hsd_single_residual_tile_sum(
                    TargetProbs,
                    DraftProbs,
                    T2D,
                    pid64,
                    w_node,
                    w_qrow,
                    rho_prefix.to(tl.float32),
                    tile * BLOCK_REDUCE,
                    stride_tp_b,
                    stride_tp_s,
                    stride_tp_v,
                    stride_dp_b,
                    stride_dp_r,
                    stride_dp_v,
                    VOCAB_SIZE,
                    BLOCK_REDUCE,
                    USE_T2D,
                )
                out_idx = (
                    pid64 * (MAX_DEPTH - 1) + (prefix - 1).to(tl.int64)
                ) * MASS_TILES + tile.to(tl.int64)
                tl.store(FirstSpineMass + out_idx, tile_sum)


@triton.jit
def _tree_hsd_walk_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    RetriveNextToken,
    RetriveNextSibling,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    DraftProbsRow,
    T2D,
    StateInvS,
    StateInvZ,
    StateRejTok,
    PathNodes,
    RhoBuf,
    FirstSpineMass,
    FinalU,
    FinalQRow,
    FinalLastIdx,
    FinalRho,
    FinalSibIdx,
    FinalNormSum,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_acc_b,
    stride_acc_s,
    stride_nt_b,
    stride_nt_s,
    stride_ns_b,
    stride_ns_s,
    stride_uni_b,
    stride_uni_s,
    stride_row_b,
    stride_row_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_r,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    DRAFT_VOCAB_SIZE: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    MAX_TOPK: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    MASS_TILES: tl.constexpr,
    USE_T2D: tl.constexpr,
    USE_PRECOMPUTED_MASS: tl.constexpr,
):
    """Walk one request's sampled draft tree with exact Tree HSD (Algorithm 3).

    Each outer iteration block-verifies one first-child spine in fp64 log-ratio
    space with zero ``residual_buf`` HBM writes and publishes the compact
    FinalState for the decoupled bonus sampling pass.
    """
    pid64 = tl.program_id(0).to(tl.int64)
    cand_base = Candidates + pid64 * stride_cand_b
    idx_base = RetriveIndex + pid64 * stride_idx_b
    acc_base = AcceptIndex + pid64 * stride_acc_b
    nt_base = RetriveNextToken + pid64 * stride_nt_b
    ns_base = RetriveNextSibling + pid64 * stride_ns_b
    uni_base = UniformSamples + pid64 * stride_uni_b
    row_base = DraftProbsRow + pid64 * stride_row_b
    state_base = pid64 * MAX_TOPK
    path_base = PathNodes + pid64 * MAX_DEPTH
    rho_base = RhoBuf + pid64 * (MAX_DEPTH + 1)

    root_global_idx = tl.load(idx_base)
    tl.store(acc_base, root_global_idx.to(AcceptIndex.dtype.element_ty))
    last_accepted_global_idx = root_global_idx.to(tl.int64)

    u = tl.zeros((), dtype=tl.int64)
    num_accept = tl.zeros((), dtype=tl.int32)
    sib = tl.load(nt_base).to(tl.int64)
    qrow = tl.load(row_base).to(tl.int64)
    sib_idx = tl.zeros((), dtype=tl.int32)
    z_q = tl.full((), 1.0, dtype=tl.float64)
    rho_start = tl.full((), 1.0, dtype=tl.float32)
    final_norm_sum = tl.full((), -1.0, dtype=tl.float32)

    one_f32 = tl.full((), 1.0, dtype=tl.float32)
    zero_f64 = tl.zeros((), dtype=tl.float64)
    one_f64 = tl.full((), 1.0, dtype=tl.float64)

    is_first_spine = tl.full((), 1, dtype=tl.int32)
    keep_going = ((sib >= 0) & (qrow >= 0)).to(tl.int32)

    while keep_going == 1:
        tl.debug_barrier()
        # 1) Trace first-child spine starting at `sib`: nodes[0 .. g - 1].
        cur = sib
        g = tl.zeros((), dtype=tl.int32)
        for step in range(MAX_DEPTH):
            if cur >= 0:
                tl.store(path_base + step, cur)
                g = tl.full((), step + 1, dtype=tl.int32)
                cur = tl.load(nt_base + cur * stride_nt_s).to(tl.int64)
        tl.debug_barrier()

        # 2) Validate position 0 draw and compute fp64 capped prefix ratios rho[0..g].
        tok0 = tl.load(cand_base + sib * stride_cand_s).to(tl.int64)
        tok0_32 = tok0.to(tl.int32)
        p0_raw = tl.load(
            TargetProbs + pid64 * stride_tp_b + u * stride_tp_s + tok0 * stride_tp_v
        ).to(tl.float32)
        q0_raw = _load_q_scalar(
            DraftProbs,
            T2D,
            pid64,
            qrow,
            tok0,
            stride_dp_b,
            stride_dp_r,
            stride_dp_v,
            USE_T2D,
        )
        r0_x, is_dup0 = _eval_residual_scalar(
            p0_raw,
            q0_raw,
            tok0_32,
            StateInvS,
            StateInvZ,
            StateRejTok,
            pid64,
            rho_start,
            sib_idx,
            MAX_TOPK,
        )
        q0_valid = (~is_dup0) & (q0_raw > 0.0) & (q0_raw <= 1.0) & (z_q > 1e-35)
        if q0_valid:
            inv_z_cur = (1.0 / z_q).to(tl.float32)
            q0_cur = q0_raw.to(tl.float64) / z_q
            tl.store(rho_base, one_f64)

            v0 = (r0_x > 0.0) & (q0_cur > 0.0)
            p0_safe = tl.where(v0, r0_x.to(tl.float64), one_f64)
            q0_safe = tl.where(v0, q0_cur, one_f64)
            cs = tl.where(v0, tl.log(p0_safe) - tl.log(q0_safe), zero_f64)
            mx = tl.maximum(zero_f64, cs)
            rho1 = tl.where(v0, tl.exp(cs - mx), zero_f64)
            tl.store(rho_base + 1, rho1)
            alive = v0.to(tl.int32)

            if MAX_DEPTH > 1:
                for m in range(1, MAX_DEPTH):
                    if m < g:
                        prev_node = tl.load(path_base + (m - 1))
                        cur_node = tl.load(path_base + m)
                        tok_m = tl.load(cand_base + cur_node * stride_cand_s).to(
                            tl.int64
                        )
                        qrow_prev = tl.load(row_base + prev_node * stride_row_s).to(
                            tl.int64
                        )
                        p_m = tl.load(
                            TargetProbs
                            + pid64 * stride_tp_b
                            + prev_node * stride_tp_s
                            + tok_m * stride_tp_v
                        ).to(tl.float32)
                        has_qr = qrow_prev >= 0
                        q_m_raw = _load_q_scalar(
                            DraftProbs,
                            T2D,
                            pid64,
                            tl.where(has_qr, qrow_prev, tl.zeros((), dtype=tl.int64)),
                            tok_m,
                            stride_dp_b,
                            stride_dp_r,
                            stride_dp_v,
                            USE_T2D,
                        )
                        q_m = tl.where(has_qr, q_m_raw, tl.zeros((), dtype=tl.float32))
                        vm = (alive == 1) & (p_m > 0.0) & (q_m > 0.0) & (q_m <= 1.0)
                        p_safe = tl.where(vm, p_m.to(tl.float64), one_f64)
                        q_safe = tl.where(vm, q_m.to(tl.float64), one_f64)
                        cs = tl.where(vm, cs + tl.log(p_safe) - tl.log(q_safe), cs)
                        mx = tl.where(vm, tl.maximum(mx, cs), mx)
                        rho_next = tl.where(vm, tl.exp(cs - mx), zero_f64)
                        tl.store(rho_base + (m + 1), rho_next)
                        alive = vm.to(tl.int32)
            tl.debug_barrier()

            # 3) Backward scan j = g down to 1.
            node_last = tl.load(path_base + (g - 1).to(tl.int64))
            coin_g = tl.load(uni_base + node_last * stride_uni_s).to(tl.float64)
            rho_g = tl.load(rho_base + g.to(tl.int64))

            if coin_g < rho_g:
                # Full spine accepted: commit nodes[0 .. g - 1] with 0 vocab scans.
                for step in range(MAX_DEPTH):
                    if step < g:
                        node_s = tl.load(path_base + step)
                        tok_s = tl.load(cand_base + node_s * stride_cand_s)
                        tl.store(
                            Predicts + last_accepted_global_idx,
                            tok_s.to(Predicts.dtype.element_ty),
                        )
                        num_accept += 1
                        g_idx = tl.load(idx_base + node_s * stride_idx_s)
                        tl.store(
                            acc_base + num_accept.to(tl.int64) * stride_acc_s,
                            g_idx.to(AcceptIndex.dtype.element_ty),
                        )
                        last_accepted_global_idx = g_idx.to(tl.int64)
                u = node_last
                qrow = tl.load(row_base + u * stride_row_s).to(tl.int64)
                rho_start = one_f32
                sib_idx = tl.zeros((), dtype=tl.int32)
                final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                keep_going = tl.zeros((), dtype=tl.int32)
            else:
                stopped_j = tl.zeros((), dtype=tl.int32)
                stopped_rho = zero_f64
                stopped_mass = tl.full((), -1.0, dtype=tl.float32)

                if MAX_DEPTH > 1:
                    for rev in range(MAX_DEPTH - 1):
                        j = g - 1 - rev
                        if (j >= 1) & (stopped_j == 0):
                            w = tl.load(path_base + (j - 1).to(tl.int64))
                            tried_j = tl.load(path_base + j.to(tl.int64))
                            coin_j = tl.load(uni_base + w * stride_uni_s).to(tl.float64)
                            rho_j = tl.load(rho_base + j.to(tl.int64))
                            w_qrow_j = tl.load(row_base + w * stride_row_s).to(tl.int64)
                            next_sib_j = tl.load(ns_base + tried_j * stride_ns_s).to(
                                tl.int64
                            )
                            is_one = rho_j >= 1.0
                            need_s_j = (w_qrow_j >= 0) & (
                                (is_one & (next_sib_j >= 0) & (1 < MAX_TOPK))
                                | ((~is_one) & (coin_j < rho_j))
                            )
                            s_j = tl.full((), -1.0, dtype=tl.float32)
                            if need_s_j:
                                s_j = tl.zeros((), dtype=tl.float32)
                                if USE_PRECOMPUTED_MASS & (is_first_spine == 1):
                                    m_base = (
                                        pid64 * (MAX_DEPTH - 1) + (j - 1).to(tl.int64)
                                    ) * MASS_TILES
                                    for t in range(MASS_TILES):
                                        s_j += tl.load(FirstSpineMass + m_base + t)
                                else:
                                    rho_j_f32 = rho_j.to(tl.float32)
                                    for v_start in range(0, VOCAB_SIZE, BLOCK_REDUCE):
                                        s_j += _hsd_single_residual_tile_sum(
                                            TargetProbs,
                                            DraftProbs,
                                            T2D,
                                            pid64,
                                            w,
                                            w_qrow_j,
                                            rho_j_f32,
                                            v_start,
                                            stride_tp_b,
                                            stride_tp_s,
                                            stride_tp_v,
                                            stride_dp_b,
                                            stride_dp_r,
                                            stride_dp_v,
                                            VOCAB_SIZE,
                                            BLOCK_REDUCE,
                                            USE_T2D,
                                        )
                            if is_one:
                                stopped_j = j
                                stopped_rho = rho_j
                                stopped_mass = s_j
                            elif coin_j < rho_j:
                                s_j64 = tl.maximum(s_j, 0.0).to(tl.float64)
                                if coin_j * (s_j64 + (one_f64 - rho_j)) < s_j64:
                                    stopped_j = j
                                    stopped_rho = rho_j
                                    stopped_mass = s_j

                if stopped_j >= 1:
                    # Commit nodes[0 .. stopped_j - 1] and transition to w = nodes[stopped_j - 1].
                    for step in range(MAX_DEPTH):
                        if step < stopped_j:
                            node_s = tl.load(path_base + step)
                            tok_s = tl.load(cand_base + node_s * stride_cand_s)
                            tl.store(
                                Predicts + last_accepted_global_idx,
                                tok_s.to(Predicts.dtype.element_ty),
                            )
                            num_accept += 1
                            g_idx = tl.load(idx_base + node_s * stride_idx_s)
                            tl.store(
                                acc_base + num_accept.to(tl.int64) * stride_acc_s,
                                g_idx.to(AcceptIndex.dtype.element_ty),
                            )
                            last_accepted_global_idx = g_idx.to(tl.int64)

                    w = tl.load(path_base + (stopped_j - 1).to(tl.int64))
                    tried = tl.load(path_base + stopped_j.to(tl.int64))
                    tok_tried = tl.load(cand_base + tried * stride_cand_s).to(tl.int64)
                    tok_tried_32 = tok_tried.to(tl.int32)
                    w_qrow = tl.load(row_base + w * stride_row_s).to(tl.int64)
                    next_sib = tl.load(ns_base + tried * stride_ns_s).to(tl.int64)
                    rho_j_f32 = stopped_rho.to(tl.float32)

                    if (next_sib >= 0) & (w_qrow >= 0) & (1 < MAX_TOPK):
                        if stopped_mass > 0.0:
                            q_tried = _load_q_scalar(
                                DraftProbs,
                                T2D,
                                pid64,
                                w_qrow,
                                tok_tried,
                                stride_dp_b,
                                stride_dp_r,
                                stride_dp_v,
                                USE_T2D,
                            )
                            tl.store(
                                StateInvS + state_base,
                                (1.0 / stopped_mass).to(tl.float32),
                            )
                            tl.store(StateInvZ + state_base, one_f32)
                            tl.store(StateRejTok + state_base, tok_tried_32)
                            tl.debug_barrier()
                            u = w
                            qrow = w_qrow
                            rho_start = rho_j_f32
                            sib_idx = tl.full((), 1, dtype=tl.int32)
                            z_q = one_f64 - q_tried.to(tl.float64)
                            if z_q <= 1e-3:
                                # Avoid fp32 cancellation when q(tok_tried) ~= 1.0
                                # (e.g. low temperature): sum remaining draft probs directly.
                                d_tried = (
                                    tl.load(T2D + tok_tried)
                                    if USE_T2D
                                    else tok_tried_32
                                )
                                dp_w_base = (
                                    DraftProbs
                                    + pid64 * stride_dp_b
                                    + w_qrow * stride_dp_r
                                )
                                z_q = zero_f64
                                for d_start in range(0, DRAFT_VOCAB_SIZE, BLOCK_REDUCE):
                                    d_offs = d_start + tl.arange(0, BLOCK_REDUCE)
                                    d_mask = d_offs < DRAFT_VOCAB_SIZE
                                    q_d = tl.load(
                                        dp_w_base + d_offs * stride_dp_v,
                                        mask=d_mask,
                                        other=0.0,
                                    ).to(tl.float32)
                                    q_d = tl.where(
                                        (q_d >= 0.0)
                                        & (q_d <= 1.0)
                                        & (d_offs != d_tried),
                                        q_d,
                                        0.0,
                                    )
                                    z_q += tl.sum(q_d, axis=0).to(tl.float64)
                            sib = next_sib
                            final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                            keep_going = (z_q > 1e-35).to(tl.int32)
                        else:
                            # Degenerate rho_j * P[w] <= Q[w_qrow]: fallback to pure P[w].
                            u = w
                            qrow = w_qrow
                            rho_start = one_f32
                            sib_idx = tl.zeros((), dtype=tl.int32)
                            final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                            keep_going = tl.zeros((), dtype=tl.int32)
                    else:
                        # No remaining siblings at w: sample final bonus from
                        # max(rho_j * P[w] - Q[w_qrow], 0), reusing S_j if known.
                        u = w
                        qrow = w_qrow
                        if w_qrow >= 0:
                            tl.store(StateInvS + state_base, one_f32)
                            tl.store(StateInvZ + state_base, one_f32)
                            tl.store(StateRejTok + state_base, tok_tried_32)
                            tl.debug_barrier()
                            rho_start = rho_j_f32
                            sib_idx = tl.full((), 1, dtype=tl.int32)
                            final_norm_sum = stopped_mass
                        else:
                            rho_start = one_f32
                            sib_idx = tl.zeros((), dtype=tl.int32)
                            final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                        keep_going = tl.zeros((), dtype=tl.int32)
                else:
                    # Stopped at position 0: advance to next sibling of u.
                    next_sib = tl.load(ns_base + sib * stride_ns_s).to(tl.int64)
                    if sib_idx < MAX_TOPK:
                        tl.store(StateInvS + state_base + sib_idx.to(tl.int64), one_f32)
                        tl.store(
                            StateInvZ + state_base + sib_idx.to(tl.int64), inv_z_cur
                        )
                        tl.store(
                            StateRejTok + state_base + sib_idx.to(tl.int64), tok0_32
                        )
                        tl.debug_barrier()
                        if (next_sib >= 0) & (sib_idx + 1 < MAX_TOPK):
                            s_cur = tl.zeros((), dtype=tl.float32)
                            z_q_next = zero_f64
                            for v_start in range(0, VOCAB_SIZE, BLOCK_REDUCE):
                                val, rem_q_tile = _eval_residual_tile_impl(
                                    TargetProbs,
                                    DraftProbs,
                                    T2D,
                                    StateInvS,
                                    StateInvZ,
                                    StateRejTok,
                                    pid64,
                                    u,
                                    qrow,
                                    rho_start,
                                    sib_idx + 1,
                                    v_start,
                                    stride_tp_b,
                                    stride_tp_s,
                                    stride_tp_v,
                                    stride_dp_b,
                                    stride_dp_r,
                                    stride_dp_v,
                                    VOCAB_SIZE,
                                    BLOCK_REDUCE,
                                    MAX_TOPK,
                                    USE_T2D,
                                    True,
                                )
                                s_cur += tl.sum(val, axis=0)
                                z_q_next += rem_q_tile.to(tl.float64)
                            if s_cur > 0.0:
                                tl.store(
                                    StateInvS + state_base + sib_idx.to(tl.int64),
                                    (1.0 / s_cur).to(tl.float32),
                                )
                                sib_idx += 1
                                z_q = z_q_next
                                sib = next_sib
                                final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                                keep_going = (z_q > 1e-35).to(tl.int32)
                            else:
                                final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                                keep_going = tl.zeros((), dtype=tl.int32)
                        else:
                            sib_idx += 1
                            final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                            keep_going = tl.zeros((), dtype=tl.int32)
                    else:
                        final_norm_sum = tl.full((), -1.0, dtype=tl.float32)
                        keep_going = tl.zeros((), dtype=tl.int32)
        else:
            keep_going = tl.zeros((), dtype=tl.int32)

        is_first_spine = tl.zeros((), dtype=tl.int32)
        tl.debug_barrier()

    tl.store(AcceptTokenNum + pid64, num_accept.to(AcceptTokenNum.dtype.element_ty))
    tl.store(FinalU + pid64, u)
    tl.store(FinalQRow + pid64, qrow)
    tl.store(FinalLastIdx + pid64, last_accepted_global_idx)
    tl.store(FinalRho + pid64, rho_start)
    tl.store(FinalSibIdx + pid64, sib_idx)
    tl.store(FinalNormSum + pid64, final_norm_sum)


def _should_precompute_first_spine_mass(
    batch_size: int, num_tiles: int, device: torch.device
) -> bool:
    """Precompute first-spine residual masses across SMs for low batches."""
    if num_tiles < 2 or device.type != "cuda":
        return False
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return batch_size < min(num_sms, 32)


def _should_split_final_sampling(
    batch_size: int, num_tiles: int, device: torch.device
) -> bool:
    """Split final bonus sampling across SMs when 1 CTA/req underutilizes the GPU."""
    if num_tiles < 2 or device.type != "cuda":
        return False
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return batch_size < num_sms


def _launch_final_sampling(
    *,
    use_split: bool,
    batch_size: int,
    vocab_size: int,
    block_v: int,
    num_tiles: int,
    max_k: int,
    use_t2d: bool,
    num_warps: int,
    predicts: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    t2d_arg: torch.Tensor,
    state_inv_s: torch.Tensor,
    state_inv_z: torch.Tensor,
    state_rej_tok: torch.Tensor,
    final_u: torch.Tensor,
    final_qrow: torch.Tensor,
    final_last_idx: torch.Tensor,
    final_rho: torch.Tensor,
    final_sib_idx: torch.Tensor,
    final_norm_sum: torch.Tensor,
) -> None:
    """Dispatch single-CTA or vocab-tiled final bonus sampling from FinalState."""
    device = target_probs.device
    prob_strides = (
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
    )
    if use_split:
        tile_stats = torch.empty(
            (batch_size, num_tiles, 2), dtype=torch.float32, device=device
        )
        tile_last_valid = torch.empty(
            (batch_size, num_tiles), dtype=torch.int32, device=device
        )
        _tree_final_tile_kernel[(batch_size, num_tiles)](
            target_probs,
            draft_probs,
            t2d_arg,
            state_inv_s,
            state_inv_z,
            state_rej_tok,
            final_u,
            final_qrow,
            final_rho,
            final_sib_idx,
            tile_stats,
            tile_last_valid,
            *prob_strides,
            VOCAB_SIZE=vocab_size,
            BLOCK_V=block_v,
            NUM_TILES=num_tiles,
            MAX_TOPK=max_k,
            USE_T2D=use_t2d,
            num_warps=num_warps,
        )
        _tree_final_sample_kernel[(batch_size,)](
            predicts,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            t2d_arg,
            state_inv_s,
            state_inv_z,
            state_rej_tok,
            final_u,
            final_qrow,
            final_last_idx,
            final_rho,
            final_sib_idx,
            tile_stats,
            tile_last_valid,
            *prob_strides,
            VOCAB_SIZE=vocab_size,
            BLOCK_V=block_v,
            NUM_TILES=num_tiles,
            MAX_TOPK=max_k,
            USE_T2D=use_t2d,
            num_warps=num_warps,
        )
    else:
        _tree_final_single_kernel[(batch_size,)](
            predicts,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            t2d_arg,
            state_inv_s,
            state_inv_z,
            state_rej_tok,
            final_u,
            final_qrow,
            final_last_idx,
            final_rho,
            final_sib_idx,
            final_norm_sum,
            *prob_strides,
            VOCAB_SIZE=vocab_size,
            BLOCK_V=block_v,
            MAX_TOPK=max_k,
            USE_T2D=use_t2d,
            num_warps=num_warps,
        )


def tree_speculative_sampling_triton(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    draft_probs_row: torch.Tensor,
    target_to_draft_id: Optional[torch.Tensor] = None,
    *,
    max_topk: Optional[int] = None,
    block_verification: bool = False,
    _force_split: Optional[bool] = None,
    _block_v: Optional[int] = None,
) -> None:
    """Lossless RRSw or Tree HSD rejection sampling on sampled EAGLE draft trees.

    Args:
        predicts: Flat output token buffer indexed by global entries in ``retrive_index``.
        accept_index: ``(bs, max_tree_depth)`` output buffer of accepted global indices.
        accept_token_num: ``(bs,)`` output count of accepted draft tokens (excluding bonus).
        candidates: ``(bs, num_draft_tokens)`` tree node token IDs (col 0 = root).
        retrive_index: ``(bs, num_draft_tokens)`` global flat indices for tree nodes.
        retrive_next_token: ``(bs, num_draft_tokens)`` first-drawn child per node (``-1`` leaf).
        retrive_next_sibling: ``(bs, num_draft_tokens)`` next-drawn sibling per node (``-1`` end).
        uniform_samples: ``(bs, num_draft_tokens)`` independent uniform coins in ``[0, 1)``.
        uniform_samples_for_final_sampling: ``(bs,)`` independent coins for bonus sampling.
        target_probs: ``(bs, num_draft_tokens, V)`` target next-token distributions.
        draft_probs: ``(bs, R, V_d)`` draft distributions for expanded nodes only.
        draft_probs_row: ``(bs, num_draft_tokens)`` int32 row index into ``draft_probs``
            for each tree node (``-1`` for leaves).
        target_to_draft_id: Optional ``(V,)`` int32 lookup table mapping target token IDs to
            ``[0, V_d)`` (``-1`` for non-hot tokens). When ``None``, ``V_d == V`` is assumed.
        max_topk: Upper bound on children per node (defaults to ``num_draft_tokens - 1``).
            Bucketed to a power of 2 for minimal Triton specialization.
        block_verification: If ``True``, run exact Tree HSD (Algorithm 3) over
            first-child spines instead of token-level RRSw.
    """
    batch_size, num_draft_tokens = candidates.shape
    if batch_size == 0:
        return
    vocab_size = target_probs.shape[-1]
    device = target_probs.device

    use_t2d = target_to_draft_id is not None
    if use_t2d:
        assert target_to_draft_id.shape == (vocab_size,), (
            f"target_to_draft_id shape {tuple(target_to_draft_id.shape)} != ({vocab_size},)"
        )
        t2d_arg = target_to_draft_id
    else:
        assert draft_probs.shape[-1] == vocab_size, (
            f"draft_probs vocab {draft_probs.shape[-1]} != target_probs vocab {vocab_size}"
        )
        # Unused dummy tensor when USE_T2D=False.
        t2d_arg = candidates

    max_k_raw = max(
        int(max_topk) if max_topk is not None else max(num_draft_tokens - 1, 1), 1
    )
    max_k = triton.next_power_of_2(max_k_raw)

    default_block_v = min(4096, max(triton.next_power_of_2(vocab_size), 64))
    block_v = int(_block_v) if _block_v is not None else default_block_v
    block_reduce = block_v
    num_warps = 8 if block_v >= 2048 else 4
    num_tiles = triton.cdiv(vocab_size, block_v)

    # Compact L1-resident scratch (written before read -> CUDA-graph safe).
    state_f32 = torch.empty((2, batch_size, max_k), dtype=torch.float32, device=device)
    state_inv_s, state_inv_z = state_f32[0], state_f32[1]
    state_rej_tok = torch.empty((batch_size, max_k), dtype=torch.int32, device=device)

    final_i64 = torch.empty((3, batch_size), dtype=torch.int64, device=device)
    final_u, final_qrow, final_last_idx = final_i64[0], final_i64[1], final_i64[2]
    final_f32 = torch.empty((2, batch_size), dtype=torch.float32, device=device)
    final_rho, final_norm_sum = final_f32[0], final_f32[1]
    final_sib_idx = torch.empty((batch_size,), dtype=torch.int32, device=device)

    strides = (
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        accept_index.stride(0),
        accept_index.stride(1),
        retrive_next_token.stride(0),
        retrive_next_token.stride(1),
        retrive_next_sibling.stride(0),
        retrive_next_sibling.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        draft_probs_row.stride(0),
        draft_probs_row.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
    )

    use_split = (
        _force_split
        if _force_split is not None
        else _should_split_final_sampling(batch_size, num_tiles, device)
    )

    if block_verification:
        max_depth = max(int(accept_index.shape[1]) - 1, 1)
        path_nodes = torch.empty(
            (batch_size, max_depth), dtype=torch.int64, device=device
        )
        rho_buf = torch.empty(
            (batch_size, max_depth + 1), dtype=torch.float64, device=device
        )
        want_precompute = (
            _force_split
            if _force_split is not None
            else _should_precompute_first_spine_mass(batch_size, num_tiles, device)
        )
        use_precomputed = bool(want_precompute) and (max_depth > 1)
        if use_precomputed:
            first_spine_mass = torch.empty(
                (batch_size, max_depth - 1, num_tiles),
                dtype=torch.float32,
                device=device,
            )
            _tree_hsd_first_spine_mass_kernel[(batch_size, max_depth - 1, num_tiles)](
                candidates,
                retrive_next_token,
                retrive_next_sibling,
                uniform_samples,
                target_probs,
                draft_probs,
                draft_probs_row,
                t2d_arg,
                first_spine_mass,
                candidates.stride(0),
                candidates.stride(1),
                retrive_next_token.stride(0),
                retrive_next_token.stride(1),
                retrive_next_sibling.stride(0),
                retrive_next_sibling.stride(1),
                uniform_samples.stride(0),
                uniform_samples.stride(1),
                draft_probs_row.stride(0),
                draft_probs_row.stride(1),
                target_probs.stride(0),
                target_probs.stride(1),
                target_probs.stride(2),
                draft_probs.stride(0),
                draft_probs.stride(1),
                draft_probs.stride(2),
                VOCAB_SIZE=vocab_size,
                BLOCK_REDUCE=block_reduce,
                MAX_DEPTH=max_depth,
                MASS_TILES=num_tiles,
                USE_T2D=use_t2d,
                num_warps=num_warps,
            )
        else:
            first_spine_mass = state_inv_s

        _tree_hsd_walk_kernel[(batch_size,)](
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            uniform_samples,
            target_probs,
            draft_probs,
            draft_probs_row,
            t2d_arg,
            state_inv_s,
            state_inv_z,
            state_rej_tok,
            path_nodes,
            rho_buf,
            first_spine_mass,
            final_u,
            final_qrow,
            final_last_idx,
            final_rho,
            final_sib_idx,
            final_norm_sum,
            *strides,
            VOCAB_SIZE=vocab_size,
            DRAFT_VOCAB_SIZE=draft_probs.shape[-1],
            BLOCK_REDUCE=block_reduce,
            MAX_TOPK=max_k,
            MAX_DEPTH=max_depth,
            MASS_TILES=num_tiles,
            USE_T2D=use_t2d,
            USE_PRECOMPUTED_MASS=use_precomputed,
            num_warps=num_warps,
        )
    else:
        _tree_rrsw_walk_kernel[(batch_size,)](
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            uniform_samples,
            target_probs,
            draft_probs,
            draft_probs_row,
            t2d_arg,
            state_inv_s,
            state_inv_z,
            state_rej_tok,
            final_u,
            final_qrow,
            final_last_idx,
            final_rho,
            final_sib_idx,
            final_norm_sum,
            *strides,
            VOCAB_SIZE=vocab_size,
            BLOCK_REDUCE=block_reduce,
            MAX_TOPK=max_k,
            USE_T2D=use_t2d,
            num_warps=num_warps,
        )

    _launch_final_sampling(
        use_split=use_split,
        batch_size=batch_size,
        vocab_size=vocab_size,
        block_v=block_v,
        num_tiles=num_tiles,
        max_k=max_k,
        use_t2d=use_t2d,
        num_warps=num_warps,
        predicts=predicts,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        t2d_arg=t2d_arg,
        state_inv_s=state_inv_s,
        state_inv_z=state_inv_z,
        state_rej_tok=state_rej_tok,
        final_u=final_u,
        final_qrow=final_qrow,
        final_last_idx=final_last_idx,
        final_rho=final_rho,
        final_sib_idx=final_sib_idx,
        final_norm_sum=final_norm_sum,
    )
