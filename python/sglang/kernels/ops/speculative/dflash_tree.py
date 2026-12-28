"""Zero-host-sync Triton kernels for calibrated DFlash-2 Tree-16 and Bellman/Viterbi selection."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode

UNUSED_PARENT = -2
_UNUSED_PARENT_TL = tl.constexpr(-2)
_INF_I32 = tl.constexpr(0x3FFFFFFF)


@triton.jit
def _dflash_prob_lattice_kernel(
    scores_ptr,
    cand_ids_ptr,
    cand_scores_ptr,
    row_alpha_ptr,
    cand_cnt_ptr,
    prob_out_ptr,
    valid_out_ptr,
    stride_sb,
    stride_sr,
    stride_sp,
    stride_sc,
    stride_cb,
    stride_cr,
    stride_cc,
    stride_csb,
    stride_csr,
    stride_csc,
    stride_ab,
    stride_ar,
    stride_nb,
    stride_nr,
    stride_pb,
    stride_pr,
    stride_pp,
    stride_pc,
    stride_vb,
    stride_vr,
    stride_vc,
    R: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VOCAB: tl.constexpr,
    HAS_CAND_SCORES: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    HAS_CNT: tl.constexpr,
    base_tau,
    tau_ramp,
    logz_power,
):
    b = tl.program_id(0)
    rp = tl.program_id(1)
    r = rp // K
    p = rp - r * K
    if r == 0 and p > 0:
        return

    c_offs = tl.arange(0, BLOCK_K)
    in_k = c_offs < K

    cid = tl.load(
        cand_ids_ptr + b * stride_cb + r * stride_cr + c_offs * stride_cc,
        mask=in_k,
        other=-1,
    )
    ok = in_k & (cid >= 0) & (cid < VOCAB)

    if HAS_CNT:
        cnt = tl.load(cand_cnt_ptr + b * stride_nb + r * stride_nr)
        ok = ok & (c_offs < cnt)

    if HAS_CAND_SCORES:
        cs = tl.load(
            cand_scores_ptr + b * stride_csb + r * stride_csr + c_offs * stride_csc,
            mask=in_k,
            other=float("nan"),
        ).to(tl.float32)
        ok = ok & (cs == cs)

    if p == 0:
        tl.store(
            valid_out_ptr + b * stride_vb + r * stride_vr + c_offs * stride_vc,
            ok.to(tl.int8),
            mask=in_k,
        )

    raw_s = tl.load(
        scores_ptr + b * stride_sb + r * stride_sr + p * stride_sp + c_offs * stride_sc,
        mask=in_k,
        other=float("nan"),
    ).to(tl.float32)
    valid_s = ok & (raw_s == raw_s) & (tl.abs(raw_s) < float("inf"))

    row_tau = base_tau + tau_ramp * r.to(tl.float32)
    row_tau = tl.minimum(tl.maximum(row_tau, 0.1), 10.0)
    inv_tau = 1.0 / row_tau

    z = tl.where(valid_s, raw_s * inv_tau, -float("inf"))
    row_max = tl.max(z, axis=0)
    has_valid = tl.sum(valid_s.to(tl.int32), axis=0) > 0
    exp_v = tl.where(valid_s & has_valid, tl.exp(z - row_max), 0.0)
    denom = tl.sum(exp_v, axis=0)
    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    probs = exp_v * inv_denom

    if HAS_ALPHA:
        lp = tl.minimum(tl.maximum(logz_power, 0.0), 2.0)
        if lp > 0.0:
            alpha = tl.load(row_alpha_ptr + b * stride_ab + r * stride_ar).to(
                tl.float32
            )
            alpha = tl.minimum(tl.maximum(alpha, 1e-4), 1.0)
            scale = tl.where(
                lp == 1.0,
                alpha,
                tl.where(lp == 0.5, tl.sqrt(alpha), tl.exp(lp * tl.log(alpha))),
            )
            probs = probs * scale

    tl.store(
        prob_out_ptr
        + b * stride_pb
        + r * stride_pr
        + p * stride_pp
        + c_offs * stride_pc,
        probs,
        mask=in_k,
    )


@triton.jit
def _dflash_tree_select_kernel(
    prob_ptr,
    valid_ptr,
    cand_ids_ptr,
    anchor_ids_ptr,
    prefix_lens_ptr,
    draft_tokens_out_ptr,
    positions_out_ptr,
    retrieve_index_out_ptr,
    retrieve_next_token_out_ptr,
    retrieve_next_sibling_out_ptr,
    attn_mask_out_ptr,
    qlen_mask_out_ptr,
    stride_pb,
    stride_pr,
    stride_pp,
    stride_pc,
    stride_vb,
    stride_vr,
    stride_vc,
    stride_cb,
    stride_cr,
    stride_cc,
    stride_qb,
    stride_qw,
    R: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VOCAB: tl.constexpr,
    WRITE_QLEN_MASK: tl.constexpr,
    gamma,
):
    b = tl.program_id(0)
    w_offs = tl.arange(0, BLOCK_W)
    k_offs = tl.arange(0, BLOCK_K)
    k_in = k_offs < K
    w_in = w_offs < WIDTH

    raw_anchor = tl.load(anchor_ids_ptr + b).to(tl.int64)
    safe_anchor = tl.where((raw_anchor >= 0) & (raw_anchor < VOCAB), raw_anchor, 0)
    prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)

    # Node arrays kept in registers (WIDTH <= 16).
    token_arr = tl.where(w_offs == 0, safe_anchor, 0)
    parent_arr = tl.where(w_offs == 0, -1, _UNUSED_PARENT_TL)
    depth_arr = tl.where(w_offs == 0, 0, 1)
    mask_arr = tl.where(w_offs == 0, 1, 1 | (1 << w_offs))

    p0 = tl.load(
        prob_ptr + b * stride_pb + k_offs * stride_pc,
        mask=k_in,
        other=0.0,
    ).to(tl.float32)
    v0 = tl.load(
        valid_ptr + b * stride_vb + k_offs * stride_vc,
        mask=k_in,
        other=0,
    )
    c0 = tl.load(
        cand_ids_ptr + b * stride_cb + k_offs * stride_cc,
        mask=k_in,
        other=0,
    ).to(tl.int32)

    g_clamped = tl.minimum(tl.maximum(gamma, 0.1), 1.0)
    row0_score = tl.where(k_in & (v0 != 0), p0 * g_clamped, -1.0)
    score_tile = tl.where(w_offs[:, None] == 0, row0_score[None, :], -1.0)
    cid_tile = tl.where(w_offs[:, None] == 0, c0[None, :], 0)

    for step in range(1, WIDTH):
        # 1) Highest score
        row_max_s = tl.max(score_tile, axis=1)
        best_score = tl.max(row_max_s, axis=0)
        valid_step = best_score >= 0.0

        # 2) Smallest parent index u among score ties
        tied_s = valid_step & (score_tile == best_score)
        u_has_tie = tl.sum(tied_s.to(tl.int32), axis=1) > 0
        best_u = tl.min(tl.where(u_has_tie, w_offs, _INF_I32), axis=0)

        # 3) Smallest token id among (score, u) ties
        tied_u = tied_s & (w_offs[:, None] == best_u)
        cid_cand = tl.where(tied_u, cid_tile, _INF_I32)
        best_cid = tl.min(tl.min(cid_cand, axis=1), axis=0)

        # 4) Smallest candidate slot c among remaining ties
        tied_c = tied_u & (cid_tile == best_cid)
        c_cand = tl.where(tied_c, k_offs[None, :], _INF_I32)
        best_c = tl.min(tl.min(c_cand, axis=1), axis=0)

        d_u = tl.sum(tl.where(w_offs == best_u, depth_arr, 0), axis=0)
        mask_u = tl.sum(tl.where(w_offs == best_u, mask_arr, 0), axis=0)
        d_new = d_u + 1
        new_mask = mask_u | (1 << step)
        safe_cid = tl.where(
            (best_cid >= 0) & (best_cid < VOCAB), best_cid.to(tl.int64), 0
        )

        is_step = w_offs == step
        token_arr = tl.where(is_step & valid_step, safe_cid, token_arr)
        parent_arr = tl.where(is_step & valid_step, best_u, parent_arr)
        depth_arr = tl.where(is_step & valid_step, d_new, depth_arr)
        mask_arr = tl.where(is_step & valid_step, new_mask, mask_arr)

        # Mark (best_u, best_c) expanded.
        is_exp = valid_step & (w_offs[:, None] == best_u) & (k_offs[None, :] == best_c)
        score_tile = tl.where(is_exp, -1.0, score_tile)

        can_expand = valid_step & (d_new < R)
        row_d = tl.minimum(tl.maximum(d_new, 0), R - 1)
        safe_bc = tl.where(can_expand, best_c, 0)
        new_p = tl.load(
            prob_ptr
            + b * stride_pb
            + row_d * stride_pr
            + safe_bc * stride_pp
            + k_offs * stride_pc,
            mask=k_in & can_expand,
            other=0.0,
        ).to(tl.float32)
        new_v = tl.load(
            valid_ptr + b * stride_vb + row_d * stride_vr + k_offs * stride_vc,
            mask=k_in & can_expand,
            other=0,
        )
        new_cid = tl.load(
            cand_ids_ptr + b * stride_cb + row_d * stride_cr + k_offs * stride_cc,
            mask=k_in & can_expand,
            other=0,
        ).to(tl.int32)
        new_row_s = tl.where(
            can_expand & k_in & (new_v != 0),
            best_score * new_p * g_clamped,
            -1.0,
        )
        score_tile = tl.where(is_step[:, None], new_row_s[None, :], score_tile)
        cid_tile = tl.where(is_step[:, None], new_cid[None, :], cid_tile)

    # Emit SGLang EagleVerifyInput-compatible arrays.
    base_off = b * WIDTH + w_offs
    tl.store(draft_tokens_out_ptr + base_off, token_arr, mask=w_in)
    tl.store(positions_out_ptr + base_off, prefix + depth_arr.to(tl.int64), mask=w_in)
    tl.store(retrieve_index_out_ptr + base_off, base_off.to(tl.int64), mask=w_in)

    # Vectorized child and sibling linked lists (excludes UNUSED_PARENT == -2).
    valid_child = w_in[None, :] & (w_offs[None, :] > 0) & (parent_arr[None, :] >= 0)
    is_child = valid_child & (parent_arr[None, :] == w_offs[:, None])
    first_child = tl.min(tl.where(is_child, w_offs[None, :], _INF_I32), axis=1)
    nxt_tok = tl.where(first_child < _INF_I32, first_child, -1).to(tl.int64)

    is_later_sib = (
        w_in[:, None]
        & w_in[None, :]
        & (parent_arr[:, None] >= 0)
        & (parent_arr[:, None] == parent_arr[None, :])
        & (w_offs[None, :] > w_offs[:, None])
    )
    next_sib = tl.min(tl.where(is_later_sib, w_offs[None, :], _INF_I32), axis=1)
    nxt_sib = tl.where(next_sib < _INF_I32, next_sib, -1).to(tl.int64)

    tl.store(retrieve_next_token_out_ptr + base_off, nxt_tok, mask=w_in)
    tl.store(retrieve_next_sibling_out_ptr + base_off, nxt_sib, mask=w_in)
    tl.store(
        attn_mask_out_ptr + b * stride_qb + w_offs * stride_qw,
        mask_arr.to(tl.int32),
        mask=w_in,
    )

    if WRITE_QLEN_MASK:
        bits = ((mask_arr[:, None] >> w_offs[None, :]) & 1) != 0
        q_idx = b * (WIDTH * WIDTH) + w_offs[:, None] * WIDTH + w_offs[None, :]
        tl.store(
            qlen_mask_out_ptr + q_idx,
            bits.to(qlen_mask_out_ptr.dtype.element_ty),
            mask=w_in[:, None] & w_in[None, :],
        )


@triton.jit
def _dflash_write_full_mask_kernel(
    attn_mask_ptr,
    prefix_lens_ptr,
    mask_indptr_ptr,
    out_mask_ptr,
    stride_qb,
    stride_qw,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    q = tl.program_id(1)
    prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)
    row_len = prefix + WIDTH
    mask_start = tl.load(mask_indptr_ptr + b).to(tl.int64)
    row_base = mask_start + q.to(tl.int64) * row_len
    ones = tl.full([BLOCK_N], 1, dtype=out_mask_ptr.dtype.element_ty)

    # Fill prefix columns with 1.
    for start in range(0, prefix, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        tl.store(out_mask_ptr + row_base + offs, ones, mask=offs < prefix)

    # Fill WIDTH tree columns from bitmask.
    q_bits = tl.load(attn_mask_ptr + b * stride_qb + q * stride_qw)
    k_offs = tl.arange(0, BLOCK_W)
    k_in = k_offs < WIDTH
    allow = (((q_bits >> k_offs) & 1) != 0).to(out_mask_ptr.dtype.element_ty)
    tl.store(out_mask_ptr + row_base + prefix + k_offs, allow, mask=k_in)


@triton.jit
def _dflash_bellman_select_kernel(
    prob_ptr,
    valid_ptr,
    cand_ids_ptr,
    arg_c_ptr,
    out_tokens_ptr,
    stride_pb,
    stride_pr,
    stride_pp,
    stride_pc,
    stride_vb,
    stride_vr,
    stride_vc,
    stride_cb,
    stride_cr,
    stride_cc,
    stride_ab,
    stride_ar,
    stride_ap,
    stride_ob,
    stride_or,
    R: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    VOCAB: tl.constexpr,
    VITERBI_LOG: tl.constexpr,
):
    b = tl.program_id(0)
    k_offs = tl.arange(0, BLOCK_K)
    k_in = k_offs < K

    v_cur = tl.zeros([BLOCK_K], dtype=tl.float32)

    for step in range(R - 1, 0, -1):
        r = step
        pr = tl.load(
            prob_ptr
            + b * stride_pb
            + r * stride_pr
            + k_offs[:, None] * stride_pp
            + k_offs[None, :] * stride_pc,
            mask=k_in[:, None] & k_in[None, :],
            other=0.0,
        ).to(tl.float32)
        vr = tl.load(
            valid_ptr + b * stride_vb + r * stride_vr + k_offs * stride_vc,
            mask=k_in,
            other=0,
        )
        cid = tl.load(
            cand_ids_ptr + b * stride_cb + r * stride_cr + k_offs * stride_cc,
            mask=k_in,
            other=0,
        ).to(tl.int32)
        valid_c = k_in & (vr != 0)
        if VITERBI_LOG:
            vals = tl.log(tl.maximum(pr, 1e-30)) + v_cur[None, :]
        else:
            vals = pr * (1.0 + v_cur[None, :])
        vals = tl.where(k_in[:, None] & valid_c[None, :], vals, -float("inf"))
        best_v = tl.max(vals, axis=1)
        has_win = tl.sum(valid_c.to(tl.int32), axis=0) > 0
        tied = (vals == best_v[:, None]) & valid_c[None, :] & has_win
        best_cid = tl.min(tl.where(tied, cid[None, :], _INF_I32), axis=1)
        tied_cid = tied & (cid[None, :] == best_cid[:, None])
        best_c = tl.min(tl.where(tied_cid, k_offs[None, :], _INF_I32), axis=1)
        best_c = tl.where(has_win & (best_c < _INF_I32), best_c, -1)
        v_cur = tl.where(has_win, best_v, 0.0)
        tl.store(
            arg_c_ptr + b * stride_ab + r * stride_ar + k_offs * stride_ap,
            best_c.to(tl.int32),
            mask=k_in,
        )

    # Row 0 decision.
    p0 = tl.load(
        prob_ptr + b * stride_pb + k_offs * stride_pc,
        mask=k_in,
        other=0.0,
    ).to(tl.float32)
    v0 = tl.load(
        valid_ptr + b * stride_vb + k_offs * stride_vc,
        mask=k_in,
        other=0,
    )
    cid0 = tl.load(
        cand_ids_ptr + b * stride_cb + k_offs * stride_cc,
        mask=k_in,
        other=0,
    ).to(tl.int32)
    valid0 = k_in & (v0 != 0)
    if VITERBI_LOG:
        val0 = tl.log(tl.maximum(p0, 1e-30)) + v_cur
    else:
        val0 = p0 * (1.0 + v_cur)
    val0 = tl.where(valid0, val0, -float("inf"))
    best_v0 = tl.max(val0, axis=0)
    has_w0 = tl.sum(valid0.to(tl.int32), axis=0) > 0
    tied0 = (val0 == best_v0) & valid0 & has_w0
    best_cid0 = tl.min(tl.where(tied0, cid0, _INF_I32), axis=0)
    tied_cid0 = tied0 & (cid0 == best_cid0)
    chosen_c = tl.min(tl.where(tied_cid0, k_offs, _INF_I32), axis=0)
    chosen_c = tl.where(has_w0 & (chosen_c < _INF_I32), chosen_c, -1)

    prev_c = chosen_c
    for r in range(0, R):
        ok = prev_c >= 0
        safe_c = tl.where(ok, prev_c, 0)
        tok = tl.load(
            cand_ids_ptr + b * stride_cb + r * stride_cr + safe_c * stride_cc
        ).to(tl.int64)
        vr = tl.load(valid_ptr + b * stride_vb + r * stride_vr + safe_c * stride_vc)
        tok_ok = ok & (vr != 0) & (tok >= 0) & (tok < VOCAB)
        tl.store(
            out_tokens_ptr + b * stride_ob + r * stride_or,
            tl.where(tok_ok, tok, 0),
        )
        if r + 1 < R:
            next_c = tl.load(
                arg_c_ptr + b * stride_ab + (r + 1) * stride_ar + safe_c * stride_ap
            )
            prev_c = tl.where(tok_ok, next_c, -1)


def _compute_prob_lattice(
    *,
    scores: torch.Tensor,
    cand_ids: torch.Tensor,
    vocab_size: int,
    tau: float,
    tau_ramp: float,
    logz_power: float,
    cand_scores: Optional[torch.Tensor] = None,
    row_alpha: Optional[torch.Tensor] = None,
    cand_cnt: Optional[torch.Tensor] = None,
    prob_buf: Optional[torch.Tensor] = None,
    valid_buf: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs, r_dim, _, k_dim = scores.shape
    block_k = triton.next_power_of_2(k_dim)
    prob_out = (
        prob_buf[:bs]
        if prob_buf is not None
        else torch.empty(
            (bs, r_dim, k_dim, k_dim), dtype=torch.float32, device=scores.device
        )
    )
    valid_out = (
        valid_buf[:bs]
        if valid_buf is not None
        else torch.empty((bs, r_dim, k_dim), dtype=torch.int8, device=scores.device)
    )
    dummy_cs = cand_scores if cand_scores is not None else scores
    dummy_al = row_alpha if row_alpha is not None else scores
    dummy_cn = cand_cnt if cand_cnt is not None else cand_ids
    _dflash_prob_lattice_kernel[(bs, r_dim * k_dim)](
        scores,
        cand_ids,
        dummy_cs,
        dummy_al,
        dummy_cn,
        prob_out,
        valid_out,
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        scores.stride(3),
        cand_ids.stride(0),
        cand_ids.stride(1),
        cand_ids.stride(2),
        dummy_cs.stride(0),
        dummy_cs.stride(1),
        dummy_cs.stride(2) if dummy_cs.ndim >= 3 else 1,
        dummy_al.stride(0),
        dummy_al.stride(1),
        dummy_cn.stride(0),
        dummy_cn.stride(1),
        prob_out.stride(0),
        prob_out.stride(1),
        prob_out.stride(2),
        prob_out.stride(3),
        valid_out.stride(0),
        valid_out.stride(1),
        valid_out.stride(2),
        R=r_dim,
        K=k_dim,
        BLOCK_K=block_k,
        VOCAB=int(vocab_size),
        HAS_CAND_SCORES=cand_scores is not None,
        HAS_ALPHA=row_alpha is not None and logz_power > 0.0,
        HAS_CNT=cand_cnt is not None,
        base_tau=float(tau),
        tau_ramp=float(tau_ramp),
        logz_power=float(logz_power),
        num_warps=1,
    )
    return prob_out, valid_out


def write_tree_full_mask(
    *,
    attn_mask: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_mask: torch.Tensor,
    width: int,
    mask_indptr_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bs = attn_mask.shape[0]
    row_lens = prefix_lens.to(torch.int64) + width
    mask_indptr = (
        mask_indptr_out[: bs + 1]
        if mask_indptr_out is not None
        else torch.zeros((bs + 1,), dtype=torch.int64, device=attn_mask.device)
    )
    mask_indptr[0] = 0
    mask_indptr[1 : bs + 1] = torch.cumsum(row_lens * width, dim=0)
    prefix_lens = prefix_lens.contiguous()
    _dflash_write_full_mask_kernel[(bs, width)](
        attn_mask,
        prefix_lens,
        mask_indptr,
        out_mask,
        attn_mask.stride(0),
        attn_mask.stride(1),
        WIDTH=width,
        BLOCK_W=triton.next_power_of_2(width),
        BLOCK_N=128,
        num_warps=4,
    )
    return mask_indptr


def build_dflash_tree(
    *,
    cand_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_ids: torch.Tensor,
    prefix_lens: torch.Tensor,
    vocab_size: int,
    tau: float = 1.5,
    gamma: float = 1.0,
    tau_ramp: float = 0.0,
    logz_power: float = 0.0,
    cand_scores: Optional[torch.Tensor] = None,
    row_alpha: Optional[torch.Tensor] = None,
    cand_cnt: Optional[torch.Tensor] = None,
    mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    full_mask_buf: Optional[torch.Tensor] = None,
    prob_buf: Optional[torch.Tensor] = None,
    valid_buf: Optional[torch.Tensor] = None,
    draft_tokens_out: Optional[torch.Tensor] = None,
    positions_out: Optional[torch.Tensor] = None,
    retrieve_index_out: Optional[torch.Tensor] = None,
    retrieve_next_token_out: Optional[torch.Tensor] = None,
    retrieve_next_sibling_out: Optional[torch.Tensor] = None,
    attn_mask_out: Optional[torch.Tensor] = None,
    qlen_mask_out: Optional[torch.Tensor] = None,
    mask_indptr_out: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Build calibrated best-first DFlash-2 draft trees (up to 16 nodes) without host sync."""
    bs, r_dim, _, k_dim = scores.shape
    width = r_dim + 1
    if not (2 <= width <= 16):
        raise ValueError(f"DFlash tree builder supports width in [2, 16], got {width}.")
    block_w = triton.next_power_of_2(width)
    block_k = triton.next_power_of_2(k_dim)

    if not scores.is_cuda:
        from sglang.srt.speculative.dflash_tree import (
            build_tree_from_scores_ref,
            emit_tree_verify_metadata_ref,
        )

        plans = []
        c_list = cand_ids.detach().cpu().tolist()
        s_list = scores.detach().float().cpu().tolist()
        cs_list = (
            cand_scores.detach().float().cpu().tolist()
            if cand_scores is not None
            else [[0.0] * k_dim for _ in range(r_dim)]
        )
        al_list = (
            row_alpha.detach().float().cpu().tolist() if row_alpha is not None else None
        )
        cn_list = cand_cnt.detach().cpu().tolist() if cand_cnt is not None else None
        anc_list = anchor_ids.detach().cpu().tolist()
        pref_list = prefix_lens.detach().cpu().tolist()
        for b in range(bs):
            plans.append(
                build_tree_from_scores_ref(
                    cand_ids=c_list[b],
                    cand_scores=cs_list[b] if cand_scores is not None else cs_list,
                    scores=s_list[b],
                    anchor_id=anc_list[b],
                    vocab_size=vocab_size,
                    tau=tau,
                    gamma=gamma,
                    row_alpha=al_list[b] if al_list is not None else None,
                    cand_cnt=cn_list[b] if cn_list is not None else None,
                    tau_ramp=tau_ramp,
                    logz_power=logz_power,
                    max_w=width,
                )
            )
        return emit_tree_verify_metadata_ref(
            plans=plans,
            prefix_lens=pref_list,
            mask_mode=mask_mode,
            width=width,
            device=scores.device,
        )

    device = scores.device
    prob_out, valid_out = _compute_prob_lattice(
        scores=scores,
        cand_ids=cand_ids,
        vocab_size=vocab_size,
        tau=tau,
        tau_ramp=tau_ramp,
        logz_power=logz_power,
        cand_scores=cand_scores,
        row_alpha=row_alpha,
        cand_cnt=cand_cnt,
        prob_buf=prob_buf,
        valid_buf=valid_buf,
    )

    draft_tokens = (
        draft_tokens_out[:bs]
        if draft_tokens_out is not None
        else torch.empty((bs, width), dtype=torch.int64, device=device)
    )
    positions = (
        positions_out[: bs * width]
        if positions_out is not None
        else torch.empty((bs * width,), dtype=torch.int64, device=device)
    )
    retrieve_index = (
        retrieve_index_out[:bs]
        if retrieve_index_out is not None
        else torch.empty((bs, width), dtype=torch.int64, device=device)
    )
    retrieve_next_token = (
        retrieve_next_token_out[:bs]
        if retrieve_next_token_out is not None
        else torch.empty((bs, width), dtype=torch.int64, device=device)
    )
    retrieve_next_sibling = (
        retrieve_next_sibling_out[:bs]
        if retrieve_next_sibling_out is not None
        else torch.empty((bs, width), dtype=torch.int64, device=device)
    )
    attn_mask = (
        attn_mask_out[:bs]
        if attn_mask_out is not None
        else torch.empty((bs, width), dtype=torch.int32, device=device)
    )
    write_qlen = mask_mode == TreeMaskMode.QLEN_ONLY
    qlen_mask = (
        qlen_mask_out[: bs * width * width]
        if (write_qlen and qlen_mask_out is not None)
        else (
            torch.empty((bs * width * width,), dtype=torch.bool, device=device)
            if write_qlen
            else attn_mask
        )
    )

    anchor_ids = anchor_ids.contiguous()
    prefix_lens = prefix_lens.contiguous()
    _dflash_tree_select_kernel[(bs,)](
        prob_out,
        valid_out,
        cand_ids,
        anchor_ids,
        prefix_lens,
        draft_tokens,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        attn_mask,
        qlen_mask,
        prob_out.stride(0),
        prob_out.stride(1),
        prob_out.stride(2),
        prob_out.stride(3),
        valid_out.stride(0),
        valid_out.stride(1),
        valid_out.stride(2),
        cand_ids.stride(0),
        cand_ids.stride(1),
        cand_ids.stride(2),
        attn_mask.stride(0),
        attn_mask.stride(1),
        R=r_dim,
        K=k_dim,
        WIDTH=width,
        BLOCK_W=block_w,
        BLOCK_K=block_k,
        VOCAB=int(vocab_size),
        WRITE_QLEN_MASK=write_qlen,
        gamma=float(gamma),
        num_warps=4,
    )

    if mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        custom_mask = attn_mask.to(torch.uint16).reshape(-1)
    elif mask_mode == TreeMaskMode.QLEN_ONLY:
        custom_mask = qlen_mask
    elif mask_mode == TreeMaskMode.FULL_MASK:
        if full_mask_buf is not None:
            custom_mask = full_mask_buf
        else:
            total = int((prefix_lens.to(torch.int64) + width).sum().item()) * width
            custom_mask = torch.empty((total,), dtype=torch.bool, device=device)
        write_tree_full_mask(
            attn_mask=attn_mask,
            prefix_lens=prefix_lens,
            out_mask=custom_mask,
            width=width,
            mask_indptr_out=mask_indptr_out,
        )
    else:
        raise NotImplementedError(f"Unsupported TreeMaskMode: {mask_mode}")

    return {
        "draft_tokens": draft_tokens,
        "positions": positions,
        "retrieve_index": retrieve_index,
        "retrieve_next_token": retrieve_next_token,
        "retrieve_next_sibling": retrieve_next_sibling,
        "attn_mask": attn_mask,
        "custom_mask": custom_mask,
    }


def select_dflash_chain_dp(
    *,
    cand_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_ids: torch.Tensor,
    vocab_size: int,
    tau: float = 1.5,
    viterbi_log: bool = False,
    cand_scores: Optional[torch.Tensor] = None,
    cand_cnt: Optional[torch.Tensor] = None,
    out_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select a calibrated linear draft chain via Bellman DP or Viterbi DP."""
    bs, r_dim, _, k_dim = scores.shape
    if not scores.is_cuda:
        from sglang.srt.speculative.dflash_tree import bellman_from_scores_ref

        c_list = cand_ids.detach().cpu().tolist()
        s_list = scores.detach().float().cpu().tolist()
        cs_list = (
            cand_scores.detach().float().cpu().tolist()
            if cand_scores is not None
            else [[0.0] * k_dim for _ in range(r_dim)]
        )
        cn_list = cand_cnt.detach().cpu().tolist() if cand_cnt is not None else None
        anc_list = anchor_ids.detach().cpu().tolist()
        rows = []
        for b in range(bs):
            ids, _ = bellman_from_scores_ref(
                cand_ids=c_list[b],
                cand_scores=cs_list[b] if cand_scores is not None else cs_list,
                scores=s_list[b],
                anchor_id=anc_list[b],
                vocab_size=vocab_size,
                tau=tau,
                viterbi_log=viterbi_log,
                cand_cnt=cn_list[b] if cn_list is not None else None,
            )
            rows.append(ids[1:])
        res = torch.tensor(rows, dtype=torch.int64, device=scores.device)
        if out_tokens is not None:
            out_tokens[:bs].copy_(res)
            return out_tokens[:bs]
        return res

    prob_out, valid_out = _compute_prob_lattice(
        scores=scores,
        cand_ids=cand_ids,
        vocab_size=vocab_size,
        tau=tau,
        tau_ramp=0.0,
        logz_power=0.0,
        cand_scores=cand_scores,
        cand_cnt=cand_cnt,
    )
    arg_c = torch.empty((bs, r_dim, k_dim), dtype=torch.int32, device=scores.device)
    tokens = (
        out_tokens[:bs]
        if out_tokens is not None
        else torch.empty((bs, r_dim), dtype=torch.int64, device=scores.device)
    )
    _dflash_bellman_select_kernel[(bs,)](
        prob_out,
        valid_out,
        cand_ids,
        arg_c,
        tokens,
        prob_out.stride(0),
        prob_out.stride(1),
        prob_out.stride(2),
        prob_out.stride(3),
        valid_out.stride(0),
        valid_out.stride(1),
        valid_out.stride(2),
        cand_ids.stride(0),
        cand_ids.stride(1),
        cand_ids.stride(2),
        arg_c.stride(0),
        arg_c.stride(1),
        arg_c.stride(2),
        tokens.stride(0),
        tokens.stride(1),
        R=r_dim,
        K=k_dim,
        BLOCK_K=triton.next_power_of_2(k_dim),
        VOCAB=int(vocab_size),
        VITERBI_LOG=bool(viterbi_log),
        num_warps=4,
    )
    return tokens
