from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_dflash_mamba_commit_kernel(
    prefix_lens,
    commit_lens,
    last_steps,
    track_steps,
    prefix_stride: tl.constexpr,
    commit_stride: tl.constexpr,
    batch_size: tl.constexpr,
    track_interval: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    valid = row < batch_size
    commit = tl.load(commit_lens + row * commit_stride, valid, 0).to(tl.int64)
    tl.store(last_steps + row, commit - 1, valid)
    if HAS_TRACK:
        prefix = tl.load(prefix_lens + row * prefix_stride, valid, 0).to(tl.int64)
        post = prefix + commit
        crossed = prefix // track_interval != post // track_interval
        step = tl.maximum(post // track_interval * track_interval - prefix - 1, 0)
        step = tl.where(crossed & (step < commit), step, -1)
        tl.store(track_steps + row, step, valid)


def _prepare_dflash_mamba_commit(
    prefix_lens: torch.Tensor,
    commit_lens: torch.Tensor,
    last_steps_out: torch.Tensor,
    track_steps_out: torch.Tensor,
    track_interval: int,
    has_track: bool,
) -> None:
    bs = commit_lens.numel()
    if bs:
        _prepare_dflash_mamba_commit_kernel[(1,)](
            prefix_lens,
            commit_lens,
            last_steps_out,
            track_steps_out,
            prefix_lens.stride(0),
            commit_lens.stride(0),
            bs,
            track_interval,
            has_track,
            triton.next_power_of_2(bs),
            num_warps=1,
        )


@triton.jit
def _dflash_accept_bonus_contig_kernel(
    candidates_ptr,
    target_top1_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    prefix_lens_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    target_row_stride,
    accept_stride,
    commit_stride,
    bonus_stride,
    out_tokens_row_stride,
    prefix_lens_stride,
    new_seq_lens_stride,
    block_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_mask = cols < (block_size - 1)

    candidate_row_ptr = candidates_ptr + row * candidates_row_stride
    target_row_ptr = target_top1_ptr + row * target_row_stride
    candidate_tail = tl.load(candidate_row_ptr + cols + 1, mask=draft_mask, other=0)

    accept_len = tl.full((), 0, tl.int32)
    prefix_live = tl.full((), 1, tl.int32)
    for col in range(BLOCK_SIZE - 1):
        in_range = col < (block_size - 1)
        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)
        target_id = tl.load(target_row_ptr + col, mask=in_range, other=0)
        match_i32 = (candidate_id == target_id).to(tl.int32)
        keep = in_range & (prefix_live != 0) & (match_i32 != 0)
        accept_len += keep.to(tl.int32)
        prefix_live = tl.where(in_range, prefix_live & match_i32, prefix_live)

    commit_len = accept_len + 1
    bonus_id = tl.load(target_row_ptr + accept_len.to(tl.int64))
    new_seq_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride) + commit_len

    tl.store(accept_lens_out_ptr + row * accept_stride, accept_len)
    tl.store(commit_lens_out_ptr + row * commit_stride, commit_len)
    tl.store(bonus_ids_out_ptr + row * bonus_stride, bonus_id)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, new_seq_len)

    out_val = tl.where(draft_mask, candidate_tail, 0)
    out_val = tl.where(cols == accept_len, bonus_id, out_val)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols, out_val, mask=row_mask
    )


def _pick_num_warps(block_size: int) -> int:
    if block_size <= 16:
        return 1
    if block_size <= 32:
        return 2
    if block_size <= 64:
        return 4
    return 8


def _is_row_major_contiguous_2d(x: torch.Tensor) -> bool:
    return x.ndim == 2 and x.is_contiguous()


def _compute_dflash_accept_bonus_triton_unchecked(
    candidates: torch.Tensor,
    target_top1: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    num_accept_tokens_out: torch.Tensor,
    bonus_tokens_out: torch.Tensor,
    out_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    batch_size, block_size = candidates.shape
    if batch_size == 0:
        return

    if not _is_row_major_contiguous_2d(candidates):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous candidates.")
    if not _is_row_major_contiguous_2d(target_top1):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous target_top1.")
    if not _is_row_major_contiguous_2d(out_tokens):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous out_tokens.")
    if not num_correct_drafts_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous num_correct_drafts_out."
        )
    if not num_accept_tokens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous num_accept_tokens_out."
        )
    if not bonus_tokens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous bonus_tokens_out."
        )
    if prefix_lens.ndim != 1:
        raise ValueError("DFLASH Triton accept_bonus requires 1D prefix_lens.")
    if not new_seq_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous new_seq_lens_out."
        )

    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _dflash_accept_bonus_contig_kernel[(batch_size,)](
        candidates,
        target_top1,
        num_correct_drafts_out,
        num_accept_tokens_out,
        bonus_tokens_out,
        out_tokens,
        prefix_lens,
        new_seq_lens_out,
        candidates.stride(0),
        target_top1.stride(0),
        num_correct_drafts_out.stride(0),
        num_accept_tokens_out.stride(0),
        bonus_tokens_out.stride(0),
        out_tokens.stride(0),
        prefix_lens.stride(0),
        new_seq_lens_out.stride(0),
        block_size,
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _dflash_commit_block_kernel(
    candidates_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    num_accept_tokens_out_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    candidates_col_stride,
    num_correct_stride,
    bonus_stride,
    prefix_lens_stride,
    out_tokens_row_stride,
    num_accept_stride,
    new_seq_lens_stride,
    block_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    num_correct = tl.load(num_correct_drafts_ptr + row * num_correct_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_stride).to(tl.int64)
    num_accept = num_correct.to(tl.int32) + 1
    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    tl.store(num_accept_tokens_out_ptr + row * num_accept_stride, num_accept)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, prefix_len + num_accept)

    drafts = tl.load(
        candidates_ptr
        + row * candidates_row_stride
        + (cols + 1) * candidates_col_stride,
        mask=cols < block_size - 1,
        other=0,
    ).to(tl.int64)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols,
        tl.where(cols == num_correct, bonus_token, drafts),
        mask=cols < block_size,
    )


def dflash_commit_block(
    candidates: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    num_accept_tokens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    """The committed block of an accept decided elsewhere, in one launch:
    ``out_tokens`` [bs, block_size] int64 gets ``candidates[:, 1:]`` with a zero
    last column and the bonus at ``num_correct_drafts``;
    ``num_accept_tokens_out = int32(num_correct_drafts) + 1``;
    ``new_seq_lens_out = prefix_lens + num_accept_tokens_out``.
    Any batch and block size; inputs may be strided; no host sync."""
    batch_size, block_size = candidates.shape
    # Triton rejects an empty grid.
    if batch_size == 0:
        return
    block = triton.next_power_of_2(block_size)
    _dflash_commit_block_kernel[(batch_size,)](
        candidates,
        num_correct_drafts,
        bonus_tokens,
        prefix_lens,
        out_tokens,
        num_accept_tokens_out,
        new_seq_lens_out,
        candidates.stride(0),
        candidates.stride(1),
        num_correct_drafts.stride(0),
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        out_tokens.stride(0),
        num_accept_tokens_out.stride(0),
        new_seq_lens_out.stride(0),
        block_size,
        BLOCK=block,
        num_warps=_pick_num_warps(block),
    )


@triton.jit
def _dflash_chain_accept_indices_kernel(
    num_accept_tokens_ptr,
    accept_indices_ptr,
    num_accept_stride,
    block_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    num_accept = tl.load(num_accept_tokens_ptr + row * num_accept_stride)
    flat = row * block_size + cols
    tl.store(
        accept_indices_ptr + flat,
        tl.where(cols < num_accept, flat, -1),
        mask=cols < block_size,
    )


def dflash_chain_accept_indices(
    num_accept_tokens: torch.Tensor, block_size: int
) -> torch.Tensor:
    """[bs, block_size] int64 flat offsets into the verify out_cache_loc of each
    accepted chain position, -1 past ``num_accept_tokens`` (EAGLE accept_index
    layout at topk 1). One launch, no host sync."""
    batch_size = num_accept_tokens.shape[0]
    accept_indices = torch.empty(
        (batch_size, block_size), dtype=torch.int64, device=num_accept_tokens.device
    )
    # Triton rejects an empty grid.
    if batch_size:
        block = triton.next_power_of_2(block_size)
        _dflash_chain_accept_indices_kernel[(batch_size,)](
            num_accept_tokens,
            accept_indices,
            num_accept_tokens.stride(0),
            block_size,
            BLOCK=block,
            num_warps=_pick_num_warps(block),
        )
    return accept_indices


@triton.jit
def _prepare_dflash_draft_block_contig_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    bonus_tokens_stride,
    prefix_lens_stride,
    req_pool_indices_stride,
    req_to_token_row_stride,
    block_ids_row_stride,
    positions_row_stride,
    cache_loc_row_stride,
    req_to_token_width,
    block_size,
    mask_token_id,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size

    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    req_idx = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride)

    logical_pos = prefix_len.to(tl.int64) + cols
    valid = row_mask & (logical_pos < req_to_token_width)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_row_stride
    slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)

    block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
    block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
    tl.store(
        block_ids_out_ptr + row * block_ids_row_stride + cols, block_ids, mask=row_mask
    )
    tl.store(
        positions_out_ptr + row * positions_row_stride + cols,
        logical_pos,
        mask=row_mask,
    )
    tl.store(
        cache_loc_out_ptr + row * cache_loc_row_stride + cols,
        slot_ids.to(tl.int64),
        mask=row_mask,
    )


def _prepare_dflash_draft_block_unchecked(
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
) -> None:
    batch_size = int(bonus_tokens.numel())
    if batch_size == 0:
        return

    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError("DFLASH Triton prepare_block requires row-major req_to_token.")
    if not _is_row_major_contiguous_2d(block_ids_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous block_ids_out."
        )
    if not _is_row_major_contiguous_2d(positions_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous positions_out."
        )
    if not _is_row_major_contiguous_2d(cache_loc_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous cache_loc_out."
        )

    block_size = int(block_ids_out.shape[1])
    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _prepare_dflash_draft_block_contig_kernel[(batch_size,)](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        block_ids_out.stride(0),
        positions_out.stride(0),
        cache_loc_out.stride(0),
        int(req_to_token.shape[1]),
        block_size,
        int(mask_token_id),
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):
    """One program per request: a slot's K scores stay in registers and the walk is a
    loop, so the slot-to-slot dependency costs nothing instead of one kernel each."""
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    temperature = tl.load(temperatures_ptr + row)
    greedy = tl.load(greedy_ptr + row) != 0
    previous = 0
    for slot in range(slots):
        base = (row * slots + slot) * top_k
        scores = tl.load(scores_ptr + (base + previous) * top_k + offsets).to(
            tl.float32
        )
        if greedy:
            # Same pick as torch.argmax: the first NaN if any, else the first max.
            is_nan = scores != scores
            best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
            hit = tl.where(has_nan, is_nan, scores == best)
            index = tl.min(tl.where(hit, offsets, top_k), axis=0)
            probabilities = tl.where(offsets == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
            probabilities = exponentials / tl.sum(exponentials, axis=0)
            uniform = tl.load(uniforms_ptr + row * slots + slot)
            index = tl.sum(
                tl.where(uniform >= tl.cumsum(probabilities, axis=0), 1, 0), axis=0
            )
            index = tl.minimum(index, top_k - 1)
        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))
        previous = index


def selector_walk_triton(
    *,
    candidate_ids,
    scores,
    uniforms,
    temperatures,
    greedy_mask,
):
    batch, slots, top_k = candidate_ids.shape
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
    q_rows = torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )
    _selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens,
        q_rows,
        slots=slots,
        top_k=top_k,
        num_warps=1,
    )
    return tokens, q_rows


def lazy_selector_applies(
    candidate_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
) -> bool:
    """Whether ``lazy_selector_walk_triton`` covers these selector tensors."""
    if (
        candidate_ids.dim() != 3
        or not candidate_ids.is_cuda
        or not predecessor_codebook.is_cuda
        or not successor_codebook.is_cuda
        or predecessor_codebook.dim() != 2
        or successor_codebook.dim() != 2
        or predecessor_codebook.stride(1) != 1
        or successor_codebook.stride(1) != 1
    ):
        return False
    _, slots, top_k = candidate_ids.shape
    state_rank = int(predecessor_codebook.shape[1])
    if (
        slots <= 0
        or top_k <= 0
        or state_rank <= 0
        or int(successor_codebook.shape[1]) != state_rank
    ):
        return False
    block_k = triton.next_power_of_2(int(top_k))
    block_r = triton.next_power_of_2(state_rank)
    # Keep per-CTA register tile [BLOCK_K, BLOCK_R] <= 16384 FP32 elements.
    return block_k <= 128 and block_r <= 1024 and (block_k * block_r) <= 16384


@triton.jit
def _lazy_selector_walk_kernel(
    H_PROJ_ptr,
    PRED_CB_ptr,
    SUCC_CB_ptr,
    CAND_IDS_ptr,
    UNARY_ptr,
    ANCHOR_ptr,
    UNIFORMS_ptr,
    TEMPS_ptr,
    GREEDY_ptr,
    TOKENS_OUT_ptr,
    Q_OUT_ptr,
    WALKED_SCORES_ptr,
    pred_stride_v,
    succ_stride_v,
    SLOTS: tl.constexpr,
    TOP_K: tl.constexpr,
    R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    WRITE_WALKED_SCORES: tl.constexpr,
):
    """Single-launch lazy on-path DFlash2 candidate selector walk.

    Grid: ``(B,)``. One CTA per request walks slots ``0..SLOTS-1`` in registers,
    gathering only the single realized predecessor row per slot instead of all
    ``K`` predecessors and avoiding the ``[B, SLOTS, K, K]`` score lattice.
    """
    b = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    r_offs = tl.arange(0, BLOCK_R)
    k_mask = k_offs < TOP_K
    r_mask = r_offs < R

    temp = tl.load(TEMPS_ptr + b).to(tl.float32)
    greedy = tl.load(GREEDY_ptr + b) != 0
    prev_tok = tl.load(ANCHOR_ptr + b).to(tl.int64)

    for slot in tl.static_range(SLOTS):
        slot_base = b * SLOTS + slot
        cand_base = slot_base * TOP_K

        if EVEN_R:
            h = tl.load(H_PROJ_ptr + slot_base * R + r_offs).to(tl.float32)
            pred = tl.load(PRED_CB_ptr + prev_tok * pred_stride_v + r_offs).to(
                tl.float32
            )
        else:
            h = tl.load(H_PROJ_ptr + slot_base * R + r_offs, mask=r_mask, other=0.0).to(
                tl.float32
            )
            pred = tl.load(
                PRED_CB_ptr + prev_tok * pred_stride_v + r_offs,
                mask=r_mask,
                other=0.0,
            ).to(tl.float32)
        q_vec = pred * h

        if EVEN_K:
            cand_ids = tl.load(CAND_IDS_ptr + cand_base + k_offs).to(tl.int64)
            unary = tl.load(UNARY_ptr + cand_base + k_offs).to(tl.float32)
        else:
            cand_ids = tl.load(
                CAND_IDS_ptr + cand_base + k_offs, mask=k_mask, other=0
            ).to(tl.int64)
            unary = tl.load(
                UNARY_ptr + cand_base + k_offs,
                mask=k_mask,
                other=-float("inf"),
            ).to(tl.float32)

        if EVEN_K and EVEN_R:
            keys = tl.load(
                SUCC_CB_ptr + cand_ids[:, None] * succ_stride_v + r_offs[None, :]
            ).to(tl.float32)
        else:
            kr_mask = k_mask[:, None] & r_mask[None, :]
            keys = tl.load(
                SUCC_CB_ptr + cand_ids[:, None] * succ_stride_v + r_offs[None, :],
                mask=kr_mask,
                other=0.0,
            ).to(tl.float32)

        scores = unary + tl.sum(keys * q_vec[None, :], axis=1)
        if not EVEN_K:
            scores = tl.where(k_mask, scores, -float("inf"))

        if WRITE_WALKED_SCORES:
            if EVEN_K:
                tl.store(WALKED_SCORES_ptr + cand_base + k_offs, scores)
            else:
                tl.store(WALKED_SCORES_ptr + cand_base + k_offs, scores, mask=k_mask)

        if greedy:
            # Match torch.argmax / _selector_walk_kernel: first NaN if any, else first max.
            is_nan = (scores != scores) & k_mask
            best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
            hit = tl.where(has_nan, is_nan, (scores == best) & k_mask)
            idx = tl.min(tl.where(hit, k_offs, TOP_K), axis=0)
            probs = tl.where(k_offs == idx, 1.0, 0.0)
        else:
            scaled = scores / temp
            row_max = tl.max(scaled, axis=0)
            exps = tl.where(k_mask, tl.exp(scaled - row_max), 0.0)
            probs = exps / tl.sum(exps, axis=0)
            u = tl.load(UNIFORMS_ptr + slot_base).to(tl.float32)
            idx = tl.sum(
                tl.where(k_mask & (u >= tl.cumsum(probs, axis=0)), 1, 0), axis=0
            )
            idx = tl.minimum(idx, TOP_K - 1)

        if EVEN_K:
            tl.store(Q_OUT_ptr + cand_base + k_offs, probs)
        else:
            tl.store(Q_OUT_ptr + cand_base + k_offs, probs, mask=k_mask)
        prev_tok = tl.load(CAND_IDS_ptr + cand_base + idx).to(tl.int64)
        tl.store(TOKENS_OUT_ptr + slot_base, prev_tok)


def lazy_selector_walk_triton(
    *,
    h_proj: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    return_walked_scores: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch lazy on-path DFlash2 candidate selector walk.

    Deterministic (no autotuner variance across TP ranks), zero host syncs,
    CUDA-graph safe, and optionally returns ``walked_scores [B, slots, K]`` for
    ``OnlineAcceptanceEstimator``.
    """
    batch, slots, top_k = (
        int(candidate_ids.shape[0]),
        int(candidate_ids.shape[1]),
        int(candidate_ids.shape[2]),
    )
    state_rank = int(predecessor_codebook.shape[1])
    device = candidate_ids.device

    tokens_out = torch.empty((batch, slots), dtype=torch.int64, device=device)
    q_out = torch.empty((batch, slots, top_k), dtype=torch.float32, device=device)
    walked_scores_out: Optional[torch.Tensor] = (
        torch.empty((batch, slots, top_k), dtype=torch.float32, device=device)
        if return_walked_scores
        else None
    )
    if batch == 0 or slots == 0:
        return tokens_out, q_out, walked_scores_out

    block_k = triton.next_power_of_2(top_k)
    block_r = triton.next_power_of_2(state_rank)
    num_warps = 4 if (block_k * block_r) >= 2048 else 2

    # Pass q_out as dummy pointer when WRITE_WALKED_SCORES=False (never dereferenced).
    walked_ptr = walked_scores_out if walked_scores_out is not None else q_out

    _lazy_selector_walk_kernel[(batch,)](
        h_proj.contiguous(),
        predecessor_codebook,
        successor_codebook,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        anchor_token_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens_out,
        q_out,
        walked_ptr,
        predecessor_codebook.stride(0),
        successor_codebook.stride(0),
        SLOTS=slots,
        TOP_K=top_k,
        R=state_rank,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        EVEN_K=(block_k == top_k),
        EVEN_R=(block_r == state_rank),
        WRITE_WALKED_SCORES=return_walked_scores,
        num_warps=num_warps,
    )
    return tokens_out, q_out, walked_scores_out


@triton.jit
def _fused_correct_drafts_and_bonus_kernel(
    candidates_ptr,
    target_predict_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    block_size,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    in_row = offs < block_size - 1
    drafts = tl.load(candidates_ptr + b * block_size + 1 + offs, mask=in_row, other=-1)
    targets = tl.load(target_predict_ptr + b * block_size + offs, mask=in_row, other=-2)
    eq = (drafts == targets) & in_row
    # Leading-match count = index of the first mismatch lane; lanes past the
    # row and all-match rows both resolve to block_size - 1 via the min.
    num_correct = tl.min(tl.where(eq, BLOCK, offs), 0)
    bonus_token = tl.load(target_predict_ptr + b * block_size + num_correct)
    tl.store(num_correct_drafts_ptr + b, num_correct.to(tl.int32))
    tl.store(bonus_tokens_ptr + b, bonus_token.to(tl.int64))


def compute_dflash_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens (greedy verify rule).

    Args:
        candidates: Token ids proposed by the DFlash draft, including the current token.
            Shape: [bs, block_size]. candidates[:, 0] is the current token.
        target_predict: Token ids predicted by the target model for each position in the block.
            Shape: [bs, block_size]. target_predict[:, t] corresponds to argmax at position t.

    Returns:
        correct_len: int32 tensor [bs], number of accepted *draft* tokens (excluding current token and bonus token).
        bonus: int64 tensor [bs], the target-predicted token at index correct_len (the "bonus" token to append).

    Notes:
        Matches the reference implementation rule:
          accept while candidates[:, 1:] == target_predict[:, :-1] consecutively.
    """
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if target_predict.shape != candidates.shape:
        raise ValueError(
            "target_predict must have the same shape as candidates. "
            f"candidates.shape={tuple(candidates.shape)}, target_predict.shape={tuple(target_predict.shape)}"
        )

    bs, block_size = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    if candidates.is_cuda:
        num_correct_drafts = torch.empty(
            bs, dtype=torch.int32, device=candidates.device
        )
        bonus_tokens = torch.empty(bs, dtype=torch.int64, device=candidates.device)
        _fused_correct_drafts_and_bonus_kernel[(bs,)](
            candidates.contiguous(),
            target_predict.contiguous(),
            num_correct_drafts,
            bonus_tokens,
            block_size,
            BLOCK=triton.next_power_of_2(max(block_size - 1, 1)),
        )
        return num_correct_drafts, bonus_tokens

    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    bonus = target_predict[torch.arange(bs, device=target_predict.device), correct_len]
    return correct_len.to(torch.int32), bonus.to(torch.int64)


@triton.jit
def _dflash_grouped_conv_kernel(
    hidden_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    hidden_size,
    hidden_row_stride,
    delta_row_stride,
    delta_tap_stride,
    base_tap_stride,
    out_row_stride,
    block_size,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden_size
    groups = cols // GROUP_SIZE
    position = row % block_size
    delta_row = delta_ptr + row * delta_row_stride + groups

    # Same fp32 expression as the compiled reference, rounded once at the store.
    x = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=mask)
    coef = tl.load(base_ptr + cols, mask=mask).to(tl.float32) + tl.load(
        delta_row, mask=mask
    ).to(tl.float32)
    out = coef * x.to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        coef = tl.load(base_ptr + tap * base_tap_stride + cols, mask=mask).to(
            tl.float32
        ) + tl.load(delta_row + tap * delta_tap_stride, mask=mask).to(tl.float32)
        shifted = tl.load(
            hidden_ptr + (row - tap) * hidden_row_stride + cols,
            mask=mask & (position >= tap),
            other=0.0,
        )
        out = out + coef * shifted.to(tl.float32)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


def dflash_grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Grouped dynamic depthwise conv of DFlashGroupedConv: hidden_states
    [tokens, hidden], delta [tokens, taps, hidden // group_size], base [taps,
    hidden]. Bit-exact with the torch.compile reference in models/dflash.py."""
    num_tokens, hidden_size = hidden_states.shape
    assert hidden_states.stride(1) == 1 and delta.stride(2) == 1
    assert base.stride(1) == 1 and delta.shape[1] == taps
    out = torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out
    BLOCK = 1024
    grid = (num_tokens, triton.cdiv(hidden_size, BLOCK))
    _dflash_grouped_conv_kernel[grid](
        hidden_states,
        delta,
        base,
        out,
        hidden_size,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        out.stride(0),
        block_size,
        TAPS=taps,
        GROUP_SIZE=group_size,
        BLOCK=BLOCK,
        # GB300 sweep over 6..2304 tokens: 4 warps below a few hundred
        # tokens, 2 warps above (5-10% faster from 384 tokens).
        num_warps=4 if num_tokens < 256 else 2,
    )
    return out
