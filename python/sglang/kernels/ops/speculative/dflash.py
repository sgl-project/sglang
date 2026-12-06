from typing import Tuple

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
    tokens_stride,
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
        tl.store(
            tokens_ptr + row * tokens_stride + slot,
            tl.load(candidate_ptr + base + index),
        )
        previous = index


@triton.jit
def _stage_selector_params_kernel(
    temperatures_ptr,
    top_ks_ptr,
    slots_ptr,
    force_greedy_ptr,
    temperatures_out,
    greedy_out,
    n,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    live = i < n
    force = tl.load(force_greedy_ptr) != 0
    slot = tl.load(slots_ptr + i, mask=live, other=0).to(tl.int64)
    t = tl.load(temperatures_ptr + slot, mask=live, other=1.0).to(tl.float32)
    tl.store(
        temperatures_out + i,
        tl.where(force, 1.0, tl.maximum(t, 1e-5)),
        mask=live,
    )
    k = tl.load(top_ks_ptr + slot, mask=live, other=1)
    tl.store(greedy_out + i, tl.where(force, True, k <= 1), mask=live)


def stage_selector_params(table, slots, *, force_greedy, temperatures_out, greedy_out):
    """One-launch ``resolve_greedy_rows_by_slot``: gathers each slot's temperature
    and top_k from ``table``, clamps temperature to 1e-5, marks ``top_k <= 1``
    greedy, and overrides every row to greedy at temperature 1 when
    ``force_greedy`` is set."""
    n = temperatures_out.shape[0]
    if n == 0:
        return
    temperatures = table.values[table.TEMPERATURE].view(torch.float32)
    top_ks = table.values[table.TOP_K]
    assert (
        temperatures.is_contiguous()
        and top_ks.is_contiguous()
        and slots.is_contiguous()
        and temperatures_out.is_contiguous()
        and greedy_out.is_contiguous()
        and greedy_out.dtype == torch.bool
    )
    _stage_selector_params_kernel[(1,)](
        temperatures,
        top_ks,
        slots,
        force_greedy,
        temperatures_out,
        greedy_out,
        n,
        triton.next_power_of_2(n),
        num_warps=1,
    )


@triton.jit
def _selector_lattice_kernel(
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    predecessor_ptr,
    successor_ptr,
    scores_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
    rank: tl.constexpr,
    round_bf16: tl.constexpr,
):
    """One (request, slot) of the selector lattice: scores[p, c] = unary[c] +
    <A[pred[p]] * h, B[cand[c]]>, pred = the previous slot's candidates (the anchor
    at slot 0), rounded where the selector's elementwise product and batched matmul
    round (``round_bf16``)."""
    row = tl.program_id(0)
    slot = tl.program_id(1)
    k = tl.arange(0, top_k)
    r = tl.arange(0, rank)
    base = (row * slots + slot) * top_k
    if slot == 0:
        predecessors = tl.load(anchor_ptr + row + k * 0)
    else:
        predecessors = tl.load(candidate_ptr + base - top_k + k)
    h = tl.load(hidden_ptr + (row * slots + slot) * rank + r).to(tl.float32)
    a = (
        tl.load(predecessor_ptr + predecessors[:, None] * rank + r[None, :]).to(
            tl.float32
        )
        * h[None, :]
    )
    keys = tl.load(
        successor_ptr + tl.load(candidate_ptr + base + k)[None, :] * rank + r[:, None]
    )
    if round_bf16:
        edge = (
            tl.dot(a.to(tl.bfloat16), keys.to(tl.bfloat16))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        edge = tl.dot(a, keys.to(tl.float32), input_precision="ieee")
    scores = tl.load(unary_ptr + base + k).to(tl.float32)[None, :] + edge
    tl.store(scores_ptr + (base + k[:, None]) * top_k + k[None, :], scores)


def selector_score_walk_triton(
    *,
    candidate_ids,
    unary_logits,
    hidden,
    anchor_token_ids,
    predecessor_table,
    successor_table,
    uniforms,
    temperatures,
    greedy_mask,
    tokens_out,
    q_out,
):
    """The selector lattice (``hidden`` is the projected [batch, slots, rank] state,
    ``unary_logits`` [batch, slots, K]), every (request, slot) block in parallel, then
    ``selector_walk_triton`` on it into ``tokens_out`` / ``q_out``."""
    batch, slots, top_k = candidate_ids.shape
    rank = hidden.shape[-1]
    product = torch.result_type(predecessor_table, hidden)
    assert product == torch.result_type(successor_table, hidden) and product in (
        torch.bfloat16,
        torch.float32,
    )
    scores = torch.empty(
        (batch, slots, top_k, top_k), dtype=torch.float32, device=hidden.device
    )
    _selector_lattice_kernel[(batch, slots)](
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids.contiguous(),
        predecessor_table,
        successor_table,
        scores,
        slots=slots,
        top_k=top_k,
        rank=rank,
        round_bf16=product == torch.bfloat16,
        num_warps=4,
    )
    selector_walk_triton(
        candidate_ids=candidate_ids,
        scores=scores,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
        tokens_out=tokens_out,
        q_out=q_out,
    )


def selector_walk_triton(
    *,
    candidate_ids,
    scores,
    uniforms,
    temperatures,
    greedy_mask,
    tokens_out=None,
    q_out=None,
):
    """The walk's tokens [batch, slots] int64 and q rows [batch, slots, top_k] fp32,
    into ``tokens_out`` (rows of any stride) / ``q_out`` (contiguous) when given."""
    batch, slots, top_k = candidate_ids.shape
    tokens = (
        torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
        if tokens_out is None
        else tokens_out
    )
    q_rows = (
        torch.empty((batch, slots, top_k), dtype=torch.float32, device=scores.device)
        if q_out is None
        else q_out
    )
    assert tokens.stride(1) == 1 and q_rows.is_contiguous()
    _selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens,
        q_rows,
        tokens.stride(0),
        slots=slots,
        top_k=top_k,
        num_warps=1,
    )
    return tokens, q_rows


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
