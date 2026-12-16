"""Stage the scalar and slot inputs for a single-successor NPU draft graph."""

import triton
import triton.language as tl


@triton.jit
def _stage_draft_replay_inputs(
    seq,
    slots,
    pos,
    req,
    prob,
    token,
    dst_seq,
    dst_slots,
    dst_pos,
    dst_req,
    dst_prob,
    dst_token,
    count,
    count_lp,
    ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    COUNTS: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    row = i < ROWS
    tl.store(dst_seq + i, tl.load(seq + i * STRIDES[0], row, other=0), row)
    slot_mask = i < SLOTS
    slot_ids = tl.load(slots + i * STRIDES[1], slot_mask, other=0)
    tl.store(dst_slots + i, slot_ids, slot_mask)
    tl.store(dst_pos + i, tl.load(pos + i * STRIDES[2], row, other=0), row)
    tl.store(dst_req + i, tl.load(req + i * STRIDES[3], row, other=0), row)
    tl.store(dst_prob + i, tl.load(prob + i * STRIDES[4], row, other=0), row)
    tl.store(dst_token + i, tl.load(token + i * STRIDES[5], row, other=0), row)
    if COUNTS:
        tl.store(count + i, ROWS, i < COUNTS)
        tl.store(count_lp + i, ROWS, i < COUNTS)


def stage_draft_replay_inputs(batch, buffers):
    """Refresh every dynamic field, including row strides and integer casts.

    The destinations are contiguous capture buffers. A Top-1 source has one
    element per request except for the flattened window of draft write slots.
    """
    spec = batch.spec_info
    sources = (
        batch.seq_lens,
        batch.out_cache_loc,
        batch.positions,
        batch.req_pool_indices,
        spec.topk_p,
        spec.topk_index,
    )
    rows = batch.batch_size
    slots = batch.out_cache_loc.numel()
    counts = buffers.global_num_tokens_gpu
    ncounts = counts.numel() if counts is not None else 0
    # With no gathered buffer, the constant branch eliminates both count stores.
    _stage_draft_replay_inputs[(1,)](
        *sources,
        buffers.seq_lens,
        buffers.out_cache_loc,
        buffers.positions,
        buffers.req_pool_indices,
        buffers.topk_p,
        buffers.topk_index,
        counts if ncounts else buffers.req_pool_indices,
        buffers.global_num_tokens_for_logprob_gpu if ncounts else buffers.req_pool_indices,
        ROWS=rows,
        SLOTS=slots,
        COUNTS=ncounts,
        STRIDES=tuple(t.stride(0) for t in sources),
        BLOCK=triton.next_power_of_2(max(32, rows, slots, ncounts)),
    )
