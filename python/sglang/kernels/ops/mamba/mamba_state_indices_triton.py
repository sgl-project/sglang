"""Fused replay-prep state-indices kernel for the mamba cuda-graph path.

``MambaAttnBackendBase._replay_metadata`` refreshes the captured per-bs
``state_indices_list`` buffer before every cuda-graph replay. The reference
form is a chain of dispatched aten ops whose host cost shows up in the bs=1
MTP inter-phase seam:

    req_pool_indices[valid_bs:] = 0             # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]   # get_mamba_indices gather
    mamba_indices = translate(mamba_indices)    # identity for the static pool
    mamba_indices[valid_bs:] = -1               # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

This module fuses that chain into a single launch.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["valid_bs", "total_bs"])
def _fused_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    v2p_ptr,  # (num_slots + 1,) int64 — mamba virtual->physical, or unused
    valid_bs,
    total_bs,
    BS_UPPER: tl.constexpr,
    HAS_V2P: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    if HAS_V2P:
        # Must gather before the padding sentinel, as the reference chain does.
        idx = tl.load(v2p_ptr + idx, mask=valid, other=0)
    out_val = tl.where(valid, idx.to(tl.int32), -1)
    tl.store(out_ptr + offs, out_val, mask=in_range)
    # Preserve the reference chain's side effect: padded rows of the static
    # req_pool_indices buffer are zeroed so captured kernels that gather
    # with them stay in-bounds.
    zeros = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros, mask=in_range & (~valid))


def fused_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    v2p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill the captured replay state-indices buffer in one launch.

    Mapping gather + padding sentinel + store into ``out_state_indices``, plus
    the reference chain's side effect of zeroing the padded rows of
    ``req_pool_indices``. Rows ``[valid_bs, total_bs)`` are padding: they get
    the ``-1`` sentinel (mamba kernels skip ``state_idx < 0``) and their
    ``req_pool_indices`` entries are zeroed.

    ``v2p`` is the mamba virtual->physical slot table, for a pool whose slot
    ids are virtual (the unified memory pool). Pass None when the mapping
    already yields physical slots (the static hybrid pool). The unified
    allocator runs the mamba sub-pool at page_size 1, so its translate is a
    plain table gather and folds into this launch.

    Returns the filled ``out_state_indices[:total_bs]`` view.
    """
    _fused_replay_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        v2p,
        valid_bs,
        total_bs,
        # Floored so one compiled variant serves every replay batch size.
        BS_UPPER=max(triton.next_power_of_2(total_bs), 64),
        HAS_V2P=v2p is not None,
    )
    return out_state_indices[:total_bs]


@triton.jit(do_not_specialize=["bs", "n_slots"])
def _unified_decode_state_indices_kernel(
    req_ptr,
    mapping_ptr,
    v2p_ptr,
    track_ptr,
    state_out,
    track_out,
    starts_out,
    bs,
    n_slots,
    BLOCK: tl.constexpr,
):
    rows = tl.arange(0, BLOCK)
    mask = rows < bs
    # The unified request table reserves row zero. The graph registry
    # clears the padded suffix before replay, so no host length is needed.
    req = tl.load(req_ptr + rows, mask=mask, other=0)
    live = req != 0
    slot = tl.load(mapping_ptr + req, mask=live, other=0)
    state = tl.load(v2p_ptr + slot, mask=live, other=-1)
    tl.store(state_out + rows, state, mask=mask)
    if track_ptr is not None:
        dst = tl.load(track_ptr + rows, mask=live, other=0)
        # Preserve the state table's -1 for freed slots. The tracking
        # scatter skips negative destinations under overlap. Only padding
        # gets a zero destination regardless of the table.
        valid = live & (dst >= 0) & (dst < n_slots)
        physical = tl.load(v2p_ptr + dst, mask=valid, other=-1)
        tl.store(track_out + rows, tl.where(live, physical, 0), mask=mask)
    count = tl.sum(live.to(tl.int32), axis=0)
    tl.store(starts_out + rows, tl.minimum(rows, count), mask=mask)
    tl.store(starts_out + bs, count)


def unified_decode_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    v2p: torch.Tensor,
    track_indices: Optional[torch.Tensor],
    out_state_indices: torch.Tensor,
    out_track_indices: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
) -> None:
    """Refresh the unified decode graph's working slots, checkpoints and offsets.

    Inputs are graph slots with a zero-padded request suffix. Both mappings
    are read at replay time, after any compaction or request row reuse.
    """
    bs = out_state_indices.numel()
    assert req_pool_indices.numel() >= bs and query_start_loc.numel() == bs + 1
    if track_indices is not None:
        assert track_indices.numel() >= bs and out_track_indices.numel() >= bs
    _unified_decode_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        v2p,
        track_indices,
        out_state_indices,
        out_track_indices,
        query_start_loc,
        bs,
        v2p.numel(),
        BLOCK=max(64, triton.next_power_of_2(bs)),
    )
