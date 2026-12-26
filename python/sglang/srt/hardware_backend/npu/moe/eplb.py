"""Static EPLB route mapping and per-pass counting on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_and_count_kernel(
    ids_ptr,
    dispatch_ptr,
    counts_ptr,
    out_ptr,
    valid_ptr,
    num_ids,
    num_logical: tl.constexpr,
    num_physical: tl.constexpr,
    TOP_K: tl.constexpr,
    TABLE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each program owns a disjoint range of physical counters. Load the
    # dispatch table once, then gather from it locally for each block of IDs.
    pid = tl.program_id(0)
    experts = pid * TILE + tl.arange(0, TILE)
    logical = tl.arange(0, TABLE)
    table = tl.load(dispatch_ptr + logical, logical < num_logical, other=0).to(tl.int32)
    valid_ids = num_ids
    if valid_ptr is not None:
        valid_ids = tl.load(valid_ptr).to(tl.int32) * TOP_K
    counts = tl.zeros((TILE,), tl.int32)
    for block in range(tl.cdiv(num_ids, BLOCK)):
        offsets = block * BLOCK + tl.arange(0, BLOCK)
        ids = tl.load(ids_ptr + offsets, offsets < num_ids, other=-1).to(tl.int32)
        valid = (ids >= 0) & (ids < num_logical)
        physical = tl.gather(table, tl.where(valid, ids, 0), axis=0)
        # Only one program publishes the IDs. Padding affects counts only.
        if pid == 0:
            tl.store(
                out_ptr + offsets, tl.where(valid, physical, ids), offsets < num_ids
            )
        routed = tl.where(valid & (offsets < valid_ids), physical, -1)
        counts += tl.sum((experts[:, None] == routed[None, :]).to(tl.int32), 1)
    mask = experts < num_physical
    current = tl.load(counts_ptr + experts, mask, other=0)
    tl.store(counts_ptr + experts, current + counts, mask)


def map_and_record(
    ids: torch.Tensor,
    dispatch: torch.Tensor,
    counts: torch.Tensor,
    num_token_non_padded: torch.Tensor | None,
) -> torch.Tensor:
    ids = ids.contiguous()
    output = torch.empty_like(ids)
    tile = 16
    _map_and_count_kernel[(triton.cdiv(counts.numel(), tile),)](
        ids,
        dispatch,
        counts,
        output,
        num_token_non_padded,
        ids.numel(),
        dispatch.numel(),
        counts.numel(),
        TOP_K=ids.shape[-1],
        TABLE=triton.next_power_of_2(dispatch.numel()),
        BLOCK=min(512, triton.next_power_of_2(ids.numel())),
        TILE=tile,
    )
    return output
