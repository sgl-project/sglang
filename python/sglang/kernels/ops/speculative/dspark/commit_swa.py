"""Translate committed cache locations to the draft SWA pool."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BS"])
def _committed_swa_locations(
    LOC,
    MAP,
    LENS,
    OUT,
    BS,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // WIDTH
    in_bounds = row < BS
    # Loading by row bounds lets the two reads issue independently.
    length = tl.load(LENS + row, in_bounds, other=0)
    loc = tl.load(LOC + i, in_bounds, other=0).to(tl.int64)
    committed = i % WIDTH < length
    loc = tl.where(committed, loc, 0)
    # Match PyTorch indexing for committed negative locations.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, in_bounds)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    bs = commit_lens.numel()
    assert cache_loc.numel() == bs * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if not cache_loc.numel():
        return out

    block = 128
    grid = (triton.cdiv(cache_loc.numel(), block),)
    _committed_swa_locations[grid](
        cache_loc,
        full_to_swa_mapping,
        commit_lens,
        out,
        bs,
        width,
        full_to_swa_mapping.numel(),
        block,
    )
    return out
