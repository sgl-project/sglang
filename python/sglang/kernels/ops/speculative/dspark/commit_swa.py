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
    # Load both inputs in parallel. Only committed slots may index the SWA map.
    length = tl.load(LENS + row, in_bounds, other=0)
    loc = tl.load(LOC + i, in_bounds, other=0).to(tl.int64)
    committed = i % WIDTH < length
    loc = tl.where(committed, loc, 0)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, in_bounds)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    assert cache_loc.numel() == commit_lens.numel() * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if cache_loc.numel():
        block = 128
        _committed_swa_locations[(triton.cdiv(cache_loc.numel(), block),)](
            cache_loc,
            full_to_swa_mapping,
            commit_lens,
            out,
            commit_lens.numel(),
            width,
            full_to_swa_mapping.numel(),
            block,
        )
    return out
