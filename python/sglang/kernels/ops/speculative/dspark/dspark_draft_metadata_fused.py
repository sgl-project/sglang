"""The DSpark draft graph's SWA-only attention metadata in one launch.

``DeepseekV4AttnBackend._init_dspark_draft_swa_metadata_in_graph`` builds the draft
attention's SWA write locations and the block-causal SWA page indices / lengths from the
step's inputs. Unfused that is a chain of small kernels in front of the first draft
attention (the SWA translation of ``out_cache_loc`` and its int32 cast, the block-causal
seq lens, the repeated request slots, the window gather and the page indices; or the
ring's torch ops). This kernel writes the same tensors bit for bit, one program per
request ``i`` with ``prefix = seq_lens[i]``:

* ``context_len = min(prefix, swa_window)``, and with ``valid_from`` (the draft SWA rows
  below a request slot's ``valid_from`` are not the request's) at most
  ``max(prefix - valid_from[slot], 0)``;
* the block's SWA write locations: ``full_to_swa[out_cache_loc[q]]`` for paged SWA, the
  ring rows of positions ``prefix + b`` for a per-request ring (``swa_ring_rows``);
* each of the block's rows: ``[the SWA locations of positions prefix - context_len ..
  prefix - 1, the block's own SWA locations, -1, ...]`` (``target_width`` columns), and
  ``topk_length = context_len + block_size``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_draft_swa_metadata_kernel(
    SEQ_LENS,
    REQ_POOL,
    OUT_LOC,
    REQ_TO_TOKEN,
    R2T_STRIDE,
    FULL_TO_SWA,
    VALID_FROM,
    SWA_OUT_LOC,
    PAGE_INDICES,
    TOPK_LENS,
    block_size,
    target_width,
    ring_size,
    WINDOW: tl.constexpr,
    B_BLOCK: tl.constexpr,
    TW_BLOCK: tl.constexpr,
    HAS_VALID_FROM: tl.constexpr,
    RING: tl.constexpr,
):
    i = tl.program_id(0)
    prefix = tl.load(SEQ_LENS + i).to(tl.int64)
    rp = tl.load(REQ_POOL + i).to(tl.int64)
    cl = tl.minimum(prefix, WINDOW)
    if HAS_VALID_FROM:
        valid_from = tl.load(VALID_FROM + rp).to(tl.int64)
        cl = tl.minimum(cl, tl.maximum(prefix - valid_from, 0))

    # the block's SWA write locations and lengths
    b = tl.arange(0, B_BLOCK)
    bmask = b < block_size
    q = i * block_size + b
    if RING:
        blk = (rp * ring_size + (prefix + b) % ring_size).to(tl.int32)
    else:
        blk_full = tl.load(OUT_LOC + q, mask=bmask, other=0).to(tl.int64)
        blk = tl.load(FULL_TO_SWA + blk_full, mask=bmask, other=-1).to(tl.int32)
    tl.store(SWA_OUT_LOC + q, blk, mask=bmask)
    tl.store(TOPK_LENS + q, (cl + block_size).to(tl.int32), mask=bmask)

    # the request's page-index row: window, then the block, then -1
    k = tl.arange(0, TW_BLOCK)
    kmask = k < target_width
    in_window = k < cl
    pos = prefix - cl + k
    in_block = (k >= cl) & (k < cl + block_size)
    bcol = tl.maximum(k - cl, 0)
    if RING:
        win = (rp * ring_size + tl.where(in_window, pos, 0) % ring_size).to(tl.int32)
        kb = (rp * ring_size + (prefix + bcol) % ring_size).to(tl.int32)
    else:
        wmask = kmask & in_window
        win_full = tl.load(
            REQ_TO_TOKEN + rp * R2T_STRIDE + tl.where(in_window, pos, 0),
            mask=wmask,
            other=0,
        ).to(tl.int64)
        win = tl.load(FULL_TO_SWA + win_full, mask=wmask, other=-1).to(tl.int32)
        kbmask = kmask & in_block
        kb_full = tl.load(OUT_LOC + i * block_size + bcol, mask=kbmask, other=0).to(
            tl.int64
        )
        kb = tl.load(FULL_TO_SWA + kb_full, mask=kbmask, other=-1).to(tl.int32)
    row = tl.where(in_window, win, tl.where(in_block, kb, -1))
    for r in range(0, block_size):
        tl.store(
            PAGE_INDICES + (i * block_size + r).to(tl.int64) * target_width + k,
            row,
            mask=kmask,
        )


def fused_dspark_draft_swa_metadata(
    *,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa_mapping: Optional[torch.Tensor],
    valid_from: Optional[torch.Tensor],
    ring_size: Optional[int],
    block_size: int,
    swa_window: int,
    target_width: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(swa_out_cache_loc, swa_page_indices, swa_topk_lengths) of a uniform DSpark draft
    block of ``block_size`` rows per request: paged SWA through ``full_to_swa_mapping``,
    or the per-request ring of ``ring_size`` rows."""
    bs = seq_lens.shape[0]
    n_q = bs * block_size
    if out_cache_loc.shape[0] < n_q:
        raise ValueError(
            f"out_cache_loc has {out_cache_loc.shape[0]} rows, the block needs {n_q}"
        )
    if req_to_token.stride(1) != 1:
        raise ValueError("req_to_token rows must be contiguous")
    ring = ring_size is not None
    if not ring and full_to_swa_mapping is None:
        raise ValueError("paged SWA needs full_to_swa_mapping")
    device = seq_lens.device
    swa_out_loc = torch.empty(n_q, dtype=torch.int32, device=device)
    page_indices = torch.empty((n_q, target_width), dtype=torch.int32, device=device)
    topk_lens = torch.empty(n_q, dtype=torch.int32, device=device)
    if bs:
        _fused_draft_swa_metadata_kernel[(bs,)](
            seq_lens,
            req_pool_indices,
            out_cache_loc,
            req_to_token,
            req_to_token.stride(0),
            full_to_swa_mapping if full_to_swa_mapping is not None else seq_lens,
            valid_from if valid_from is not None else seq_lens,
            swa_out_loc,
            page_indices,
            topk_lens,
            block_size,
            target_width,
            ring_size if ring else 1,
            WINDOW=swa_window,
            B_BLOCK=triton.next_power_of_2(block_size),
            TW_BLOCK=triton.next_power_of_2(target_width),
            HAS_VALID_FROM=valid_from is not None,
            RING=ring,
            num_warps=4,
        )
    return swa_out_loc, page_indices, topk_lens
