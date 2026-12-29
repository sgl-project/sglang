"""One-launch GLM LoopLM current-bank window (dsa_loop._current_bank_window).

For decode / target-verify batches whose window slots need no id translation,
builds ``(slots, valid_rows, lengths)`` exactly as the eager chain of
valid_query_rows / request_rows (repeat_interleave) / padding /
build_window_slots / lengths does in about twenty small launches.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _loop_window_slots_kernel(
    out_cache_loc_ptr,
    positions_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    slots_ptr,
    valid_ptr,
    lengths_ptr,
    num_tokens,
    tokens_per_req,
    req_to_token_stride,
    max_position,
    window,
    LEADING_IN_RANGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    in_batch = r < num_tokens
    loc = tl.load(out_cache_loc_ptr + r, mask=in_batch, other=0)
    valid = loc != 0
    pos = tl.load(positions_ptr + r, mask=in_batch, other=0).to(tl.int64)
    row = tl.load(
        req_pool_indices_ptr + r // tokens_per_req, mask=in_batch, other=0
    ).to(tl.int64)
    row = tl.where(valid, row, 0)

    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    jm = j < window
    if LEADING_IN_RANGE:
        off = -j
    else:
        off = j - (window - 1)
    logical = pos + off.to(tl.int64)
    in_range = (logical >= 0) & (logical <= max_position)
    col = tl.minimum(tl.maximum(logical, 0), max_position)
    slot = tl.load(req_to_token_ptr + row * req_to_token_stride + col, mask=jm, other=0)
    slot = tl.where(in_range, slot, -1)
    slot = tl.where(valid, slot, 0)
    tl.store(slots_ptr + r.to(tl.int64) * window + j, slot, mask=jm)
    if tl.program_id(1) == 0:
        tl.store(valid_ptr + r, valid)
        length = tl.where(valid, tl.minimum(pos + 1, window), 1)
        tl.store(lengths_ptr + r, length.to(tl.int32))


def loop_window_slots(
    *,
    out_cache_loc: torch.Tensor,
    positions: torch.Tensor,
    req_pool_indices: torch.Tensor,
    tokens_per_req: int,
    req_to_token: torch.Tensor,
    num_rows: int,
    window: int,
    leading_in_range: bool,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = req_to_token.device
    slots = torch.empty((num_rows, window), dtype=dtype, device=device)
    valid = torch.empty((num_rows,), dtype=torch.bool, device=device)
    lengths = torch.empty((num_rows,), dtype=torch.int32, device=device)
    if num_rows == 0:
        return slots, valid, lengths
    num_tokens = min(out_cache_loc.numel(), positions.numel(), num_rows)
    block = min(1024, triton.next_power_of_2(window))
    _loop_window_slots_kernel[(num_rows, triton.cdiv(window, block))](
        out_cache_loc,
        positions,
        req_pool_indices,
        req_to_token,
        slots,
        valid,
        lengths,
        num_tokens,
        max(tokens_per_req, 1),
        req_to_token.stride(0),
        req_to_token.shape[1] - 1,
        window,
        LEADING_IN_RANGE=leading_in_range,
        BLOCK=block,
    )
    return slots, valid, lengths
