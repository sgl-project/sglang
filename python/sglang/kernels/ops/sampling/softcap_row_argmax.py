"""Greedy token selection over (optionally softcapped) logits of a vocab shard."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.speculative.row_argmax import _argmax_pair
from sglang.srt.utils.device import is_hip


@triton.jit
def _softcap_row_argmax_kernel(
    logits_ptr,
    out_ptr,
    row_stride,
    valid_width,
    col_offset,
    softcapping_value,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, valid_width, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < valid_width
        x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
        x = x.to(tl.float32)
        if HAS_SOFTCAP:
            x = x / softcapping_value
            x = libdevice.tanh(x)
            x = x * softcapping_value
        x = tl.where(mask, x, -float("inf"))
        block_val, block_idx = tl.max(
            x, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        take = block_val > best_val
        best_idx = tl.where(take, start + block_idx, best_idx)
        best_val = tl.where(take, block_val, best_val)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, (best_idx + col_offset).to(tl.float32))


@triton.jit
def _softcap_row_argmax_partial_kernel(
    logits_ptr,
    part_val_ptr,
    part_idx_ptr,
    row_stride,
    valid_width,
    softcapping_value,
    HAS_SOFTCAP: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TORCH_COMPATIBLE: tl.constexpr = False,
):
    # One vocab chunk of one row: (softcapped max, lowest column attaining it).
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    cols = split * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    if HAS_SOFTCAP:
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    if TORCH_COMPATIBLE:
        x = tl.where(mask, x, -float("inf"))
        indices = tl.where(mask, cols, 0x7FFFFFFF)
        top, idx = tl.reduce((x, indices), 0, _argmax_pair)
    else:
        # A NaN loses to every number, so the index stays in the vocabulary.
        x = tl.where(mask & (x == x), x, -float("inf"))
        top = tl.max(x, axis=0)
        idx = tl.min(tl.where(x == top, cols, 0x7FFFFFFF), axis=0)
    tl.store(part_val_ptr + row * NSPLIT + split, top)
    tl.store(part_idx_ptr + row * NSPLIT + split, idx)


@triton.jit
def _softcap_row_argmax_final_kernel(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    col_offset,
    num_chunks,
    NSPLIT: tl.constexpr,
    TORCH_COMPATIBLE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, NSPLIT)
    mask = s < num_chunks
    val = tl.load(part_val_ptr + row * NSPLIT + s, mask=mask, other=-float("inf"))
    idx = tl.load(part_idx_ptr + row * NSPLIT + s, mask=mask, other=0x7FFFFFFF)
    if TORCH_COMPATIBLE:
        top, best = tl.reduce((val, idx), 0, _argmax_pair)
    else:
        top = tl.max(val, axis=0)
        best = tl.min(tl.where(val == top, idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row * 2, top)
    if TORCH_COMPATIBLE:
        # An empty shard must lose even when every real logit is -inf. Keep its
        # sentinel exactly representable in fp32 and within the merge's int32 range.
        global_best = tl.where(best == 0x7FFFFFFF, 0xFFFFFF, best + col_offset)
    else:
        global_best = best + col_offset
    tl.store(out_ptr + row * 2 + 1, global_best.to(tl.float32))


@triton.jit
def _merge_row_argmax_shards_kernel(
    gathered_ptr,
    out_ptr,
    num_rows,
    world,
    WORLD_P2: tl.constexpr,
    TORCH_COMPATIBLE: tl.constexpr = False,
):
    # Rank-major [world, rows, 2]; ranks own increasing vocab ranges, so the
    # lowest index among the tied maxima is the lowest rank's.
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD_P2)
    mask = r < world
    base = gathered_ptr + (r.to(tl.int64) * num_rows + row) * 2
    val = tl.load(base, mask=mask, other=-float("inf"))
    idx = tl.load(base + 1, mask=mask, other=float("inf"))
    if TORCH_COMPATIBLE:
        indices = tl.where(mask, idx.to(tl.int32), 0x7FFFFFFF)
        _, best = tl.reduce((val, indices), 0, _argmax_pair)
    else:
        top = tl.max(val, axis=0)
        best = tl.min(tl.where(val == top, idx, float("inf")), axis=0)
    tl.store(out_ptr + row, best.to(tl.int64))


def merge_row_argmax_shards(gathered, *, torch_compatible=False):
    """Global argmax ``[rows]`` int64 from the rank-major ``[world, rows, 2]``
    all-gather of softcap_row_argmax. Equal maxima resolve to the lowest rank,
    hence the lowest vocab index. `torch_compatible` also preserves NaN priority."""
    world, num_rows, _ = gathered.shape
    if num_rows == 0:
        return torch.empty(0, dtype=torch.int64, device=gathered.device)
    if not gathered.is_cuda:
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        return gathered[..., 1].gather(0, best_rank).squeeze(0).long()
    assert gathered.is_contiguous()
    out = torch.empty(num_rows, dtype=torch.int64, device=gathered.device)
    _merge_row_argmax_shards_kernel[(num_rows,)](
        gathered,
        out,
        num_rows,
        world,
        WORLD_P2=triton.next_power_of_2(world),
        TORCH_COMPATIBLE=torch_compatible,
        num_warps=1,
    )
    return out


def softcap_row_argmax(
    logits,
    final_logit_softcapping,
    valid_width,
    col_offset,
    *,
    split_rows=False,
    torch_compatible=False,
):
    """Per row of a vocab shard: ``(max, first argmax + col_offset)`` of the
    (optionally softcapped) logits over the first ``valid_width`` columns, as fp32 ``[rows, 2]``.
    ``split_rows`` spreads each row over CTAs, for callers with few rows.

    `torch_compatible` widens inputs before softcap and preserves NaN priority,
    signed-zero ties, and padding masks with the shared torch argmax comparator.
    """
    assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    assert logits.ndim == 2 and 0 <= valid_width <= logits.shape[1]
    assert logits.stride(1) == 1
    assert 0 <= col_offset and col_offset + logits.shape[1] < 2**24
    num_rows = logits.shape[0]
    if num_rows == 0:
        return torch.empty(0, 2, dtype=torch.float32, device=logits.device)
    # ROCm, softcapped fp32 logits: a verify has only bs x block rows.
    split_rows = (
        split_rows
        or torch_compatible
        or (is_hip() and final_logit_softcapping and logits.dtype == torch.float32)
    )
    if not split_rows:
        out = torch.empty(num_rows, 2, dtype=torch.float32, device=logits.device)
        _softcap_row_argmax_kernel[(num_rows,)](
            logits,
            out,
            logits.stride(0),
            valid_width,
            col_offset,
            final_logit_softcapping or 1.0,
            HAS_SOFTCAP=bool(final_logit_softcapping),
            BLOCK_SIZE=4096,
            num_warps=8,
        )
        return out
    # Few rows: spreading each over chunks fills the GPU.
    block = 4096
    # Launch only the chunks that hold columns; the final kernel masks the rest.
    num_chunks = max(1, triton.cdiv(valid_width, block))
    nsplit = triton.next_power_of_2(num_chunks)
    part_val = torch.empty(num_rows, nsplit, dtype=torch.float32, device=logits.device)
    part_idx = torch.empty(num_rows, nsplit, dtype=torch.int32, device=logits.device)
    _softcap_row_argmax_partial_kernel[(num_rows, num_chunks)](
        logits,
        part_val,
        part_idx,
        logits.stride(0),
        valid_width,
        final_logit_softcapping or 1.0,
        HAS_SOFTCAP=bool(final_logit_softcapping),
        NSPLIT=nsplit,
        BLOCK_SIZE=block,
        TORCH_COMPATIBLE=torch_compatible,
        num_warps=4 if torch_compatible else 8,
    )
    out = torch.empty(num_rows, 2, dtype=torch.float32, device=logits.device)
    _softcap_row_argmax_final_kernel[(num_rows,)](
        part_val,
        part_idx,
        out,
        col_offset,
        num_chunks,
        NSPLIT=nsplit,
        TORCH_COMPATIBLE=torch_compatible,
        num_warps=1,
    )
    return out
