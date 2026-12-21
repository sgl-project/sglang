"""Paged BF16 window views for Ascend V4.1 decoder prefill."""

from copy import copy
from dataclasses import dataclass
from itertools import accumulate

import torch

from sglang.srt.layers.attention.dsv4.late_layer_tail import (
    LateLayerTail,
    late_layer_whole_extend,
)


@dataclass(frozen=True)
class ReplaySwaWrite:
    """BF16 scatter inputs shared by all decoder layers in one extend."""

    slots: torch.Tensor
    valid: torch.Tensor
    zero: torch.Tensor

    @classmethod
    def prepare(cls, loc):
        slots = loc.reshape(-1)
        return cls(
            slots.clamp_min(0),
            (slots > 0).view(-1, 1, 1),
            torch.zeros((), dtype=torch.bfloat16, device=loc.device),
        )


def tail_lengths(batch, window, dspark):
    whole = late_layer_whole_extend(batch, dspark=dspark)
    return [
        int(n) if whole and whole[i] else min(int(n), window)
        for i, n in enumerate(batch.extend_seq_lens_cpu)
    ], whole


def build_tail(batch, full, window, page_size, alignment, dspark):
    """Keep absolute positions and cache writes. Only the local read is rebased."""
    lens, whole = tail_lengths(batch, window, dspark)
    fm = copy(full)
    seq = batch.seq_lens_cpu.tolist()
    ends = list(accumulate(batch.extend_seq_lens_cpu))
    device = batch.positions.device
    n = sum(lens)
    pad = -n % alignment
    start = ends[0] - n if len(lens) == 1 else None
    if start is not None:
        indices = torch.arange(start, ends[0], device=device)
        positions = batch.positions[start : ends[0]]
        writes = batch.out_cache_loc[start : ends[0]]
    else:
        indices = torch.cat(
            [torch.arange(end - count, end) for end, count in zip(ends, lens)]
        ).to(device, non_blocking=True)
        positions = batch.positions[indices]
        writes = batch.out_cache_loc[indices]
    cu_cpu = torch.tensor(list(accumulate(lens, initial=0)), dtype=torch.int32)
    cu = cu_cpu.to(device, non_blocking=True)
    if pad:
        positions = torch.nn.functional.pad(positions, (0, pad))
        writes = torch.nn.functional.pad(writes, (0, pad))
    # Prompt logprobs and full hidden-state readers need the original window
    # even for the first query of the extend.
    starts = [
        max(0, end - window - (lens[i] - 1 if whole and whole[i] else 0))
        for i, end in enumerate(seq)
    ]
    fm.replay_window = replay_window(full.swa_page_table, seq, starts, page_size)
    fm.swa_page_table = fm.replay_window.table
    fm.actual_seq_lengths_q_pa_cpu = cu_cpu
    fm.actual_seq_lengths_q_pa = cu
    fm.actual_seq_lengths_q = cu[1:]
    fm.late_layer_tail = LateLayerTail(
        token_indices=indices,
        positions=positions,
        extend_seq_lens=cu.diff(),
        extend_seq_lens_cpu=lens,
        swa_out_cache_loc=writes,
        contiguous_start=start,
        pad_rows=pad,
        real_rows_count=n if pad else None,
    )
    return fm


@dataclass(frozen=True)
class ReplayWindow:
    lengths: torch.Tensor
    table: torch.Tensor
    slots: torch.Tensor | None
    page_size: int

    def pages(
        self,
        cache: torch.Tensor,
        current_kv: torch.Tensor | None = None,
        query_tokens: int | None = None,
    ) -> torch.Tensor:
        if self.slots is None:
            return cache
        # Per request, real Q rows <= visible KV rows <= packed page capacity.
        # Equality of the totals rules out both historical KV and partial pages.
        # Count real queries here so TP padding cannot hide a missing prefix.
        if (
            current_kv is not None
            and query_tokens == self.slots.numel()
            and current_kv.shape == (query_tokens, cache.shape[-1])
            and current_kv.dtype == cache.dtype
            and current_kv.device == cache.device
            and current_kv.is_contiguous()
        ):
            return current_kv.view(-1, self.page_size, 1, cache.shape[-1])
        # A PA table has no intra-page offset. Pack only the visible SWA suffix
        # for the attention read. The original pages still own the decode state.
        return (
            cache.flatten(0, 1)
            .index_select(0, self.slots)
            .view(-1, self.page_size, *cache.shape[2:])
        )


def replay_window(
    table: torch.Tensor,
    seq_lens: list[int],
    starts: list[int],
    page_size: int,
) -> ReplayWindow:
    """Rebase SWA at the per-request floor, keeping global positions unchanged."""
    device = table.device
    lengths = [n - s for n, s in zip(seq_lens, starts, strict=True)]
    sizes = [(n + page_size - 1) // page_size for n in lengths]
    widths = torch.tensor(lengths, device=device, dtype=torch.int32)
    if not any(starts):
        return ReplayWindow(widths, table.int(), None, page_size)
    if len(starts) == 1 and starts[0] % page_size == 0:
        start = starts[0] // page_size
        return ReplayWindow(
            widths, table[:, start : start + sizes[0]].int(), None, page_size
        )
    col = torch.arange(max(sizes), device=device)
    first = torch.tensor(starts, device=device, dtype=torch.long)
    if all(s % page_size == 0 for s in starts):
        logical = first[:, None] // page_size + col
        logical = logical.masked_fill(col * page_size >= widths[:, None], 0)
        return ReplayWindow(widths, table.gather(1, logical).int(), None, page_size)

    # Pad the last page of each request with its final live slot. Never
    # dereference the page after the end of a non-aligned request.
    offsets = torch.tensor(list(accumulate(sizes, initial=0)), device=device)
    page_ids = offsets[:-1, None] + col
    page_ids = page_ids.masked_fill(page_ids >= offsets[1:, None], 0)
    rows = torch.arange(sum(sizes) * page_size, device=device)
    req = torch.repeat_interleave(
        torch.arange(len(sizes), device=device),
        offsets.diff() * page_size,
        output_size=rows.numel(),
    )
    local = rows - offsets[req] * page_size
    pos = first[req] + torch.minimum(local, widths[req].long() - 1)
    slots = table[req, pos // page_size].long() * page_size + pos % page_size
    return ReplayWindow(widths, page_ids.int(), slots, page_size)
