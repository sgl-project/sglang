"""Sparse index rows for DeepSeek-V4 visible-window prefill on Ascend NPU."""

import torch

from sglang.srt.layers.attention.dsv4.visible_window import (
    compute_visible_window_overrides,
    validate_visible_window_inputs,
)


def build_visible_window_sparse_rows(
    win_starts,
    win_lens,
    *,
    width: int,
    num_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad per-token visible windows into ``[T, 1, width]`` logical positions.

    Rows past the live extend tokens carry -1 indices and length 0. Lengths are
    validated on host before allocation so the builder has no device syncs.
    """
    starts_list = [int(x) for x in win_starts]
    lengths_list = [int(x) for x in win_lens]
    rows = len(starts_list)
    if rows != len(lengths_list):
        raise ValueError(
            f"DeepSeek-V4 visible window start/length count mismatch: "
            f"{rows} != {len(lengths_list)}"
        )
    if rows > num_tokens:
        raise ValueError(
            f"DeepSeek-V4 visible window rows {rows} exceed num_tokens {num_tokens}"
        )
    if width <= 0:
        raise ValueError(f"DeepSeek-V4 visible window width must be positive: {width}")
    for row, (start, length) in enumerate(zip(starts_list, lengths_list)):
        if start < 0 or length < 0:
            raise ValueError(
                f"DeepSeek-V4 visible window row {row} is negative: "
                f"start={start}, length={length}"
            )
        if length > width:
            raise ValueError(
                f"DeepSeek-V4 visible window {length} exceeds sparse width {width}"
            )

    positions = torch.full(
        (num_tokens, width), -1, dtype=torch.int32, device=device
    )
    out_lengths = torch.zeros((num_tokens, 1), dtype=torch.int32, device=device)
    if rows:
        starts = torch.tensor(starts_list, dtype=torch.int32, device=device)
        lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
        cols = torch.arange(width, dtype=torch.int32, device=device)
        positions[:rows] = starts.unsqueeze(1) + cols.unsqueeze(0)
        positions[:rows].masked_fill_(
            cols.unsqueeze(0) >= lengths.unsqueeze(1), -1
        )
        out_lengths[:rows, 0] = lengths
    return positions.unsqueeze(1).contiguous(), out_lengths.contiguous()


def build_visible_window_sparse_metadata(
    *,
    mm_inputs,
    extend_prefix_lens,
    extend_seq_lens,
    swa_window: int,
    sparse_width: int,
    num_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build explicit SWA index rows for an extend batch, or None on text."""
    if not mm_inputs:
        return None
    validate_visible_window_inputs(mm_inputs, extend_prefix_lens, extend_seq_lens)
    prefix_lens = [int(x) for x in extend_prefix_lens]
    extend_lens = [int(x) for x in extend_seq_lens]
    live_tokens = sum(extend_lens)
    if live_tokens > num_tokens:
        raise ValueError(
            f"DeepSeek-V4 visible-window extend tokens {live_tokens} "
            f"exceed num_tokens {num_tokens}"
        )
    overrides = compute_visible_window_overrides(
        mm_inputs=mm_inputs,
        extend_prefix_lens=prefix_lens,
        extend_seq_lens=extend_lens,
        swa_window=swa_window,
        padded_num_tokens=live_tokens,
    )
    if overrides is None:
        return None
    win_starts, win_lens = overrides
    return build_visible_window_sparse_rows(
        win_starts[:live_tokens],
        win_lens[:live_tokens],
        width=sparse_width,
        num_tokens=num_tokens,
        device=device,
    )
