"""Sparse index rows for DeepSeek-V4 visible-window prefill on Ascend NPU."""

import torch

from sglang.srt.layers.attention.dsv4.visible_window import (
    compute_visible_window_overrides,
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

    Rows past the live extend tokens carry -1 indices and length 0.
    """
    starts = torch.tensor(win_starts, dtype=torch.int32, device=device)
    lengths = torch.tensor(win_lens, dtype=torch.int32, device=device)
    if lengths.numel() and int(lengths.max().item()) > width:
        raise ValueError(
            f"DeepSeek-V4 visible window {int(lengths.max().item())} "
            f"exceeds sparse width {width}"
        )
    cols = torch.arange(width, dtype=torch.int32, device=device)
    positions = torch.where(
        cols.unsqueeze(0) < lengths.unsqueeze(1),
        starts.unsqueeze(1) + cols.unsqueeze(0),
        -1,
    )
    pad_rows = num_tokens - starts.shape[0]
    if pad_rows > 0:
        positions = torch.cat(
            [
                positions,
                torch.full((pad_rows, width), -1, dtype=torch.int32, device=device),
            ],
            dim=0,
        )
        lengths = torch.cat([lengths, lengths.new_zeros(pad_rows)], dim=0)
    return positions.unsqueeze(1).contiguous(), lengths.unsqueeze(1).contiguous()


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
    if not mm_inputs or len(mm_inputs) != len(extend_prefix_lens):
        return None
    prefix_lens = [int(x) for x in extend_prefix_lens]
    extend_lens = [int(x) for x in extend_seq_lens]
    if len(prefix_lens) != len(extend_lens):
        return None
    real_tokens = min(sum(extend_lens), num_tokens)
    overrides = compute_visible_window_overrides(
        mm_inputs=mm_inputs,
        extend_prefix_lens=prefix_lens,
        extend_seq_lens=extend_lens,
        swa_window=swa_window,
        padded_num_tokens=real_tokens,
    )
    if overrides is None:
        return None
    win_starts, win_lens = overrides
    return build_visible_window_sparse_rows(
        win_starts[:real_tokens],
        win_lens[:real_tokens],
        width=sparse_width,
        num_tokens=num_tokens,
        device=device,
    )
