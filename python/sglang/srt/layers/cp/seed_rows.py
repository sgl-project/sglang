"""Gather only requested rows from an interleaved context-parallel tensor."""

from collections.abc import Callable

import torch


def gather_seed_rows(
    local: torch.Tensor,
    select: torch.Tensor,
    size: int,
    gather: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    # All ranks contribute one candidate per request. A fixed width avoids
    # synchronizing device-side counts or padding per-owner ragged messages.
    indices = torch.where(select < 0, select + local.shape[0] * size, select)
    candidates = local.index_select(0, indices // size)
    rows = gather(candidates)
    offsets = torch.arange(indices.numel(), device=indices.device)
    return rows.index_select(0, (indices % size) * indices.numel() + offsets)
