"""Resolve per-request state tracking positions to device slots."""

from typing import List, Optional

import torch

from sglang.srt.utils.device import async_h2d


def _gather_mamba_track_indices(
    ping_pong_mapping: torch.Tensor,
    req_pool_indices: torch.Tensor,
    track_positions: torch.Tensor,
) -> torch.Tensor:
    """Each request's ping-pong slot id at its track position, read on the device.
    A negative position has no slot and gives the reserved slot 0, which a
    forward may write but nothing reads."""
    slots = ping_pong_mapping[req_pool_indices, track_positions.clamp(min=0)]
    return torch.where(track_positions >= 0, slots, 0)


def set_mamba_track_indices_from_reqs(
    batch, track_positions: Optional[List[int]] = None
):
    """Build mamba_track_indices from req objects (authoritative source).

    track_positions: optional per-req ping-pong position override (the lazy
    spec track plan, see mamba_lazy_spec_prepare); -1 has no slot.
    """
    mapping = batch.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping
    if track_positions is None:
        track_positions = [req.kv.mamba_next_track_idx for req in batch.reqs]
    batch.mamba_track_buffer_indices = [0 if p is None else p for p in track_positions]
    # A request with no ping-pong buffer (none given yet in spec v2 verify, or
    # freed under overlap, when it may already belong to another request) has
    # no slot.
    host_positions = [
        -1 if req.kv.mamba_next_track_idx is None else position
        for req, position in zip(batch.reqs, track_positions)
    ]
    positions = async_h2d(host_positions, dtype=torch.int64, device=mapping.device)
    if min(host_positions, default=0) >= 0:
        batch.mamba_track_indices = mapping[batch.req_pool_indices, positions]
    else:
        batch.mamba_track_indices = _gather_mamba_track_indices(
            mapping, batch.req_pool_indices, positions
        )
