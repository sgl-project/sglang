"""Resolve per-request state tracking positions to device slots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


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


def resolve_track_slots(
    pool, req_pool_indices: torch.Tensor, positions: list[int]
) -> torch.Tensor:
    """Translate saved positions before an overlapping step can reuse a slot."""
    mapping = pool.req_index_to_mamba_ping_pong_track_buffer_mapping
    device_positions = async_h2d(
        positions, dtype=torch.int64, device=mapping.device
    )
    if min(positions, default=0) >= 0:
        return mapping[req_pool_indices, device_positions]
    return _gather_mamba_track_indices(mapping, req_pool_indices, device_positions)


class RequestTrackSlots(msgspec.Struct, frozen=True):
    positions: list[int]
    indices: torch.Tensor


def resolve_request_track_slots(
    pool,
    req_pool_indices: torch.Tensor,
    reqs: list[Req],
    track_positions: list[int] | None = None,
) -> RequestTrackSlots:
    """A verify plan can override a position only while its request owns a buffer."""
    if track_positions is None:
        current = [req.kv.mamba_next_track_idx for req in reqs]
        active = [-1 if position is None else position for position in current]
        positions = [0 if position is None else position for position in current]
    else:
        # Under overlap a freed slot may already belong to another request.
        active = [
            -1 if req.kv.mamba_next_track_idx is None else position
            for req, position in zip(reqs, track_positions, strict=True)
        ]
        positions = list(track_positions)
    return RequestTrackSlots(
        positions, resolve_track_slots(pool, req_pool_indices, active)
    )
