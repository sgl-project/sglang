"""Resolve per-request state tracking positions to device slots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class StateTrackMetadata(msgspec.Struct, frozen=True):
    """Forward inputs for one row layout. Replace together across launches.

    Verify needs only indices. Decode adds a mask. Prefill also supplies
    token lengths and host mirrors that ForwardBatch copies before padding.
    """

    indices: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    seqlens: torch.Tensor | None = None
    mask_cpu: list[bool] | None = None
    seqlens_cpu: list[int] | None = None

    def with_untracked_tail(self, count: int) -> StateTrackMetadata:
        """Append the decode rows of a mixed prefill without tracking them."""
        if self.indices is None:
            return self
        assert self.mask is not None and self.seqlens is not None
        assert self.mask_cpu is not None and self.seqlens_cpu is not None
        # Slot zero absorbs writes for rows without a checkpoint.
        tail = self.indices.new_zeros((count,))
        return StateTrackMetadata(
            indices=torch.cat([self.indices, tail]),
            mask=torch.cat([self.mask, torch.zeros_like(tail, dtype=torch.bool)]),
            seqlens=torch.cat([self.seqlens, torch.full_like(tail, -1)]),
            mask_cpu=self.mask_cpu + [False] * count,
            seqlens_cpu=self.seqlens_cpu + [-1] * count,
        )


def upload_track_metadata(
    values: list[int] | list[bool], *, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Enqueue tracking inputs even on platforms without pinned host memory."""
    host = torch.tensor(values, dtype=dtype, pin_memory=is_pin_memory_available(device))
    return host.to(device, non_blocking=True)


EMPTY_TRACKING = StateTrackMetadata()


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
    if envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.get() and mapping.is_cuda:
        # The positions as kernel arguments and the gather in one launch.
        from sglang.kernels.ops.memory.small_copy import gather_at_host_positions

        gathered = gather_at_host_positions(mapping, req_pool_indices, positions)
        if gathered is not None:
            return gathered
    device_positions = upload_track_metadata(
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
    track_positions: Sequence[int | None] | None = None,
) -> RequestTrackSlots:
    """A verify plan can override a position only while its request owns a buffer."""
    if track_positions is None:
        current = [req.kv.mamba_next_track_idx for req in reqs]
        active = [-1 if position is None else position for position in current]
        positions = [0 if position is None else position for position in current]
    else:
        # Under overlap a freed slot may already belong to another request.
        active = [
            -1 if position is None or req.kv.mamba_next_track_idx is None else position
            for req, position in zip(reqs, track_positions, strict=True)
        ]
        # A released row has no device destination, but its host position
        # still uses the same integer placeholder as the implicit plan.
        positions = [
            0 if position is None else position for position in track_positions
        ]
    return RequestTrackSlots(
        positions, resolve_track_slots(pool, req_pool_indices, active)
    )
