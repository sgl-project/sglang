"""Resolve per-request state tracking positions to device slots."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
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


class DeferredTrackSlotGather(msgspec.Struct, frozen=True):
    """A track-slot gather that resolve_track_slots returned unwritten."""

    out: torch.Tensor
    mapping: torch.Tensor
    req_pool_indices: torch.Tensor
    positions: list[int]

    def run(self) -> None:
        """Write ``out`` as resolve_track_slots would have."""
        from sglang.kernels.ops.memory.small_copy import gather_at_host_positions

        gather_at_host_positions(
            self.mapping, self.req_pool_indices, self.positions, out=self.out
        )


_deferred_gathers: list[DeferredTrackSlotGather] | None = None


@contextlib.contextmanager
def defer_track_slot_gather() -> Iterator[list[DeferredTrackSlotGather]]:
    """Defer the first host-position track-slot gather resolved inside the block.

    With SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS, the first resolve_track_slots call
    whose gather fits one launch returns its output tensor unwritten and appends the
    gather to the yielded list. The caller must write that tensor, by running the
    gather itself or inside one of its own launches, before anything reads it.
    """
    global _deferred_gathers
    outer, _deferred_gathers = _deferred_gathers, []
    try:
        yield _deferred_gathers
    finally:
        _deferred_gathers = outer


def resolve_track_slots(
    pool, req_pool_indices: torch.Tensor, positions: list[int]
) -> torch.Tensor:
    """Translate saved positions before an overlapping step can reuse a slot."""
    mapping = pool.req_index_to_mamba_ping_pong_track_buffer_mapping
    if envs.SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS.get() and mapping.is_cuda:
        # The positions as kernel arguments and the gather in one launch.
        from sglang.kernels.ops.memory.small_copy import (
            gather_at_host_positions,
            host_position_gather_fits,
        )

        if (
            _deferred_gathers is not None
            and not _deferred_gathers
            and host_position_gather_fits(mapping, req_pool_indices, len(positions))
        ):
            out = torch.empty(
                len(positions), dtype=mapping.dtype, device=mapping.device
            )
            _deferred_gathers.append(
                DeferredTrackSlotGather(out, mapping, req_pool_indices, list(positions))
            )
            return out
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
