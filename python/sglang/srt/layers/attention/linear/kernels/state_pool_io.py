"""Fixed-shape state I/O for kernels without a masked pool-index interface."""

import math

import msgspec
import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_mamba_state_scatter_with_mask,
)


def state_pool_indices(
    indices: torch.Tensor, *, dtype: torch.dtype = torch.int64
) -> torch.Tensor:
    # Tensor extents may outlive their backing; only slot 0 is the padding sink.
    return indices.clamp_min(0).to(dtype)


def gather_pool_states(
    states: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Slot 0 is the backed padding sink in both static and unified state pools.
    safe_indices = state_pool_indices(indices)
    live_rows = (indices > 0).view(-1, *((1,) * (states.ndim - 1)))
    return safe_indices, live_rows, torch.where(live_rows, states[safe_indices], 0)


def scatter_pool_states(
    states: torch.Tensor,
    indices: torch.Tensor,
    live_rows: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    # Every padded lane writes the same zero row, independent of kernel output.
    states.index_copy_(0, indices, torch.where(live_rows, updates.to(states.dtype), 0))


def flat_scratch_pool(scratch: torch.Tensor) -> tuple[torch.Tensor, int]:
    """A ``[rows, steps, *state]`` verify scratch whose row stride may exceed
    ``steps`` states, as a flat ``[slots, *state]`` pool plus the row pitch in
    states: step ``t`` of row ``r`` is slot ``r * pitch + t``. The pool also
    spans the bytes between rows, which belong to other tensors."""
    state_shape = scratch.shape[2:]
    state_numel = math.prod(state_shape)
    state_strides = tuple(
        math.prod(state_shape[i + 1 :]) for i in range(len(state_shape))
    )
    if scratch.stride()[1:] != (state_numel, *state_strides):
        raise ValueError(
            f"verify scratch must be contiguous within a row; got "
            f"shape={tuple(scratch.shape)} strides={scratch.stride()}"
        )
    if scratch.stride(0) % state_numel:
        raise ValueError(
            f"verify scratch row stride {scratch.stride(0)} is not a whole "
            f"number of {state_numel}-element states"
        )
    pitch = scratch.stride(0) // state_numel
    rows, steps = scratch.shape[:2]
    pool = scratch.as_strided(
        (max(0, rows - 1) * pitch + steps, *state_shape),
        (state_numel, *state_strides),
        scratch.storage_offset(),
    )
    return pool, pitch


def flat_scratch_indices(
    rows: torch.Tensor, pitch: int, num_steps: int
) -> torch.Tensor:
    """``[B, num_steps]`` int32 slots of :func:`flat_scratch_pool` for ``rows``."""
    steps = torch.arange(num_steps, device=rows.device, dtype=torch.int32)
    return (rows.to(torch.int32)[:, None] * pitch + steps[None, :]).contiguous()


def seed_flat_scratch(
    pool: torch.Tensor,
    seed_slots: torch.Tensor,
    states: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    """``pool[seed_slots[i]] = states[state_indices[i]]`` in one pass; a padded
    request (negative index) is seeded from the sink, slot 0."""
    fused_mamba_state_scatter_with_mask(
        pool.unsqueeze(0),
        states.unsqueeze(0).unsqueeze(2),
        seed_slots,
        torch.zeros_like(seed_slots),
        state_indices.clamp(min=0),
    )


class PoolStaging(msgspec.Struct, frozen=True):
    """Rows for kernels that need a contiguous state pool, keeping the pool
    convention that row 0 is the padding sink: contiguous copies hold the sink
    at row 0 and request ``i`` at row ``i + 1``, and a padded request
    (index <= 0) is addressed at the sink. Every layer of a forward stages the
    same requests, so one instance serves them all."""

    # [num_requests + 1] int64: the pool row each copy row is read from.
    gather_rows: torch.Tensor
    # [num_requests]: the copy row of each request, to hand the kernels.
    kernel_rows: torch.Tensor

    @classmethod
    def from_indices(cls, indices: torch.Tensor) -> "PoolStaging":
        pool_rows = torch.where(indices > 0, indices, 0).to(torch.int64)
        kernel_rows = torch.where(
            indices > 0,
            torch.arange(
                1, indices.shape[0] + 1, device=indices.device, dtype=indices.dtype
            ),
            0,
        )
        return cls(
            gather_rows=torch.cat([pool_rows.new_zeros(1), pool_rows]),
            kernel_rows=kernel_rows,
        )


def stage_pool_states(
    states: tuple[torch.Tensor, ...], staging: PoolStaging
) -> tuple[torch.Tensor, ...]:
    """Contiguous copies of the rows ``staging`` names."""
    return tuple(state[staging.gather_rows].contiguous() for state in states)


def unstage_pool_states(
    states: tuple[torch.Tensor, ...],
    copies: tuple[torch.Tensor, ...],
    staging: PoolStaging,
) -> None:
    """Write `stage_pool_states` copies back: request ``i``'s row goes to its
    pool row; a padded request's row, untouched by the kernels, goes back to
    the sink it was read from."""
    pool_rows = staging.gather_rows[1:]
    for state, copy in zip(states, copies):
        state[pool_rows] = copy[1:]
