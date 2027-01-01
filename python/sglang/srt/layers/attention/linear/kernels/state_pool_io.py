"""Fixed-shape state I/O for kernels without a masked pool-index interface."""

import math

import msgspec
import torch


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


def arena_state_pool(states: torch.Tensor, granule: int) -> torch.Tensor:
    """Every ``states``-shaped state in the storage behind ``states`` (a
    ``[n, *state]`` view, contiguous within a state) as one ``[slots, *state]``
    pool: slot ``i`` starts ``i * granule`` bytes past the storage's first byte.
    Kernels that take int32 pool indices can then reach any granule-aligned
    state in the storage, whichever tensor it belongs to."""
    state_shape = states.shape[1:]
    state_strides = tuple(
        math.prod(state_shape[i + 1 :]) for i in range(len(state_shape))
    )
    if states.stride()[1:] != state_strides:
        raise ValueError(
            f"states must be contiguous within a state; got "
            f"shape={tuple(states.shape)} strides={states.stride()}"
        )
    itemsize = states.element_size()
    if granule <= 0 or granule % itemsize:
        raise ValueError(f"granule {granule} is not a whole number of elements")
    state_bytes = math.prod(state_shape) * itemsize
    storage_bytes = states.untyped_storage().nbytes()
    num_slots = (storage_bytes - state_bytes) // granule + 1
    # Kernels index the pool with int32.
    assert num_slots <= 2**31, (
        f"a {storage_bytes}-byte storage spans {num_slots} slots of "
        f"{granule} bytes, beyond int32 pool indices"
    )
    return states.as_strided(
        (num_slots, *state_shape), (granule // itemsize, *state_strides), 0
    )


def flat_scratch_indices(
    rows: torch.Tensor, pitch: int, num_steps: int, *, step: int = 1, base: int = 0
) -> torch.Tensor:
    """``[B, num_steps]`` int32 slots ``base + rows * pitch + t * step``, for
    step ``t`` of each row in a pool whose slots are ``pitch`` per row and
    ``step`` per step apart."""
    steps = torch.arange(num_steps, device=rows.device, dtype=torch.int64) * step
    slots = base + rows.to(torch.int64)[:, None] * pitch + steps[None, :]
    return slots.to(torch.int32)


def _granules(tensor: torch.Tensor, dims: tuple[int, ...], granule: int) -> list:
    """The storage offset and the strides of ``dims`` of ``tensor``, in
    granules; a size-1 dim contributes no stride."""
    itemsize = tensor.element_size()
    values = [tensor.storage_offset()] + [
        tensor.stride(d) if tensor.shape[d] > 1 else 0 for d in dims
    ]
    out = []
    for value in values:
        if value * itemsize % granule:
            raise ValueError(
                f"tensor with shape={tuple(tensor.shape)} strides={tensor.stride()} "
                f"storage_offset={tensor.storage_offset()} is not aligned to "
                f"{granule}-byte slots"
            )
        out.append(value * itemsize // granule)
    return out


class ArenaVerifyIndices(msgspec.Struct, frozen=True):
    """Slots of one verify forward in an :func:`arena_state_pool` of
    ``granule`` bytes: ``committed`` ``[..., B]`` reads each request's committed
    state (-1 for a padded request) and ``scratch`` ``[..., B, T]`` takes its
    per-step states. Every layer of a forward shares one build; each layer's
    rows start 32-byte aligned and are contiguous, as kernels load them."""

    committed: torch.Tensor
    scratch: torch.Tensor
    granule: int

    def layer(self, index: int) -> "ArenaVerifyIndices":
        return ArenaVerifyIndices(
            self.committed[index], self.scratch[index], self.granule
        )


def arena_verify_indices(
    temporal: torch.Tensor,
    scratch: torch.Tensor,
    state_slots: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_steps: int,
    granule: int,
) -> ArenaVerifyIndices:
    """``[L, B]`` / ``[L, B, num_steps]`` slots for the committed states
    ``temporal[l, state_slots]`` (``[L, slots, *state]``) and the scratch steps
    ``scratch[l, scratch_rows, :num_steps]`` (``[L, rows, steps, *state]``), two
    views of one storage."""
    if (
        scratch.shape[3:] != temporal.shape[2:]
        or scratch.stride()[3:] != temporal.stride()[2:]
    ):
        raise ValueError(
            f"scratch states {tuple(scratch.shape[3:])}/{scratch.stride()[3:]} "
            f"are not laid out as committed states "
            f"{tuple(temporal.shape[2:])}/{temporal.stride()[2:]}"
        )
    num_layers, batch_size = temporal.shape[0], state_slots.shape[0]
    layers = torch.arange(num_layers, device=temporal.device, dtype=torch.int32)
    base, layer_stride, pitch = _granules(temporal, (0, 1), granule)
    committed = flat_scratch_indices(
        state_slots, pitch, num_layers, step=layer_stride, base=base
    ).T
    committed = torch.where(state_slots[None, :] >= 0, committed, -1)
    base, layer_stride, pitch, step = _granules(scratch, (0, 1, 2), granule)
    steps = flat_scratch_indices(scratch_rows, pitch, num_steps, step=step, base=base)
    steps = steps[None] + (layers * layer_stride)[:, None, None]
    return ArenaVerifyIndices(
        _aligned_layer_rows(committed),
        _aligned_layer_rows(steps.flatten(1)).unflatten(1, (batch_size, num_steps)),
        granule,
    )


def _aligned_layer_rows(values: torch.Tensor) -> torch.Tensor:
    """``[L, n]`` int32 values copied into rows padded to 32 bytes."""
    num_layers, n = values.shape
    rows = torch.empty(
        num_layers, -(-n // 8) * 8, dtype=torch.int32, device=values.device
    )
    rows[:, :n] = values
    return rows[:, :n]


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
