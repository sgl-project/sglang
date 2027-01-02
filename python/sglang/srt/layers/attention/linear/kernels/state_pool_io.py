"""Fixed-shape state I/O for kernels without a masked pool-index interface."""

import functools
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


@functools.lru_cache(maxsize=1)
def _get_arena_verify_indices_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _arena_verify_indices_kernel(
        state_slots_ptr,
        scratch_rows_ptr,
        committed_out_ptr,
        scratch_out_ptr,
        ss_stride,
        sr_stride,
        t_base,
        t_layer_stride,
        t_pitch,
        s_base,
        s_layer_stride,
        s_pitch,
        s_step,
        B,
        T,
        c_stride,
        s_out_stride,
        BLOCK_B: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < B

        slot = tl.load(state_slots_ptr + b_offs * ss_stride, mask=b_mask, other=-1).to(
            tl.int64
        )
        c_val = t_base + pid_l * t_layer_stride + slot * t_pitch
        c_out = tl.where(slot >= 0, c_val, -1).to(tl.int32)
        tl.store(
            committed_out_ptr + pid_l * c_stride + b_offs,
            c_out,
            mask=b_mask,
        )

        row = tl.load(scratch_rows_ptr + b_offs * sr_stride, mask=b_mask, other=0).to(
            tl.int64
        )
        s_row_base = s_base + pid_l * s_layer_stride + row * s_pitch
        for t0 in tl.range(0, T, BLOCK_T):
            t_offs = t0 + tl.arange(0, BLOCK_T)
            t_mask = b_mask[:, None] & (t_offs[None, :] < T)
            s_val = (s_row_base[:, None] + t_offs[None, :].to(tl.int64) * s_step).to(
                tl.int32
            )
            out_offs = b_offs[:, None] * T + t_offs[None, :]
            tl.store(
                scratch_out_ptr + pid_l * s_out_stride + out_offs, s_val, mask=t_mask
            )

    return triton, _arena_verify_indices_kernel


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
    if state_slots.ndim != 1 or scratch_rows.shape != state_slots.shape:
        raise ValueError(
            f"state_slots {tuple(state_slots.shape)} and scratch_rows "
            f"{tuple(scratch_rows.shape)} must be matching 1D index tensors"
        )
    num_layers, batch_size = temporal.shape[0], state_slots.shape[0]
    t_base, t_layer_stride, t_pitch = _granules(temporal, (0, 1), granule)
    s_base, s_layer_stride, s_pitch, s_step = _granules(scratch, (0, 1, 2), granule)
    if (
        temporal.is_cuda
        and state_slots.device == temporal.device
        and scratch_rows.device == temporal.device
        and num_layers > 0
        and batch_size > 0
        and num_steps > 0
    ):
        triton, kernel = _get_arena_verify_indices_kernel()
        c_stride = -(-batch_size // 8) * 8
        bt = batch_size * num_steps
        s_out_stride = -(-bt // 8) * 8
        with torch.cuda.device(temporal.device):
            committed_buf = torch.empty(
                num_layers, c_stride, dtype=torch.int32, device=temporal.device
            )
            scratch_buf = torch.empty(
                num_layers, s_out_stride, dtype=torch.int32, device=temporal.device
            )
            block_b = min(64, max(8, triton.next_power_of_2(batch_size)))
            block_t = min(8, triton.next_power_of_2(num_steps))
            kernel[(num_layers, triton.cdiv(batch_size, block_b))](
                state_slots,
                scratch_rows,
                committed_buf,
                scratch_buf,
                state_slots.stride(0),
                scratch_rows.stride(0),
                t_base,
                t_layer_stride,
                t_pitch,
                s_base,
                s_layer_stride,
                s_pitch,
                s_step,
                batch_size,
                num_steps,
                c_stride,
                s_out_stride,
                BLOCK_B=block_b,
                BLOCK_T=block_t,
                num_warps=4 if block_b * block_t >= 256 else 2,
            )
        return ArenaVerifyIndices(
            committed_buf[:, :batch_size],
            scratch_buf[:, :bt].unflatten(1, (batch_size, num_steps)),
            granule,
        )

    layers = torch.arange(num_layers, device=temporal.device, dtype=torch.int32)
    committed = flat_scratch_indices(
        state_slots, t_pitch, num_layers, step=t_layer_stride, base=t_base
    ).T
    committed = torch.where(state_slots[None, :] >= 0, committed, -1)
    steps = flat_scratch_indices(
        scratch_rows, s_pitch, num_steps, step=s_step, base=s_base
    )
    steps = steps[None] + (layers * s_layer_stride)[:, None, None]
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
