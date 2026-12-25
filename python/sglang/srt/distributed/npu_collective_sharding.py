# SPDX-License-Identifier: Apache-2.0
"""Dim-0 sharding helpers for large NPU HCCL collectives.

Keep each collective under a configured byte budget by splitting contiguous
[tokens, hidden] tensors into row slices. Pure stdlib planning and work-handle
logic can be tested without torch.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

DEFAULT_ALIGNMENT_BYTES = 16


def plan_dim0_chunks(
    shape: Sequence[int],
    element_size: int,
    max_bytes: int,
    *,
    contiguous: bool = True,
    alignment: int = DEFAULT_ALIGNMENT_BYTES,
) -> Optional[List[Tuple[int, int]]]:
    """Return row ranges covering dim 0 when an in-place dim-0 split is safe.

    None means "use the original single collective": disabled budget, tensor
    already within budget, a single row already exceeds the budget, zero-dim or
    empty tensors, non-contiguous layout, or row size not aligned to
    ``alignment`` bytes (slice offsets would be misaligned).
    """
    if max_bytes is None or max_bytes <= 0:
        return None
    if not contiguous:
        return None
    if element_size <= 0 or len(shape) == 0:
        return None
    if not all(isinstance(dim, int) for dim in shape):
        return None
    if shape[0] <= 0:
        return None
    row_numel = 1
    for dim in shape[1:]:
        if dim < 0:
            return None
        row_numel *= dim
    if row_numel <= 0:
        return None
    row_bytes = row_numel * element_size
    if alignment and row_bytes % alignment != 0:
        return None
    total_bytes = row_bytes * shape[0]
    if total_bytes <= max_bytes or row_bytes > max_bytes:
        return None
    chunk_rows = max(1, max_bytes // row_bytes)
    if chunk_rows >= shape[0]:
        return None
    rows = shape[0]
    return [
        (start, min(start + chunk_rows, rows))
        for start in range(0, rows, chunk_rows)
    ]


class ChainedWork:
    """Combined async work handle for split collectives."""

    def __init__(self, works: Iterable[Any]):
        self._works = [work for work in works if work is not None]

    def wait(self) -> None:
        for work in self._works:
            work.wait()

    def is_completed(self) -> bool:
        return all(work.is_completed() for work in self._works)

    def is_success(self) -> bool:
        return all(work.is_success() for work in self._works)

    def __len__(self) -> int:
        return len(self._works)


def sharded_all_reduce_dim0(
    tensor: Any,
    *,
    max_bytes: int,
    all_reduce_fn: Callable[..., Any],
    async_op: bool = False,
) -> Any:
    """Run an in-place all-reduce, splitting dim 0 when over ``max_bytes``.

    ``all_reduce_fn(chunk, async_op=...)`` must preserve torch.distributed
    semantics: mutate ``chunk`` in place; return a work handle when async_op is
    true, None otherwise. When no split is needed the original function's
    return value is returned unchanged. With async_op=True and a split, a
    ChainedWork with wait() is returned.
    """
    plan = plan_dim0_chunks(
        tensor.shape,
        tensor.element_size(),
        max_bytes,
        contiguous=tensor.is_contiguous(),
    )
    if plan is None:
        return all_reduce_fn(tensor, async_op=async_op)
    works = []
    for start, end in plan:
        result = all_reduce_fn(tensor[start:end], async_op=async_op)
        if async_op and result is not None:
            works.append(result)
    if async_op:
        return ChainedWork(works)
    return None


def plan_all_gather_chunks(
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    element_size: int,
    max_bytes: int,
    *,
    world_size: int,
    contiguous: bool = True,
    alignment: int = DEFAULT_ALIGNMENT_BYTES,
) -> Optional[List[Tuple[int, int]]]:
    """Plan an all-gather split when output is [world*rows, *input[1:]].

    The byte budget applies to one rank's input slice; all_gather output per
    chunk is ``world_size`` times that. Returns None to use one collective.
    """
    if world_size <= 1:
        return None
    if len(input_shape) == 0 or len(input_shape) != len(output_shape):
        return None
    if output_shape[0] != world_size * input_shape[0]:
        return None
    if tuple(output_shape[1:]) != tuple(input_shape[1:]):
        return None
    return plan_dim0_chunks(
        input_shape,
        element_size,
        max_bytes,
        contiguous=contiguous,
        alignment=alignment,
    )


def sharded_all_gather_dim0(
    output: Any,
    input_tensor: Any,
    *,
    max_bytes: int,
    world_size: int,
    all_gather_fn: Callable[..., Any],
) -> None:
    """All-gather into output, splitting dim 0 when over ``max_bytes``.

    ``all_gather_fn(output, input)`` must gather world_size contiguous inputs
    along dim 0 into output. Chunks gather into a reusable temporary buffer and
    copy each rank's rows into its output segment; the temporary buffer peaks
    at ``world_size * max_bytes`` bytes, so this is opt-in with memory risk.
    When no split is needed the original one-shot function is called directly.
    """
    if (
        output.dtype != input_tensor.dtype
        or output.device != input_tensor.device
        or output.element_size() != input_tensor.element_size()
    ):
        all_gather_fn(output, input_tensor)
        return None
    plan = plan_all_gather_chunks(
        input_tensor.shape,
        output.shape,
        input_tensor.element_size(),
        max_bytes,
        world_size=world_size,
        contiguous=output.is_contiguous() and input_tensor.is_contiguous(),
    )
    if plan is None:
        all_gather_fn(output, input_tensor)
        return None
    input_rows = input_tensor.shape[0]
    chunk_rows_max = max(end - start for start, end in plan)
    temp_shape = (world_size * chunk_rows_max,) + tuple(input_tensor.shape[1:])
    temp = output.new_empty(temp_shape)
    for start, end in plan:
        chunk_rows = end - start
        chunk_out = (
            temp
            if chunk_rows == chunk_rows_max
            else temp[: world_size * chunk_rows]
        )
        all_gather_fn(chunk_out, input_tensor[start:end])
        for rank in range(world_size):
            dst_start = rank * input_rows + start
            dst_end = dst_start + chunk_rows
            src_start = rank * chunk_rows
            output[dst_start:dst_end].copy_(
                chunk_out[src_start : src_start + chunk_rows]
            )
    return None
