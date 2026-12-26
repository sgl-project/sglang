# SPDX-License-Identifier: Apache-2.0
"""Dim-0 sharding helpers for large NPU HCCL collectives.

Keep each collective under a configured byte budget by splitting [tokens, hidden]
tensors into row slices. Pure stdlib planning and work-handle logic can be tested
without torch.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

DEFAULT_ALIGNMENT_BYTES = 16


def plan_dim0_chunks(
    shape: Sequence[int],
    element_size: int,
    max_bytes: int,
    *,
    alignment: int = DEFAULT_ALIGNMENT_BYTES,
) -> Optional[List[Tuple[int, int]]]:
    """Return row ranges covering dim 0 when a dim-0 split is safe.

    Depends only on rank-invariant shape, element size, byte budget, and
    alignment so every rank emits the same collective schedule regardless of
    memory contiguity. None means "use the original single collective":
    disabled budget, tensor already within budget, a single row already exceeds
    the budget, zero-dim or empty tensors, or row size not aligned to
    ``alignment`` bytes.
    """
    if max_bytes is None or max_bytes <= 0:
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

    def __init__(
        self,
        works: Iterable[Any],
        *,
        post_wait: Iterable[Callable[[], None]] = (),
        keepalive: Iterable[Any] = (),
    ):
        self._works = [work for work in works if work is not None]
        self._post_wait = list(post_wait)
        # Keep staged buffers referenced until underlying async ops finish.
        self._keepalive = list(keepalive)

    def _finalize(self) -> None:
        if self._post_wait:
            callbacks = self._post_wait
            self._post_wait = []
            for callback in callbacks:
                callback()
        self._keepalive = []

    def wait(self) -> None:
        for work in self._works:
            work.wait()
        self._finalize()

    def is_completed(self) -> bool:
        if not all(work.is_completed() for work in self._works):
            return False
        if all(work.is_success() for work in self._works):
            self._finalize()
        return True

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
    return value is returned unchanged. Contiguous chunks stay zero-copy;
    non-contiguous chunks stage through a contiguous buffer and copy back
    immediately (sync) or on ``ChainedWork.wait()`` / completion poll (async).
    """
    plan = plan_dim0_chunks(
        tensor.shape,
        tensor.element_size(),
        max_bytes,
    )
    if plan is None:
        return all_reduce_fn(tensor, async_op=async_op)
    works = []
    post_wait = []
    keepalive = []
    for start, end in plan:
        dst = tensor[start:end]
        if dst.is_contiguous():
            result = all_reduce_fn(dst, async_op=async_op)
        else:
            buf = dst.contiguous()
            result = all_reduce_fn(buf, async_op=async_op)
            if async_op:
                keepalive.append(buf)
                post_wait.append(functools.partial(dst.copy_, buf))
            else:
                dst.copy_(buf)
        if async_op and result is not None:
            works.append(result)
    if async_op:
        return ChainedWork(works, post_wait=post_wait, keepalive=keepalive)
    return None


def plan_all_gather_chunks(
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    element_size: int,
    max_bytes: int,
    *,
    world_size: int,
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
        alignment=alignment,
    )


def _scatter_gather_chunk(
    output: Any,
    chunk_out: Any,
    start: int,
    chunk_rows: int,
    input_rows: int,
    world_size: int,
) -> None:
    for rank in range(world_size):
        dst_start = rank * input_rows + start
        dst_end = dst_start + chunk_rows
        src_start = rank * chunk_rows
        output[dst_start:dst_end].copy_(
            chunk_out[src_start : src_start + chunk_rows]
        )


def sharded_all_gather_dim0(
    output: Any,
    input_tensor: Any,
    *,
    max_bytes: int,
    world_size: int,
    all_gather_fn: Callable[..., Any],
    async_op: bool = False,
) -> Any:
    """All-gather into output, splitting dim 0 when over ``max_bytes``.

    ``all_gather_fn(output, input)`` (or ``(output, input, async_op=True)``
    when ``async_op`` is true) must gather world_size contiguous inputs along
    dim 0 into output. Sync mode reuses a single temporary buffer peaking at
    ``world_size * max_bytes`` bytes; async mode allocates one contiguous
    output buffer per chunk and defers scatter into ``output`` until wait or
    completion polling.
    """
    if (
        output.dtype != input_tensor.dtype
        or output.device != input_tensor.device
        or output.element_size() != input_tensor.element_size()
    ):
        if async_op:
            return all_gather_fn(output, input_tensor, async_op=True)
        all_gather_fn(output, input_tensor)
        return None
    plan = plan_all_gather_chunks(
        input_tensor.shape,
        output.shape,
        input_tensor.element_size(),
        max_bytes,
        world_size=world_size,
    )
    if plan is None:
        if async_op:
            return all_gather_fn(output, input_tensor, async_op=True)
        all_gather_fn(output, input_tensor)
        return None
    input_rows = input_tensor.shape[0]
    if not async_op:
        chunk_rows_max = max(end - start for start, end in plan)
        temp_shape = (world_size * chunk_rows_max,) + tuple(
            input_tensor.shape[1:]
        )
        temp = output.new_empty(temp_shape)
        for start, end in plan:
            chunk_rows = end - start
            chunk_out = (
                temp
                if chunk_rows == chunk_rows_max
                else temp[: world_size * chunk_rows]
            )
            chunk_in = input_tensor[start:end]
            if not chunk_in.is_contiguous():
                chunk_in = chunk_in.contiguous()
            all_gather_fn(chunk_out, chunk_in)
            _scatter_gather_chunk(
                output, chunk_out, start, chunk_rows, input_rows, world_size
            )
        return None
    works = []
    post_wait = []
    keepalive = []
    for start, end in plan:
        chunk_rows = end - start
        chunk_shape = (world_size * chunk_rows,) + tuple(input_tensor.shape[1:])
        chunk_out = output.new_empty(chunk_shape)
        chunk_in = input_tensor[start:end]
        if not chunk_in.is_contiguous():
            chunk_in = chunk_in.contiguous()
            keepalive.append(chunk_in)
        result = all_gather_fn(chunk_out, chunk_in, async_op=True)
        if result is not None:
            works.append(result)
        keepalive.append(chunk_out)
        post_wait.append(
            functools.partial(
                _scatter_gather_chunk,
                output,
                chunk_out,
                start,
                chunk_rows,
                input_rows,
                world_size,
            )
        )
    return ChainedWork(works, post_wait=post_wait, keepalive=keepalive)
