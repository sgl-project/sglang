# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA transfer primitives as a JIT module (no device kernels).

``scala_memcpy_batch`` submits one ``cudaMemcpyBatchAsync`` of pinned <-> CUDA
byte copies on the current stream of the device side; the state-word helpers
issue ``cuStreamBatchMemOp`` writes and waits on one arena word; and
``scala_enqueue_transfer_program`` enqueues a decode unit's per-layer program
(H2D, write READY / wait CONSUMED, D2H) on the state slots' transfer streams.
Endpoint tensors are validated here (device, pinning, direction) and their
bounds are passed to C++, which validates every descriptor against them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "scala_transfer",
        cuda_files=["kvcacheio/scala_transfer.cuh"],
        cuda_wrappers=[
            ("memcpy_batch", "&ScalaTransfer::memcpy_batch"),
            ("stream_wait_value32", "&ScalaTransfer::stream_wait_value32"),
            ("stream_write_value32", "&ScalaTransfer::stream_write_value32"),
            ("enqueue_transfer_program", "&ScalaTransfer::enqueue_transfer_program"),
        ],
    )


def endpoint_bounds(
    sources: Sequence[torch.Tensor], destinations: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, int]:
    """CPU int64 ``[4, N]`` of (source base, source bytes, destination base,
    destination bytes) plus the CUDA device id, after checking that every pair
    copies pinned host <-> CUDA in one direction on one device."""
    if not sources or len(sources) != len(destinations):
        raise ValueError("SCALA byte batch endpoint counts must be equal and nonzero")
    h2d = destinations[0].is_cuda and not sources[0].is_cuda
    device_id = -1
    rows = [[], [], [], []]
    for source, destination in zip(sources, destinations):
        if not (source.is_contiguous() and destination.is_contiguous()):
            raise ValueError("SCALA byte-copy endpoints must be contiguous")
        pair_h2d = destination.is_cuda and not source.is_cuda
        pair_d2h = source.is_cuda and not destination.is_cuda
        if not (pair_h2d or pair_d2h) or pair_h2d != h2d:
            raise ValueError(
                "SCALA byte batch must copy pinned CPU <-> CUDA in one direction"
            )
        host, device = (source, destination) if h2d else (destination, source)
        if not host.is_pinned():
            raise ValueError("SCALA host byte-copy endpoints must be pinned")
        if device_id < 0:
            device_id = device.get_device()
        elif device.get_device() != device_id:
            raise ValueError("SCALA CUDA byte-copy endpoints must be on one device")
        rows[0].append(source.data_ptr())
        rows[1].append(source.nbytes)
        rows[2].append(destination.data_ptr())
        rows[3].append(destination.nbytes)
    return torch.tensor(rows, dtype=torch.int64), device_id


def scala_memcpy_batch(
    sources: List[torch.Tensor],
    destinations: List[torch.Tensor],
    descriptors: torch.Tensor,
    bounds: tuple[torch.Tensor, int] | None = None,
) -> None:
    """One batched copy of ``descriptors`` (CPU uint64 ``[3, N]``: sources,
    destinations, sizes) between ``sources[i]`` and ``destinations[i]``.
    ``bounds`` may carry a cached ``endpoint_bounds`` result for the same
    endpoint lists."""
    endpoints, device_id = (
        bounds if bounds is not None else endpoint_bounds(sources, destinations)
    )
    stream = torch.cuda.current_stream(device_id).cuda_stream
    _module().memcpy_batch(descriptors, endpoints, device_id, stream)


def scala_stream_wait_value32(state: torch.Tensor, arena: int, value: int) -> None:
    _module().stream_wait_value32(state, int(arena), int(value))


def scala_stream_write_value32(state: torch.Tensor, arena: int, value: int) -> None:
    _module().stream_write_value32(state, int(arena), int(value))


def scala_enqueue_transfer_program(
    state: torch.Tensor,
    h2d_descriptors: torch.Tensor,
    h2d_offsets: torch.Tensor,
    d2h_descriptors: torch.Tensor,
    d2h_offsets: torch.Tensor,
    state_slots: torch.Tensor,
    streams: Sequence[int] | torch.Tensor,
) -> None:
    handles = (
        streams
        if isinstance(streams, torch.Tensor)
        else torch.tensor(list(streams), dtype=torch.int64)
    )
    _module().enqueue_transfer_program(
        state,
        h2d_descriptors,
        h2d_offsets,
        d2h_descriptors,
        d2h_offsets,
        state_slots,
        handles,
    )
