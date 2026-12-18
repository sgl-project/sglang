# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transfer programs on the flat SCALA native ABI, built with numpy.

The native op ``scala_enqueue_transfer_program`` consumes, per job ``j`` (one
job per layer, in transfer order), a contiguous uint64 block
``[src * c_j, dst * c_j, nbytes * c_j]`` at ``3 * offsets[j]`` for each
direction, plus the arena state slot of every job.  A job's descriptors are
independent byte intervals executed by one ``cudaMemcpyBatchAsync``.

Descriptors of one family are the same row runs for every layer, so a whole
family block is one broadcast add of per-layer base addresses and per-run
offsets.  Exact append rows are just runs of length one.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from sglang.srt.scala.families import StateFamily

_EMPTY_RUNS = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))


def coalesce_rows(rows: np.ndarray, *, granule: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn sorted unique row indices into maximal contiguous runs.

    ``granule`` is the number of rows each index stands for (page size for
    page ids, one for exact rows).  Returns ``(run_starts, run_lengths)`` in
    rows.
    """
    if rows.size == 0:
        return _EMPTY_RUNS
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = rows[np.concatenate(([0], breaks))]
    ends = rows[np.concatenate((breaks - 1, [rows.size - 1]))] + 1
    return starts * granule, (ends - starts) * granule


def family_block(
    family: StateFamily,
    *,
    h2d: bool,
    run_starts: np.ndarray,
    run_lengths: np.ndarray,
    zero_source: bool = False,
    source_rows: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Descriptors for every layer of ``family``: shape ``[L, 3, T * R]``.

    With ``zero_source`` (H2D only) run ``s`` reads pinned zero row ``s``
    instead of canonical row ``s``: fresh request slots start from zero state
    without any host-side clear or synchronization, and no two descriptors of
    a unit share a source interval.  With ``source_rows`` (H2D only, single
    rows) run ``i`` reads canonical row ``source_rows[i]`` instead of its own
    row: a request slot seeded from a radix prefix's donated recurrent state.
    """
    layer_count = family.layer_count
    run_count = run_starts.size
    tensor_count = len(family.tensors)
    block = np.empty((layer_count, 3, tensor_count * run_count), dtype=np.uint64)
    if run_count == 0:
        return block
    if zero_source and (not h2d or int(run_lengths.max()) != 1):
        raise ValueError("SCALA zero-source runs are single H2D rows")
    if source_rows is not None and (
        not h2d
        or zero_source
        or source_rows.shape != run_starts.shape
        or int(run_lengths.max()) != 1
    ):
        raise ValueError("SCALA redirected-source runs are single H2D rows")
    ordinals = np.arange(layer_count)
    arenas = ordinals % family.arena_count
    for index, tensor in enumerate(family.tensors):
        offsets = run_starts * tensor.row_bytes
        if zero_source:
            if tensor.zero_base == 0:
                raise ValueError("SCALA family has no zero row")
            host = np.broadcast_to(
                tensor.zero_base + offsets[None, :], (layer_count, run_count)
            )
        elif source_rows is not None:
            host = tensor.host_base[:, None] + (source_rows * tensor.row_bytes)[None, :]
        else:
            host = tensor.host_base[:, None] + offsets[None, :]
        arena = tensor.arena_base[arenas][:, None] + offsets[None, :]
        columns = slice(index * run_count, (index + 1) * run_count)
        block[:, 0, columns] = host if h2d else arena
        block[:, 1, columns] = arena if h2d else host
        block[:, 2, columns] = run_lengths * tensor.row_bytes
    return block


class TransferProgram:
    """One unit's jobs in consumer order, packed for the native enqueue op."""

    def __init__(self, *, state_slots: tuple[int, ...]) -> None:
        self.job_count = len(state_slots)
        if self.job_count <= 0:
            raise ValueError("SCALA transfer program needs at least one job")
        self.state_slots = torch.tensor(state_slots, dtype=torch.int64)
        self.h2d = torch.empty(0, dtype=torch.uint64)
        self.d2h = torch.empty(0, dtype=torch.uint64)
        self.h2d_offsets = torch.zeros(self.job_count + 1, dtype=torch.int64)
        self.d2h_offsets = torch.zeros(self.job_count + 1, dtype=torch.int64)
        self.h2d_descriptors = 0
        self.d2h_descriptors = 0

    def set_direction(self, *, h2d: bool, jobs: list[np.ndarray]) -> None:
        """Install per-job ``[3, c_j]`` descriptor blocks (job order)."""
        if len(jobs) != self.job_count:
            raise ValueError("SCALA transfer program job count changed")
        counts = np.fromiter(
            (job.shape[1] for job in jobs), dtype=np.int64, count=len(jobs)
        )
        offsets = np.zeros(self.job_count + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = (
            np.concatenate([job.reshape(-1) for job in jobs])
            if offsets[-1]
            else np.zeros(0, dtype=np.uint64)
        )
        self._install(h2d=h2d, flat=flat, offsets=offsets)

    def set_direction_block(self, *, h2d: bool, block: np.ndarray) -> None:
        """Single-family fast path: ``block[L, 3, c]`` is already the flat layout."""
        if block.shape[0] != self.job_count:
            raise ValueError("SCALA transfer program job count changed")
        count = block.shape[2]
        offsets = np.arange(
            0, (self.job_count + 1) * count, max(count, 1), dtype=np.int64
        )
        if count == 0:
            offsets = np.zeros(self.job_count + 1, dtype=np.int64)
        self._install(
            h2d=h2d, flat=np.ascontiguousarray(block).reshape(-1), offsets=offsets
        )

    def _install(self, *, h2d: bool, flat: np.ndarray, offsets: np.ndarray) -> None:
        if h2d:
            self.h2d = torch.from_numpy(flat)
            self.h2d_offsets = torch.from_numpy(offsets)
            self.h2d_descriptors = int(offsets[-1])
        else:
            self.d2h = torch.from_numpy(flat)
            self.d2h_offsets = torch.from_numpy(offsets)
            self.d2h_descriptors = int(offsets[-1])
