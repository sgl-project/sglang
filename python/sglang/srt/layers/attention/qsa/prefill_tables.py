"""Row and group tables of a QSA prefill, built from the request lengths the host has.

They are the same in every layer, so one host-to-device copy a forward replaces the small
launches that derive them on the device, most of them once a layer.
"""

from __future__ import annotations

from typing import Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.utils.device import is_pin_memory_available


class QSAPrefillTables(msgspec.Struct, frozen=True):
    """N requests, T new tokens (query rows), G groups that the new tokens complete."""

    cu_seqlens: torch.Tensor  # [N + 1] int32, query rows
    compressed_cu_seqlens: torch.Tensor  # [N + 1] int32, packed compressed keys
    token_to_batch_idx: torch.Tensor  # [T] int32
    row_sequence_lengths: torch.Tensor  # [T] int32
    # Compressed keys a query row sees: [row_starts, row_starts + row_lengths).
    row_starts: torch.Tensor  # [T] int32
    row_ends: torch.Tensor  # [T] int32
    row_lengths: torch.Tensor  # [T] int32
    group_locs: torch.Tensor  # [G, ratio] int32, query rows of a group's members
    write_locs: torch.Tensor  # [G] int32, compressed-cache slots
    group_end_positions: torch.Tensor  # [G] int64, in the request
    group_sequence_ids: torch.Tensor  # [G] int64
    member_rows: torch.Tensor  # [G] int64, query row of a group's first member
    pending_ring_slots: torch.Tensor  # [T] int64, as build_pending_ring_slots


def _upload(arrays: Sequence[np.ndarray], device: torch.device) -> list[torch.Tensor]:
    """Same-dtype arrays in one asynchronous copy. The pinned block of the caching host
    allocator is not reused before the copy completes."""
    packed = torch.from_numpy(np.concatenate([a.ravel() for a in arrays]))
    if is_pin_memory_available(device):
        packed = packed.pin_memory()
    parts = packed.to(device, non_blocking=True).split([a.size for a in arrays])
    return [part.view(a.shape) for part, a in zip(parts, arrays)]


def build_qsa_prefill_tables(
    *,
    sequence_lengths: Sequence[int],
    extend_lengths: Sequence[int],
    req_pool_indices: torch.Tensor,
    token_slot_table: torch.Tensor,
    compress_ratio: int,
    ring_size: int,
) -> QSAPrefillTables:
    """Tables of requests that extend their cached prefix to ``sequence_lengths`` by
    ``extend_lengths`` tokens each, packed in order."""
    ratio = compress_ratio
    lengths = np.asarray(sequence_lengths, dtype=np.int64)
    extends = np.asarray(extend_lengths, dtype=np.int64)
    prefixes = lengths - extends
    if (prefixes % ratio).any():
        # A cached prefix is page-granular and a page holds whole groups; otherwise a
        # shared group would be left half-written.
        raise ValueError(f"QSA prefix is not aligned to {ratio} tokens: {prefixes}")
    if lengths.max(initial=0) > token_slot_table.shape[1]:
        raise ValueError("QSA token-slot table is narrower than the longest request")

    blocks = lengths // ratio
    cu_seqlens = np.concatenate(([0], np.cumsum(extends)))
    compressed_cu_seqlens = np.concatenate(([0], np.cumsum(blocks)))
    rows = np.repeat(np.arange(lengths.size), extends)
    positions = np.arange(cu_seqlens[-1]) + (prefixes - cu_seqlens[:-1])[rows]
    row_starts = compressed_cu_seqlens[rows]
    row_lengths = np.minimum((positions + 1) // ratio, blocks[rows])

    # The groups that end within the new tokens.
    first_blocks = prefixes // ratio
    counts = blocks - first_blocks
    group_rows = np.repeat(np.arange(lengths.size), counts)
    group_blocks = np.arange(counts.sum()) + np.repeat(
        first_blocks - (np.cumsum(counts) - counts), counts
    )
    member_rows = cu_seqlens[group_rows] + group_blocks * ratio - prefixes[group_rows]
    # Tokens past a request's last whole group wait in its pending ring; the others go to
    # the rows [0, ring_size), which no request owns.
    ring_offsets = positions % ring_size
    pending = positions >= blocks[rows] * ratio

    int32_tables = _upload(
        [
            a.astype(np.int32)
            for a in (
                cu_seqlens,
                compressed_cu_seqlens,
                rows,
                lengths[rows],
                row_starts,
                row_starts + row_lengths,
                row_lengths,
                member_rows[:, None] + np.arange(ratio),
            )
        ],
        token_slot_table.device,
    )
    (
        group_slots,
        group_end_positions,
        group_sequence_ids,
        member_rows,
        ring_offsets,
        ring_strides,
    ) = _upload(
        [
            group_rows * token_slot_table.shape[1] + group_blocks * ratio,
            group_blocks * ratio + ratio - 1,
            group_rows,
            member_rows,
            ring_offsets,
            pending * ring_size,
        ],
        token_slot_table.device,
    )
    return QSAPrefillTables(
        *int32_tables,
        write_locs=token_slot_table.take(group_slots) // ratio,
        group_end_positions=group_end_positions,
        group_sequence_ids=group_sequence_ids,
        member_rows=member_rows,
        pending_ring_slots=torch.addcmul(
            ring_offsets,
            req_pool_indices.long().index_select(0, int32_tables[2]),
            ring_strides,
        ),
    )
