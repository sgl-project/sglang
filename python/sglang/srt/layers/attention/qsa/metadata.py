"""Metadata owned by the simple QSA implementation.

QSA intentionally does not inherit the NSA metadata abstraction. This module
contains only fields and transforms consumed by the indexer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch

from sglang.srt.utils import is_sm103, is_sm107
from sglang.srt.layers.attention.qsa.kernel import (
    gather_qsa_compressed_keys,
    qsa_fast_topk,
)

# GB300 / Rubin prefill: (metadata, positions key, row inputs) of the last prefill, shared by
# the forward's layers; metadata objects are per forward.
_PREFILL_ROW_INPUTS: list = [None]


def build_qsa_row_ranges(
    sequence_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    query_sequence_ids: torch.Tensor,
    compress_ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed compressed-key ranges for prefill scoring."""

    sequence_lengths = sequence_lengths.to(dtype=torch.int32)
    compressed_lengths = torch.div(
        sequence_lengths, compress_ratio, rounding_mode="floor"
    )
    compressed_cu_seqlens = torch.nn.functional.pad(
        compressed_lengths.cumsum(0), (1, 0)
    ).to(torch.int32)
    query_sequence_ids = query_sequence_ids.to(
        device=sequence_lengths.device, dtype=torch.long
    )
    row_starts = compressed_cu_seqlens.index_select(0, query_sequence_ids)
    visible_blocks = torch.div(
        query_positions.to(device=sequence_lengths.device, dtype=torch.int32) + 1,
        compress_ratio,
        rounding_mode="floor",
    )
    max_blocks = compressed_lengths.index_select(0, query_sequence_ids)
    row_ends = row_starts + torch.minimum(visible_blocks, max_blocks)
    return row_starts, row_ends, compressed_cu_seqlens


class QSAIndexerMetadata(msgspec.Struct, frozen=True):
    """All per-forward metadata consumed specifically by ``QSAIndexer``.

    Row layout contract:

    - ``sequence_lengths``/``token_slot_table`` carry one row per *sequence*
      for extend modes and one row per *query token* for the paged modes
      (decode, target_verify, draft_extend).
    - ``token_to_batch_idx`` maps every query/token row handled by the indexer
      onto a row of ``sequence_lengths``/``token_slot_table``; DP attention
      token padding adds physical rows beyond this mapping, never inside it.
      For CP extend, it covers the global packed *new* tokens used by the
      compression write plan. Query selection uses a zigzag-sharded copy;
      cached prefix tokens are K/V context, not rows in this mapping.
    - For the paged modes the mapping is the identity
      (``arange(num_query_rows)``), so page-table/MQA inputs built per
      ``sequence_lengths`` row line up with per-query sparse-attention rows.
    """

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    out_cache_loc: torch.Tensor
    token_to_kv_pool: object
    compress_ratio: int
    block_topk: int
    req_pool_indices: Optional[torch.Tensor] = None
    # Parallel per-group arrays for the groups compressed this forward:
    # slot, sequence-local group-end position, and owning metadata row.
    # The first member's token row in this forward's packed tensors is extend only,
    # where group-aligned chunks keep every member in-chunk; None on paged forwards.
    write_locs: Optional[torch.Tensor] = None
    compress_group_positions: Optional[torch.Tensor] = None
    compress_sequence_ids: Optional[torch.Tensor] = None
    compress_member_rows: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    graph_write_locs: Optional[torch.Tensor] = None
    graph_compressed_page_table: Optional[torch.Tensor] = None
    graph_compressed_lengths: Optional[torch.Tensor] = None
    graph_prefix_lengths: Optional[torch.Tensor] = None
    decode_page_table: Optional[torch.Tensor] = None
    decode_lengths: Optional[torch.Tensor] = None
    decode_logical_positions: Optional[torch.Tensor] = None
    pending_ring_slots: Optional[torch.Tensor] = None
    compress_group_ring_locs: Optional[torch.Tensor] = None
    extend_rope_matrix: Optional[torch.Tensor] = None
    graph_ring_group_locs: Optional[torch.Tensor] = None
    defer_block_expansion: bool = False
    # Host copy of the extend sequence_lengths; lets prefill MQA skip a device sync.
    prefill_sequence_lengths_cpu: Optional[Tuple[int, ...]] = None

    def get_seqlens_int32(self) -> torch.Tensor:
        return self.sequence_lengths.to(torch.int32)

    def get_token_slot_table(self) -> torch.Tensor:
        return self.token_slot_table

    def get_seqlens_expanded(self) -> torch.Tensor:
        return self.get_seqlens_int32().index_select(
            0, self.get_token_to_batch_idx().long()
        )

    def get_token_to_batch_idx(self) -> torch.Tensor:
        return self.token_to_batch_idx

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        row_starts: Optional[torch.Tensor] = None,
        row_ends: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk != self.block_topk:
            raise ValueError(
                f"QSA compressed top-k must be {self.block_topk}, got {topk}"
            )
        if row_starts is None or row_ends is None:
            raise ValueError("QSA top-k transform requires row_starts and row_ends")
        return qsa_fast_topk(logits, row_starts, row_ends, topk=self.block_topk)

    def prefill_max_row_keys(self, host_sequence_lengths=None) -> Optional[int]:
        """Longest request's compressed-block count, from host lengths: the width
        of request-relative prefill logits. Uses the prefill length tuple when set,
        else ``host_sequence_lengths`` (the scheduler's ``seq_lens_cpu``; padding
        entries only raise the bound). None when neither exists: reading the
        device lengths would sync the host."""
        lengths = self.prefill_sequence_lengths_cpu
        if lengths is None:
            lengths = host_sequence_lengths
        if lengths is None or len(lengths) == 0:
            return None
        if isinstance(lengths, torch.Tensor):
            return int(lengths.max()) // self.compress_ratio
        return max(int(length) for length in lengths) // self.compress_ratio

    def get_prefill_mqa_inputs(
        self,
        layer_id: int,
        positions: torch.Tensor,
        query_sequence_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather packed compressed K and ragged ranges for prefill MQA.

        ``query_sequence_ids`` overrides ``token_to_batch_idx`` for callers that
        score a subset of the batch's rows (prefill CP: this rank's zigzag rows);
        ``positions`` must then be those rows' logical positions."""

        meta_cache = is_sm103() or is_sm107()
        if query_sequence_ids is None and not self.is_cuda_graph and meta_cache:
            # Only the key gather reads the layer: one forward's layers share the rest.
            key = (positions.data_ptr(), positions.numel())
            cached = _PREFILL_ROW_INPUTS[0]
            if cached is None or cached[0] is not self or cached[1] != key:
                cached = (self, key, self._prefill_row_inputs(positions, None))
                _PREFILL_ROW_INPUTS[0] = cached
            row_inputs = cached[2]
        else:
            row_inputs = self._prefill_row_inputs(positions, query_sequence_ids)
        sequence_lengths, complete_blocks, row_starts, row_ends, compressed_cu_seqlens = (
            row_inputs
        )
        compressed_keys = gather_qsa_compressed_keys(
            self.token_to_kv_pool.get_qsa_compressed_k_buffer(layer_id),
            self.token_slot_table,
            compressed_cu_seqlens,
            sum(complete_blocks),
            max(complete_blocks, default=0),
            self.compress_ratio,
        )
        return compressed_keys, row_starts, row_ends, sequence_lengths

    def _prefill_row_inputs(self, positions, query_sequence_ids):
        sequence_lengths = self.sequence_lengths.to(torch.int32)
        sequence_lengths_list = self.prefill_sequence_lengths_cpu
        if sequence_lengths_list is None:
            sequence_lengths_list = sequence_lengths.tolist()
        ratio = self.compress_ratio
        complete_blocks = [int(length) // ratio for length in sequence_lengths_list]
        if query_sequence_ids is None:
            query_sequence_ids = self.token_to_batch_idx
        num_valid_tokens = query_sequence_ids.numel()
        if positions.numel() < num_valid_tokens:
            raise ValueError(
                "QSA prefill positions are shorter than the request mapping: "
                f"positions={positions.numel()}, mapping={num_valid_tokens}"
            )
        positions = positions[:num_valid_tokens]
        row_starts, row_ends, compressed_cu_seqlens = build_qsa_row_ranges(
            sequence_lengths,
            positions.to(sequence_lengths.device),
            query_sequence_ids.to(sequence_lengths.device),
            ratio,
        )
        return sequence_lengths, complete_blocks, row_starts, row_ends, compressed_cu_seqlens

    def get_decode_mqa_inputs(
        self, layer_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Paged compressed-K cache inputs for decode MQA, one row per query row."""

        pool = self.token_to_kv_pool
        num_rows = self.sequence_lengths.numel()
        if self.token_slot_table.shape[0] != num_rows:
            raise ValueError(
                "QSA decode page-table rows must match the per-query sequence "
                f"lengths: table_rows={self.token_slot_table.shape[0]}, "
                f"rows={num_rows}"
            )
        compressed_cache = pool.get_qsa_compressed_k_buffer(layer_id).reshape(
            -1,
            pool.qsa_compressed_page_size,
            pool.qsa_index_kv_heads,
            pool.qsa_index_head_dim,
        )
        if self.is_cuda_graph:
            if (
                self.graph_compressed_page_table is None
                or self.graph_compressed_lengths is None
            ):
                raise RuntimeError("QSA CUDA graph decode metadata is incomplete")
            return (
                compressed_cache,
                self.graph_compressed_page_table,
                self.graph_compressed_lengths,
                self.graph_compressed_page_table.shape[1]
                * pool.qsa_compressed_page_size,
            )
        if self.decode_page_table is not None and self.decode_lengths is not None:
            return (
                compressed_cache,
                self.decode_page_table,
                self.decode_lengths,
                self.decode_page_table.shape[1] * pool.qsa_compressed_page_size,
            )
        compressed_page_table, compressed_lengths = compressed_decode_view(
            compressed_page_size=pool.qsa_compressed_page_size,
            compress_ratio=self.compress_ratio,
            sequence_lengths=self.sequence_lengths,
            token_slot_table=self.token_slot_table,
        )
        return (
            compressed_cache,
            compressed_page_table,
            compressed_lengths,
            compressed_page_table.shape[1] * pool.qsa_compressed_page_size,
        )


def pending_ring_rows(compress_ratio: int) -> int:
    """Pending-ring rows per request slot. A paged forward of T rows that completes a group at
    row j writes T - 1 - j later rows; a ring of ratio * groups >= T + ratio - 1 rows keeps them off
    the group's older members. SM107 keeps two groups (MTP verify, T = 4); other devices one."""
    return compress_ratio * (2 if is_sm107() else 1)


def build_pending_ring_slots(
    *,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
    is_extend: bool,
) -> torch.Tensor:
    """Pending-ring slot ``req_pool_idx * ring + position % ring`` per token, with
    ``ring = pending_ring_rows(ratio)``. On extend, tokens before the pending tail dump
    into rows [0, ring), which no request owns (request slot 0 is never allocated);
    CUDA-graph safe."""
    ring = pending_ring_rows(compress_ratio)
    rows = token_to_batch_idx.long()[: logical_positions.numel()]
    requests = req_pool_indices.long()[rows]
    positions = logical_positions.long()
    slots = requests * ring + positions % ring
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        slots = torch.where(pending, slots, positions % ring)
    return slots


def build_group_ring_slots(
    *,
    req_pool_indices: torch.Tensor,
    group_end_positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Ring slots of a planned group's members, oldest first."""
    requests = req_pool_indices.long()[sequence_ids]
    offsets = torch.arange(
        compress_ratio - 1,
        -1,
        -1,
        device=group_end_positions.device,
        dtype=torch.long,
    )
    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)
    ring = pending_ring_rows(compress_ratio)
    return requests[:, None] * ring + positions % ring


def build_rope_position_matrix(
    rope_positions: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """This forward's RoPE coordinates as the [tokens, 3] layout the fused
    compress kernel reads."""
    if rope_positions.ndim == 1:
        return (
            rope_positions[:num_tokens].long().unsqueeze(1).expand(-1, 3)
        ).contiguous()
    return rope_positions[:, :num_tokens].long().transpose(0, 1).contiguous()


def compressed_decode_view(
    *,
    compressed_page_size: int,
    compress_ratio: int,
    sequence_lengths: torch.Tensor,
    token_slot_table: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compressed page table and lengths for decode MQA.

    Page-table entries are full-KV page ids read off the page-aligned
    token-slot rows; the scoring kernel converts them to compressed
    slots as page_id * compressed_page_size + block_in_page. Entries
    past a row's compressed length are stale-but-unread (bounded by
    compressed_lengths); clamp keeps them non-negative.
    """
    full_page = compressed_page_size * compress_ratio
    compressed_lengths = torch.div(
        sequence_lengths.to(torch.int32),
        compress_ratio,
        rounding_mode="floor",
    )
    compressed_page_table = (
        (token_slot_table[:, ::full_page].long() // full_page)
        .clamp_min(0)
        .to(torch.int32)
    )
    return compressed_page_table, compressed_lengths


__all__ = [
    "QSAIndexerMetadata",
    "build_qsa_row_ranges",
    "build_pending_ring_slots",
    "build_group_ring_slots",
    "pending_ring_rows",
    "build_rope_position_matrix",
    "compressed_decode_view",
]
