"""The inputs of the V4.1 indexer backends, including the selection buffers they fill."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Protocol, Tuple, TypeVar

import msgspec
import torch

from sglang.srt.utils.common import ceil_align, ceil_div
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
    from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata


def get_tail_row_indices(
    full_rows_per_request: List[int],
    tail_rows_per_request: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Row indices of each request's tail, copied without a host sync."""
    rows, start = [], 0
    for n, t in zip(full_rows_per_request, tail_rows_per_request):
        rows.extend(range(start + n - t, start + n))
        start += n
    return async_h2d(rows, dtype=torch.int64, device=device)


class CandidateMetadata:
    def tail(self, rows_per_request: List[int]) -> CandidateMetadata:
        raise NotImplementedError(f"{type(self).__name__} is not a prefill publish")


class RowShard(msgspec.Struct, frozen=True, kw_only=True):
    """This rank's share of a prefill chunk's query rows across a group whose
    ranks all hold the same rows.

    Each rank scores a contiguous share instead of scoring every row, then
    all-gathers the selections. Rows are mathematically independent, but bf16
    logits can vary with the kernel's row count and change picks near the
    selection floor; alignment alone does not imply bitwise parity."""

    group: GroupCoordinator
    rank: int
    world: int
    # The score kernel groups 128 // heads consecutive rows into one MMA tile;
    # aligned shares keep every tile's row set the same as unsharded.
    row_align: int

    def rows_per_rank(self, num_rows: int) -> int:
        return ceil_align(ceil_div(num_rows, self.world), self.row_align)

    def local_rows(self, num_rows: int) -> slice:
        per = self.rows_per_rank(num_rows)
        start = min(self.rank * per, num_rows)
        return slice(start, min(start + per, num_rows))

    def gather(self, local: torch.Tensor, num_rows: int) -> torch.Tensor:
        """``[num_rows, ...]`` from every rank's ``[rows_per_rank, ...]`` share;
        the last share's padding rows fall past ``num_rows`` and are dropped."""
        gathered = local.new_empty((self.world * local.shape[0], *local.shape[1:]))
        self.group.all_gather_into_tensor(gathered, local.contiguous())
        return gathered[:num_rows]


def shard_row_buffers(
    shard: Optional[RowShard], num_rows: int, outputs: List[Optional[torch.Tensor]]
) -> List[Optional[torch.Tensor]]:
    """What a backend writes its rows into: the outputs themselves without a
    shard, else a ``-1`` filled ``[rows_per_rank, ...]`` buffer per output."""
    if shard is None:
        return outputs
    per = shard.rows_per_rank(num_rows)
    return [
        None if out is None else out.new_full((per, *out.shape[1:]), -1)
        for out in outputs
    ]


def gather_row_buffers(
    shard: Optional[RowShard],
    num_rows: int,
    outputs: List[Optional[torch.Tensor]],
    buffers: List[Optional[torch.Tensor]],
) -> None:
    """Every rank's ``shard_row_buffers`` rows into ``outputs[:num_rows]``."""
    if shard is None:
        return
    for out, buf in zip(outputs, buffers):
        if out is not None:
            out[:num_rows].copy_(shard.gather(buf, num_rows))


def request_row_segments(
    rows_per_request: List[int], rows: slice
) -> Iterator[Tuple[int, int, int]]:
    """``(request, start, end)`` for each request's run of rows inside ``rows``
    (a step-1 slice of the flattened rows), in row order."""
    start = 0
    for request, count in enumerate(rows_per_request):
        lo, hi = max(start, rows.start), min(start + count, rows.stop)
        if lo < hi:
            yield request, lo, hi
        start += count


class PrefillInputs(msgspec.Struct, frozen=True, kw_only=True):
    """An eager extend: the backend projects the queries and gathers the index K."""

    indexer: DeepseekV41Indexer
    layer_id: int
    compress_ratio: int
    freqs_cis: torch.Tensor
    x: torch.Tensor  # [rows, hidden] bf16
    q_lora: torch.Tensor  # [rows, q_lora_rank]
    positions: torch.Tensor  # [rows] absolute position of each row

    # [rows] req_to_token row of each query row; None under prefill CP, where a
    # rank's rows are an interleaved subset of the batch's.
    req_rows: Optional[torch.Tensor]
    req_pool_indices: torch.Tensor  # [requests] req_to_token row of each request
    # [columns] int64 index-K pool slot of each flattened-K column, from
    # scoring.prefill_k_slots; gathered once with a non-speculative extend's
    # metadata, per layer otherwise.
    k_slots: torch.Tensor
    # ratio -> scoring.PrefillIndexPlan, filled by the first layer of each ratio and
    # reused by the rest of the forward; None when the metadata has no snapshot, so
    # every layer builds its own.
    index_plans: Optional[Dict[int, object]]
    # [rows, pages] int32 at the KV page size; the index-K pool pages it with
    # expand_index_page_table.
    kv_page_table: torch.Tensor
    # Visible full-length context of each request at its newest row, and the
    # query rows of each request in row order.
    seq_lens_cpu: Optional[List[int]]
    rows_per_request: Optional[List[int]]
    rows_per_request_device: Optional[torch.Tensor]

    # The selection, unordered, -1 padded: [rows, topk] int32 request-local
    # compressed positions, and the same picks as index-K pool slots, which is
    # None when this forward's attention reads only the positions (sparse prefill).
    out_raw_indices: torch.Tensor
    out_page_indices: Optional[torch.Tensor]

    # Set when this rank scores only its share of the dense rows; backends
    # without a sharded path ignore it and score every row.
    row_shard: Optional[RowShard] = None

    def reset_outputs(self) -> None:
        self.out_raw_indices.fill_(-1)
        if self.out_page_indices is not None:
            self.out_page_indices.fill_(-1)


class DecodeInputs(msgspec.Struct, frozen=True, kw_only=True):
    """Decode (one row per request) or verify (one row per draft token)."""

    indexer: DeepseekV41Indexer
    layer_id: int
    compress_ratio: int
    freqs_cis: torch.Tensor
    x: torch.Tensor  # [rows, hidden] bf16
    q_lora: torch.Tensor  # [rows, q_lora_rank]
    positions: torch.Tensor  # [rows] absolute position of each row
    req_rows: torch.Tensor  # [rows] req_to_token row of each query row
    paged_metadata: PagedIndexerMetadata
    is_verify: bool

    # [rows, topk] int32 index-K pool slots of the selection, unordered, -1 padded.
    out_page_indices: torch.Tensor
    # (q_fp4, q_sf, weights) of `index_q_and_weights`, when the caller projected
    # them ahead of the scoring; None projects them at the scoring.
    index_q: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def reset_outputs(self) -> None:
        self.out_page_indices.fill_(-1)


class CapturedPrefillInputs(msgspec.Struct, frozen=True, kw_only=True):
    """An extend under the prefill graph: projected queries, paged index K."""

    indexer: DeepseekV41Indexer
    layer_id: int
    q: torch.Tensor  # [rows, heads, 128] bf16, roped
    weights: torch.Tensor  # [rows, heads] bf16 head weights
    index_page_size: int  # index-K pool page size at this ratio
    # The selection as pool slots and as request-local compressed positions.
    out_page_indices: torch.Tensor
    out_raw_indices: torch.Tensor


Metadata = TypeVar("Metadata", bound=CandidateMetadata)


class PrefillCandidates(Protocol[Metadata]):
    """The attention backend keeps a publish alive and hands it back unread."""

    def publish_prefill(self, inputs: PrefillInputs) -> Optional[Metadata]: ...

    def consume_prefill(
        self, inputs: PrefillInputs, published: Optional[Metadata]
    ) -> None: ...


class DecodeCandidates(Protocol[Metadata]):
    def publish_decode(self, inputs: DecodeInputs) -> Optional[Metadata]: ...

    def consume_decode(
        self, inputs: DecodeInputs, published: Optional[Metadata]
    ) -> None: ...
