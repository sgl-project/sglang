"""The inputs of the V4.1 indexer backends, including the selection buffers they fill."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Protocol, Tuple, TypeVar

import msgspec
import torch

from sglang.srt.environ import envs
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
    # every layer builds its own. The SM90 path keeps its per-ratio layouts under
    # ("sm90_...", ratio) keys.
    index_plans: Optional[Dict[object, object]]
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
    # Set when the rows are rows [row_offset, row_offset + rows) of the batch, the
    # ones this rank attends under the SM90 head<->row all-to-all; the per-row
    # tables of paged_metadata still cover the whole batch.
    row_offset: Optional[int] = None

    # Optional existing SM90 projections (post-RoPE Q, scaled head weights).
    projected: Optional[tuple[Optional[torch.Tensor], torch.Tensor]] = None
    # Optional per-step cache of gathered freqs_cis[positions] shared across layers
    # on the same step when any caller still needs materialized per-token freqs.
    gathered_freqs_cache: Optional[Dict[tuple[int, int, int], torch.Tensor]] = None

    def gathered_freqs(self) -> torch.Tensor:
        """Return ``self.freqs_cis[self.positions]``, reusing the per-step cache
        when ``gathered_freqs_cache`` is attached (stream-keyed for CUDA safety)."""
        if self.gathered_freqs_cache is None:
            return self.freqs_cis[self.positions]
        if self.freqs_cis.is_cuda:
            cur_stream = torch.cuda.current_stream()
            stream_id = int(getattr(cur_stream, "cuda_stream", id(cur_stream)))
        else:
            stream_id = 0
        key = (id(self.freqs_cis), id(self.positions), stream_id)
        cached = self.gathered_freqs_cache.get(key)
        if cached is None:
            cached = self.freqs_cis[self.positions]
            self.gathered_freqs_cache[key] = cached
        return cached

    def _project_queries(self) -> torch.Tensor:
        if envs.SGLANG_OPT_DSV41_INDEXER_PRESCORE_HOIST.get():
            return self.indexer.queries(
                self.q_lora, self.freqs_cis, positions=self.positions
            )
        return self.indexer.queries(self.q_lora, self.freqs_cis[self.positions])

    def project_on_stream(
        self, producer: torch.cuda.Stream, projector: torch.cuda.Stream
    ) -> DecodeInputs:
        # Small head weights use tiny_gemm_bf16. A merged WQ-B result only
        # needs RoPE. Both kernels own their outputs and share no GEMM scratch.
        if not 0 < self.x.shape[0] <= self.indexer.weights_proj_small_max_m:
            return self
        scorer = torch.cuda.current_stream()
        projector.wait_stream(producer)
        with torch.cuda.stream(projector):
            weights = self.indexer.head_weights(self.x)
            q = None
            if self.indexer.has_projected_queries(self.q_lora):
                q = self._project_queries()
        scorer.wait_stream(projector)
        # The scorer consumes tensors allocated on the projector's stream, and the
        # caller drops them before _forward_prepare joins the scorer into the producer.
        # Eager: record their use before later projections can recycle those blocks.
        # Captured with the native allocator: a freed block is reused only by the
        # projector's next fork, which follows that join, so recording would only pin
        # the blocks in the graph pool until capture ends. cudaMallocAsync frees
        # stream-ordered at the drop; only a recorded use orders the free after the read.
        if not (
            torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_allocator_backend() == "native"
        ):
            weights.record_stream(scorer)
            if q is not None:
                q.record_stream(scorer)
        return msgspec.structs.replace(self, projected=(q, weights))

    def queries_and_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.projected is None:
            q = self._project_queries()
            return q, self.indexer.head_weights(self.x)
        q, weights = self.projected
        if q is None:
            q = self._project_queries()
        return q, weights

    def reset_outputs(self) -> None:
        self.out_page_indices.fill_(-1)

    def batch_rows(self, table: torch.Tensor, rows: int) -> torch.Tensor:
        """The rows of a per-batch-row table that the first ``rows`` of these
        inputs are."""
        start = self.row_offset or 0
        return table[start : start + rows]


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
