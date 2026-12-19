"""The candidate scheme carried by a DeepGEMM sparse table (SM100): a source
publishes its blocks with the schedule ``fp8_fp4_paged_sparse_mqa_logits`` needs,
a consumer scores only those blocks out of the index-K pool."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    candidate_row_lens,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import (
    CANDIDATE_BLOCK_SIZE,
    build_sparse_indexer_schedule,
    sort_candidate_blocks,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_fp4_paged_mqa_logits,
    sparse_logits,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    is_indexer_amax_topk_enabled,
    publish_identity_candidate_blocks_bf16,
    topk_and_publish_bf16_from_amax8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
from sglang.srt.utils.device import async_h2d

from .scoring import (
    DeepGEMMDecodeData,
    DeepGEMMPrefillData,
    get_deep_gemm_decode_data,
    get_deep_gemm_prefill_data,
    get_index_k_cache,
    quantize_index_q,
    score_tiles,
)
from .types import (
    CandidateMetadata,
    CapturedPrefillInputs,
    DecodeInputs,
    PrefillInputs,
    RowShard,
    get_tail_row_indices,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector


class _SparseTable(CandidateMetadata, msgspec.Struct):
    # [rows, topk_blocks] int32: ascending logical block ids, valid for the first
    # min(topk_blocks, ceil(seq_len / 8)) entries of a row; DeepGEMM reads only those
    blocks: torch.Tensor
    # DeepGEMM's schedule metadata (uint8) for them
    schedule: torch.Tensor
    # [rows, topk_blocks] int32: the same blocks as pool slots / 8; column j of the
    # sparse row maps to slot phys_blocks[b, j // 8] * 8 + j % 8
    phys_blocks: torch.Tensor
    # [rows] int32: length of each row of the sparse logits: the published blocks
    # laid out block by block, the newest possibly partial (`candidate_row_lens`)
    valid_lens: torch.Tensor
    # recorded on the stream that built the fields above once they are complete
    ready: torch.cuda.Event


class _SparsePrefillTable(_SparseTable):
    """The inputs stay attached so the late-layer tail can rebuild the table for
    its rows: the DeepGEMM schedule is per row set, it cannot be sliced."""

    compress_lens: torch.Tensor  # [rows] int32
    page_table: torch.Tensor  # [rows, index pages] int32
    request_ids: torch.Tensor  # [rows] int32 row-pair ids, see _row_pair_ids
    q_dtype: torch.dtype
    page_size: int  # index-K pool page size (slots)
    # rows of each request, in row order; None for rows gathered without them
    rows_per_request: Optional[List[int]]

    def tail(self, rows_per_request: List[int]) -> _SparsePrefillTable:
        assert self.rows_per_request is not None, (
            "a table of gathered rows has no requests"
        )
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        return self.gather_rows(rows, rows_per_request)

    def gather_rows(
        self, rows: torch.Tensor, rows_per_request: Optional[List[int]] = None
    ) -> _SparsePrefillTable:
        """The table restricted to ``rows``: a gather, graph-safe for a persistent
        index buffer."""
        compress_lens = self.compress_lens[rows].contiguous()
        _, valid_lens = candidate_row_lens(compress_lens, self.blocks.shape[1])
        return _build_prefill_table(
            blocks=self.blocks[rows].contiguous(),
            compress_lens=compress_lens,
            page_table=self.page_table[rows].contiguous(),
            page_size=self.page_size,
            request_ids=self.request_ids[rows].contiguous(),
            rows_per_request=rows_per_request,
            q_dtype=self.q_dtype,
            valid_lens=valid_lens,
        )


class SparseTableBackend:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        page_size: int,
        candidate_topk_blocks: int,
        candidate_block_size: int,
        selector: TopKSelector,
    ) -> None:
        assert candidate_block_size == CANDIDATE_BLOCK_SIZE
        self.token_to_kv_pool = token_to_kv_pool
        self.page_size = page_size
        self.topk_blocks = candidate_topk_blocks
        self.selector = selector
        self.alt_stream = torch.cuda.Stream() if selector.can_overlap_streams else None
        self._cached_row_ids: Optional[torch.Tensor] = None
        # captured graphs keep reading the buffers they saw
        self._retired_cached_row_ids: list = []
        # per layer, newest first; graphs captured on older ones keep reading them
        self._graph_tables: dict = {}

    def publish_prefill(self, inputs: PrefillInputs):
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return None
        index_page_size = self.token_to_kv_pool.get_index_k_page_size(
            inputs.compress_ratio
        )
        table = publish_prefill_table(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            index_page_table=expand_index_page_table(
                inputs.kv_page_table[: data.num_rows],
                full_page_size=self.page_size,
                compress_ratio=inputs.compress_ratio,
                index_page_size=index_page_size,
            ).contiguous(),
            index_page_size=index_page_size,
            topk_blocks=self.topk_blocks,
            out_positions=inputs.out_raw_indices[: data.num_rows],
            selector=self.selector,
            row_shard=inputs.row_shard,
        )
        data.write_page_indices(inputs)
        return table

    def consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[_SparsePrefillTable],
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert published is not None
        select_prefill_table(
            table=published,
            data=data,
            k_cache=get_index_k_cache(
                token_to_kv_pool=self.token_to_kv_pool,
                layer_id=inputs.layer_id,
                page_size=self.token_to_kv_pool.get_index_k_page_size(
                    inputs.compress_ratio
                ),
            ),
            out_positions=inputs.out_raw_indices[: data.num_rows],
            selector=self.selector,
        )
        data.write_page_indices(inputs)

    def consume_prefill_captured(
        self, inputs: CapturedPrefillInputs, published: Optional[_SparseTable]
    ) -> None:
        """A consumer under the prefill CUDA graph: sparse scores of the published
        blocks, top-k as pool slots and as compressed positions."""
        assert published is not None, (
            "prefill graph candidate table missing: the candidate source layer "
            "must run under the same graph before its consumers"
        )
        indexer = inputs.indexer
        q_fp4, q_sf = quantize_index_q(inputs.q)
        rows = q_fp4.shape[0]
        k_cache = get_index_k_cache(
            token_to_kv_pool=self.token_to_kv_pool,
            layer_id=inputs.layer_id,
            page_size=inputs.index_page_size,
        )
        logits = _prefill_table_logits(published, q_fp4, q_sf, inputs.weights, k_cache)
        topk = min(indexer.index_topk, published.blocks.shape[1] * CANDIDATE_BLOCK_SIZE)
        targets = [(published.blocks, inputs.out_raw_indices[:rows, :topk])]
        if inputs.out_page_indices is not None:
            targets.append(
                (published.phys_blocks, inputs.out_page_indices[:rows, :topk])
            )
        # The selector writes contiguous rows; a column cut of a wider buffer is not.
        outputs = [
            (
                blocks,
                (
                    target
                    if target.is_contiguous()
                    else torch.empty(
                        target.shape, dtype=torch.int32, device=target.device
                    )
                ),
            )
            for blocks, target in targets
        ]
        self.selector.sparse(logits, published.valid_lens, outputs)
        for (_, target), (_, out) in zip(targets, outputs):
            if out is not target:
                target.copy_(out)

    def prefill_graph_table(self, layer_id: int, num_rows: int) -> Optional[tuple]:
        """The layer's newest table buffers cut to ``num_rows`` rows, or None when it
        has none yet or they are too small. Buckets share the buffers, since graphs
        replay one at a time; the schedule is not cut, as DeepGEMM reads its length
        from the header."""
        tables = self._graph_tables.get(layer_id)
        if not tables or tables[0][0].shape[0] < num_rows:
            return None
        blocks, schedule, phys_blocks, valid_lens = tables[0]
        return (
            blocks[:num_rows],
            schedule,
            phys_blocks[:num_rows],
            valid_lens[:num_rows],
        )

    def publish_prefill_graph(
        self, inputs: PrefillInputs, num_rows: int, table: Optional[tuple]
    ) -> None:
        """Writes the candidate source's table into ``table``, padded to ``num_rows``
        rows by repeating the last live row; allocates new buffers for the layer when
        ``table`` is None."""
        published = self.publish_prefill(inputs)
        assert published is not None, "candidate source published no sparse table"
        live = published.blocks.shape[0]
        rows = torch.arange(num_rows, device=published.blocks.device).clamp_max(
            live - 1
        )
        out = published.gather_rows(rows)
        fields = (out.blocks, out.schedule, out.phys_blocks, out.valid_lens)
        if table is None:
            table = tuple(torch.empty_like(t) for t in fields)
            self._graph_tables.setdefault(inputs.layer_id, []).insert(0, table)
        for buf, t in zip(table, fields, strict=True):
            assert buf.dtype == t.dtype and buf.numel() >= t.numel(), (
                (buf.dtype, buf.shape),
                (t.dtype, t.shape),
            )
            buf[: t.shape[0]].copy_(t)

    def bind_prefill_graph_table(self, tensors: tuple) -> _SparseTable:
        """Capture time: the table the captured consumers read, over the tensors the
        candidate source's break refreshes at every replay."""
        blocks, schedule, phys_blocks, valid_lens = tensors
        ready = torch.cuda.Event()
        ready.record()
        return _SparseTable(
            blocks=blocks,
            schedule=schedule,
            phys_blocks=phys_blocks,
            valid_lens=valid_lens,
            ready=ready,
        )

    def _can_use_fused_pub_base(self, metadata) -> bool:
        page_size = metadata.compressed_page_size
        return (
            self.selector.backend.is_sgl_kernel()
            and is_indexer_amax_topk_enabled()
            and envs.SGLANG_TOPK_V2_MODE.get() != 2
            and self.topk_blocks <= 2048
            and page_size >= CANDIDATE_BLOCK_SIZE
            and (page_size & (page_size - 1)) == 0
        )

    def publish_decode(self, inputs: DecodeInputs):
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        metadata = inputs.paged_metadata
        seq_lens = metadata.compressed_seq_lens.reshape(-1)
        if isinstance(metadata.deep_gemm_metadata, list):
            return self._publish_decode_chunked(inputs, data, seq_lens)
        q, lens, table, indices = data.paged_logits_args(metadata)
        max_len = metadata.max_compressed_seq_len
        topk = inputs.out_page_indices.shape[1]
        logits = deep_gemm_fp4_paged_mqa_logits(
            q,
            data.k_cache,
            data.weights,
            lens,
            table,
            metadata.deep_gemm_metadata,
            max_len,
            indices=indices,
            use_bq6=metadata.use_bq6_mqa,
        )

        can_pub = (
            self._can_use_fused_pub_base(metadata)
            and logits.dtype == torch.bfloat16
            and logits.stride(0) % 8 == 0
            and logits.stride(1) == 1
        )
        use_fused_amax8 = (
            can_pub
            and 16384 < max_len <= 262144
            and 0 < topk <= 2048
        )
        use_fused_identity_pub = (
            can_pub and max_len <= self.topk_blocks * CANDIDATE_BLOCK_SIZE
        )

        alt_stream = self.alt_stream
        if use_fused_amax8:
            blocks, phys_blocks, row_valid_lens = topk_and_publish_bf16_from_amax8(
                logits,
                seq_lens,
                metadata.page_table,
                inputs.out_page_indices,
                metadata.compressed_page_size,
                self.topk_blocks,
            )
            if alt_stream is not None:
                main_stream = torch.cuda.current_stream()
                alt_stream.wait_stream(main_stream)
                blocks.record_stream(alt_stream)
            with torch.cuda.stream(alt_stream) if alt_stream is not None else nullcontext():
                schedule = build_sparse_indexer_schedule(
                    blocks,
                    seq_lens,
                    metadata.page_table,
                    metadata.compressed_page_size,
                    data.q_fp4.dtype,
                    self._get_request_ids(inputs, data.q_fp4.shape[0], blocks.device),
                )
                if alt_stream is not None:
                    schedule.record_stream(main_stream)
                ready = torch.cuda.Event()
                ready.record(alt_stream or torch.cuda.current_stream())
                return _SparseTable(
                    blocks=blocks,
                    schedule=schedule,
                    phys_blocks=phys_blocks,
                    valid_lens=row_valid_lens,
                    ready=ready,
                )

        if alt_stream is not None:
            main_stream = torch.cuda.current_stream()
            alt_stream.wait_stream(main_stream)
            if not use_fused_identity_pub:
                # The fallback block-selection chain reads logits after the main stream moves on.
                logits.record_stream(alt_stream)

        self.selector.paged_from_metadata(logits, metadata, inputs.out_page_indices)

        with torch.cuda.stream(alt_stream) if alt_stream is not None else nullcontext():
            if use_fused_identity_pub:
                blocks, phys_blocks, row_valid_lens = (
                    publish_identity_candidate_blocks_bf16(
                        seq_lens,
                        metadata.page_table,
                        metadata.compressed_page_size,
                        self.topk_blocks,
                    )
                )
            else:
                # per row: block count for the block top-k, sparse-row length for the consumers
                nblocks, row_valid_lens = candidate_row_lens(seq_lens, self.topk_blocks)
                blocks = self.selector.amax_blocks(
                    logits, seq_lens, nblocks, self.topk_blocks
                )
                # in place: ascending, INT32_MAX padded, plus the blocks as pool slots / 8
                phys_blocks = sort_candidate_blocks(
                    blocks,
                    seq_lens,
                    metadata.page_table,
                    metadata.compressed_page_size,
                )
            schedule = build_sparse_indexer_schedule(
                blocks,
                seq_lens,
                metadata.page_table,
                metadata.compressed_page_size,
                data.q_fp4.dtype,
                self._get_request_ids(inputs, data.q_fp4.shape[0], blocks.device),
            )
            if alt_stream is not None:
                # consume_decode reads these on the main stream
                for t in (blocks, schedule, phys_blocks, row_valid_lens):
                    t.record_stream(main_stream)
            ready = torch.cuda.Event()
            ready.record(alt_stream or torch.cuda.current_stream())
            return _SparseTable(
                blocks=blocks,
                schedule=schedule,
                phys_blocks=phys_blocks,
                valid_lens=row_valid_lens,
                ready=ready,
            )

    def _publish_decode_chunked(
        self,
        inputs: DecodeInputs,
        data: DeepGEMMDecodeData,
        seq_lens: torch.Tensor,
    ) -> _SparseTable:
        """On the current stream, so each chunk's logits are released before the next."""
        metadata = inputs.paged_metadata
        max_len = metadata.max_compressed_seq_len
        topk = inputs.out_page_indices.shape[1]
        can_pub_base = self._can_use_fused_pub_base(metadata)
        block_chunks = []
        phys_block_chunks = []
        valid_len_chunks = []
        topk_plans = metadata.topk_metadata_chunks
        assert not metadata.use_topk_v2 or topk_plans is not None
        for chunk_idx, (rows, plan) in enumerate(metadata.row_chunks()):
            q, lens, table, indices = data.paged_logits_args(metadata, rows)
            chunk_seq_lens = seq_lens[rows]
            logits = deep_gemm_fp4_paged_mqa_logits(
                q,
                data.k_cache,
                data.weights[rows],
                lens,
                table,
                plan,
                max_len,
                indices=indices,
                use_bq6=metadata.use_bq6_mqa,
            )
            can_pub = (
                can_pub_base
                and logits.dtype == torch.bfloat16
                and logits.stride(0) % 8 == 0
                and logits.stride(1) == 1
            )
            use_fused_amax8 = (
                can_pub
                and 16384 < max_len <= 262144
                and 0 < topk <= 2048
            )
            use_fused_identity_pub = (
                can_pub and max_len <= self.topk_blocks * CANDIDATE_BLOCK_SIZE
            )
            if use_fused_amax8:
                blocks, phys_blocks, row_valid_lens = topk_and_publish_bf16_from_amax8(
                    logits,
                    chunk_seq_lens,
                    metadata.page_table[rows],
                    inputs.out_page_indices[rows],
                    metadata.compressed_page_size,
                    self.topk_blocks,
                )
            else:
                self.selector.paged_from_metadata(
                    logits,
                    metadata,
                    inputs.out_page_indices,
                    rows=rows,
                    plan=topk_plans[chunk_idx] if topk_plans is not None else None,
                )
                if use_fused_identity_pub:
                    blocks, phys_blocks, row_valid_lens = (
                        publish_identity_candidate_blocks_bf16(
                            chunk_seq_lens,
                            metadata.page_table[rows],
                            metadata.compressed_page_size,
                            self.topk_blocks,
                        )
                    )
                else:
                    nblocks, row_valid_lens = candidate_row_lens(
                        chunk_seq_lens, self.topk_blocks
                    )
                    blocks = self.selector.amax_blocks(
                        logits, chunk_seq_lens, nblocks, self.topk_blocks
                    )
                    phys_blocks = sort_candidate_blocks(
                        blocks,
                        chunk_seq_lens,
                        metadata.page_table[rows],
                        metadata.compressed_page_size,
                    )
            block_chunks.append(blocks)
            phys_block_chunks.append(phys_blocks)
            valid_len_chunks.append(row_valid_lens)

        blocks = torch.cat(block_chunks)
        schedule = build_sparse_indexer_schedule(
            blocks,
            seq_lens,
            metadata.page_table,
            metadata.compressed_page_size,
            data.q_fp4.dtype,
            self._get_request_ids(inputs, data.q_fp4.shape[0], blocks.device),
        )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
        return _SparseTable(
            blocks=blocks,
            schedule=schedule,
            phys_blocks=torch.cat(phys_block_chunks),
            valid_lens=torch.cat(valid_len_chunks),
            ready=ready,
        )

    def consume_decode(
        self,
        inputs: DecodeInputs,
        published: Optional[_SparseTable],
    ) -> None:
        assert published is not None
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        torch.cuda.current_stream().wait_event(published.ready)
        logits = sparse_logits(
            data.q_fp4,
            data.q_sf,
            data.k_cache,
            data.weights.to(torch.bfloat16),
            published.schedule,
            published.blocks.shape[1],
        )
        self.selector.sparse(
            logits,
            published.valid_lens,
            [(published.phys_blocks, inputs.out_page_indices)],
        )

    def _get_request_ids(self, inputs: DecodeInputs, rows: int, device: torch.device):
        if inputs.is_verify:
            return inputs.req_rows[:rows].to(torch.int32).contiguous()
        buf = self._cached_row_ids
        if buf is None or buf.numel() < rows:
            assert not torch.cuda.is_current_stream_capturing(), (
                f"row-id buffer grows to {rows} rows inside a CUDA graph capture; "
                "warm up with the largest row count first"
            )
            if buf is not None:
                self._retired_cached_row_ids.append(buf)
            size = max(8192, -(-rows // 8192) * 8192)
            buf = torch.arange(size, dtype=torch.int32, device=device)
            self._cached_row_ids = buf
        return buf[:rows]


def _build_prefill_table(
    *,
    blocks: torch.Tensor,
    compress_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    request_ids: torch.Tensor,
    rows_per_request: Optional[List[int]],
    q_dtype: torch.dtype,
    valid_lens: torch.Tensor,
) -> _SparsePrefillTable:
    # in place: ascending, INT32_MAX padded, plus the blocks as pool slots / 8
    phys_blocks = sort_candidate_blocks(blocks, compress_lens, page_table, page_size)
    schedule = build_sparse_indexer_schedule(
        blocks, compress_lens, page_table, page_size, q_dtype, request_ids
    )
    ready = torch.cuda.Event()
    ready.record()
    return _SparsePrefillTable(
        blocks=blocks,
        schedule=schedule,
        phys_blocks=phys_blocks,
        valid_lens=valid_lens,
        ready=ready,
        compress_lens=compress_lens,
        page_table=page_table,
        request_ids=request_ids,
        q_dtype=q_dtype,
        page_size=page_size,
        rows_per_request=rows_per_request,
    )


def _row_pair_ids(rows_per_request: List[int], *, device: torch.device) -> torch.Tensor:
    """[rows] int32: one id per consecutive row pair of a request, never across two.
    DeepGEMM's schedule walks back over equal ids to a row's request start once per
    row, quadratic in a request's rows; per-pair ids bound the walk to one step.

    Pairs, not larger groups, because DeepGEMM's paged scheduler has BLOCK_Q == 2:
    the ids only have to delimit what it already groups, and its page table is
    indexed by Q row rather than by the id value, so the ids never address anything.
    A wider BLOCK_Q would need the pair width here to follow it."""
    counts = async_h2d(rows_per_request, dtype=torch.int64, device=device)
    rows = sum(rows_per_request)
    row = torch.arange(rows, device=device)
    request = torch.repeat_interleave(
        torch.arange(counts.numel(), device=device), counts, output_size=rows
    )
    first_row = torch.cumsum(counts, 0) - counts
    return (row - ((row - first_row[request]) & 1)).to(torch.int32)


def select_prefill_rows(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    nblocks: torch.Tensor,
    out_positions: torch.Tensor,
    out_blocks: torch.Tensor,
    selector: TopKSelector,
) -> None:
    """The source's own top-k (request-local compressed positions) and its top
    blocks from one pass over this query-row view's dense scores; one row of
    each output per scored row, with ``nblocks`` matching the view."""
    lens_all = data.compress_lens
    zero_offsets = selector.zero_offsets(lens_all)
    for tile, logits in score_tiles(data, kv):
        lens = lens_all[tile]
        tile_zeros = None if zero_offsets is None else zero_offsets[tile]
        selector.ragged(logits, lens, out=out_positions[tile], offsets=tile_zeros)
        selector.amax_blocks_ragged(
            logits,
            lens,
            nblocks[tile],
            out=out_blocks[tile],
            offsets=tile_zeros,
        )


# TODO(dark): support fusion of publish + topk of publish layer
def publish_prefill_table(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    index_page_table: torch.Tensor,
    index_page_size: int,
    topk_blocks: int,
    out_positions: torch.Tensor,
    selector: TopKSelector,
    row_shard: Optional[RowShard] = None,
) -> _SparsePrefillTable:
    """The source's own top-k into ``out_positions`` (request-local compressed
    positions) and the chunk's table, from one pass over its dense scores;
    ``index_page_table`` is at ``index_page_size`` slots. With ``row_shard`` the
    scores are this rank's share and the selections are all-gathered; the table
    is then built over every row, because its schedule cannot be sliced."""
    rows = data.num_rows
    device = data.q_fp4.device
    nblocks, valid_lens = candidate_row_lens(data.compress_lens, topk_blocks)
    if row_shard is None:
        blocks = torch.empty(rows, topk_blocks, dtype=torch.int32, device=device)
        select_prefill_rows(
            data=data,
            kv=kv,
            nblocks=nblocks,
            out_positions=out_positions,
            out_blocks=blocks,
            selector=selector,
        )
    else:
        local = row_shard.local_rows(rows)
        per = row_shard.rows_per_rank(rows)
        local_positions = out_positions.new_full((per, out_positions.shape[1]), -1)
        local_blocks = torch.empty(per, topk_blocks, dtype=torch.int32, device=device)
        select_prefill_rows(
            data=data.narrow(local),
            kv=kv,
            nblocks=nblocks[local],
            out_positions=local_positions,
            out_blocks=local_blocks,
            selector=selector,
        )
        out_positions.copy_(row_shard.gather(local_positions, rows))
        blocks = row_shard.gather(local_blocks, rows).contiguous()
    return _build_prefill_table(
        blocks=blocks,
        compress_lens=data.compress_lens,
        page_table=index_page_table,
        page_size=index_page_size,
        request_ids=_row_pair_ids(data.rows_per_request, device=device),
        rows_per_request=data.rows_per_request,
        q_dtype=data.q_fp4.dtype,
        valid_lens=valid_lens,
    )


def _prefill_table_logits(
    table: _SparseTable,
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
) -> torch.Tensor:
    """Sparse logits of prefill rows (one query row each) over a table's blocks."""
    rows, heads = q_sf.shape[0], q_sf.shape[1]
    return sparse_logits(
        q_fp4.view(rows, 1, heads, 64),
        q_sf.view(rows, 1, heads),
        k_cache,
        weights.to(torch.bfloat16),
        table.schedule,
        table.blocks.shape[1],
    )


def select_prefill_table(
    *,
    table: _SparsePrefillTable,
    data: DeepGEMMPrefillData,
    k_cache: torch.Tensor,
    out_positions: torch.Tensor,
    selector: TopKSelector,
) -> None:
    logits = _prefill_table_logits(table, data.q_fp4, data.q_sf, data.weights, k_cache)
    # request-relative compressed positions, -1 padded
    selector.sparse(logits, table.valid_lens, [(table.blocks, out_positions)])
