"""The candidate scheme carried by dense block ids: a source publishes the ids of
its best blocks, a consumer takes its top-k among them."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    TopKOp,
    candidate_block_mask,
    candidate_row_lens,
    candidate_topk,
    select_candidate_block_ids,
    select_candidate_block_ids_triton,
    topk_among_blocks,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_indexer import VerifyWorkspace
from sglang.kernels.ops.attention.dsv4.index_logits import FLAT_LOGITS_WIDTH_ALIGN
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import is_xpu

from .scoring import (
    DeepGEMMPrefillData,
    PagedDecodeScores,
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_decode_data,
    get_deep_gemm_prefill_data,
    get_index_k_cache,
    index_q_and_weights,
    prefill_requests,
    score_tiles,
    select_decode,
    write_decode,
    write_prefill,
    xpu_score_rows_per_chunk,
)
from .types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
    RowShard,
    gather_row_buffers,
    get_tail_row_indices,
    segment_row_runs,
    shard_row_buffers,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

# A compact DeepGEMM call packs one contiguous K range per query. Bound the
# repeated K, including requests in the batch with disjoint candidate sets.
_MAX_COMPACT_PREFILL_KEYS = 1 << 16


@triton.jit
def _xpu_write_candidate_selection(
    INDICES,
    PAGE_TABLE,
    OUT_PAGES,
    OUT_RAW,
    TOPK: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OUT_PAGE_ROW_STRIDE: tl.constexpr,
    OUT_PAGE_COL_STRIDE: tl.constexpr,
    OUT_RAW_ROW_STRIDE: tl.constexpr,
    OUT_RAW_COL_STRIDE: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * TILE + tl.arange(0, TILE)
    indices = tl.load(INDICES + row * TOPK + columns, columns < TOPK, -1)
    if WRITE_PAGES:
        page = tl.load(
            PAGE_TABLE + row * PAGE_STRIDE + indices // PAGE_SIZE,
            (columns < TOPK) & (indices >= 0),
            0,
        )
        slots = page * PAGE_SIZE + indices % PAGE_SIZE
        tl.store(
            OUT_PAGES + row * OUT_PAGE_ROW_STRIDE + columns * OUT_PAGE_COL_STRIDE,
            tl.where(indices >= 0, slots, -1),
            columns < TOPK,
        )
    if WRITE_RAW:
        tl.store(
            OUT_RAW + row * OUT_RAW_ROW_STRIDE + columns * OUT_RAW_COL_STRIDE,
            indices,
            columns < TOPK,
        )


@triton.jit
def _xpu_sparse_candidate_logits(
    SPARSE,
    LENGTHS,
    BLOCKS,
    OUT,
    OUT_LENGTHS,
    SPARSE_STRIDE,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_P2: tl.constexpr,
    TILE: tl.constexpr,
):
    # fp32 copy of the bf16 sparse logits, -inf at every column that is not a token
    # of the row: entries past the row's valid count or padded with -1 (unwritten or
    # scoring block 0), and the partial last block's tail (stale index-K slots).
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(LENGTHS + row)
    valid = tl.minimum((length + BLOCK_SIZE - 1) // BLOCK_SIZE, NUM_BLOCKS)
    if tl.program_id(1) == 0:
        tl.store(OUT_LENGTHS + row, valid * BLOCK_SIZE)
    slots = tl.program_id(1) * TILE + tl.arange(0, TILE)
    in_range = slots < NUM_BLOCKS
    block = tl.load(BLOCKS + row * NUM_BLOCKS + slots, in_range, -1)
    offsets = tl.arange(0, BLOCK_SIZE_P2)
    positions = block[:, None] * BLOCK_SIZE + offsets[None, :]
    keep = (slots[:, None] < valid) & (block[:, None] >= 0) & (positions < length)
    columns = slots[:, None] * BLOCK_SIZE + offsets[None, :]
    in_row = in_range[:, None] & (offsets[None, :] < BLOCK_SIZE)
    values = tl.load(SPARSE + row * SPARSE_STRIDE + columns, in_row & keep)
    tl.store(
        OUT + row * (NUM_BLOCKS * BLOCK_SIZE) + columns,
        tl.where(keep, values.to(tl.float32), float("-inf")),
        in_row,
    )


@triton.jit
def _xpu_write_sparse_selection(
    COLUMNS,
    LENGTHS,
    BLOCKS,
    PAGE_TABLE,
    OUT_PAGES,
    OUT_RAW,
    TOPK: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OUT_PAGE_ROW_STRIDE: tl.constexpr,
    OUT_PAGE_COL_STRIDE: tl.constexpr,
    OUT_RAW_ROW_STRIDE: tl.constexpr,
    OUT_RAW_COL_STRIDE: tl.constexpr,
    WRITE_PAGES: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    TOPK_P2: tl.constexpr,
):
    # Maps the top-k sparse-logits columns back to request-local positions, drops
    # the -inf picks a short row makes, and packs the live ones first.
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(LENGTHS + row)
    index = tl.arange(0, TOPK_P2)
    column = tl.load(COLUMNS + row * TOPK + index, index < TOPK, -1)
    picked = column >= 0
    block = tl.load(BLOCKS + row * NUM_BLOCKS + column // BLOCK_SIZE, picked, -1)
    position = block * BLOCK_SIZE + column % BLOCK_SIZE
    live = picked & (block >= 0) & (position < length)
    dest = tl.cumsum(live.to(tl.int32), 0) - 1
    count = tl.sum(live.to(tl.int32), 0)
    pad = (index >= count) & (index < TOPK)
    if WRITE_PAGES:
        page = tl.load(PAGE_TABLE + row * PAGE_STRIDE + position // PAGE_SIZE, live, 0)
        pages = OUT_PAGES + row * OUT_PAGE_ROW_STRIDE
        tl.store(
            pages + dest * OUT_PAGE_COL_STRIDE,
            page * PAGE_SIZE + position % PAGE_SIZE,
            live,
        )
        tl.store(pages + index * OUT_PAGE_COL_STRIDE, -1, pad)
    if WRITE_RAW:
        raw = OUT_RAW + row * OUT_RAW_ROW_STRIDE
        tl.store(raw + dest * OUT_RAW_COL_STRIDE, position, live)
        tl.store(raw + index * OUT_RAW_COL_STRIDE, -1, pad)


class BlockIds(CandidateMetadata, msgspec.Struct):
    # [rows, n] int32 block ids of each query row, unordered, -1 padded; n is the
    # largest kept count of the batch, at most topk_blocks. Hopper FP8 prefill
    # sorts valid IDs once at publish time, ahead of the padding.
    blocks: torch.Tensor
    # prefill: query rows of each request in row order, for the late-layer tail
    rows_per_request: Optional[List[int]] = None
    # Hopper decode materializes this once at the source and reuses it in consumers.
    decode_mask: Optional[torch.Tensor] = None
    verify_workspace: Optional[VerifyWorkspace] = None
    row_shard: Optional[RowShard] = None

    def tail(self, rows_per_request: List[int]) -> BlockIds:
        assert self.rows_per_request is not None, "prefill block ids missing"
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        return BlockIds(blocks=self.blocks[rows], rows_per_request=rows_per_request)


def _verify_row_shard(
    inputs: DecodeInputs, selector: TopKSelector
) -> Optional[RowShard]:
    # Sharing the selection requires replicated queries. Overlapped
    # Engram projections can diverge across TP ranks on SM120.
    if not (
        inputs.is_verify
        and envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.get()
        and get_platform().is_sm120
        and inputs.compress_ratio == 1
        and selector.backend.is_sgl_kernel()
        and envs.SGLANG_TOPK_V2_MODE.get() == 2
        and envs.SGLANG_RAGGED_VERIFY_MODE.get() == "static"
        and not envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
    ):
        return None
    parallel = get_parallel()
    world = parallel.attn_tp_size
    if world == 1 or world != parallel.tp_size:
        return None
    shard = RowShard(
        group=parallel.attn_tp_group,
        rank=parallel.attn_tp_rank,
        world=world,
        row_align=1,
    )
    # Check the last rank on all peers before committing to the collective.
    rows = inputs.req_rows.numel()
    if rows <= (world - 1) * shard.rows_per_rank(rows):
        return None
    return shard


class DenseBlocksBackend:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        candidate_topk_blocks: int,
        candidate_block_size: int,
        use_deep_gemm_publish: bool,
        use_deep_gemm_consume: bool,
        selector: TopKSelector,
        use_sm90_deep_gemm_consume: bool = False,
    ) -> None:
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.topk_blocks = candidate_topk_blocks
        self.block_size = candidate_block_size
        self.use_deep_gemm_publish = use_deep_gemm_publish
        self.use_deep_gemm_consume = use_deep_gemm_consume
        self.use_sm90_deep_gemm_consume = use_sm90_deep_gemm_consume
        self.selector = selector
        # fp4_paged_sparse_mqa_logits over the published candidate blocks;
        # the index-K pool is paged at 128 slots for it (deepseek_v4_memory_pool).
        self.xpu_sparse_logits = is_xpu() and candidate_block_size in (8, 16)

    def publish_prefill(self, inputs: PrefillInputs):
        if is_xpu():
            return self._xpu_publish_prefill(inputs)
        if self.use_deep_gemm_publish:
            return self._deep_gemm_publish_prefill(inputs)
        return self._torch_publish_prefill(inputs)

    def consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        if is_xpu():
            assert published is not None
            self._xpu_consume_prefill(inputs, published)
            return
        if self.use_deep_gemm_consume:
            self._deep_gemm_consume_prefill(inputs, published)
            return
        if (
            self.use_sm90_deep_gemm_consume
            and published is not None
            and published.blocks.shape[1] > 0
            and inputs.seq_lens_cpu is not None
        ):
            candidate_width = published.blocks.shape[1] * self.block_size
            context_width = max(inputs.seq_lens_cpu, default=0) // inputs.compress_ratio
            compact = 2 * candidate_width <= context_width
            if (
                not compact
                or published.blocks.shape[0] * candidate_width
                <= _MAX_COMPACT_PREFILL_KEYS
            ):
                self._sm90_consume_prefill(inputs, published, compact=compact)
                return
        self._torch_consume_prefill(inputs, published)

    def publish_decode(self, inputs: DecodeInputs):
        if is_xpu():
            return self._xpu_decode(inputs, None)
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            compute_topk_plan=self.selector.needs_topk_plan,
            row_shard=_verify_row_shard(inputs, self.selector),
        )
        if d is None:
            return None
        if isinstance(d, PagedDecodeScores):
            assert self.block_size == 8
            blocks = self.selector.amax_blocks(
                d.scores, d.lens, (d.lens + 7) // 8, self.topk_blocks
            )
            # Paged consumers read the blocks only through decode_mask, so order is free.
            published = BlockIds(
                blocks=blocks,
                decode_mask=candidate_block_mask(blocks, d.lmax, self.block_size),
                verify_workspace=VerifyWorkspace() if inputs.is_verify else None,
                row_shard=d.row_shard,
            )
        else:
            blocks = select_candidate_block_ids(
                d.scores,
                d.lens[:, None],
                topk_blocks=self.topk_blocks,
                block_size=self.block_size,
                topk_op=self.selector.dense,
            )
            published = BlockIds(blocks=self.selector.order_candidates(blocks))
        select_decode(inputs, d, inputs.indexer.index_topk, selector=self.selector)
        return published

    def consume_decode(
        self,
        inputs: DecodeInputs,
        published: Optional[BlockIds],
    ) -> None:
        if is_xpu():
            assert published is not None
            self._xpu_decode(inputs, published)
            return
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidate_mask=published.decode_mask if published is not None else None,
            workspace=published.verify_workspace if published is not None else None,
            row_shard=published.row_shard if published is not None else None,
            compute_topk_plan=self.selector.needs_topk_plan,
        )
        if d is None:
            return
        assert published is not None and published.blocks.shape[0] == d.bs
        if isinstance(d, PagedDecodeScores):
            assert published.decode_mask is not None
            select_decode(inputs, d, inputs.indexer.index_topk, selector=self.selector)
            return
        k = min(inputs.indexer.index_topk, d.lmax)
        idx = topk_among_blocks(
            d.scores,
            d.lens,
            published.blocks,
            k,
            block_size=self.block_size,
            topk_op=self.selector.dense,
        )
        write_decode(inputs, d, idx.masked_fill(idx < 0, d.lmax))

    def _xpu_paged_rows(
        self,
        q,
        scales,
        weights,
        lengths,
        cache,
        page_table,
        max_len,
        page_size,
        out_pages,
        out_raw,
        published_blocks,
    ):
        from sgl_kernel import (
            fp4_paged_mqa_logits,
            topk_transform,
            topk_transform_ragged,
        )

        rows = q.shape[0]
        result = None
        if published_blocks is None:
            result = torch.full(
                (rows, min(self.topk_blocks, triton.cdiv(max_len, self.block_size))),
                -1,
                dtype=torch.int32,
                device=q.device,
            )
        if rows == 0 or max_len == 0:
            return result
        topk = out_raw.shape[1] if out_raw is not None else out_pages.shape[1]
        if published_blocks is not None and self.xpu_sparse_logits:
            self._xpu_sparse_consume(
                q=q,
                scales=scales,
                weights=weights,
                lengths=lengths,
                cache=cache,
                page_table=page_table,
                page_size=page_size,
                out_pages=out_pages,
                out_raw=out_raw,
                published_blocks=published_blocks,
                topk=topk,
            )
            return result
        rows_per_chunk = xpu_score_rows_per_chunk(max_len)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            chunk_lengths = lengths[start:end].to(torch.int32).contiguous()
            chunk_pages = page_table[start:end].to(torch.int32).contiguous()
            scores = fp4_paged_mqa_logits(
                (q[start:end], scales[start:end]),
                cache,
                weights[start:end].float(),
                chunk_lengths,
                chunk_pages,
                None,
                max_len,
                clean_logits=False,
                # Every consumer below reads only positions < chunk_lengths.
                zero_invalid_logits=False,
            )
            if result is not None:
                result[start:end] = select_candidate_block_ids(
                    scores, chunk_lengths[:, None], self.topk_blocks, self.block_size
                )
                if out_pages is not None:
                    topk_transform(
                        scores,
                        chunk_lengths,
                        chunk_pages,
                        out_pages[start:end],
                        page_size,
                        out_raw[start:end] if out_raw is not None else None,
                    )
                else:
                    assert out_raw is not None
                    topk_transform_ragged(
                        scores,
                        chunk_lengths,
                        out_raw[start:end],
                        torch.zeros_like(chunk_lengths),
                    )
                continue

            selected = topk_among_blocks(
                scores,
                chunk_lengths,
                published_blocks[start:end],
                topk,
                block_size=self.block_size,
            )
            if topk:
                page_out = out_pages[start:end] if out_pages is not None else None
                raw_out = out_raw[start:end] if out_raw is not None else None
                _xpu_write_candidate_selection[(end - start, triton.cdiv(topk, 256))](
                    selected,
                    chunk_pages,
                    page_out,
                    raw_out,
                    topk,
                    chunk_pages.stride(0),
                    page_size,
                    page_out.stride(0) if page_out is not None else 0,
                    page_out.stride(1) if page_out is not None else 0,
                    raw_out.stride(0) if raw_out is not None else 0,
                    raw_out.stride(1) if raw_out is not None else 0,
                    page_out is not None,
                    raw_out is not None,
                    256,
                )
        return result

    def _xpu_sparse_consume(
        self,
        *,
        q,
        scales,
        weights,
        lengths,
        cache,
        page_table,
        page_size,
        out_pages,
        out_raw,
        published_blocks,
        topk,
    ) -> None:
        """A consumer's top-k over the sparse logits of the published blocks:
        each row scores at most topk_blocks * block_size tokens, not its context."""
        from sgl_kernel import fp4_paged_sparse_mqa_logits, topk_transform_ragged

        rows, width = published_blocks.shape
        if topk == 0 or width == 0:
            return
        assert cache.stride(0) % 512 == 0, (
            "sparse candidate logits need a 512 B index-K page stride (page size 128)"
        )
        # The kernel takes a multiple of 4 blocks per row; -1 pads past the valid ones.
        num_blocks = triton.cdiv(width, 4) * 4
        blocks = torch.nn.functional.pad(
            published_blocks.to(torch.int32), (0, num_blocks - width), value=-1
        ).contiguous()
        columns = num_blocks * self.block_size
        # The budget counts fp32 columns; each column also has a bf16 sparse logit.
        rows_per_chunk = xpu_score_rows_per_chunk(columns + columns // 2)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            chunk_rows = end - start
            chunk_lengths = lengths[start:end].to(torch.int32).contiguous()
            chunk_pages = page_table[start:end].to(torch.int32).contiguous()
            chunk_blocks = blocks[start:end]
            sparse = fp4_paged_sparse_mqa_logits(
                (q[start:end], scales[start:end]),
                cache,
                weights[start:end],
                chunk_lengths,
                chunk_pages,
                chunk_blocks,
                self.block_size,
            )
            logits = torch.empty(
                (chunk_rows, columns), dtype=torch.float32, device=q.device
            )
            logits_lengths = torch.empty_like(chunk_lengths)
            _xpu_sparse_candidate_logits[(chunk_rows, triton.cdiv(num_blocks, 64))](
                sparse,
                chunk_lengths,
                chunk_blocks,
                logits,
                logits_lengths,
                sparse.stride(0),
                num_blocks,
                self.block_size,
                triton.next_power_of_2(self.block_size),
                64,
            )
            selected = torch.empty(
                (chunk_rows, topk), dtype=torch.int32, device=q.device
            )
            topk_transform_ragged(
                logits, logits_lengths, selected, torch.zeros_like(chunk_lengths)
            )
            page_out = out_pages[start:end] if out_pages is not None else None
            raw_out = out_raw[start:end] if out_raw is not None else None
            _xpu_write_sparse_selection[(chunk_rows,)](
                selected,
                chunk_lengths,
                chunk_blocks,
                chunk_pages,
                page_out,
                raw_out,
                topk,
                num_blocks,
                self.block_size,
                chunk_pages.stride(0),
                page_size,
                page_out.stride(0) if page_out is not None else 0,
                page_out.stride(1) if page_out is not None else 0,
                raw_out.stride(0) if raw_out is not None else 0,
                raw_out.stride(1) if raw_out is not None else 0,
                page_out is not None,
                raw_out is not None,
                triton.next_power_of_2(topk),
            )

    def _xpu_publish_prefill(self, inputs: PrefillInputs):
        return self._xpu_prefill_impl(inputs, None)

    def _xpu_consume_prefill(self, inputs: PrefillInputs, published: BlockIds) -> None:
        self._xpu_prefill_impl(inputs, published)

    def _xpu_prefill_impl(self, inputs: PrefillInputs, published: Optional[BlockIds]):
        inputs.reset_outputs()
        assert inputs.seq_lens_cpu is not None and inputs.rows_per_request is not None
        rows = inputs.positions.numel()
        max_len = max(
            (length // inputs.compress_ratio for length in inputs.seq_lens_cpu),
            default=0,
        )
        if published is None:
            blocks = torch.full(
                (rows, min(self.topk_blocks, triton.cdiv(max_len, self.block_size))),
                -1,
                dtype=torch.int32,
                device=inputs.positions.device,
            )
        else:
            assert published.blocks.shape[0] == rows
            blocks = published.blocks
        if rows == 0 or max_len == 0:
            if published is None:
                return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)
            return None
        q, scales, weights = index_q_and_weights(
            indexer=inputs.indexer,
            x=inputs.x,
            q_lora=inputs.q_lora,
            freqs_cis=inputs.freqs_cis,
            positions=inputs.positions,
        )
        lengths = ((inputs.positions + 1) // inputs.compress_ratio).to(torch.int32)
        page_size = self.token_to_kv_pool.get_index_k_page_size(inputs.compress_ratio)
        pages = expand_index_page_table(
            inputs.kv_page_table,
            full_page_size=self.token_to_kv_pool.page_size,
            compress_ratio=inputs.compress_ratio,
            index_page_size=page_size,
        )
        cache = get_index_k_cache(
            token_to_kv_pool=self.token_to_kv_pool,
            layer_id=inputs.layer_id,
            page_size=page_size,
        )
        assert sum(inputs.rows_per_request) == rows
        # With a row shard this rank scores its share and the selections (and a
        # publish's blocks) are all-gathered; buffer rows are relative to the
        # share's first row.
        shard = inputs.row_shard
        segments = (
            [(slice(0, rows), 0)] if shard is None else shard.local_segments(rows)
        )
        outputs = [inputs.out_page_indices, inputs.out_raw_indices]
        if published is None:
            outputs.append(blocks)
        buffers = shard_row_buffers(shard, rows, outputs)
        page_out, raw_out = buffers[0], buffers[1]
        block_out = buffers[2] if published is None else None
        for local_rows, offset, start, end in segment_row_runs(
            inputs.rows_per_request, segments
        ):
            local = slice(
                offset + start - local_rows.start, offset + end - local_rows.start
            )
            result = self._xpu_paged_rows(
                q[start:end].unsqueeze(1),
                scales[start:end].unsqueeze(1),
                weights[start:end],
                lengths[start:end],
                cache,
                # The extend page table has one row per query row, not per request.
                pages[start : start + 1].expand(end - start, -1),
                max_len,
                page_size,
                page_out[local] if page_out is not None else None,
                raw_out[local],
                None if published is None else blocks[start:end],
            )
            if published is None:
                block_out[local].copy_(result)
        gather_row_buffers(shard, rows, outputs, buffers)
        if published is None:
            return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)
        return None

    def _xpu_decode(self, inputs: DecodeInputs, published: Optional[BlockIds]):
        inputs.reset_outputs()
        metadata = inputs.paged_metadata
        rows = inputs.positions.numel()
        if published is not None:
            assert published.blocks.shape[0] == rows
        if rows == 0 or metadata.max_compressed_seq_len == 0:
            if published is None:
                return BlockIds(
                    blocks=torch.empty(
                        (rows, 0), dtype=torch.int32, device=inputs.positions.device
                    )
                )
            return None
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        n = metadata.rows_per_request
        pages = metadata.page_table[::n].repeat_interleave(n, dim=0).contiguous()
        blocks = self._xpu_paged_rows(
            data.q_fp4,
            data.q_sf,
            data.weights,
            metadata.compressed_seq_lens.reshape(-1),
            data.k_cache,
            pages,
            metadata.max_compressed_seq_len,
            metadata.compressed_page_size,
            inputs.out_page_indices,
            None,
            None if published is None else published.blocks,
        )
        return BlockIds(blocks=blocks) if published is None else None

    # ---------- DeepGEMM: flattened-K scores ----------

    def _deep_gemm_publish_prefill(self, inputs: PrefillInputs):
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return None
        selected, blocks = _publish_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            topk_blocks=self.topk_blocks,
            block_size=self.block_size,
            selector=self.selector,
            fast_block_topk=self.use_sm90_deep_gemm_consume,
        )
        data.write_selection(selected, inputs)
        return BlockIds(blocks=blocks, rows_per_request=data.rows_per_request)

    def _deep_gemm_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert published is not None
        selected = _consume_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            blocks=published.blocks,
            block_size=self.block_size,
            topk_op=self.selector.dense,
        )
        data.write_selection(selected, inputs)

    def _sm90_consume_prefill(
        self, inputs: PrefillInputs, published: BlockIds, *, compact: bool
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        blocks = published.blocks[: data.num_rows]
        if compact:
            selected = data.empty_selection(inputs.indexer.index_topk)
            positions, lens = _pack_candidate_positions(
                blocks, data.compress_lens, self.block_size
            )
            columns = data.request_starts[:, None] + positions
            slots = data.k_slots[columns.clamp_max(data.k_slots.numel() - 1)]
            kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, slots.flatten()
            )
            width = positions.shape[1]
            packed = msgspec.structs.replace(
                data,
                request_starts=torch.arange(
                    data.num_rows, device=positions.device, dtype=torch.int32
                )
                * width,
                lens_per_request=[width],
                compress_lens=lens,
            )
            for tile, logits in score_tiles(packed, kv):
                _select_candidate_positions(
                    logits,
                    positions[tile],
                    lens[tile],
                    data.request_starts[tile],
                    selected[tile],
                    selector=self.selector,
                )
            data.write_selection(selected, inputs)
            return

        kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, data.k_slots
        )
        if max(data.lens_per_request, default=0) <= blocks.shape[1] * self.block_size:
            # The source selected every visible block. Reuse full top-k directly.
            dense_prefill_topk(
                data,
                kv,
                out=inputs.out_raw_indices[: data.num_rows],
                selector=self.selector,
            )
            data.write_page_indices(inputs)
            return
        selected = data.empty_selection(inputs.indexer.index_topk)
        for tile, logits in score_tiles(data, kv):
            positions, lens = _pack_candidate_positions(
                blocks[tile], data.compress_lens[tile], self.block_size
            )
            compact_scores = logits.gather(1, positions.long())
            _select_candidate_positions(
                compact_scores,
                positions,
                lens,
                data.request_starts[tile],
                selected[tile],
                selector=self.selector,
            )
        data.write_selection(selected, inputs)

    # ---------- torch: per-request scores ----------

    def _torch_publish_prefill(self, inputs: PrefillInputs):
        picked = []  # (query rows, their block ids) per scored chunk
        # The Triton kernel selects on its own, so FlashInfer keeps the torch path.
        select_blocks = (
            select_candidate_block_ids_triton
            if self.selector.backend.is_sgl_kernel()
            and envs.SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION.get()
            and get_platform().is_sm90
            else partial(select_candidate_block_ids, topk_op=self.selector.dense)
        )
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        ):
            for chunk in chunks:
                picked.append(
                    (
                        chunk.tok,
                        select_blocks(
                            chunk.scores,
                            chunk.lens[:, None],
                            topk_blocks=self.topk_blocks,
                            block_size=self.block_size,
                        ),
                    )
                )
                _, idx = self.selector.dense(chunk.scores, request.k)
                write_prefill(inputs, request, chunk, idx)
        width = max((ids.shape[1] for _, ids in picked), default=0)
        blocks = torch.full(
            (inputs.positions.shape[0], width),
            -1,
            dtype=torch.int32,
            device=inputs.positions.device,
        )
        for rows, ids in picked:
            blocks[rows, : ids.shape[1]] = ids
        return BlockIds(
            blocks=self.selector.order_candidates(blocks),
            rows_per_request=inputs.rows_per_request,
        )

    def _torch_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        if published is None:  # a DeepGEMM publish with no visible position
            inputs.reset_outputs()
            return
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            candidate_blocks=published.blocks,
            candidate_block_size=self.block_size,
        ):
            for chunk in chunks:
                if chunk.candidate_only:
                    idx = candidate_topk(
                        chunk.scores,
                        published.blocks[chunk.tok],
                        request.k,
                        self.block_size,
                        topk_op=self.selector.dense,
                    )
                else:
                    idx = topk_among_blocks(
                        chunk.scores,
                        chunk.lens,
                        published.blocks[chunk.tok],
                        request.k,
                        block_size=self.block_size,
                        topk_op=self.selector.dense,
                    )
                write_prefill(
                    inputs, request, chunk, idx.masked_fill(idx < 0, request.lc)
                )


def _publish_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    topk_blocks: int,
    block_size: int,
    selector: TopKSelector,
    fast_block_topk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    selected = data.empty_selection(topk)
    width = min(topk_blocks, -(-max(data.lens_per_request, default=0) // block_size))
    blocks = torch.full(
        (data.num_rows, width), -1, dtype=torch.int32, device=selected.device
    )
    use_fast_blocks = bool(
        fast_block_topk and block_size == CANDIDATE_BLOCK_SIZE and width
    )
    zero_offsets = (
        selector.zero_offsets(data.compress_lens) if use_fast_blocks else None
    )
    for tile, logits in score_tiles(data, kv):
        if use_fast_blocks:
            lens = data.compress_lens[tile]
            nblocks, _ = candidate_row_lens(lens, width)
            selector.amax_blocks_ragged(
                logits,
                lens,
                nblocks,
                out=blocks[tile],
                offsets=None if zero_offsets is None else zero_offsets[tile],
            )
        else:
            _publish_tile_blocks(
                data=data,
                tile=tile,
                logits=logits,
                blocks=blocks[tile],
                topk_blocks=topk_blocks,
                block_size=block_size,
                topk_op=selector.dense,
            )
        selector.ragged(
            logits,
            data.compress_lens[tile],
            out=selected[tile],
            offsets=data.request_starts[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    if use_fast_blocks:
        padding = torch.iinfo(torch.int32).max
        blocks = blocks.masked_fill_(blocks < 0, padding).sort(dim=-1).values
        blocks.masked_fill_(blocks == padding, -1)
    else:
        # Ascending above is already the order FlashInfer's consumers need.
        blocks = selector.order_candidates(blocks)
    return selected, blocks


def _pack_candidate_positions(
    blocks: torch.Tensor, lens: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand the publisher's sorted block IDs, with padding at the end."""
    offsets = torch.arange(block_size, device=blocks.device, dtype=blocks.dtype)
    positions = (blocks[:, :, None] * block_size + offsets).flatten(1)
    valid = (positions >= 0) & (positions < lens[:, None])
    return positions.masked_fill(~valid, 0), valid.sum(dim=1, dtype=torch.int32)


def _select_candidate_positions(
    logits: torch.Tensor,
    positions: torch.Tensor,
    lens: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
    *,
    selector: TopKSelector,
) -> None:
    selector.ragged(logits, lens, out=out)
    columns = positions.gather(1, out.clamp_min(0).long()) + starts[:, None]
    out.copy_(columns.masked_fill(out < 0, -1))


def _publish_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    topk_op: TopKOp,
) -> None:
    lens = data.compress_lens[tile]
    for rows, lc in _requests_in_tile(data, tile):
        scores = logits[rows, :lc]
        scores.masked_fill_(
            torch.arange(lc, device=logits.device)[None, :] >= lens[rows, None],
            -torch.inf,
        )
        ids = select_candidate_block_ids(
            logits=scores,
            compress_lens=lens[rows, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
            topk_op=topk_op,
        )
        blocks[rows, : ids.shape[1]] = ids


def _consume_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    blocks: torch.Tensor,
    block_size: int,
    topk_op: TopKOp,
) -> torch.Tensor:
    selected = data.empty_selection(topk)
    # the block-aligned slices of `_consume_tile_blocks` stay within the logits width
    assert FLAT_LOGITS_WIDTH_ALIGN % block_size == 0
    for tile, logits in score_tiles(data, kv):
        _consume_tile_blocks(
            data=data,
            tile=tile,
            logits=logits,
            blocks=blocks[tile],
            block_size=block_size,
            out=selected[tile],
            topk_op=topk_op,
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    return selected


def _consume_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    topk_op: TopKOp,
) -> None:
    lens = data.compress_lens[tile]
    starts = data.request_starts[tile]
    for rows, lc in _requests_in_tile(data, tile):
        # Columns past a row's length hold garbage; topk_among_blocks drops them.
        # The slice is block-aligned (the tile is), so the op gathers in place.
        positions = topk_among_blocks(
            logits[rows, : -(-lc // block_size) * block_size],
            lens[rows],
            blocks[rows],
            out.shape[1],
            block_size=block_size,
            topk_op=topk_op,
        )
        out[rows] = torch.where(positions >= 0, positions + starts[rows, None], -1).to(
            torch.int32
        )


def _requests_in_tile(data: DeepGEMMPrefillData, tile: slice):
    start = 0
    for num_rows, lc in zip(data.rows_per_request, data.lens_per_request):
        end = start + num_rows
        begin, stop = max(start, tile.start), min(end, tile.stop)
        if begin < stop and lc > 0:
            yield slice(begin - tile.start, stop - tile.start), lc
        start = end
