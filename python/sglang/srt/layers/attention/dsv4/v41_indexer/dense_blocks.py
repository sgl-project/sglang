"""The candidate scheme carried by dense block ids: a source publishes the ids of
its best blocks, a consumer takes its top-k among them."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch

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
from sglang.kernels.ops.attention.dsv4.index_logits import FLAT_LOGITS_WIDTH_ALIGN
from sglang.kernels.ops.quantization.fp4_to_fp8 import widen_fp4_to_fp8
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import async_h2d

from .scoring import (
    _DEEP_GEMM_SCORE_BUDGET_BYTES,
    DeepGEMMPrefillData,
    PagedDecodeScores,
    _prefill_score_budget_bytes,
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_prefill_data,
    prefill_requests,
    score_tiles,
    select_decode,
    write_decode,
    write_prefill,
)
from .types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
    get_tail_row_indices,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

# A compact DeepGEMM call packs one contiguous K range per query. Bound the
# repeated K, including requests in the batch with disjoint candidate sets.
_MAX_COMPACT_PREFILL_KEYS = 1 << 16
_SM90_INDEX_K_PAGE_SIZE = 64
_SM90_PAGED_MIN_CONTEXT = 32 * 1024
_SM90_PAGED_SMALL_QUERY_ROWS = 128


class _Sm90PagedKCache(msgspec.Struct, frozen=True):
    source_layer: int
    compress_ratio: int
    k_slots: torch.Tensor
    cache: torch.Tensor
    request_page_starts: torch.Tensor


class _Sm90PagedCandidateMap(msgspec.Struct, frozen=True):
    request_page_starts: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    schedules: List[Tuple[slice, torch.Tensor]]
    max_context_len: int
    # Single-tile batches cache gathered columns once; multi-tile batches store
    # compact block ordinals and expand per tile to stay within the score budget.
    ordinals: Optional[torch.Tensor] = None
    score_columns: Optional[torch.Tensor] = None
    positions: Optional[torch.Tensor] = None
    lens: Optional[torch.Tensor] = None


class BlockIds(CandidateMetadata, msgspec.Struct):
    # [rows, n] int32 block ids of each query row, unordered, -1 padded; n is the
    # largest kept count of the batch, at most topk_blocks. Hopper FP8 prefill
    # sorts valid IDs once at publish time, ahead of the padding.
    blocks: torch.Tensor
    # prefill: query rows of each request in row order, for the late-layer tail
    rows_per_request: Optional[List[int]] = None
    # Hopper decode materializes this once at the source and reuses it in consumers.
    decode_mask: Optional[torch.Tensor] = None
    # Candidate-specific page map; the shared K pages live in forward metadata.
    sm90_page_map: Optional[_Sm90PagedCandidateMap] = None

    def tail(self, rows_per_request: List[int]) -> BlockIds:
        assert self.rows_per_request is not None, "prefill block ids missing"
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        return BlockIds(blocks=self.blocks[rows], rows_per_request=rows_per_request)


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

    def publish_prefill(self, inputs: PrefillInputs):
        if self.use_deep_gemm_publish:
            return self._deep_gemm_publish_prefill(inputs)
        return self._torch_publish_prefill(inputs)

    def consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        if self.use_deep_gemm_consume:
            self._deep_gemm_consume_prefill(inputs, published)
            return
        if self.use_sm90_deep_gemm_consume and (
            published is None or published.blocks.shape[1] == 0
        ):
            inputs.reset_outputs()
            return
        if (
            self.use_sm90_deep_gemm_consume
            and published is not None
            and inputs.seq_lens_cpu is not None
        ):
            candidate_width = published.blocks.shape[1] * self.block_size
            context_width = max(inputs.seq_lens_cpu, default=0) // inputs.compress_ratio
            packed_keys = published.blocks.shape[0] * candidate_width
            shared_keys = sum(
                length // inputs.compress_ratio for length in inputs.seq_lens_cpu
            )
            # For narrower selections with very few query rows, packing can
            # avoid widening the full K cache. Otherwise share K across rows.
            compact = 2 * candidate_width <= context_width and packed_keys <= min(
                _MAX_COMPACT_PREFILL_KEYS, shared_keys // 8
            )
            self._sm90_consume_prefill(inputs, published, compact=compact)
            return
        self._torch_consume_prefill(inputs, published)

    def publish_decode(self, inputs: DecodeInputs):
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            compute_topk_plan=self.selector.needs_topk_plan,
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
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidate_mask=published.decode_mask if published is not None else None,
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

        context_width = max(data.lens_per_request)
        candidate_width = blocks.shape[1] * self.block_size
        # With few query rows, paged scoring can parallelize over K and
        # amortize setup across the consumers even when pages overlap heavily.
        sparse_small_batch = (
            data.num_rows <= _SM90_PAGED_SMALL_QUERY_ROWS
            and 2 * candidate_width <= context_width
        )
        if context_width >= _SM90_PAGED_MIN_CONTEXT and (
            sparse_small_batch
            or blocks.shape[1] * _SM90_INDEX_K_PAGE_SIZE <= context_width
        ):
            self._sm90_consume_paged(inputs, data, published, blocks)
            return

        kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, data.k_slots
        )
        if context_width <= candidate_width:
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
            del logits, compact_scores
        data.write_selection(selected, inputs)

    def _sm90_consume_paged(
        self,
        inputs: PrefillInputs,
        data: DeepGEMMPrefillData,
        published: BlockIds,
        blocks: torch.Tensor,
    ) -> None:
        import deep_gemm

        source_layer = self.token_to_kv_pool.source_layer_of(inputs.layer_id)
        cache_key = (source_layer, inputs.compress_ratio)
        caches = inputs.paged_index_k_caches
        k_cache = caches.get(cache_key)
        if k_cache is None or k_cache.k_slots is not data.k_slots:
            k_cache = self._sm90_paged_k_cache(inputs, data, source_layer)
            caches[cache_key] = k_cache

        page_map = published.sm90_page_map
        if (
            page_map is None
            or page_map.request_page_starts is not k_cache.request_page_starts
            or page_map.context_lens.shape[0] != data.num_rows
        ):
            page_map = self._sm90_paged_candidate_map(
                inputs, data, blocks, k_cache.request_page_starts
            )
            published.sm90_page_map = page_map

        selected = data.empty_selection(inputs.indexer.index_topk)
        for rows, schedule in page_map.schedules:
            q, scale = widen_fp4_to_fp8(data.q_fp4[rows], data.q_sf[rows])
            logits = deep_gemm.fp8_paged_mqa_logits(
                q.unsqueeze(1),
                k_cache.cache,
                data.weights[rows] * scale,
                page_map.context_lens[rows],
                page_map.block_table[rows],
                schedule,
                page_map.max_context_len,
                clean_logits=False,
            )
            if page_map.score_columns is not None:
                positions = page_map.positions[rows]
                lens = page_map.lens[rows]
                scores = logits.gather(1, page_map.score_columns[rows])
            else:
                positions, lens = _pack_candidate_positions(
                    blocks[rows], data.compress_lens[rows], self.block_size
                )
                score_columns = (
                    page_map.ordinals[rows].repeat_interleave(self.block_size, dim=1)
                    * _SM90_INDEX_K_PAGE_SIZE
                    + positions.remainder(_SM90_INDEX_K_PAGE_SIZE)
                ).long()
                scores = logits.gather(1, score_columns)
                del score_columns
            _select_candidate_positions(
                scores,
                positions,
                lens,
                data.request_starts[rows],
                selected[rows],
            )
            del logits, scores
        data.write_selection(selected, inputs)

    def _sm90_paged_k_cache(
        self,
        inputs: PrefillInputs,
        data: DeepGEMMPrefillData,
        source_layer: int,
    ) -> _Sm90PagedKCache:
        page_size = _SM90_INDEX_K_PAGE_SIZE
        # Pad each request separately so its local positions map to whole pages.
        page_starts = []
        padded_slots = []
        pages = 0
        for slots in data.k_slots.split(data.lens_per_request):
            page_starts.append(pages)
            pad = -slots.numel() % page_size
            pages += (slots.numel() + pad) // page_size
            padded_slots.append(
                torch.cat((slots, slots[:1].expand(pad))) if pad else slots
            )
        slots = padded_slots[0] if len(padded_slots) == 1 else torch.cat(padded_slots)
        k, scale = widen_fp4_to_fp8(
            *self.token_to_kv_pool.get_low_ratio_index_k_fp4(inputs.layer_id, slots)
        )
        k_bytes = k.view(torch.uint8).reshape(pages, -1)
        scale_bytes = scale.view(torch.uint8).reshape(pages, -1)
        cache = torch.cat((k_bytes, scale_bytes), dim=1).view(pages, page_size, 1, -1)
        request_page_starts = async_h2d(
            page_starts, dtype=torch.int32, device=data.q_fp4.device
        )
        return _Sm90PagedKCache(
            source_layer,
            inputs.compress_ratio,
            data.k_slots,
            cache,
            request_page_starts,
        )

    def _sm90_paged_candidate_map(
        self,
        inputs: PrefillInputs,
        data: DeepGEMMPrefillData,
        blocks: torch.Tensor,
        request_page_starts: torch.Tensor,
    ) -> _Sm90PagedCandidateMap:
        import deep_gemm

        assert self.block_size == CANDIDATE_BLOCK_SIZE
        page_size = _SM90_INDEX_K_PAGE_SIZE
        blocks_per_page = page_size // self.block_size
        row_page_starts = torch.repeat_interleave(
            request_page_starts,
            inputs.rows_per_request_device,
            output_size=data.num_rows,
        )
        # The publisher sorts blocks, so equal page IDs are adjacent. Duplicate
        # blocks targeting a page write the same ID. Invalid blocks use a sink column.
        page_ids = blocks // blocks_per_page
        valid = (blocks >= 0) & (blocks * self.block_size < data.compress_lens[:, None])
        new_page = valid.clone()
        new_page[:, 1:] &= page_ids[:, 1:] != page_ids[:, :-1]
        ordinals = new_page.cumsum(dim=1, dtype=torch.int32) - 1
        max_pages = min(
            blocks.shape[1],
            (max(data.lens_per_request) + page_size - 1) // page_size,
        )
        max_context_len = ((max_pages * page_size + 255) // 256) * 256
        sink = max_pages
        block_table_cols = max(sink + 1, max_context_len // page_size)
        block_table = blocks.new_zeros((data.num_rows, block_table_cols))
        block_table.scatter_(
            1,
            ordinals.masked_fill(~valid, sink).long(),
            (page_ids + row_page_starts[:, None]).masked_fill(~valid, 0),
        )
        context_lens = (ordinals[:, -1:] + 1) * page_size
        candidate_width = blocks.shape[1] * self.block_size
        row_bytes = 4 * max_context_len + 16 * candidate_width
        budget_bytes = _prefill_score_budget_bytes(_DEEP_GEMM_SCORE_BUDGET_BYTES)
        rows_per_tile = max(1, budget_bytes // row_bytes)
        schedules = []
        num_sms = deep_gemm.get_num_sms()
        for start in range(0, data.num_rows, rows_per_tile):
            rows = slice(start, min(start + rows_per_tile, data.num_rows))
            schedules.append(
                (
                    rows,
                    deep_gemm.get_paged_mqa_logits_metadata(
                        context_lens[rows], page_size, num_sms
                    ),
                )
            )
        clamped_ordinals = ordinals.clamp_min(0)
        if len(schedules) == 1:
            positions, lens = _pack_candidate_positions(
                blocks, data.compress_lens, self.block_size
            )
            score_columns = (
                clamped_ordinals.repeat_interleave(self.block_size, dim=1) * page_size
                + positions.remainder(page_size)
            ).long()
            return _Sm90PagedCandidateMap(
                request_page_starts=request_page_starts,
                context_lens=context_lens,
                block_table=block_table,
                schedules=schedules,
                max_context_len=max_context_len,
                score_columns=score_columns,
                positions=positions,
                lens=lens,
            )
        return _Sm90PagedCandidateMap(
            request_page_starts=request_page_starts,
            context_lens=context_lens,
            block_table=block_table,
            schedules=schedules,
            max_context_len=max_context_len,
            ordinals=clamped_ordinals,
        )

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
