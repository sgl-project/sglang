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
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    VerifyWorkspace,
    finish_paged_indexer_topk,
    flat_selection_slots,
)
from sglang.kernels.ops.attention.dsv4.index_logits import FLAT_LOGITS_WIDTH_ALIGN
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_platform

from .scoring import (
    CandidateRows,
    DeepGEMMPrefillData,
    PagedDecodeScores,
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_prefill_data,
    prefill_index_plan,
    prefill_requests,
    score_tiles,
    select_decode,
    sharded_dense_prefill_topk,
    write_decode,
    write_prefill,
)

from .types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
    RowShard,
    get_tail_row_indices,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

# A compact DeepGEMM call packs one contiguous K range per query. Bound the
# repeated K, including requests in the batch with disjoint candidate sets.
_MAX_COMPACT_PREFILL_KEYS = 1 << 16


class BlockIds(CandidateMetadata, msgspec.Struct):
    # [rows, n] int32 block ids of each query row, unordered, -1 padded; n is at
    # most topk_blocks. Hopper FP8 prefill sorts valid IDs once at publish time,
    # ahead of the padding.
    blocks: torch.Tensor
    # prefill: query rows of each request in row order, for the late-layer tail
    rows_per_request: Optional[List[int]] = None
    # Paged decode: a mask over all positions, or only the candidates' slots.
    decode_candidates: Optional[torch.Tensor | CandidateRows] = None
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
        platform = get_platform()
        self.can_pack_decode_candidates = platform.is_sm90
        if candidate_topk_blocks > 0 and (platform.is_sm90 or platform.is_sm120):
            # Paged decode selects, masks and maps blocks of this size only.
            assert candidate_block_size == CANDIDATE_BLOCK_SIZE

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
            topk_blocks = min(self.topk_blocks, -(-d.lmax // self.block_size))
            nblocks, valid_lens = candidate_row_lens(
                seq_lens=d.lens, topk_blocks=topk_blocks, block_size=self.block_size
            )
            blocks = self.selector.amax_blocks(
                logits=d.scores,
                seq_lens=d.lens,
                nblocks=nblocks,
                topk_blocks=topk_blocks,
            )
            if self.can_pack_decode_candidates and not inputs.is_verify:
                candidates = _candidate_rows(
                    blocks=blocks, nblocks=nblocks, valid_lens=valid_lens, d=d
                )
            else:
                candidates = candidate_block_mask(
                    blocks=blocks, width=d.lmax, block_size=self.block_size
                )
            # Paged consumers read only decode_candidates, so the blocks' order is free.
            published = BlockIds(
                blocks=blocks,
                decode_candidates=candidates,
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
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidates=published.decode_candidates if published is not None else None,
            workspace=published.verify_workspace if published is not None else None,
            row_shard=published.row_shard if published is not None else None,
            compute_topk_plan=self.selector.needs_topk_plan,
        )
        if d is None:
            return
        assert published is not None and published.blocks.shape[0] == d.bs
        if isinstance(d, PagedDecodeScores):
            assert published.decode_candidates is not None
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
        # The SM90 dense candidate source uses replicated FP32 logits. Reuse
        # the eager prefill row-shard contract; leave other backend routes as-is.
        shard = inputs.row_shard if get_platform().is_sm90 else None
        score_data = data.narrow(shard.local_rows(data.num_rows)) if shard else data
        selected, blocks = _publish_prefill_blocks(
            data=score_data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            topk_blocks=self.topk_blocks,
            block_size=self.block_size,
            selector=self.selector,
            fast_block_topk=self.use_sm90_deep_gemm_consume,
        )
        if shard is not None:
            selected = _gather_prefill_rows(selected, data.num_rows, shard)
            blocks = _gather_prefill_rows(blocks, data.num_rows, shard)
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
        shard = inputs.row_shard
        if (
            not compact
            and max(data.lens_per_request, default=0)
            <= blocks.shape[1] * self.block_size
        ):
            # The source selected every visible block. Reuse full top-k directly.
            kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            )
            raw = inputs.out_raw_indices[: data.num_rows]
            if shard is None:
                dense_prefill_topk(data, kv, out=raw, selector=self.selector)
            else:
                sharded_dense_prefill_topk(
                    data, kv, out=raw, shard=shard, selector=self.selector
                )
            data.write_page_indices(inputs)
            return

        rows = shard.local_rows(data.num_rows) if shard else slice(None)
        score_data = data.narrow(rows) if shard else data
        blocks = blocks[rows]
        selected = score_data.empty_selection(inputs.indexer.index_topk)
        if compact:
            # An aligned share can be empty. It still participates in the
            # selection gather below, but has no repeated K rows to score.
            if score_data.num_rows:
                positions, lens = _pack_candidate_positions(
                    blocks, score_data.compress_lens, self.block_size
                )
                columns = score_data.request_starts[:, None] + positions
                slots = data.k_slots[columns.clamp_max(data.k_slots.numel() - 1)]
                kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                    inputs.layer_id, slots.flatten()
                )
                width = positions.shape[1]
                packed = msgspec.structs.replace(
                    score_data,
                    request_starts=torch.arange(
                        score_data.num_rows, device=positions.device, dtype=torch.int32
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
                        score_data.request_starts[tile],
                        selected[tile],
                        selector=self.selector,
                    )
        else:
            kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            )
            for tile, logits in score_tiles(score_data, kv):
                positions, lens = _pack_candidate_positions(
                    blocks[tile], score_data.compress_lens[tile], self.block_size
                )
                compact_scores = logits.gather(1, positions.long())
                _select_candidate_positions(
                    compact_scores,
                    positions,
                    lens,
                    score_data.request_starts[tile],
                    selected[tile],
                    selector=self.selector,
                )
        if shard is not None:
            selected = _gather_prefill_rows(selected, data.num_rows, shard)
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
        shard = inputs.row_shard if get_platform().is_sm90 else None
        num_rows = inputs.positions.numel()
        rows = shard.local_rows(num_rows) if shard else None
        if shard is not None:
            inputs.reset_outputs()
            # Gather request-local positions, not another rank's KV slots.
            score_inputs = msgspec.structs.replace(inputs, out_page_indices=None)
        else:
            score_inputs = inputs
        for request, chunks in prefill_requests(
            inputs=score_inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            candidate_blocks=published.blocks,
            candidate_block_size=self.block_size,
            query_rows=rows,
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
                    score_inputs, request, chunk, idx.masked_fill(idx < 0, request.lc)
                )
        if shard is not None:
            raw = inputs.out_raw_indices[:num_rows]
            raw.copy_(_gather_prefill_rows(raw[rows], num_rows, shard))
            if inputs.out_page_indices is not None:
                plans = inputs.index_plans
                plan = plans.get(inputs.compress_ratio) if plans is not None else None
                if plan is None:
                    plan = prefill_index_plan(inputs)
                if plan is not None:
                    flat_selection_slots(
                        raw,
                        plan.request_starts,
                        inputs.k_slots,
                        inputs.out_page_indices,
                    )


def _gather_prefill_rows(
    local: torch.Tensor, num_rows: int, shard: RowShard
) -> torch.Tensor:
    """Gather logical selections (not rank-local physical KV slots)."""
    if local.shape[1] == 0:
        return local.new_empty((num_rows, 0))
    per_rank = shard.rows_per_rank(num_rows)
    if local.shape[0] != per_rank:
        padded = local.new_full((per_rank, local.shape[1]), -1)
        padded[: local.shape[0]].copy_(local)
        local = padded
    return shard.gather(local, num_rows)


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


def _candidate_rows(
    *,
    blocks: torch.Tensor,
    nblocks: torch.Tensor,
    valid_lens: torch.Tensor,
    d: PagedDecodeScores,
) -> CandidateRows:
    # Pages are multiples of 8 * ratio tokens, so a block never crosses one and maps as
    # one position. The newest block sorts last; valid_lens cuts its unseen positions.
    phys_blocks = torch.empty_like(blocks)
    finish_paged_indexer_topk(
        indices=blocks,
        scores=d.scores,
        lengths=nblocks,
        req=d.req,
        req_table=d.req_to_token,
        page_indices=phys_blocks,
        raw_indices=None,
        ratio=d.ratio * CANDIDATE_BLOCK_SIZE,
        mask_scores=False,
    )
    lanes = torch.arange(CANDIDATE_BLOCK_SIZE, device=blocks.device, dtype=blocks.dtype)
    slots = (phys_blocks[:, :, None] * CANDIDATE_BLOCK_SIZE + lanes).flatten(1)
    req = torch.arange(d.bs, device=blocks.device)
    return CandidateRows(req=req, slots=slots, valid_lens=valid_lens)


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
