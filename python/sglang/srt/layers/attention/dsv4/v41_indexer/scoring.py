"""Index scores shared by the full top-k and both candidate schemes: the DeepGEMM
operands and flattened-K scores, the torch per-request scores, and the writes of
a selection back into pool slots."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Generator, Iterator, List, Optional, Tuple, Union

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax8_varlen
from sglang.kernels.ops.attention.dsv4.candidate_scores import (
    can_use_candidate_scores,
    candidate_scores,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    finish_paged_indexer_topk,
    flat_selection_slots,
    fp4_index_logits_decode,
    fp4_index_logits_paged,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights
from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import async_h2d, is_sail

from .types import DecodeInputs, PrefillInputs, RowShard

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


# TODO: use a per-forward mqa_logits_budget_bytes() budget that also
# leaves room for candidate block ids and block-selection scratch.
_DEEP_GEMM_SCORE_BUDGET_BYTES = 2 << 30


def _deep_gemm_score_budget_bytes() -> int:
    # The env override is SAIL-only; NVIDIA keeps the fixed budget.
    if not is_sail():
        return _DEEP_GEMM_SCORE_BUDGET_BYTES
    max_logits_mb = envs.SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB.get()
    if max_logits_mb <= 0:
        raise ValueError("SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB must be positive")
    return max_logits_mb * 1024 * 1024


class DeepGEMMDecodeData(msgspec.Struct, frozen=True):
    q_fp4: (
        torch.Tensor
    )  # [rows, 1, heads, 64] int8 (FP4) or [rows, 1, heads, 128] int8 (INT8)
    q_sf: Optional[
        torch.Tensor
    ]  # [rows, 1, heads] int32 packed ue8m0, or None for INT8
    weights: torch.Tensor  # [rows, heads] bf16/fp32 head weights
    k_cache: (
        torch.Tensor
    )  # [pages, page_size, 1, 68 or 132] uint8, the layer's index-K pool

    def paged_logits_args(self, metadata, rows=slice(None)):
        """``(q, lengths, page_table, indices)`` for ``deep_gemm_fp4_paged_mqa_logits``
        over ``rows``, ``metadata.rows_per_request`` consecutive rows per request:
        one row per token with ``indices``, else grouped by request."""
        n = metadata.rows_per_request
        q_fp4 = self.q_fp4[rows]
        lens = metadata.compressed_seq_lens[rows]
        table = metadata.page_table[rows]
        if self.q_sf is None:
            return q_fp4, lens, table, None
        q_sf = self.q_sf[rows]
        if is_sail():
            owners = metadata.request_indices
            if owners is None:
                raise ValueError("PPU MXFP4 metadata is missing query request owners")
            return (q_fp4, q_sf), lens, table, owners[rows]
        indices = metadata.deep_gemm_indices
        if indices is not None:
            return (q_fp4, q_sf), lens, table, indices[: lens.shape[0]]
        if n > 1:
            heads = q_fp4.shape[2]
            q_fp4 = q_fp4.view(-1, n, heads, 64)
            q_sf = q_sf.view(-1, n, heads)
            lens = lens.view(-1, n)
            table = table[::n]
        return (q_fp4, q_sf), lens, table, None


class DeepGEMMPrefillData(msgspec.Struct, frozen=True):
    """The rows of one request are consecutive; a selection is a flattened-K
    column, request start plus compressed position."""

    k_slots: torch.Tensor  # [columns] index-K pool slot of each flattened-K column
    request_starts: torch.Tensor  # [rows] int32, first column of the row's request
    lens_per_request: List[int]  # compressed positions at each request's newest token
    rows_per_request: List[int]  # query rows of each request
    compress_lens: torch.Tensor  # [rows] int32, compressed positions the row sees
    q_fp4: (
        torch.Tensor
    )  # [rows, heads, 64] int8 (FP4) or [rows, heads, 128] int8 (INT8)
    q_sf: Optional[torch.Tensor]  # [rows, heads] int32 packed ue8m0, or None for INT8
    weights: torch.Tensor  # [rows, heads] fp32/bf16 head weights

    @property
    def num_rows(self) -> int:
        return self.q_fp4.shape[0]

    def narrow(self, rows: slice) -> DeepGEMMPrefillData:
        """A contiguous query-row view, retaining the global flattened-K layout
        and score width. Projection stays replicated so its GEMM shape is unchanged."""
        start, stop, step = rows.indices(self.num_rows)
        if step != 1:
            raise ValueError("prefill index data requires contiguous query rows")
        request_offsets = itertools.accumulate(self.rows_per_request, initial=0)
        local_counts = [
            max(0, min(offset + count, stop) - max(offset, start))
            for offset, count in zip(request_offsets, self.rows_per_request)
        ]
        return msgspec.structs.replace(
            self,
            request_starts=self.request_starts[rows],
            rows_per_request=local_counts,
            compress_lens=self.compress_lens[rows],
            q_fp4=self.q_fp4[rows],
            q_sf=self.q_sf[rows] if self.q_sf is not None else None,
            weights=self.weights[rows],
        )

    def empty_selection(self, topk: int) -> torch.Tensor:
        return self.request_starts.new_full(
            (self.num_rows, topk), -1, dtype=torch.int32
        )

    def write_page_indices(self, inputs: PrefillInputs) -> None:
        """The pool slots of the request-local ``inputs.out_raw_indices`` rows."""
        if inputs.out_page_indices is None:
            return
        flat_selection_slots(
            inputs.out_raw_indices[: self.num_rows],
            self.request_starts,
            self.k_slots,
            inputs.out_page_indices,
        )

    def write_selection(self, selected: torch.Tensor, inputs: PrefillInputs) -> None:
        """Write flattened-K columns ``selected`` into the selection buffers."""
        num_tokens, topk = selected.shape
        chosen = selected >= 0
        if inputs.out_page_indices is not None:
            inputs.out_page_indices[:num_tokens, :topk] = torch.where(
                chosen, self.k_slots[selected.clamp_min(0)], -1
            ).to(torch.int32)
        inputs.out_raw_indices[:num_tokens, :topk] = torch.where(
            chosen, selected - self.request_starts[:, None], -1
        )


def quantize_index_q(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.quantization.fp4_indexer_quant import (
        quantize_fp4_indexer_tensor,
    )

    rows, heads = q.shape[0], q.shape[1]
    q_fp4, q_sf = quantize_fp4_indexer_tensor(q.flatten(0, 1), rne=True)
    return q_fp4.view(rows, heads, 64), q_sf.view(rows, heads)


def get_index_k_cache(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    layer_id: int,
    page_size: int,
    use_int8: bool = False,
) -> torch.Tensor:
    """The layer's index-K pool as ``[pages, page_size, 1, slot_bytes]`` uint8."""
    k_cache = token_to_kv_pool.get_index_k_with_scale_buffer(layer_id)
    assert k_cache.dim() == 2
    # fp4: 64 payload + 4 scale per slot; int8: 128 payload + 4 scale per slot
    slot_bytes = 132 if use_int8 else 68
    return k_cache.view(k_cache.shape[0], page_size, 1, slot_bytes)


def get_low_ratio_index_k(
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    inputs: PrefillInputs,
    k_slots: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if inputs.indexer.use_int8:
        return token_to_kv_pool.get_low_ratio_index_k_int8(inputs.layer_id, k_slots)
    return token_to_kv_pool.get_low_ratio_index_k_fp4(inputs.layer_id, k_slots)


def _index_q_and_weights(
    *,
    indexer: DeepseekV41Indexer,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    weights_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Index queries and head weights:
    - INT8: ``q`` ``[rows, heads, 128]`` int8, ``q_sf=None``, and ``weights``
      ``[rows, heads]`` with per-head Q quant scales folded in.
    - FP4: ``q`` ``[rows, heads, 64]`` int8, ``q_sf`` ``[rows, heads]`` packed
      ue8m0 scales, and ``weights`` ``[rows, heads]``."""
    rows, heads = x.shape[0], indexer.n_local_heads
    if indexer.use_int8:
        from sglang.kernels.ops.attention.dsv4.int8_indexer import (
            index_q_rope_int8_quant_weights,
            quantize_query,
        )

        if weights_dtype is None:
            from sglang.kernels.ops.attention.dsv4.index_logits import (
                index_weights_dtype,
            )

            weights_dtype = index_weights_dtype()
        if (
            q_lora.is_cuda
            and indexer.index_head_dim == 128
            and 0 <= indexer.rope_head_dim <= 128
            and indexer.rope_head_dim % 2 == 0
        ):
            q_raw, _ = indexer.wq_b(q_lora)
            q_raw = q_raw.view(rows, heads, indexer.index_head_dim)
            if q_raw.dtype == torch.bfloat16:
                q_int8, weights = index_q_rope_int8_quant_weights(
                    q_raw,
                    freqs_cis,
                    positions,
                    indexer.rope_head_dim,
                    indexer.head_weights_raw(x),
                    indexer.head_weight_scale,
                    weights_dtype=weights_dtype,
                )
                return q_int8, None, weights
            from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

            q = (
                rope_tail(q_raw, freqs_cis[positions], indexer.rope_head_dim)
                if indexer.rope_head_dim > 0
                else q_raw
            )
        else:
            q = indexer.queries(q_lora, freqs_cis, positions=positions)
        q_int8, weights = quantize_query(q, indexer.head_weights(x))
        return q_int8, None, weights.to(weights_dtype)
    q, _ = indexer.wq_b(q_lora)
    q_fp4, q_sf, weights = index_q_rope_pack_weights(
        q.view(rows, heads, indexer.index_head_dim),
        torch.view_as_real(freqs_cis).flatten(-2),
        positions,
        indexer.head_weights_raw(x),
        indexer.head_weight_scale,
    )
    return q_fp4.view(rows, heads, 64), q_sf.view(rows, heads), weights


def get_deep_gemm_decode_data(
    inputs: DecodeInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    *,
    weights_dtype: Optional[torch.dtype] = None,
) -> DeepGEMMDecodeData:
    indexer = inputs.indexer
    # The kernel sums head scores locally, so the indexer heads must be replicated.
    assert indexer.n_local_heads == indexer.n_heads
    q_fp4, q_sf, weights = _index_q_and_weights(
        indexer=indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
        weights_dtype=weights_dtype,
    )
    bs = q_fp4.shape[0]
    q_fp4 = q_fp4.view(bs, 1, indexer.n_local_heads, q_fp4.shape[-1])
    if q_sf is not None:
        q_sf = q_sf.view(bs, 1, indexer.n_local_heads)

    k_cache = get_index_k_cache(
        token_to_kv_pool=token_to_kv_pool,
        layer_id=inputs.layer_id,
        page_size=inputs.paged_metadata.compressed_page_size,
        use_int8=indexer.use_int8,
    )
    return DeepGEMMDecodeData(q_fp4, q_sf, weights, k_cache)


def prefill_k_slots(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens_cpu: List[int],
    ratio: int,
) -> torch.Tensor:
    """[columns] int64 index-K pool slot of each flattened-K column: request by
    request, the compressed positions visible at its newest token."""
    device = req_pool_indices.device
    lens_per_request = [s // ratio for s in seq_lens_cpu]
    columns = sum(lens_per_request)
    starts = list(itertools.accumulate(lens_per_request, initial=0))[:-1]
    lens = async_h2d(lens_per_request, dtype=torch.int64, device=device)
    starts_dev = async_h2d(starts, dtype=torch.int64, device=device)
    request = torch.repeat_interleave(
        torch.arange(len(lens_per_request), device=device), lens, output_size=columns
    )
    position = torch.arange(columns, device=device) - starts_dev[request]
    pool_rows = req_pool_indices.to(torch.int64)[request]
    return req_to_token[pool_rows, position * ratio].to(torch.int64) // ratio


class PrefillIndexPlan(msgspec.Struct, frozen=True):
    """The batch-only part of DeepGEMMPrefillData, the same in every layer of one
    compress ratio."""

    request_starts: torch.Tensor  # [rows] int32, first column of the row's request
    lens_per_request: List[int]  # compressed positions at each request's newest token
    compress_lens: torch.Tensor  # [rows] int32, compressed positions the row sees


def prefill_index_plan(inputs: PrefillInputs) -> Optional[PrefillIndexPlan]:
    """None when the chunk has no row or no visible compressed position."""
    ratio = inputs.compress_ratio
    pos = inputs.positions
    assert (
        inputs.seq_lens_cpu is not None
        and inputs.rows_per_request is not None
        and inputs.rows_per_request_device is not None
    ), "the DeepGEMM prefill indexer needs the CPU length vectors"
    device = pos.device
    # Visible compressed positions per request; (pos + 1) // ratio bounds each row.
    lens_per_request = [s // ratio for s in inputs.seq_lens_cpu]
    columns = sum(lens_per_request)
    num_tokens = pos.shape[0]
    if columns == 0 or num_tokens == 0:
        return None
    starts = list(itertools.accumulate(lens_per_request, initial=0))[:-1]
    starts_dev = async_h2d(starts, dtype=torch.int32, device=device)
    return PrefillIndexPlan(
        request_starts=torch.repeat_interleave(
            starts_dev,
            inputs.rows_per_request_device.to(torch.int64),
            output_size=num_tokens,
        ),
        lens_per_request=lens_per_request,
        compress_lens=((pos + 1) // ratio).to(torch.int32),
    )


def get_deep_gemm_prefill_data(
    inputs: PrefillInputs,
    *,
    weights_dtype: Optional[torch.dtype] = None,
) -> Optional[DeepGEMMPrefillData]:
    """None when the chunk has no row or no visible compressed position."""
    ratio = inputs.compress_ratio
    plans = inputs.index_plans
    if plans is not None and ratio in plans:
        plan = plans[ratio]
    else:
        plan = prefill_index_plan(inputs)
        if plans is not None:
            plans[ratio] = plan
    if plan is None:
        return None
    q_fp4, q_sf, weights = _index_q_and_weights(
        indexer=inputs.indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
        weights_dtype=weights_dtype,
    )
    return DeepGEMMPrefillData(
        k_slots=inputs.k_slots,
        request_starts=plan.request_starts,
        lens_per_request=plan.lens_per_request,
        rows_per_request=inputs.rows_per_request,
        compress_lens=plan.compress_lens,
        q_fp4=q_fp4,
        q_sf=q_sf,
        weights=weights,
    )


def score_tiles(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
) -> Generator[Tuple[slice, torch.Tensor], None, None]:
    """Score tiles whose row slices are relative to this data's query-row view."""
    q = data.q_fp4 if data.q_sf is None else (data.q_fp4, data.q_sf)
    yield from flat_index_logits_tiles(
        q=q,
        kv=kv,
        weights=data.weights,
        starts=data.request_starts,
        lengths=data.compress_lens,
        context_lengths=data.lens_per_request,
        budget_bytes=_deep_gemm_score_budget_bytes()
        if is_sail()
        else _prefill_score_budget_bytes(_DEEP_GEMM_SCORE_BUDGET_BYTES),
    )


def topk_ragged(
    logits: torch.Tensor,
    lens: torch.Tensor,
    *,
    out: torch.Tensor,
    offsets: torch.Tensor,
) -> None:
    """Top-k of each row's first ``lens`` columns plus ``offsets`` into ``out``,
    ``-1`` padded, unordered: DeepSelect for bf16 logits, top-k v2 for fp32."""
    if logits.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.deep_select import topk

        topk(
            logits,
            out.shape[1],
            end=lens,
            output_idx=out,
            output_idx_offset=offsets,
            idx_oob_fill_value=-1,
        )
        return
    from sglang.kernels.ops.attention.dsv4 import topk_transform_ragged_v2

    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out)


def select_prefill_block_ids(
    logits: torch.Tensor,
    lens: torch.Tensor,
    nblocks: torch.Tensor,
    out: torch.Tensor,
    *,
    offsets: torch.Tensor,
) -> None:
    """Select size-8 blocks by their maximum score, keeping the newest block."""
    width = (logits.shape[1] + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    keys = logits.new_empty(
        (logits.shape[0], (width + 3) // 4 * 4), dtype=torch.float32
    )
    amax8_varlen(logits, lens, out=keys)
    topk_ragged(keys, nblocks, out=out, offsets=offsets)


def dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
    two_level: bool = False,
) -> None:
    """Request-local compressed positions into ``out``, ``-1`` padded, unordered.

    ``two_level`` selects through the candidate structure -- block maxima, then
    only the kept blocks -- instead of a full-width top-k. That is exact here
    because nothing is published: the block window is ``k + 1`` (one slot reserves the newest block), so the
    second level reads ``(k + 1) * 8`` of the row's columns instead of all of them.
    """
    from sglang.kernels.ops.attention.dsv4 import topk_transform_candidates

    # Score columns are request-relative, so a zero offset emits request-local positions.
    zero_offsets = torch.zeros_like(data.request_starts)
    two_level = two_level and 0 < out.shape[1] < 2048
    if two_level:
        from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
            candidate_block_ids,
        )
        from sglang.kernels.ops.attention.dsv4.candidate_table import (
            CANDIDATE_BLOCK_SIZE,
        )

    for tile, logits in score_tiles(data, kv):
        lens = data.compress_lens[tile]
        if two_level and logits.dtype == torch.float32:
            nblocks = (lens + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
            blocks = candidate_block_ids(logits, lens, nblocks, out.shape[1] + 1)
            topk_transform_candidates(
                logits,
                lens,
                blocks,
                out_offsets=zero_offsets[tile],
                out_indices=out[tile],
            )
            del blocks
        else:
            topk_ragged(logits, lens, out=out[tile], offsets=zero_offsets[tile])
        # Free this tile's logits before the generator scores the next one.
        del logits


def sharded_dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
    shard: RowShard,
    two_level: bool = False,
) -> None:
    """``dense_prefill_topk`` over this rank's share of the rows, all-gathered
    into ``out`` for every row."""
    num_rows = data.num_rows
    local = out.new_full((shard.rows_per_rank(num_rows), out.shape[1]), -1)
    dense_prefill_topk(
        data.narrow(shard.local_rows(num_rows)), kv, out=local, two_level=two_level
    )
    out.copy_(shard.gather(local, num_rows))


# ---------- torch ----------


# Arbitrary cap on one bf16 [rows, heads, lc] score chunk; transients run ~3x this.
_TORCH_SCORE_BUDGET_BYTES = 1 << 30


def _prefill_score_budget_bytes(default: int) -> int:
    if envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.get():
        return 2 << 30
    return default


class RequestScores(msgspec.Struct, frozen=True):
    lc: int  # compressed positions visible at its newest row
    k: int
    columns: torch.Tensor  # arange(lc)
    tok: torch.Tensor  # [rows_b] its query rows in the chunk
    lens: torch.Tensor  # [rows_b] compressed positions each row sees
    slots: torch.Tensor  # [lc] index-K pool slot of each position


class ChunkScores(msgspec.Struct, frozen=True):
    rows: slice  # into the request's rows
    tok: torch.Tensor
    lens: torch.Tensor
    # FP32 [rows, lc] position scores or [rows, candidate_width] in block order;
    # invalid positions or candidate columns are -inf.
    scores: torch.Tensor
    candidate_only: bool = False


class DecodeScores(msgspec.Struct, frozen=True):
    bs: int
    lmax: int
    lens: torch.Tensor  # [bs]
    slots: Optional[torch.Tensor]  # fallback [bs, lmax]
    scores: torch.Tensor  # [bs, lmax]
    page_table: Optional[torch.Tensor] = None
    page_size: int = 0
    row_start: int = 0  # first batch row of a paged plan chunk


def prefill_requests(
    *,
    inputs: PrefillInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> Iterator[tuple[RequestScores, Iterator[ChunkScores]]]:
    """Requests with nothing visible yet are skipped."""
    pool = token_to_kv_pool
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    req, pos = inputs.req_rows, inputs.positions
    if req is None:
        # CP query rows are rank-local and remain grouped by request.
        assert inputs.rows_per_request is not None
        repeats = inputs.rows_per_request_device
        if repeats is None:
            repeats = async_h2d(
                inputs.rows_per_request, dtype=torch.int32, device=pos.device
            )
        req = torch.repeat_interleave(
            inputs.req_pool_indices, repeats, output_size=pos.numel()
        )
    assert inputs.seq_lens_cpu is not None
    # First flattened-K column of each request row, as inputs.k_slots lays them out.
    k_starts = dict(
        zip(
            inputs.req_pool_indices.tolist(),
            itertools.accumulate((s // ratio for s in inputs.seq_lens_cpu), initial=0),
        )
    )
    inputs.reset_outputs()
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    # A compressed position is visible once the query has passed its last token.
    compress_lens = (pos + 1) // ratio
    topk = indexer.index_topk
    for r in torch.unique_consecutive(req).tolist():
        tok = (req == r).nonzero().squeeze(1)
        lens = compress_lens[tok]
        lc = int(lens.max().item())
        if lc == 0:
            continue
        j = torch.arange(lc, device=pos.device)
        slots = inputs.k_slots[k_starts[r] : k_starts[r] + lc]
        # Dequantize only this request's visible K rows; the table is pool-sized.
        if getattr(indexer, "use_int8", False):
            from sglang.kernels.ops.attention.dsv4.int8_indexer import (
                gather_int8_index_k,
            )

            index_k = gather_int8_index_k(
                pool.get_index_k_with_scale_buffer(inputs.layer_id),
                slots,
                pool.get_index_k_page_size(ratio),
            )
        else:
            index_k = pool.get_low_ratio_index_k_dequant(inputs.layer_id, slots)
            # Keep BF16 GEMM output rows aligned for Hopper tensor-core kernels.
            # Pad K once per request; padded positions never enter selection.
            if index_k.is_cuda and index_k.dtype == torch.bfloat16 and lc >= 1024:
                score_width = (lc + 63) // 64 * 64
                if score_width != lc:
                    index_k = torch.nn.functional.pad(
                        index_k, (0, 0, 0, score_width - lc)
                    )
        request = RequestScores(
            lc=lc, k=min(topk, lc), columns=j, tok=tok, lens=lens, slots=slots
        )
        yield (
            request,
            _score_chunks(
                indexer=indexer,
                q=q,
                weights=weights,
                index_k=index_k,
                request=request,
                candidate_blocks=candidate_blocks,
                candidate_block_size=candidate_block_size,
            ),
        )


def _score_chunks(
    *,
    indexer: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    request: RequestScores,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> Iterator[ChunkScores]:
    lc, j = request.lc, request.columns
    candidate_width = (
        candidate_blocks.shape[1] * candidate_block_size
        if candidate_blocks is not None
        else 0
    )
    candidate_only = not getattr(
        indexer, "use_int8", False
    ) and can_use_candidate_scores(q, index_k, weights, candidate_width, lc)
    if getattr(indexer, "use_int8", False):
        from sglang.kernels.ops.attention.dsv4.int8_indexer import (
            int8_index_logits,
            int8_logits_rows_per_chunk,
        )
        from sglang.srt.environ import envs

        max_logits_mb = envs.SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB.get()
        if max_logits_mb <= 0:
            raise ValueError("SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB must be positive")
        rows_per_chunk = int8_logits_rows_per_chunk(lc, max_logits_mb * 1024 * 1024)
    else:
        # Only the BF16 path has a tensor K. INT8 uses (K, scales), and its
        # separate logits budget above depends on the visible request width.
        score_width = candidate_width if candidate_only else index_k.shape[0]
        rows_per_chunk = max(
            1,
            _prefill_score_budget_bytes(_TORCH_SCORE_BUDGET_BYTES)
            // (q.shape[1] * score_width * 2),
        )
    for start in range(0, request.tok.numel(), rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        tok_c, lens_c = request.tok[rows], request.lens[rows]
        if getattr(indexer, "use_int8", False):
            s = int8_index_logits(q[tok_c], weights[tok_c], index_k, lens_c)[:, :lc]
            s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
        elif candidate_only:
            s = candidate_scores(
                q[tok_c],
                index_k,
                weights[tok_c],
                candidate_blocks[tok_c],
                lens_c,
                candidate_block_size,
            )
        else:
            s = indexer.scores(q[tok_c], index_k, weights[tok_c])[:, :lc]
            s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
        yield ChunkScores(
            rows=rows, tok=tok_c, lens=lens_c, scores=s, candidate_only=candidate_only
        )


def write_prefill(
    inputs: PrefillInputs,
    request: RequestScores,
    chunk: ChunkScores,
    idx: torch.Tensor,
) -> None:
    k, lc = request.k, request.lc
    idx = idx.sort(dim=-1).values
    reach = idx < chunk.lens[:, None]
    if inputs.out_page_indices is not None:
        inputs.out_page_indices[chunk.tok, :k] = torch.where(
            reach, request.slots[idx.clamp_max(lc - 1)], -1
        ).to(torch.int32)
    inputs.out_raw_indices[chunk.tok, :k] = torch.where(reach, idx, -1).to(torch.int32)


class PagedDecodeScores(msgspec.Struct, frozen=True):
    """Paged decode scores with graph-stable capacity ``lmax``.

    Only positions below each device-side ``lens`` are initialized. Top-k
    consumers must respect those lengths. With ``has_candidate_mask``, masked
    positions have -inf scores and must be discarded during selection writeback.
    """

    bs: int
    lmax: int
    lens: torch.Tensor
    scores: torch.Tensor
    req: torch.Tensor
    req_to_token: torch.Tensor
    ratio: int
    plan: Optional[torch.Tensor]  # None when the caller skips the top-k v2 plan
    has_candidate_mask: bool


def decode_score_chunks(
    *,
    inputs: DecodeInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    candidate_mask: Optional[torch.Tensor] = None,
    compute_topk_plan: bool = True,
) -> Iterator[DecodeScores | PagedDecodeScores]:
    """Score one metadata row chunk at a time; yield nothing when no row is visible."""
    pool = token_to_kv_pool
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    req, pos = inputs.req_rows, inputs.positions
    paged = get_platform().is_sm90 and not is_sail()
    bs = req.shape[0]
    assert pos.shape[0] == bs, (
        f"decode expects one token per request, {pos.shape=} {bs=}"
    )
    inputs.reset_outputs()
    if bs == 0:
        return
    lens = (pos + 1) // ratio
    metadata = inputs.paged_metadata
    # V4 reserves the replay bound in metadata; visibility stays on device.
    # A capture-time length read would both synchronize and truncate replay.
    lmax = min(metadata.max_compressed_seq_len, req_to_token.shape[1] // ratio)
    if lmax == 0:
        return
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    if paged:
        lens = lens.to(torch.int32)
        # Prepare the device-side plan before scoring, away from its top-k consumer.
        plan = plan_topk_v2(lens) if compute_topk_plan else None
        scores = fp4_index_logits_paged(
            q,
            weights,
            req,
            req_to_token,
            lens,
            table,
            table.shape[1] // 68,
            lmax,
            ratio,
            candidate_mask,
        )
        yield PagedDecodeScores(
            bs=bs,
            lmax=lmax,
            lens=lens,
            scores=scores,
            req=req,
            req_to_token=req_to_token,
            ratio=ratio,
            plan=plan,
            has_candidate_mask=candidate_mask is not None,
        )
        return

    j = torch.arange(lmax, device=pos.device)
    if not is_sail():
        valid = j[None, :] < lens[:, None]
        slots = (
            req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
        )
        slots = slots.masked_fill(~valid, 0)
        scores = fp4_index_logits_decode(
            q, weights, slots, lens, table, table.shape[1] // 68
        )
        scores.masked_fill_(~valid, -torch.inf)
        yield DecodeScores(bs=bs, lmax=lmax, lens=lens, slots=slots, scores=scores)
        return

    from sglang.kernels.ops.attention.dsv4.index_logits import (
        deep_gemm_fp4_paged_mqa_logits,
    )
    from sglang.kernels.ops.attention.dsv4.int8_indexer import (
        int8_paged_index_logits,
    )

    if not indexer.use_int8:
        q_fp4, q_sf = quantize_index_q(q)
        k_cache = get_index_k_cache(
            token_to_kv_pool=pool,
            layer_id=inputs.layer_id,
            page_size=metadata.compressed_page_size,
        )

    def score_rows(rows, plan):
        if indexer.use_int8:
            # Weighted PPU schedules use one query per row, so chunks may split
            # an MTP request; forward metadata supplies the matching chunk plan.
            return int8_paged_index_logits(
                q[rows],
                weights[rows],
                table,
                metadata.compressed_seq_lens[rows],
                metadata.page_table[rows],
                plan,
                metadata.max_compressed_seq_len,
                metadata.compressed_page_size,
                rows_per_request=metadata.rows_per_request,
            )[:, :lmax]
        return deep_gemm_fp4_paged_mqa_logits(
            (q_fp4[rows].unsqueeze(1), q_sf[rows].unsqueeze(1)),
            k_cache,
            weights[rows],
            metadata.compressed_seq_lens[rows],
            metadata.page_table[rows],
            plan,
            metadata.max_compressed_seq_len,
            indices=req[rows],
        )[:, :lmax]

    for rows, plan in metadata.row_chunks():
        rows = slice(rows.start, min(rows.stop, bs))
        if rows.start >= bs:
            break
        scores = score_rows(rows, plan)
        chunk_lens = lens[rows]
        scores.masked_fill_(j[None, :] >= chunk_lens[:, None], -torch.inf)
        yield DecodeScores(
            bs=rows.stop - rows.start,
            lmax=lmax,
            lens=chunk_lens,
            slots=None,
            scores=scores,
            page_table=metadata.page_table[rows],
            page_size=metadata.compressed_page_size,
            row_start=rows.start,
        )
        # The consumer drops its reference first; release this chunk's logits
        # before the next chunk is scored.
        del scores


def select_decode(
    inputs: DecodeInputs, d: DecodeScores | PagedDecodeScores, topk: int
) -> None:
    k = min(topk, d.lmax)
    if isinstance(d, PagedDecodeScores):
        assert d.plan is not None, "paged select_decode needs the top-k v2 plan"
        idx = torch.empty((d.bs, k), dtype=torch.int32, device=d.scores.device)
        topk_transform_paged_v2(d.scores, d.lens, None, idx, 1, d.plan)
        finish_paged_indexer_topk(
            idx,
            d.scores,
            d.lens,
            d.req,
            d.req_to_token,
            inputs.out_page_indices,
            None,
            d.ratio,
            d.has_candidate_mask,
        )
    else:
        write_decode(inputs, d, d.scores.topk(k, dim=-1, sorted=False).indices)


def write_decode(inputs: DecodeInputs, d: DecodeScores, idx: torch.Tensor) -> None:
    k = idx.shape[1]
    idx = idx.sort(dim=-1).values
    reach = idx < d.lens[:, None]
    clamped = idx.clamp_max(d.lmax - 1)
    if d.page_table is not None:
        selected_slots = d.page_table.gather(1, clamped // d.page_size).to(torch.int64)
        selected_slots = selected_slots * d.page_size + clamped % d.page_size
    else:
        assert d.slots is not None
        selected_slots = d.slots.gather(1, clamped)
    rows = slice(d.row_start, d.row_start + d.bs)
    inputs.out_page_indices[rows, :k] = torch.where(reach, selected_slots, -1).to(
        torch.int32
    )
