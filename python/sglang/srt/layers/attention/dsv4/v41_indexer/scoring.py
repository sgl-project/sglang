"""Index scores shared by the full top-k and both candidate schemes: the DeepGEMM
operands and flattened-K scores, the torch per-request scores, and the writes of
a selection back into pool slots."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Generator, Iterator, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_scores import (
    can_use_candidate_scores,
    candidate_scores,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    VerifyWorkspace,
    finish_paged_indexer_topk,
    finish_prefill_indexer_topk,
    flat_selection_slots,
    fp4_index_logits_decode,
    fp4_index_logits_paged,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights
from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles
from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import async_h2d

from .types import DecodeInputs, PrefillInputs, RowShard

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

# TODO: use a per-forward mqa_logits_budget_bytes() budget that also
# leaves room for candidate block ids and block-selection scratch.
_DEEP_GEMM_SCORE_BUDGET_BYTES = 2 << 30


class DeepGEMMDecodeData(msgspec.Struct, frozen=True):
    q_fp4: torch.Tensor  # [rows, 1, heads, 64] int8, packed fp4
    q_sf: torch.Tensor  # [rows, 1, heads] int32, packed ue8m0
    weights: torch.Tensor  # [rows, heads] bf16/fp32 head weights
    k_cache: torch.Tensor  # [pages, page_size, 1, 68] uint8, the layer's index-K pool

    def paged_logits_args(self, metadata, rows=slice(None)):
        """``(q, lengths, page_table, indices)`` for ``deep_gemm_fp4_paged_mqa_logits``
        over ``rows``, ``metadata.rows_per_request`` consecutive rows per request:
        one row per token with ``indices``, else grouped by request."""
        n = metadata.rows_per_request
        q_fp4, q_sf = self.q_fp4[rows], self.q_sf[rows]
        lens = metadata.compressed_seq_lens[rows]
        table = metadata.page_table[rows]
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
    q_fp4: torch.Tensor  # [rows, heads, 64] int8, packed fp4
    q_sf: torch.Tensor  # [rows, heads] int32, packed ue8m0
    weights: torch.Tensor  # [rows, heads] fp32 head weights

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
            q_sf=self.q_sf[rows],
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
) -> torch.Tensor:
    """The layer's index-K pool as ``[pages, page_size, 1, 68]`` uint8."""
    k_cache = token_to_kv_pool.get_index_k_with_scale_buffer(layer_id)
    assert k_cache.dim() == 2
    # fp4: 64 payload + 4 scale per slot
    return k_cache.view(k_cache.shape[0], page_size, 1, 68)


def index_q_and_weights(
    *,
    indexer: DeepseekV41Indexer,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    head_weights_raw: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4 index queries ``[rows, heads, 64]`` int8 with ``[rows, heads]`` packed
    ue8m0 scales, and fp32 head weights ``[rows, heads]``. ``head_weights_raw`` is
    ``indexer.head_weights_raw(x)`` when the caller already projected it."""
    rows, heads = x.shape[0], indexer.n_local_heads
    q, _ = indexer.wq_b(q_lora)
    q_fp4, q_sf, weights = index_q_rope_pack_weights(
        q.view(rows, heads, indexer.index_head_dim),
        torch.view_as_real(freqs_cis).flatten(-2),
        positions,
        indexer.head_weights_raw(x) if head_weights_raw is None else head_weights_raw,
        indexer.head_weight_scale,
    )
    return q_fp4.view(rows, heads, 64), q_sf.view(rows, heads), weights


def get_deep_gemm_decode_data(
    inputs: DecodeInputs, token_to_kv_pool: DeepSeekV4TokenToKVPool
) -> DeepGEMMDecodeData:
    indexer = inputs.indexer
    # The kernel sums head scores locally, so the indexer heads must be replicated.
    assert indexer.n_local_heads == indexer.n_heads
    if inputs.index_q is not None:
        q_fp4, q_sf, weights = inputs.index_q
    else:
        q_fp4, q_sf, weights = index_q_and_weights(
            indexer=indexer,
            x=inputs.x,
            q_lora=inputs.q_lora,
            freqs_cis=inputs.freqs_cis,
            positions=inputs.positions,
        )
    bs = q_fp4.shape[0]
    q_fp4 = q_fp4.view(bs, 1, indexer.n_local_heads, 64)
    q_sf = q_sf.view(bs, 1, indexer.n_local_heads)

    # Index pool page (64 slots); metadata.page_table is expanded to match.
    k_cache = get_index_k_cache(
        token_to_kv_pool=token_to_kv_pool,
        layer_id=inputs.layer_id,
        page_size=inputs.paged_metadata.compressed_page_size,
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


def get_deep_gemm_prefill_data(inputs: PrefillInputs) -> Optional[DeepGEMMPrefillData]:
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
    q_fp4, q_sf, weights = index_q_and_weights(
        indexer=inputs.indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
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
    yield from flat_index_logits_tiles(
        q=(data.q_fp4, data.q_sf),
        kv=kv,
        weights=data.weights,
        starts=data.request_starts,
        lengths=data.compress_lens,
        context_lengths=data.lens_per_request,
        budget_bytes=_prefill_score_budget_bytes(_DEEP_GEMM_SCORE_BUDGET_BYTES),
    )


def dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
    selector: TopKSelector,
) -> None:
    """Request-local compressed positions of the data's query rows into
    ``out``, one ``out`` row per scored row, ``-1`` padded, unordered."""
    lens = data.compress_lens
    # Score columns are request-relative, so a zero offset emits request-local positions.
    zero_offsets = selector.zero_offsets(lens)
    for tile, logits in score_tiles(data, kv):
        selector.ragged(
            logits,
            lens[tile],
            out=out[tile],
            offsets=None if zero_offsets is None else zero_offsets[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits


def sharded_dense_prefill_topk(
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    *,
    out: torch.Tensor,
    shard: RowShard,
    selector: TopKSelector,
) -> None:
    """``dense_prefill_topk`` over this rank's share of the rows, all-gathered
    into ``out`` for every row."""
    num_rows = data.num_rows
    local = out.new_full((shard.rows_per_rank(num_rows), out.shape[1]), -1)
    dense_prefill_topk(
        data.narrow(shard.local_rows(num_rows)), kv, out=local, selector=selector
    )
    out.copy_(shard.gather(local, num_rows))


# ---------- torch ----------


# Arbitrary soft cap on one BF16 [rows, heads, lc] score chunk.
_TORCH_SCORE_BUDGET_BYTES = 1 << 30


def _prefill_score_budget_bytes(default: Optional[int] = None) -> int:
    if envs.SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET.get():
        return 2 << 30
    return _TORCH_SCORE_BUDGET_BYTES if default is None else default


class RequestScores(msgspec.Struct, frozen=True):
    lc: int  # compressed positions visible at its newest row
    k: int
    columns: torch.Tensor  # arange(lc)
    tok: torch.Tensor  # [rows_b] its query rows in the chunk
    lens: torch.Tensor  # [rows_b] compressed positions each row sees
    slots: torch.Tensor  # [lc] index-K pool slot of each position
    # Contiguous row span into the batch when the request's rows are adjacent;
    # enables zero-copy slice views instead of aten::index gathers/scatters.
    row_slice: Optional[slice] = None


class ChunkScores(msgspec.Struct, frozen=True):
    rows: slice  # into the request's rows
    tok: torch.Tensor
    lens: torch.Tensor
    # FP32 [rows, lc] position scores or [rows, candidate_width] in block order;
    # invalid positions or candidate columns are -inf.
    scores: torch.Tensor
    candidate_only: bool = False
    row_slice: Optional[slice] = None


class _TorchPrefillRequest(msgspec.Struct, frozen=True):
    k_start: int
    lc: int
    tok: torch.Tensor
    row_slice: Optional[slice] = None


class _TorchPrefillPlan(msgspec.Struct, frozen=True):
    """Per-request spans and compressed lengths for the torch prefill path,
    computed with at most one batched host transfer and reused across every
    layer of the same compress ratio in a forward pass."""

    compress_lens: torch.Tensor
    columns: torch.Tensor
    requests: Tuple[_TorchPrefillRequest, ...]
    positions_ref: torch.Tensor
    pos_ptr: int
    pos_numel: int
    req_ref: Optional[torch.Tensor]
    req_ptr: Optional[int]
    req_pool_ref: torch.Tensor
    req_pool_ptr: int
    seq_lens_cpu: Tuple[int, ...]
    rows_per_request: Optional[Tuple[int, ...]]
    row_k_starts: Optional[torch.Tensor] = None

    def matches(self, inputs: PrefillInputs) -> bool:
        req = inputs.req_rows
        rows_key = (
            tuple(inputs.rows_per_request)
            if inputs.rows_per_request is not None
            else None
        )
        seq_key = tuple(inputs.seq_lens_cpu) if inputs.seq_lens_cpu is not None else ()
        return (
            inputs.positions.data_ptr() == self.pos_ptr
            and inputs.positions.numel() == self.pos_numel
            and (req is None) == (self.req_ptr is None)
            and (req is None or req.data_ptr() == self.req_ptr)
            and inputs.req_pool_indices.data_ptr() == self.req_pool_ptr
            and seq_key == self.seq_lens_cpu
            and rows_key == self.rows_per_request
        )


def _build_torch_prefill_plan(inputs: PrefillInputs) -> _TorchPrefillPlan:
    ratio = inputs.compress_ratio
    req, pos = inputs.req_rows, inputs.positions
    device = pos.device
    num_rows = pos.numel()
    assert inputs.seq_lens_cpu is not None
    seq_key = tuple(inputs.seq_lens_cpu)
    rows_key = (
        tuple(inputs.rows_per_request) if inputs.rows_per_request is not None else None
    )
    compress_lens = (pos + 1) // ratio

    def _finish(
        req_plans: List[_TorchPrefillRequest],
        row_k_starts: Optional[torch.Tensor] = None,
    ) -> _TorchPrefillPlan:
        max_lc = max((p.lc for p in req_plans), default=0)
        columns = torch.arange(max_lc, device=device)
        return _TorchPrefillPlan(
            compress_lens=compress_lens,
            columns=columns,
            requests=tuple(req_plans),
            positions_ref=pos,
            pos_ptr=pos.data_ptr(),
            pos_numel=num_rows,
            req_ref=req,
            req_ptr=None if req is None else req.data_ptr(),
            req_pool_ref=inputs.req_pool_indices,
            req_pool_ptr=inputs.req_pool_indices.data_ptr(),
            seq_lens_cpu=seq_key,
            rows_per_request=rows_key,
            row_k_starts=row_k_starts,
        )

    if num_rows == 0:
        return _finish([])

    # Fast path: contiguous request spans from CPU rows_per_request + seq_lens_cpu.
    # Computes all per-request max compressed lengths in a single scatter_reduce
    # and transfers them in one batched D2H copy (0 per-request .nonzero()/.item()).
    rows_per_request = inputs.rows_per_request
    num_reqs = len(inputs.seq_lens_cpu)
    if (
        rows_per_request is not None
        and len(rows_per_request) == num_reqs
        and inputs.req_pool_indices.numel() == num_reqs
        and sum(rows_per_request) == num_rows
    ):
        repeats = inputs.rows_per_request_device
        if repeats is None:
            repeats = async_h2d(rows_per_request, dtype=torch.int64, device=device)
        else:
            repeats = repeats.to(torch.int64)
        row_to_req = torch.repeat_interleave(
            torch.arange(num_reqs, device=device, dtype=torch.int64),
            repeats,
            output_size=num_rows,
        )
        lc_per_req = torch.zeros(num_reqs, dtype=torch.int64, device=device)
        lc_per_req.scatter_reduce_(
            0,
            row_to_req,
            compress_lens.to(torch.int64),
            reduce="amax",
            include_self=True,
        )
        if req is None:
            matches_layout = True
            lc_list = lc_per_req.tolist()
        else:
            expected_req = inputs.req_pool_indices.to(req.dtype)[row_to_req]
            matches_flag = (req == expected_req).all().to(torch.int64).unsqueeze(0)
            packed = torch.cat((matches_flag, lc_per_req)).tolist()
            matches_layout = bool(packed[0])
            lc_list = packed[1:]

        if matches_layout:
            k_starts = list(
                itertools.accumulate(
                    (s // ratio for s in inputs.seq_lens_cpu), initial=0
                )
            )
            k_starts_dev = async_h2d(k_starts[:-1], dtype=torch.int64, device=device)
            row_k_starts = k_starts_dev[row_to_req]
            all_tok = torch.arange(num_rows, dtype=torch.int64, device=device)
            req_plans: List[_TorchPrefillRequest] = []
            offset = 0
            for i, n_rows in enumerate(rows_per_request):
                row_start = offset
                row_end = offset + n_rows
                offset = row_end
                lc = int(lc_list[i])
                if n_rows == 0 or lc <= 0:
                    continue
                req_plans.append(
                    _TorchPrefillRequest(
                        k_start=k_starts[i],
                        lc=lc,
                        tok=all_tok[row_start:row_end],
                        row_slice=slice(row_start, row_end),
                    )
                )
            return _finish(req_plans, row_k_starts=row_k_starts)

    # General fallback when rows_per_request is absent or req_rows is reordered:
    # still batch all group metadata and max lengths instead of syncing per request.
    if req is None:
        assert rows_per_request is not None
        repeats = inputs.rows_per_request_device
        if repeats is None:
            repeats = async_h2d(rows_per_request, dtype=torch.int32, device=device)
        req = torch.repeat_interleave(
            inputs.req_pool_indices, repeats, output_size=num_rows
        )
    uniq_reqs, inv, counts = torch.unique_consecutive(
        req, return_inverse=True, return_counts=True
    )
    num_groups = uniq_reqs.numel()
    lc_per_group = torch.zeros(num_groups, dtype=torch.int64, device=device)
    lc_per_group.scatter_reduce_(
        0,
        inv,
        compress_lens.to(torch.int64),
        reduce="amax",
        include_self=True,
    )
    packed = torch.cat(
        (
            inputs.req_pool_indices.to(torch.int64),
            uniq_reqs.to(torch.int64),
            counts.to(torch.int64),
            lc_per_group,
        )
    ).tolist()
    n_pool = inputs.req_pool_indices.numel()
    pool_ids = packed[:n_pool]
    uniq_list = packed[n_pool : n_pool + num_groups]
    counts_list = packed[n_pool + num_groups : n_pool + 2 * num_groups]
    lc_list = packed[n_pool + 2 * num_groups :]

    k_starts_map = dict(
        zip(
            pool_ids,
            itertools.accumulate((s // ratio for s in inputs.seq_lens_cpu), initial=0),
        )
    )
    req_plans = []
    if len(uniq_list) == len(set(uniq_list)):
        all_tok = torch.arange(num_rows, dtype=torch.int64, device=device)
        offset = 0
        for r, count, lc in zip(uniq_list, counts_list, lc_list):
            row_start = offset
            row_end = offset + count
            offset = row_end
            if lc <= 0:
                continue
            req_plans.append(
                _TorchPrefillRequest(
                    k_start=k_starts_map[r],
                    lc=int(lc),
                    tok=all_tok[row_start:row_end],
                    row_slice=slice(row_start, row_end),
                )
            )
    else:
        max_lc_by_req: dict[int, int] = {}
        for r, lc in zip(uniq_list, lc_list):
            if lc > max_lc_by_req.get(r, 0):
                max_lc_by_req[r] = int(lc)
        for r, lc in max_lc_by_req.items():
            if lc <= 0:
                continue
            tok = (req == r).nonzero().squeeze(1)
            req_plans.append(
                _TorchPrefillRequest(k_start=k_starts_map[r], lc=lc, tok=tok)
            )
    return _finish(req_plans)


def _get_torch_prefill_plan(inputs: PrefillInputs) -> _TorchPrefillPlan:
    cache_key = ("torch", inputs.compress_ratio)
    plans = inputs.index_plans
    plan = plans.get(cache_key) if plans is not None else None
    if isinstance(plan, _TorchPrefillPlan) and plan.matches(inputs):
        return plan
    plan = _build_torch_prefill_plan(inputs)
    if plans is not None:
        plans[cache_key] = plan
    return plan


class DecodeScores(msgspec.Struct, frozen=True):
    bs: int
    lmax: int
    lens: torch.Tensor  # [bs]
    slots: torch.Tensor  # [bs, lmax]
    scores: torch.Tensor  # [bs, lmax]


def prefill_requests(
    *,
    inputs: PrefillInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
) -> Iterator[tuple[RequestScores, Iterator[ChunkScores]]]:
    """Requests with nothing visible yet are skipped."""
    pool = token_to_kv_pool
    indexer = inputs.indexer
    pos = inputs.positions
    plan = _get_torch_prefill_plan(inputs)
    inputs.reset_outputs()
    if not plan.requests:
        return
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    compress_lens = plan.compress_lens
    topk = indexer.index_topk
    for req_plan in plan.requests:
        lc = req_plan.lc
        tok = req_plan.tok
        row_slice = req_plan.row_slice
        lens = compress_lens[row_slice] if row_slice is not None else compress_lens[tok]
        j = plan.columns[:lc]
        slots = inputs.k_slots[req_plan.k_start : req_plan.k_start + lc]
        # Dequantize only this request's visible K rows; the table is pool-sized.
        index_k = pool.get_low_ratio_index_k_dequant(inputs.layer_id, slots)
        # Keep BF16 GEMM output rows aligned for Hopper tensor-core kernels.
        # Pad K once per request; padded positions never enter selection.
        if index_k.is_cuda and index_k.dtype == torch.bfloat16 and lc >= 1024:
            score_width = (lc + 63) // 64 * 64
            if score_width != lc:
                index_k = torch.nn.functional.pad(index_k, (0, 0, 0, score_width - lc))
        request = RequestScores(
            lc=lc,
            k=min(topk, lc),
            columns=j,
            tok=tok,
            lens=lens,
            slots=slots,
            row_slice=row_slice,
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
    index_k: torch.Tensor,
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
    candidate_only = can_use_candidate_scores(q, index_k, weights, candidate_width, lc)
    score_width = candidate_width if candidate_only else index_k.shape[0]
    # Chunk rows so the [rows, heads, score_width] BF16 scores stay under budget.
    rows_per_chunk = max(
        1,
        _prefill_score_budget_bytes(_TORCH_SCORE_BUDGET_BYTES)
        // (q.shape[1] * score_width * 2),
    )
    req_slice = request.row_slice
    for start in range(0, request.tok.numel(), rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        tok_c, lens_c = request.tok[rows], request.lens[rows]
        if req_slice is not None:
            row_slice_c = slice(
                req_slice.start + start,
                min(req_slice.start + start + rows_per_chunk, req_slice.stop),
            )
            row_idx = row_slice_c
        else:
            row_slice_c = None
            row_idx = tok_c
        if candidate_only:
            s = candidate_scores(
                q[row_idx],
                index_k,
                weights[row_idx],
                candidate_blocks[row_idx],
                lens_c,
                candidate_block_size,
            )
        else:
            s = indexer.scores(q[row_idx], index_k, weights[row_idx])[:, :lc]
            s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
        yield ChunkScores(
            rows=rows,
            tok=tok_c,
            lens=lens_c,
            scores=s,
            candidate_only=candidate_only,
            row_slice=row_slice_c,
        )


def write_prefill(
    inputs: PrefillInputs,
    request: RequestScores,
    chunk: ChunkScores,
    idx: torch.Tensor,
) -> None:
    k, lc = request.k, request.lc
    if (
        envs.SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION.get()
        and idx.is_cuda
        and get_platform().is_sm90
        and k <= 4096
    ):
        finish_prefill_indexer_topk(
            idx,
            request.slots,
            chunk.tok,
            chunk.lens,
            inputs.out_raw_indices,
            inputs.out_page_indices,
            lc,
        )
        return
    idx = idx.sort(dim=-1).values
    reach = idx < chunk.lens[:, None]
    row_idx = chunk.row_slice if chunk.row_slice is not None else chunk.tok
    if inputs.out_page_indices is not None:
        inputs.out_page_indices[row_idx, :k] = torch.where(
            reach, request.slots[idx.clamp_max(lc - 1)], -1
        ).to(torch.int32)
    inputs.out_raw_indices[row_idx, :k] = torch.where(reach, idx, -1).to(torch.int32)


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
    row_shard: Optional[RowShard] = None


def decode_scores(
    *,
    inputs: DecodeInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    candidate_mask: Optional[torch.Tensor] = None,
    workspace: Optional[VerifyWorkspace] = None,
    compute_topk_plan: bool = True,
    row_shard: Optional[RowShard] = None,
) -> Optional[DecodeScores | PagedDecodeScores]:
    """None when there is no row, or nothing visible yet."""
    pool = token_to_kv_pool
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    req, pos = inputs.req_rows, inputs.positions
    paged = get_platform().is_sm90 or get_platform().is_sm120
    bs = req.shape[0]
    assert pos.shape[0] == bs, (
        f"decode expects one token per request, {pos.shape=} {bs=}"
    )
    if bs == 0:
        inputs.reset_outputs()
        return None
    lens = (pos + 1) // ratio
    metadata = inputs.paged_metadata
    # V4 reserves the replay bound in metadata; visibility stays on device.
    # A capture-time length read would both synchronize and truncate replay.
    lmax = min(metadata.max_compressed_seq_len, req_to_token.shape[1] // ratio)
    if lmax == 0:
        inputs.reset_outputs()
        return None
    q = indexer.queries(inputs.q_lora, inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x)
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    if paged:
        # Keep projection shapes unchanged. The source and consumers score
        # the same local rows, so the candidate mask stays local.
        if row_shard is not None:
            rows = row_shard.local_rows(bs)
            q, weights = q[rows], weights[rows]
            req, lens = req[rows], lens[rows]
            bs = req.shape[0]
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
            workspace=workspace,
            rows_per_request=(
                metadata.rows_per_request
                if inputs.is_verify
                and envs.SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE.get()
                else 1
            ),
        )
        return PagedDecodeScores(
            bs=bs,
            lmax=lmax,
            lens=lens,
            scores=scores,
            req=req,
            req_to_token=req_to_token,
            ratio=ratio,
            plan=plan,
            has_candidate_mask=candidate_mask is not None,
            row_shard=row_shard,
        )
    inputs.reset_outputs()
    j = torch.arange(lmax, device=pos.device)
    valid = j[None, :] < lens[:, None]
    slots = req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
    slots = slots.masked_fill(~valid, 0)
    scores = fp4_index_logits_decode(
        q, weights, slots, lens, table, table.shape[1] // 68
    )
    return DecodeScores(bs=bs, lmax=lmax, lens=lens, slots=slots, scores=scores)


def select_decode(
    inputs: DecodeInputs,
    d: DecodeScores | PagedDecodeScores,
    topk: int,
    *,
    selector: TopKSelector,
) -> None:
    k = min(topk, d.lmax)
    if isinstance(d, PagedDecodeScores):
        idx = torch.empty((d.bs, k), dtype=torch.int32, device=d.scores.device)
        selector.raw(d.scores, d.lens, out=idx, plan=d.plan)
        pages = inputs.out_page_indices
        shard = d.row_shard
        raw = None
        if shard is not None:
            rows = inputs.req_rows.numel()
            # The finish kernel pads a short final share with -1.
            pages = pages[: shard.rows_per_rank(rows)]
            raw = torch.empty_like(pages)
        finish_paged_indexer_topk(
            idx,
            d.scores,
            d.lens,
            d.req,
            d.req_to_token,
            pages,
            raw,
            d.ratio,
            d.has_candidate_mask,
        )
        if shard is not None:
            # Gather logical indices. Each peer has its own physical KV slots.
            starts = inputs.req_rows.long() * d.req_to_token.stride(0)
            flat_selection_slots(
                shard.gather(raw, rows),
                starts,
                d.req_to_token.view(-1),
                inputs.out_page_indices,
            )
            inputs.out_page_indices[rows:].fill_(-1)
    else:
        write_decode(inputs, d, selector.dense(d.scores, k)[1])


def write_decode(inputs: DecodeInputs, d: DecodeScores, idx: torch.Tensor) -> None:
    k = idx.shape[1]
    idx = idx.sort(dim=-1).values
    reach = idx < d.lens[:, None]
    inputs.out_page_indices[: d.bs, :k] = torch.where(
        reach, d.slots.gather(1, idx.clamp_max(d.lmax - 1)), -1
    ).to(torch.int32)
