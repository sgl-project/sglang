"""The SM90 prefill indexer behind ``dsv41_sm90_on("indexer")``: each request's
visible index K is unpacked once to E4M3 and scored with FP8 tensor-core dots,
then selected with the deterministic-tie top-k v2 and a fused finish.

Scores match the torch BF16 path only within tolerance: the head sum runs in
FP32 here, in BF16 there."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Collection, Iterator
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill import (
    finalize_prefill_topk,
    fp8_index_logits_prefill,
    fp8_index_logits_prefill_blocks,
    index_logits_prefill_row_tiles,
    keys_major_min_scores,
    keys_major_out_dtype,
    quantize_bf16_index_queries_fp8,
    unpack_fp4_index_keys_to_fp8,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
from sglang.srt.environ import envs
from sglang.srt.models.deepseek_v4_batched_index_plan import (
    BatchedIndexPlan,
    plan_batched_index_scores,
)
from sglang.srt.utils.device import async_h2d

from .types import PrefillInputs

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
        VisibleTilePrefixCache,
    )
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

# Arbitrary cap on one [rows, width] score chunk (fp32 or opt-in bf16).
_SCORE_BUDGET_BYTES = 1 << 30
# Bound simultaneous batched scoring allocations before decoding the keys.
_BATCHED_WORKSPACE_BYTES = 1 << 28
# The top-k v2 limit.
_MAX_TOPK = 2048


class Sm90PrefillRequest(msgspec.Struct, frozen=True):
    lc: int  # compressed positions visible at the request's newest row
    k: int
    slots: torch.Tensor  # [lc] int64 index-K pool slot of each position


class Sm90PrefillChunk(msgspec.Struct, frozen=True):
    rows: slice  # into the inputs' query rows
    lens: torch.Tensor  # [rows] int32 compressed positions each row sees
    # [rows, lc] fp32 or bf16, -inf past each row's length; the row stride is a
    # multiple of 4 (16 for bf16).
    scores: torch.Tensor


def sm90_prefill_supported(inputs: PrefillInputs) -> bool:
    """The per-request host lengths the FP8 path walks without a device read,
    and a k within top-k v2's limit."""
    return (
        inputs.seq_lens_cpu is not None
        and inputs.rows_per_request is not None
        and inputs.indexer.index_topk <= _MAX_TOPK
    )


def sm90_prefill_requests(
    *,
    inputs: PrefillInputs,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    extra_bytes_per_row: int = 0,
    fill_invisible: bool = True,
) -> Iterator[tuple[Sm90PrefillRequest, Iterator[Sm90PrefillChunk]]]:
    """Requests with no query row or nothing visible yet are skipped; resets
    the selection buffers first.

    Under ``SGLANG_OPT_DSV41_MIXED_BATCH_INDEX``, batched small requests are
    yielded first (and their shared score buffer freed) before fallback
    oversized requests; every yielded chunk carries its original ``rows``
    slice in the batch. ``extra_bytes_per_row`` charges caller-side per-row
    temporaries (e.g. consumer candidate gather) against ``_SCORE_BUDGET_BYTES``
    when BF16 keys-major chunk sizing is active."""
    ratio = inputs.compress_ratio
    indexer = inputs.indexer
    inputs.reset_outputs()
    # Padding past the last request's rows is not a query row.
    num_rows = sum(inputs.rows_per_request)
    if num_rows == 0:
        return
    pos = inputs.positions[:num_rows]
    q = indexer.queries(inputs.q_lora[:num_rows], inputs.freqs_cis[pos])
    weights = indexer.head_weights(inputs.x[:num_rows])
    capturing = torch.cuda.is_current_stream_capturing()
    compress_lens = _compress_lens(inputs, pos, capturing=capturing)
    table = token_to_kv_pool.get_index_k_with_scale_buffer(inputs.layer_id)
    cache = _tile_prefix_cache(inputs, device=q.device, capturing=capturing)
    score_lens = _scoring_lens(inputs, compress_lens, cache=cache)
    # _score_chunks scores lazily in the caller's loop, so the scope has to stay
    # installed across the yields; a generator-wide `with` is what does that.
    with _tile_prefix_cache_scope(cache):
        if not capturing:
            _prewarm_keys_major(
                q.device.index,
                q.shape[1],
                out_dtype=(
                    torch.bfloat16
                    if envs.SGLANG_OPT_DSV41_KEYS_MAJOR_BF16_OUT.get()
                    else torch.float32
                ),
            )
        assert len(inputs.rows_per_request) == len(inputs.seq_lens_cpu)
        # A capture would record the plan's host copies; it keeps the request loop.
        batched = (
            None
            if capturing
            else _batched_scores(inputs, device=q.device, heads=q.shape[1])
        )
        if batched is not None:
            yield from _batched_requests(
                inputs=inputs,
                batched=batched,
                q=q,
                weights=weights,
                compress_lens=compress_lens,
                table=table,
            )
            for r in batched.plan.fallback_requests:
                rows = slice(r.row_start, r.row_start + r.num_rows)
                slots = inputs.k_slots[r.column_start : r.column_start + r.lc]
                request = Sm90PrefillRequest(lc=r.lc, k=r.k, slots=slots)
                yield (
                    request,
                    _score_chunks(
                        q=q,
                        weights=weights,
                        compress_lens=compress_lens,
                        score_lens=score_lens,
                        rows=rows,
                        index_k=unpack_fp4_index_keys_to_fp8(
                            slots, table, table.shape[1] // 68
                        ),
                        extra_bytes_per_row=extra_bytes_per_row,
                        fill_invisible=fill_invisible,
                    ),
                )
            return
        row = column = 0
        # inputs.k_slots lays the requests out back to back, s // ratio columns each.
        for num_request_rows, seq_len in zip(
            inputs.rows_per_request, inputs.seq_lens_cpu
        ):
            lc = seq_len // ratio
            rows = slice(row, row + num_request_rows)
            slots = inputs.k_slots[column : column + lc]
            row += num_request_rows
            column += lc
            if lc == 0 or num_request_rows == 0:
                continue
            request = Sm90PrefillRequest(
                lc=lc, k=min(indexer.index_topk, lc), slots=slots
            )
            yield (
                request,
                _score_chunks(
                    q=q,
                    weights=weights,
                    compress_lens=compress_lens,
                    score_lens=score_lens,
                    rows=rows,
                    index_k=unpack_fp4_index_keys_to_fp8(
                        slots, table, table.shape[1] // 68
                    ),
                    extra_bytes_per_row=extra_bytes_per_row,
                    fill_invisible=fill_invisible,
                ),
            )


def _tile_prefix_cache(
    inputs: PrefillInputs, *, device: torch.device, capturing: bool
) -> VisibleTilePrefixCache | None:
    """One keys-major visible-tile prefix cache per forward batch, so the batch's
    later eager layers skip the single-CTA prefix launch; freed with the batch."""
    plans = inputs.index_plans
    if (
        capturing
        or plans is None
        or not envs.SGLANG_OPT_DSV41_KEYS_MAJOR_PREFIX_CACHE.get()
        or keys_major_min_scores(device) is None
    ):
        return None
    key = ("sm90_keys_major_tile_prefix",)
    cache = plans.get(key)
    if cache is None:
        # Lazy: the Gluon Hopper API is experimental; import it only when it runs.
        from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
            VisibleTilePrefixCache,
        )

        cache = VisibleTilePrefixCache()
        plans[key] = cache
    return cache


def _scoring_lens(
    inputs: PrefillInputs,
    compress_lens: torch.Tensor,
    *,
    cache: VisibleTilePrefixCache | None,
) -> torch.Tensor | None:
    """The batch's int64 lengths, or None to let the scorer convert per call.

    fp8_index_logits_prefill casts int32 lengths to a fresh int64 tensor on every
    call, which the identity-keyed tile-prefix cache would never hit; one int64
    copy per batch keys the same entry for every layer. Keep the int32 input
    alive to prevent allocator address reuse."""
    plans = inputs.index_plans
    if cache is None or plans is None:
        return None
    key = ("sm90_keys_major_lens64", inputs.compress_ratio)
    cached = plans.get(key)
    if cached is not None:
        previous, lens = cached
        if previous.dtype == compress_lens.dtype and previous.is_set_to(compress_lens):
            return lens
    lens = compress_lens.to(torch.int64)
    plans[key] = (compress_lens, lens)
    return lens


def _tile_prefix_cache_scope(
    cache: VisibleTilePrefixCache | None,
) -> contextlib.AbstractContextManager:
    """Install the cache for every keys-major call made inside."""
    if cache is None:
        return contextlib.nullcontext()
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
        tile_prefix_cache_scope,
    )

    return tile_prefix_cache_scope(cache)


def _compress_lens(
    inputs: PrefillInputs, pos: torch.Tensor, *, capturing: bool
) -> torch.Tensor:
    """Visible key counts for this metadata snapshot and its exact position view."""
    ratio = inputs.compress_ratio
    plans = inputs.index_plans
    # The tile-prefix cache keys on this tensor's identity, so it needs the same
    # lens across a batch's layers; reuse returns bit-identical values either way.
    if (
        capturing
        or plans is None
        or not (
            envs.SGLANG_OPT_DSV41_SM90_INDEX_PLAN_REUSE.get()
            or envs.SGLANG_OPT_DSV41_KEYS_MAJOR_PREFIX_CACHE.get()
        )
    ):
        return ((pos + 1) // ratio).to(torch.int32)

    key = ("sm90_compress_lens", ratio)
    cached = plans.get(key)
    # Full, compact and CP-local inputs can contain equal numbers of different
    # positions. Keep the input alive to prevent allocator address reuse.
    if cached is not None:
        prev, lens = cached
        if prev.dtype == pos.dtype and prev.is_set_to(pos):
            return lens
    lens = ((pos + 1) // ratio).to(torch.int32)
    plans[key] = (pos, lens)
    return lens


def compact_index_ranges(
    full_plans: dict | None,
    tail_plans: dict | None,
    ratios: Collection[int],
    source_positions: torch.Tensor,
    tail: LateLayerTail,
) -> None:
    """Transfer exact visible key counts at the eager CP layout switch.

    source_positions is the full rank's *real* position view. The tail's row
    IDs are an ordered subset of its indices; any collective padding follows
    the real tail positions. Only entries made for this full view may move.
    """
    if not full_plans or tail_plans is None or full_plans is tail_plans:
        return
    count = tail.token_indices.numel()
    if (
        count == 0
        or count > source_positions.numel()
        or source_positions.dtype != torch.int64
        or tail.positions.dtype != torch.int64
    ):
        return
    compact_positions = tail.positions[:count]
    for ratio in ratios:
        key = ("sm90_compress_lens", ratio)
        cached = full_plans.get(key)
        if cached is None:
            continue
        previous, full_lens = cached
        if previous.dtype != source_positions.dtype or not previous.is_set_to(
            source_positions
        ):
            continue
        # An ordered subset keeping every real row is the identity, including
        # when the model padded either its full or compact activations.
        lens = full_lens if count == full_lens.numel() else tail.real_rows(full_lens)
        tail_plans[key] = (compact_positions, lens)


class _BatchedScores(msgspec.Struct, frozen=True):
    plan: BatchedIndexPlan
    blocks: torch.Tensor  # [row blocks, 4] int32


def _batched_scores(
    inputs: PrefillInputs, *, device: torch.device, heads: int
) -> _BatchedScores | None:
    """Reuse the block table across eager layers with the same request layout."""
    allow_mixed = envs.SGLANG_OPT_DSV41_MIXED_BATCH_INDEX.get()
    if len(inputs.rows_per_request) < 2 or not (
        envs.SGLANG_OPT_DSV41_BATCHED_TAIL_INDEXER.get() or allow_mixed
    ):
        return None
    made_from = (
        tuple(inputs.rows_per_request),
        tuple(inputs.seq_lens_cpu),
        inputs.indexer.index_topk,
        heads,
        device,
        allow_mixed,
    )
    plans = inputs.index_plans
    key = ("sm90_batched_scores", inputs.compress_ratio)
    if plans is not None:
        cached = plans.get(key)
        if cached is not None and cached[0] == made_from:
            return cached[1]
    small_rows, small_block_m, block_m = index_logits_prefill_row_tiles()
    plan = plan_batched_index_scores(
        rows_per_request=inputs.rows_per_request,
        seq_lens=inputs.seq_lens_cpu,
        ratio=inputs.compress_ratio,
        index_topk=inputs.indexer.index_topk,
        heads=heads,
        # The large-call keys-major scorer retains its measured range.
        max_request_scores=keys_major_min_scores(device),
        budget_bytes=_BATCHED_WORKSPACE_BYTES,
        small_rows=small_rows,
        small_block_m=small_block_m,
        block_m=block_m,
        allow_mixed=allow_mixed,
    )
    batched = None
    if plan is not None:
        batched = _BatchedScores(
            plan=plan,
            blocks=async_h2d(plan.blocks, dtype=torch.int32, device=device),
        )
    if plans is not None:
        plans[key] = (made_from, batched)
    return batched


def _batched_requests(
    *,
    inputs: PrefillInputs,
    batched: _BatchedScores,
    q: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    table: torch.Tensor,
) -> Iterator[tuple[Sm90PrefillRequest, Iterator[Sm90PrefillChunk]]]:
    """The requests of sm90_prefill_requests' loop, each as one chunk: every
    request's keys unpacked in one launch and every row quantized in one. The
    key unpack and the query cast are per row and the scores do not depend on
    how rows and keys are tiled, so each chunk holds the loop's bits."""
    plan = batched.plan
    first_col = plan.requests[0].column_start
    if plan.contiguous_columns:
        slots = inputs.k_slots[: plan.num_keys]
    elif all(r.column_start - first_col == r.key_start for r in plan.requests):
        slots = inputs.k_slots[first_col : first_col + plan.num_keys]
    else:
        # A CP rank can have no local rows for an intervening request, or a
        # mixed-batch oversized request can sit in the middle. Pack views of
        # just this plan's batched requests, preserving their order.
        slots = torch.cat(
            [
                inputs.k_slots[r.column_start : r.column_start + r.lc]
                for r in plan.requests
            ]
        )
    if not plan.fallback_requests:
        q_b, w_b, lens_b = q, weights, compress_lens
    elif plan.contiguous_rows:
        first_row = plan.requests[0].row_start
        rows_slice = slice(first_row, first_row + plan.num_rows)
        q_b = q[rows_slice]
        w_b = weights[rows_slice]
        lens_b = compress_lens[rows_slice]
    else:
        row_slices = [
            slice(r.row_start, r.row_start + r.num_rows) for r in plan.requests
        ]
        q_b = torch.cat([q[s] for s in row_slices], dim=0)
        w_b = torch.cat([weights[s] for s in row_slices], dim=0)
        lens_b = torch.cat([compress_lens[s] for s in row_slices], dim=0)
    keys = unpack_fp4_index_keys_to_fp8(slots, table, table.shape[1] // 68)
    q8 = quantize_bf16_index_queries_fp8(q_b)
    scores = fp8_index_logits_prefill_blocks(
        q8,
        w_b,
        keys,
        lens_b,
        batched.blocks,
        out_width=plan.out_width,
        block_m=plan.block_m,
    )
    del keys, q8, q_b, w_b, lens_b
    batched_row_starts = plan.batched_row_starts or tuple(
        r.row_start for r in plan.requests
    )
    for r, b_start in zip(plan.requests, batched_row_starts):
        rows = slice(r.row_start, r.row_start + r.num_rows)
        lens = compress_lens[rows]
        request = Sm90PrefillRequest(
            lc=r.lc, k=r.k, slots=slots[r.key_start : r.key_start + r.lc]
        )
        request_scores = scores[b_start : b_start + r.num_rows, : r.lc]
        yield (
            request,
            iter((Sm90PrefillChunk(rows=rows, lens=lens, scores=request_scores),)),
        )


def _score_chunk_rows(
    q: torch.Tensor,
    index_k: torch.Tensor,
    rows: slice,
    *,
    extra_bytes_per_row: int = 0,
) -> int:
    """Rows per score chunk under _SCORE_BUDGET_BYTES; expands when BF16
    keys-major output is active and every full chunk takes keys-major, while
    accounting for ``extra_bytes_per_row`` caller temporaries."""
    lc = index_k.shape[0]
    fp32_rows = max(1, _SCORE_BUDGET_BYTES // (4 * (((lc + 3) // 4) * 4)))
    bf16_row_bytes = 2 * (((lc + 15) // 16) * 16) + extra_bytes_per_row
    bf16_rows = max(1, _SCORE_BUDGET_BYTES // bf16_row_bytes)
    num_rows = rows.stop - rows.start
    if (
        keys_major_out_dtype(min(num_rows, bf16_rows), q.shape[1], q.shape[2], index_k)
        == torch.bfloat16
    ):
        return bf16_rows
    return fp32_rows


def _score_chunks(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    rows: slice,
    index_k: torch.Tensor,
    score_lens: torch.Tensor | None = None,
    extra_bytes_per_row: int = 0,
    fill_invisible: bool = True,
) -> Iterator[Sm90PrefillChunk]:
    """index_k: the request's visible keys [lc, 128] e4m3, decoded once and
    reused by every chunk of its rows. score_lens is the same lengths in int64,
    whose per-chunk views the tile-prefix cache keys on; the chunk keeps int32."""
    rows_per_chunk = _score_chunk_rows(
        q, index_k, rows, extra_bytes_per_row=extra_bytes_per_row
    )
    score_kwargs = {} if fill_invisible else {"fill_invisible": False}
    for start in range(rows.start, rows.stop, rows_per_chunk):
        chunk = slice(start, min(rows.stop, start + rows_per_chunk))
        lens = compress_lens[chunk]
        # Built inline so the generator holds no reference once the caller drops it.
        yield Sm90PrefillChunk(
            rows=chunk,
            lens=lens,
            scores=fp8_index_logits_prefill(
                quantize_bf16_index_queries_fp8(q[chunk]),
                weights[chunk],
                index_k,
                lens if score_lens is None else score_lens[chunk],
                **score_kwargs,
            ),
        )


def write_sm90_prefill_topk(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    *,
    mask_scores: bool,
) -> None:
    """Top-k of the chunk's scores into the selection buffers, sorted, -1 padded;
    mask_scores drops picks whose score is -inf (masked candidates, underfill)."""
    rows = chunk.rows
    selected = torch.empty(
        (rows.stop - rows.start, request.k), dtype=torch.int32, device=chunk.lens.device
    )
    topk_transform_ragged_v2(
        chunk.scores,
        chunk.lens,
        out_offsets=torch.zeros_like(chunk.lens),
        out_indices=selected,
        deterministic=True,
    )
    finalize_prefill_topk(
        selected=selected,
        scores=chunk.scores,
        lens=chunk.lens,
        slots=request.slots,
        page_indices=(
            inputs.out_page_indices[rows]
            if inputs.out_page_indices is not None
            else None
        ),
        raw_indices=inputs.out_raw_indices[rows],
        mask_scores=mask_scores,
    )


# The consumer gathers its candidate columns once the context is this many
# times their width; below it, dropping the other columns in place is cheaper.
# H20, 2048 rows x 16K candidates: dropped / gathered 5.17 / 5.54 ms at 4x,
# 7.85 / 7.66 ms at 6x, 42.4 / 35.7 ms at 32x.
_COMPACT_CONSUMER_MIN_RATIO = 6


def consume_sm90_prefill_chunk(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    *,
    blocks: torch.Tensor,
    block_size: int,
) -> None:
    """Top-k among the source's candidate ``blocks`` [rows, n] (int32, unordered,
    -1 padded) only, ties to the lowest position."""
    width = blocks.shape[1] * block_size
    if width >= request.lc:
        # A source keeps every reachable block when it has at most n of them.
        write_sm90_prefill_topk(inputs, request, chunk, mask_scores=True)
    elif request.lc >= _COMPACT_CONSUMER_MIN_RATIO * width:
        _topk_among_gathered_blocks(inputs, request, chunk, blocks, block_size)
    else:
        _drop_non_candidates(chunk.scores, blocks, block_size)
        write_sm90_prefill_topk(inputs, request, chunk, mask_scores=True)


def _drop_non_candidates(
    scores: torch.Tensor, blocks: torch.Tensor, block_size: int
) -> None:
    """-inf in place outside each row's blocks, through a per-block keep table."""
    rows, width = scores.shape
    num_blocks = -(-width // block_size)
    keep = torch.zeros((rows, num_blocks + 1), dtype=torch.bool, device=scores.device)
    keep.scatter_(1, blocks.to(torch.int64).masked_fill(blocks < 0, num_blocks), True)
    drop = ~keep[:, :num_blocks, None]
    whole = width // block_size
    scores[:, : whole * block_size].unflatten(1, (whole, block_size)).masked_fill_(
        drop[:, :whole], -torch.inf
    )
    if whole < num_blocks:
        scores[:, whole * block_size :].masked_fill_(drop[:, whole], -torch.inf)


def _topk_among_gathered_blocks(
    inputs: PrefillInputs,
    request: Sm90PrefillRequest,
    chunk: Sm90PrefillChunk,
    blocks: torch.Tensor,
    block_size: int,
) -> None:
    """The candidate columns gathered in ascending position order, so the top-k
    reads n * block_size columns, not the context, and ties keep their order."""
    rows = chunk.lens.shape[0]
    num_blocks = -(-request.lc // block_size)
    ids = blocks.masked_fill(blocks < 0, num_blocks).sort(dim=1).values
    offsets = torch.arange(block_size, device=ids.device)
    positions = (ids.to(torch.int64)[:, :, None] * block_size + offsets).flatten(1)
    # Every candidate block but the newest lies wholly before the row's length,
    # so the visible candidate columns are a prefix of the gathered row.
    # Padding columns >= counts[r] (clamped to lc - 1) may be uninitialized when
    # fill_invisible=False; topk_transform_ragged_v2 strictly masks idx >= counts[r].
    counts = (positions < chunk.lens[:, None]).sum(dim=1, dtype=torch.int32)
    compact = chunk.scores.gather(1, positions.clamp_max(request.lc - 1))
    selected = torch.empty((rows, request.k), dtype=torch.int32, device=compact.device)
    topk_transform_ragged_v2(
        compact,
        counts,
        out_offsets=torch.zeros_like(counts),
        out_indices=selected,
        deterministic=True,
    )
    del compact
    picked = torch.where(
        selected >= 0, positions.gather(1, selected.clamp_min(0).to(torch.int64)), -1
    ).to(torch.int32)
    finalize_prefill_topk(
        selected=picked,
        scores=chunk.scores,
        lens=chunk.lens,
        slots=request.slots,
        page_indices=(
            inputs.out_page_indices[chunk.rows]
            if inputs.out_page_indices is not None
            else None
        ),
        raw_indices=inputs.out_raw_indices[chunk.rows],
        mask_scores=True,
    )


@functools.cache
def _prewarm_keys_major(
    device_index: int, heads: int, out_dtype: torch.dtype = torch.float32
) -> None:
    """Load every serving variant of the keys-major scorer at the first prefill,
    so a later chunk shape or length alignment compiles nothing mid-serving."""
    device = torch.device("cuda", device_index)
    if keys_major_min_scores(device) is None:
        return
    # Lazy: the Gluon Hopper API is experimental; import it only when it runs.
    from sglang.kernels.ops.attention.dsv4.sm90_fp8_prefill_keys_major import (
        prewarm_keys_major_scores,
    )

    prewarm_keys_major_scores(device, heads, out_dtype=out_dtype)
    if out_dtype == torch.bfloat16:
        # Compile/load the BF16 deterministic top-k v2 JIT module ahead of
        # serving (not in dsv41_sm90.json) and before any CUDA graph capture.
        scores = torch.zeros((1, 16), dtype=torch.bfloat16, device=device)
        lens = torch.ones((1,), dtype=torch.int32, device=device)
        out = torch.empty((1, 1), dtype=torch.int32, device=device)
        topk_transform_ragged_v2(
            scores,
            lens,
            out_offsets=torch.zeros_like(lens),
            out_indices=out,
            deterministic=True,
        )
        torch.cuda.synchronize(device)
