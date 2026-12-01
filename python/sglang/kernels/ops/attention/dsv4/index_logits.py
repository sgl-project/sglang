"""The index logits of the DeepSeek V4.1 ratio-1/2 index layers, by the layout of
the index K they read: the flattened K of a prefill chunk (tile by tile under a
memory budget), the paged pool, or the published blocks of a sparse table."""

from __future__ import annotations

import functools
from typing import Iterator, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.quantization.fp4_to_fp8 import widen_fp4_to_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
    sail_mqa_logits,
    sail_paged_mqa_logits,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import get_device_sm, is_sail

from .candidate_table import CANDIDATE_BLOCK_SIZE


def _is_sm100() -> bool:
    return current_arch().is_sm(10)


@functools.cache
def _auto_bf16_index_logits() -> bool:
    """bf16 where the ranking kernels take bf16 scores: SM100, and SAIL/PPU from
    sm89, where the precompiled DeepSelect wheel is the bf16 top-k."""
    if is_sail():
        return get_device_sm() >= 89
    return _is_sm100()


@functools.cache
def index_logits_dtype() -> torch.dtype:
    """bf16 where the reference kernels score in bf16; fp32 elsewhere.
    SGLANG_OPT_DSV41_BF16_INDEX_LOGITS, when set, overrides the choice."""
    forced = envs.SGLANG_OPT_DSV41_BF16_INDEX_LOGITS.get()
    bf16 = _auto_bf16_index_logits() if forced is None else forced
    return torch.bfloat16 if bf16 else torch.float32


@functools.cache
def index_weights_dtype() -> torch.dtype:
    """DeepGEMM reduces in the head weights' dtype: bf16 on SAIL SM89+ (MXFP4)
    and SM100 with bf16 logits; fp32 elsewhere (or index_logits_dtype() on SAIL
    below SM89, where int8_*_mqa_logits infer output dtype from weights)."""
    if is_sail():
        if get_device_sm() >= 89:
            return torch.bfloat16
        return index_logits_dtype()
    if index_logits_dtype() == torch.bfloat16 and _is_sm100():
        return torch.bfloat16
    return torch.float32


def deep_gemm_paged_varlen() -> bool:
    """Whether paged DeepGEMM logits take the current API: SM100 with bf16 weights
    and logits, query rows as varlen tokens grouped by request ``indices``."""
    return not is_sail() and index_weights_dtype() == torch.bfloat16


# Width alignment of the flat logits: covers block-wise reads of up to 64 columns, and 128 B of bf16, which
# DeepSelect reads past a row's end (DeepGEMM pads the stride but its tensor's storage ends at the last row)
FLAT_LOGITS_WIDTH_ALIGN = 64


def flat_index_logits_row_alignment(heads: int) -> int:
    """Query rows per 128-head-row MMA tile of the flat score kernel."""
    return 128 // heads


def flat_index_logits_rows_per_tile(
    rows: int,
    width: int,
    *,
    heads: int,
    budget_bytes: int,
) -> int:
    """Rows per logits tile within ``budget_bytes``, at the kernel's row alignment.
    Tiles are sized as fp32 logits whatever the logits dtype: bf16 tiles then fill
    half the budget, which leaves room for the per-row selection scratch that
    grows with the tile."""
    row_alignment = flat_index_logits_row_alignment(heads)
    rows_per_chunk = mqa_logits_rows_per_chunk(
        num_rows=ceil_align(rows, row_alignment),
        row_bytes=mqa_logits_row_bytes(width),
        budget_bytes=budget_bytes,
    )
    if rows_per_chunk is None:
        return rows
    rows_per_tile = max(row_alignment, rows_per_chunk // row_alignment * row_alignment)
    # DeepGEMM strides the row blocks over one CTA per SM; past one wave, round the
    # tile down to whole waves so no tile ends in a partial wave.
    if torch.version.cuda is not None:
        rows_per_wave = row_alignment * current_arch().num_sms
        if rows_per_tile > rows_per_wave:
            rows_per_tile = rows_per_tile // rows_per_wave * rows_per_wave
    return rows_per_tile


def flat_index_logits_widen_to_fp8() -> bool:
    """Whether the flat logits run DeepGEMM's fp8 kernel on the operands widened
    to e4m3: Hopper, which has no fp4 MMA for ``fp8_fp4_mqa_logits``."""
    return get_platform().is_sm90


def _flat_index_logits_tiles_fp8(
    q, kv, weights, starts, lengths, width, rows_per_tile
) -> Iterator[tuple[slice, torch.Tensor]]:
    """fp32 logits tiles of the widened operands, with the query scale folded
    into the head weights. K is widened once for all the tiles."""
    from deep_gemm import fp8_mqa_logits

    k = widen_fp4_to_fp8(*kv)
    for offset in range(0, q[0].shape[0], rows_per_tile):
        tile = slice(offset, offset + rows_per_tile)
        q_fp8, q_scale = widen_fp4_to_fp8(q[0][tile], q[1][tile])
        tile_starts = starts[tile]
        yield (
            slice(offset, offset + q_fp8.shape[0]),
            fp8_mqa_logits(
                q_fp8,
                k,
                weights[tile] * q_scale,
                tile_starts,
                tile_starts + lengths[tile],
                clean_logits=False,
                max_seqlen_k=width,
            ),
        )


def flat_index_logits_tiles(
    *,
    q: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    context_lengths: list[int],
    budget_bytes: int,
) -> Iterator[tuple[slice, torch.Tensor]]:
    """``(rows, logits)`` per row tile, each tile within ``budget_bytes``:
    ``logits[i, j]`` scores query row ``rows.start + i`` against ``kv[starts + j]``,
    garbage past the row's ``lengths``; the width is ``max(context_lengths)``
    aligned to ``FLAT_LOGITS_WIDTH_ALIGN``."""
    is_packed = isinstance(q, tuple)
    q_tensor = q[0] if is_packed else q
    rows = q_tensor.shape[0]
    width = ceil_align(max(context_lengths, default=0), FLAT_LOGITS_WIDTH_ALIGN)
    if rows == 0 or width == 0:
        return
    if is_sail():
        max_logits_mb = envs.SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB.get()
        if max_logits_mb <= 0:
            raise ValueError("SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB must be positive")
        # PPU obeys the same MB knob as the INT8 indexer in place of the
        # caller's generic budget; the sliced tile is its only live logits
        # tensor, so the planner's row accounting applies as-is.
        budget_bytes = max_logits_mb * 1024 * 1024
    rows_per_chunk = flat_index_logits_rows_per_tile(
        rows, width, heads=q_tensor.shape[1], budget_bytes=budget_bytes
    )
    if flat_index_logits_widen_to_fp8():
        yield from _flat_index_logits_tiles_fp8(
            q, kv, weights, starts, lengths, width, rows_per_chunk
        )
        return

    weights = weights.to(index_weights_dtype())
    if weights.dtype == torch.bfloat16:
        logits_args, logits_kwargs = (width,), {}
    else:
        logits_args = (False, width)
        logits_kwargs = {"logits_dtype": index_logits_dtype()}
    for offset in range(0, rows, rows_per_chunk):
        tile = slice(offset, min(offset + rows_per_chunk, rows))
        if is_sail():
            q_tile = (q[0][tile], q[1][tile]) if is_packed else q[tile]
            logits = sail_mqa_logits(
                q_tile,
                kv,
                weights[tile],
                starts[tile],
                starts[tile] + lengths[tile],
                max_seqlen_k=width,
            )
        else:
            from deep_gemm import fp8_fp4_mqa_logits

            logits = fp8_fp4_mqa_logits(
                (q[0][tile], q[1][tile]),
                kv,
                weights[tile],
                starts[tile],
                starts[tile] + lengths[tile],
                *logits_args,
                **logits_kwargs,
            )
        yield tile, logits


def deep_gemm_fp4_paged_mqa_logits(
    q_fp4: Tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata,
    max_seq_len: int,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DeepGEMM paged fp4/int8 logits; no hadamard, the reference does not apply one.

    With ``indices`` (the request of each query row, see
    :func:`deep_gemm_paged_varlen`) the rows are varlen tokens with per-row
    ``seq_lens`` / ``page_table`` and ``deep_gemm_metadata`` was built with the
    same ``indices``; without, the 0.2.3-style call."""
    if is_sail():
        return sail_paged_mqa_logits(
            q_fp4,
            k_cache,
            weights.to(index_weights_dtype()),
            seq_lens,
            page_table,
            deep_gemm_metadata,
            max_seq_len,
            indices=indices,
        )
    from deep_gemm import fp8_fp4_paged_mqa_logits

    sl = seq_lens.to(torch.int32)
    if sl.dim() == 1:
        sl = sl.unsqueeze(-1)
    args = (
        q_fp4,
        k_cache,
        weights.to(index_weights_dtype()),
        sl,
        page_table,
        deep_gemm_metadata,
        max_seq_len,
    )
    if indices is not None:
        return fp8_fp4_paged_mqa_logits(*args, indices=indices)
    return fp8_fp4_paged_mqa_logits(*args, False, logits_dtype=index_logits_dtype())


def sparse_logits(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor | None,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    topk_blocks: int,
) -> torch.Tensor:
    """bf16 logits ``[rows, topk_blocks * 8]`` of the published blocks.

    For FP4 (``q_sf`` is not None): ``q_fp4`` ``[rows, 1, heads, 64]`` int8 with
    ``q_sf`` ``[rows, 1, heads]`` int32 (packed ue8m0), ``k_cache``
    ``[pages, page_size, 1, 68]`` uint8.
    For INT8 (``q_sf`` is None, SAIL SM80): ``q_fp4`` ``[rows, 1, heads, 128]``
    int8, ``k_cache`` ``[pages, page_size, 1, 132]`` uint8.
    Both require ``k_cache`` page stride a multiple of 512 bytes, ``weights``
    ``[rows, heads]`` bf16, and ``schedule`` from
    ``build_sparse_indexer_schedule``."""
    import deep_gemm

    if q_sf is None:
        logits = deep_gemm.int8_paged_sparse_mqa_logits(
            q_fp4.contiguous(),
            k_cache,
            weights.to(torch.bfloat16).contiguous(),
            schedule,
            topk_blocks,
            CANDIDATE_BLOCK_SIZE,
        )
        return logits[:, : topk_blocks * CANDIDATE_BLOCK_SIZE]
    return deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (q_fp4, q_sf),
        k_cache,
        weights,
        schedule,
        topk_blocks,
        CANDIDATE_BLOCK_SIZE,
    )
