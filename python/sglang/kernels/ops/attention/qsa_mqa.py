"""Triton weight-free MQA scoring for the QSA indexer.

Per query row ``r`` and compressed key ``c``::

    logits[r, c] = sum_h relu(q[r, h] . k[c]) / score_scale

Scores run as bf16 GEMMs with fp32 accumulation (fp8 operands are widened to
bf16, which is exact). These are the portable counterparts of the TileLang
kernels in ``sglang.srt.layers.attention.qsa.mqa`` and keep their output
contracts; they need no device sync, so the decode launch can be captured into
a CUDA graph.
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx1250_supported, is_hip


@triton.jit
def _qsa_score_tile(q, k, BLOCK_M: tl.constexpr, HEADS: tl.constexpr):
    """[BLOCK_N, BLOCK_M] head-summed ReLU scores of k [BLOCK_N, D] against the
    head-interleaved q [BLOCK_M * HEADS, D]."""
    scores = tl.dot(k, tl.trans(q))
    scores = tl.maximum(scores, 0.0)
    return tl.sum(tl.reshape(scores, (k.shape[0], BLOCK_M, HEADS)), axis=2)


@triton.jit
def _qsa_mqa_prefill_kernel(
    Q,
    K,
    Logits,
    Starts,
    Ends,
    rows,
    keys,
    stride_logits,
    score_scale,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RELATIVE: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = offs_m < rows
    starts = tl.minimum(tl.load(Starts + offs_m, mask=row_valid, other=keys), keys)
    ends = tl.minimum(tl.load(Ends + offs_m, mask=row_valid, other=0), keys)
    start_min = tl.min(starts, axis=0)
    end_max = tl.max(ends, axis=0)

    # Q rows of the block, heads interleaved: GEMM row m * HEADS + h.
    offs_qh = pid_m * BLOCK_M * HEADS + tl.arange(0, BLOCK_M * HEADS)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        Q + offs_qh[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :],
        mask=offs_qh[:, None] < rows * HEADS,
        other=0.0,
    ).to(tl.bfloat16)

    if RELATIVE:
        # Row r's score for key Starts[r] + j lands in column j. Programs stride
        # over the block's key range, which can exceed the logits width when the
        # block straddles requests.
        num_tiles = tl.cdiv(end_max - start_min, BLOCK_N)
        if ALIGNED:
            # Rows of one start share their columns; a key tile inside every row's
            # window then stores whole tile rows (16-byte vectors, the logits stride
            # a multiple of 64) under the row mask alone.
            uniform = (
                tl.max(tl.where(row_valid, starts, start_min), axis=0) == start_min
            )
            end_min = tl.min(tl.where(row_valid, ends, keys), axis=0)
        for tile in range(pid_n, num_tiles, tl.num_programs(1)):
            offs_n = start_min + tile * BLOCK_N + tl.arange(0, BLOCK_N)
            k = tl.load(
                K + offs_n[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :],
                mask=offs_n[:, None] < keys,
                other=0.0,
            ).to(tl.bfloat16)
            reduced = _qsa_score_tile(q, k, BLOCK_M, HEADS) / score_scale
            interior = False
            if ALIGNED:
                interior = uniform & (start_min + (tile + 1) * BLOCK_N <= end_min)
            if interior:
                tile_columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
                tl.store(
                    Logits
                    + offs_m[None, :].to(tl.int64) * stride_logits
                    + tile_columns[:, None],
                    reduced,
                    mask=row_valid[None, :],
                )
            else:
                columns = offs_n[:, None] - starts[None, :]
                valid = (
                    row_valid[None, :]
                    & (offs_n[:, None] >= starts[None, :])
                    & (offs_n[:, None] < ends[None, :])
                )
                tl.store(
                    Logits + offs_m[None, :].to(tl.int64) * stride_logits + columns,
                    reduced,
                    mask=valid,
                )
    else:
        # One key tile per program over all columns; columns outside a row's
        # window are -inf.
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        out = Logits + offs_m[None, :].to(tl.int64) * stride_logits + offs_n[:, None]
        out_mask = row_valid[None, :] & (offs_n[:, None] < keys)
        tile_live = (pid_n * BLOCK_N < end_max) & ((pid_n + 1) * BLOCK_N > start_min)
        if tile_live:
            k = tl.load(
                K + offs_n[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :],
                mask=offs_n[:, None] < keys,
                other=0.0,
            ).to(tl.bfloat16)
            reduced = _qsa_score_tile(q, k, BLOCK_M, HEADS) / score_scale
            valid = (offs_n[:, None] >= starts[None, :]) & (
                offs_n[:, None] < ends[None, :]
            )
            tl.store(out, tl.where(valid, reduced, -float("inf")), mask=out_mask)
        else:
            tl.store(
                out,
                tl.full((BLOCK_N, BLOCK_M), -float("inf"), tl.float32),
                mask=out_mask,
            )


@triton.jit
def _qsa_mqa_decode_kernel(
    Q,
    KCache,
    PageTable,
    ContextLens,
    Logits,
    batch,
    stride_q_row,
    stride_q_head,
    stride_k_page,
    stride_k_token,
    stride_page_table,
    stride_logits,
    score_scale,
    min_scored_len,
    HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # GROUP_ROWS consecutive rows share the page table of their last row and
    # each reads its own prefix of it (graph verify rows of one request).
    row_base = tl.program_id(0) * GROUP_ROWS
    key_base = tl.program_id(1) * BLOCK_N
    table_row = tl.minimum(row_base + GROUP_ROWS - 1, batch - 1)
    context_len = tl.load(ContextLens + table_row)
    # Rows at or below min_scored_len select every block; their scores are
    # never read.
    if context_len > min_scored_len and key_base < context_len:
        offs_n = key_base + tl.arange(0, BLOCK_N)
        key_valid = offs_n < context_len
        pages = tl.load(
            PageTable
            + table_row.to(tl.int64) * stride_page_table
            + offs_n // PAGE_SIZE,
            mask=key_valid,
            other=0,
        )
        offs_d = tl.arange(0, HEAD_DIM)
        k = tl.load(
            KCache
            + pages[:, None].to(tl.int64) * stride_k_page
            + (offs_n % PAGE_SIZE)[:, None] * stride_k_token
            + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        # GEMM column j is (row j // PADDED_HEADS, head j % PADDED_HEADS); padded
        # heads load zeros, which ReLU keeps out of the head sum.
        offs_j = tl.arange(0, GROUP_ROWS * PADDED_HEADS)
        q_row = row_base + offs_j // PADDED_HEADS
        q_head = offs_j % PADDED_HEADS
        q = tl.load(
            Q
            + q_row[:, None].to(tl.int64) * stride_q_row
            + q_head[:, None] * stride_q_head
            + offs_d[None, :],
            mask=((q_head < HEADS) & (q_row < batch))[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        reduced = _qsa_score_tile(q, k, GROUP_ROWS, PADDED_HEADS) / score_scale

        rows = row_base + tl.arange(0, GROUP_ROWS)
        row_lens = tl.load(ContextLens + rows, mask=rows < batch, other=0)
        tl.store(
            Logits + rows[None, :].to(tl.int64) * stride_logits + offs_n[:, None],
            reduced,
            mask=(rows < batch)[None, :]
            & (row_lens > min_scored_len)[None, :]
            & (offs_n[:, None] < row_lens[None, :]),
        )


# (BLOCK_M query rows at four heads, BLOCK_N keys, num_warps) of the prefill
# kernel; fastest on MI455X (gfx1250) for 640-2560 rows over 12K-50K keys.
_PREFILL_CONFIG = (32, 128, 4)
# gfx1250, request-relative scoring: the config, the most key tiles per program,
# and the fewest programs per multiprocessor the doubling of tiles per program
# keeps (measured on MI455X: 1152 rows x 224 tiles -> 8 tiles per program,
# 256 x 224 -> 4, 64 x 224 and 1024 x 16 -> 1).
_PREFILL_TILES_CONFIG = (32, 128, 8)
_PREFILL_TILES_MAX = 8
_PREFILL_TILES_MIN_PROGRAMS_PER_SM = 7 / 4
# gfx1250: relative logits rows padded to a multiple of this many columns
# (256-byte rows) for the vector stores of whole tiles, which are slower than
# masked stores on rows aligned to 64 or 128 bytes.
_ALIGNED_COLUMNS = 64
# Keys per decode program.
_DECODE_BLOCK_N = 64


@functools.lru_cache(maxsize=None)
def _is_gfx1250() -> bool:
    return is_hip() and is_gfx1250_supported()


@functools.lru_cache(maxsize=None)
def _gluon_scores():
    try:
        from sglang.kernels.ops.attention import qsa_mqa_gluon
    except ImportError:  # Triton without Gluon's gfx1250 (cdna5) ops
        return None
    return qsa_mqa_gluon


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _check_operands(q: torch.Tensor, k: torch.Tensor) -> None:
    if q.dtype != k.dtype or q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(
            "Triton QSA MQA needs bf16 or fp8_e4m3fn Q and K of one dtype, "
            f"got q={q.dtype} k={k.dtype}"
        )
    head_dim = q.shape[-1]
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(
            f"Triton QSA MQA needs a power-of-two head_dim, got {head_dim}"
        )


def _launch_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float,
    relative: bool,
) -> None:
    rows, heads, head_dim = q.shape
    keys = k.shape[0]
    tiles = relative and _is_gfx1250()
    block_m, block_n, num_warps = _PREFILL_TILES_CONFIG if tiles else _PREFILL_CONFIG
    block_m = max(1, block_m * 4 // max(heads, 1))
    if heads & (heads - 1) or block_m * heads < 16:
        raise ValueError(f"Triton QSA prefill needs power-of-two heads, got {heads}")
    columns = logits.shape[1]
    grid_m = triton.cdiv(rows, block_m)
    column_tiles = triton.cdiv(columns, block_n)
    per_program = 1
    extra = {}
    if tiles:
        min_programs = _PREFILL_TILES_MIN_PROGRAMS_PER_SM * _num_sms(q.device.index)
        while (
            per_program < _PREFILL_TILES_MAX
            and grid_m * triton.cdiv(column_tiles, 2 * per_program) >= min_programs
        ):
            per_program *= 2
        extra["num_stages"] = 1
    # The relative kernel strides its program over the key tiles; the other
    # mode takes one tile per program.
    grid = (grid_m, triton.cdiv(column_tiles, per_program))
    _qsa_mqa_prefill_kernel[grid](
        q.contiguous(),
        k[:, 0].contiguous(),
        logits,
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        rows,
        keys,
        logits.stride(0),
        float(score_scale),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        RELATIVE=relative,
        ALIGNED=tiles and logits.stride(0) % _ALIGNED_COLUMNS == 0,
        num_warps=num_warps,
        **extra,
    )


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """fp32 [rows, keys] logits; -inf outside each row's [start, end)."""
    _check_operands(q, k)
    rows, keys = q.shape[0], k.shape[0]
    logits = torch.empty((rows, keys), dtype=torch.float32, device=q.device)
    if not rows or not keys:
        return logits.fill_(-float("inf"))
    _launch_prefill(
        q,
        k,
        logits,
        row_starts,
        row_ends,
        score_scale or math.sqrt(q.shape[-1]),
        relative=False,
    )
    return logits


def triton_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """fp32 [rows, width] logits; ``[r, j]`` is row r's score for key
    ``row_starts[r] + j``. Columns at or past a row's length are left unset.
    On gfx1250 the rows are padded (``logits.stride(0)`` > ``width``)."""
    _check_operands(q, k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    columns = width
    if _is_gfx1250():
        columns = triton.cdiv(width, _ALIGNED_COLUMNS) * _ALIGNED_COLUMNS
    logits = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    logits = logits[:, :width]
    scale = score_scale or math.sqrt(q.shape[-1])
    gluon = _gluon_scores() if _is_gfx1250() else None
    if gluon is not None and gluon.can_launch_qsa_prefill_scores(q, k, width):
        gluon.launch_qsa_prefill_scores(q, k, logits, row_starts, row_ends, scale)
        return logits
    _launch_prefill(q, k, logits, row_starts, row_ends, scale, relative=True)
    return logits


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
    rows_per_request: int = 1,
    num_query_heads: Optional[int] = None,
) -> torch.Tensor:
    """fp32 [rows, max_model_len] paged decode logits, -inf past each row's
    context length. With ``min_scored_len`` > 0, rows whose context length is at
    most that are not scored and the logits past each row's length are
    undefined, and on gfx1250 the rows can be padded (``logits.stride(0)`` >
    ``max_model_len``). ``rows_per_request`` > 1 lets that many consecutive rows (graph verify
    rows: one request's page table, increasing lengths) share key reads."""
    _check_operands(q, k_cache)
    rows, query_heads, head_dim = q.shape
    page_size = k_cache.shape[1]
    if k_cache.stride(-1) != 1 or q.stride(-1) != 1:
        raise ValueError("Triton QSA decode needs a unit head_dim stride")
    heads = (
        query_heads if num_query_heads is None else min(num_query_heads, query_heads)
    )
    group_rows = (
        rows_per_request
        if rows_per_request > 1
        and rows % rows_per_request == 0
        and rows_per_request & (rows_per_request - 1) == 0
        else 1
    )
    gluon = _gluon_scores() if _is_gfx1250() and min_scored_len > 0 else None
    use_gluon = gluon is not None and gluon.can_launch_qsa_decode_scores(
        q, k_cache, heads, group_rows
    )
    if min_scored_len > 0:
        # Whole tiles are stored without a mask.
        columns = max_model_len
        if use_gluon:
            columns = triton.cdiv(columns, _ALIGNED_COLUMNS) * _ALIGNED_COLUMNS
        logits = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
        logits = logits[:, :max_model_len]
    else:
        logits = torch.full(
            (rows, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
        )
    if not rows or not max_model_len or not page_table.shape[1]:
        return logits
    # The GEMM N dimension (rows x heads) must be at least 16 wide.
    padded_heads = max(triton.next_power_of_2(heads), 16 // group_rows)
    page_table = page_table.to(device=q.device, dtype=torch.int32)
    if page_table.stride(1) != 1:
        page_table = page_table.contiguous()
    context_lens = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    score_scale = float(score_scale or math.sqrt(head_dim))
    if use_gluon:
        gluon.launch_qsa_decode_scores(
            q,
            k_cache,
            page_table,
            context_lens,
            logits,
            score_scale,
            min_scored_len=int(min_scored_len),
            heads=heads,
            group_rows=group_rows,
        )
        return logits
    grid = (rows // group_rows, triton.cdiv(max_model_len, _DECODE_BLOCK_N))
    _qsa_mqa_decode_kernel[grid](
        q,
        k_cache,
        page_table,
        context_lens,
        logits,
        rows,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        score_scale,
        int(min_scored_len),
        HEADS=heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        GROUP_ROWS=group_rows,
        BLOCK_N=_DECODE_BLOCK_N,
        num_warps=4,
    )
    return logits


__all__ = [
    "triton_qsa_mqa_decode",
    "triton_qsa_mqa_prefill",
    "triton_qsa_mqa_prefill_relative",
]
