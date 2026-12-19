"""Long QSA relative prefill rows on gfx950 take the filtered exact top-k of
``sglang.kernels.ops.attention.qsa_filtered_topk_gfx950`` instead of the scorer + top-k
loop of ``QSAIndexer.select_prefill_tokens``; everything else keeps that loop."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

# Measured on MI355X (gfx950) with Qwen QSA prefill: below either bound the stock
# scorer + top-k loop is as fast, so those calls keep it.
MIN_ROWS = 7168
MIN_WIDTH = 16384
# The kernels' top-k shape: 512 blocks of 4 tokens, expanded to 2048 tokens.
_BLOCK_TOPK, _TOKEN_TOPK, _COMPRESS_RATIO = 512, 2048, 4

_ENABLED = is_hip() and envs.SGLANG_ENABLE_QSA_PREFILL_FILTERED_TOPK.get()
# Set once per process by prepare() (and cleared by an out-of-memory call);
# select_prefill_tokens reads it on every call.
armed = False
_ftk = None
_first_call_logged = False


def prepare(device: torch.device) -> None:
    """Build the kernels and check them once per process, before any graph capture.

    Leaves the path off (the stock loop) on any other platform or arch, when the
    switch is off, or when the build or the check fails."""
    global armed, _ftk
    if not _ENABLED or _ftk is not None:
        return
    from sglang.kernels.ops.attention import qsa_filtered_topk_gfx950 as ftk

    _ftk = ftk
    if not ftk.available():
        logger.info("QSA prefill filtered top-k off: needs a gfx950 GPU and hipcc")
        return
    try:
        mismatched = _check(ftk, device)
    except (RuntimeError, torch.OutOfMemoryError) as e:
        logger.warning("QSA prefill filtered top-k off: check launch failed: %s", e)
        return
    if mismatched:
        logger.warning(
            "QSA prefill filtered top-k off: %d of 32 check rows differ from the "
            "exhaustive exact top-k",
            mismatched,
        )
        return
    armed = True
    logger.info(
        "QSA prefill filtered top-k on for rows >= %d with >= %d compressed keys",
        MIN_ROWS,
        MIN_WIDTH,
    )


def _check(ftk, device) -> int:
    """Rows of a small integer-valued batch (every score exact in fp32) where the
    filtered selection differs from the fallback forced on every row."""
    rows, nkeys = 32, 4096
    gen = torch.Generator(device=device).manual_seed(0)
    q = torch.randint(-4, 5, (rows, 4, 128), generator=gen, device=device)
    keys = torch.randint(-4, 5, (nkeys, 1, 128), generator=gen, device=device)
    q, keys = q.to(torch.bfloat16), keys.to(torch.bfloat16)
    starts = torch.randint(0, 64, (rows,), generator=gen, device=device)
    starts = starts.to(torch.int32)
    ends = torch.full((rows,), nkeys, dtype=torch.int32, device=device)
    blocks, flag = ftk.filtered_blocks(q, keys, starts, ends, nkeys)
    blocks = ftk.exact_fallback(q, keys, starts, ends, nkeys, flag, blocks)
    exact = ftk.exact_fallback(
        q, keys, starts, ends, nkeys, flag, torch.empty_like(blocks), force=True
    )
    return int((blocks != exact).any(dim=1).sum())


def select(
    q: torch.Tensor,
    keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    max_row_keys: int,
    *,
    block_topk: int,
    token_topk: int,
    compress_ratio: int,
) -> Optional[torch.Tensor]:
    """The expanded [rows, token_topk + compress_ratio - 1] token selection of
    select_prefill_tokens (relative, expanded), or None for the stock loop."""
    global armed, _first_call_logged
    rows = q.shape[0]
    width = -(-max_row_keys // 4) * 4
    if (
        rows < MIN_ROWS
        or width < MIN_WIDTH
        or (block_topk, token_topk, compress_ratio)
        != (_BLOCK_TOPK, _TOKEN_TOPK, _COMPRESS_RATIO)
    ):
        return None
    try:
        blocks = _ftk.qsa_prefill_filtered_topk(q, keys, row_starts, row_ends, width)
    except torch.OutOfMemoryError:
        # The workspace is not reserved by the memory planner: after one OOM the
        # path stays off for the process (every later call uses the stock loop).
        armed = False
        logger.warning(
            "QSA prefill filtered top-k off: out of memory for %d rows x %d keys "
            "(%.0f MB workspace); the stock loop is used from now on",
            rows,
            width,
            _ftk.workspace_bytes(rows, width) / 1e6,
        )
        if torch.cuda.is_current_stream_capturing():
            raise
        return None
    if blocks is None:
        return None
    if not _first_call_logged:
        _first_call_logged = True
        logger.info(
            "QSA prefill filtered top-k: first call, %d rows x %d keys", rows, width
        )
    return expand_qsa_block_indices(
        blocks,
        query_positions,
        sequence_lengths,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
    )
