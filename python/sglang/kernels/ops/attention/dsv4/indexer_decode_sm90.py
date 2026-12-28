"""DeepSeek-V4.1 index layers of a verify step on SM90 (``deepseek_v4/indexer_decode_sm90.cuh``).

Coverage: sm_90a only; 32 index heads of dim 128, top-512, candidate blocks
2048 x 8, 64-slot FP4 index-K pages; verify batches of 4 or 6 consecutive rows
per request (one request's rows share its page table row and have consecutive
positions; a padding group has request row 0 and position 0), at most 96
requests per call, contexts up to 2^20 positions (a call whose req_to_token
or page table reaches past ``MAX_POSITIONS`` raises). ``unsupported_operands``
names the operand layouts the kernels refuse; callers keep their own path
for those and for every other shape.

Numerics: scores are fp32 without the bf16 rounding points of the generic
path, and the linear half of relu(x) = (x + |x|) / 2 is carried in two E4M3
pieces, so a key's score differs from exact arithmetic by up to about
6.4e-4 * max_j |sum_h w_h q_hj| * sum_j |k_j| whatever the score itself is (a
key whose exact score is 0 can score slightly above 0). The selection is the
exact top-512 except among positions within that distance of the cut. Ties go
to the smaller position and the output is in position order. Results are not
bit-identical to the generic top-k paths.

A call of more than 64 requests of 4 rows (32 of 6) runs in parts, one after
the other on one score buffer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

ROWS_PER_REQUEST = (4, 6)
MAX_REQUESTS = 96
INDEX_HEADS, INDEX_HEAD_DIM, INDEX_TOPK = 32, 128, 512
CANDIDATE_BLOCKS, CANDIDATE_BLOCK_SIZE = 2048, 8
INDEX_K_PAGE_SIZE = 64
MAX_CONTEXT = 1 << 20
# Visible positions the select kernel's shared-memory bitmaps hold: MAXW words of
# 32 blocks of 8, less the 32 bytes pick() clears past the last block.
MAX_POSITIONS = (4352 * 4 - 32) * 8 * CANDIDATE_BLOCK_SIZE

# Layout constants shared with the .cuh: ROWS, QS_BYTES, sizeof(Meta), MAXG * ROWS.
_GROUP_ROWS = 4
_QS_BYTES, _META_BYTES = 136 * 128 + 1024, 64
_MAX_GROUP_ROWS = 256
_KV_PAGE = 4 * INDEX_K_PAGE_SIZE
# A candidate list entry holds index-K page * 8 + block in 24 bits.
_MAX_TABLE_PAGES = 1 << 21


class PublishedCandidates(msgspec.Struct, frozen=True):
    """Candidates the source layer publishes for one part of the call."""

    # [groups, 4 * 2048] int32: index-K page * 8 + block | row mask << 24
    ids: torch.Tensor
    # [2, groups] int32: entries of ids, then the positions of the group's longest row
    counts: torch.Tensor
    # [group rows, page_table width] uint8: one byte per index-K page, one bit per block
    bits: torch.Tensor


def unsupported_operands(
    mode: str, table: torch.Tensor, page_table: torch.Tensor
) -> Optional[str]:
    """Why the kernels of ``mode`` (full, source, consume) cannot read these operands, or None. Host-side properties only."""
    # The source merges 4 index-K pages per step (one uint4 of the page table
    # row, one 32-bit word of every bitmap); full reads one entry at a time and
    # consume reads no page table.
    if mode == "source" and page_table.shape[1] % 4:
        return "page_table_width"
    if table.shape[0] > _MAX_TABLE_PAGES:
        return "table_pages"
    if table.data_ptr() % 16 or page_table.data_ptr() % 16:
        return "alignment"
    return None


@cache_once
def _module(rows_per_request: int) -> Module:
    assert rows_per_request in ROWS_PER_REQUEST
    name = "sglang::dsv41_indexer_decode_sm90"
    return load_jit(
        "dsv41_indexer_decode_sm90",
        str(rows_per_request),
        cuda_files=["deepseek_v4/indexer_decode_sm90.cuh"],
        cuda_wrappers=[
            (mode.lower(), f"{name}::run<{name}::{mode}>")
            for mode in ("FULL", "SOURCE", "CONSUME")
        ],
        extra_cuda_cflags=(
            ["-DDSV41_INDEXER_DECODE_SPLIT6=1"] if rows_per_request == 6 else []
        ),
        cuda_arch_policy="specific",
    )


def prepare(rows_per_request: int) -> None:
    """Compile the kernels for this row count ahead of the first (possibly captured) call."""
    _module(rows_per_request)


def _rows_per_part(rows_per_request: int) -> int:
    if rows_per_request == _GROUP_ROWS:
        return _MAX_GROUP_ROWS
    return _MAX_GROUP_ROWS // (2 * _GROUP_ROWS) * rows_per_request


def _group_rows(rows: int, rows_per_request: int) -> int:
    if rows_per_request == _GROUP_ROWS:
        return rows
    return rows // rows_per_request * 2 * _GROUP_ROWS


def _call(
    mode: str,
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    req_to_token: torch.Tensor,
    table: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    rows_per_request: int,
    published: Optional[List[PublishedCandidates]] = None,
) -> List[Optional[PublishedCandidates]]:
    if rows_per_request not in ROWS_PER_REQUEST or q.shape[0] % rows_per_request:
        raise ValueError(
            f"{q.shape[0]} rows are not whole requests of {rows_per_request} rows "
            f"(supported: {ROWS_PER_REQUEST})"
        )
    # Positions are below req_to_token's width; a score row spans the page table.
    reach = max(
        req_to_token.shape[1] // (2 if mode == "full" else 1),
        0 if mode == "consume" else page_table.shape[1] * INDEX_K_PAGE_SIZE,
    )
    if reach > MAX_POSITIONS:
        raise ValueError(
            f"{mode}: {reach} positions are past the kernels' {MAX_POSITIONS}"
        )
    per = _rows_per_part(rows_per_request)
    parts, buf = [], None
    for i, s in enumerate(range(0, q.shape[0], per)):
        done, buf = _part(
            mode,
            q=q[s : s + per],
            weights=weights[s : s + per],
            req=req[s : s + per],
            pos=pos[s : s + per],
            req_to_token=req_to_token,
            table=table,
            page_table=page_table[s : s + per],
            out=out[s : s + per],
            rows_per_request=rows_per_request,
            published=published[i] if published else None,
            buf=buf,
        )
        parts.append(done)
    return parts


def _part(
    mode: str,
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    req_to_token: torch.Tensor,
    table: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    rows_per_request: int,
    published: Optional[PublishedCandidates],
    buf: Optional[torch.Tensor],
):
    dev = q.device
    rows = _group_rows(q.shape[0], rows_per_request)
    tiles = (
        _GROUP_ROWS * CANDIDATE_BLOCKS // CANDIDATE_BLOCK_SIZE
        if mode == "consume"
        else page_table.shape[1]
    )
    stride = tiles * INDEX_K_PAGE_SIZE
    # One size in every call, allocated first: a CUDA graph pool then holds it
    # once, where a smaller tensor taken before it would split the cached block.
    # req_to_token rounded up to its 256-token KV pages is the source's stride,
    # the largest of the three.
    cap = max(-(-req_to_token.shape[1] // _KV_PAGE) * _KV_PAGE, stride)
    if buf is None:  # the first part is the largest, and the parts run in order
        buf = torch.empty(
            (rows, cap + cap // CANDIDATE_BLOCK_SIZE), dtype=torch.float32, device=dev
        )
    scores, bmax = buf.view(-1), buf.view(-1)[rows * stride :]
    groups = rows // _GROUP_ROWS
    qtile = torch.empty(groups * _QS_BYTES, dtype=torch.uint8, device=dev)
    meta = torch.empty(groups * _META_BYTES, dtype=torch.uint8, device=dev)
    if mode == "source":
        published = PublishedCandidates(
            ids=torch.empty(
                (groups, _GROUP_ROWS * CANDIDATE_BLOCKS), dtype=torch.int32, device=dev
            ),
            counts=torch.empty((2, groups), dtype=torch.int32, device=dev),
            bits=torch.empty(
                (rows, page_table.shape[1]), dtype=torch.uint8, device=dev
            ),
        )
    module = _module(rows_per_request)
    launch = {"full": module.full, "source": module.source, "consume": module.consume}
    launch[mode](
        rows,
        2 if mode == "full" else 1,
        current_arch().num_sms,
        q,
        weights,
        req,
        pos,
        req_to_token,
        table,
        page_table,
        qtile,
        meta,
        scores,
        bmax,
        stride,
        published.ids if published is not None else None,
        published.counts if published is not None else None,
        published.bits if published is not None else None,
        out,
    )
    return published, buf


def dsv41_indexer_decode_full(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    req_to_token: torch.Tensor,
    table: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    rows_per_request: int,
) -> None:
    """Top-512 index-K slots of a ratio-2 layer into ``out`` [rows, 512] int32, -1 padded."""
    _call(
        "full",
        q=q,
        weights=weights,
        req=req,
        pos=pos,
        req_to_token=req_to_token,
        table=table,
        page_table=page_table,
        out=out,
        rows_per_request=rows_per_request,
    )


def dsv41_indexer_decode_source(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    req_to_token: torch.Tensor,
    table: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    rows_per_request: int,
) -> List[PublishedCandidates]:
    """Top-512 of a ratio-1 source layer into ``out``; returns its candidate blocks, one entry per part."""
    return _call(
        "source",
        q=q,
        weights=weights,
        req=req,
        pos=pos,
        req_to_token=req_to_token,
        table=table,
        page_table=page_table,
        out=out,
        rows_per_request=rows_per_request,
    )


def dsv41_indexer_decode_consume(
    *,
    published: List[PublishedCandidates],
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    req_to_token: torch.Tensor,
    table: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    rows_per_request: int,
) -> None:
    """Top-512 of a ratio-1 consumer layer among the candidates its source published for the same rows."""
    _call(
        "consume",
        q=q,
        weights=weights,
        req=req,
        pos=pos,
        req_to_token=req_to_token,
        table=table,
        page_table=page_table,
        out=out,
        rows_per_request=rows_per_request,
        published=published,
    )
