"""Vocab-parallel embedding rows read straight from the owning rank's shard over peer pointers (validated on gfx950
xGMI).

Every TP rank keeps its ``[shard, H]`` slice of the embedding table in symmetric memory, so a rank reads any token's row
from the rank that owns it: ``out[i] = table_{id // shard}[id % shard]``, a zero row for an id outside ``[0, vocab)``.
The tables are written once at load time and only read afterwards, so a lookup needs no barrier and no collective:
each rank fills the rows it needs (its sequence-parallel token shard, or every row of a decode batch) with plain loads,
instead of embedding against its own shard and reducing the zero-padded partials across ranks.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _peer_embedding_kernel(
    IDS,
    PTRS,
    OUT,
    rows,
    shard,
    vocab,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    for r in tl.static_range(ROWS_PER_PROGRAM):
        row = pid * ROWS_PER_PROGRAM + r
        if row < rows:
            tok = tl.load(IDS + row).to(tl.int64)
            valid = (tok >= 0) & (tok < vocab)
            tok = tl.where(valid, tok, 0)
            owner = tok // shard
            base = tl.load(PTRS + owner).to(tl.pointer_type(tl.bfloat16))
            src = tl.multiple_of(base, 16) + (tok - owner * shard) * H + cols
            x = tl.load(src, mask=valid & (cols < H), other=0.0)
            tl.store(OUT + row.to(tl.int64) * H + cols, x, mask=cols < H)


def peer_embedding(
    ids: torch.Tensor,
    table_ptrs: torch.Tensor,
    shard: int,
    vocab: int,
    hidden: int,
) -> torch.Tensor:
    """``[len(ids), hidden]`` BF16 rows for 1-D ``ids`` (int32 / int64) from the peer-mapped tables whose base addresses
    are ``table_ptrs`` (int64 on the device, one per rank in rank order), each a contiguous ``[shard, hidden]`` BF16
    table covering vocab ``[rank * shard, (rank + 1) * shard)``."""
    rows = ids.shape[0]
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=ids.device)
    if rows == 0:
        return out
    # Prefill shards: 4 rows x 1024 columns per program; decode batches: one row x 256 columns, to spread the
    # latency-bound remote reads over more programs. Measured at 2048 and 8 rows of 8192; not tuned further.
    wide = rows > 64
    rows_per_program, block_h = (4, 1024) if wide else (1, 256)
    _peer_embedding_kernel[
        (triton.cdiv(rows, rows_per_program), triton.cdiv(hidden, block_h))
    ](
        ids,
        table_ptrs,
        out,
        rows,
        shard,
        vocab,
        H=hidden,
        BLOCK_H=block_h,
        ROWS_PER_PROGRAM=rows_per_program,
        num_warps=4 if wide else 1,
    )
    return out
