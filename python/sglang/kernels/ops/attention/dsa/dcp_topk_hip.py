"""DCP sparse-attention top-2048 on AMD (csrc/dsa/dcp_topk_hip.cuh).

One launch picks a rank's local candidates; after the scores alone are all-gathered, one picks
the global top-2048 and keeps the rank's own winners as KV slots. Positions never leave the
rank. Row lengths are read on the device, so the logits buffer may be wider than any row.

With the DCP8 IPC communicator of dcp_a2a_hip, the exchange, the global pick and the local
compaction are one launch (csrc/dsa/dcp_topk_gather_hip.cuh).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.attention.dsa.dcp_a2a_hip import (
    TOPK_DATA_BYTES,
    TOPK_DATA_OFFSET,
    WORLD_SIZE,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.attention.dsa.dcp_a2a_hip import DcpLLComm

TOPK = 2048
# Scores per thread held in registers (1024 threads); longer rows re-read the excess
# per pass. 16 covers a DCP8 rank's share of a 131K context; 32 spills on gfx950.
_LOCAL_PER_THREAD = 16
# A row needing fewer chunks stays in one block: below 3 chunks the merge costs more than
# the shorter re-reads save on MI355X.
_LOCAL_MIN_CHUNKS = 3
# Matches TOPK_MAX_ROWS in dcp_a2a_hip.py (384 covers c48 48x6 and 48x8 verify batches).
GATHER_MAX_ROWS = 384


@cache_once
def _local_module(per: int) -> Module:
    args = make_cpp_args(per)
    return load_jit(
        "dcp_local_candidates_hip",
        *args,
        cuda_files=["dsa/dcp_topk_hip.cuh"],
        cuda_wrappers=[("run", f"DcpLocalCandidatesHip<{args}>::run")],
    )


@cache_once
def _local_chunked_module(per: int) -> Module:
    args = make_cpp_args(per)
    return load_jit(
        "dcp_local_candidates_chunked_hip",
        *args,
        cuda_files=["dsa/dcp_topk_hip.cuh"],
        cuda_wrappers=[("run", f"DcpLocalCandidatesChunkedHip<{args}>::run")],
    )


@cache_once
def _global_module(world: int) -> Module:
    args = make_cpp_args(world)
    return load_jit(
        "dcp_global_slots_hip",
        *args,
        cuda_files=["dsa/dcp_topk_hip.cuh"],
        cuda_wrappers=[("run", f"DcpGlobalSlotsHip<{args}>::run")],
    )


@cache_once
def _gather_module() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "dcp_topk_gather_hip",
        cuda_files=["dsa/dcp_topk_gather_hip.cuh"],
        cuda_wrappers=[
            ("run", "DcpTopkGatherHip::run"),
            ("grid_size", "DcpTopkGatherHip::grid_size"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
    )


@cache_once
def _global_localized_module(world: int) -> Module:
    args = make_cpp_args(world)
    return load_jit(
        "dcp_global_slots_localized_hip",
        *args,
        cuda_files=["dsa/dcp_topk_hip.cuh"],
        cuda_wrappers=[("run", f"DcpGlobalSlotsLocalizedHip<{args}>::run")],
    )


def supports_dcp_topk_hip(topk: int, world: int) -> bool:
    return topk == TOPK and world in (2, 4, 8)


def dcp_local_candidates_hip(
    logits: torch.Tensor, local_lens: torch.Tensor, world: int, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The top-2048 of logits[i, :local_lens[i]]: [rows, 2048] fp32 scores (-inf padded), to
    all-gather, and their [rows, 2048] int32 global positions (-1 padded), kept on the rank.
    Local position j is global position j * world + rank."""
    rows = local_lens.shape[0]
    scores = torch.empty((rows, TOPK), dtype=torch.float32, device=logits.device)
    positions = torch.empty((rows, TOPK), dtype=torch.int32, device=logits.device)
    max_chunks = _local_max_chunks(logits.shape[1])
    if max_chunks > 1:
        chunk_scores = torch.empty(
            (rows, max_chunks, TOPK), dtype=torch.float32, device=logits.device
        )
        chunk_positions = torch.empty_like(chunk_scores, dtype=torch.int32)
        _local_chunked_module(_LOCAL_PER_THREAD).run(
            logits,
            local_lens.to(torch.int32),
            scores,
            positions,
            chunk_scores,
            chunk_positions,
            _LOCAL_MIN_CHUNKS,
            world,
            rank,
        )
        return scores, positions
    _local_module(_LOCAL_PER_THREAD).run(
        logits, local_lens.to(torch.int32), scores, positions, world, rank
    )
    return scores, positions


# 1 selects the single-block kernel; the merge holds at most one block's registers of candidates.
def _local_max_chunks(width: int) -> int:
    chunks = triton.cdiv(width, _LOCAL_PER_THREAD * 1024)
    if chunks < _LOCAL_MIN_CHUNKS:
        return 1
    return min(chunks, _LOCAL_PER_THREAD * 1024 // TOPK)


def dcp_global_slots_hip(
    gathered: torch.Tensor,
    positions: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    span: int,
    world: int,
    rank: int,
) -> torch.Tensor:
    """This rank's share of the top-2048 per row of the rank-major [world * rows, 2048]
    gathered scores, with ``positions`` this rank's from dcp_local_candidates_hip.

    Written to out [rows, 2048] as slots page_table[p // span] * span + p % span where the
    winner is this rank's, -1 elsewhere: every rank computes the same winner set, so the
    ranks' outputs are disjoint and their union is the global top-k."""
    _global_module(world).run(
        gathered, positions, global_lens, page_table, out, span, rank
    )
    return out


def preload_dcp_topk_gather_hip() -> None:
    """Compile dcp_topk_gather_hip's kernel; a launch inside graph capture must not."""
    _gather_module()


def supports_dcp_topk_gather_hip(
    rows: int, topk: int, world: int, comm: Optional[DcpLLComm], device: torch.device
) -> bool:
    """Whether dcp_topk_gather_hip serves this batch; the same on every rank, which hold the
    communicator collectively and see the same row count."""
    return (
        comm is not None
        and comm.topk_state is not None
        and comm.topk_state.device == device
        and topk == TOPK
        and world == WORLD_SIZE
        and 0 < rows <= min(comm.topk_max_rows, GATHER_MAX_ROWS)
    )


def dcp_topk_gather_hip(
    scores: torch.Tensor,
    positions: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    out_len: torch.Tensor,
    span: int,
    comm: DcpLLComm,
) -> torch.Tensor:
    """The global top-2048 of the ranks' dcp_local_candidates_hip scores, exchanged inside the
    launch: this rank's winners as local KV slots (slot // world) compacted to the front of
    out [rows, 2048], -1 after, and their counts in out_len [rows].

    Equal to dcp_global_slots_hip over the all-gathered scores followed by
    dcp_localize_compact. Every rank of the group must run it in the same order."""
    _gather_module().run(
        scores,
        positions,
        global_lens,
        page_table,
        out,
        out_len,
        int(comm.comm._ptr),
        comm.data_ptrs,
        TOPK_DATA_OFFSET,
        TOPK_DATA_BYTES,
        comm.topk_state,
        span,
    )
    return out


def dcp_global_slots_localized_hip(
    gathered: torch.Tensor,
    positions: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    local_lens: torch.Tensor,
    span: int,
    world: int,
    rank: int,
) -> torch.Tensor:
    """``dcp_global_slots_hip``, then ``dcp_localize_compact`` of those slots, in one
    launch: writes this rank's rows (slot // world) compacted to the front of ``out``,
    -1 after, and their int32 counts to ``local_lens``; returns ``out``."""
    _global_localized_module(world).run(
        gathered, positions, global_lens, page_table, out, local_lens, span, rank
    )
    return out


@triton.jit
def _pack_candidates_kernel(
    logits,
    logits_stride,
    local_idx,
    out,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    TOPK: tl.constexpr,
):
    # local top-k positions -> (fp32 score bits, global position or -1) pairs
    row = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    i = tl.load(local_idx + row.to(tl.int64) * TOPK + offs)
    valid = i >= 0
    score = tl.load(
        logits + row.to(tl.int64) * logits_stride + tl.where(valid, i, 0),
        mask=valid,
        other=0.0,
    )
    base = out + row.to(tl.int64) * TOPK * 2
    tl.store(base + offs * 2, score.to(tl.int32, bitcast=True))
    tl.store(base + offs * 2 + 1, tl.where(valid, i * WORLD + RANK, -1))


@triton.jit
def _gather_candidates_kernel(
    gathered,
    num_rows,
    global_lens,
    scores,
    positions,
    lengths,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Rank-major [WORLD * rows, TOPK] (score bits, position) pairs -> row-major
    # [rows, WORLD * TOPK] scores (-inf where none) and positions (-1 where none).
    src_row = tl.program_id(0)
    rank = src_row // num_rows
    row = src_row % num_rows
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_block = offs < TOPK
    # Prefix-only gathers leave the padding undefined; read this rank's share only.
    n = (tl.load(global_lens + row) + WORLD - 1 - rank) // WORLD
    mask = offs < tl.minimum(n, TOPK)
    base = gathered + src_row.to(tl.int64) * TOPK * 2
    score = tl.load(base + offs * 2, mask=mask, other=0).to(tl.float32, bitcast=True)
    pos = tl.load(base + offs * 2 + 1, mask=mask, other=-1)
    keep = mask & (pos >= 0)
    dst = row.to(tl.int64) * WORLD * TOPK + rank * TOPK + offs
    tl.store(scores + dst, tl.where(keep, score, float("-inf")), mask=in_block)
    tl.store(positions + dst, tl.where(keep, pos, -1), mask=in_block)
    if rank == 0 and tl.program_id(1) == 0:
        tl.store(lengths + row, WORLD * TOPK)


@triton.jit
def _candidates_to_slots_kernel(
    idx,
    positions,
    page_table,
    page_table_stride,
    out,
    span,
    NUM_CANDIDATES: tl.constexpr,
    TOPK: tl.constexpr,
):
    # selected candidate -> its global position p -> widened slot, -1 if none
    row = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    i = tl.load(idx + row.to(tl.int64) * TOPK + offs)
    p = tl.load(
        positions + row.to(tl.int64) * NUM_CANDIDATES + i, mask=i >= 0, other=-1
    )
    valid = p >= 0
    page = tl.load(
        page_table + row.to(tl.int64) * page_table_stride + p // span,
        mask=valid,
        other=0,
    )
    tl.store(
        out + row.to(tl.int64) * TOPK + offs,
        tl.where(valid, page * span + p % span, -1),
    )
