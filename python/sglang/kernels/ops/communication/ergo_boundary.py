# SPDX-License-Identifier: Apache-2.0
"""Ergo's layer boundaries in decode and target verify on ROCm gfx950 TP4: the
all-reduce of a sublayer's partial output and the norms after it in one launch.

- Attention boundary: the bf16 attention partial [T, 8192] is summed over the
  group, then `ergo_norm_residual_norm` (branch norm, blend into the fp32
  residual, next norm).
- MoE boundary: the packed fp32 [shared | routed] partial [2T, 8192] is summed,
  then `ergo_moe_out_norm_residual_norm` (shared-expert output norm, add, bf16
  round, blend, next norm).

Each is bit-identical on every rank to the pair it replaces: aiter's
CustomAllreduce on its default dispatch, then the norm kernel. Every element is
summed in fp32 in the order that all-reduce sums it (ranks 0..3 in its one-stage
kernel, below 160 KB; in its two-stage kernel starting at the rank whose quarter
of the flat buffer holds the element) and rounded once to the partial's dtype;
the norms run the norm kernels' own row functions on the summed rows.

The producer of a partial writes it into this rank's region of a PeerBuffer of
ordinary memory: the producer's kernel boundary makes it visible, and peers
read it at system scope. The launch's own hand-offs live in an uncached
PeerBuffer. A launch runs one of two plans:

- One-shot (attention): workgroup r sums row r of the four partials in
  registers and runs the norms on it.
- Two-shot: rank k sums rows [k * q, (k + 1) * q), q = ceil(T / 4), in column
  chunks into uncached sum rows and counts each chunk in the row's arrival
  counter; the row's last workgroup runs the norms on the summed row,
  publishes the new residual (fp32) and next input (bf16) and flags the row on
  every rank; then (row, column chunk) workgroups on every rank wait for the
  row's flag and copy its owner's published outputs.

A sharded plan (more than 56 rows) is a two-shot whose fp32 residual stream
stays on the owner's rows: the residual in and out are this rank's
`owned_rows` only (padded to q rows), and the launch publishes and copies only
the bf16 next input (with a capture, also the new residual in bf16): the
gather moves 16 KB a row instead of the fp32 sum's 64 KB.

Every summing workgroup j first stores the launch's tag into flag j of this rank
on every peer (stream order guarantees this rank's producer has finished), then
waits for flag j of every peer. The copying workgroups of a two-shot launch come
after every summing workgroup and wait only on published rows, so a launch
cannot deadlock.

Tags come from the step epoch (`begin_step`, one device op a step, replayed by a
captured graph) and the launch's slot in the step (`tag.tag_of`); no flag is
reset (a row's last workgroup zeroes its counter).

Buffer reuse: a rank rewrites a kind's partial and published rows only in that
kind's next launch, after its producer; between two launches of a kind every
rank must pass a point that waits for every peer (the other boundary's launch or
all-reduce, on the same stream), so every peer has finished reading the earlier
launch's rows by then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.mono.common.peer import PeerBuffer
from sglang.kernels.mono.common.tag import EPOCH_PERIOD, TAG_SLOTS
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    _moe_out_norm_residual_norm_row,
    _norm_residual_norm_row,
    row_launch,
)

WORLD_SIZE = 4
HIDDEN_SIZE = 8192
MAX_CHUNKS = 16
ATTENTION, MOE = 0, 1
# The custom all-reduce sums in one stage below this many bytes on 4 ranks.
_ONE_STAGE_BYTES = 160 * 1024


@dataclass(frozen=True)
class Plan:
    """One-shot (attention only, one workgroup a row) or two-shot with the
    column chunks a row's sum and copy are split into. A sharded plan is a
    two-shot whose residual stays on the owner's rows (`ErgoBoundary.sharded_*`)."""

    two_shot: bool
    chunks: int
    sharded: bool = False
    # column chunks a row's copy is split into (two-shot); 0: `chunks`
    gather_chunks: int = 0

    @property
    def copy_chunks(self) -> int:
        return self.gather_chunks or self.chunks


# Static dispatch by rows: (fewest rows, most rows, plan); rows outside every
# entry keep the all-reduce and the norm kernel. From the TP4 MI355X boundary
# microbenchmark (verify rows, 7 a request). Below 5 rows the all-reduce runs
# low-latency kernels whose sum order this kernel does not follow. Above 56
# rows both boundaries are sharded (the model keeps the residual stream on the
# owner's rows from its first MoE block on).
DISPATCH = {
    ATTENTION: (
        (5, 9, Plan(two_shot=False, chunks=1)),
        (57, 300, Plan(two_shot=True, chunks=1, sharded=True)),
        (301, 448, Plan(two_shot=True, chunks=8, sharded=True, gather_chunks=1)),
    ),
    MOE: (
        (28, 56, Plan(two_shot=True, chunks=2)),
        (57, 300, Plan(two_shot=True, chunks=2, sharded=True, gather_chunks=1)),
        (301, 448, Plan(two_shot=True, chunks=8, sharded=True, gather_chunks=1)),
    ),
}


def plan_for(kind: int, rows: int) -> Optional[Plan]:
    """The launch plan of `rows` rows at boundary `kind`; None: the pair runs."""
    for min_rows, max_rows, plan in DISPATCH[kind]:
        if min_rows <= rows <= max_rows:
            return plan
    return None


def owned_rows(rows: int, rank: int) -> tuple[int, int]:
    """(first row, row count) of the rows rank `rank` owns in a two-shot launch
    of `rows` rows: [rank * q, (rank + 1) * q), q = ceil(rows / 4), clipped."""
    q = -(-rows // WORLD_SIZE)
    first = min(rank * q, rows)
    return first, min(q, rows - first)


@triton.jit
def _wait_stores():
    # This thread's stores are done (acknowledged) before what follows.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, $1",
        "=v,v",
        [tl.full([], 0, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_flag(flag_ptr, tag):
    # An atomic read: a plain load of the flag could be hoisted out of the loop.
    # A start flag guards a peer's partial (cached memory, read at system
    # scope), a row flag the owner's published rows (uncached); their loads
    # issue only once the loop has exited.
    while tl.atomic_add(flag_ptr, 0, sem="relaxed", scope="sys") != tag:
        pass


@triton.jit
def _rank(RANK: tl.constexpr, p0, p1, p2, p3):
    if RANK == 0:
        return p0
    elif RANK == 1:
        return p1
    elif RANK == 2:
        return p2
    else:
        return p3


@triton.jit
def _load_partial(ptr, offsets, RANK: tl.constexpr, SOURCE: tl.constexpr):
    # A peer's partial is read at system scope (no cached copy of an earlier
    # launch's data); this rank's own from its caches.
    if SOURCE == RANK:
        return tl.load(ptr + offsets)
    return tl.load(ptr + offsets, cache_modifier=".cv")


@triton.jit
def _pick(k: tl.constexpr, owner, v0, v1, v2, v3):
    # Partial of rank (owner + k) % 4, owner a tensor of ranks.
    r = (owner + k) % 4
    return tl.where(r == 0, v0, tl.where(r == 1, v1, tl.where(r == 2, v2, v3)))


@triton.jit
def _sum4(
    flat,
    quarter,
    part0,
    part1,
    part2,
    part3,
    RANK: tl.constexpr,
    ONE_STAGE: tl.constexpr,
):
    # Elements at flat indices `flat` of the four ranks' partials, summed in fp32
    # in the all-reduce's order.
    v0 = _load_partial(part0, flat, RANK, 0).to(tl.float32)
    v1 = _load_partial(part1, flat, RANK, 1).to(tl.float32)
    v2 = _load_partial(part2, flat, RANK, 2).to(tl.float32)
    v3 = _load_partial(part3, flat, RANK, 3).to(tl.float32)
    if ONE_STAGE:
        return ((v0 + v1) + v2) + v3
    owner = tl.minimum(flat // quarter, 3)
    acc = _pick(0, owner, v0, v1, v2, v3)
    acc += _pick(1, owner, v0, v1, v2, v3)
    acc += _pick(2, owner, v0, v1, v2, v3)
    acc += _pick(3, owner, v0, v1, v2, v3)
    return acc


@triton.jit
def _boundary_kernel(
    part0,
    part1,
    part2,
    part3,
    sums,
    published_residual0,
    published_residual1,
    published_residual2,
    published_residual3,
    published_next0,
    published_next1,
    published_next2,
    published_next3,
    flags0,
    flags1,
    flags2,
    flags3,
    row_flags0,
    row_flags1,
    row_flags2,
    row_flags3,
    counters,
    residual_ptr,
    residual_output_ptr,
    next_input_ptr,
    capture_ptr,
    shared_norm_weight_ptr,
    branch_norm_weight_ptr,
    branch_coefficient_ptr,
    residual_coefficient_ptr,
    next_norm_weight_ptr,
    epoch_ptr,
    slot,
    rows,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    THREADS: tl.constexpr,
    PARTS_VEC: tl.constexpr,
    KERNEL_VEC: tl.constexpr,
    RANK: tl.constexpr,
    MOE: tl.constexpr,
    ONE_STAGE: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    CHUNKS: tl.constexpr,
    GATHER_CHUNKS: tl.constexpr,
    SHARDED: tl.constexpr,
    CAPTURE: tl.constexpr,
    SUMMED: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    EPOCH_PERIOD: tl.constexpr,
    TAG_SLOTS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    tag = (tl.load(epoch_ptr) % EPOCH_PERIOD) * TAG_SLOTS + slot + 1
    if TWO_SHOT:
        rows_per_rank = (rows + 3) // 4
    else:
        rows_per_rank = rows
    sum_groups = rows_per_rank * CHUNKS
    if pid < sum_groups and SUMMED:
        # The owned rows' sums are in `sums` (the fused MoE launch's): one workgroup a row runs the norms,
        # publishes their outputs and flags the row on every rank.
        row = pid + RANK * rows_per_rank
        row_start = row.to(tl.int64) * hidden_dim
        if row < rows:
            local = (RANK * rows_per_rank).to(tl.int64) * hidden_dim
            _moe_out_norm_residual_norm_row(
                row_start,
                residual_output_ptr - local,
                _rank(
                    RANK,
                    published_next0,
                    published_next1,
                    published_next2,
                    published_next3,
                ),
                sums,
                sums + rows.to(tl.int64) * hidden_dim,
                residual_ptr - local,
                shared_norm_weight_ptr,
                branch_norm_weight_ptr,
                branch_coefficient_ptr,
                residual_coefficient_ptr,
                next_norm_weight_ptr,
                eps,
                hidden_dim,
                BLOCK_SIZE,
                THREADS,
                PARTS_VEC,
                KERNEL_VEC,
            )
            _wait_stores()
            tl.debug_barrier()
            if CAPTURE:
                cols = tl.arange(0, BLOCK_SIZE)
                new_residual = tl.load(
                    residual_output_ptr - local + row_start + cols,
                    mask=cols < hidden_dim,
                    cache_modifier=".cv",
                )
                tl.store(
                    _rank(
                        RANK,
                        published_residual0,
                        published_residual1,
                        published_residual2,
                        published_residual3,
                    )
                    + row_start
                    + cols,
                    new_residual.to(tl.bfloat16),
                    mask=cols < hidden_dim,
                )
                _wait_stores()
                tl.debug_barrier()
            tl.store(row_flags0 + row, tag)
            tl.store(row_flags1 + row, tag)
            tl.store(row_flags2 + row, tag)
            tl.store(row_flags3 + row, tag)
    elif pid < sum_groups:
        # Announce this rank's partial, then wait for the peers'.
        if RANK != 0:
            tl.store(flags0 + RANK * MAX_GROUPS + pid, tag)
        if RANK != 1:
            tl.store(flags1 + RANK * MAX_GROUPS + pid, tag)
        if RANK != 2:
            tl.store(flags2 + RANK * MAX_GROUPS + pid, tag)
        if RANK != 3:
            tl.store(flags3 + RANK * MAX_GROUPS + pid, tag)
        own_flags = _rank(RANK, flags0, flags1, flags2, flags3)
        for src in tl.static_range(4):
            if src != RANK:
                _wait_flag(own_flags + src * MAX_GROUPS + pid, tag)

        row = pid // CHUNKS
        if TWO_SHOT:
            row += RANK * rows_per_rank
        row_start = row.to(tl.int64) * hidden_dim
        if row < rows:
            if TWO_SHOT:
                # Sum one chunk of an owned row; the row's last workgroup runs the
                # norms, publishes their outputs and flags the row on every rank.
                CHUNK: tl.constexpr = hidden_dim // CHUNKS
                offsets = row_start + (pid % CHUNKS) * CHUNK + tl.arange(0, CHUNK)
                if MOE:
                    # [shared | routed], fp32: row `row` of each half.
                    quarter = rows.to(tl.int64) * (2 * hidden_dim // 4)
                    for half in tl.static_range(2):
                        flat = offsets + half * rows.to(tl.int64) * hidden_dim
                        tl.store(
                            sums + flat,
                            _sum4(
                                flat,
                                quarter,
                                part0,
                                part1,
                                part2,
                                part3,
                                RANK,
                                ONE_STAGE,
                            ),
                        )
                else:
                    quarter = rows.to(tl.int64) * (hidden_dim // 4)
                    acc = _sum4(
                        offsets, quarter, part0, part1, part2, part3, RANK, ONE_STAGE
                    )
                    tl.store(sums + offsets, acc.to(tl.bfloat16))
                # Every thread's sum stores are acknowledged before the count, and
                # the sums are uncached: a relaxed count orders them.
                _wait_stores()
                tl.debug_barrier()
                arrived = tl.atomic_add(counters + row, 1, sem="relaxed", scope="gpu")
                if arrived == CHUNKS - 1:
                    tl.store(counters + row, 0)
                    out_next = _rank(
                        RANK,
                        published_next0,
                        published_next1,
                        published_next2,
                        published_next3,
                    )
                    if SHARDED:
                        # The residual's rows are this rank's own: row `row` sits at
                        # local row `row - RANK * rows_per_rank`.
                        local = (RANK * rows_per_rank).to(tl.int64) * hidden_dim
                        in_residual = residual_ptr - local
                        out_residual = residual_output_ptr - local
                    else:
                        in_residual = residual_ptr
                        out_residual = _rank(
                            RANK,
                            published_residual0,
                            published_residual1,
                            published_residual2,
                            published_residual3,
                        )
                    if MOE:
                        _moe_out_norm_residual_norm_row(
                            row_start,
                            out_residual,
                            out_next,
                            sums,
                            sums + rows.to(tl.int64) * hidden_dim,
                            in_residual,
                            shared_norm_weight_ptr,
                            branch_norm_weight_ptr,
                            branch_coefficient_ptr,
                            residual_coefficient_ptr,
                            next_norm_weight_ptr,
                            eps,
                            hidden_dim,
                            BLOCK_SIZE,
                            THREADS,
                            PARTS_VEC,
                            KERNEL_VEC,
                        )
                    else:
                        _norm_residual_norm_row(
                            row_start,
                            out_residual,
                            out_next,
                            tl.load(sums + row_start + tl.arange(0, BLOCK_SIZE)).to(
                                tl.float32
                            ),
                            in_residual,
                            branch_norm_weight_ptr,
                            branch_coefficient_ptr,
                            residual_coefficient_ptr,
                            next_norm_weight_ptr,
                            eps,
                            hidden_dim,
                            BLOCK_SIZE,
                        )
                    _wait_stores()
                    tl.debug_barrier()
                    if CAPTURE:
                        # The new residual in bf16 for every rank: read back from
                        # memory past the caches, then published beside the next input.
                        cols = tl.arange(0, BLOCK_SIZE)
                        new_residual = tl.load(
                            out_residual + row_start + cols,
                            mask=cols < hidden_dim,
                            cache_modifier=".cv",
                        )
                        tl.store(
                            _rank(
                                RANK,
                                published_residual0,
                                published_residual1,
                                published_residual2,
                                published_residual3,
                            )
                            + row_start
                            + cols,
                            new_residual.to(tl.bfloat16),
                            mask=cols < hidden_dim,
                        )
                        _wait_stores()
                        tl.debug_barrier()
                    tl.store(row_flags0 + row, tag)
                    tl.store(row_flags1 + row, tag)
                    tl.store(row_flags2 + row, tag)
                    tl.store(row_flags3 + row, tag)
            else:
                # The summed row stays in registers, laid out as the norm
                # kernel's load of it.
                flat = row_start + tl.arange(0, BLOCK_SIZE)
                branch = _sum4(
                    flat,
                    rows.to(tl.int64) * (hidden_dim // 4),
                    part0,
                    part1,
                    part2,
                    part3,
                    RANK,
                    ONE_STAGE,
                )
                _norm_residual_norm_row(
                    row_start,
                    residual_output_ptr,
                    next_input_ptr,
                    branch.to(tl.bfloat16).to(tl.float32),
                    residual_ptr,
                    branch_norm_weight_ptr,
                    branch_coefficient_ptr,
                    residual_coefficient_ptr,
                    next_norm_weight_ptr,
                    eps,
                    hidden_dim,
                    BLOCK_SIZE,
                )
    else:
        # Two-shot: copy one chunk of a row's published outputs from its owner.
        CHUNK_G: tl.constexpr = hidden_dim // GATHER_CHUNKS
        g = pid - sum_groups
        row = g // GATHER_CHUNKS
        _wait_flag(
            _rank(RANK, row_flags0, row_flags1, row_flags2, row_flags3) + row, tag
        )
        owner = row // rows_per_rank
        offsets = (
            row.to(tl.int64) * hidden_dim
            + (g % GATHER_CHUNKS) * CHUNK_G
            + tl.arange(0, CHUNK_G)
        )
        published_residual = tl.where(
            owner == 0,
            published_residual0,
            tl.where(
                owner == 1,
                published_residual1,
                tl.where(owner == 2, published_residual2, published_residual3),
            ),
        )
        published_next = tl.where(
            owner == 0,
            published_next0,
            tl.where(
                owner == 1,
                published_next1,
                tl.where(owner == 2, published_next2, published_next3),
            ),
        )
        if SHARDED:
            if CAPTURE:
                tl.store(capture_ptr + offsets, tl.load(published_residual + offsets))
        else:
            tl.store(
                residual_output_ptr + offsets, tl.load(published_residual + offsets)
            )
        tl.store(next_input_ptr + offsets, tl.load(published_next + offsets))


def _peer_regions(sizes, cpu_group, rank, device, uncached):
    """A PeerBuffer holding `sizes` ((key, bytes), ...) back to back, and each
    region on every rank: {key: [rank 0's view, .., rank 3's]}."""
    offsets, total = [], 0
    for key, nbytes in sizes:
        offsets.append((key, total, nbytes))
        total += -(-nbytes // 256) * 256
    buffer = PeerBuffer(total, cpu_group, rank, WORLD_SIZE, device, uncached=uncached)
    views = [buffer.view(q) for q in range(WORLD_SIZE)]
    regions = {
        key: [views[q][off : off + nbytes] for q in range(WORLD_SIZE)]
        for key, off, nbytes in offsets
    }
    return buffer, regions


class ErgoBoundary:
    """Built by every rank of the TP4 group over its CPU (gloo) group, outside
    graph capture; every rank calls the same boundaries in the same order, with
    the buffer-reuse requirement in the module docstring. `max_rows`: the most
    rows a launch takes (default: the dispatch's)."""

    def __init__(
        self, cpu_group, rank: int, device: torch.device, max_rows: Optional[int] = None
    ) -> None:
        self.rank, self.device = rank, device
        self.max_rows = max_rows or max(
            max_rows for entries in DISPATCH.values() for _, max_rows, _ in entries
        )
        h, rows = HIDDEN_SIZE, self.max_rows
        self.max_groups = rows * MAX_CHUNKS
        part = {ATTENTION: rows * h * 2, MOE: 2 * rows * h * 4}
        # the fused MoE launch's routed rows, bf16 (the route sum rounds them to bf16, so their fp32 sums are the same)
        self._partials, regions = _peer_regions(
            [((kind, "part"), part[kind]) for kind in (ATTENTION, MOE)]
            + [((MOE, "routed16"), rows * h * 2)],
            cpu_group,
            rank,
            device,
            uncached=False,
        )
        hand_offs = []
        for kind in (ATTENTION, MOE):
            hand_offs += [
                ((kind, "sums"), part[kind]),
                ((kind, "published_residual"), rows * h * 4),
                ((kind, "published_next"), rows * h * 2),
                ((kind, "flags"), WORLD_SIZE * self.max_groups * 4),
                ((kind, "row_flags"), rows * 4),
                ((kind, "counters"), rows * 4),
            ]
        # the fused MoE launch's hand-offs: a row's arrivals (a word a rank) and the launch's start words
        hand_offs += [
            ((MOE, "arrive"), rows * WORLD_SIZE * 4),
            ((MOE, "start"), WORLD_SIZE * 4),
        ]
        self._hand_offs, more = _peer_regions(
            hand_offs, cpu_group, rank, device, uncached=True
        )
        self._regions = {**regions, **more}
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)

    def _region(self, kind: int, name: str, dtype: torch.dtype) -> list:
        return [r.view(dtype) for r in self._regions[kind, name]]

    def begin_step(self) -> None:
        """Advance the step epoch: once a forward that calls any boundary, on
        every rank, before the first one."""
        self.epoch.add_(1)

    def attention_partial(self, rows: int) -> torch.Tensor:
        """This rank's attention partial for an attention boundary of `rows`
        rows, bf16 [rows, 8192]: the producer writes it here."""
        part = self._region(ATTENTION, "part", torch.bfloat16)[self.rank]
        return part[: rows * HIDDEN_SIZE].view(rows, HIDDEN_SIZE)

    def moe_partial(self, rows: int) -> torch.Tensor:
        """This rank's packed [shared | routed] partial for a MoE boundary of
        `rows` rows, fp32 [2 * rows, 8192]."""
        part = self._region(MOE, "part", torch.float32)[self.rank]
        return part[: 2 * rows * HIDDEN_SIZE].view(2 * rows, HIDDEN_SIZE)

    def fused_moe_buffers(self, rows: int) -> dict:
        """What the fused MoE launch of `rows` rows writes and reads: every rank's
        packed partial (fp32 [2 * rows, 8192], data pointers; the launch reads its
        shared rows), routed rows (bf16 [rows, 8192]), arrival words and
        start words (uncached), this rank's sums (uncached) and the step epoch."""
        return dict(
            parts=[p.data_ptr() for p in self._region(MOE, "part", torch.float32)],
            routed16=[
                p.data_ptr() for p in self._region(MOE, "routed16", torch.bfloat16)
            ],
            arrive=[p.data_ptr() for p in self._region(MOE, "arrive", torch.int32)],
            start=[p.data_ptr() for p in self._region(MOE, "start", torch.int32)],
            sums=self._region(MOE, "sums", torch.float32)[self.rank].data_ptr(),
            epoch=self.epoch,
        )

    def attention(
        self,
        rows: int,
        residual: torch.Tensor,
        *,
        slot: int,
        branch_norm_weight: torch.Tensor,
        branch_coefficient: torch.Tensor,
        residual_coefficient: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        plan: Plan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`ergo_norm_residual_norm(all_reduce(attention_partial(rows)),
        residual, ...)`."""
        return self._launch(
            ATTENTION,
            rows,
            residual,
            slot=slot,
            shared_norm_weight=branch_norm_weight,
            branch_norm_weight=branch_norm_weight,
            branch_coefficient=branch_coefficient,
            residual_coefficient=residual_coefficient,
            next_norm_weight=next_norm_weight,
            eps=eps,
            plan=plan,
            one_stage=rows * HIDDEN_SIZE * 2 < _ONE_STAGE_BYTES,
        )

    def moe(
        self,
        rows: int,
        residual: torch.Tensor,
        *,
        slot: int,
        shared_norm_weight: torch.Tensor,
        branch_norm_weight: torch.Tensor,
        branch_coefficient: torch.Tensor,
        residual_coefficient: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        plan: Plan,
        capture: Optional[torch.Tensor] = None,
        summed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`ergo_moe_out_norm_residual_norm` of the all-reduced
        `moe_partial(rows)` (shared rows, then routed rows) with a bf16 next
        input. A sharded plan also writes the new residual of every row, in
        bf16, into `capture` [rows, 8192] when given. `summed`: the owned rows'
        sums are already in the boundary's sums (the fused MoE launch's,
        `fused_moe_buffers`): the launch runs the norms and the gather only."""
        return self._launch(
            MOE,
            rows,
            residual,
            slot=slot,
            shared_norm_weight=shared_norm_weight,
            branch_norm_weight=branch_norm_weight,
            branch_coefficient=branch_coefficient,
            residual_coefficient=residual_coefficient,
            next_norm_weight=next_norm_weight,
            eps=eps,
            plan=plan,
            one_stage=2 * rows * HIDDEN_SIZE * 4 < _ONE_STAGE_BYTES,
            capture=capture,
            summed=summed,
        )

    def _launch(
        self,
        kind: int,
        rows: int,
        residual: torch.Tensor,
        *,
        slot: int,
        shared_norm_weight: torch.Tensor,
        branch_norm_weight: torch.Tensor,
        branch_coefficient: torch.Tensor,
        residual_coefficient: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        plan: Plan,
        one_stage: bool,
        capture: Optional[torch.Tensor] = None,
        summed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if summed and not (kind == MOE and plan.sharded):
            raise ValueError(
                "summed rows are the fused MoE launch's, a sharded MoE plan"
            )
        if not 1 <= rows <= self.max_rows or not 0 <= slot < TAG_SLOTS - 1:
            raise ValueError(f"{rows} rows at slot {slot}: outside 1..{self.max_rows}")
        if plan.two_shot:
            for chunks in (plan.chunks, plan.copy_chunks):
                if not 1 <= chunks <= MAX_CHUNKS or HIDDEN_SIZE % chunks:
                    raise ValueError(f"{chunks} chunks a row")
        elif kind == MOE or plan.chunks != 1 or plan.sharded:
            raise ValueError("one-shot is the attention boundary's, one chunk a row")
        if capture is not None and not plan.sharded:
            raise ValueError("a capture of the residual needs a sharded plan")
        h = HIDDEN_SIZE
        if plan.sharded and residual.shape[0] != -(-rows // WORLD_SIZE):
            raise ValueError(
                f"a sharded launch of {rows} rows takes the owner's "
                f"{-(-rows // WORLD_SIZE)} residual rows, got {residual.shape[0]}"
            )
        dtype = torch.float32 if kind == MOE else torch.bfloat16
        residual_output = torch.empty_like(residual)
        next_input = torch.empty(
            (rows, h), dtype=torch.bfloat16, device=residual.device
        )
        rows_per_rank = -(-rows // WORLD_SIZE) if plan.two_shot else rows
        sum_chunks = 1 if summed else plan.chunks
        grid = rows_per_rank * sum_chunks + (
            rows * plan.copy_chunks if plan.two_shot else 0
        )
        _boundary_kernel[(grid,)](
            *self._region(kind, "part", dtype),
            self._region(kind, "sums", dtype)[self.rank],
            # sharded: the bf16 residual capture; else the fp32 residual
            *self._region(
                kind,
                "published_residual",
                torch.bfloat16 if plan.sharded else torch.float32,
            ),
            *self._region(kind, "published_next", torch.bfloat16),
            *self._region(kind, "flags", torch.int32),
            *self._region(kind, "row_flags", torch.int32),
            self._region(kind, "counters", torch.int32)[self.rank],
            residual.contiguous(),
            residual_output,
            next_input,
            next_input if capture is None else capture,
            shared_norm_weight,
            branch_norm_weight,
            branch_coefficient,
            residual_coefficient,
            next_norm_weight,
            self.epoch,
            slot,
            rows,
            eps=eps,
            hidden_dim=h,
            RANK=self.rank,
            MOE=kind == MOE,
            ONE_STAGE=one_stage,
            TWO_SHOT=plan.two_shot,
            CHUNKS=sum_chunks,
            GATHER_CHUNKS=plan.copy_chunks,
            SHARDED=plan.sharded,
            CAPTURE=capture is not None,
            SUMMED=summed,
            MAX_GROUPS=self.max_groups,
            EPOCH_PERIOD=EPOCH_PERIOD,
            TAG_SLOTS=TAG_SLOTS,
            **row_launch(h, dtype, torch.bfloat16),
        )
        return residual_output, next_input
