# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/fused/moe_mxfp4_mids_all_gather/gfx950.py at 6f4f919e0 (MIT); see kernels/README.md.
"""All-gather of the MXFP4 MoE intermediate between the two expert GEMMs, on gfx950.

With tensor-parallel experts each rank's first GEMM produces its ``I / W`` slice of every routed slot's intermediate,
quantized to FP4 with one E8M0 scale per 32 values; the second GEMM needs the whole ``I``. Each rank pushes its two
inputs into every rank's uncached peer-mapped receive buffer, already in the layout of the gathered result: slot row
``i`` of rank ``r`` lands at ``[i, r * B, (r + 1) * B)``, and the scales of 32-row block ``b`` of rank ``r`` land
after those of ranks ``0 .. r - 1`` in block ``b``. Scale blocks past the sort's valid rows are not moved.

A grid of 16 to 64 single-wave programs, in proportion to the bytes, splits both inputs into 1 KB chunks the same way on
every rank. After its stores a program publishes the call count into its slot of every rank's done flags and waits until
the same program of every rank has published, so when the launch ends every chunk has arrived. A flag slot is (source
rank, program) at a fixed stride of 64 programs, and each program also publishes the done slots of the programs absent
from a call with fewer programs, so every done slot holds the count of the rank's last call whatever the program counts
of consecutive calls; the done waits compare counts modulo 2^32 (``seen - count >= 0``), so they hold across the int32
wrap. The results are views of the receive buffer: uncached memory costs a following MXFP4 stage-2 GEMM nothing
measurable, and the views save a copy. Consecutive calls use alternate halves of the buffer. A rank that has finished a
call knows that every rank has started it, and so has finished reading the half that the call before used: it can push
its next call while a slower rank still reads the current results. When a call uses the same half as the previous one (a
CUDA graph replays the halves of its capture, and a capture can hold an odd number of calls), the programs first barrier
on a second set of flags. A started flag is written only by its own program in such calls, so it can be any number of
calls old; the started wait takes only the exact count (a rank cannot be a call ahead there: it waits for this program's
done flag of every rank first). The waits are bounded (``timeout_s``, ``trap``): see the workspace's error word in
``all_reduce``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication import tlx_all_reduce as comm

MAX_PROGRAMS: tl.constexpr = tl.constexpr(comm.GATHER_PROGRAMS)
BLOCK = 256  # 32-bit words per chunk


@triton.jit
def _push(SRC, n, uw, recv, rank, W: tl.constexpr, BLOCK: tl.constexpr):
    """Store chunks ``pid, pid + P, ...`` of ``SRC`` (``n`` words, rows of ``uw`` words) into every rank's ``recv``."""
    ranks = tl.arange(0, W)
    for start in range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < n
        v = tl.load(SRC + i, mask=mask)
        dst = tl.max_contiguous(tl.multiple_of((i // uw * W + rank) * uw + i % uw, 4), 4)
        tl.store(recv[:, None] + dst[None, :], tl.broadcast_to(v[None, :], (W, BLOCK)),
                 mask=mask[None, :] & (ranks[:, None] >= 0))


@triton.jit
def _publish(flags, slot0, count, W: tl.constexpr, RELEASE: tl.constexpr, ABSENT: tl.constexpr):
    """``count`` into this program's flag slot ``slot0`` of every rank (with RELEASE after the data stores), then with
    ABSENT into the slots of the programs past the grid that this program stands for."""
    P = tl.num_programs(0)
    pid = tl.program_id(0)
    if RELEASE:
        tl.atomic_store(flags + slot0, tl.full((W, ), count, tl.int32), sem="release", scope="sys")
    else:
        tl.atomic_store(flags + slot0, tl.full((W, ), count, tl.int32), sem="relaxed", scope="sys")
    for slot in range(pid + P, MAX_PROGRAMS if ABSENT else 0, P):
        tl.atomic_store(flags + slot0 - pid + slot, tl.full((W, ), count, tl.int32), sem="relaxed", scope="sys")


@triton.jit
def _reached(seen, count, EQUAL: tl.constexpr):
    if EQUAL:
        ok = seen == count
    else:
        ok = (seen - count) >= 0
    return ok.to(tl.int32)


@triton.jit
def _wait(flags, count, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, EQUAL: tl.constexpr):
    """Spin until every rank's flag in ``flags`` (one per rank) has reached ``count`` (modulo 2^32; with EQUAL, equals
    it); returns 1 if the wait gave up (bounded as ``moe_finalize_sharded``'s) or ``failed`` was already set."""
    seen = tl.load(flags, volatile=True)
    n = 0
    late = failed
    t0 = tl.to_tensor(0).to(tl.int64)
    while (tl.min(_reached(seen, count, EQUAL)) == 0) & (n < MAX_SPINS) & (late == 0):
        seen = tl.load(flags, volatile=True)
        n += 1
        late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, 1)
    return ((n >= MAX_SPINS) | (late != 0)).to(tl.int32)


@triton.jit(do_not_specialize=["rank", "parity", "half"])
def _gather_kernel(MIDS, SCALES, NUM_VALID, RECV_PTRS, FLAG_PTRS, STATE, ERR, ERR_PTRS, rank, parity, n_mids, mid_words,
                   scale_blocks, block_words, half, W: tl.constexpr, BLOCK: tl.constexpr, MAX_SPINS: tl.constexpr,
                   TIMEOUT: tl.constexpr, TRAP: tl.constexpr):
    failed = comm.entry_failed(ERR, 1)
    pid = tl.program_id(0)
    count = tl.load(STATE + pid * 3) + 1
    last = tl.load(STATE + pid * 3 + 1 + parity)
    ranks = tl.arange(0, W)
    flags = tl.load(FLAG_PTRS + ranks).to(tl.pointer_type(tl.int32))
    own_flags = tl.load(FLAG_PTRS + rank).to(tl.pointer_type(tl.int32)) + ranks * MAX_PROGRAMS + pid
    if last == count - 1:
        # The previous call used this half too, so a rank may still read it: barrier on the started flags (the second
        # region). Every rank takes this branch in the same calls.
        _publish(flags, (W + rank) * MAX_PROGRAMS + pid, count, W, False, False)
        bad = _wait(own_flags + W * MAX_PROGRAMS, count, failed, ERR, MAX_SPINS, TIMEOUT, True)
        if bad != 0:
            comm.fail(ERR_PTRS, W, TRAP)
        failed = failed | bad
    blocks = tl.minimum((tl.load(NUM_VALID) + 31) // 32, scale_blocks)
    recv = tl.multiple_of(tl.load(RECV_PTRS + ranks).to(tl.pointer_type(tl.int32)) + half, [16])
    _push(MIDS, n_mids, mid_words, recv, rank, W, BLOCK)
    _push(SCALES, blocks * block_words, block_words, recv + W * n_mids, rank, W, BLOCK)
    # Done flags (first region); the release orders the data stores before them.
    tl.debug_barrier()
    _publish(flags, rank * MAX_PROGRAMS + pid, count, W, True, True)
    if _wait(own_flags, count, failed, ERR, MAX_SPINS, TIMEOUT, False) != 0:
        comm.fail(ERR_PTRS, W, TRAP)
    # Every state slot holds the same values; this program updates its own and the slots of absent programs.
    for slot in range(pid, MAX_PROGRAMS, tl.num_programs(0)):
        tl.store(STATE + slot * 3, count)
        tl.store(STATE + slot * 3 + 1 + parity, count)


def moe_mxfp4_mids_all_gather(mids, mid_scales, num_valid_ids, workspace, timeout_s=comm.TIMEOUT_S, trap=True):
    W = workspace.world
    T, K, B = mids.shape
    rows, S = mid_scales.shape
    parity = workspace.gather_calls % 2
    workspace.gather_calls += 1
    # Programs in proportion to the work (the scale blocks bounded by one per slot): fewer programs publish and poll
    # fewer flags, more move more data at once.
    chunks = triton.cdiv(T * K * B // 4, BLOCK) + triton.cdiv(min(rows // 32, T * K) * 8 * S, BLOCK)
    programs = min(max(triton.next_power_of_2(chunks // 2), 16), comm.GATHER_PROGRAMS)
    if T * K:
        args = (mids.view(torch.uint8).view(torch.int32), mid_scales.view(torch.uint8).view(torch.int32), num_valid_ids,
                workspace.gather_ptrs, workspace.gather_flag_ptrs, workspace.gather_state, workspace.err,
                workspace.err_ptrs, workspace.rank, parity, T * K * B // 4, B // 4, rows // 32, 8 * S,
                parity * workspace.gather_bytes * W // 4)
        meta = dict(W=W, BLOCK=BLOCK, MAX_SPINS=comm.max_spins(timeout_s), TIMEOUT=comm.timeout_ticks(timeout_s),
                    TRAP=bool(trap), num_warps=1, num_stages=1)
        comm.barrier_first_launch(_gather_kernel, args, (programs, ), meta, workspace.group)
        _gather_kernel[(programs, )](*args, **meta)
    half = workspace.gather_recv[parity * W * workspace.gather_bytes:]
    out = half[:T * K * W * B].view(mids.dtype).view(T, K, W * B)
    out_scales = half[T * K * W * B:T * K * W * B + rows * W * S].view(mid_scales.dtype).view(rows, W * S)
    return out, out_scales
