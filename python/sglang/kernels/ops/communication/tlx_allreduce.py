# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/allreduce/gfx950.py at cd4203881 (MIT); see kernels/README.md.
"""Single-node BF16 all-reduce over peer-mapped (IPC) memory, on gfx950.

All-reduce kernels for SGLang-style tensor-parallel all-reduce on MI350X, measured against aiter's custom all-reduce:

- ``one_stage`` replaces ``aiter::cross_device_reduce_1stage`` for small messages. Every rank copies its input into an
  uncached staging buffer, passes one barrier, and reads the whole message from every peer's staging buffer.
- ``two_stage`` replaces ``aiter::cross_device_reduce_2stage`` for larger messages: a reduce-scatter, where rank ``r``
  sums its ``1/world_size`` slice from every peer into a scratch buffer, then an all-gather, where every rank copies
  each peer's reduced slice. Each rank moves about twice the message instead of ``world_size`` times it.

Both use per-program barriers. A barrier writes a flag into every peer's signal block and waits until every peer's
flag has arrived in its own. Program ``i`` of every rank always covers the same elements, which is what lets a barrier
between programs ``i`` stand in for a barrier between kernels.

Note: the flag counter advances by 1 per call here (aiter's ``start_sync``/``end_sync`` each advance ``_flag`` by 1,
i.e. 2 per call), so this signal block cannot be shared with aiter's kernels: sharing it would deadlock or pass
through a barrier early. Like aiter's, the uint32 counter wraps after 2**32 calls, past which the barriers would pass
spuriously; a process never makes that many calls between restarts, so this is documented, not handled.

Peer buffers are passed as tuples of pointers, one per rank, so every load is a 16-byte vector access. The sum is
taken in fp32 in rank order, so every rank produces bitwise identical output.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.communication.tlx_allreduce_ipc import DevicePtr, HIP_DEVICE_MALLOC_DEFAULT, HIP_DEVICE_MALLOC_UNCACHED, IpcBuffer

MAX_RANKS = 8
_MAX_RANKS = tl.constexpr(MAX_RANKS)
# Signal block layout, in uint32 words. Every flag has its own 128-byte line (a stride of _PAD words): packing a
# program's flags into one line, as aiter does, serializes the remote writes to it.
#   one_stage: start[ONE_STAGE_PROGRAMS][MAX_RANKS]
#   two_stage: start[TWO_STAGE_PROGRAMS][MAX_RANKS], mid[TWO_STAGE_PROGRAMS][MAX_RANKS]
ONE_STAGE_PROGRAMS = 80
TWO_STAGE_PROGRAMS = 512
_PAD = tl.constexpr(32)
_ONE_START_OFF = tl.constexpr(0)
_TWO_START_OFF = tl.constexpr(32768)
_TWO_MID_OFF = tl.constexpr(32768 + TWO_STAGE_PROGRAMS * MAX_RANKS * 32)
# The signal block is followed by the two-stage scratch buffer in the same allocation, as in aiter.
SIGNAL_BYTES = 2 * 1024 * 1024
# The measured one-stage / two-stage crossover at world size 8 (aiter's is 80 KiB).
ONE_STAGE_MAX_BYTES = 64 * 1024
PACK = 8  # bf16 elements per 16-byte access
_PACK = tl.constexpr(PACK)
# two_stage elements per program step: one wave, 4 bytes per lane.
TWO_STAGE_BLOCK = 128


@triton.jit
def _select(ptrs, idx, NGPUS: tl.constexpr):
    ptr = ptrs[0]
    for p in tl.static_range(1, NGPUS):
        ptr = tl.where(idx == p, ptrs[p], ptr)
    return ptr


@triton.jit
def _signal(sigs, ARRAY_OFF: tl.constexpr, pid, rank, flag, NGPUS: tl.constexpr, STRIDE: tl.constexpr = 1,
            SCM: tl.constexpr = ""):
    # One lane per peer, so the NGPUS remote writes are in flight together.
    lanes = tl.arange(0, NGPUS)
    dst = _select(sigs, lanes, NGPUS) + ARRAY_OFF + (pid * _MAX_RANKS + rank) * STRIDE
    tl.store(dst, tl.full([NGPUS], 0, tl.uint32) + flag, cache_modifier=SCM)


@triton.jit
def _wait(self_sig, ARRAY_OFF: tl.constexpr, pid, flag, NGPUS: tl.constexpr, STRIDE: tl.constexpr = 1):
    # volatile: without it the load is hoisted out of the loop, and the loop out of the kernel.
    mine = self_sig + ARRAY_OFF + (pid * _MAX_RANKS + tl.arange(0, NGPUS)) * STRIDE
    while tl.min(tl.load(mine, cache_modifier=".cv", volatile=True), axis=0) < flag:
        pass


@triton.jit
def _wait_and_clear(self_sig, ARRAY_OFF: tl.constexpr, pid, NGPUS: tl.constexpr, STRIDE: tl.constexpr):
    """Waits for every peer's flag to be set, then clears them for the next call."""
    mine = self_sig + ARRAY_OFF + (pid * _MAX_RANKS + tl.arange(0, NGPUS)) * STRIDE
    while tl.min(tl.load(mine, cache_modifier=".cv", volatile=True), axis=0) == 0:
        pass
    tl.store(mine, tl.zeros([NGPUS], tl.uint32))


@triton.jit
def _one_stage_kernel(inp, stages, sigs, self_sig, ctr, out, rank, N, STAGE: tl.constexpr, NGPUS: tl.constexpr,
                      BLOCK: tl.constexpr):
    """One barrier. Program b copies its tiles of the input into this rank's staging bank ``flag & 1``, publishes
    ``flag``, waits for program b of every peer, and reads the same tiles from every peer's bank. A bank is rewritten
    two calls later, after every peer has passed the next call's barrier and so has finished reading it, which is what
    makes an end barrier unnecessary."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    flag = tl.load(ctr + pid) + 1
    bank = (flag & 1).to(tl.int32) * STAGE
    cols = tl.arange(0, BLOCK)
    mine = _select(stages, rank, NGPUS) + bank
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + cols
        mask = offs < N
        tl.store(mine + offs, tl.load(inp + offs, mask=mask), mask=mask)
    # The staging buffer is uncached, so once the stores complete they are visible to peers: no release fence (an
    # L2 writeback) is needed, only the wait for completion before the flag.
    tl.debug_barrier()
    _signal(sigs, _ONE_START_OFF, pid, rank, flag, NGPUS, _PAD)
    _wait(self_sig, _ONE_START_OFF, pid, flag, NGPUS, _PAD)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + cols
        mask = offs < N
        acc = tl.load(stages[0] + bank + offs, mask=mask, other=0.0).to(tl.float32)
        for p in tl.static_range(1, NGPUS):
            acc += tl.load(stages[p] + bank + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out + offs, acc.to(tl.bfloat16), mask=mask)
    tl.store(ctr + pid, flag)


@triton.jit
def _two_stage_kernel(inps, sigs, scratches, self_sig, out, rank, N, NGPUS: tl.constexpr, BLOCK: tl.constexpr):
    """A flag is set to 1 by its writer and cleared by its reader once seen. The next call's write cannot overtake the
    clear: a peer sets this rank's next start flag only after it has seen this rank's mid flag, and its next mid flag
    only after it has seen this rank's next start flag, and this rank's clear of each flag completes before it sends
    the following one. So there is no per-call counter to load, a memory round trip that would otherwise start every
    program."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Rank r reduces elements [r * part, r * part + part); the last rank also takes the remainder.
    part = (N // _PACK // NGPUS) * _PACK
    largest = N - (NGPUS - 1) * part
    lo = rank * part
    mine = tl.where(rank == NGPUS - 1, largest, part)
    my_scratch = _select(scratches, rank, NGPUS)
    # Write-through flags: a default store can sit in this GPU's L2 for microseconds before the peer sees it.
    _signal(sigs, _TWO_START_OFF, pid, rank, 1, NGPUS, _PAD, ".wt")
    _wait_and_clear(self_sig, _TWO_START_OFF, pid, NGPUS, _PAD)

    # Reduce-scatter into this rank's scratch. Scratch element j belongs to program (j // BLOCK) % nprog in both
    # stages, so the all-gather below only depends on the matching program of every peer.
    cols = tl.arange(0, BLOCK)
    for start in range(pid * BLOCK, mine, nprog * BLOCK):
        offs = start + cols
        mask = offs < mine
        acc = tl.load(inps[0] + lo + offs, mask=mask, other=0.0).to(tl.float32)
        for p in tl.static_range(1, NGPUS):
            acc += tl.load(inps[p] + lo + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(my_scratch + offs, acc.to(tl.bfloat16), mask=mask)

    # The scratch buffer is uncached, so once the stores complete they are visible to peers: no system-scope release
    # (an L2 writeback, 0.75-3.5 us here) is needed, only the wait for completion before the flag.
    tl.debug_barrier()
    _signal(sigs, _TWO_MID_OFF, pid, rank, 1, NGPUS, _PAD, ".wt")
    _wait_and_clear(self_sig, _TWO_MID_OFF, pid, NGPUS, _PAD)

    for start in range(pid * BLOCK, largest, nprog * BLOCK):
        offs = start + cols
        # Issue every peer's load before any store, so the reads overlap.
        ys = ()
        for p in tl.static_range(NGPUS):
            ys = ys + (tl.load(scratches[p] + offs, mask=offs < (largest if p == NGPUS - 1 else part)), )
        for p in tl.static_range(NGPUS):
            tl.store(out + p * part + offs, ys[p], mask=offs < (largest if p == NGPUS - 1 else part))

    # No end barrier: a peer's next start barrier orders its next scratch write after this read.


class CustomAllReduce:
    """Peer-mapped buffers and launchers for one tensor-parallel group.

    ``input_buffer(numel)`` returns this rank's registered input; an all-reduce reads every rank's registered input,
    so callers write the value to reduce there (or pass any tensor to ``all_reduce`` to have it copied in). Collective
    over ``group``.
    """

    def __init__(self, group, *, max_bytes: int = 8 * 1024 * 1024, one_stage_max_bytes: int = ONE_STAGE_MAX_BYTES):
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size not in (2, 4, 8):
            raise ValueError(f"all-reduce supports 2, 4 or 8 ranks; got {self.world_size}")
        self.max_bytes = max_bytes
        self.one_stage_max_bytes = one_stage_max_bytes
        self.group = group
        kw = dict(rank=self.rank, world_size=self.world_size, group=group)
        self._signal = IpcBuffer(SIGNAL_BYTES + max_bytes, flags=HIP_DEVICE_MALLOC_UNCACHED, **kw)
        self._input = IpcBuffer(max_bytes, flags=HIP_DEVICE_MALLOC_DEFAULT, **kw)
        self._inps = tuple(DevicePtr(p, torch.bfloat16) for p in self._input.ptrs)
        self._sigs = tuple(DevicePtr(p, torch.uint32) for p in self._signal.ptrs)
        self._scratches = tuple(DevicePtr(p + SIGNAL_BYTES, torch.bfloat16) for p in self._signal.ptrs)
        # Two banks of max_bytes each.
        self._stage = IpcBuffer(2 * max_bytes, flags=HIP_DEVICE_MALLOC_UNCACHED, **kw)
        self._stages = tuple(DevicePtr(p, torch.bfloat16) for p in self._stage.ptrs)
        # Per-program flag counters live in ordinary device memory, allocated up front: every program starts with
        # this load, and from the uncached signal block it is a round trip to HBM.
        self._one_ctr = torch.zeros(ONE_STAGE_PROGRAMS, dtype=torch.int32, device="cuda").view(torch.uint32)
        self._self_sig = self._sigs[self.rank]

    def close(self):
        """Free the IPC mappings and allocations.

        Collective like the rest of the class, and deliberately barrier-free: callers must ensure every rank's kernels
        have completed (device synchronize plus a barrier over ``group``) before closing, otherwise a peer still
        reading this rank's input or waiting on its signal block can fault on unmapped memory or spin in ``_wait``.
        """
        self._signal.close()
        self._input.close()
        self._stage.close()

    def input_buffer(self, numel: int) -> torch.Tensor:
        return self._input.local_tensor(numel, torch.bfloat16)

    def all_reduce(self, x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        n = x.numel()
        if x.dtype != torch.bfloat16 or n % PACK != 0 or n * 2 > self.max_bytes:
            raise ValueError("all_reduce expects bf16, numel % 8 == 0 and fits max_bytes")
        if x.data_ptr() != self._input.ptrs[self.rank] or not x.is_contiguous():
            self.input_buffer(n).copy_(x.reshape(-1))
        if out is None:
            out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        if out.dtype != torch.bfloat16 or out.numel() != n:
            raise ValueError("all_reduce needs out with the same bf16 numel as x")
        if not out.is_contiguous():
            raise ValueError("all_reduce needs a contiguous out; the kernel writes it as a flat buffer")
        if n * 2 < self.one_stage_max_bytes or self.world_size == 2:
            self.one_stage(n, out.view(-1))
        else:
            self.two_stage(n, out.view(-1))
        return out

    def one_stage(self, n: int, out: torch.Tensor, *, max_blocks: int = ONE_STAGE_PROGRAMS,
                  inp: torch.Tensor | None = None):
        """All-reduce the first ``n`` elements of every rank's input buffer into ``out``.

        ``inp``, if given, is read instead of this rank's input buffer, with no copy: the kernel stages its own rank's
        input and peers only read the staging banks, so ``inp`` may be any contiguous bf16 tensor, even ``out``."""
        if n % PACK != 0 or n * 2 > self.max_bytes:
            raise ValueError("one_stage expects numel % 8 == 0 and fits max_bytes")
        if out.dtype != torch.bfloat16 or out.numel() < n or not out.is_contiguous():
            raise ValueError("one_stage needs a contiguous bf16 out holding at least n elements")
        if inp is not None:
            if inp.dtype != torch.bfloat16 or inp.numel() < n or not inp.is_contiguous():
                raise ValueError("one_stage needs a contiguous bf16 inp holding at least n elements")
        else:
            out_ptr, in_ptr = out.data_ptr(), self._input.ptrs[self.rank]
            if out_ptr < in_ptr + n * 2 and in_ptr < out_ptr + n * 2:
                raise ValueError("one_stage cannot write into this rank's input buffer: "
                                 "peers may still be reading it")
            inp = self._input.local_tensor(n, torch.bfloat16)
        if not 1 <= max_blocks <= ONE_STAGE_PROGRAMS:
            raise ValueError(f"one_stage supports 1 to {ONE_STAGE_PROGRAMS} programs; got {max_blocks}")
        # Every launched program advances its own counter, and every rank launches the same grid on a given
        # call, so same-pid barriers and bank alternation stay in step. Two waves per program.
        grid = (min(max_blocks, triton.cdiv(n, 2 * 64 * PACK)), )
        _one_stage_kernel[grid](inp, self._stages, self._sigs, self._self_sig,
                                self._one_ctr, out, self.rank, n, STAGE=self.max_bytes // 2, NGPUS=self.world_size,
                                BLOCK=2 * 64 * PACK, num_warps=2)

    def two_stage(self, n: int, out: torch.Tensor, *, max_programs: int = TWO_STAGE_PROGRAMS,
                  block: int = TWO_STAGE_BLOCK):
        """Same as ``one_stage``, as a reduce-scatter and an all-gather."""
        if n % PACK != 0 or n * 2 > self.max_bytes:
            raise ValueError("two_stage expects numel % 8 == 0 and fits max_bytes")
        if out.dtype != torch.bfloat16 or out.numel() < n or not out.is_contiguous():
            raise ValueError("two_stage needs a contiguous bf16 out holding at least n elements")
        out_ptr, in_ptr = out.data_ptr(), self._input.ptrs[self.rank]
        if out_ptr < in_ptr + n * 2 and in_ptr < out_ptr + n * 2:
            raise ValueError("two_stage cannot write into this rank's input buffer: "
                             "peers may still be reading it")
        if not 1 <= max_programs <= TWO_STAGE_PROGRAMS:
            raise ValueError(f"two_stage supports 1 to {TWO_STAGE_PROGRAMS} programs; got {max_programs}")
        if block <= 0 or block % PACK != 0:
            raise ValueError(f"two_stage needs block a positive multiple of {PACK}; got {block}")
        part = (n // PACK // self.world_size) * PACK
        largest = n - (self.world_size - 1) * part
        # Many small programs: a wave's remote accesses are issued and retired slowly, so latency falls with
        # the number of waves sharing the slice rather than with wider accesses.
        grid = (min(max_programs, triton.cdiv(largest, block)), )
        _two_stage_kernel[grid](self._inps, self._sigs, self._scratches, self._self_sig, out, self.rank, n,
                                NGPUS=self.world_size, BLOCK=block, num_warps=1)
