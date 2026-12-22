# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/all_reduce/gfx950.py at 6f4f919e0 (MIT); see kernels/README.md.
"""Intra-node BF16 all-reduce over xGMI peer pointers on gfx950.

Every rank reads the peers' buffers directly. Each lane owns 8 contiguous elements of a chunk and loads that 16-byte
slice from all ``W`` peers at once (a pinned TLX layout keeps the ``W`` copies in one lane's registers), then adds them
in FP32 in rank order and rounds to BF16. Every path uses this one sum, so all ranks, both algorithms and the fused
ops in ``collectives/fused`` produce the same bits for an element, independent of the token count.

- One-shot: every rank reduces the whole tensor. Two barriers, one read round, ``W`` times the remote traffic.
- Two-shot: rank ``r`` reduces partition ``r`` into its scratch buffer; after a barrier every rank copies the ``W``
  partitions from the owners. Two barriers: the next call's first barrier already orders the scratch reuse.

Remote reads are latency bound: a CU keeps a limited number of misses in flight, so the all-reduce kernels run one
wave per program and spread up to 128 programs over the CUs. Fewer, wider programs (4 waves on 2048 elements) take
1.5-1.7x as long from 9 to 150 tokens; more programs mostly contend for the links. One-shot programs reduce
512-element chunks (16-byte lane slices). A two-shot partition is small, so its kernel shrinks the chunk to 256 or 128
elements while that keeps one round of programs: from 11 to 32 tokens of 4096 this takes 12-20% off.

A barrier is per program: program ``p`` of each rank publishes a per-program counter into its slot of every peer's
signal buffer and spins on its own slots with plain volatile loads, which disturb the concurrent data traffic less
than atomic polling. The signal and scratch buffers are uncached device memory, like the HIP custom all-reduce's:
with cached memory a peer's flag can stay invisible for milliseconds.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.communication.tlx_hip_ipc import HipIpcWorkspace, _check, _hip

PROGRAMS = 128
MAX_PROGRAMS = 256
CHUNK = 512
ONE_SHOT_MAX_BYTES = 88 * 1024
_BARRIERS_PER_CALL = tl.constexpr(2)
# Row-local sync of the cooperative fused boundary in ``collectives/fused``, in uncached local memory: per row and
# phase, one 64-bit word per program (a call tag and an FP32 partial sum).
ROW_SYNC_ROWS = 32
ROW_SYNC_PARTS = 8
ROW_SYNC_BYTES = ROW_SYNC_ROWS * 2 * ROW_SYNC_PARTS * 8
# Cross-rank per-slot words of ``moe_finalize_sharded``, in uncached peer-mapped memory: one 64-bit word (a call tag and
# an FP32 partial sum) per call parity, source rank, token and slot. A rank runs at most one call of a token ahead of
# another, so two parities keep a fast rank's next words from overwriting words that a slow rank still waits for.
WORD_TOKENS = 64
WORD_TOPK = 16
# Most programs of ``moe_mxfp4_mids_all_gather``. Its flags, in uncached peer-mapped memory, hold a done and a started
# region of one slot per source rank and program; its receive buffer holds two halves of ``world * gather_bytes``.
GATHER_PROGRAMS = 64
# Bounded waits of the ops that poll words written by other ranks (``moe_finalize_sharded`` and the ops built on it,
# and the fused kernels of ``all_reduce_norm_residual_norm``; the plain ``all_reduce`` waits without a bound):
# a wait gives up after ``timeout_s`` seconds of the real-time counter (or ``NO_TIMEOUT_SPINS`` polls without one),
# sets the error word of every rank (``Workspace.err``) and, with ``trap``, traps. A call that starts with the error
# word set skips its waits (and with ``trap`` traps there), so after a timeout every later call fails fast until
# ``Workspace.reset()``.
TIMEOUT_S = 30.0
NO_TIMEOUT_SPINS = 1 << 22
TICKS_PER_SECOND = 100_000_000  # s_memrealtime


def pick_all_reduce(numel: int, world: int) -> str:
    # Two-shot partitions are whole lane slices, so a length that is not a multiple of ``world * 8`` takes one-shot at
    # any size, with ``world`` times the remote traffic. Hidden sizes of 4096, 8192 and 16384 never do.
    if numel * 2 < ONE_SHOT_MAX_BYTES or numel % (world * 8):
        return "one_shot"
    return "two_shot"


def two_shot_config(numel: int, world: int) -> tuple[int, int]:
    """(chunk, programs) of the two-shot kernel: the smallest chunk that keeps one round of at most ``PROGRAMS``
    programs, else one round of up to 200 512-element chunks; larger partitions loop over 128-element chunks on
    ``MAX_PROGRAMS`` programs, and the largest over 512-element chunks on ``PROGRAMS``."""
    part = numel // world
    for chunk in (128, 256, 512):
        if part <= PROGRAMS * chunk:
            return chunk, triton.cdiv(part, chunk)
    if part <= 200 * CHUNK:
        return CHUNK, triton.cdiv(part, CHUNK)
    if part <= 2048 * 128:
        return 128, MAX_PROGRAMS
    return CHUNK, PROGRAMS


@triton.jit
def _signals(sig_ptrs, rank, W: tl.constexpr):
    peer_sig = tl.load(sig_ptrs + tl.arange(0, W)).to(tl.pointer_type(tl.int32))
    own = tl.load(sig_ptrs + rank).to(tl.pointer_type(tl.int32))
    return peer_sig, own


@triton.jit
def _barrier(peer_sig, own, rank, slot, value, W: tl.constexpr, RELEASE: tl.constexpr):
    base = (tl.program_id(0) * _BARRIERS_PER_CALL + slot) * W
    tl.debug_barrier()
    values = tl.full((W, ), value, tl.int32)
    if RELEASE:
        tl.atomic_store(peer_sig + base + rank, values, sem="release", scope="sys")
    else:
        tl.atomic_store(peer_sig + base + rank, values, sem="relaxed", scope="sys")
    flags = own + base + tl.arange(0, W)
    seen = tl.load(flags, volatile=True)
    while tl.min(tl.where(seen == value, 1, 0)) == 0:
        seen = tl.load(flags, volatile=True)
    if RELEASE:
        tl.atomic_load(flags, sem="acquire", scope="gpu")
    tl.debug_barrier()


@triton.jit
def _bounded_barrier(peer_sig, own, rank, slot, value, failed, ERR, W: tl.constexpr, MAX_SPINS: tl.constexpr,
                     TIMEOUT: tl.constexpr, NW: tl.constexpr):
    """``_barrier`` (relaxed) with a bounded wait, as ``moe_finalize_sharded``'s: returns 1 once the wait gave up or
    ``failed`` was already set (the wait is then skipped)."""
    base = (tl.program_id(0) * _BARRIERS_PER_CALL + slot) * W
    tl.debug_barrier()
    tl.atomic_store(peer_sig + base + rank, tl.full((W, ), value, tl.int32), sem="relaxed", scope="sys")
    flags = own + base + tl.arange(0, W)
    seen = tl.load(flags, volatile=True)
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = program_max(tl.max((seen != value).to(tl.int32) | late), NW)
        if st == 1:
            seen = tl.load(flags, volatile=True)
            n += 1
            late, t0 = poll_late(t0, n, ERR, TIMEOUT, NW)
    tl.debug_barrier()
    return (st != 0).to(tl.int32)


@triton.jit
def _peer_bases(ptrs, W: tl.constexpr):
    base = tl.load(ptrs + tl.arange(0, W)).to(tl.pointer_type(tl.bfloat16))
    return tl.multiple_of(base, [16])[:, None]


@triton.constexpr_function
def _lane_layout(W, BLOCK, NW, VEC):
    return tlx.layout(shape=((64, NW), (VEC, W, BLOCK // (64 * VEC * NW))),
                      stride=((VEC, 64 * VEC), (1, BLOCK, 64 * VEC * NW)))


@triton.jit
def _reduce(peers, offs, mask, W: tl.constexpr, BLOCK: tl.constexpr, NW: tl.constexpr, VEC: tl.constexpr):
    layout: tl.constexpr = _lane_layout(W, BLOCK, NW, VEC)
    ptrs = tl.max_contiguous(tl.multiple_of(tlx.require_layout(peers + offs[None, :], layout), [1, 2 * VEC]), [1, VEC])
    vals = tl.load(ptrs, mask=tlx.require_layout(mask[None, :] & (tl.arange(0, W)[:, None] >= 0), layout))
    return tl.sum(vals.to(tl.float32), axis=0).to(tl.bfloat16)


@triton.jit
def _one_shot_kernel(BUF_PTRS, SIG_PTRS, FLAGS, OUT, numel, rank, W: tl.constexpr, BLOCK: tl.constexpr,
                     NW: tl.constexpr):
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peers = _peer_bases(BUF_PTRS, W)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    for start in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        tl.store(OUT + offs, _reduce(peers, offs, mask, W, BLOCK, NW, 8), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


@triton.jit
def _two_shot_kernel(BUF_PTRS, TMP_PTRS, SIG_PTRS, FLAGS, OUT, numel, rank, W: tl.constexpr, BLOCK: tl.constexpr,
                     NW: tl.constexpr, VEC: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    count = tl.load(FLAGS + pid)
    part = numel // W
    peers = _peer_bases(BUF_PTRS, W)
    tmps = _peer_bases(TMP_PTRS, W)
    own_tmp = tl.multiple_of(tl.load(TMP_PTRS + rank).to(tl.pointer_type(tl.bfloat16)), 16)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    base = rank * part
    for start in range(pid * BLOCK, part, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < part
        tl.store(own_tmp + base + offs, _reduce(peers, base + offs, mask, W, BLOCK, NW, VEC), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, True)
    # Program p copies the chunks that program p of every owner reduced, so its barrier covers them.
    layout: tl.constexpr = _lane_layout(W, BLOCK, NW, VEC)
    first = tl.arange(0, W)[:, None] * part
    offs = tlx.require_layout(first + tl.arange(0, BLOCK)[None, :], layout)
    for start in range(pid * BLOCK, part, step):
        mask = start + offs - first < part
        src = tl.max_contiguous(tl.multiple_of(tmps + offs + start, [1, 2 * VEC]), [1, VEC])
        dst = tl.max_contiguous(tl.multiple_of(OUT + offs + start, [1, 2 * VEC]), [1, VEC])
        tl.store(dst, tl.load(src, mask=mask), mask=mask)
    tl.store(FLAGS + pid, count + 2)


def timeout_ticks(timeout_s):
    """``timeout_s`` (seconds, or None) -> the kernels' TIMEOUT constexpr in real-time counter ticks (0: none)."""
    return 0 if timeout_s is None else max(1, int(timeout_s * TICKS_PER_SECOND))


def max_spins(timeout_s):
    """The poll bound that goes with ``timeout_s``: effectively none with a real-time bound."""
    return NO_TIMEOUT_SPINS if timeout_s is None else 1 << 30


@triton.jit
def trap():
    tl.inline_asm_elementwise("s_trap 2", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def clock(x):
    """The real-time counter (``s_memrealtime``, TICKS_PER_SECOND), read by every element of ``x``: int64, shaped like
    ``x``."""
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=r,v", [x], dtype=tl.int64,
                                     is_pure=False, pack=1)


# A poll is a loop whose state is one value of the program: 0 when every polled word is present, 1 while waiting, 2
# or more once the wait gave up. The state is the maximum, over the polled words, of their miss flags and of ``late``
# (``2 * failed`` on entry, then ``poll_late``'s), so every part of the program leaves the poll on the same iteration
# with the same outcome. With fewer words than threads every warp holds and reads them itself, and the maximum is
# taken within each warp: such a poll also takes ``program_max`` of the state.
@triton.jit
def program_max(x, NW: tl.constexpr):
    """The maximum of ``x`` over the program's NW warps (a reduction of ``x`` broadcast to 64 * NW elements, one per
    thread): for a value that every warp computes from its own reads. The broadcast adds an opaque zero per element, so
    the compiler cannot fold the reduction of a broadcast value away."""
    if NW > 1:
        zero = tl.inline_asm_elementwise("v_mov_b32 $0, 0", "=v,v", [tl.arange(0, 64 * NW)], dtype=tl.int32,
                                         is_pure=False, pack=1)
        x = tl.max(x + zero)
    return x


@triton.jit
def poll_late(t0, n, ERR, TIMEOUT: tl.constexpr, NW: tl.constexpr):
    """Every 64th poll (``n`` a multiple of 64): the error word ``ERR`` and, with a TIMEOUT, the real-time counter, read
    as tensors over the program's NW warps and reduced. Returns ``(late, t0)``: ``late`` is 2 once another wait set the
    error word or TIMEOUT ticks passed since ``t0``, else 0; ``t0`` is set at the first check (poll 64). Between checks
    a poll reads neither."""
    late = 0
    if n % 64 == 0:
        z = tl.zeros((64 * NW, ), tl.int32)
        late = tl.max((tl.load(ERR + z, volatile=True) != 0).to(tl.int32))
        if TIMEOUT > 0:
            now = tl.max(clock(z))
            if n == 64:
                t0 = now
            late = late | (now - t0 > TIMEOUT).to(tl.int32)
    return late * 2, t0


@triton.jit
def raise_err(ERR_PTRS, code, W: tl.constexpr):
    """Raise the error word of every rank to ``code`` and wait until the peers have it: a store still in flight when
    the kernel ends could land after ``Workspace.reset()`` cleared the word."""
    errs = tl.load(ERR_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int32))
    old = tl.atomic_max(errs, tl.zeros((W, ), tl.int32) + code, sem="relaxed", scope="sys")
    tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,0,~{memory}", [old], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def fail(ERR_PTRS, W: tl.constexpr, TRAP: tl.constexpr):
    """A wait gave up: set the error word of every rank (so their waits give up too) and, with TRAP, trap."""
    raise_err(ERR_PTRS, 1, W)
    if TRAP:
        trap()


@triton.jit
def entry_failed(ERR, NW: tl.constexpr):
    """The error word at the start of a call (read as a tensor over the program's NW warps and reduced): an earlier
    wait gave up and ``reset()`` has not run. The call then skips its waits and stores and gives up as a timed-out wait
    does (``fail``, which traps with TRAP); a kernel does not trap at its start, where a conditional trap slows the
    code after it on gfx950."""
    return tl.max(tl.load(ERR + tl.zeros((64 * NW, ), tl.int32), volatile=True))


_first_launches = set()


def _launch_key(value):
    # A positional argument as the binary sees it, the same on every rank of a group (a tensor's alignment can differ
    # between ranks: a rank-dependent key would make the ranks barrier in different calls).
    if isinstance(value, torch.Tensor):
        return value.dtype
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return (value == 1, value % 16 == 0)
    if isinstance(value, float):
        return float
    return value


def meta_key(meta):
    """Keyword launch arguments as a first-launch key: constexprs by value (each value is its own binary, and they are
    the same on every rank), tensors by dtype."""
    return tuple((k, v.dtype if isinstance(v, torch.Tensor) else v) for k, v in sorted(meta.items()))


def barrier_first_launch(kernel, args, grid, meta, group):
    """Before the first launch of a kernel variant on ``group`` in this process: compile it, then barrier ``group``
    (not during graph capture, whose launches run only at replay). A rank still compiling would otherwise keep the
    others in their bounded waits until they give up. The key holds only what is the same on every rank, and the group
    itself (not its id, which a later group could reuse)."""
    # Arguments that are not specialized (``do_not_specialize``) do not change the binary.
    spec = [not getattr(p, "do_not_specialize", False) for p in kernel.params]
    key = (kernel, group, grid, tuple(_launch_key(a) if s else None for a, s in zip(args, spec)), meta_key(meta))
    if key in _first_launches:
        return
    kernel.warmup(*args, grid=grid, **meta)
    if not torch.cuda.is_current_stream_capturing():
        import torch.distributed as dist

        dist.barrier(group)
    _first_launches.add(key)


def _device_bytes(ptr, nbytes, device):
    """A uint8 tensor over nbytes of device memory at ptr that the caller owns."""

    class _Raw:
        __cuda_array_interface__ = {"shape": (nbytes, ), "typestr": "|u1", "data": (ptr, False), "version": 3}

    return torch.as_tensor(_Raw(), device=device)


class Workspace(HipIpcWorkspace):
    """Peer-mapped buffers for one process group: a symmetric BF16 input of ``max_numel`` elements that callers
    write the local partial (or, for the byte collectives, a block of any dtype: ``input(*shape, dtype=)``) into, plus uncached scratch, signal and word buffers, the uncached receive buffer of
    ``moe_mxfp4_mids_all_gather`` (``2 * world * gather_bytes`` bytes), and an error word (``err``, int32) in uncached
    memory that a timed-out wait of any rank sets on every rank. After a timeout, ``reset()`` (collective) clears the
    buffers the timed-out ops use and the error word.

    Calls must not overlap: issue them from one stream, or order the streams (graph capture on a side stream is
    fine). Two calls in flight at once race on the input buffer, the flags and the signal slots, so give each
    concurrent stream its own workspace.

    Setup is collective. Each rank's outcome is exchanged after the local allocations and again after the peer
    mappings, so a failure on one rank raises on every rank instead of blocking the others in the next collective.
    A failure inside the symmetric-memory rendezvous itself is not covered.
    """

    def __init__(self, max_numel: int, group=None, gather_bytes: int = 0):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group or dist.group.WORLD
        self.world = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.max_numel = max_numel
        self.gather_bytes = (gather_bytes + 255) // 256 * 256
        self.device = torch.device("cuda", torch.cuda.current_device())
        super().__init__(self.device, self.rank, hip=_hip())
        local = error = None
        try:
            self._input = symm_mem.empty(max_numel, dtype=torch.bfloat16, device=self.device)
            tmp = self._uncached_alloc(max_numel * 2)
            sig = self._uncached_alloc(_BARRIERS_PER_CALL.value * MAX_PROGRAMS * self.world * 4)
            words = self._uncached_alloc(2 * self.world * WORD_TOKENS * WORD_TOPK * 8)
            errs = self._uncached_alloc(256)
            self.err = _device_bytes(errs, 4, self.device).view(torch.int32)
            recv = self._uncached_alloc(max(2 * self.world * self.gather_bytes, 64))
            gflags = self._uncached_alloc(2 * self.world * GATHER_PROGRAMS * 4)
            row_sync = self._uncached_alloc(ROW_SYNC_BYTES)
            self.row_sync_ptr = torch.tensor([row_sync], device=self.device, dtype=torch.int64)
            self._row_sync = _device_bytes(row_sync, ROW_SYNC_BYTES, self.device)
            self._sig = _device_bytes(sig, _BARRIERS_PER_CALL.value * MAX_PROGRAMS * self.world * 4, self.device)
            self.flags = torch.zeros(MAX_PROGRAMS, device=self.device, dtype=torch.int32)
            self.word_tags = torch.zeros(WORD_TOKENS, device=self.device, dtype=torch.int32)
            # Per program slot (all slots equal): calls so far, and the last call that used each half.
            self.gather_state = torch.zeros(GATHER_PROGRAMS * 3, device=self.device, dtype=torch.int32)
            self.gather_calls = 0
            self.gather_recv = _device_bytes(recv, max(2 * self.world * self.gather_bytes, 64), self.device)
            _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            local = tuple(self._ipc_handle(ptr) for ptr in (tmp, sig, words, errs, recv, gflags))
        except Exception as exc:
            error = exc
        handles = self._agree(local, error)
        try:
            self._handle = symm_mem.rendezvous(self._input, group=self.group)
            self.buf_ptrs = torch.tensor(self._handle.buffer_ptrs, device=self.device, dtype=torch.int64)
            self.tmp_ptrs = self._open_peers(tmp, [h[0] for h in handles])
            self.sig_ptrs = self._open_peers(sig, [h[1] for h in handles])
            self.word_ptrs = self._open_peers(words, [h[2] for h in handles])
            self.err_ptrs = self._open_peers(errs, [h[3] for h in handles])
            self._words = _device_bytes(words, 2 * self.world * WORD_TOKENS * WORD_TOPK * 8, self.device)
            self.gather_ptrs = self._open_peers(recv, [h[4] for h in handles])
            self.gather_flag_ptrs = self._open_peers(gflags, [h[5] for h in handles])
            self._gflags = _device_bytes(gflags, 2 * self.world * GATHER_PROGRAMS * 4, self.device)
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            error = exc
        self._agree(True, error)

    def _agree(self, value, error):
        """Every rank's ``value``, or an error on every rank when any rank failed."""
        import torch.distributed as dist

        gathered = [None] * self.world
        dist.all_gather_object(gathered, None if error is not None else value, group=self.group)
        failed = [rank for rank, item in enumerate(gathered) if item is None]
        if failed:
            self._free()
            if error is not None:
                raise error
            raise RuntimeError(f"tlx.ops all_reduce_workspace: setup failed on rank(s) {failed}")
        return gathered

    @property
    def closed(self) -> bool:
        return self._closed

    def input(self, *shape, dtype=torch.bfloat16):
        """A view of the symmetric input buffer. ``dtype`` other than BF16 is for the byte collectives
        (``all_gather``, ``all_to_all``); the buffer holds ``2 * max_numel`` bytes."""
        if self._closed:
            raise ValueError("workspace is closed")
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * dtype.itemsize
        if nbytes > 2 * self.max_numel:
            raise ValueError(f"workspace holds {2 * self.max_numel} bytes, asked for {nbytes}")
        return self._input.view(torch.uint8)[:nbytes].view(dtype).view(*shape)

    def offset(self, x):
        """Byte offset of ``x`` inside the symmetric input buffer, or None when ``x`` does not lie in it. The byte
        collectives read the peers' buffers at the same offset, so every rank must pass the same view."""
        if self._closed or x.numel() == 0:
            return None
        start = x.data_ptr() - self._input.data_ptr()
        span = sum((size - 1) * stride for size, stride in zip(x.shape, x.stride())) + 1
        if start < 0 or start + span * x.element_size() > 2 * self.max_numel:
            return None
        return start

    def holds(self, x) -> bool:
        return (not self._closed and x.data_ptr() == self._input.data_ptr()
                and x.numel() * x.element_size() <= 2 * self.max_numel)

    def reset(self):
        """After a timeout (``err`` set): clear the word buffers, the per-token tags, the gather flags and call counts,
        the barrier signals and counters, the row words of the fused boundary and the error word on every rank.
        Collective: every rank's calls have finished (and their late stores landed) before any rank clears."""
        import torch.distributed as dist

        if self._closed:
            raise ValueError("workspace is closed")
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._words.zero_()
        self.word_tags.zero_()
        self._gflags.zero_()
        self.gather_state.zero_()
        self.gather_calls = 0
        self._sig.zero_()
        self.flags.zero_()
        self._row_sync.zero_()
        self.err.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def close(self):
        """Release the buffers. Collective: a rank frees its buffers only after every rank's calls finished, since a
        peer may still read them."""
        import torch.distributed as dist

        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()


def all_reduce(x, workspace, out):
    numel = x.numel()
    if out is None:
        out = torch.empty_like(x)
    if numel == 0:
        return out
    W = workspace.world
    if pick_all_reduce(numel, W) == "one_shot":
        programs = min(PROGRAMS, triton.cdiv(numel, CHUNK))
        _one_shot_kernel[(programs, )](workspace.buf_ptrs, workspace.sig_ptrs, workspace.flags, out, numel,
                                       workspace.rank, W=W, BLOCK=CHUNK, NW=1, num_warps=1, num_stages=1)
    else:
        chunk, programs = two_shot_config(numel, W)
        _two_shot_kernel[(programs, )](workspace.buf_ptrs, workspace.tmp_ptrs, workspace.sig_ptrs, workspace.flags, out,
                                       numel, workspace.rank, W=W, BLOCK=chunk, NW=1, VEC=chunk // 64, num_warps=1,
                                       num_stages=1)
    return out
