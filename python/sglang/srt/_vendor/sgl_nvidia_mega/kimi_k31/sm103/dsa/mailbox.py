# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from radixark/sglang-k31#307 (ae49e67d51d5,
# sgl-nvidia-mega/sgl_nvidia_mega/kimi_k31/dsa/dcp_mailbox.py), whose QueryWait and the push /
# merge of DcpSparseValue are adapted from vLLM's
# vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/overlap.py (QueryWait) and
# cutedsl/mla/dcp.py (DcpValue) (vllm-project/vllm@78e9a0c28093). Changes here: this
# package's module layout, the mailbox rows from the verify's widths, and no switch (the
# verify decides from the setup).
"""The K3.1 sparse verify's DCP exchange without collectives (DCP = TP; each rank's cache
holds 1 / DCP of every context), around the megakernel's trtllm-gen CP core:

  MailboxMlaQuery  the rank's own H-head MlaQuery (the same query bytes and KV insert);
                   each CTA multicasts its FP8 bytes into head block ``rank`` of every
                   rank's Lamport q mailbox [CAP, Q_HEADS, 576] (heads DCP*H .. Q_HEADS-1
                   are trtllm-gen's head padding: zero, never written). It replaces the
                   query all-gather.
  QueryWait        a few CTAs poll the gathered DCP*H heads until every rank's bytes
                   landed (the KV insert of the query before it is complete too)
  CP core          trtllm-gen sparse MLA of every rank's heads over the local shard,
                   its query read straight from the mailbox (no copy), no zero-KV fixup
  DcpSparseValue   pushes every local partial row (+ LSE) to its head owner (a row whose
                   local count is 0 sends only an empty LSE), re-arms the q mailbox, then
                   the owner merges its H heads over the DCP sources in FP32 and applies
                   W_UV and the gate with MlaValue's arithmetic. It replaces the zero-KV
                   fixup, the all-to-all LSE reduce (pack, all-to-all, combine) and
                   MlaValue.

Numerics (bitwise the stock DCP path: the query all-gather, the CP core with the zero-KV
fixup, SGLang's all-to-all LSE reduce and MlaValue): the query bytes, the KV insert and the
CP core are the stock ones; the merge is the Triton combine's instruction for instruction
(w = ex2.approx.ftz(lse - max) over the valid sources, max 0 when none; the weight sum and
the fma accumulation in source-rank order; div.full by max(sum, 1); BF16 round to nearest),
and W_UV and the gate are MlaValue's (same MMA order and rounding points).

Mailboxes are sentinel-armed, re-armed by their reader; parity alternates by MLA layer
(24 per step: the alternation continues across steps). Rows are tokens, ``q`` per request
(Q8 or Q5), at most CAP. The q mailbox carries the owners' FP8 bytes (one static scale,
elementwise: cast before the exchange == cast after a BF16 gather); the merge moves BF16
partials and FP32 LSEs.
"""

import logging
import math
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from ...verify_contract import Q8_REQUEST_BATCHES
from ..k3.common.host import fake, layout, prepare_shared_carveout, stream, to_cute
from ..k3.common.primitives import (
    add_rn,
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    float_bits,
    fma,
    launch,
    load_volatile,
    load_words,
    mma_into,
    multicast_words,
    no_neg_zero,
    published,
    sigmoid,
    store_relaxed,
    store_shared_words,
    store_words,
    unpack_bf16,
    wait_deadline_check,
    wait_deadline_start,
    zeros,
)
from ..k3.mla.query import MlaQuery

logger = logging.getLogger(__name__)

Q_SENT = 0xFFFFFFFF  # four FP8 0xFF bytes: never written (satfinite)
LSE_SENT = 0xFFFFFFFF  # a NaN pattern the sender never sends (it sanitizes)
PAIR_SENT = 0x80000000  # BF16 pair (+0, -0): sent pairs have no negative zero
EMPTY_LSE = -3.0e38  # the LSE an empty source sends: finite, below every real LSE
Q_HEADS = 128  # trtllm-gen's padded head count of the CP core
CAP = 8 * max(Q8_REQUEST_BATCHES)  # mailbox rows: the widest verify step (Q8 x Breq 8)


@asm(Float32, pure=True)
def ex2_approx_ftz(value):
    """tl.exp2 of FP32 as Triton lowers it (SGLang's DCP LSE combine): ex2.approx.ftz.f32."""
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(value),)


@asm(Float32, pure=True)
def div_full(a, b):
    """FP32 ``a / b`` as Triton lowers it (SGLang's DCP LSE combine): div.full.f32."""
    return "div.full.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def sub_rn(a, b):
    return "sub.rn.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def max_f32(a, b):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


class DcpQueryBox:
    """Model-owned DCP mailboxes over the DCP group (= TP), sentinel-filled and re-armed
    by their reader, parity [2] alternating by MLA layer: q [2, CAP, Q_HEADS, 576] FP8
    bytes (multicast stores; heads size*heads.. stay zero), partials [2, DCP, CAP, H, 512]
    BF16 and LSE [2, DCP, CAP, H] FP32 (peer stores), and the CP core's output rows
    [CAP, 1, Q_HEADS, 512] BF16 / base-2 LSE [CAP, Q_HEADS] (stream ordered, shared by the
    layers). A collective: every rank builds it once, before the layers."""

    def __init__(self, group, device, size, rank, heads, cap=CAP, q_heads=Q_HEADS):
        if size * heads > q_heads:
            raise ValueError(f"DCP q mailbox: {size} x {heads} heads exceed {q_heads}")
        self.size, self.rank, self.heads, self.cap, self.q_heads = (
            size,
            rank,
            heads,
            cap,
            q_heads,
        )
        self.group, self.device = group, device
        empty = symm_mem.empty
        self.q = empty((2, cap, q_heads, 576), dtype=torch.uint8, device=device)
        shape = (2, size, cap, heads)
        self.partial = empty((*shape, 512), dtype=torch.bfloat16, device=device)
        self.lse = empty(shape, dtype=torch.float32, device=device)
        handles = [
            symm_mem.rendezvous(t, group) for t in (self.q, self.partial, self.lse)
        ]
        self.handles = handles
        # 0 without multicast: the caller agrees with the other ranks before arming
        self.q_mc = int(handles[0].multicast_ptr or 0)

    def arm(self):
        """Sentinel-fill the mailboxes, then wait for every rank (no rank stores into a
        peer's mailbox before the peer armed it)."""
        size, heads, device, handles = self.size, self.heads, self.device, self.handles
        i64 = dict(dtype=torch.int64, device=device)
        self.peers = torch.tensor(handles[1].buffer_ptrs, **i64)
        self.lse_peers = torch.tensor(handles[2].buffer_ptrs, **i64)
        self.q.zero_()  # padded heads stay zero
        self.q[:, :, : size * heads].fill_(0xFF)
        self.partial.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
        self.lse.view(torch.int32).fill_(-1)
        cap, q_heads = self.cap, self.q_heads
        self.rows = torch.empty(
            (cap, 1, q_heads, 512), dtype=torch.bfloat16, device=device
        )
        self.rows_lse = torch.empty((cap, q_heads), dtype=torch.float32, device=device)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=self.group)

    def mc(self, parity):
        """The q mailbox multicast address of ``parity``."""
        return Int64(self.q_mc + parity * self.q[0].numel())


def mailbox_reasons(dcp_size, dcp_rank, tp_size, tp_rank, heads, max_rows):
    """Every reason the mailbox kernels cannot serve the DCP sparse verify (empty when
    they can)."""
    reasons = []
    if dcp_size != tp_size or dcp_rank != tp_rank:
        reasons.append(
            f"DCP {dcp_size} (rank {dcp_rank}) is not TP {tp_size} (rank {tp_rank}): "
            "each rank owns its TP heads in the merge"
        )
    if dcp_size * heads > Q_HEADS:
        reasons.append(f"DCP {dcp_size} x {heads} heads exceed the core's {Q_HEADS}")
    if max_rows > CAP:
        reasons.append(f"{max_rows} rows exceed the mailbox's {CAP}")
    return reasons


def create_box(group, heads, max_rows, tp_size, tp_rank):
    """The model's DcpQueryBox over the DCP ``group`` (a collective: every rank, once,
    before the layers' kernels compile), or None with every reason logged once on rank
    0. The ranks agree: the box is armed on all of them or on none."""
    size, rank = group.world_size, group.rank_in_group
    reasons = mailbox_reasons(size, rank, tp_size, tp_rank, heads, max_rows)
    box = None
    if not reasons:
        box = DcpQueryBox(group.device_group, group.device, size, rank, heads)
        if not box.q_mc:
            reasons.append("no NVLink multicast")
    ok = torch.tensor([int(not reasons)])
    torch.distributed.all_reduce(
        ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if not ok.item():
        if not reasons:
            reasons.append("another DCP rank cannot run it")
        if rank == 0:
            logger.info(
                "NVIDIA megakernel: DCP q mailbox off (%s); the sparse verify gathers the "
                "query and merges the heads with SGLang's all-to-all reduce",
                "; ".join(reasons),
            )
        return None
    box.arm()
    if rank == 0:
        logger.info(
            "NVIDIA megakernel: DCP q mailbox on: q %s, partials %s (DCP%d, %d heads per rank)",
            tuple(box.q.shape),
            tuple(box.partial.shape),
            size,
            heads,
        )
    return box


class MailboxMlaQuery(MlaQuery):
    """MlaQuery (``heads`` per rank) whose CTAs multicast their query bytes into head
    block ``rank`` of every rank's q mailbox rows of ``q_heads`` heads (args end with this
    parity's local mailbox, its multicast address and the rank, as MlaQuery's dcp form).
    No in-kernel poll: QueryWait polls with a few CTAs (vLLM's fork mode). ``poll``: the projected [qkv-a] columns
    are the TP-sharded latent box's (MlaQuery ``poll``)."""

    def __init__(self, heads, batch, *, dcp, q_heads, poll=False, deadline_ns=0):
        super().__init__(heads, batch, dcp=dcp, poll=poll, deadline_ns=deadline_ns)
        self.q_heads = q_heads

    @cute.jit
    def publish(self, args, tok0, tid):
        """This CTA's query bytes (latent columns L*part.. as 16 B, the rope rows of Q_B
        rows R*part.. as 4 B multicast stores) -> row token * Q_HEADS + rank * H + head of
        every rank's q mailbox (FP8 bytes are never 0xFF: no word is the sentinel)."""
        output, (box_mc, rank) = args[10], args[12:14]
        part, head, _ = cute.arch.block_idx()
        R, L = self.rows, self.latent
        chunks: cutlass.Constexpr = L // 16
        items: cutlass.Constexpr = chunks + R // 4
        cute.arch.sync_threads()
        for i in range(tid, self.tokens * items, 256):
            t, w = i // items, i % items
            p = R * part + 4 * (w - chunks)  # Q_B row of a rope word
            row = (tok0 + t) * self.q_heads + rank * self.heads + head
            if w < chunks:
                byte = L * part + 16 * w
                if self.live(tok0 + t):
                    words = load_words(
                        at(output, tok0 + t, head, byte), count=4, mutable=True
                    )
                    multicast_words(box_mc + Int64(row) * 576 + byte, words)
            elif self.live(tok0 + t) & (p >= 128):
                byte = 512 + p - 128
                word = load_words(
                    at(output, tok0 + t, head, byte), count=1, mutable=True
                )
                multicast_words(box_mc + Int64(row) * 576 + byte, word, kind="b32")

    @cute.jit
    def gathered(self, args, tid):
        """No in-kernel poll (QueryWait)."""
        pass


@cache
def compile_query(rows, heads, dcp, q_heads, pitch, specs, device, poll=False, deadline_ns=0):
    """The publishing MlaQuery of ``rows`` (args as MlaQuery: projected [rows, 2112] at row
    ``pitch``; ``specs``: the (shape, stride, dtype) of the norms, Q_B, W_UK, the scales and
    the FP8 KV pages; the query scratch [rows, heads, 576]; then the q mailbox parity
    [CAP, q_heads, 576], its multicast address and the rank). ``poll``: the projected rows
    are the TP-sharded latent box's (polled until published, fail-stop after ``deadline_ns``)."""
    qnorm, kvnorm, qb, uk, qinv, kinv, kv = (
        fake(shape, stride, dtype, 4 if dtype == torch.float32 else 16)
        for shape, stride, dtype in specs
    )
    query = fake((rows, heads, 576), (heads * 576, 576, 1), torch.uint8)
    projected = fake((rows, 2112), (pitch, 1))
    slots = fake((rows,), (1,), torch.int64, 8)
    mailbox = fake((CAP, q_heads, 576), None, torch.uint8)
    args = (
        projected,
        qnorm,
        kvnorm,
        qb,
        uk,
        kv,
        slots,
        qinv,
        kinv,
        cutlass.Float32(1e-6),
        query,
    )
    args += (mailbox, cutlass.Int64(0), cutlass.Int32(0))
    with torch.accelerator.device_index(device):
        kernel = cute.compile(
            MailboxMlaQuery(
                heads, rows, dcp=dcp, q_heads=q_heads, poll=poll, deadline_ns=deadline_ns
            ),
            *args,
            make_fake_stream(),
        )
        return prepare_shared_carveout(kernel, device, 100) if rows > 1 else kernel


class QueryWait:
    """Poll the gathered q mailbox (``batch`` tokens of ``gathered`` = DCP x H published
    heads in rows of ``q_heads``) until no 16 B chunk is the sentinel. It waits for the
    query before it first (PDL), so the KV insert is complete too when it completes."""

    def __init__(self, batch, gathered, q_heads, deadline_ns=0):
        self.row = 36  # 16 B chunks per FP8 head row
        self.token, self.q_heads = gathered * self.row, q_heads
        self.chunks = batch * self.token
        self.ctas = min(32, -(-self.chunks // (256 * 8)))
        self.deadline_ns = deadline_ns

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.ctas, 256)

    @cute.kernel
    def kernel(self, args):
        (mailbox,) = args
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        threads: cutlass.Constexpr = self.ctas * 256
        token, row, chunks = self.token, self.row, self.chunks
        first = cta * 256 + tid
        steps: cutlass.Constexpr = -(-chunks // threads)
        started = wait_deadline_start(self.deadline_ns)
        polls = Int32(0)
        for i0 in cutlass.range_constexpr(0, steps, 8):
            n: cutlass.Constexpr = min(8, steps - i0)
            picks = [min(first + (i0 + i) * threads, chunks - 1) for i in range(n)]
            sources = [
                mailbox.iterator + (c // token * self.q_heads * row + c % token) * 16
                for c in picks
            ]
            loads = [load_volatile(source, count=4) for source in sources]
            for i in cutlass.range_constexpr(n):  # the loads above are in flight
                words = loads[i]
                while not published(words, sentinel=Q_SENT):
                    polls = wait_deadline_check(started, polls, self.deadline_ns)
                    words = load_volatile(sources[i], count=4)


@cache
def compile_wait(rows, gathered, q_heads, device, deadline_ns=0):
    mailbox = fake((CAP, q_heads, 576), None, torch.uint8)
    with torch.accelerator.device_index(device):
        return cute.compile(
            QueryWait(rows, gathered, q_heads, deadline_ns), mailbox, make_fake_stream()
        )


def merge_rows(heads, batch, sms):
    """Rows per merging CTA of the pushed DcpSparseValue where PUSHED_MERGE has no entry:
    the fewest of 2, 4 and 8 whose grid (``heads`` x ceil(batch / R)) leaves a sixth of the
    ``sms`` SMs to the o-proj launched under it (PDL), else 16. Fewer rows per CTA shorten
    each CTA's serial merge (a 16-row CTA merges two 8-row halves)."""
    for rows in (2, 4, 8):
        if heads * -(-batch // rows) <= sms - sms // 6:
            return rows
    return 16


# The pushed DcpSparseValue's (rows per merging CTA, early trigger) per verify width, by
# heads per rank (12: TP8 + DCP8). Early: the merge releases the o-proj before its PDL wait,
# so the o-proj stages its weights under the decode where SMs are free. GB300 (152 SMs),
# one-GPU chain microbenchmark per MLA layer (16 layers, L2 flushed): the pushing decode
# (TcsDecode / TcsDecodePair) -> DcpSparseValue (owner of 12 heads, the 7 other sources
# prefilled) -> the o-proj producer; us from the decode's start to the o-proj's end, mean of
# 2-9 runs, against the 16-row CTAs (R16): 5 rows 20.15 -> 19.08, 8 19.51 -> 18.80, 10 21.49
# -> 19.10, 15 22.40 -> 19.71, 16 22.14 -> 19.95, 20 23.78 -> 21.39, 24 23.72 -> 21.52, 25
# 23.92 -> 21.76, 30 24.30 -> 22.23, 32 24.23 -> 22.46, 35 26.50 -> 23.18, 40 25.60 -> 24.11,
# 45 25.81 -> 23.94, 48 25.90 -> 24.03, 50 25.99 -> 24.11, 55 26.11 -> 24.26, 56 25.87 ->
# 24.26, 60 27.65 -> 24.77, 64 27.91 -> 24.58. Fewer, full CTAs (8 rows: every thread
# merges) leave SMs to the o-proj; R 2 / 4 win where the decode's own CTAs leave few.
# Q6 (K5) widths, same bench (2 passes, 15 trials), R16 -> this table (merge_rows' fallback): 6 20.35 -> 19.39
# (20.16), 12 21.89 -> 19.20 (20.48), 18 23.65 -> 21.31 (21.73), 36 27.65 -> 23.29 (23.71), 42 25.70 -> 23.74
# (23.93), 54 25.76 -> 24.19 (24.25); 24 / 30 / 48 / 60 keep their Q5 / Q8 entries (best or within 0.1 us).
PUSHED_MERGE = {
    12: {
        5: (2, True),
        6: (2, True),
        8: (4, True),
        10: (4, True),
        12: (4, True),
        15: (8, True),
        16: (8, True),
        18: (8, False),
        20: (8, False),
        24: (8, False),
        25: (4, True),
        30: (4, False),
        32: (4, True),
        35: (4, False),
        36: (4, True),
        40: (8, False),
        42: (8, True),
        45: (8, True),
        48: (8, True),
        50: (8, True),
        54: (8, True),
        55: (8, True),
        56: (8, True),
        60: (8, True),
        64: (8, True),
    }
}


def pushed_merge(heads, batch, sms):
    """(rows per merging CTA, early trigger) of the pushed DcpSparseValue: PUSHED_MERGE's
    entry, else merge_rows without the early trigger."""
    tactic = PUSHED_MERGE.get(heads, {}).get(batch)
    return tactic if tactic is not None else (merge_rows(heads, batch, sms), False)


class DcpSparseValue:
    """The DCP tail of one K3.1 sparse verify layer, one 512-thread CTA per (head, 16 rows)
    plus push-only CTAs (z > 0). Every rank pushes its local partial rows (+ base-2 LSE) of
    every gathered head to the head owner's Lamport mailbox (a row with local count 0, or a
    non-finite LSE, sends only the LSE EMPTY_LSE; the owner then neither polls nor re-arms
    its partial) and re-arms this parity's q mailbox (the CP core has read it). The merging
    CTAs then combine row t of head h over the DCP sources exactly as SGLang's Triton
    DCP LSE combine does (FP32: w_s = ex2.approx.ftz(lse_s - max) over the valid
    sources, max 0 when none, acc = fma(x_s, w_s, acc) in source-rank order, sum of w_s
    in rank order, out = BF16(div.full(acc, max(sum, 1)))) and apply W_UV (BF16 MMA, FP32
    accumulation) and the sigmoid gate exactly as MlaValue (same MMA order and rounding
    points; padded requests: zero rows). Rows are tokens, ``q`` per request.

    ``pushed``: the decode before it (sm103/dsa/tcs_decode.TcsDecode) already pushed every
    rank's rows and LSEs into the owners' mailboxes and re-armed the q mailbox, so this
    kernel only merges, one CTA per (head, ``rows_per_cta`` rows) (pushed_merge; no push-only
    CTAs), and releases its dependent right after its PDL wait, or before it
    (``early_trigger``: nothing here waits on the dependent, which reads the output only after
    its own wait). A row's merge, W_UV and gate are the same operations in the same order
    whatever CTA takes it (the MMA's output rows depend on their own input rows only), so
    results are bitwise those of the 16-row CTAs."""

    def __init__(
        self, heads, size, batch, q, q_heads, sms=148, deadline_ns=0, pushed=False
    ):
        self.heads, self.size, self.batch, self.q, self.q_heads = (
            heads,
            size,
            batch,
            q,
            q_heads,
        )
        self.deadline_ns = deadline_ns
        self.tiles = tiles = (batch + 15) // 16
        merge = heads * tiles
        chunks = batch * size * heads * 64
        # Push-only CTAs spread the NVLink stores over more SMs: up to one wave, at least
        # 4 16 B chunks per thread (DcpValue's rule).
        pushers = min(max(1, sms // merge), -(-chunks // (merge * 512 * 4)))
        self.pushed = pushed
        self.rows_per_cta, self.early_trigger = 16, False
        if pushed:
            pushers = 1
            self.rows_per_cta, self.early_trigger = pushed_merge(heads, batch, sms)
            self.tiles = -(-batch // self.rows_per_cta)
        self.grid = (heads, self.tiles, pushers)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 512)

    @cute.kernel
    def kernel(self, args):
        w_uv = args[8]
        smem = cutlass.utils.SmemAllocator()
        latent = alloc(smem, BFloat16, (16, 544), 128)
        scales = alloc(smem, Float32, (16, self.size))
        tid, _, _ = cute.arch.thread_idx()
        head, tile, pusher = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        v = 32 * (warp // 4) + 8 * (warp % 4) + group
        # B fragments: 8 latent values per 32-wide chunk; A uses the same permutation.
        wb = [
            load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        early: cutlass.Constexpr = self.pushed and self.early_trigger
        if cutlass.const_expr(early):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.pushed):
            self.push_rows(args, head, tile, pusher, tid)
            cute.arch.fence_acq_rel_gpu()  # the q mailbox re-arm lands before this rank's later stores
        # The o-proj is released after the pushes, so its weight preload never delays them.
        if cutlass.const_expr(not early):
            cute.arch.griddepcontrol_launch_dependents()
        if pusher == 0:
            self.merge(args, latent, scales, wb, tid)
            cute.arch.fence_acq_rel_gpu()  # the partial / LSE re-arms land before later stores

    @cute.jit
    def sent_lse(self, rows_lse, counts, b, gh):
        """The base-2 LSE row (b, gh) sends: EMPTY_LSE for a row with no local key, or a
        NaN / infinite LSE (then its partial row is not sent)."""
        value = rows_lse[b, 0, gh]
        bad = (value != value) | (value <= Float32(EMPTY_LSE))  # NaN, -inf
        if (counts[b] <= 0) | bad | (value >= Float32(-EMPTY_LSE)):  # or +inf
            value = Float32(EMPTY_LSE)
        return value

    @cute.jit
    def push_rows(self, args, head, tile, pusher, tid):
        """Every local row (+ LSE) to its head owner's mailbox, then the q mailbox re-arm."""
        rows, rows_lse, counts, box, lbox, peers, lpeers, mailbox = args[0:8]
        parity, rank = args[12], args[13]
        H, D, B, cap = self.heads, self.size, self.batch, box.shape[1]
        threads = H * self.grid[1] * self.grid[2] * 512
        me = ((pusher * self.grid[1] + tile) * H + head) * 512 + tid
        for i in range(me, B * D * H * 64, threads):
            r, k = i // 64, i % 64  # r = b * D * H + gathered head
            b, gh = r // (D * H), r % (D * H)
            if self.sent_lse(rows_lse, counts, b, gh) > Float32(EMPTY_LSE):
                slot = ((parity * D + rank) * cap + b) * H + gh % H
                words = load_words(at(rows, b, 0, gh, 8 * k), count=4, mutable=True)
                address = peers[gh // H] + (Int64(slot) * 512 + 8 * k) * 2
                store_relaxed(address, tuple(no_neg_zero(w) for w in words))
        for i in range(me, B * D * H, threads):
            b, gh = i // (D * H), i % (D * H)
            value = self.sent_lse(rows_lse, counts, b, gh)
            slot = ((parity * D + rank) * cap + b) * H + gh % H
            store_relaxed(lpeers[gh // H] + Int64(slot) * 4, (float_bits(value),))
        # The peer stores leave first; the local re-arm overlaps their flight.
        P, C = self.q_heads, 36
        for c in range(me, B * D * H * C, threads):  # 16 B q mailbox chunks
            row = c // (D * H * C) * P * C + c % (D * H * C)
            store_words(mailbox.iterator + row * 16, (Uint32(Q_SENT),) * 4)

    @cute.jit
    def merge(self, args, latent, scales, wb, tid):
        """The owner's merge of rows t0.. of this head (the Triton DCP LSE combine's
        arithmetic), then W_UV + gate (MlaValue's)."""
        box, lbox, gate, lengths, output = args[3], args[4], args[9], args[10], args[11]
        D, B = self.size, self.batch
        head, tile, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        R: cutlass.Constexpr = self.rows_per_cta  # this CTA's rows t0 .. t0 + R - 1
        t0 = tile * R
        col = head * 128 + 32 * (warp // 4) + 8 * (warp % 4) + 2 * quarter
        gates = []
        for r in cutlass.range_constexpr(2):
            word = Uint32(0)
            if (group + 8 * r < R) & (t0 + group + 8 * r < B):
                word = load_words(
                    at(gate, t0 + group + 8 * r, col), count=1, mutable=True
                )[0]
            gates.append(unpack_bf16(word))
        if (warp < R) & (t0 + warp < B):  # warp r: the source weights of row t0 + r
            lse = Float32(EMPTY_LSE)
            if lane < D:
                source = at(lbox, lane, t0 + warp, head)
                started = wait_deadline_start(self.deadline_ns)
                polls = Int32(0)
                word = load_volatile(source)[0]
                while word == Uint32(LSE_SENT):
                    polls = wait_deadline_check(started, polls, self.deadline_ns)
                    word = load_volatile(source)[0]
                store_words(source, (Uint32(LSE_SENT),))
                lse = bits_float(word)
            valid = lse > Float32(EMPTY_LSE)
            # the Triton combine: invalid sources are -inf, max over the sources, 0 if none valid
            top = Float32(float("-inf"))
            if valid:
                top = lse
            for shift in cutlass.range_constexpr(4, -1, -1):
                top = max_f32(top, cute.arch.shuffle_sync_bfly(top, 1 << shift))
            if top == Float32(float("-inf")):
                top = Float32(0)
            scale = Float32(-1)  # not pushed: neither polled nor re-armed
            if valid:
                scale = ex2_approx_ftz(sub_rn(lse, top))
            if lane < D:
                scales[warp, lane] = scale
        cute.arch.sync_threads()
        chunk = tid % 64
        # rows r and r + 8 (R > 8), 16 B chunk; MMA rows past R are never stored
        for half in cutlass.range_constexpr(-(-R // 8)):
            r = tid // 64 + 8 * half
            merged = zeros(8, Float32)
            total = Float32(0)
            if (r < R) & (t0 + r < B):
                for s0 in cutlass.range_constexpr(0, D, 8):  # 8 polls in flight
                    sources = [
                        at(box, s, t0 + r, head, 8 * chunk)
                        for s in range(s0, min(D, s0 + 8))
                    ]
                    loads = [load_volatile(source, count=4) for source in sources]
                    for i in cutlass.range_constexpr(len(sources)):
                        w = scales[r, s0 + i]
                        if w >= Float32(0):
                            total = add_rn(total, w)
                            self.poll_add(sources[i], loads[i], w, merged)
            denominator = max_f32(total, Float32(1))
            pairs = tuple(
                bf16x2(
                    div_full(merged[2 * e], denominator),
                    div_full(merged[2 * e + 1], denominator),
                )
                for e in range(4)
            )
            store_shared_words(latent.iterator + r * 544 + 8 * chunk, pairs)
        cute.arch.sync_threads()
        # W_UV and the gate: MlaValue's fragments, MMA order and rounding points.
        parts = zeros((2, 4), Float32)  # two accumulation chains
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    latent.iterator + r * 544 + 32 * c + 8 * quarter,
                    count=4,
                    shared=True,
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (wb[c][2 * s], wb[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        acc = [parts[0, k] + parts[1, k] for k in range(4)]
        for r in cutlass.range_constexpr(2):
            t = t0 + group + 8 * r
            if (group + 8 * r < R) & (t < B):
                # Padded rows may hold a NaN gate; keep inactive rows zero.
                lo, hi = Float32(0), Float32(0)
                if lengths[t // self.q] > 0:
                    lo, hi = (
                        Float32(BFloat16(acc[2 * r + e]))
                        * Float32(BFloat16(sigmoid(gates[r][e])))
                        for e in range(2)
                    )
                store_words(at(output, t, col), (bf16x2(lo, hi),))

    @cute.jit
    def poll_add(self, source, words, w, merged):
        """Poll a BF16 partial chunk (8 values) until published, re-arm it and add it,
        weighted by ``w``, to ``merged`` (fma, as the Triton combine)."""
        started = wait_deadline_start(self.deadline_ns)
        polls = Int32(0)
        while not published(words):
            polls = wait_deadline_check(started, polls, self.deadline_ns)
            words = load_volatile(source, count=4)
        store_words(source, (Uint32(PAIR_SENT),) * 4)
        for e in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16(words[e])
            merged[2 * e] = fma(lo, w, merged[2 * e])
            merged[2 * e + 1] = fma(hi, w, merged[2 * e + 1])


@cache
def compile_value(
    heads,
    size,
    rows,
    q,
    q_heads,
    uv,
    pitch,
    device,
    sms=148,
    deadline_ns=0,
    pushed=False,
):
    """DcpSparseValue of ``rows`` (``q`` per request); ``uv``: the (shape, stride, dtype) of
    W_UV, ``pitch``: the projected rows' (the gate follows the 2112 query / KV columns)."""
    f32, i32 = torch.float32, torch.int32
    w_uv, gate = fake(*uv), fake((rows, heads * 128), (pitch, 1))
    gathered = size * heads
    # the CP core's padded-head rows / LSE, viewed as [rows, 1, DCP * H] (MailboxDcp.value)
    partial_rows = fake(
        (rows, 1, gathered, 512), (q_heads * 512, q_heads * 512, 512, 1)
    )
    rows_lse = fake((rows, 1, gathered), (q_heads, q_heads, 1), f32, 4)
    counts = fake((rows,), None, i32, 4)
    box = fake((size, CAP, heads, 512))
    lbox = fake((size, CAP, heads), None, f32, 4)
    peers = fake((size,), None, torch.int64, 8)
    mailbox = fake((CAP, q_heads, 576), None, torch.uint8)
    lengths = fake((rows // q,), None, i32, 4)
    output = fake((rows, heads * 128), (heads * 128, 1))
    args = (
        partial_rows,
        rows_lse,
        counts,
        box,
        lbox,
        peers,
        peers,
        mailbox,
        w_uv,
        gate,
        lengths,
        output,
    )
    args += (Int32(0), Int32(0), make_fake_stream())
    value = DcpSparseValue(heads, size, rows, q, q_heads, sms, deadline_ns, pushed)
    with torch.accelerator.device_index(device):
        return cute.compile(value, *args)


_TCS_LOGGED = set()


def _log_tcs(rows, groups, reasons, rank):
    """Once per width and process, on DCP rank 0 (= TP rank 0: the mailbox needs DCP =
    TP): which core the DCP sparse verify runs."""
    if rows in _TCS_LOGGED or rank != 0:
        return
    _TCS_LOGGED.add(rows)
    if reasons:
        logger.info(
            "NVIDIA megakernel: DCP sparse verify at %d rows runs the trtllm-gen core (%s)",
            rows,
            "; ".join(reasons),
        )
    else:
        logger.info(
            "NVIDIA megakernel: DCP sparse verify at %d rows runs %s (pushing) + "
            "DcpSparseValue (merge only)",
            rows,
            "TcsDecode" if groups == 4 else "TcsDecodePair",
        )


class MailboxDcp:
    """One sparse verify layer's DCP exchange over the model's DcpQueryBox at this
    layer's ``parity``: the publishing query (+ QueryWait), the CP core on the mailbox, and
    DcpSparseValue. Kernels compile per (rows, q) in ``prepare`` (shared by the layers:
    keyed by layouts), before any capture. ``latent_widths``: the widths whose projected
    [qkv-a] columns are the TP-sharded latent box's (the publishing query polls them)."""

    def __init__(self, box, parity, base, deadline_ns=0, latent_widths=frozenset()):
        # rows -> the pushing TcsDecode (sm103/dsa/tcs_decode), where it serves that width
        self.tcs = {}
        if base.heads != box.heads:
            raise ValueError(
                f"DCP q mailbox: layer has {base.heads} heads, box {box.heads}"
            )
        self.box, self.parity, self.deadline_ns = box, parity, deadline_ns
        self.latent_widths = frozenset(latent_widths)
        self.kernels = {}
        self.mailbox = to_cute(box.q[parity])
        self.publish = (self.mailbox, box.mc(parity), cutlass.Int32(box.rank))
        self.value_boxes = (to_cute(box.partial[parity]), to_cute(box.lse[parity], 4))
        self.peers = (to_cute(box.peers, 8), to_cute(box.lse_peers, 8))
        self.ids = (cutlass.Int32(parity), cutlass.Int32(box.rank))

    def prepare(self, base, cache, rows, q):
        box, device = self.box, base.device.index
        specs = tuple(
            layout(w)
            for w in (
                base.weights[0],
                base.weights[1],
                base.weights[2],
                base.weights[3],
                base.weights[5],
                base.weights[6],
                cache.view(torch.uint8),
            )
        )
        sms = torch.cuda.get_device_properties(base.device).multi_processor_count
        gathered = box.size * box.heads
        from .tcs_decode import compile_tcs, tcs_plan

        groups, reasons = tcs_plan(rows, gathered, box.size, box.q_heads, sms)
        if groups:
            self.tcs[rows] = compile_tcs(
                rows,
                gathered,
                box.q_heads,
                2048,
                box.heads,
                box.size,
                box.cap,
                device,
                groups,
            )
        _log_tcs(rows, groups, reasons, box.rank)
        pushed = rows in self.tcs
        self.kernels[rows, q] = (
            compile_query(
                rows,
                base.heads,
                box.size,
                box.q_heads,
                base.pitches[rows],
                specs,
                device,
                rows in self.latent_widths,
                self.deadline_ns if rows in self.latent_widths else 0,
            ),
            compile_wait(rows, gathered, box.q_heads, device, self.deadline_ns),
            compile_value(
                base.heads,
                box.size,
                rows,
                q,
                box.q_heads,
                layout(base.weights[4]),
                base.pitches[rows],
                device,
                sms,
                self.deadline_ns,
                pushed,
            ),
        )

    def query(self, b, rows, q, projected, cache, write_slots, s):
        """The rank's query (+ KV insert) publishing into every rank's q mailbox, then
        QueryWait on the same stream."""
        mq, wait, _ = self.kernels[rows, q]
        qnorm, kvnorm, qb, uk, _, qinv, kinv = b.views
        mq(
            to_cute(projected[:, :2112]),
            qnorm,
            kvnorm,
            qb,
            uk,
            to_cute(cache.view(torch.uint8)),
            to_cute(write_slots, 8),
            qinv,
            kinv,
            b.eps,
            b.kernels[rows, q][2],
            *self.publish,
            s,
        )
        wait(self.mailbox, s)

    def core(self, cp_mla, cache, local_rows, counts, scales, rows):
        """trtllm-gen sparse MLA of every rank's heads (the gathered mailbox) over the
        local shard into the box's rows / LSE (no per-call allocation, no fixup: rows with
        count 0 are empty in the merge). Where TcsDecode serves ``rows``, it runs instead
        and pushes the rows and LSEs into the owners' mailboxes itself."""
        box = self.box
        tcs = self.tcs.get(rows)
        if tcs is not None:
            if local_rows.stride() != (2048, 1) or counts.dtype != torch.int32:
                raise RuntimeError(
                    f"TcsDecode reads [rows, 2048] int32 rows and int32 counts, got "
                    f"{tuple(local_rows.shape)} / {tuple(local_rows.stride())}, {counts.dtype}"
                )
            softmax, out_scale = scales
            tcs(
                to_cute(box.q[self.parity]),
                to_cute(cache.view(torch.uint8).view(-1, 576)),
                to_cute(local_rows, 4),
                to_cute(counts, 4),
                to_cute(box.rows[:rows]),
                to_cute(box.rows_lse[:rows], 4),
                Float32(softmax * math.log2(math.e)),
                Float32(out_scale),
                *self.peers,
                *self.ids,
                stream(cache.device),
            )
            return box.rows[:rows], box.rows_lse[:rows]
        query = (
            box.q[self.parity, :rows]
            .view(torch.float8_e4m3fn)
            .view(rows, 1, box.q_heads, 576)
        )
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

        out, lse = box.rows[:rows], box.rows_lse[:rows]
        trtllm_batch_decode_with_kv_cache_mla(
            query=query,
            kv_cache=cache.view(torch.float8_e4m3fn).unsqueeze(1),
            workspace_buffer=cp_mla.workspace,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=local_rows.unsqueeze(1),
            seq_lens=counts,
            max_seq_len=cp_mla.split_window,  # sizes the KV split (dsa.mla.cp_split_window)
            sparse_mla_top_k=2048,
            out=out,
            bmm1_scale=scales[0],
            bmm2_scale=scales[1],
            enable_pdl=True,
            backend="trtllm-gen",
            multi_ctas_kv_counter_buffer=cp_mla.counter,
            return_lse=True,
            lse=lse,
        )
        return out, lse

    def value(self, b, rows, q, partial, lse, counts, projected, lengths, out, s):
        """DcpSparseValue: push, re-arm, merge this rank's heads, W_UV + gate -> ``out``."""
        _, _, value = self.kernels[rows, q]
        box = self.box
        gathered = box.size * box.heads
        pad = box.q_heads
        if partial.shape[1:] != (1, pad, 512) or lse.shape[1:] != (pad,):
            raise RuntimeError(
                f"DCP q mailbox core output {tuple(partial.shape)} / LSE {tuple(lse.shape)}: expected "
                f"[rows, 1, {pad}, 512] / [rows, {pad}]"
            )
        partial, lse = (
            partial.contiguous(),
            lse.contiguous(),
        )  # no-ops for the core's buffers
        rows_view = partial.as_strided(
            (rows, 1, gathered, 512), (pad * 512, pad * 512, 512, 1)
        )
        lse_view = lse.as_strided((rows, 1, gathered), (pad, pad, 1))
        uv = b.views[4]
        value(
            to_cute(rows_view),
            to_cute(lse_view, 4),
            to_cute(counts[:rows], 4),
            *self.value_boxes,
            *self.peers,
            self.mailbox,
            uv,
            to_cute(projected[:, 2112 : 2112 + b.heads * 128]),
            to_cute(lengths, 4),
            to_cute(out),
            *self.ids,
            s,
        )
        return out
