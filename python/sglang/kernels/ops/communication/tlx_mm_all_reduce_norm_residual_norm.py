# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/fused/mm_all_reduce_norm_residual_norm/gfx950.py at 6f4f919e0 (MIT); see kernels/README.md.
"""A row-parallel projection, its all-reduce and the residual-stream boundary of ``norm_residual_norm`` in one
persistent launch, on gfx950.

Every rank holds the ``K`` input columns of the projection that match its slice of the input (the attention output
projection of tensor-parallel attention, for instance). One call takes this rank's input rows ``x`` [T, K] and the
residual stream, and returns on every rank the boundary's outputs for all T rows (the pre-norm output in BF16 and,
optionally, as a per-row FP8 copy with its scales, and the new stream). The math and the summation orders are those
of the reference chain below, so the result is bit-identical to it (a BF16 NaN with the bits 0xFFFF excepted, see
below):

1. CTA ``c`` of ``G = H / BN`` computes the BF16 partial of output columns ``[BN c, BN c + BN)`` for all rows: one
   FP32 accumulation over K in order and one rounding, the bits of a K-sequential GEMM (``tlx.ops.mm`` at these
   shapes today);
2. reduce-scatter: the partial goes to the rank that owns those columns (rank ``c // (G / W)``), whose CTA ``c`` sums
   the W partials in FP32 in rank order and rounds to BF16 (the sum of ``tlx.ops.all_reduce``; a custom all-reduce
   that rotates the order by rank gives other bits); with 64-row tiles CTA ``c`` sums the first 32 rows and CTA
   ``(c + G / W) % G`` the other 32;
3. all-gather: those CTAs push the reduced columns to every rank; one CTA per row then runs the boundary (post-norm,
   gated residual, pre-norm, FP8 copy) on its full row, with each row sum reduced in the order of an 8-wave program
   that holds ``H / 512`` contiguous elements a lane (a one-program-per-row Triton kernel over ``tl.arange(0, H)``).
   The floating-point contraction is explicit: every square of a sum of squares is its own rounded product and the
   gate is ``fma(alpha, stream, beta * normed)``, the roundings of that row kernel when it is compiled for gfx950.

With ``route`` (H = 8192: a pooler to 4096 columns and 256 experts) the same launch also runs the routing of the MoE
layer that follows, on the boundary's output, with the bits of the FP8 joint router / pooler kernel and its epilogue:
every rank computes its slice of the FP8 pooler (``POOL / W`` columns, 4 K splits of the joint kernel's tile, summed in
split order, times the row and channel scales, rounded to BF16) and the BF16 high / low router partials of its
``NUM_EXPERTS / W`` experts per K split, and pushes them to every rank; on every rank, one CTA per two rows then runs
the pre-expert RMSNorm of the gathered pooled row and one CTA per two rows the sigmoid top-8 of the logits (high sum +
low sum of the split parts).
The route's units read the boundary's local x copies once their row tags (int64: the call count plus one) hold this
call's tag; the boundary CTA stores a row's tag after its x copies have completed (``s_waitcnt vmcnt(0)``, then a
workgroup barrier). Up to 32 rows the router units wait on tags of their own, stored after the BF16 copy and before
the FP8 copy's row maximum. Every unit issues its weights, and the top-8 and norm CTAs their bias and norm weight,
before they wait.

The exchanges carry plain BF16 data in 32-bit words: the receive buffers start as 0xFFFF (a NaN that the data never
holds, since a pushed 0xFFFF is rewritten to 0x7FFF) and a consumer polls the data itself until no 0xFFFF is left, then
writes 0xFFFF back. Three buffers rotate by the call count, an int64 kept per CTA on the device, so CUDA graph replays
need no host state; a rank cannot write call ``n + 3`` before every rank has finished call ``n + 1``. All buffers are
uncached, so CTAs on other XCDs and ranks see each other's stores without fences (the route's gather words: FP32
words, empty as 0xFFFFFFFF). Each poll uses a read only as the
loop's carried value: with a second consumer of the first read the compiler can issue it twice, in two layouts, and a
wave can then use words read before the CTA-wide check passed on the other copy.

Failure handling: every wait is bounded by a poll count and by ``timeout_s`` of the real-time counter, counted from its
64th poll; every 64th poll reads the counter and the error word, as tensors reduced over the CTA, so all waves leave a
wait together. A CTA whose wait gives up skips its later waits and stores nothing more (no words, outputs or buffer
refills), so the CTAs waiting for its words give up too instead of taking words built from missing inputs; at its end it
raises the error word of every rank with a returning atomic (it cannot land after a ``reset()``) and, with ``trap``,
traps. A call that starts with its rank's error word set skips its waits and stores (and traps at its end), until
``reset()`` (collective) clears the buffers, counters and error words. The launcher compiles each variant before its
first launch and then barriers the group (not during graph capture), so a rank that is still compiling cannot make the
others time out.

Every CTA spins on others, so the grid (one CTA per 32 output columns, 256 at H = 8192) must be resident at once: the
launcher refuses a grid above the residency of the compiled kernel, and at one CTA per CU a call needs the whole GPU.
A kernel that runs concurrently on another stream and holds CUs makes the call wait until it ends, and one that waits
on another rank can make it time out.
"""

from __future__ import annotations

import ctypes
import math
import re

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.jit.utils.tlx_runtime import InvalidInput, UnsupportedBackward, mm_all_reduce_norm_residual_norm_accepts
from sglang.kernels.ops.communication.tlx_hip_ipc import _HIP_DEVICE_MALLOC_UNCACHED, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS, _IpcHandle, _check, _hip
from sglang.kernels.ops.communication import tlx_all_reduce as comm

MAX_TOKENS = 64
NUM_BUFFERS = 3
BLOCK_N = 32
BLOCK_K = 1024  # all of K in one chunk: each chunk is a round trip through LDS with two barriers
NUM_WARPS = 8
_MAX_TOKENS_C = tl.constexpr(MAX_TOKENS)
_NUM_BUFFERS_C = tl.constexpr(NUM_BUFFERS)
_EMPTY = tl.constexpr(-1)  # 0xFFFF as int16: an empty BF16 slot
_NW_C = tl.constexpr(NUM_WARPS)


@triton.constexpr_function
def _row_layout(H, NW):
    """An H row over NW waves, H / (64 NW) contiguous elements a lane: the layout of a one-program-per-row kernel."""
    spt = H // (64 * NW)
    return tlx.layout(shape=((64, NW), (spt, )), stride=((spt, 64 * spt), (1, )))


@triton.constexpr_function
def _lane_vec(BLOCK, NW):
    return max(1, min(8, BLOCK // (64 * NW)))


@triton.constexpr_function
def _lane_layout(W, BLOCK, NW):
    """[W, BLOCK]: VEC contiguous elements of every one of the W rows in one lane's registers (as ``all_reduce``), so
    the sum over the W rows runs in one lane in row order."""
    vec = _lane_vec(BLOCK, NW)
    reps = BLOCK // (64 * vec * NW)
    if reps <= 1:
        return tlx.layout(shape=((64, NW), (vec, W)), stride=((vec, 64 * vec), (1, BLOCK)))
    return tlx.layout(shape=((64, NW), (vec, W, reps)), stride=((vec, 64 * vec), (1, BLOCK, 64 * vec * NW)))


@triton.constexpr_function
def _reduce_groups(BM, W):
    """Owner CTAs per column block in the cross-rank reduce: 2 at BM = 64 (rows split in halves) when the rank has a
    second CTA ``G / W`` past the block's own, that is from world 2; else 1."""
    return 2 if BM == 64 and W >= 2 else 1


@triton.jit
def _canon(bits):
    """BF16 bits (int16) with 0xFFFF, the empty mark, rewritten to 0x7FFF (both NaN)."""
    return tl.where(bits == _EMPTY, 0x7FFF, bits).to(tl.int16)


@triton.jit
def _pack(lo, hi):
    """Two BF16 tensors -> int32 words (lo in the low half), each half canonical (never 0xFFFF)."""
    lo16 = _canon(lo.to(tl.int16, bitcast=True)).to(tl.int32) & 0xFFFF
    hi16 = _canon(hi.to(tl.int16, bitcast=True)).to(tl.int32)
    return lo16 | (hi16 << 16)


@triton.jit
def _unpack(w):
    """int32 words -> (low BF16 as FP32, high BF16 as FP32)."""
    return (w << 16).to(tl.float32, bitcast=True), (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _empty(w):
    """Whether either BF16 half of an int32 word is the empty mark 0xFFFF."""
    return ((w & 0xFFFF) == 0xFFFF) | ((w & -65536) == -65536)


@triton.jit
def _sq(x):
    """x * x as its own rounded product, which the compiler cannot contract into the adds of a reduction."""
    return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _stores_done(x):
    """Wait until this thread's memory operations have completed (``s_waitcnt vmcnt(0)``). ``tl.debug_barrier()``
    alone does not wait for them on gfx950, so a tag stored after the barrier could become visible before the other
    threads' data stores."""
    return tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,0,~{memory}", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _opaque_zero():
    """A zero the compiler cannot see through or hoist (keeps a poll's re-reads inside its loop)."""
    return tl.inline_asm_elementwise("s_mov_b32 $0, 0", "=s", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _peer(PTRS, r):
    """Rank r's buffer base from a pointer table, as a wave-uniform int32 pointer."""
    return tlx.assume_uniform(tl.multiple_of(tl.load(PTRS + r).to(tl.pointer_type(tl.int32)), 16))


# A poll's state is one value of the program (``comm.poll_late``): 0 all words present, 1 still waiting, 2 given up.
# The words are reduced in the loop body, so the first read has one consumer: the loop.
@triton.jit
def _poll(base, offs, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, VEC: tl.constexpr):
    """Read the int32 words at ``base + offs`` (``base`` wave-uniform, VEC contiguous words a lane) until no BF16 half
    is empty; returns them and the CTA's failed flag, set when the wait gives up (MAX_SPINS polls, TIMEOUT ticks or the
    error word set elsewhere). Skipped once ``failed`` is set. Every read is one branch-free uncached vector read of all
    words (a volatile load would wait for each element in turn)."""
    CV: tl.constexpr = min(VEC, 4)  # at most one 16-byte access a lane
    v = tlx.buffer_load(base, offs, cache=".cv", contiguity=CV)
    n = 0
    late = 0
    st = 1 + 2 * failed
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max(_empty(v).to(tl.int32) | late)
        if st == 1:
            v = tlx.buffer_load(base, offs + _opaque_zero(), cache=".cv", contiguity=CV)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return v, failed | (st != 0).to(tl.int32)


# ---- route=: router logits, sharded FP8 pooler, top-8 routing and pre-expert norm in the same launch ----
POOL = 4096
NUM_EXPERTS = 256
TOPK = 8
_POOL_C = tl.constexpr(POOL)
_NE_C = tl.constexpr(NUM_EXPERTS)
_TOPK_C = tl.constexpr(TOPK)
_UNIT_SLOTS = tl.constexpr(128)  # CTAs a role spreads its units over (more units run in passes)


@triton.jit
def _wait_tags(TAGS, r0, R: tl.constexpr, T, tag, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """Poll the int64 tags of rows ``min(r0 + i, T - 1)``, i < R (uncached), until every one equals ``tag``; bounded
    as ``_poll``. Every lane reads one tag (the R rows repeat), so the state's reduction spans every wave."""
    rows = tl.minimum(r0 + tlx.require_layout(tl.arange(0, 64 * _NW_C), _vec_layout(64 * _NW_C, _NW_C, 1)) % R, T - 1)
    v = tl.load(TAGS + rows, cache_modifier=".cv")
    n = 0
    late = 0
    st = 1 + 2 * failed
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max((v != tag).to(tl.int32) | late)
        if st == 1:
            v = tl.load(TAGS + rows + _opaque_zero(), cache_modifier=".cv")
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return failed | (st != 0).to(tl.int32)


@triton.jit
def _wait3(base, o0, o1, o2, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """FP32 words at three offset tensors, re-read together until none is 0xFFFFFFFF (one wait, not three); bounded
    as ``_poll``. The offsets come in a layout that covers every lane once, so the state's reduction spans every
    wave."""
    a = tlx.buffer_load(base, o0, cache=".cv")
    b = tlx.buffer_load(base, o1, cache=".cv")
    c = tlx.buffer_load(base, o2, cache=".cv")
    n = 0
    late = 0
    st = 1 + 2 * failed
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max(((a == -1) | (b == -1) | (c == -1)).to(tl.int32) | late)
        if st == 1:
            z = _opaque_zero()
            a = tlx.buffer_load(base, o0 + z, cache=".cv")
            b = tlx.buffer_load(base, o1 + z, cache=".cv")
            c = tlx.buffer_load(base, o2 + z, cache=".cv")
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return a, b, c, failed | (st != 0).to(tl.int32)


@triton.jit
def _wait8(base, o, S: tl.constexpr, m, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr):
    """FP32 words at o + k S (k < 8, lanes with m), re-read together until none is 0xFFFFFFFF; bounded as
    ``_poll``."""
    k0 = tlx.buffer_load(base, o, mask=m, other=0, cache=".cv", contiguity=4)
    k1 = tlx.buffer_load(base, o + S, mask=m, other=0, cache=".cv", contiguity=4)
    k2 = tlx.buffer_load(base, o + 2 * S, mask=m, other=0, cache=".cv", contiguity=4)
    k3 = tlx.buffer_load(base, o + 3 * S, mask=m, other=0, cache=".cv", contiguity=4)
    k4 = tlx.buffer_load(base, o + 4 * S, mask=m, other=0, cache=".cv", contiguity=4)
    k5 = tlx.buffer_load(base, o + 5 * S, mask=m, other=0, cache=".cv", contiguity=4)
    k6 = tlx.buffer_load(base, o + 6 * S, mask=m, other=0, cache=".cv", contiguity=4)
    k7 = tlx.buffer_load(base, o + 7 * S, mask=m, other=0, cache=".cv", contiguity=4)
    n = 0
    late = 0
    st = 1 + 2 * failed
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max(((k0 == -1) | (k1 == -1) | (k2 == -1) | (k3 == -1) | (k4 == -1) | (k5 == -1) | (k6 == -1)
                     | (k7 == -1)).to(tl.int32) | late)
        if st == 1:
            oz = o + _opaque_zero()
            k0 = tlx.buffer_load(base, oz, mask=m, other=0, cache=".cv", contiguity=4)
            k1 = tlx.buffer_load(base, oz + S, mask=m, other=0, cache=".cv", contiguity=4)
            k2 = tlx.buffer_load(base, oz + 2 * S, mask=m, other=0, cache=".cv", contiguity=4)
            k3 = tlx.buffer_load(base, oz + 3 * S, mask=m, other=0, cache=".cv", contiguity=4)
            k4 = tlx.buffer_load(base, oz + 4 * S, mask=m, other=0, cache=".cv", contiguity=4)
            k5 = tlx.buffer_load(base, oz + 5 * S, mask=m, other=0, cache=".cv", contiguity=4)
            k6 = tlx.buffer_load(base, oz + 6 * S, mask=m, other=0, cache=".cv", contiguity=4)
            k7 = tlx.buffer_load(base, oz + 7 * S, mask=m, other=0, cache=".cv", contiguity=4)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return k0, k1, k2, k3, k4, k5, k6, k7, failed | (st != 0).to(tl.int32)


@triton.jit
def _canon32(w):
    """FP32 bits (int32) with 0xFFFFFFFF, the empty mark, rewritten to 0x7FFFFFFF (both NaN)."""
    return tl.where(w == -1, 0x7FFFFFFF, w)


@triton.constexpr_function
def _vec_layout(N, NW, V):
    """A row-major tensor of N elements: up to V contiguous elements a lane (lanes, then waves, then repetitions)."""
    vec = max(1, min(V, N // (64 * NW)))
    reps = N // (64 * NW * vec)
    if reps <= 1:
        return tlx.layout(shape=((64, NW), (vec, )), stride=((vec, 64 * vec), (1, )))
    return tlx.layout(shape=((64, NW), (vec, reps)), stride=((vec, 64 * vec), (1, 64 * vec * NW)))


@triton.constexpr_function
def _pair_rows_layout(NW):
    """[2, 4096] FP32: each row in the 4-wave layout of the joint epilogue's norm (8 contiguous elements a lane, two
    repetitions 2048 apart), the two rows in two wave groups, so a row's sum is reduced as in a 4-wave program."""
    return tlx.layout(shape=((64, 4, NW // 4), (8, 2)), stride=((8, 512, 4096), (1, 2048)))


@triton.constexpr_function
def _pair_words_layout(NW):
    """[2, 2048] BF16-pair words of ``_pair_rows_layout`` rows."""
    return tlx.layout(shape=((64, 4, NW // 4), (4, 2)), stride=((4, 256, 2048), (1, 1024)))


@triton.constexpr_function
def _group_layout(NW):
    """[NW, 256] logits: one wave a row, 4 consecutive experts a lane (the joint epilogue's top-8 layout)."""
    return tlx.layout(shape=((64, NW), (4, )), stride=((4, 256), (1, )))


@triton.jit
def _top8(logits, nn, rows, live, bias, OUT_IDS, OUT_SC, MULT: tl.constexpr, SCALE: tl.constexpr):
    """The joint epilogue's sigmoid top-8 of [R, 256] logits (largest biased score, lowest expert on ties) with one
    int64 max per pick: key = (biased as an ordered int32) << 32 | (255 - expert) (a biased score of -0.0 does not
    occur: the sigmoid is not negative and x + (-x) rounds to +0.0). Each pick's id comes from the key and its raw score
    from the one lane that holds it (a wave sum), in registers; the denominator is summed in pick order and the scores
    normalized, as the iterative argmax form does. Only rows with ``live`` are stored."""
    scores = tl.sigmoid(logits * MULT)
    biased = scores + bias
    b = biased.to(tl.int32, bitcast=True)
    k32 = tl.where(b < 0, b ^ 0x7FFFFFFF, b)
    key = (k32.to(tl.int64) << 32) | (255 - nn).to(tl.int64)
    sbits = scores.to(tl.int32, bitcast=True)
    slots = tl.arange(0, _TOPK_C)
    ids8 = tl.zeros((rows.shape[0], _TOPK_C), tl.int32)
    sc8 = tl.zeros((rows.shape[0], _TOPK_C), tl.float32)
    den = tl.zeros(rows.shape, tl.float32)
    for k in tl.static_range(_TOPK_C):
        kmax = tl.max(key, axis=1)
        hit = key == kmax[:, None]
        e = 255 - (kmax & 255).to(tl.int32)
        # the winner's score bits: one lane hits (the key holds the expert)
        s = tl.sum(tl.where(hit, sbits, 0), axis=1).to(tl.float32, bitcast=True)
        den += s
        ids8 = tl.where(slots[None, :] == k, e[:, None], ids8)
        sc8 = tl.where(slots[None, :] == k, s[:, None], sc8)
        key = tl.where(hit, -9223372036854775807 - 1, key)
    om = live[:, None] & (slots[None, :] >= 0)
    tl.store(OUT_IDS + rows[:, None] * _TOPK_C + slots[None, :], ids8, mask=om)
    tl.store(OUT_SC + rows[:, None] * _TOPK_C + slots[None, :], sc8 * (SCALE / (den[:, None] + 1e-15)), mask=om)


@triton.constexpr_function
def _router_tags(BM, MT):
    """Offset of the router's row tags: up to 32 rows the router units start on their own tag, stored after the BF16
    x copy and before the FP8 copy's row maximum; from 33 rows the pooler path is the longer one and a second wait in
    the boundary only delays it, so both read one tag."""
    return MT if BM <= 32 else 0


@triton.jit
def _route(q, m, mc, T, rank, buf, tag, failed, XQB, XBB, XTB, XSB, PPB, GA_PTRS, WQ, WSC, WR, BIAS, NORM_W, OUT_Y,
           OUT_IDS, OUT_SC, ERR, H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, NW: tl.constexpr,
           MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, MULT: tl.constexpr, SCALE: tl.constexpr, EPS: tl.constexpr,
           FAULT: tl.constexpr):
    """The route roles of the CTA at position ``q`` past this rank's reducers, after its boundary row: pooler units
    from q 64, router units from q 128, top-8 routing of rows 2 f, 2 f + 1 at q 128 + f, pre-expert norm of rows
    2 f, 2 f + 1 at q 192 + f (f < 32). The units read the boundary's x copies (local, uncached) once their row tags
    hold this call's tag, and push their results to every rank's gather buffer; the gather words start as 0xFFFFFFFF
    and the reader writes that back. Returns the CTA's failed flag."""
    P: tl.constexpr = _POOL_C
    PR: tl.constexpr = P // W  # pooled columns of this rank
    ER: tl.constexpr = _NE_C // W  # experts of this rank
    GAB: tl.constexpr = _MAX_TOKENS_C * P  # words of a gather buffer: [row][pooled pairs], [row][FP32 logit parts]
    jj = tl.arange(0, 32)
    # Pooler unit (column tile pn of this rank's PR columns, K split pk of 4): one FP32 accumulation over the split's
    # 2048 K in order (the bits of the joint FP8 kernel's BK 256 K-steps); splits 0-2 hand their FP32 partials to
    # split 3 through local words. Units run pk-major,
    # so a split-3 unit never waits on a unit of a later pass.
    PT: tl.constexpr = PR // 32
    PU: tl.constexpr = 4 * PT
    PS: tl.constexpr = min(PU, _UNIT_SLOTS)
    for p in tl.static_range(PU // PS):
        if (q >= 64) & (q < 64 + PS):
            u = q - 64 + p * PS
            pn = u % PT
            pk = u // PT
            PKC: tl.constexpr = 1024  # K per dot
            kc = tl.arange(0, PKC)
            wq = WQ + (pn * 32 + jj)[None, :].to(tl.int64) * H + pk * 2048 + kc[:, None]
            Wt = tl.tuple([])
            for c in tl.static_range(2048 // PKC):
                Wt += tl.tuple([tl.load(wq + c * PKC, cache_modifier=".cg")])
            tlx.amd_sched_barrier(0)
            failed = _wait_tags(XTB, 0, BM, T, tag, failed, ERR, MAX_SPINS, TIMEOUT)
            z = _opaque_zero()
            xs = tl.load(XSB + mc + z, cache_modifier=".cv")
            # FP8 x through buffer loads on offsets pinned to 16 contiguous bytes a lane (a plain load of an FP8 tile
            # that feeds a dot is split into byte loads)
            xqb = XQB.to(tl.pointer_type(tl.float8e4nv))
            xqo = tlx.require_layout((mc[:, None] * H + pk * 2048 + z + tl.arange(0, PKC)[None, :]).to(tl.int32),
                                     _vec_layout(BM * PKC, NW, 16))
            XC: tl.constexpr = min(16, BM * PKC // (64 * NW))
            xqm = tlx.require_layout((m[:, None] < T) & (tl.arange(0, PKC)[None, :] >= 0),
                                     _vec_layout(BM * PKC, NW, 16))
            pacc = tl.zeros((BM, 32), tl.float32)
            for c in tl.static_range(2048 // PKC):
                xv = tlx.buffer_load(xqb, xqo + c * PKC, mask=xqm, other=0.0, cache=".cv", contiguity=XC)
                pacc = tl.dot(tlx.release_layout(xv), Wt[c], pacc)
            PPS: tl.constexpr = _MAX_TOKENS_C * PR
            live = (m < T)[:, None] & (failed == 0)
            if pk < 3:
                pofs = m[:, None] * PR + pn * 32 + jj[None, :]
                tl.store(PPB + pk * PPS + pofs, _canon32(pacc.to(tl.int32, bitcast=True)), mask=live)
            else:
                cofs = (mc[:, None] * PR + pn * 32 + jj[None, :]).to(tl.int32)
                wrows = mc
                if FAULT == 4:  # test hook: rank 0's first split-3 unit waits for rows no unit writes (T < BM)
                    wrows = tl.where((rank == 0) & (u == 3 * PT), m, mc)
                wofs = tlx.require_layout((wrows[:, None] * PR + pn * 32 + jj[None, :]).to(tl.int32),
                                          _vec_layout(BM * 32, NW, 4))
                wsc = tl.load(WSC + pn * 32 + jj)
                tlx.amd_sched_barrier(0)
                v0, v1, v2, failed = _wait3(PPB, wofs, wofs + PPS, wofs + 2 * PPS, failed, ERR, MAX_SPINS, TIMEOUT)
                live = (m < T)[:, None] & (failed == 0)
                value = tlx.release_layout(v0).to(tl.float32, bitcast=True)
                value += tlx.release_layout(v1).to(tl.float32, bitcast=True)
                value += tlx.release_layout(v2).to(tl.float32, bitcast=True)
                value += pacc
                value = value * xs[:, None] * wsc[None, :]
                y0, y1 = tl.split(tl.reshape(value.to(tl.bfloat16), (BM, 16, 2)))
                words = _pack(y0, y1)
                ranks = tl.arange(0, W)
                gpeers = tl.multiple_of(tl.load(GA_PTRS + ranks).to(tl.pointer_type(tl.int32)), [16])
                j16 = tl.arange(0, 16)
                gofs = buf * GAB + m[:, None] * (P // 2) + rank * (PR // 2) + pn * 16 + j16[None, :]
                tl.store(gpeers[:, None, None] + gofs[None, :, :], tl.broadcast_to(words[None, :, :], (W, BM, 16)),
                         mask=tl.broadcast_to((m < T)[None, :, None] & (failed == 0), (W, BM, 16)))
                tl.store(PPB + cofs, tl.full((BM, 32), -1, tl.int32), mask=live)
                tl.store(PPB + cofs + PPS, tl.full((BM, 32), -1, tl.int32), mask=live)
                tl.store(PPB + cofs + 2 * PPS, tl.full((BM, 32), -1, tl.int32), mask=live)
    # Router unit (high or low BF16 half hl, K split sp of 4, 16 of this rank's experts, 16 rows): one FP32
    # accumulation over the split's 2048 K in order (the bits of the joint kernel's BK 128 router K-steps); its FP32
    # partial goes to every rank as is (the logit sums run there).
    EG: tl.constexpr = ER // 16
    RU: tl.constexpr = 8 * EG * (BM // 16)
    RS: tl.constexpr = min(RU, _UNIT_SLOTS)
    for p in tl.static_range(RU // RS):
        if (q >= 128) & (q < 128 + RS):
            v_ = q - 128 + p * RS
            hl = v_ % 2
            sp = (v_ // 2) % 4
            eg = (v_ // 8) % EG
            hf = v_ // (8 * EG)
            je = eg * 16 + tl.arange(0, 16)
            rr = hf * 16 + tl.arange(0, 16)
            rc = tl.minimum(rr, T - 1)
            RKC: tl.constexpr = 512  # K per dot
            kr = tl.arange(0, RKC)
            wrp = WR + (hl * _NE_C + rank * ER + je)[None, :].to(tl.int64) * H + sp * 2048 + kr[:, None]
            Wr = tl.tuple([])
            for c in tl.static_range(2048 // RKC):
                Wr += tl.tuple([tl.load(wrp + c * RKC, cache_modifier=".cg")])
            tlx.amd_sched_barrier(0)
            failed = _wait_tags(XTB + _router_tags(BM, _MAX_TOKENS_C), hf * 16, 16, T, tag, failed, ERR, MAX_SPINS,
                                TIMEOUT)
            z = _opaque_zero()
            xb = tl.multiple_of(XBB.to(tl.pointer_type(tl.bfloat16)) + z, 16) + rc[:, None] * H + sp * 2048 + tl.arange(
                0, RKC)[None, :]
            racc = tl.zeros((16, 16), tl.float32)
            for c in tl.static_range(2048 // RKC):
                racc = tl.dot(tl.load(xb + c * RKC, mask=(rr < T)[:, None], other=0.0, cache_modifier=".cv"), Wr[c],
                              racc)
            ranks = tl.arange(0, W)
            gpeers = tl.multiple_of(tl.load(GA_PTRS + ranks).to(tl.pointer_type(tl.int32)), [16])
            rofs = buf * GAB + _MAX_TOKENS_C * (P // 2) + rr[:, None] * (P // 2) + (
                hl * 4 + sp) * _NE_C + rank * ER + je[None, :]
            tl.store(gpeers[:, None, None] + rofs[None, :, :],
                     tl.broadcast_to(_canon32(racc.to(tl.int32, bitcast=True))[None, :, :], (W, 16, 16)),
                     mask=tl.broadcast_to((rr < T)[None, :, None] & (failed == 0), (W, 16, 16)))
    own_g = _peer(GA_PTRS, rank)
    # Pre-expert RMSNorm of the gathered pooled rows 2 f, 2 f + 1, in the joint epilogue's layout and order.
    f = q - 192
    if (f >= 0) & (f < 32) & (2 * f < T):
        NL2: tl.constexpr = _pair_rows_layout(NW)
        NW2: tl.constexpr = _pair_words_layout(NW)
        r2 = 2 * f + tl.arange(0, 2)
        r2c = tl.minimum(r2, T - 1)
        cw = tl.arange(0, P // 2)
        nbuf = buf
        if FAULT == 5:  # test hook: rank 0's first norm CTA waits in a buffer no rank writes; every input exists
            nbuf = tl.where((rank == 0) & (f == 0), (buf + 1) % _NUM_BUFFERS_C, buf)
        wofs = tlx.require_layout((nbuf * GAB + r2c[:, None] * (P // 2) + cw[None, :]).to(tl.int32), NW2)
        d = tlx.require_layout(tl.broadcast_to(tl.arange(0, P)[None, :], (2, P)), NL2)
        nw = tl.load(NORM_W + d).to(tl.float32)
        tlx.amd_sched_barrier(0)
        pw, failed = _poll(own_g, wofs, failed, ERR, MAX_SPINS, TIMEOUT, 4)
        plo, phi = _unpack(pw)
        full = tlx.require_layout(tl.reshape(tl.join(plo, phi), (2, P)), NL2)
        rstd = tl.rsqrt(tl.sum(_sq(full), axis=1) / P + EPS)
        yv = full * rstd[:, None] * nw
        ry = tlx.require_layout(tl.broadcast_to(r2[:, None], (2, P)), NL2)
        tl.store(OUT_Y + ry * P + d, yv, mask=(ry < T) & (failed == 0))
        tl.store(own_g + wofs, tl.full((2, P // 2), -1, tl.int32), mask=failed == 0)
    # Top-8 routing of rows 2 f, 2 f + 1 (one wave a row, the other waves idle): logit = high sum + low sum, each the
    # joint epilogue's (s0 + s2) + (s1 + s3) of the K-split parts.
    f = q - 128
    if (f >= 0) & (f < 32) & (2 * f < T):
        GL: tl.constexpr = _group_layout(NW)
        wr = tl.arange(0, NW)
        r8 = tl.where(wr < 2, 2 * f + wr, 1 << 20)
        r8c = tl.minimum(r8, T - 1)
        nn = tlx.require_layout(tl.broadcast_to(tl.arange(0, _NE_C)[None, :], (NW, _NE_C)), GL)
        ee = tl.arange(0, _NE_C)
        gbuf = buf
        if FAULT == 3:  # test hook: rank 0's first top-8 CTA waits in a buffer no rank writes; every input exists
            gbuf = tl.where((rank == 0) & (f == 0), (buf + 1) % _NUM_BUFFERS_C, buf)
        rb = tlx.require_layout(
            (gbuf * GAB + _MAX_TOKENS_C * (P // 2) + r8c[:, None] * (P // 2) + ee[None, :]).to(tl.int32), GL)
        rlive = tlx.require_layout(tl.broadcast_to((r8 < T)[:, None], (NW, _NE_C)), GL)
        bias = tl.load(BIAS + nn)  # before the wait: a cold load after it is a memory round trip on the path
        tlx.amd_sched_barrier(0)
        w0, w1, w2, w3, w4, w5, w6, w7, failed = _wait8(own_g, rb, _NE_C, rlive, failed, ERR, MAX_SPINS, TIMEOUT)
        k0 = w0.to(tl.float32, bitcast=True)
        k1 = w1.to(tl.float32, bitcast=True)
        k2 = w2.to(tl.float32, bitcast=True)
        k3 = w3.to(tl.float32, bitcast=True)
        k4 = w4.to(tl.float32, bitcast=True)
        k5 = w5.to(tl.float32, bitcast=True)
        k6 = w6.to(tl.float32, bitcast=True)
        k7 = w7.to(tl.float32, bitcast=True)
        logits = ((k0 + k2) + (k1 + k3)) + ((k4 + k6) + (k5 + k7))
        _top8(logits, nn, r8, (r8 < T) & (failed == 0), bias, OUT_IDS, OUT_SC, MULT, SCALE)
        for kd in tl.static_range(8):
            tl.store(own_g + rb + kd * _NE_C, tl.full((NW, _NE_C), -1, tl.int32), mask=rlive & (failed == 0))
    return failed


# T and the rank stay runtime values (no specialization on 1 or multiples of 16): one binary per variant for every rank
# and row count.
@triton.jit(do_not_specialize=["T", "rank"])
def _kernel(X, WO, STREAM, POST_W, PRE_W, ALPHA, BETA, OUT_X, OUT_STREAM, OUT_FP8, OUT_SCALE, RS_PTRS, AG_PTRS,
            ERR_PTRS, ERR, CNT, T, rank, post_eps, pre_eps, H: tl.constexpr, K: tl.constexpr, W: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, POST_INPUT_SCALE: tl.constexpr, GATE: tl.constexpr,
            GATE_PER_CHANNEL: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr, HAS_PRE_WEIGHT: tl.constexpr,
            PRE_NORM_BF16: tl.constexpr, HAS_FP8: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr,
            TRAP: tl.constexpr, NW: tl.constexpr, FAULT: tl.constexpr, XQB=None, XBB=None, XTB=None, XSB=None, PPB=None,
            GA_PTRS=None, WQ=None, WSC=None, WR=None, BIAS=None, NORM_W=None, OUT_Y=None, OUT_IDS=None, OUT_SC=None,
            ROUTE: tl.constexpr = False, MULT: tl.constexpr = 1.0, SCALE: tl.constexpr = 1.0, EPS: tl.constexpr = 1e-5):
    pid = tl.program_id(0)
    G: tl.constexpr = H // BN
    PER: tl.constexpr = G // W  # column blocks a rank owns
    HR2: tl.constexpr = H // W // 2  # words (BF16 pairs) of the columns a rank owns
    H2: tl.constexpr = H // 2
    RSB: tl.constexpr = W * _MAX_TOKENS_C * HR2  # words of one reduce-scatter buffer
    AGB: tl.constexpr = _MAX_TOKENS_C * H2  # of one all-gather buffer
    cnt = tl.load(CNT + pid)
    buf = cnt % _NUM_BUFFERS_C
    owner = pid // PER
    # Boundary rows go to the CTAs past this rank's reducers, so a CTA never waits on itself.
    brow = (pid - (rank + 1) * PER + G) % G
    if ROUTE:
        q = brow  # role position past the CTAs that reduce
        tag = cnt + 1  # this call's x tag (local buffers: kernels on one device never overlap)

    # 1. Partial of columns [BN pid, BN pid + BN): all rows, K in order, one rounding.
    m = tl.arange(0, BM)
    mc = tl.minimum(m, T - 1)
    n = pid * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    Bt = tl.tuple([])
    At = tl.tuple([])
    for c in tl.static_range(K // BK):
        Bt += tl.tuple([tl.load(WO + n[None, :].to(tl.int64) * K + c * BK + kk[:, None])])
    for c in tl.static_range(K // BK):
        At += tl.tuple([tl.load(X + mc[:, None] * K + c * BK + kk[None, :])])
    acc = tl.zeros((BM, BN), tl.float32)
    for c in tl.static_range(K // BK):
        acc = tl.dot(At[c], Bt[c], acc)
    # After the operand loads: the error word's read waits for them, which the GEMM does anyway.
    failed = comm.entry_failed(ERR, NW)
    if failed == 0:
        p0, p1 = tl.split(tl.reshape(acc.to(tl.bfloat16), (BM, BN // 2, 2)))
        part = _pack(p0, p1)
        # 2a. To the owner's reduce-scatter buffer: words [rank][row][(column - owner's first column) / 2].
        c0 = (pid % PER) * (BN // 2)
        lc = c0 + tl.arange(0, BN // 2)
        dst = _peer(RS_PTRS, owner)
        live_rows = m < T
        if FAULT == 1:  # test hook: rank 0's CTA 0 drops its partial
            live_rows = live_rows & ((rank != 0) | (pid != 0))
        tl.store(dst + buf * RSB + rank * (_MAX_TOKENS_C * HR2) + m[:, None] * HR2 + lc[None, :], part,
                 mask=live_rows[:, None])

        # 2b. Row group g of column block jb of this rank (RG groups of BM / RG rows): the W partials summed in rank
        # order, pushed to every rank. Group 0 runs on the block's own CTA, group g on the CTA g * PER past it (a
        # boundary or route CTA, which reduces before its own waits). With one group the owner's CTA pid reduces.
        RG: tl.constexpr = _reduce_groups(BM, W)
        BMR: tl.constexpr = BM // RG
        if RG == 1:
            rg = 0
            jb = pid
            reduces = owner == rank
        else:
            rpos = (pid - rank * PER + G) % G
            rg = rpos // PER
            jb = rank * PER + rpos % PER
            reduces = (rg < RG) & (rg * BMR < T)
            c0 = (jb % PER) * (BN // 2)
        if reduces:
            BMN: tl.constexpr = BMR * BN // 2
            lay: tl.constexpr = _lane_layout(W, BMN, NW)
            VW: tl.constexpr = _lane_vec(BMN, NW)
            f = tl.arange(0, BMN)
            fr = rg * BMR + f // (BN // 2)
            frc = tl.minimum(fr, T - 1)
            src = tl.arange(0, W)
            rbuf = buf
            if FAULT == 2:  # test hook: rank 0's CTA 0 waits in a buffer no rank writes; every partial exists
                rbuf = tl.where((rank == 0) & (pid == 0), (buf + 1) % _NUM_BUFFERS_C, buf)
            offs = tlx.require_layout((rbuf * RSB + src[:, None] * (_MAX_TOKENS_C * HR2) +
                                       (frc * HR2 + c0 + f % (BN // 2))[None, :]).to(tl.int32), lay)
            own = _peer(RS_PTRS, rank)
            v, failed = _poll(own, offs, failed, ERR, MAX_SPINS, TIMEOUT, VW)
            lo, hi = _unpack(v)
            red = _pack(tl.sum(lo, axis=0).to(tl.bfloat16), tl.sum(hi, axis=0).to(tl.bfloat16))
            live = tlx.require_layout((fr < T)[None, :] & (src[:, None] >= 0) & (failed == 0), lay)
            peers = tl.multiple_of(tl.load(AG_PTRS + src).to(tl.pointer_type(tl.int32)), [16])
            gofs = tlx.require_layout(
                buf * AGB + (fr * H2 + jb * (BN // 2) + f % (BN // 2))[None, :] + src[:, None] * 0, lay)
            tl.store(peers[:, None] + gofs, tl.broadcast_to(red[None, :], (W, BMN)), mask=live)
            tl.store(own + offs, tl.full((W, BMN), -1, tl.int32), mask=live)

        # 3. Boundary of row ``brow``: its static operands first, then its all-reduced row.
        if brow < T:
            L: tl.constexpr = _row_layout(H, NW)
            L2: tl.constexpr = _row_layout(H2, NW)
            offs = tlx.require_layout(tl.arange(0, H), L)
            row = brow.to(tl.int64)
            stream = tl.load(STREAM + row * H + offs)
            if GATE:
                if GATE_PER_CHANNEL:
                    alpha = tl.load(ALPHA + offs).to(tl.float32)
                    beta = tl.load(BETA + offs).to(tl.float32)
                else:
                    alpha = tl.load(ALPHA).to(tl.float32)
                    beta = tl.load(BETA).to(tl.float32)
            if HAS_PRE_WEIGHT:
                pre_weight = tl.load(PRE_W + offs).to(tl.float32)
            if HAS_POST_WEIGHT:
                post_weight = tl.load(POST_W + offs).to(tl.float32)
            tlx.amd_sched_barrier(0)
            own_ag = _peer(AG_PTRS, rank)
            aoffs = (buf * AGB + row * H2).to(tl.int32) + tlx.require_layout(tl.arange(0, H2), L2)
            words, failed = _poll(own_ag, aoffs, failed, ERR, MAX_SPINS, TIMEOUT, H2 // (64 * NW))
            blo, bhi = _unpack(words)
            branch = tlx.require_layout(tl.reshape(tl.join(blo, bhi), (H, )), L)
            if POST_INPUT_SCALE:
                post_input = branch
                if HAS_POST_WEIGHT:
                    post_input = (post_input * post_weight).to(tl.bfloat16).to(tl.float32)
                post_rstd = tl.rsqrt(tl.sum(_sq(post_input)) / H + post_eps)
                normed_branch = post_input * post_rstd
            else:
                post_rstd = tl.rsqrt(tl.sum(_sq(branch)) / H + post_eps)
                normed_branch = branch * post_rstd
                if HAS_POST_WEIGHT:
                    normed_branch = normed_branch * post_weight
            normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)
            if GATE:
                new_stream = tl.fma(alpha, stream, beta * normed_branch)
            else:
                new_stream = stream + normed_branch
            pre_input = new_stream
            if PRE_NORM_BF16:
                pre_input = pre_input.to(tl.bfloat16).to(tl.float32)
            pre_rstd = tl.rsqrt(tl.sum(_sq(pre_input)) / H + pre_eps)
            normed = pre_input * pre_rstd
            if HAS_PRE_WEIGHT:
                normed = normed * pre_weight
            if PRE_NORM_BF16:
                normed = normed.to(tl.bfloat16).to(tl.float32)
            # A branch, not a store mask: a scalar mask on these stores costs about 1 us per call.
            if failed == 0:
                if ROUTE:
                    # The route's x copies (FP8 for the pooler, BF16 for the router) and the row's tag first, so the
                    # wait before the tag waits only for them.
                    tl.store(XBB.to(tl.pointer_type(tl.bfloat16)) + row * H + offs, normed.to(tl.bfloat16))
                    if _router_tags(BM, _MAX_TOKENS_C) != 0:
                        _stores_done(brow)
                        tl.debug_barrier()
                        tl.store(XTB + _router_tags(BM, _MAX_TOKENS_C) + row, tag)
                    scale = tl.maximum(tl.max(tl.abs(normed)), 1e-20) / 448.0
                    qx = (normed / scale).to(tl.float8e4nv)
                    tl.store(XQB.to(tl.pointer_type(tl.float8e4nv)) + row * H + offs, qx)
                    tl.store(XSB + row, scale)
                    _stores_done(brow)
                    tl.debug_barrier()
                    tl.store(XTB + row, tag)
                    tl.store(OUT_STREAM + row * H + offs, new_stream)
                    tl.store(OUT_X + row * H + offs, normed)
                    if HAS_FP8:
                        tl.store(OUT_FP8 + row * H + offs, qx)
                        tl.store(OUT_SCALE + row, scale)
                else:
                    tl.store(OUT_STREAM + row * H + offs, new_stream)
                    tl.store(OUT_X + row * H + offs, normed)
                    if HAS_FP8:
                        scale = tl.maximum(tl.max(tl.abs(normed)), 1e-20) / 448.0
                        tl.store(OUT_FP8 + row * H + offs, (normed / scale).to(tl.float8e4nv))
                        tl.store(OUT_SCALE + row, scale)
                tl.store(own_ag + aoffs, tl.full((H2, ), -1, tl.int32))
        if ROUTE:
            failed = _route(q, m, mc, T, rank, buf, tag, failed, XQB, XBB, XTB, XSB, PPB, GA_PTRS, WQ, WSC, WR, BIAS,
                            NORM_W, OUT_Y, OUT_IDS, OUT_SC, ERR, H, W, BM, NW, MAX_SPINS, TIMEOUT, MULT, SCALE, EPS,
                            FAULT)
    tl.store(CNT + pid, cnt + 1)
    if failed != 0:
        comm.raise_err(ERR_PTRS, 1, W)
        if TRAP:  # the kernel's only trap: a conditional trap before the work slows the code after it
            comm.trap()


class Workspace:
    """Uncached peer-mapped buffers of ``mm_all_reduce_norm_residual_norm`` for one process group: reduce-scatter
    ([buffer][source rank][row][H / W] BF16) and all-gather ([buffer][row][H] BF16) receive buffers, both starting
    empty, and one error word per rank; plus the per-CTA int64 call counters. With ``route`` also the gather buffers of
    the route ([buffer][row][pooled BF16 pairs], then [buffer][row][FP32 logit parts]) and local buffers: the
    boundary's x copies, their int64 row tags and FP32 row scales, and the pooler's split-K partials. Calls must not
    overlap. Setup, ``reset`` and ``close`` are collective."""

    def __init__(self, H: int, group=None, route: bool = False):
        import torch.distributed as dist

        self.group = group or dist.group.WORLD
        self.world = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.H = H
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._hip = _hip()
        self._owned, self._opened, self._sizes = [], [], []
        self.closed = False
        local = error = None
        try:
            if not any(mm_all_reduce_norm_residual_norm_accepts(1, H, K, self.world, route) for K in (512, 1024)):
                raise InvalidInput(f"mm_all_reduce_norm_residual_norm workspace: H = {H} (route: {route}) with world "
                                   f"{self.world} is outside the op's envelope")
            rs = self._alloc(NUM_BUFFERS * MAX_TOKENS * H * 2, 0xFF)
            ag = self._alloc(NUM_BUFFERS * MAX_TOKENS * H * 2, 0xFF)
            err = self._alloc(64, 0)
            self.err = comm._device_bytes(err, 4, self.device).view(torch.int32)
            self.cnt = torch.zeros(H // BLOCK_N, dtype=torch.int64, device=self.device)
            self.route = route
            peer = [rs, ag, err]
            if route:
                peer.append(self._alloc(NUM_BUFFERS * MAX_TOKENS * POOL * 4, 0xFF))
                self.xq = self._local(MAX_TOKENS * H, torch.int32)  # FP8 x
                self.xb = self._local(MAX_TOKENS * H * 2, torch.int32)  # BF16 x
                self.xt = self._local(2 * MAX_TOKENS * 8, torch.int64)  # row tags: FP8 copy, then BF16 copy
                self.xs = self._local(MAX_TOKENS * 4, torch.float32)  # row scales
                self.pp = self._local(3 * MAX_TOKENS * (POOL // self.world) * 4, torch.int32)  # FP32 split partials
            _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            local = tuple(self._ipc(p) for p in peer)
        except Exception as exc:  # every rank learns of it below, so none waits for the others' handles
            error = exc
        handles = self._agree(local, error)
        try:
            self.rs_ptrs = self._open(rs, [h[0] for h in handles])
            self.ag_ptrs = self._open(ag, [h[1] for h in handles])
            self.err_ptrs = self._open(err, [h[2] for h in handles])
            if route:
                self.ga_ptrs = self._open(peer[3], [h[3] for h in handles])
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            error = exc
        self._agree(True, error)
        dist.barrier(self.group)

    def _agree(self, value, error):
        """Every rank's ``value``; when setup failed on any rank, every rank frees its buffers and raises."""
        import torch.distributed as dist

        gathered = [None] * self.world
        dist.all_gather_object(gathered, None if error is not None else value, group=self.group)
        failed = [rank for rank, item in enumerate(gathered) if item is None]
        if failed:
            self._free()
            if error is not None:
                raise error
            raise RuntimeError(f"mm_all_reduce_norm_residual_norm workspace: setup failed on rank(s) {failed}")
        return gathered

    def _free(self):
        for ptr in self._opened:
            self._hip.hipIpcCloseMemHandle(ctypes.c_void_p(ptr))
        for ptr in self._owned:
            self._hip.hipFree(ctypes.c_void_p(ptr))
        self._opened, self._owned, self._sizes = [], [], []
        self.closed = True

    def _alloc(self, nbytes, fill):
        ptr = ctypes.c_void_p()
        _check(
            self._hip.hipExtMallocWithFlags(ctypes.byref(ptr), ctypes.c_size_t(nbytes),
                                            ctypes.c_uint(_HIP_DEVICE_MALLOC_UNCACHED)), "hipExtMallocWithFlags")
        self._owned.append(ptr.value)
        self._sizes.append((ptr.value, nbytes, fill))
        _check(self._hip.hipMemset(ptr, fill, ctypes.c_size_t(nbytes)), "hipMemset")
        return ptr.value

    def _local(self, nbytes, dtype):
        return comm._device_bytes(self._alloc(nbytes, 0xFF), nbytes, self.device).view(dtype)

    def _ipc(self, ptr):
        handle = _IpcHandle()
        _check(self._hip.hipIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(ptr)), "hipIpcGetMemHandle")
        return bytes(handle)

    def _open(self, ptr, handles):
        ptrs = []
        for peer, raw in enumerate(handles):
            if peer == self.rank:
                ptrs.append(ptr)
                continue
            mapped = ctypes.c_void_p()
            _check(
                self._hip.hipIpcOpenMemHandle(ctypes.byref(mapped), _IpcHandle.from_buffer_copy(raw),
                                              ctypes.c_uint(_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)),
                "hipIpcOpenMemHandle")
            self._opened.append(mapped.value)
            ptrs.append(mapped.value)
        return torch.tensor(ptrs, device=self.device, dtype=torch.int64)

    def reset(self):
        """After a failed call (``err`` set): empty every buffer, clear the counters and the error words. Collective:
        every rank's calls have finished (and their late stores landed) before any rank clears."""
        import torch.distributed as dist

        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        for ptr, nbytes, fill in self._sizes:
            _check(self._hip.hipMemset(ctypes.c_void_p(ptr), fill, ctypes.c_size_t(nbytes)), "hipMemset")
        self.cnt.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def close(self):
        import torch.distributed as dist

        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()


def _num_cus(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


_LDS_PER_CU = 160 * 1024
_VGPRS_PER_SIMD_LANE = 512
_VGPR_GRANULE = 8
_WAVES_PER_SIMD = 8
_SIMDS_PER_CU = 4


def wave_vgprs(compiled):
    """VGPRs one wave of ``compiled`` allocates. Architectural and accumulation registers (AGPRs) share one file of 512
    per lane, the AGPRs after the 4-aligned ``accum_offset``, allocated in granules of 8. Takes the largest count the
    code object reports."""
    asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""

    def field(name):
        m = re.search(rf"\.{name}:?\s+(\d+)", asm)
        return int(m.group(1)) if m else 0

    total = max(compiled.n_regs, field("vgpr_count"), field("amdhsa_next_free_vgpr"),
                field("amdhsa_accum_offset") + field("agpr_count"))
    return triton.cdiv(max(total, 1), _VGPR_GRANULE) * _VGPR_GRANULE


def resident_ctas(compiled, device):
    """CTAs of ``compiled`` that the device keeps resident at once: per CU, the LDS bound and the VGPR bound (one SIMD
    runs ``512 // wave_vgprs`` waves, at most 8; a CTA's waves spread over the 4 SIMDs)."""
    lds = compiled.metadata.shared
    by_lds = _LDS_PER_CU // lds if lds else 1 << 20
    by_vgpr = min(_VGPRS_PER_SIMD_LANE // wave_vgprs(compiled), _WAVES_PER_SIMD) * _SIMDS_PER_CU // NUM_WARPS
    return min(by_lds, by_vgpr) * _num_cus(device)


_checked = {}


def _tensor(t):
    return isinstance(t, torch.Tensor)


FAULTS = (0, 1, 2, 3, 4, 5)  # test hooks, see mm_all_reduce_norm_residual_norm

_ROUTE_KEYS = frozenset({"pooler_fp8", "router", "bias", "norm_weight", "multiplier", "scale", "eps"})


def route_tensors(name, route, H, device):
    """Validate the ``route=`` operands (InvalidInput); returns their tensors."""
    if not isinstance(route, dict) or set(route) != _ROUTE_KEYS:
        raise InvalidInput(f"{name} expects route as a dict of {sorted(_ROUTE_KEYS)}")
    pooler = route["pooler_fp8"]
    if not isinstance(pooler, (tuple, list)) or len(pooler) != 2:
        raise InvalidInput(f"{name} expects route['pooler_fp8'] = (FP8 weight, FP32 channel scales)")
    wq, wsc = pooler
    for what, t, shape, dtypes in (("pooler FP8 weight", wq, (POOL, H), (torch.float8_e4m3fn, )),
                                   ("pooler channel scales", wsc, (POOL, ), (torch.float32, )),
                                   ("router", route["router"], (2 * NUM_EXPERTS, H),
                                    (torch.bfloat16, )), ("bias", route["bias"], (NUM_EXPERTS, ), (torch.float32, )),
                                   ("norm_weight", route["norm_weight"], (POOL, ), (torch.bfloat16, torch.float32))):
        if (not _tensor(t) or tuple(t.shape) != shape or t.dtype not in dtypes or not t.is_contiguous()
                or t.device != device):
            raise InvalidInput(f"{name} expects a contiguous {'/'.join(str(d) for d in dtypes)} route {what} of shape "
                               f"{shape} on {device}")
    numbers = [route[k] for k in ("multiplier", "scale", "eps")]
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in numbers)
            or not route["eps"] > 0):
        raise InvalidInput(f"{name} expects route multiplier, scale and eps (> 0) as finite Python numbers")
    return (wq, wsc, route["router"], route["bias"], route["norm_weight"])


def _validate(x, weight, stream, workspace, post_weight, pre_weight, alpha, beta, fp8_out, out, new_stream, out_fp8,
              out_scale, timeout_s, max_spins, fault, route):
    """The launch's preconditions, as InvalidInput / UnsupportedBackward (they hold under ``python -O`` too)."""
    name = "mm_all_reduce_norm_residual_norm"
    if getattr(workspace, "closed", True) or not hasattr(workspace, "err_ptrs"):
        raise InvalidInput(f"{name} expects an open workspace")
    if not all(_tensor(t) for t in (x, weight, stream)):
        raise InvalidInput(f"{name} expects tensors x, weight and stream")
    if (x.ndim != 2 or weight.ndim != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or weight.shape[1] != x.shape[1]):
        raise InvalidInput(f"{name} expects BF16 x (T, K) and weight (H, K)")
    T, K = x.shape
    H = weight.shape[0]
    if not mm_all_reduce_norm_residual_norm_accepts(T, H, K, workspace.world, route is not None):
        raise InvalidInput(f"{name} covers 1-64 rows, (H, K) in (4096, 512), (4096, 1024), (8192, 1024) (route: "
                           f"(8192, 1024)) and world 2, 4 or 8; got T = {T}, H = {H}, K = {K}, world {workspace.world}")
    if H != workspace.H or stream.shape != (T, H) or stream.dtype != torch.float32:
        raise InvalidInput(f"{name} expects an FP32 stream ({T}, {H}) and a workspace of width {H}")
    tensors = [x, weight, stream]
    for t, shape, dtypes in ((post_weight, (H, ), (torch.bfloat16, )), (pre_weight, (H, ), (torch.bfloat16, )),
                             (out, (T, H), (torch.bfloat16, )), (new_stream, (T, H), (torch.float32, )),
                             (out_fp8, (T, H), (torch.float8_e4m3fn, )), (out_scale, (T, ), (torch.float32, ))):
        if t is not None:
            if not _tensor(t) or t.shape != shape or t.dtype not in dtypes:
                raise InvalidInput(f"{name} expects BF16 weights ({H},), BF16 out, FP32 new_stream ({T}, {H}), FP8 "
                                   f"out_fp8 ({T}, {H}) and FP32 out_scale ({T},)")
            tensors.append(t)
    if not fp8_out and (out_fp8 is not None or out_scale is not None):
        raise InvalidInput(f"{name}: out_fp8 and out_scale need fp8_out=True")
    if (alpha is None) != (beta is None) or (alpha is not None and not all(
            _tensor(g) and g.dtype == torch.float32 and g.shape in ((1, ), (H, )) and g.shape == alpha.shape
            for g in (alpha, beta))):
        raise InvalidInput(f"{name} expects alpha and beta both None, or both FP32 of shape (1,) or ({H},)")
    tensors += [g for g in (alpha, beta) if g is not None]
    if x.device.type != "cuda" or any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise InvalidInput(f"{name} expects contiguous tensors on one GPU")
    if x.device != getattr(workspace, "device", None):
        raise InvalidInput(f"{name} expects tensors on the workspace's device")
    if route is not None:
        if not fp8_out or not getattr(workspace, "route", False):
            raise InvalidInput(f"{name}: route needs fp8_out=True and a workspace made with route=True")
        tensors += route_tensors(name, route, H, x.device)
    # Alignment selects the binary and can differ between ranks, so it is part of the contract: one binary a variant.
    if any(t.data_ptr() % 16 for t in tensors):
        raise InvalidInput(f"{name} expects 16-byte-aligned tensors")
    if (timeout_s is not None and not 0 < timeout_s < float("inf")) or not 1 <= max_spins < 1 << 31:
        raise InvalidInput(f"{name} expects a finite positive timeout_s or None and 1 <= max_spins < 2^31")
    if fault not in FAULTS:
        raise InvalidInput(f"{name} expects fault in {FAULTS}")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise UnsupportedBackward(f"{name} does not support backward")
    return T, K, H


def mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, post_weight=None, post_norm_input_scale=False,
                                     pre_weight=None, alpha=None, beta=None, post_eps=1e-6, pre_eps=1e-6,
                                     pre_norm_bf16=False, fp8_out=False, out=None, new_stream=None, out_fp8=None,
                                     out_scale=None, timeout_s=comm.TIMEOUT_S, trap=True, route=None, max_spins=None,
                                     fault=0):
    """``x`` [T, K] BF16 (this rank's input columns), ``weight`` [H, K] BF16 (this rank's projection input columns),
    ``stream`` [T, H] FP32 -> (out [T, H] BF16, new stream [T, H] FP32, FP8 copy [T, H] e4m3 or None, scales [T] FP32
    or None) on every rank; with ``route`` (a dict of ``pooler_fp8`` = (FP8 [POOL, H], FP32 channel scales [POOL]),
    ``router`` = BF16 high / low rows [2 NUM_EXPERTS, H], ``bias`` FP32 [NUM_EXPERTS], ``norm_weight`` [POOL],
    ``multiplier``, ``scale``, ``eps``; needs ``fp8_out`` and a route workspace) also (expert input [T, POOL] BF16,
    top-8 scores [T, 8] FP32, ids [T, 8] int32). ``timeout_s`` (seconds, or None for the ``max_spins`` poll bound
    alone) bounds every wait, counted from its 64th poll; with ``trap`` a call that gives up traps (every process
    aborts), else the caller checks ``workspace.err`` and calls ``workspace.reset()``. ``fault`` is a test hook: 1 drops
    rank 0's first partial, 2 makes rank 0's first reducer wait in a buffer no rank writes while every input exists, 3
    and 5 the same for rank 0's first top-8 and first norm CTA of a route, 4 makes rank 0's first pooler split-3 unit
    wait for rows that no unit writes (needs T < 32 or 33 <= T < 64)."""
    if max_spins is None:
        max_spins = comm.max_spins(timeout_s)
    T, K, H = _validate(x, weight, stream, workspace, post_weight, pre_weight, alpha, beta, fp8_out, out, new_stream,
                        out_fp8, out_scale, timeout_s, max_spins, fault, route)
    dev = x.device
    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev) if out is None else out
    new_stream = torch.empty((T, H), dtype=torch.float32, device=dev) if new_stream is None else new_stream
    if fp8_out:
        out_fp8 = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=dev) if out_fp8 is None else out_fp8
        out_scale = torch.empty((T, ), dtype=torch.float32, device=dev) if out_scale is None else out_scale
    G = H // BLOCK_N
    ws = workspace
    args = (x, weight, stream, post_weight if post_weight is not None else stream,
            pre_weight if pre_weight is not None else stream, alpha if alpha is not None else stream,
            beta if beta is not None else stream, out, new_stream, out_fp8 if fp8_out else stream,
            out_scale if fp8_out else stream, ws.rs_ptrs, ws.ag_ptrs, ws.err_ptrs, ws.err, ws.cnt, T, ws.rank,
            float(post_eps), float(pre_eps))
    rmeta = {}
    if route is not None:
        wq, wsc = route["pooler_fp8"]
        pr = POOL // ws.world
        r = ws.rank
        expert_input = torch.empty((T, POOL), dtype=torch.bfloat16, device=dev)
        ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
        scores = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
        rmeta = dict(XQB=ws.xq, XBB=ws.xb, XTB=ws.xt, XSB=ws.xs, PPB=ws.pp, GA_PTRS=ws.ga_ptrs,
                     WQ=wq[r * pr:(r + 1) * pr], WSC=wsc[r * pr:(r + 1) * pr], WR=route["router"], BIAS=route["bias"],
                     NORM_W=route["norm_weight"], OUT_Y=expert_input, OUT_IDS=ids, OUT_SC=scores, ROUTE=True,
                     MULT=float(route["multiplier"]), SCALE=float(route["scale"]), EPS=float(route["eps"]))
    meta = dict(H=H, K=K, W=ws.world, BM=32 if T <= 32 else 64, BN=BLOCK_N, BK=min(K, BLOCK_K),
                POST_INPUT_SCALE=bool(post_norm_input_scale), GATE=alpha is not None, GATE_PER_CHANNEL=alpha is not None
                and alpha.numel() == H, HAS_POST_WEIGHT=post_weight is not None, HAS_PRE_WEIGHT=pre_weight is not None,
                PRE_NORM_BF16=bool(pre_norm_bf16), HAS_FP8=bool(fp8_out), MAX_SPINS=int(max_spins),
                TIMEOUT=comm.timeout_ticks(timeout_s), TRAP=bool(trap), NW=NUM_WARPS, FAULT=int(fault),
                num_warps=NUM_WARPS, num_stages=1, matrix_instr_nonkdim=16, **rmeta)
    # The residency is a property of the binary, which depends on the tensors' alignment too.
    aligned = tuple(t.data_ptr() % 16 == 0 for t in args if _tensor(t))
    key = (dev, G, aligned, comm.meta_key(meta))
    if key not in _checked:
        # Every CTA waits on others: a grid the device cannot hold at once would deadlock, so refuse it.
        compiled = _kernel.warmup(*args, grid=(G, ), **meta)
        compiled._init_handles()
        resident = resident_ctas(compiled, dev)
        if G > resident:
            raise InvalidInput(f"mm_all_reduce_norm_residual_norm: {G} CTAs exceed the {resident} co-resident CTAs")
        _checked[key] = resident
    comm.barrier_first_launch(_kernel, args, (G, ), meta, ws.group)
    _kernel[(G, )](*args, **meta)
    outs = (out, new_stream, (out_fp8 if fp8_out else None), (out_scale if fp8_out else None))
    if route is not None:
        return outs + (expert_input, scores, ids)
    return outs
