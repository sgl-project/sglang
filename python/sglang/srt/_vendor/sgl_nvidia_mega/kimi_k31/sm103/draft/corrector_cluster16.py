# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The Domino transformer corrector's rollout on one 16-CTA (non-portable) cluster per
request, its weights streamed into shared memory ahead of use.

R4-F's 8-CTA rollout (``corrector_cluster.py``) is bound by moving weights: every slot
re-reads ~0.75 MB per CTA from L2 with register loads (~50-90 GB/s per SM), and those
loads sit on the critical path of each phase. Here:

* the slot's work is split over 16 CTAs, halving each CTA's bytes per phase;
* each CTA streams the weights it will read, in the order it reads them, into an
  8-page (8 KB) shared-memory ring with TMA bulk copies (``cp.async.bulk``, one
  mbarrier per page); the copies run up to eight pages ahead of the phase reading
  them, behind the exchanges and the latency-bound attention;
* each slot's other inputs (hidden query and part, the pool's base scores, noise and
  candidate ids) are copied into shared memory once at entry;
* the exchanges are DSMEM stores that complete on the receiver's mbarrier
  (``st.async``, two alternating barriers): a CTA waits for exactly the bytes it needs
  instead of a cluster barrier.

v15 (SOL tier B L5): one exchange fewer per slot (the pool statistics carry each CTA's draw
candidate, so the sampled draw needs no second exchange; the cluster re-evaluates the 16
candidates with the per-candidate q / noise expressions); the cluster reductions after it
run lane-parallel in every warp; the softmax max is max(score) / T; the cross query runs as
one pass over its two column groups; the pool rows are prefetched into L2 before they are
gathered. Outputs are bitwise those of v14's kernel.

v16 (R13, slot 0): a helper warp (warp 9) owns the entry work, so the producer's page stream
never stops: the pool-row gather (the producer waits for it only before slot 0's first pool
page) and the context window, which arrives as six bulk copies (each context CTA's keys and
values of a layer are one 16 KB slab of ``ClusterRollout.restage_context``'s layout, staged
on the draft graph's forked stream; the window half's cos / sin tables, 16 KB each). A key
row's and a cos / sin row's 16 B chunks are XOR-swizzled by row % 8, so the key rotation's
row-per-lane reads are bank-conflict-free (they were 8-way conflicts: ~3 us of slot 0). The
anchor's token row is read before the entry inputs land. Outputs are bitwise v14's.

Lane maps and numerics: every projection column keeps R4-F's lanes, chunk order, FMA
chains and butterfly, so the token stream, the history keys / values, the context
attention (CTAs 0-7: head c // 2, window half c % 2, as R4-F), the corrector
output and the pool scores are bitwise R4-F's. The pool's softmax normalizer sums 16
per-CTA partials instead of 8 (FP32 order), so ``q`` differs from R4-F's by a uniform
factor within a few ULP; the greedy choice and the sampled draw (an argmax of
``q / noise``) are unchanged except at exact ties.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import dynamic_fake, fake, stream, to_cute
from ..k3.common.primitives import (
    alloc,
    at,
    bits_float,
    pack_pair,
    copy_g2s,
    launch,
    load_bf16x8,
    load_f32x4,
    load_vector,
    prefetch_bytes,
    push_float,
    shared_address,
    store_words,
    unpack_bf16,
    wait,
    warp_sum,
)
from ..k3.common.primitives import asm
from .corrector_cluster import NEG, TINY, _globaltimer, bf, silu, smem_f32x4


@asm()
def fence_proxy_async_global():
    """Order this thread's generic-proxy global stores before later async-proxy (TMA) reads."""
    return "fence.proxy.async.global;", "~{memory}", ()


CL = 16  # CTAs per request (one non-portable cluster)
WARPS = 8  # consumer warps (the rollout); warp 8 streams the weights
CONSUMERS = 32 * WARPS
# R13: warp 9 (the helper) stages the context window and gathers the pool rows at entry, so
# the producer's page stream never stops for them
HELPER = WARPS + 1
THREADS = CONSUMERS + 64
CTX_BYTES = 2 * 2 * 128 * 64 * 2 + 2 * 128 * 32 * 4  # keys + values (2 layers), cos + sin
CTX = 8  # CTAs 0..7 run the context attention
PAGE = 8192  # bytes per ring page
PAGE_E = PAGE // 2  # BF16 elements per page
# Ring pages are 8 KB + 64 B apart; a gate|up half's up pages land 64 B in, so the gate and
# up columns a quarter-warp reads together sit in different banks.
PSTRIDE = PAGE + 64
PSTRIDE_E = PSTRIDE // 2
UP_SHIFT = 64
NPAGE = 8
# pages per layer: QKV 3 (16 query columns, 32 key/value columns), WO 1, CQ 4 (the
# context head's 64 cross-query columns), CO 1, GU 8 (two halves: 32 gate, 32 up
# columns each), DN 4 (16 columns of 1024)
PPL = 21
P_WO, P_CQ, P_CO, P_GU, P_DN = 3, 4, 8, 9, 17
HEAD_PAGES = 9  # ST 1, POOL 8 (16 candidate rows each)


@cute.jit
def csync():
    """CTA barrier of the consumer warps (the producer warp never joins it)."""
    cute.arch.barrier(barrier_id=1, number_of_threads=CONSUMERS)


@cute.jit
def spread16(ptr, v, lane, bar):
    """A warp's 4 consecutive outputs (held by lanes 0, 8, 16, 24) into every CTA's copy
    at ``ptr``: lane p < 16 stores the 16 B vector to CTA p, completing on ``bar``."""
    a = [cute.arch.shuffle_sync(v, 8 * i) for i in range(4)]
    if lane < CL:
        push_float(ptr, (a[0], a[1], a[2], a[3]), bar, lane)


@cute.jit
def spread16_bf(ptr, v, lane, bar):
    """spread16 into a BF16 row: the 4 values (BF16-rounded) as two BF16x2 words."""
    a = [cute.arch.shuffle_sync(v, 8 * i) for i in range(4)]
    if lane < CL:
        w0 = bits_float(pack_pair(a[0], a[1], policy=None))
        w1 = bits_float(pack_pair(a[2], a[3], policy=None))
        push_float(ptr, (w0, w1), bar, lane)


class ClusterRolloutKernel16:
    """One block's rollout; grid (16, bs), cluster (16, 1), 256 threads."""

    def __init__(self, *, width, heads, layers, slots, emb, window, pool, sampled, profile=False):
        self.profile = profile
        self.W, self.H, self.L, self.S = width, heads, layers, slots
        self.HD = width // heads
        self.E, self.WIN, self.POOL, self.sampled = emb, window, pool, sampled
        assert width == 256 and self.HD == 64 and heads == 4 and layers == 2
        assert window == 256 and emb == 256 and pool == CL * WARPS * 16 and 1 <= slots <= 7
        self.PPS = layers * PPL + HEAD_PAGES
        # bytes each CTA receives per exchange, in a slot's order
        xb = []
        for _ in range(layers):
            xb += [
                2 * width * 4 + 2 * width * 4,  # QKV: query (2 rows) + history key/value (row 0)
                2 * width * 4,  # WO
                CTX * (2 * self.HD * 4 + 2 * 2 * 4),  # context partials + statistics
                2 * width * 4,  # CO
                2 * 4 * width * 2,  # gate|up (BF16)
                2 * width * 4,  # down
            ]
        xb += [emb * 4, CL * 48]  # correction; pool statistics and the draw's candidates
        self.XB = xb
        self.NX = len(xb)
        self.PER = pool // CL

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (CL, args[0].shape[0], 1), THREADS, CL, pdl=False)

    # ---- helpers

    @cute.jit
    def mark(self, times, c, r, tid, idx):
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[idx] = _globaltimer()

    @cute.jit
    def expect(self, xb, slot, k: cutlass.Constexpr[int], tid):
        """Thread 0 arms the receive barrier of exchange ``k`` of ``slot`` (at a CTA
        barrier after every thread passed the wait of exchange k - 2)."""
        if tid == 0:
            e = slot * self.NX + k
            cute.arch.mbarrier_arrive_and_expect_tx(xb + e % 2, self.XB[k])

    @cute.jit
    def xwait(self, xb, slot, k: cutlass.Constexpr[int]):
        e = slot * self.NX + k
        wait(xb + e % 2, (e // 2) % 2)

    @cute.jit
    def pwait(self, full, g):
        wait(full + g % NPAGE, (g // NPAGE) % 2, scope="cta")

    @cute.jit
    def norm2(self, x, out, weight, eps, red, tid, lane, warp):
        """R4-F's ``norm2``: out[s, :] = BF16(weight * (x[s, :] * rsqrt(mean(x[s]^2) + eps)))."""
        v0, v1 = x[0, tid], x[1, tid]
        q0, q1 = warp_sum(v0 * v0), warp_sum(v1 * v1)
        if lane == 0:
            red[warp] = q0
            red[WARPS + warp] = q1
        csync()
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            t0 = t0 + red[w]
            t1 = t1 + red[WARPS + w]
        wt = Float32(weight[tid])
        out[0, tid] = BFloat16((v0 * cute.math.rsqrt(t0 / Float32(self.W) + eps)) * wt)
        out[1, tid] = BFloat16((v1 * cute.math.rsqrt(t1 / Float32(self.W) + eps)) * wt)
        csync()

    @cute.jit
    def sdot(self, ring, base, sub, src, row, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int],
             src_bf: cutlass.Constexpr[bool] = True, rot=0):
        """R4-F's per-lane dot of one weight column (BF16 at ``ring[rp, off:]``, output-major,
        now in shared memory) with ``src[row, :]``: chunks sub * 8 + m * 8 * LPC, the same
        FMA chain, summed over the column's LPC lanes by the same butterfly."""
        CH = K // (8 * LPC)
        G = K // 8
        wv = [load_bf16x8(at(ring, base + ((sub + m * LPC + rot) % G) * 8), shared=True) for m in range(CH)]
        a0 = Float32(0.0)
        for m in cutlass.range_constexpr(CH):
            k = sub * 8 + m * 8 * LPC
            if cutlass.const_expr(src_bf):
                x8 = load_bf16x8(at(src, row, k), shared=True)
                for i in cutlass.range_constexpr(8):
                    a0 = a0 + wv[m][i] * x8[i]
            else:
                for half in cutlass.range_constexpr(2):
                    x4 = smem_f32x4(at(src, row, k + half * 4))
                    for i in cutlass.range_constexpr(4):
                        a0 = a0 + wv[m][half * 4 + i] * x4[i]
        for sh in cutlass.range_constexpr(LPC.bit_length() - 1):
            a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 1 << sh)
        return a0

    @cute.jit
    def sdot2(self, ring, base, sub, src, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int]):
        """``sdot`` of both rows of ``src`` on one weight column (two chains)."""
        CH = K // (8 * LPC)
        wv = [load_bf16x8(at(ring, base + sub * 8 + m * 8 * LPC), shared=True) for m in range(CH)]
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        for m in cutlass.range_constexpr(CH):
            k = sub * 8 + m * 8 * LPC
            x8 = load_bf16x8(at(src, 0, k), shared=True)
            y8 = load_bf16x8(at(src, 1, k), shared=True)
            for i in cutlass.range_constexpr(8):
                a0 = a0 + wv[m][i] * x8[i]
            for i in cutlass.range_constexpr(8):
                a1 = a1 + wv[m][i] * y8[i]
        for sh in cutlass.range_constexpr(LPC.bit_length() - 1):
            a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 1 << sh)
            a1 = a1 + cute.arch.shuffle_sync_bfly(a1, 1 << sh)
        return a0, a1

    @cute.jit
    def page_src(self, rem, slot, qkv, wo, cq, co, gu, dn, st, c):
        """Global address of weight page ``rem`` (< L * PPL + 1: the layers' pages, then the
        output head's state columns) of ``slot``, and its ring offset (a gate|up up page lands
        UP_SHIFT bytes in)."""
        W, L = self.W, self.L
        src = Int64(0)
        shift = Int32(0)
        if rem < L * PPL:
            j = rem // PPL
            p = rem % PPL
            if p < P_WO:
                if p == 0:
                    src = at(qkv, j, slot, 16 * c, 0).toint()
                else:
                    src = at(qkv, j, slot, W + 32 * c + 16 * (p - 1), 0).toint()
            elif p == P_WO:
                src = at(wo, j, 16 * c, 0).toint()
            elif p < P_CO:
                src = at(cq, j, slot, 64 * ((c % CTX) // 2) + 16 * (p - P_CQ), 0).toint()
            elif p == P_CO:
                src = at(co, j, 16 * c, 0).toint()
            elif p < P_DN:
                qq = p - P_GU
                hf, part = qq // 4, qq % 4
                rowg = 64 * c + 32 * hf + 16 * (part % 2) + (4 * W) * (part // 2)
                src = at(gu, j, rowg, 0).toint()
                if part >= 2:
                    shift = Int32(UP_SHIFT)
            else:
                src = at(dn, j, 16 * c + 4 * (p - P_DN), 0).toint()
        else:
            src = at(st, 16 * c, 0).toint()
        return src, shift

    @cute.jit
    def sdot2x2(self, ring, base_a, base_b, sub, src, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int]):
        """``sdot2`` of two weight columns (at ``base_a`` / ``base_b``) in one pass: the activation
        chunks are loaded once for the four chains; each chain is ``sdot2``'s."""
        CH = K // (8 * LPC)
        wa = [load_bf16x8(at(ring, base_a + sub * 8 + m * 8 * LPC), shared=True) for m in range(CH)]
        wb = [load_bf16x8(at(ring, base_b + sub * 8 + m * 8 * LPC), shared=True) for m in range(CH)]
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        b0 = Float32(0.0)
        b1 = Float32(0.0)
        for m in cutlass.range_constexpr(CH):
            k = sub * 8 + m * 8 * LPC
            x8 = load_bf16x8(at(src, 0, k), shared=True)
            y8 = load_bf16x8(at(src, 1, k), shared=True)
            for i in cutlass.range_constexpr(8):
                a0 = a0 + wa[m][i] * x8[i]
            for i in cutlass.range_constexpr(8):
                a1 = a1 + wa[m][i] * y8[i]
            for i in cutlass.range_constexpr(8):
                b0 = b0 + wb[m][i] * x8[i]
            for i in cutlass.range_constexpr(8):
                b1 = b1 + wb[m][i] * y8[i]
        for sh in cutlass.range_constexpr(LPC.bit_length() - 1):
            a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 1 << sh)
            a1 = a1 + cute.arch.shuffle_sync_bfly(a1, 1 << sh)
            b0 = b0 + cute.arch.shuffle_sync_bfly(b0, 1 << sh)
            b1 = b1 + cute.arch.shuffle_sync_bfly(b1, 1 << sh)
        return a0, a1, b0, b1

    @cute.jit
    def issue(self, g, ring_addr, full, qkv, wo, cq, co, gu, dn, st, prow, r, c, lane):
        """Warp 8: TMA of page ``g`` of this CTA's stream into ring page g % 8 (16 output-major
        weight rows, or 16 of this CTA's gathered pool rows)."""
        L = self.L
        rp = g % NPAGE
        dst = ring_addr + rp * PSTRIDE
        bar = full + rp
        slot = g // self.PPS
        rem = g % self.PPS
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, PAGE)
            if rem <= L * PPL:
                src, shift = self.page_src(rem, slot, qkv, wo, cq, co, gu, dn, st, c)
                copy_g2s(dst + shift, src, PAGE, bar)
            else:
                copy_g2s(dst, at(prow, r, self.PER * c + 16 * (rem - L * PPL - 1), 0).toint(), PAGE, bar)

    @cute.jit
    def rotate_keys(self, krot, ctxb, warp, lane):
        """The staged raw keys (BF16 [layer, row, dim] at byte 0) and cos / sin (FP32 [row, 32]
        at 32 / 48 KB) of the rotated-key buffer, rotated in place into krot[layer, dim, row]
        with R4-F's FP32 expressions. Every thread reads its row before any writes."""
        HD = self.HD
        wait(ctxb, 0, scope="cta")
        csync()
        jj = warp // 4
        rowl = (warp % 4) * 32 + lane
        # R13: a row's 16 B chunk m sits at chunk m ^ (row % 8) (keys: restage_context; cos / sin:
        # the rollout's swizzled tables), so the eight rows a quarter-warp reads hit eight
        # different bank groups (row-per-lane reads of 128 B rows were 8-way conflicts)
        sw = rowl % 8
        kb = cute.recast_ptr(krot.iterator, dtype=BFloat16)
        kv = []
        for m in cutlass.range_constexpr(HD // 8):
            kv += list(load_bf16x8(kb + (jj * 128 + rowl) * HD + (m ^ sw) * 8, shared=True))
        cs = []
        sn_ = []
        for m in cutlass.range_constexpr(HD // 8):
            cs += list(smem_f32x4(krot.iterator + 8192 + rowl * (HD // 2) + (m ^ sw) * 4))
            sn_ += list(smem_f32x4(krot.iterator + 12288 + rowl * (HD // 2) + (m ^ sw) * 4))
        csync()
        for d in cutlass.range_constexpr(HD // 2):
            krot[jj, d, rowl] = kv[d] * cs[d] - kv[d + HD // 2] * sn_[d]
            krot[jj, d + HD // 2, rowl] = kv[d + HD // 2] * cs[d] + kv[d] * sn_[d]

    @cute.jit
    def release(self, empty, g, lane):
        """This warp is done with page g (every consumer warp releases every page)."""
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(empty + g % NPAGE)

    @cute.kernel
    def kernel(self, args):
        (anchors, hq, hp, ctx, valid, base, cand, noise, temps, greedy, out, qout,
         qkv, wo, cq, co, gu, dn, sn, cn, mn, on, st, tokens, candw, cos, sin, eps, times, prow) = args
        W, H, HD, L, S, E, POOL, PER = self.W, self.H, self.HD, self.L, self.S, self.E, self.POOL, self.PER
        PPS = self.PPS
        c, r, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[1023] = _globaltimer()
        smem = cutlass.utils.SmemAllocator()
        ring = alloc(smem, BFloat16, (NPAGE * PSTRIDE_E,), 128)
        x = alloc(smem, Float32, (2, W))
        # the BF16-rounded activations the projections read (norm outputs, attention outputs,
        # SiLU(gate) * up) are stored as BF16 (exact): one conflict-free 16 B load per chunk
        xn = alloc(smem, BFloat16, (2, W))
        xh = alloc(smem, Float32, (1, W))  # the output head's normalized draft stream (FP32)
        q = alloc(smem, Float32, (2, W))
        att = alloc(smem, BFloat16, (2, W))
        hm = alloc(smem, BFloat16, (2, 4 * W))
        hist = alloc(smem, Float32, (L, S, H, 2 * HD))
        part = alloc(smem, Float32, (CTX, 2, HD + 4))
        sc2 = alloc(smem, Float32, (2, 128))
        vsm = alloc(smem, cutlass.Uint32, (L, 128, HD // 2))
        krot = alloc(smem, Float32, (L, HD, 128))  # [layer, dim (lo 0..31, hi 32..63), row]
        kval = alloc(smem, cutlass.Uint8, (128,))  # this half's window validity (TMA at entry)
        corr = alloc(smem, Float32, (1, E))
        sc = alloc(smem, Float32, (PER,))
        # per CTA: greedy best (value, index, softmax max, sum), its token; the draw's candidate
        # (score, index, noise, token)
        stats = alloc(smem, Float32, (CL, 12))
        red = alloc(smem, Float32, (32,))
        hqs = alloc(smem, BFloat16, (S, W))
        hps = alloc(smem, Float32, (S, 16))
        bases = alloc(smem, BFloat16, (S, PER))
        noises = alloc(smem, Float32, (S, PER))
        ids = alloc(smem, Int64, (PER,))
        ctl = alloc(smem, Int32, (4,))
        full = smem.allocate_array(Int64, NPAGE)
        empty = smem.allocate_array(Int64, NPAGE)
        xb = smem.allocate_array(Int64, 2)
        inp = smem.allocate_array(Int64, 1)
        gat = smem.allocate_array(Int64, 1)  # the helper gathered this CTA's pool rows
        ctxb = smem.allocate_array(Int64, 1)  # the context window landed (CTAs 0-7)
        # the context's weighted values per warp (ctx phase only), in the gate|up buffer
        vred = cute.make_tensor(
            cute.recast_ptr(hm.iterator, dtype=Float32), cute.make_layout((WARPS, 2, HD), stride=(2 * HD, HD, 1))
        )
        ring_addr = shared_address(ring.iterator)
        hh, half = (c % CTX) // 2, c % 2
        is_ctx = c < CTX
        sub, col = lane % 8, lane // 8
        sub4, col8 = lane % 4, lane // 4
        rw = warp // 4  # the row (stream) a projection warp computes
        cq4 = (warp % 4) * 4 + col  # its column among the CTA's 16

        if tid == 0:
            for i in cutlass.range_constexpr(NPAGE):
                cute.arch.mbarrier_init(full + i, 1)
                cute.arch.mbarrier_init(empty + i, WARPS)
            cute.arch.mbarrier_init(xb, 1)
            cute.arch.mbarrier_init(xb + 1, 1)
            cute.arch.mbarrier_init(inp, 1)
            cute.arch.mbarrier_init(gat, 1)
            cute.arch.mbarrier_init(ctxb, 1)
            cute.arch.mbarrier_init_fence()
            ctl[0] = Int32(0)
        cute.arch.sync_threads()
        # every CTA's barriers exist before any peer stores into them
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        self.mark(times, c, r, tid, 380)

        # ---- entry: this CTA's per-slot inputs, the first weight pages
        if tid == 0:
            nbytes = S * W * 2 + S * 16 * 4 + S * PER * 2 + PER * 8 + 128
            if cutlass.const_expr(self.sampled):
                nbytes += S * PER * 4
            cute.arch.mbarrier_arrive_and_expect_tx(inp, nbytes)
            copy_g2s(shared_address(kval.iterator), at(valid, r, half * 128).toint(), 128, inp)
            copy_g2s(shared_address(hqs.iterator), at(hq, r, 0, 0).toint(), S * W * 2, inp)
            copy_g2s(shared_address(ids.iterator), at(cand, r, PER * c).toint(), PER * 8, inp)
            for si in cutlass.range_constexpr(S):
                copy_g2s(shared_address(at(hps, si, 0)), at(hp, r, si, 16 * c).toint(), 64, inp)
                copy_g2s(shared_address(at(bases, si, 0)), at(base, r, si, PER * c).toint(), PER * 2, inp)
                if cutlass.const_expr(self.sampled):
                    copy_g2s(shared_address(at(noises, si, 0)), at(noise, si, r, PER * c).toint(), PER * 4, inp)
        if warp == WARPS:
            # ---- the producer: this CTA's weight pages in reading order, eight ahead
            total = S * PPS
            for g in cutlass.range(cutlass.min(NPAGE, total), unroll=1):
                self.issue(g, ring_addr, full, qkv, wo, cq, co, gu, dn, st, prow, r, c, lane)
            for g in cutlass.range(NPAGE, total, unroll=1):
                rp = g % NPAGE
                u = g // NPAGE
                if g == L * PPL + 1:
                    # slot 0's first pool page reads the rows the helper gathered
                    wait(gat, 0, scope="cta")
                wait(empty + rp, (u - 1) % 2, scope="cta")
                wait(full + rp, (u - 1) % 2, scope="cta")
                self.issue(g, ring_addr, full, qkv, wo, cq, co, gu, dn, st, prow, r, c, lane)
                if cutlass.const_expr(self.profile):
                    if (g >= PPS) & (g < 2 * PPS) & (lane == 0):
                        self.mark(times, c, r, Int32(0), 400 + g - PPS)

        if warp == HELPER:
            # ---- the helper. CTAs 0-7: each layer's context keys and values (the restaged
            #      [layer, key / value, head, row, dim] slabs: 16 KB each) and the window half's
            #      cos / sin tables, six bulk copies on ctxb: keys and cos / sin into the
            #      rotated-key buffer (rotated there before the first context attention), values
            #      into vsm.
            if is_ctx:
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(ctxb, CTX_BYTES)
                    kraw = shared_address(krot.iterator)
                    for jj in cutlass.range_constexpr(L):
                        copy_g2s(kraw + jj * 16384, at(ctx, r, jj, 0, hh, half * 128, 0).toint(), 16384, ctxb)
                        copy_g2s(shared_address(at(vsm, jj, 0, 0)), at(ctx, r, jj, 1, hh, half * 128, 0).toint(),
                                 16384, ctxb)
                    copy_g2s(kraw + 32768, at(cos, half * 128, 0).toint(), 16384, ctxb)
                    copy_g2s(kraw + 49152, at(sin, half * 128, 0).toint(), 16384, ctxb)
            wait(inp, 0, scope="cta")
            # this CTA's 128 candidates' pool rows: all into L2 first, then gathered once a round
            # into prow[r, 128 c:] (contiguous pages) from L2; an odd row is stored rotated by 64 B
            # (4 granules), so the two rows a quarter-warp reads together sit in different banks
            for t in cutlass.range_constexpr(PER // 32):
                prefetch_bytes(at(candw, ids[t * 32 + lane], 0), E * 2)
            for b in cutlass.range(PER // 16, unroll=1):
                words = [load_vector(at(candw, ids[b * 16 + i], lane * 8)) for i in range(16)]
                for i in cutlass.range_constexpr(16):
                    piece = (lane + 4 * (i % 2)) % 32
                    store_words(at(prow, r, PER * c + b * 16 + i, piece * 8), words[i])
            fence_proxy_async_global()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(gat)
            # the token rows of the next slots (whichever candidate wins) into L2
            for t in cutlass.range_constexpr(PER // 32):
                prefetch_bytes(at(tokens, ids[t * 32 + lane], 0), W * 2)

        if warp < WARPS:
            self.mark(times, c, r, tid, 381)
            self.mark(times, c, r, tid, 382)
            # ---- slot 0's streams: the anchor's token row is read before the inputs land
            row = tokens[anchors[r], tid].to(Float32)
            wait(inp, 0, scope="cta")
            self.mark(times, c, r, tid, 383)
            x[0, tid] = row
            x[1, tid] = bf(row + hqs[0, tid].to(Float32))
            csync()
            self.mark(times, c, r, tid, 0)

            NM = 48
            for slot in cutlass.range(S, unroll=1):
                g0 = slot * PPS
                for j in cutlass.range(L, unroll=1):
                    gl = g0 + j * PPL
                    kx = 6 * j  # this layer's first exchange; a runtime j keeps the loop rolled
                    # ---- QKV: dot A = query column cq4 of row rw; dot B = key/value column (row 0)
                    self.norm2_expect(x, xn, sn[j, None], eps, red, tid, lane, warp, xb, slot, j, 0)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 0)
                    self.pwait(full, gl)
                    self.pwait(full, gl + 1)
                    self.pwait(full, gl + 2)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 1)
                    ya = self.sdot(ring, (gl % NPAGE) * PSTRIDE_E + cq4 * W, sub, xn, rw, W, 8)
                    kb = warp * 4 + col
                    yb = self.sdot(ring, ((gl + 1 + kb // 16) % NPAGE) * PSTRIDE_E + (kb % 16) * W, sub, xn, 0, W, 8)
                    for i in cutlass.range_constexpr(3):
                        self.release(empty, gl + i, lane)
                    ebar = xb + (slot * self.NX + kx) % 2
                    spread16(at(q, rw, 16 * c + (warp % 4) * 4), bf(ya), lane, ebar)
                    e0 = 32 * c + warp * 4
                    spread16(at(hist, j, slot, e0 // (2 * HD), e0 % (2 * HD)), bf(yb), lane, ebar)
                    self.xwait_j(xb, slot, kx)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 2)
                    # ---- history attention (every CTA, warp = (head, stream)), o-proj + residual
                    h, s = warp // 2, warp % 2
                    q0, q1 = q[s, h * HD + 2 * lane], q[s, h * HD + 2 * lane + 1]
                    top = Float32(NEG)
                    tot = Float32(0.0)
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    for t in cutlass.range(slot + 1, unroll=1):
                        score = warp_sum(q0 * hist[j, t, h, 2 * lane] + q1 * hist[j, t, h, 2 * lane + 1])
                        new_top = cute.arch.fmax(top, score)
                        carry = cute.math.exp(top - new_top)
                        w_t = cute.math.exp(score - new_top)
                        a0 = a0 * carry + w_t * hist[j, t, h, HD + 2 * lane]
                        a1 = a1 * carry + w_t * hist[j, t, h, HD + 2 * lane + 1]
                        tot = tot * carry + w_t
                        top = new_top
                    att[s, h * HD + 2 * lane] = BFloat16(a0 / tot)
                    att[s, h * HD + 2 * lane + 1] = BFloat16(a1 / tot)
                    csync()
                    self.expect_j(xb, slot, kx + 1, tid)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 3)
                    self.pwait(full, gl + P_WO)
                    n = 16 * c + cq4
                    y = self.sdot(ring, ((gl + P_WO) % NPAGE) * PSTRIDE_E + cq4 * W, sub, att, rw, W, 8) + x[rw, n]
                    self.release(empty, gl + P_WO, lane)
                    ebar = xb + (slot * self.NX + kx + 1) % 2
                    spread16(at(x, rw, 16 * c + (warp % 4) * 4), bf(y), lane, ebar)
                    self.xwait_j(xb, slot, kx + 1)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 4)
                    # ---- cross query (CTAs 0-7: this head's 64 columns, R4-F's local query)
                    if is_ctx:
                        if (slot == 0) & (j == 0):
                            self.rotate_keys(krot, ctxb, warp, lane)
                        self.norm2(x, xn, cn[j, None], eps, red, tid, lane, warp)
                    self.expect_j(xb, slot, kx + 2, tid)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 5)
                    if is_ctx:
                        for i in cutlass.range_constexpr(4):
                            self.pwait(full, gl + P_CQ + i)
                        # this head's 64 columns: lane group (warp, col) columns lc and lc + 32
                        lc = warp * 4 + col
                        y0, y1, z0, z1 = self.sdot2x2(
                            ring, ((gl + P_CQ + lc // 16) % NPAGE) * PSTRIDE_E + (lc % 16) * W,
                            ((gl + P_CQ + 2 + lc // 16) % NPAGE) * PSTRIDE_E + (lc % 16) * W, sub, xn, W, 8)
                        if sub == 0:
                            q[0, 2 * hh * 32 + lc] = bf(y0)
                            q[1, 2 * hh * 32 + lc] = bf(y1)
                            q[0, (2 * hh + 1) * 32 + lc] = bf(z0)
                            q[1, (2 * hh + 1) * 32 + lc] = bf(z1)
                        csync()
                    for i in cutlass.range_constexpr(4):
                        self.release(empty, gl + P_CQ + i, lane)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 6)
                    # ---- context attention (CTAs 0-7), partials to every CTA
                    ebar = xb + (slot * self.NX + kx + 2) % 2
                    if is_ctx:
                        if warp < 4:
                            wl = warp * 32 + lane
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            for d in cutlass.range_constexpr(HD // 2):
                                lo = krot[j, d, wl]
                                hi = krot[j, d + HD // 2, wl]
                                s0 = s0 + q[0, hh * HD + d] * lo + q[0, hh * HD + d + HD // 2] * hi
                                s1 = s1 + q[1, hh * HD + d] * lo + q[1, hh * HD + d + HD // 2] * hi
                            if kval[wl] == cutlass.Uint8(0):
                                s0 = Float32(NEG)
                                s1 = Float32(NEG)
                            sc2[0, wl] = s0
                            sc2[1, wl] = s1
                        csync()
                        if warp < 2:
                            mloc = Float32(NEG)
                            for i in cutlass.range_constexpr(4):
                                mloc = cute.arch.fmax(mloc, sc2[warp, i * 32 + lane])
                            for sh in cutlass.range_constexpr(5):
                                mloc = cute.arch.fmax(mloc, cute.arch.shuffle_sync_bfly(mloc, 1 << sh))
                            z = Float32(0.0)
                            for i in cutlass.range_constexpr(4):
                                sv = sc2[warp, i * 32 + lane]
                                pw = Float32(0.0)
                                if sv > Float32(NEG * 0.5):
                                    pw = cute.math.exp(sv - mloc)
                                sc2[warp, i * 32 + lane] = pw
                                z = z + pw
                            z = warp_sum(z)
                            if lane == 0:
                                red[2 * warp] = mloc
                                red[2 * warp + 1] = z
                        csync()
                        v00 = Float32(0.0)
                        v01 = Float32(0.0)
                        v10 = Float32(0.0)
                        v11 = Float32(0.0)
                        for i in cutlass.range_constexpr(16):
                            lo_, hi_ = unpack_bf16(vsm[j, warp * 16 + i, lane])
                            p0 = sc2[0, warp * 16 + i]
                            p1 = sc2[1, warp * 16 + i]
                            v00 = v00 + p0 * lo_
                            v01 = v01 + p0 * hi_
                            v10 = v10 + p1 * lo_
                            v11 = v11 + p1 * hi_
                        vred[warp, 0, 2 * lane] = v00
                        vred[warp, 0, 2 * lane + 1] = v01
                        vred[warp, 1, 2 * lane] = v10
                        vred[warp, 1, 2 * lane + 1] = v11
                        csync()
                        if tid < 2 * HD:
                            ss, dd = tid // HD, tid % HD
                            acc = Float32(0.0)
                            for wq in cutlass.range_constexpr(WARPS):
                                acc = acc + vred[wq, ss, dd]
                            nb = [cute.arch.shuffle_sync(acc, (lane // 4) * 4 + i) for i in range(4)]
                            if dd % 4 == 0:
                                for p in cutlass.range_constexpr(CL):
                                    push_float(at(part, c, ss, dd), (nb[0], nb[1], nb[2], nb[3]), ebar, p)
                        elif tid < 2 * HD + 2 * CL:
                            k2 = tid - 2 * HD
                            ks = k2 // CL
                            push_float(at(part, c, ks, HD), (red[2 * ks], red[2 * ks + 1]), ebar, k2 % CL)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 7)
                    self.xwait_j(xb, slot, kx + 2)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 8)
                    # ---- combine the halves (every CTA), cross o-proj + residual
                    for i in cutlass.range_constexpr(2):
                        e = tid + i * CONSUMERS
                        se, colw = e // W, e % W
                        he, de = colw // HD, colw % HD
                        ma, mb = part[2 * he, se, HD], part[2 * he + 1, se, HD]
                        mm = cute.arch.fmax(ma, mb)
                        fa, fb = cute.math.exp(ma - mm), cute.math.exp(mb - mm)
                        den = part[2 * he, se, HD + 1] * fa + part[2 * he + 1, se, HD + 1] * fb
                        num = part[2 * he, se, de] * fa + part[2 * he + 1, se, de] * fb
                        v = Float32(0.0)
                        if den > Float32(0.0):
                            v = num / den
                        att[se, colw] = BFloat16(v)
                    csync()
                    self.expect_j(xb, slot, kx + 3, tid)
                    self.pwait(full, gl + P_CO)
                    y = self.sdot(ring, ((gl + P_CO) % NPAGE) * PSTRIDE_E + cq4 * W, sub, att, rw, W, 8) + x[rw, n]
                    self.release(empty, gl + P_CO, lane)
                    ebar = xb + (slot * self.NX + kx + 3) % 2
                    spread16(at(x, rw, 16 * c + (warp % 4) * 4), bf(y), lane, ebar)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 9)
                    self.xwait_j(xb, slot, kx + 3)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 10)
                    # ---- gate|up and SiLU(gate) * up: 64 hidden units per CTA in two halves of 32
                    #      (a warp 4 units a half: lanes 4 (col8 // 2) + gate / up (col8 % 2))
                    self.norm2(x, xn, mn[j, None], eps, red, tid, lane, warp)
                    self.expect_j(xb, slot, kx + 4, tid)
                    self.expect_j(xb, slot, kx + 5, tid)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 11)
                    ebar = xb + (slot * self.NX + kx + 4) % 2
                    for hf in cutlass.range_constexpr(2):
                        gp = gl + P_GU + 4 * hf
                        uh = warp * 4 + col8 // 2
                        pg = gp + 2 * (col8 % 2) + uh // 16
                        self.pwait(full, pg)
                        gg0, gg1 = self.sdot2(ring, (pg % NPAGE) * PSTRIDE_E + (UP_SHIFT // 2) * (col8 % 2) + (uh % 16) * W, sub4, xn, W, 4)
                        gg0, gg1 = bf(gg0), bf(gg1)
                        for i in cutlass.range_constexpr(4):
                            self.release(empty, gp + i, lane)
                        o0 = cute.arch.shuffle_sync_bfly(gg0, 4)
                        o1 = cute.arch.shuffle_sync_bfly(gg1, 4)
                        first = 64 * c + 32 * hf + warp * 4
                        spread16_bf(at(hm, 0, first), silu(gg0) * o0, lane, ebar)
                        spread16_bf(at(hm, 1, first), silu(gg1) * o1, lane, ebar)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 12)
                    self.xwait_j(xb, slot, kx + 4)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 13)
                    # ---- down + residual: 16 columns of K 1024 (a warp 4 columns of row rw)
                    pd = gl + P_DN + cq4 // 4
                    self.pwait(full, pd)
                    y = self.sdot(ring, (pd % NPAGE) * PSTRIDE_E + (cq4 % 4) * 4 * W, sub, hm, rw, 4 * W, 8) + x[rw, n]
                    for i in cutlass.range_constexpr(4):
                        self.release(empty, gl + P_DN + i, lane)
                    ebar = xb + (slot * self.NX + kx + 5) % 2
                    spread16(at(x, rw, 16 * c + (warp % 4) * 4), bf(y), lane, ebar)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 14)
                    self.xwait_j(xb, slot, kx + 5)
                    self.mark(times, c, r, tid, 1 + slot * NM + j * 18 + 15)
                # ---- output head: correction = SiLU(hidden part + rmsnorm(draft stream) @ state_t), FP32
                gh = g0 + L * PPL
                kh = 6 * L
                v1 = x[1, tid]
                q1s = warp_sum(v1 * v1)
                if lane == 0:
                    red[warp] = q1s
                csync()
                self.expect(xb, slot, kh, tid)
                self.expect(xb, slot, kh + 1, tid)
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 0)
                t1 = Float32(0.0)
                for ww in cutlass.range_constexpr(WARPS):
                    t1 = t1 + red[ww]
                xh[0, tid] = (v1 * cute.math.rsqrt(t1 / Float32(W) + eps)) * Float32(on[tid])
                csync()
                if warp < 4:
                    self.pwait(full, gh)
                    y = self.sdot(ring, (gh % NPAGE) * PSTRIDE_E + (warp * 4 + col) * W, sub, xh, 0, W, 8, False)
                    y = y + hps[slot, warp * 4 + col]
                    spread16(at(corr, 0, 16 * c + warp * 4), silu(y), lane, xb + (slot * self.NX + kh) % 2)
                self.release(empty, gh, lane)
                self.xwait(xb, slot, kh)
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 1)
                # the state page is read: the ring's eighth pool page goes in its place
                csync()
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 2)
                # ---- the pool's scores: 128 candidates per CTA; warp w its page's 16 (2 a lane group)
                pp = gh + 1 + warp
                self.pwait(full, pp)
                for it in cutlass.range_constexpr(2):
                    cl = it * 8 + col8
                    y = self.sdot(ring, (pp % NPAGE) * PSTRIDE_E + cl * E, sub4, corr, 0, E, 4, False, 4 * (col8 % 2))
                    if sub4 == 0:
                        sc[warp * 16 + cl] = bases[slot, warp * 16 + cl].to(Float32) + y
                for i in cutlass.range_constexpr(HEAD_PAGES - 1):
                    self.release(empty, gh + 1 + i, lane)
                csync()
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 3)
                # per-CTA statistics (warp 0), in one exchange: the greedy best (value, then lowest
                # index) and its token; the sampled softmax's max and sum of exp(scores / T - max);
                # the draw's candidate, the argmax of q / noise (lowest index on a tie) on this CTA's
                # scale exp(scores / T - max). The cluster re-evaluates the 16 candidates on the
                # global scale with the per-candidate expressions (q as written to q_out), so the
                # draw is the 2048-way argmax without a second exchange.
                if warp == 0:
                    bv = Float32(NEG)
                    bi = Int32(0)
                    for i in cutlass.range_constexpr(PER // 32):
                        v = sc[i * 32 + lane]
                        if v > bv:
                            bv = v
                            bi = Int32(i * 32 + lane)
                    for sh in cutlass.range_constexpr(5):
                        ov = cute.arch.shuffle_sync_bfly(bv, 1 << sh)
                        oi = cute.arch.shuffle_sync_bfly(bi, 1 << sh)
                        if (ov > bv) | ((ov == bv) & (oi < bi)):
                            bv = ov
                            bi = oi
                    mx = Float32(NEG)
                    zz = Float32(0.0)
                    dsc = Float32(NEG)
                    dnz = Float32(1.0)
                    dix = Int32(0)
                    if cutlass.const_expr(self.sampled):
                        tinv = temps[r]
                        # max(s / T) = max(s) / T exactly (division by T > 0 is monotone)
                        mx = bv / tinv
                        dk = Float32(-1.0)
                        for i in cutlass.range_constexpr(PER // 32):
                            ex = cute.math.exp(sc[i * 32 + lane] / tinv - mx)
                            zz = zz + ex
                            # the local key only picks this CTA's candidate: an approximate reciprocal
                            kk = ex * cute.arch.rcp_approx(cute.arch.fmax(noises[slot, i * 32 + lane], Float32(TINY)))
                            if kk > dk:
                                dk = kk
                                dix = Int32(i * 32 + lane)
                        zz = warp_sum(zz)
                        for sh in cutlass.range_constexpr(5):
                            ov = cute.arch.shuffle_sync_bfly(dk, 1 << sh)
                            oi = cute.arch.shuffle_sync_bfly(dix, 1 << sh)
                            if (ov > dk) | ((ov == dk) & (oi < dix)):
                                dk = ov
                                dix = oi
                        dsc = sc[dix]
                        dnz = cute.arch.fmax(noises[slot, dix], Float32(TINY))
                    btok = Float32(ids[bi].to(Int32))
                    dtok = Float32(ids[dix].to(Int32))
                    ebar = xb + (slot * self.NX + kh + 1) % 2
                    if lane < CL:
                        push_float(at(stats, c, 0), (bv, Float32(c * PER + bi), mx, zz), ebar, lane)
                        push_float(at(stats, c, 4), (btok, Float32(0.0), Float32(0.0), Float32(0.0)), ebar, lane)
                        push_float(at(stats, c, 8), (dsc, Float32(c * PER + dix), dnz, dtok), ebar, lane)
                self.mark(times, c, r, tid, 1 + slot * NM + 43)
                self.xwait(xb, slot, kh + 1)
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 4)
                # the cluster's greedy best (lowest index on a tie), softmax normalizer and draw, in
                # every warp: lane p (and p + 16) holds CTA p's entries, butterflies over 16 lanes
                pl = lane % CL
                gbv = stats[pl, 0]
                gbi = stats[pl, 1]
                gtk = stats[pl, 4]
                for sh in cutlass.range_constexpr(4):
                    ov = cute.arch.shuffle_sync_bfly(gbv, 1 << sh)
                    oi = cute.arch.shuffle_sync_bfly(gbi, 1 << sh)
                    ot = cute.arch.shuffle_sync_bfly(gtk, 1 << sh)
                    if (ov > gbv) | ((ov == gbv) & (oi < gbi)):
                        gbv = ov
                        gbi = oi
                        gtk = ot
                choice_tok = gtk
                gm = Float32(0.0)
                gz = Float32(1.0)
                if cutlass.const_expr(self.sampled):
                    gm = stats[pl, 2]
                    for sh in cutlass.range_constexpr(4):
                        gm = cute.arch.fmax(gm, cute.arch.shuffle_sync_bfly(gm, 1 << sh))
                    # the normalizer sums the 16 CTAs' terms in CTA order (lane p its exp)
                    ez = cute.math.exp(stats[pl, 2] - gm)
                    ezs = [cute.arch.shuffle_sync(ez, p) for p in range(CL)]
                    gz = Float32(0.0)
                    for p in cutlass.range_constexpr(CL):
                        gz = gz + stats[p, 3] * ezs[p]
                    tinv = temps[r]
                    self.mark(times, c, r, tid, 1 + slot * NM + 44)
                    # the draw: q / noise of the 16 candidates, as the per-candidate expressions
                    dv2 = cute.math.exp(stats[pl, 8] / tinv - gm) / gz / stats[pl, 10]
                    dvi = stats[pl, 9]
                    dtk = stats[pl, 11]
                    for sh in cutlass.range_constexpr(4):
                        ov = cute.arch.shuffle_sync_bfly(dv2, 1 << sh)
                        oi = cute.arch.shuffle_sync_bfly(dvi, 1 << sh)
                        ot = cute.arch.shuffle_sync_bfly(dtk, 1 << sh)
                        if (ov > dv2) | ((ov == dv2) & (oi < dvi)):
                            dv2 = ov
                            dvi = oi
                            dtk = ot
                    if greedy[r] == 0:
                        choice_tok = dtk
                self.mark(times, c, r, tid, 1 + slot * NM + 36 + 6)
                ntok = Int64(Int32(choice_tok))
                if (c == 0) & (tid == 0):
                    out[r * S + slot] = ntok
                # the next slot's streams (this CTA's own copy); this slot's q
                row = Float32(0.0)
                if slot + 1 < S:
                    row = tokens[ntok, tid].to(Float32)
                if cutlass.const_expr(self.sampled):
                    if tid < PER:
                        pidx = c * PER + tid
                        if greedy[r] != 0:
                            qv = Float32(0.0)
                            if pidx == Int32(gbi):
                                qv = Float32(1.0)
                            qout[r, slot, pidx] = qv
                        else:
                            qout[r, slot, pidx] = cute.math.exp(sc[tid] / temps[r] - gm) / gz
                if slot + 1 < S:
                    x[0, tid] = row
                    x[1, tid] = bf(row + hqs[slot + 1, tid].to(Float32))
                self.mark(times, c, r, tid, 1 + slot * NM + 45)
                # (the next slot's first norm opens with a CTA barrier)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    # the layer loop runs on a runtime j; its exchange index is static per layer only
    # through kx = 6 j, so these take the dynamic k
    @cute.jit
    def expect_j(self, xb, slot, k, tid):
        if tid == 0:
            e = slot * self.NX + k
            nbytes = Int32(0)
            km = k % 6
            if km == 0:
                nbytes = Int32(self.XB[0])
            elif km == 1:
                nbytes = Int32(self.XB[1])
            elif km == 2:
                nbytes = Int32(self.XB[2])
            elif km == 3:
                nbytes = Int32(self.XB[3])
            elif km == 4:
                nbytes = Int32(self.XB[4])
            else:
                nbytes = Int32(self.XB[5])
            cute.arch.mbarrier_arrive_and_expect_tx(xb + e % 2, nbytes)

    @cute.jit
    def xwait_j(self, xb, slot, k):
        e = slot * self.NX + k
        wait(xb + e % 2, (e // 2) % 2)

    @cute.jit
    def norm2_expect(self, x, out, weight, eps, red, tid, lane, warp, xb, slot, j, k: cutlass.Constexpr[int]):
        """``norm2``, arming the layer's QKV exchange at its first CTA barrier."""
        v0, v1 = x[0, tid], x[1, tid]
        q0, q1 = warp_sum(v0 * v0), warp_sum(v1 * v1)
        if lane == 0:
            red[warp] = q0
            red[WARPS + warp] = q1
        csync()
        self.expect_j(xb, slot, 6 * j + k, tid)
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            t0 = t0 + red[w]
            t1 = t1 + red[WARPS + w]
        wt = Float32(weight[tid])
        out[0, tid] = BFloat16((v0 * cute.math.rsqrt(t0 / Float32(self.W) + eps)) * wt)
        out[1, tid] = BFloat16((v1 * cute.math.rsqrt(t1 / Float32(self.W) + eps)) * wt)
        csync()


@cache
def compile_rollout16(width, heads, layers, slots, emb, window, pool, sampled, vocab, profile=False):
    k = ClusterRolloutKernel16(width=width, heads=heads, layers=layers, slots=slots, emb=emb,
                               window=window, pool=pool, sampled=sampled, profile=profile)
    W, L, S = width, layers, slots
    f32, i64, u8 = torch.float32, torch.int64, torch.uint8
    per_round = (
        dynamic_fake(1, i64),  # anchors [bs]
        dynamic_fake(3),  # hidden query [bs, S, W]
        dynamic_fake(3, f32),  # hidden part [bs, S, E]
        dynamic_fake(6),  # context, restaged [bs, L, key / value, H, WIN, HD]
        dynamic_fake(2, u8),  # valid [bs, WIN]
        dynamic_fake(3),  # base [bs, S, POOL]
        dynamic_fake(2, i64),  # candidate ids [bs, POOL]
        dynamic_fake(3, f32),  # noise [S, bs, POOL]
        dynamic_fake(1, f32),  # temperatures [bs]
        dynamic_fake(1, u8),  # greedy [bs]
        dynamic_fake(1, i64),  # out [bs * S]
        dynamic_fake(3, f32),  # q [bs, S, POOL]
    )
    weights = (
        fake((L, S, 3 * W, W)), fake((L, W, W)), fake((L, S, W, W)), fake((L, W, W)),
        fake((L, 8 * W, W)), fake((L, W, 4 * W)),
        fake((L, W)), fake((L, W)), fake((L, W)), fake((W,)), fake((emb, W)),
        fake((vocab, W)), fake((vocab, emb)),
        fake((window, k.HD // 2), dtype=f32), fake((window, k.HD // 2), dtype=f32),
    )
    times = fake((1024,), (1,), torch.int64, 8)
    prow = dynamic_fake(3)  # scratch: the gathered pool rows [bs, POOL, E]
    return cute.compile(k, *per_round, *weights, cutlass.Float32(1e-5), times, prow, make_fake_stream())


def refusals16(*, width, heads, head_dim, slots, pool, window, emb, layers) -> list[str]:
    """Why the 16-CTA kernel cannot run a rollout (empty: it can)."""
    reasons = []
    if (width, heads, head_dim, layers) != (256, 4, 64, 2):
        reasons.append(f"corrector {layers} layers of width {width} with {heads} heads (the kernel maps 2 x 256 = 4 x 64)")
    if window != 256 or emb != 256:
        reasons.append(f"context window {window} / projector emb dim {emb} (the kernel maps 256)")
    if pool != CL * WARPS * 16:
        reasons.append(f"candidate pool {pool} (the kernel maps {CL * WARPS * 16})")
    if not 1 <= slots <= 7:
        reasons.append(f"{slots} corrected slots (shared memory holds 1 to 7)")
    return reasons
