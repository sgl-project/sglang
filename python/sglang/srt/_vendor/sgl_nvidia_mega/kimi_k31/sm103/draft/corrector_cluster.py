# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The Domino transformer corrector's rollout (sglang#52165) as one CuTe launch: one
8-CTA cluster per request, the whole block's slots in the cluster.

Every CTA holds the request's two streams (token stream 0, draft stream 1) in shared
memory. A phase splits its output columns over the 8 CTAs (a warp per column at a time,
16 B of the output-major weight row per lane, a butterfly sum), and each CTA stores its
columns into every CTA's copy (``mapa`` + ``st.shared::cluster``); a cluster barrier
(arrive.release / wait.acquire) closes the phase. Per slot and block: QKV (and the slot's
history key / value); history attention (replicated) and o-proj; cross query; context
attention (CTA c: head c / 2, window half c % 2; partial softmax broadcast); the halves'
combine and cross o-proj; gate|up and SiLU(gate) x up; down. Then the output head's
correction, the pool's scores (256 candidates per CTA) with per-CTA softmax statistics,
and the draw (a second exchange for the sampled draw's argmax). 16 or 17 barriers a slot.

Layouts: weights output-major BF16: QKV [L, SLOTS, 3 W, W] (n < W: query column n; then
head h's key 64 and value 64 columns), WO / CO [L, W, W], CQ [L, SLOTS, W, W], GU [L, 8 W,
W] (gate columns, then up), DN [L, W, 4 W], ST [E, W] (the projector's state columns).

Numerics (declared): SGLang's rounding points (every GEMM / attention output, norm output
and residual add rounds to BF16; the output head stays FP32 on the BF16 weights' values),
FP32 products and sums in the kernel's own order (FMA chains per lane, butterfly sums), so
values differ from SGLang's by about one BF16 rounding; ``exp`` is the accurate
``expf``. The draw reads SGLang's Exp(1) noise ([SLOTS, bs, POOL], staged per slot).
"""

import os
from functools import cache, partial

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import dynamic_fake, dynamic_view, fake, stream, to_cute
from ..k3.common.primitives import (
    alloc,
    asm,
    at,
    launch,
    load_bf16x8,
    load_f32x4,
    load_vector,
    load_words,
    store_words,
    unpack_bf16,
    warp_sum,
)

CTAS = 8  # CTAs per request (one cluster)
THREADS = 256
WARPS = THREADS // 32
NEG = -1.0e30
TINY = 1.1754943508222875e-38


@asm()
def st_peer(pointer, value, peer):
    """FP32 ``value`` into CTA ``peer``'s copy of this shared ``pointer``."""
    code = "{ .reg .b32 dst; mapa.shared::cluster.u32 dst,$0,$2; st.shared::cluster.f32 [dst],$1; }"
    return code, "r,f,r,~{memory}", (pointer, Float32(value), Int32(peer))


@asm()
def st_peer4(pointer, v0, v1, v2, v3, peer):
    """Four FP32 values (16 B aligned) into CTA ``peer``'s copy of this shared ``pointer``."""
    code = "{ .reg .b32 dst; mapa.shared::cluster.u32 dst,$0,$5; st.shared::cluster.v4.f32 [dst],{$1,$2,$3,$4}; }"
    return code, "r,f,f,f,f,r,~{memory}", (pointer, Float32(v0), Float32(v1), Float32(v2), Float32(v3), Int32(peer))


@cute.jit
def spread4(ptr0, ptr1, y0, y1, lane, rows: cutlass.Constexpr[int]):
    """A warp's 4 consecutive outputs, held by lanes 0, 8, 16 and 24, into every CTA's
    copies at ptr0 (and ptr1): lanes 0-7 store one 16 B vector to peer ``lane``."""
    a = [cute.arch.shuffle_sync(y0, 8 * i) for i in range(4)]
    b = [cute.arch.shuffle_sync(y1, 8 * i) for i in range(4)]
    if lane < CTAS:
        st_peer4(ptr0, a[0], a[1], a[2], a[3], lane)
        if cutlass.const_expr(rows == 2):
            st_peer4(ptr1, b[0], b[1], b[2], b[3], lane)


smem_f32x4 = partial(load_words, count=4, shared=True, result_type=Float32, word_type="f32")


@cute.jit
def cluster_sync():
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()


@asm(Int64)
def _globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@cute.jit
def bf(x):
    return Float32(BFloat16(x))


@cute.jit
def silu(x):
    return x / (Float32(1.0) + cute.math.exp(-x))


@cute.jit
def dot8(w, xs, k0):
    """sum_i w[i] * xs[k0 + i] (FP32)."""
    acc = Float32(0.0)
    for i in cutlass.range_constexpr(8):
        acc = acc + w[i] * xs[k0 + i]
    return acc


class ClusterRolloutKernel:
    """One block's rollout; grid (8, bs), cluster (8, 1), 256 threads."""

    def __init__(self, *, width, heads, layers, slots, emb, window, pool, sampled, profile=False):
        self.profile = profile
        self.W, self.H, self.L, self.S = width, heads, layers, slots
        self.HD = width // heads
        self.E, self.WIN, self.POOL, self.sampled = emb, window, pool, sampled
        assert width == 256 and self.HD == 64 and heads == 4, "the kernel's lane maps assume W 256, 4 x 64"
        assert window == 256 and emb == 256 and pool % (CTAS * WARPS * 8) == 0

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (CTAS, args[0].shape[0], 1), THREADS, CTAS, pdl=False)

    @cute.jit
    def norm2(self, x, out, weight, eps, red, tid, lane, warp):
        """out[s, :] = BF16(weight * (x[s, :] * rsqrt(mean(x[s]^2) + eps))) for both streams."""
        v0, v1 = x[0, tid], x[1, tid]
        q0, q1 = warp_sum(v0 * v0), warp_sum(v1 * v1)
        if lane == 0:
            red[warp] = q0
            red[WARPS + warp] = q1
        cute.arch.sync_threads()
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            t0 = t0 + red[w]
            t1 = t1 + red[WARPS + w]
        wt = Float32(weight[tid])
        out[0, tid] = bf((v0 * cute.math.rsqrt(t0 / Float32(self.W) + eps)) * wt)
        out[1, tid] = bf((v1 * cute.math.rsqrt(t1 / Float32(self.W) + eps)) * wt)
        cute.arch.sync_threads()

    @cute.jit
    def dot_multi(self, w2, ns, sub, src, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int], rows: cutlass.Constexpr[int]):
        """This lane's dots of columns ``ns`` (output-major w2 [N, K]) with src[s, :]: k
        chunks sub * 8 + m * 8 * LPC, summed over the column's LPC lanes. Every weight
        load issues (in order, side-effecting) before any product."""
        CH = K // (8 * LPC)
        wv = [[load_bf16x8(at(w2, n, sub * 8 + m * 8 * LPC), mutable=True) for m in range(CH)] for n in ns]
        outs = []
        for ci in cutlass.range_constexpr(len(ns)):
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            for m in cutlass.range_constexpr(CH):
                k = sub * 8 + m * 8 * LPC
                for half in cutlass.range_constexpr(2):
                    x4 = smem_f32x4(at(src, 0, k + half * 4))
                    for i in cutlass.range_constexpr(4):
                        a0 = a0 + wv[ci][m][half * 4 + i] * x4[i]
                    if cutlass.const_expr(rows == 2):
                        y4 = smem_f32x4(at(src, 1, k + half * 4))
                        for i in cutlass.range_constexpr(4):
                            a1 = a1 + wv[ci][m][half * 4 + i] * y4[i]
            for sh in cutlass.range_constexpr(LPC.bit_length() - 1):
                a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 1 << sh)
                if cutlass.const_expr(rows == 2):
                    a1 = a1 + cute.arch.shuffle_sync_bfly(a1, 1 << sh)
            outs.append((a0, a1))
        return outs

    @cute.jit
    def dot_part(self, w2, n, sub, src, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int], rows: cutlass.Constexpr[int]):
        return self.dot_multi(w2, [n], sub, src, K, LPC, rows)[0]

    @cute.jit
    def spread(self, ptr0, ptr1, v0, v1, sub, LPC: cutlass.Constexpr[int], rows: cutlass.Constexpr[int]):
        """Store (v0, v1) into every CTA's copies: the column's LPC lanes split the peers."""
        if cutlass.const_expr(LPC >= CTAS):
            if sub < CTAS:
                st_peer(ptr0, v0, sub)
                if cutlass.const_expr(rows == 2):
                    st_peer(ptr1, v1, sub)
        else:
            for p in cutlass.range_constexpr(CTAS // LPC):
                peer = sub * (CTAS // LPC) + p
                st_peer(ptr0, v0, peer)
                if cutlass.const_expr(rows == 2):
                    st_peer(ptr1, v1, peer)

    @cute.jit
    def project(self, w2, src, dst, c, lane, warp, residual: cutlass.Constexpr[bool]):
        """dst[s, n] (+)= w2[n, :] . src[s, :], BF16, for this CTA's 32 columns (a warp: 4
        columns, 8 lanes each), broadcast to the cluster."""
        sub, col = lane % 8, lane // 8
        n = c * 32 + warp * 4 + col
        y0, y1 = self.dot_part(w2, n, sub, src, self.W, 8, 2)
        if cutlass.const_expr(residual):
            y0 = y0 + dst[0, n]
            y1 = y1 + dst[1, n]
        first = c * 32 + warp * 4
        spread4(at(dst, 0, first), at(dst, 1, first), bf(y0), bf(y1), lane, 2)

    @cute.kernel
    def kernel(self, args):
        (anchors, hq, hp, ctx, valid, base, cand, noise, temps, greedy, out, qout,
         qkv, wo, cq, co, gu, dn, sn, cn, mn, on, st, tokens, candw, cos, sin, eps, times) = args
        W, H, HD, L, S, E, POOL = self.W, self.H, self.HD, self.L, self.S, self.E, self.POOL
        c, r, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[1023] = _globaltimer()
        smem = cutlass.utils.SmemAllocator()
        x = alloc(smem, Float32, (2, W))
        xn = alloc(smem, Float32, (2, W))
        q = alloc(smem, Float32, (2, W))
        att = alloc(smem, Float32, (2, W))
        hm = alloc(smem, Float32, (2, 4 * W))
        hist = alloc(smem, Float32, (L, S, H, 2 * HD))
        part = alloc(smem, Float32, (CTAS, 2, HD + 4))
        sc2 = alloc(smem, Float32, (2, 128))
        vred = alloc(smem, Float32, (WARPS, 2, HD))
        vsm = alloc(smem, cutlass.Uint32, (128, HD // 2))
        corr = alloc(smem, Float32, (1, E))
        sc = alloc(smem, Float32, (POOL // CTAS,))
        stats = alloc(smem, Float32, (CTAS, 4))
        draw = alloc(smem, Float32, (CTAS, 2))
        red = alloc(smem, Float32, (32,))
        tok = alloc(smem, Int64, (1,))

        # ---- slot 0's streams
        if tid == 0:
            tok[0] = anchors[r]
        cute.arch.sync_threads()
        row = tokens[tok[0], tid].to(Float32)
        x[0, tid] = row
        x[1, tid] = bf(row + hq[r, 0, tid].to(Float32))
        cute.arch.sync_threads()
        cluster_sync()
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[0] = _globaltimer()

        for slot in cutlass.range(S, unroll=1):
            for j in cutlass.range_constexpr(L):
                # ---- QKV: 3 W columns, 96 per CTA; a warp 12 (3 x 4 columns, 8 lanes each)
                self.norm2(x, xn, sn[j, None], eps, red, tid, lane, warp)
                wq = qkv[j, slot, None, None]
                sub, col = lane % 8, lane // 8
                ns = [c * 96 + warp * 12 + it * 4 + col for it in range(3)]
                res = [(ns[it],) + tuple(d) for it, d in enumerate(self.dot_multi(wq, ns, sub, xn, W, 8, 2))]
                for it in cutlass.range_constexpr(3):
                    n, d0, d1 = res[it]
                    first = c * 96 + warp * 12 + it * 4
                    if first < W:
                        spread4(at(q, 0, first), at(q, 1, first), bf(d0), bf(d1), lane, 2)
                    else:
                        e = first - W
                        hp_ = at(hist, j, slot, e // (2 * HD), e % (2 * HD))
                        spread4(hp_, hp_, bf(d0), bf(d0), lane, 1)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 0] = _globaltimer()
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
                att[s, h * HD + 2 * lane] = bf(a0 / tot)
                att[s, h * HD + 2 * lane + 1] = bf(a1 / tot)
                cute.arch.sync_threads()
                self.project(wo[j, None, None], att, x, c, lane, warp, True)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 1] = _globaltimer()
                # ---- cross query (W columns, 32 per CTA)
                self.norm2(x, xn, cn[j, None], eps, red, tid, lane, warp)
                self.project(cq[j, slot, None, None], xn, q, c, lane, warp, False)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 2] = _globaltimer()
                # ---- context attention: CTA c = (head c // 2, window half c % 2)
                hh, half = c // 2, c % 2
                if warp < 4:
                    # a row per lane: its rotated key, both streams' scores
                    w = half * 128 + warp * 32 + lane
                    kv = cute.make_rmem_tensor(HD, Float32)
                    for m in cutlass.range_constexpr(HD // 8):
                        kk = load_bf16x8(at(ctx, r, w, j, hh * HD + m * 8), mutable=True)
                        for i in cutlass.range_constexpr(8):
                            kv[m * 8 + i] = kk[i]
                    cs = cute.make_rmem_tensor(HD // 2, Float32)
                    sn_ = cute.make_rmem_tensor(HD // 2, Float32)
                    for m in cutlass.range_constexpr(HD // 8):
                        a4 = load_f32x4(at(cos, w, m * 4), mutable=True)
                        b4 = load_f32x4(at(sin, w, m * 4), mutable=True)
                        for i in cutlass.range_constexpr(4):
                            cs[m * 4 + i] = a4[i]
                            sn_[m * 4 + i] = b4[i]
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    for d in cutlass.range_constexpr(HD // 2):
                        lo = kv[d] * cs[d] - kv[d + HD // 2] * sn_[d]
                        hi = kv[d + HD // 2] * cs[d] + kv[d] * sn_[d]
                        s0 = s0 + q[0, hh * HD + d] * lo + q[0, hh * HD + d + HD // 2] * hi
                        s1 = s1 + q[1, hh * HD + d] * lo + q[1, hh * HD + d + HD // 2] * hi
                    if valid[r, w] == 0:
                        s0 = Float32(NEG)
                        s1 = Float32(NEG)
                    sc2[0, warp * 32 + lane] = s0
                    sc2[1, warp * 32 + lane] = s1
                else:
                    # a value row per thread into shared memory (BF16 pairs)
                    vr = (warp - 4) * 32 + lane
                    for m in cutlass.range_constexpr(HD // 8):
                        words4 = load_vector(at(ctx, r, half * 128 + vr, j, W + hh * HD + m * 8))
                        store_words(at(vsm, vr, m * 4), words4, shared=True)
                cute.arch.sync_threads()
                # warps 0 / 1: stream 0 / 1 softmax statistics over the half's 128 rows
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
                cute.arch.sync_threads()
                # weighted values: warp -> 16 rows, lane -> dims 2 l, 2 l + 1 (one 4 B load a row)
                v00 = Float32(0.0)
                v01 = Float32(0.0)
                v10 = Float32(0.0)
                v11 = Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    lo_, hi_ = unpack_bf16(vsm[warp * 16 + i, lane])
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
                cute.arch.sync_threads()
                if tid < 2 * HD:
                    ss, dd = tid // HD, tid % HD
                    acc = Float32(0.0)
                    for w in cutlass.range_constexpr(WARPS):
                        acc = acc + vred[w, ss, dd]
                    nb = [cute.arch.shuffle_sync(acc, (lane // 4) * 4 + i) for i in range(4)]
                    if dd % 4 == 0:
                        for p in cutlass.range_constexpr(CTAS):
                            st_peer4(at(part, c, ss, dd), nb[0], nb[1], nb[2], nb[3], p)
                elif tid < 2 * HD + 2 * CTAS:
                    k2 = tid - 2 * HD
                    st_peer(at(part, c, k2 // CTAS, HD), red[2 * (k2 // CTAS)], k2 % CTAS)
                    st_peer(at(part, c, k2 // CTAS, HD + 1), red[2 * (k2 // CTAS) + 1], k2 % CTAS)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 3] = _globaltimer()
                # ---- combine the halves (every CTA), cross o-proj + residual
                for i in cutlass.range_constexpr(2):
                    e = tid + i * THREADS  # (stream, column) of 2 x W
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
                    att[se, colw] = bf(v)
                cute.arch.sync_threads()
                self.project(co[j, None, None], att, x, c, lane, warp, True)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 4] = _globaltimer()
                # ---- gate|up and SiLU(gate) * up: 128 hidden units per CTA; a warp 16 units in
                #      4 steps of 8 columns (4 units' gate and up), 4 lanes a column
                self.norm2(x, xn, mn[j, None], eps, red, tid, lane, warp)
                wg2 = gu[j, None, None]
                sub4, col8 = lane % 4, lane // 4
                for b2 in cutlass.range_constexpr(2):
                    us = [c * 128 + warp * 16 + (2 * b2 + it) * 4 + col8 // 2 for it in range(2)]
                    ns = [(col8 % 2) * (4 * W) + u for u in us]
                    for it, (g0, g1) in enumerate(self.dot_multi(wg2, ns, sub4, xn, W, 4, 2)):
                        g0, g1 = bf(g0), bf(g1)
                        # the neighbouring 4-lane group holds the same unit's other half
                        o0 = cute.arch.shuffle_sync_bfly(g0, 4)
                        o1 = cute.arch.shuffle_sync_bfly(g1, 4)
                        first = c * 128 + warp * 16 + (2 * b2 + it) * 4
                        spread4(at(hm, 0, first), at(hm, 1, first), bf(silu(g0) * o0), bf(silu(g1) * o1), lane, 2)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 5] = _globaltimer()
                # ---- down + residual: 32 columns per CTA, K = 4 W
                sub, col = lane % 8, lane // 8
                n = c * 32 + warp * 4 + col
                y0, y1 = self.dot_part(dn[j, None, None], n, sub, hm, 4 * W, 8, 2)
                first = c * 32 + warp * 4
                spread4(at(x, 0, first), at(x, 1, first), bf(y0 + x[0, n]), bf(y1 + x[1, n]), lane, 2)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 6] = _globaltimer()
            # ---- output head: correction = SiLU(hidden part + rmsnorm(draft stream) @ state_t), FP32
            v1 = x[1, tid]
            q1s = warp_sum(v1 * v1)
            if lane == 0:
                red[warp] = q1s
            cute.arch.sync_threads()
            t1 = Float32(0.0)
            for w in cutlass.range_constexpr(WARPS):
                t1 = t1 + red[w]
            xn[0, tid] = (v1 * cute.math.rsqrt(t1 / Float32(W) + eps)) * Float32(on[tid])
            cute.arch.sync_threads()
            sub, col = lane % 8, lane // 8
            n = c * 32 + warp * 4 + col
            y, _ = self.dot_part(st, n, sub, xn, W, 8, 1)
            y = y + hp[r, slot, n]
            cp = at(corr, 0, c * 32 + warp * 4)
            spread4(cp, cp, silu(y), silu(y), lane, 1)
            cluster_sync()
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L] = _globaltimer()
            # ---- the pool's scores: 256 candidates per CTA; a warp 32 in 4 steps of 8, 4 lanes each
            per = POOL // CTAS
            sub4, col8 = lane % 4, lane // 4
            ids = [cand[r, c * per + warp * (per // WARPS) + it * 8 + col8] for it in range(per // WARPS // 8)]
            bases = [base[r, slot, c * per + warp * (per // WARPS) + it * 8 + col8] for it in range(per // WARPS // 8)]
            steps = per // WARPS // 8
            for b2 in cutlass.range_constexpr(steps // 2):
                outs = self.dot_multi(candw, [ids[2 * b2], ids[2 * b2 + 1]], sub4, corr, E, 4, 1)
                for it in cutlass.range_constexpr(2):
                    local = warp * (per // WARPS) + (2 * b2 + it) * 8 + col8
                    if sub4 == 0:
                        sc[local] = bases[2 * b2 + it].to(Float32) + outs[it][0]
            cute.arch.sync_threads()
            # per-CTA statistics (warp 0): greedy best (value, then lowest index); the
            # sampled softmax's max and sum of exp(scores / T - max)
            if warp == 0:
                bv = Float32(NEG)
                bi = Int32(0)
                for i in cutlass.range_constexpr(per // 32):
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
                if cutlass.const_expr(self.sampled):
                    tinv = temps[r]
                    for i in cutlass.range_constexpr(per // 32):
                        mx = cute.arch.fmax(mx, sc[i * 32 + lane] / tinv)
                    for sh in cutlass.range_constexpr(5):
                        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 1 << sh))
                    for i in cutlass.range_constexpr(per // 32):
                        zz = zz + cute.math.exp(sc[i * 32 + lane] / tinv - mx)
                    zz = warp_sum(zz)
                if lane < CTAS:
                    st_peer(at(stats, c, 0), bv, lane)
                    st_peer(at(stats, c, 1), Float32(c * per + bi), lane)
                    st_peer(at(stats, c, 2), mx, lane)
                    st_peer(at(stats, c, 3), zz, lane)
            cluster_sync()
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L + 1] = _globaltimer()
            # the cluster's greedy best (lowest index on a tie) and softmax normalizer
            gbv = stats[0, 0]
            gbi = stats[0, 1]
            for p in cutlass.range_constexpr(1, CTAS):
                if (stats[p, 0] > gbv) | ((stats[p, 0] == gbv) & (stats[p, 1] < gbi)):
                    gbv = stats[p, 0]
                    gbi = stats[p, 1]
            choice = Int32(gbi)
            if cutlass.const_expr(self.sampled):
                gm = stats[0, 2]
                for p in cutlass.range_constexpr(1, CTAS):
                    gm = cute.arch.fmax(gm, stats[p, 2])
                gz = Float32(0.0)
                for p in cutlass.range_constexpr(CTAS):
                    gz = gz + stats[p, 3] * cute.math.exp(stats[p, 2] - gm)
                is_greedy = greedy[r] != 0
                tinv = temps[r]
                # q over this CTA's candidates; the draw's argmax of q / noise
                dv = Float32(-1.0)
                di = Int32(0)
                for i in cutlass.range_constexpr(per // THREADS if per >= THREADS else 1):
                    local = tid + i * THREADS
                    if local < per:
                        pidx = c * per + local
                        qq = cute.math.exp(sc[local] / tinv - gm) / gz
                        if is_greedy:
                            qv = Float32(0.0)
                            if pidx == choice:
                                qv = Float32(1.0)
                            qout[r, slot, pidx] = qv
                        else:
                            qout[r, slot, pidx] = qq
                        nz = cute.arch.fmax(noise[slot, r, pidx], Float32(TINY))
                        v = qq / nz
                        if v > dv:
                            dv = v
                            di = Int32(pidx)
                for sh in cutlass.range_constexpr(5):
                    ov = cute.arch.shuffle_sync_bfly(dv, 1 << sh)
                    oi = cute.arch.shuffle_sync_bfly(di, 1 << sh)
                    if (ov > dv) | ((ov == dv) & (oi < di)):
                        dv = ov
                        di = oi
                if lane == 0:
                    red[2 * warp] = dv
                    red[2 * warp + 1] = Float32(di)
                cute.arch.sync_threads()
                if warp == 0:
                    bestv = Float32(-1.0)
                    besti = Float32(0.0)
                    if lane < WARPS:
                        bestv = red[2 * lane]
                        besti = red[2 * lane + 1]
                    for sh in cutlass.range_constexpr(5):
                        wv_ = cute.arch.shuffle_sync_bfly(bestv, 1 << sh)
                        wi_ = cute.arch.shuffle_sync_bfly(besti, 1 << sh)
                        if (wv_ > bestv) | ((wv_ == bestv) & (wi_ < besti)):
                            bestv = wv_
                            besti = wi_
                    if lane < CTAS:
                        st_peer(at(draw, c, 0), bestv, lane)
                        st_peer(at(draw, c, 1), besti, lane)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + 7 * L + 2] = _globaltimer()
                dv = draw[0, 0]
                dvi = draw[0, 1]
                for p in cutlass.range_constexpr(1, CTAS):
                    if (draw[p, 0] > dv) | ((draw[p, 0] == dv) & (draw[p, 1] < dvi)):
                        dv = draw[p, 0]
                        dvi = draw[p, 1]
                if greedy[r] == 0:
                    choice = Int32(dvi)
            if tid == 0:
                tok[0] = cand[r, choice]
            cute.arch.sync_threads()
            if (c == 0) & (tid == 0):
                out[r * S + slot] = tok[0]
            # the next slot's streams
            if slot + 1 < S:
                row = tokens[tok[0], tid].to(Float32)
                x[0, tid] = row
                x[1, tid] = bf(row + hq[r, slot + 1, tid].to(Float32))
            cute.arch.sync_threads()
            cluster_sync()
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L + 3] = _globaltimer()


class ClusterRolloutKernelR4F(ClusterRolloutKernel):
    """The same rollout (lane maps, arithmetic, exchanges; outputs bitwise identical to
    ``ClusterRolloutKernel``) with less latency between its phases:

    * the layer loop is rolled: a slot's body is half the code, so it stays in the SM's
      instruction cache (the unrolled kernel misses it on every slot, and on the first slot
      fetches it from HBM: the verify between two rounds evicts it from L2);
    * at entry each CTA stages each layer's context keys (rotated) and values in shared
      memory: no slot changes them, so no context phase reads global memory;
    * each cluster barrier is split: a CTA arrives, issues the next phase's weight loads
      (they read no exchanged value), then waits;
    * no cluster barrier closes a slot: after the draw's (greedy: the pool's) exchange a CTA
      writes only its own shared memory until the next slot's first exchange, and every
      exchanged buffer is next written behind at least one later barrier;
    * ``local_query`` (default): no cluster barrier closes the cross query either. The
      context attention of CTA c reads only head c // 2's 64 query columns, so each CTA
      computes those itself (two 32-column groups, the same lanes, products and butterfly
      per column as the exchanging CTA, hence the same bits) into its own copy, and needs
      only a CTA barrier. Its other query columns keep the self-attention query, which
      nothing reads before the next layer's QKV exchange rewrites them (behind the context,
      combine, gate|up and down barriers). One cluster barrier fewer per layer and slot.
    """

    local_query = True

    @staticmethod
    def bar(load=None):
        """A cluster barrier; ``load`` (the next phase's weight loads) issues between the
        arrive and the wait."""
        cute.arch.cluster_arrive()
        out = None if load is None else load()
        cute.arch.cluster_wait()
        return out

    @cute.jit
    def load_cols(self, w2, ns, sub, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int]):
        """``dot_multi``'s weight loads (the same addresses, in the same order)."""
        CH = K // (8 * LPC)
        return [[load_bf16x8(at(w2, n, sub * 8 + m * 8 * LPC), mutable=True) for m in range(CH)] for n in ns]

    @cute.jit
    def dots(self, wv, sub, src, K: cutlass.Constexpr[int], LPC: cutlass.Constexpr[int], rows: cutlass.Constexpr[int]):
        """``dot_multi``'s products and sums on preloaded weights (the same order)."""
        CH = K // (8 * LPC)
        outs = []
        for ci in cutlass.range_constexpr(len(wv)):
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            for m in cutlass.range_constexpr(CH):
                k = sub * 8 + m * 8 * LPC
                for half in cutlass.range_constexpr(2):
                    x4 = smem_f32x4(at(src, 0, k + half * 4))
                    for i in cutlass.range_constexpr(4):
                        a0 = a0 + wv[ci][m][half * 4 + i] * x4[i]
                    if cutlass.const_expr(rows == 2):
                        y4 = smem_f32x4(at(src, 1, k + half * 4))
                        for i in cutlass.range_constexpr(4):
                            a1 = a1 + wv[ci][m][half * 4 + i] * y4[i]
            for sh in cutlass.range_constexpr(LPC.bit_length() - 1):
                a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 1 << sh)
                if cutlass.const_expr(rows == 2):
                    a1 = a1 + cute.arch.shuffle_sync_bfly(a1, 1 << sh)
            outs.append((a0, a1))
        return outs

    @cute.jit
    def project_pre(self, wv, src, dst, c, lane, warp, residual: cutlass.Constexpr[bool]):
        """``project`` on preloaded weights."""
        sub, col = lane % 8, lane // 8
        n = c * 32 + warp * 4 + col
        y0, y1 = self.dots(wv, sub, src, self.W, 8, 2)[0]
        if cutlass.const_expr(residual):
            y0 = y0 + dst[0, n]
            y1 = y1 + dst[1, n]
        first = c * 32 + warp * 4
        spread4(at(dst, 0, first), at(dst, 1, first), bf(y0), bf(y1), lane, 2)

    @cute.kernel
    def kernel(self, args):
        (anchors, hq, hp, ctx, valid, base, cand, noise, temps, greedy, out, qout,
         qkv, wo, cq, co, gu, dn, sn, cn, mn, on, st, tokens, candw, cos, sin, eps, times) = args
        W, H, HD, L, S, E, POOL = self.W, self.H, self.HD, self.L, self.S, self.E, self.POOL
        c, r, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[1023] = _globaltimer()
        smem = cutlass.utils.SmemAllocator()
        x = alloc(smem, Float32, (2, W))
        xn = alloc(smem, Float32, (2, W))
        q = alloc(smem, Float32, (2, W))
        att = alloc(smem, Float32, (2, W))
        hm = alloc(smem, Float32, (2, 4 * W))
        hist = alloc(smem, Float32, (L, S, H, 2 * HD))
        part = alloc(smem, Float32, (CTAS, 2, HD + 4))
        sc2 = alloc(smem, Float32, (2, 128))
        vred = alloc(smem, Float32, (WARPS, 2, HD))
        vsm = alloc(smem, cutlass.Uint32, (L, 128, HD // 2))
        krot = alloc(smem, Float32, (L, HD, 128))  # [layer, dim (lo 0..31, hi 32..63), row]
        kval = alloc(smem, Int32, (128,))
        corr = alloc(smem, Float32, (1, E))
        sc = alloc(smem, Float32, (POOL // CTAS,))
        stats = alloc(smem, Float32, (CTAS, 4))
        draw = alloc(smem, Float32, (CTAS, 2))
        red = alloc(smem, Float32, (32,))
        tok = alloc(smem, Int64, (1,))
        hh, half = c // 2, c % 2
        per = POOL // CTAS
        sub4, col8 = lane % 4, lane // 4
        # the pool's candidates (the block's: the same every slot)
        ids = [cand[r, c * per + warp * (per // WARPS) + it * 8 + col8] for it in range(per // WARPS // 8)]

        # ---- each layer's context keys, rotated, and values (no slot changes them)
        for j in cutlass.range_constexpr(L):
            if warp < 4:
                w = half * 128 + warp * 32 + lane
                kv = cute.make_rmem_tensor(HD, Float32)
                for m in cutlass.range_constexpr(HD // 8):
                    kk = load_bf16x8(at(ctx, r, w, j, hh * HD + m * 8), mutable=True)
                    for i in cutlass.range_constexpr(8):
                        kv[m * 8 + i] = kk[i]
                cs = cute.make_rmem_tensor(HD // 2, Float32)
                sn_ = cute.make_rmem_tensor(HD // 2, Float32)
                for m in cutlass.range_constexpr(HD // 8):
                    a4 = load_f32x4(at(cos, w, m * 4), mutable=True)
                    b4 = load_f32x4(at(sin, w, m * 4), mutable=True)
                    for i in cutlass.range_constexpr(4):
                        cs[m * 4 + i] = a4[i]
                        sn_[m * 4 + i] = b4[i]
                for d in cutlass.range_constexpr(HD // 2):
                    krot[j, d, warp * 32 + lane] = kv[d] * cs[d] - kv[d + HD // 2] * sn_[d]
                    krot[j, d + HD // 2, warp * 32 + lane] = kv[d + HD // 2] * cs[d] + kv[d] * sn_[d]
                if cutlass.const_expr(j == 0):
                    kval[warp * 32 + lane] = Int32(valid[r, w])
            else:
                vr = (warp - 4) * 32 + lane
                for m in cutlass.range_constexpr(HD // 8):
                    words4 = load_vector(at(ctx, r, half * 128 + vr, j, W + hh * HD + m * 8))
                    store_words(at(vsm, j, vr, m * 4), words4, shared=True)

        # ---- slot 0's streams
        if tid == 0:
            tok[0] = anchors[r]
        cute.arch.sync_threads()
        row = tokens[tok[0], tid].to(Float32)
        x[0, tid] = row
        x[1, tid] = bf(row + hq[r, 0, tid].to(Float32))
        cute.arch.sync_threads()
        cluster_sync()
        if cutlass.const_expr(self.profile):
            if (c == 0) & (r == 0) & (tid == 0):
                times[0] = _globaltimer()

        sub, col = lane % 8, lane // 8
        n_proj = c * 32 + warp * 4 + col
        ns_qkv = [c * 96 + warp * 12 + it * 4 + col for it in range(3)]
        # local_query: this CTA's head's query columns (the 32-column groups 2 hh, 2 hh + 1)
        ns_head = [(2 * hh + g) * 32 + warp * 4 + col for g in range(2)]
        for slot in cutlass.range(S, unroll=1):
            for j in cutlass.range(L, unroll=1):
                wq_v = self.load_cols(qkv[j, slot, None, None], ns_qkv, sub, W, 8)
                # ---- QKV (weights: wq_v)
                self.norm2(x, xn, sn[j, None], eps, red, tid, lane, warp)
                res = [(ns_qkv[it],) + tuple(d) for it, d in enumerate(self.dots(wq_v, sub, xn, W, 8, 2))]
                for it in cutlass.range_constexpr(3):
                    n, d0, d1 = res[it]
                    first = c * 96 + warp * 12 + it * 4
                    if first < W:
                        spread4(at(q, 0, first), at(q, 1, first), bf(d0), bf(d1), lane, 2)
                    else:
                        e = first - W
                        hp_ = at(hist, j, slot, e // (2 * HD), e % (2 * HD))
                        spread4(hp_, hp_, bf(d0), bf(d0), lane, 1)
                wo_v = self.bar(lambda: self.load_cols(wo[j, None, None], [n_proj], sub, W, 8))
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 0] = _globaltimer()
                # ---- history attention, o-proj + residual (weights: wo_v)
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
                att[s, h * HD + 2 * lane] = bf(a0 / tot)
                att[s, h * HD + 2 * lane + 1] = bf(a1 / tot)
                cute.arch.sync_threads()
                self.project_pre(wo_v, att, x, c, lane, warp, True)
                if cutlass.const_expr(self.local_query):
                    cq_v = self.bar(lambda: self.load_cols(cq[j, slot, None, None], ns_head, sub, W, 8))
                else:
                    cq_v = self.bar(lambda: self.load_cols(cq[j, slot, None, None], [n_proj], sub, W, 8))
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 1] = _globaltimer()
                # ---- cross query (weights: cq_v)
                self.norm2(x, xn, cn[j, None], eps, red, tid, lane, warp)
                if cutlass.const_expr(self.local_query):
                    # this head's 64 columns into this CTA's copy only (see the docstring)
                    for g, (y0, y1) in enumerate(self.dots(cq_v, sub, xn, W, 8, 2)):
                        if sub == 0:
                            q[0, ns_head[g]] = bf(y0)
                            q[1, ns_head[g]] = bf(y1)
                    co_v = self.load_cols(co[j, None, None], [n_proj], sub, W, 8)
                    cute.arch.sync_threads()
                else:
                    self.project_pre(cq_v, xn, q, c, lane, warp, False)
                    co_v = self.bar(lambda: self.load_cols(co[j, None, None], [n_proj], sub, W, 8))
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 2] = _globaltimer()
                # ---- context attention: CTA c = (head c // 2, window half c % 2), on the
                #      staged keys and values
                if warp < 4:
                    wl = warp * 32 + lane
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    for d in cutlass.range_constexpr(HD // 2):
                        lo = krot[j, d, wl]
                        hi = krot[j, d + HD // 2, wl]
                        s0 = s0 + q[0, hh * HD + d] * lo + q[0, hh * HD + d + HD // 2] * hi
                        s1 = s1 + q[1, hh * HD + d] * lo + q[1, hh * HD + d + HD // 2] * hi
                    if kval[wl] == 0:
                        s0 = Float32(NEG)
                        s1 = Float32(NEG)
                    sc2[0, wl] = s0
                    sc2[1, wl] = s1
                cute.arch.sync_threads()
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
                cute.arch.sync_threads()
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
                cute.arch.sync_threads()
                if tid < 2 * HD:
                    ss, dd = tid // HD, tid % HD
                    acc = Float32(0.0)
                    for w in cutlass.range_constexpr(WARPS):
                        acc = acc + vred[w, ss, dd]
                    nb = [cute.arch.shuffle_sync(acc, (lane // 4) * 4 + i) for i in range(4)]
                    if dd % 4 == 0:
                        for p in cutlass.range_constexpr(CTAS):
                            st_peer4(at(part, c, ss, dd), nb[0], nb[1], nb[2], nb[3], p)
                elif tid < 2 * HD + 2 * CTAS:
                    k2 = tid - 2 * HD
                    st_peer(at(part, c, k2 // CTAS, HD), red[2 * (k2 // CTAS)], k2 % CTAS)
                    st_peer(at(part, c, k2 // CTAS, HD + 1), red[2 * (k2 // CTAS) + 1], k2 % CTAS)
                ug_rows = [[(col8 % 2) * (4 * W) + c * 128 + warp * 16 + (2 * b2 + it) * 4 + col8 // 2 for it in range(2)] for b2 in range(2)]
                self.bar()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 3] = _globaltimer()
                # ---- combine the halves, cross o-proj + residual (weights: co_v)
                for i in cutlass.range_constexpr(2):
                    e = tid + i * THREADS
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
                    att[se, colw] = bf(v)
                cute.arch.sync_threads()
                self.project_pre(co_v, att, x, c, lane, warp, True)
                gu_v0 = self.bar(lambda: self.load_cols(gu[j, None, None], ug_rows[0], sub4, W, 4))
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 4] = _globaltimer()
                # ---- gate|up and SiLU(gate) * up (weights: gu_v0, then the second batch)
                self.norm2(x, xn, mn[j, None], eps, red, tid, lane, warp)
                for b2 in cutlass.range_constexpr(2):
                    if cutlass.const_expr(b2 == 0):
                        wv = gu_v0
                    else:
                        wv = self.load_cols(gu[j, None, None], ug_rows[1], sub4, W, 4)
                    for it, (g0, g1) in enumerate(self.dots(wv, sub4, xn, W, 4, 2)):
                        g0, g1 = bf(g0), bf(g1)
                        o0 = cute.arch.shuffle_sync_bfly(g0, 4)
                        o1 = cute.arch.shuffle_sync_bfly(g1, 4)
                        first = c * 128 + warp * 16 + (2 * b2 + it) * 4
                        spread4(at(hm, 0, first), at(hm, 1, first), bf(silu(g0) * o0), bf(silu(g1) * o1), lane, 2)
                dn_v = self.bar(lambda: self.load_cols(dn[j, None, None], [n_proj], sub, 4 * W, 8))
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 5] = _globaltimer()
                # ---- down + residual (weights: dn_v)
                y0, y1 = self.dots(dn_v, sub, hm, 4 * W, 8, 2)[0]
                first = c * 32 + warp * 4
                spread4(at(x, 0, first), at(x, 1, first), bf(y0 + x[0, n_proj]), bf(y1 + x[1, n_proj]), lane, 2)
                self.bar()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + j * 7 + 6] = _globaltimer()
            # ---- output head: correction = SiLU(hidden part + rmsnorm(draft stream) @ state_t), FP32
            v1 = x[1, tid]
            q1s = warp_sum(v1 * v1)
            if lane == 0:
                red[warp] = q1s
            cute.arch.sync_threads()
            t1 = Float32(0.0)
            for w in cutlass.range_constexpr(WARPS):
                t1 = t1 + red[w]
            xn[0, tid] = (v1 * cute.math.rsqrt(t1 / Float32(W) + eps)) * Float32(on[tid])
            cute.arch.sync_threads()
            st_v = self.load_cols(st, [n_proj], sub, W, 8)
            y, _ = self.dots(st_v, sub, xn, W, 8, 1)[0]
            y = y + hp[r, slot, n_proj]
            cp = at(corr, 0, c * 32 + warp * 4)
            spread4(cp, cp, silu(y), silu(y), lane, 1)
            steps = per // WARPS // 8
            bases = [base[r, slot, c * per + warp * (per // WARPS) + it * 8 + col8] for it in range(steps)]
            pool_v0 = self.bar(lambda: self.load_cols(candw, [ids[0], ids[1]], sub4, E, 4))
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L] = _globaltimer()
            # ---- the pool's scores: 256 candidates per CTA; a warp 32 in 4 steps of 8, 4 lanes each
            for b2 in cutlass.range_constexpr(steps // 2):
                if cutlass.const_expr(b2 == 0):
                    outs = self.dots(pool_v0, sub4, corr, E, 4, 1)
                else:
                    outs = self.dot_multi(candw, [ids[2 * b2], ids[2 * b2 + 1]], sub4, corr, E, 4, 1)
                for it in cutlass.range_constexpr(2):
                    local = warp * (per // WARPS) + (2 * b2 + it) * 8 + col8
                    if sub4 == 0:
                        sc[local] = bases[2 * b2 + it].to(Float32) + outs[it][0]
            cute.arch.sync_threads()
            if warp == 0:
                bv = Float32(NEG)
                bi = Int32(0)
                for i in cutlass.range_constexpr(per // 32):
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
                if cutlass.const_expr(self.sampled):
                    tinv = temps[r]
                    for i in cutlass.range_constexpr(per // 32):
                        mx = cute.arch.fmax(mx, sc[i * 32 + lane] / tinv)
                    for sh in cutlass.range_constexpr(5):
                        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 1 << sh))
                    for i in cutlass.range_constexpr(per // 32):
                        zz = zz + cute.math.exp(sc[i * 32 + lane] / tinv - mx)
                    zz = warp_sum(zz)
                if lane < CTAS:
                    st_peer(at(stats, c, 0), bv, lane)
                    st_peer(at(stats, c, 1), Float32(c * per + bi), lane)
                    st_peer(at(stats, c, 2), mx, lane)
                    st_peer(at(stats, c, 3), zz, lane)
            cluster_sync()
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L + 1] = _globaltimer()
            gbv = stats[0, 0]
            gbi = stats[0, 1]
            for p in cutlass.range_constexpr(1, CTAS):
                if (stats[p, 0] > gbv) | ((stats[p, 0] == gbv) & (stats[p, 1] < gbi)):
                    gbv = stats[p, 0]
                    gbi = stats[p, 1]
            choice = Int32(gbi)
            if cutlass.const_expr(self.sampled):
                gm = stats[0, 2]
                for p in cutlass.range_constexpr(1, CTAS):
                    gm = cute.arch.fmax(gm, stats[p, 2])
                gz = Float32(0.0)
                for p in cutlass.range_constexpr(CTAS):
                    gz = gz + stats[p, 3] * cute.math.exp(stats[p, 2] - gm)
                is_greedy = greedy[r] != 0
                tinv = temps[r]
                dv = Float32(-1.0)
                di = Int32(0)
                for i in cutlass.range_constexpr(per // THREADS if per >= THREADS else 1):
                    local = tid + i * THREADS
                    if local < per:
                        pidx = c * per + local
                        qq = cute.math.exp(sc[local] / tinv - gm) / gz
                        if is_greedy:
                            qv = Float32(0.0)
                            if pidx == choice:
                                qv = Float32(1.0)
                            qout[r, slot, pidx] = qv
                        else:
                            qout[r, slot, pidx] = qq
                        nz = cute.arch.fmax(noise[slot, r, pidx], Float32(TINY))
                        v = qq / nz
                        if v > dv:
                            dv = v
                            di = Int32(pidx)
                for sh in cutlass.range_constexpr(5):
                    ov = cute.arch.shuffle_sync_bfly(dv, 1 << sh)
                    oi = cute.arch.shuffle_sync_bfly(di, 1 << sh)
                    if (ov > dv) | ((ov == dv) & (oi < di)):
                        dv = ov
                        di = oi
                if lane == 0:
                    red[2 * warp] = dv
                    red[2 * warp + 1] = Float32(di)
                cute.arch.sync_threads()
                if warp == 0:
                    bestv = Float32(-1.0)
                    besti = Float32(0.0)
                    if lane < WARPS:
                        bestv = red[2 * lane]
                        besti = red[2 * lane + 1]
                    for sh in cutlass.range_constexpr(5):
                        wv_ = cute.arch.shuffle_sync_bfly(bestv, 1 << sh)
                        wi_ = cute.arch.shuffle_sync_bfly(besti, 1 << sh)
                        if (wv_ > bestv) | ((wv_ == bestv) & (wi_ < besti)):
                            bestv = wv_
                            besti = wi_
                    if lane < CTAS:
                        st_peer(at(draw, c, 0), bestv, lane)
                        st_peer(at(draw, c, 1), besti, lane)
                cluster_sync()
                if cutlass.const_expr(self.profile):
                    if (c == 0) & (r == 0) & (tid == 0):
                        times[1 + slot * (7 * L + 4) + 7 * L + 2] = _globaltimer()
                dv = draw[0, 0]
                dvi = draw[0, 1]
                for p in cutlass.range_constexpr(1, CTAS):
                    if (draw[p, 0] > dv) | ((draw[p, 0] == dv) & (draw[p, 1] < dvi)):
                        dv = draw[p, 0]
                        dvi = draw[p, 1]
                if greedy[r] == 0:
                    choice = Int32(dvi)
            if tid == 0:
                tok[0] = cand[r, choice]
            cute.arch.sync_threads()
            if (c == 0) & (tid == 0):
                out[r * S + slot] = tok[0]
            # the next slot's streams (this CTA's own copy; see the class docstring)
            if slot + 1 < S:
                row = tokens[tok[0], tid].to(Float32)
                x[0, tid] = row
                x[1, tid] = bf(row + hq[r, slot + 1, tid].to(Float32))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.profile):
                if (c == 0) & (r == 0) & (tid == 0):
                    times[1 + slot * (7 * L + 4) + 7 * L + 3] = _globaltimer()


def r4f_enabled() -> bool:
    """A/B switch while R4-F is measured (removed before merge): "0" builds the v5mk
    ``ClusterRolloutKernel``; anything else (default) the latency-hidden one."""
    return os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_R4F", "1") != "0"


def local_query_enabled() -> bool:
    """A/B switch (removed before merge): "0" keeps R4-F's cross-query exchange and its
    cluster barrier (``ClusterRolloutKernelR4F.local_query``)."""
    return os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT_LOCAL_QUERY", "1") != "0"


@cache
def compile_rollout(width, heads, layers, slots, emb, window, pool, sampled, vocab, profile=False, hidden=False,
                    local_query=True):
    kind = ClusterRolloutKernelR4F if hidden else ClusterRolloutKernel
    k = kind(width=width, heads=heads, layers=layers, slots=slots, emb=emb,
             window=window, pool=pool, sampled=sampled, profile=profile)
    if hidden:
        k.local_query = bool(local_query)
    W, L, S = width, layers, slots
    f32, i64, u8 = torch.float32, torch.int64, torch.uint8
    per_round = (
        dynamic_fake(1, i64),  # anchors [bs]
        dynamic_fake(3),  # hidden query [bs, S, W]
        dynamic_fake(3, f32),  # hidden part [bs, S, E]
        dynamic_fake(4),  # context [bs, WIN, L, 2 W]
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
    return cute.compile(k, *per_round, *weights, cutlass.Float32(1e-5), times, make_fake_stream())


# The 16-CTA rollout (``corrector_cluster16``) serves draft graphs of up to this many
# requests: one non-portable 16-CTA cluster per request, all co-resident on a GB300 (148
# SMs); larger batches would run a second wave of clusters and keep R4-F's 8-CTA kernel.
MAX_BS16 = 7

# Selective dispatch: the (corrected slots, draft-graph batch) pairs at which the 16-CTA
# rollout runs; every other pair keeps R4-F's kernel. The kernel saves ~100 us (K7) /
# ~57 us (K4) per round at every batch in isolation, but in serving the step gain is not
# uniform: decode-only A/B vs v12mk-r2 (golden AL, b4a953f1) K7 b1 -0.054, b2 -0.149,
# b4 -0.054 ms; K4 b1 -0.063, b2 -0.036, b4 +0.059 ms. K5 (5 slots) from the v13mk 2 x 2
# screening A/B (69befac4, golden AL, 2 lanes): b1 -0.017, b2 -0.060, b3 +0.039, b4 -0.112 ms.
# K5 and K7 now run it at every batch up to MAX_BS16 (R12 draft coverage): the kernel is
# the same and proposes R4-F's tokens; in isolation it saves ~75 us (K5) / ~100 us (K7) a
# round at every batch of one wave (b1-b7), and b3's in-engine +0.039 ms was inside its
# lanes' spread (-0.039, +0.116). K5 b3 is 27 % of c64 1P5D's decode busy time and b5-b7
# carry the c96 band.
# Static and keyed only on the slot count and the graph's batch size: deterministic, the
# same on every rank, and fixed at capture.
ROLLOUT16_BATCHES = {
    4: (1, 2),
    5: (1, 2, 3, 4, 5, 6, 7),
    7: (1, 2, 3, 4, 5, 6, 7),
}
# A/B switch: "0" R4-F everywhere, "all" the 16-CTA kernel at every batch <= MAX_BS16
# (b4a953f1's dispatch), or a table "K:b,b-b;K:..." replacing ROLLOUT16_BATCHES.
ROLLOUT16_ENV = "SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT16"


def _batches(spec: str) -> tuple[int, ...]:
    out = []
    for part in filter(None, (s.strip() for s in spec.split(","))):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return tuple(out)


def rollout16_batches(slots: int, env=None) -> frozenset[int]:
    """The draft-graph batch sizes at which the 16-CTA rollout serves ``slots`` corrected
    slots (ROLLOUT16_BATCHES unless ``SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT16`` overrides it),
    clipped to 1..MAX_BS16."""
    value = (os.environ if env is None else env).get(ROLLOUT16_ENV, "").strip()
    if value == "0":
        return frozenset()
    if value == "all":
        table = {int(slots): tuple(range(1, MAX_BS16 + 1))}
    elif value:
        table = {}
        for entry in filter(None, (s.strip() for s in value.split(";"))):
            k, _, spec = entry.partition(":")
            table[int(k)] = _batches(spec)
    else:
        table = ROLLOUT16_BATCHES
    return frozenset(b for b in table.get(int(slots), ()) if 1 <= b <= MAX_BS16)


class ClusterRollout:
    """The rollout on the cluster kernel (one 8-CTA cluster per request, or one 16-CTA
    cluster per request at the batches of ``rollout16_batches``, all <= ``MAX_BS16``); the
    weights rearranged output-major from SGLang's ``_RolloutPlan``."""

    @staticmethod
    def refusals(*, width, heads, head_dim, slots, pool, window, emb, max_bs, sms) -> list[str]:
        """Why this kernel cannot run a rollout (empty: it can). Its lane maps are built
        for the v2 corrector's shapes; a batch needs one 8-CTA cluster per request."""
        reasons = []
        if (width, heads, head_dim) != (256, 4, 64):
            reasons.append(f"corrector width {width} with {heads} heads (the kernel maps 256 = 4 x 64)")
        if window != 256:
            reasons.append(f"context window {window} (the kernel maps 256)")
        if emb != 256:
            reasons.append(f"projector emb dim {emb} (the kernel maps 256)")
        if pool <= 0 or pool % (CTAS * WARPS * 8 * 2):
            reasons.append(f"candidate pool {pool} (a multiple of {CTAS * WARPS * 8 * 2})")
        if not 1 <= slots <= 8:
            reasons.append(f"{slots} corrected slots (the history holds 1 to 8)")
        if max_bs * CTAS > sms:
            reasons.append(f"draft graphs up to batch {max_bs} ({max_bs} x {CTAS} CTAs on {sms} SMs)")
        return reasons

    def __init__(self, *, plan, corrector, embed_proj, token_inputs, slots: int,
                 pool: int, sampled: bool):
        blocks = plan.blocks
        dev = token_inputs.device
        w = int(plan.width)
        hidden = embed_proj[0].weight.shape[1] - w
        self.slots, self.pool, self.sampled = int(slots), int(pool), bool(sampled)
        stack = lambda name: torch.stack([getattr(b, name) for b in blocks])
        om = lambda t: t.transpose(-1, -2).contiguous()
        self.qkv = om(stack("query_key_value_t"))  # [L, S, 3W, W]
        self.wo, self.cq = om(stack("self_out_t")), om(stack("cross_query_t"))
        self.co, self.gu, self.dn = om(stack("cross_out_t")), om(stack("gate_up_t")), om(stack("down_t"))
        norms = lambda name: torch.stack([getattr(b, name).weight for b in corrector.blocks]).contiguous()
        self.sn, self.cn, self.mn = norms("self_norm"), norms("cross_norm"), norms("mlp_norm")
        self.on = corrector.output_norm.weight.contiguous()
        self.st = embed_proj[0].weight[:, hidden:].contiguous()  # [E, W]
        self.tokens = token_inputs.contiguous()
        self.candw = embed_proj[2].weight
        self.cos, self.sin = plan.context_cos.contiguous(), plan.context_sin.contiguous()
        self.eps = cutlass.Float32(float(corrector.output_norm.eps))
        # R4-F: the latency-hidden kernel (bitwise the same outputs), unless switched off.
        self.hidden = r4f_enabled()
        self.local_query = self.hidden and local_query_enabled()
        self.variant = ("r4f+lq" if self.local_query else "r4f") if self.hidden else "v5mk"
        self.code = compile_rollout(
            w, w // corrector.head_dim, len(blocks), self.slots, int(embed_proj[0].weight.shape[0]),
            int(corrector.context_window), self.pool, self.sampled, int(token_inputs.shape[0]),
            hidden=self.hidden, local_query=self.local_query,
        )
        self.weights = tuple(to_cute(t) for t in (
            self.qkv, self.wo, self.cq, self.co, self.gu, self.dn, self.sn, self.cn, self.mn,
            self.on, self.st, self.tokens, self.candw)) + (to_cute(self.cos, 4), to_cute(self.sin, 4))
        f32 = dict(dtype=torch.float32, device=dev)
        self.dummy_noise = torch.zeros((1, 1, pool), **f32)
        self.dummy_q = torch.zeros((1, 1, pool), **f32)
        self.dummy_t = torch.ones((1,), **f32)
        self.dummy_g = torch.ones((1,), dtype=torch.uint8, device=dev)
        self.device = dev
        self.times = torch.zeros((1024,), dtype=torch.int64, device=dev)
        self._shape = (w, w // corrector.head_dim, len(blocks), self.slots, int(embed_proj[0].weight.shape[0]),
                       int(corrector.context_window), self.pool, self.sampled, int(token_inputs.shape[0]))
        # R6-H04: the 16-CTA kernel (weights streamed through a shared-memory ring ahead of
        # use, mbarrier exchanges) for batches of up to MAX_BS16 requests where its lane maps
        # fit (``refusals16``); R4-F's kernel serves the rest. Built here, with the scratch of
        # each request's gathered pool rows.
        from .corrector_cluster16 import compile_rollout16, refusals16

        self.why16 = refusals16(width=w, heads=w // corrector.head_dim, head_dim=int(corrector.head_dim),
                                slots=self.slots, pool=self.pool, window=int(corrector.context_window),
                                emb=int(embed_proj[0].weight.shape[0]), layers=len(blocks))
        # v13mk: only at the batches of ROLLOUT16_BATCHES for this slot count.
        self.batches16 = frozenset() if (self.why16 or not self.hidden) else rollout16_batches(self.slots)
        self.max_bs16 = max(self.batches16, default=0)
        self.code16 = None
        # R13: the 16-CTA kernel's context layout (restage_context): the flat source index of
        # each element of [L, key / value, H, WIN, HD], keys chunk-swizzled; and its cos / sin
        # tables with the same chunk swizzle ([WIN, 32] FP32: 8 chunks of 4 a row)
        win, hd = int(corrector.context_window), int(corrector.head_dim)
        nl, nh = len(blocks), w // hd
        if not self.why16 and self.hidden:
            li, kv, hi, wi, ch, e = torch.meshgrid(
                *(torch.arange(n) for n in (nl, 2, nh, win, hd // 8, 8)), indexing="ij")
            src_ch = torch.where(kv == 0, ch ^ (wi % 8), ch)
            self.ctx16_index = (((wi * nl + li) * 2 + kv) * w + hi * hd + src_ch * 8 + e).reshape(-1).to(dev)
            self.ctx16_shape = (nl, 2, nh, win, hd)
            rows = torch.arange(win)[:, None]
            swz = ((torch.arange(8)[None, :] ^ (rows % 8)) * 4)[:, :, None] + torch.arange(4)
            swz = swz.reshape(win, 32).to(dev)
            self.cos16 = torch.gather(self.cos, 1, swz).contiguous()
            self.sin16 = torch.gather(self.sin, 1, swz).contiguous()
            self.weights16 = self.weights[:-2] + (to_cute(self.cos16, 4), to_cute(self.sin16, 4))
        if self.max_bs16:
            self.code16 = compile_rollout16(*self._shape)
            self.prow = torch.empty((self.max_bs16, self.pool, int(embed_proj[0].weight.shape[0])),
                                    dtype=torch.bfloat16, device=dev)

    def profiled(self):
        """Development: recompile with CTA (0, 0)'s per-phase timestamps in ``times``."""
        self.code = compile_rollout(
            *self._shape, profile=True, hidden=self.hidden, local_query=self.local_query
        )
        if self.code16 is not None:
            from .corrector_cluster16 import compile_rollout16

            self.code16 = compile_rollout16(*self._shape, profile=True)

    def serves16(self, bs: int) -> bool:
        """Whether a batch of ``bs`` requests runs the 16-CTA kernel."""
        return int(bs) in self.batches16

    def restage_context(self, context, out=None):
        """The 16-CTA kernel's context layout: [bs, WIN, L, 2 W] (keys | values, head-major)
        as [bs, L, key / value, H, WIN, HD], so each context CTA's keys and values of a layer
        are one contiguous 16 KB slab (bulk copies at entry); a key row's 16 B chunk m is
        stored at chunk m ^ (row % 8) (bank-conflict-free row reads). One gather kernel; into
        ``out`` when given. Exact (a permutation)."""
        bs = context.shape[0]
        flat = context.reshape(bs, -1)
        if out is None:
            return flat.index_select(1, self.ctx16_index).view(bs, *self.ctx16_shape)
        torch.index_select(flat, 1, self.ctx16_index, out=out.view(bs, -1))
        return out

    def run(self, *, anchors, hidden_query, hidden_part, context, valid, base,
            candidate_ids, noise, temperatures, greedy, out, q_out, context16=None) -> None:
        """``context16``: the context already in ``restage_context``'s layout (the draft graph
        stages it on its forked stream); else the 16-CTA path restages it in line."""
        bs = anchors.shape[0]
        sampled = self.sampled
        def d(t, align=16):
            # a size-1 dim may carry any stride; the kernel's layouts want unit innermost
            if t.shape[-1] == 1 and t.stride(-1) != 1:
                t = t.as_strided(t.shape, (*t.stride()[:-1], 1))
            return to_cute(t, align).mark_layout_dynamic(leading_dim=t.ndim - 1)
        args = (
            d(anchors, 8), d(hidden_query), d(hidden_part), d(context), d(valid, 1), d(base),
            d(candidate_ids, 8),
            d(noise if sampled else self.dummy_noise),
            d(temperatures if sampled else self.dummy_t, 4),
            d(greedy if sampled else self.dummy_g, 1),
            d(out, 8),
            d(q_out if sampled else self.dummy_q),
        )
        if bs in self.batches16:
            ctx16 = self.restage_context(context) if context16 is None else context16
            args16 = args[:3] + (d(ctx16),) + args[4:]
            self.code16(*args16, *self.weights16, self.eps, to_cute(self.times, 8), d(self.prow[:bs]),
                        stream(self.device))
            return
        self.code(*args, *self.weights, self.eps, to_cute(self.times, 8), stream(self.device))
