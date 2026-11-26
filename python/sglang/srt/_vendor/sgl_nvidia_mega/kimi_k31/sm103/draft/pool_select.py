# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The corrector head's candidate selection, one CuTe launch per stage: per request, the
top ``K`` of the max over the draft slots, by radix select on the BF16 maxima's 16-bit
order keys, in one 8-CTA cluster.

Each CTA keys its slice of the row (thread t: ``E`` consecutive elements); an 8-bit
histogram of the keys' high bytes and one of the low bytes inside the threshold's high
byte are each summed over the cluster (DSMEM), so every CTA finds the same threshold
``T``. Every key above ``T`` is taken, and of the keys equal to ``T`` the lowest indices;
the taken elements are compacted in index order (CTA prefix counts over DSMEM, block
scans inside a CTA). The selection is ``torch.topk``'s set except where values tie at the
threshold (topk's choice there is unspecified; here the lowest indices; -0.0 orders below
+0.0), and it is deterministic, so every rank selecting from the same rows selects the
same candidates.

``SelectRank`` (stage 1): a rank's [bs, slots, shard] logits -> its published row per
request: the taken candidates' slot logits [slots, K], then their global ids [K] int32.
``SelectPool`` (stage 2): the gathered rows [bs, world, slots + 2, K] -> the pool's base
logits [bs, slots, POOL] and ids [bs, POOL] int64.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import dynamic_fake, stream, to_cute
from ..k3.common.primitives import alloc, asm, at, launch, float_bits

CTAS = 8
THREADS = 256
WARPS = THREADS // 32


@asm(Int32)
def shared_add(address, value):
    return "atom.shared.add.u32 $0,[$1],$2;", "=r,r,r,~{memory}", (address, Int32(value))


@asm()
def st_peer_u32(pointer, value, peer):
    code = "{ .reg .b32 dst; mapa.shared::cluster.u32 dst,$0,$2; st.shared::cluster.u32 [dst],$1; }"
    return code, "r,r,r,~{memory}", (pointer, Int32(value), Int32(peer))


@cute.jit
def cluster_sync():
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()


@cute.jit
def key16(value):
    """Unsigned order key of a BF16 value (given exactly as FP32)."""
    bits = (float_bits(value) >> 16) & Int32(0xFFFF)
    out = bits | Int32(0x8000)
    if (bits & Int32(0x8000)) != 0:
        out = Int32(0xFFFF) - bits
    return out


@cute.jit
def block_scan(value, lane, warp, counts):
    """(exclusive prefix over the block's threads in order, block total); ``counts`` is
    WARPS words of shared memory; two barriers."""
    scan = value
    for shift in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_up(scan, 1 << shift)
        if lane >= 1 << shift:
            scan += other
    if lane == 31:
        counts[warp] = scan
    cute.arch.sync_threads()
    before = scan - value
    total = Int32(0)
    for w in cutlass.range_constexpr(WARPS):
        if warp > w:
            before += counts[w]
        total += counts[w]
    cute.arch.sync_threads()
    return before, total


class ClusterSelect:
    """Grid (8, bs), cluster (8, 1), 256 threads. ``mode`` "rank" or "pool"."""

    def __init__(self, *, mode, slots, k, n, top, world=1):
        """k: a row's candidates per rank (the published row's width per slot); top: how
        many to select; n: the row's elements."""
        self.mode, self.S, self.K, self.N, self.world, self.TOP = mode, slots, k, n, world, top
        self.chunk = n // CTAS
        self.E = self.chunk // THREADS
        assert n % (CTAS * THREADS) == 0 and self.E >= 1

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (CTAS, args[0].shape[0], 1), THREADS, CTAS, pdl=False)

    @cute.jit
    def value(self, src, r, j, s):
        """Slot s's BF16 logit of element j (FP32)."""
        if cutlass.const_expr(self.mode == "rank"):
            return src[r, s, j].to(Float32)
        else:
            w, p = j // self.K, j % self.K
            return src[r, (w * (self.S + 2) + s) * self.K + p].to(Float32)

    @cute.jit
    def threshold(self, hist, allh, need, c, tid, lane, warp, counts, found):
        """Sum the cluster's histograms; the bin holding the ``need``-th largest and the
        count above it, in found[0], found[1]."""
        for p in cutlass.range_constexpr(CTAS):
            st_peer_u32(at(allh, c, tid), hist[tid], p)
        cluster_sync()
        b = 255 - tid  # thread t scans bins from the top
        total = Int32(0)
        for p in cutlass.range_constexpr(CTAS):
            total += allh[p, b]
        before, _ = block_scan(total, lane, warp, counts)
        if (before < need) & (before + total >= need):
            found[0] = b
            found[1] = before
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(self, args):
        if cutlass.const_expr(self.mode == "rank"):
            src, row_bf, row_i32, num_org, vocab_start = args
        else:
            src, src_i32, base, cand = args
        S, K, E, TOP = self.S, self.K, self.E, self.TOP
        c, r, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        # A peer's shared memory may be written only once the peer has started: arrive
        # here, wait before the first DSMEM store (the keys' loads overlap the barrier).
        cute.arch.cluster_arrive_relaxed()
        smem = cutlass.utils.SmemAllocator()
        hist = alloc(smem, Int32, (256,))
        allh = alloc(smem, Int32, (CTAS, 256))
        cnt = alloc(smem, Int32, (CTAS, 2))
        counts = alloc(smem, Int32, (WARPS,))
        found = alloc(smem, Int32, (4,))
        first = c * self.chunk + tid * E
        n_valid = Int32(self.N)
        if cutlass.const_expr(self.mode == "rank"):
            n_valid = num_org
        keys = cute.make_rmem_tensor(E, Int32)
        for e in cutlass.range_constexpr(E):
            j = first + e
            best = self.value(src, r, j, 0)
            for s in cutlass.range_constexpr(1, S):
                best = cute.arch.fmax(best, self.value(src, r, j, s))
            keys[e] = Int32(-1)
            if j < n_valid:
                keys[e] = key16(best)
        hist[tid] = Int32(0)
        cute.arch.sync_threads()
        for e in cutlass.range_constexpr(E):
            if keys[e] >= 0:
                shared_add(at(hist, keys[e] >> 8), 1)
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        self.threshold(hist, allh, Int32(TOP), c, tid, lane, warp, counts, found)
        hb, above_b = found[0], found[1]
        cluster_sync()  # every CTA read allh before it is reused
        hist[tid] = Int32(0)
        cute.arch.sync_threads()
        for e in cutlass.range_constexpr(E):
            if (keys[e] >= 0) & ((keys[e] >> 8) == hb):
                shared_add(at(hist, keys[e] & 255), 1)
        cute.arch.sync_threads()
        self.threshold(hist, allh, Int32(TOP) - above_b, c, tid, lane, warp, counts, found)
        lb, above_l = found[0], found[1]
        thr = hb * 256 + lb
        take_eq = Int32(TOP) - above_b - above_l
        # this CTA's counts above / at the threshold, to the cluster
        gt = Int32(0)
        eq = Int32(0)
        for e in cutlass.range_constexpr(E):
            if keys[e] > thr:
                gt += 1
            if keys[e] == thr:
                eq += 1
        eq_before_t, eq_c = block_scan(eq, lane, warp, counts)
        gt_before_t, gt_c = block_scan(gt, lane, warp, counts)
        if tid < CTAS:
            st_peer_u32(at(cnt, c, 0), gt_c, tid)
            st_peer_u32(at(cnt, c, 1), eq_c, tid)
        cluster_sync()
        eq_prev = Int32(0)
        sel_prev = Int32(0)
        for p in cutlass.range_constexpr(CTAS):
            if p < c:
                taken = take_eq - eq_prev
                if taken < 0:
                    taken = Int32(0)
                if taken > cnt[p, 1]:
                    taken = cnt[p, 1]
                sel_prev += cnt[p, 0] + taken
                eq_prev += cnt[p, 1]
        my_quota = take_eq - eq_prev
        # this thread's taken elements, and their output positions (index order)
        sel = Int32(0)
        rank_eq = eq_before_t
        for e in cutlass.range_constexpr(E):
            if (keys[e] > thr) | ((keys[e] == thr) & (rank_eq < my_quota)):
                sel += 1
            if keys[e] == thr:
                rank_eq += 1
        sel_before_t, _ = block_scan(sel, lane, warp, counts)
        pos = sel_prev + sel_before_t
        rank_eq = eq_before_t
        for e in cutlass.range_constexpr(E):
            j = first + e
            take = (keys[e] > thr) | ((keys[e] == thr) & (rank_eq < my_quota))
            if keys[e] == thr:
                rank_eq += 1
            # positions stay below TOP when every CTA found the same threshold; the bound
            # keeps a write inside the row regardless
            if take & (pos < Int32(TOP)):
                if cutlass.const_expr(self.mode == "rank"):
                    for s in cutlass.range_constexpr(S):
                        row_bf[r, s * K + pos] = src[r, s, j]
                    row_i32[r, (S * K) // 2 + pos] = j + vocab_start
                else:
                    w, p = j // K, j % K
                    for s in cutlass.range_constexpr(S):
                        base[r, s, pos] = src[r, (w * (S + 2) + s) * K + p]
                    cand[r, pos] = Int64(src_i32[r, (w * (S + 2) * K + S * K) // 2 + p])
                pos += 1


@cache
def compile_select_rank(slots, k, shard):
    kernel = ClusterSelect(mode="rank", slots=slots, k=k, n=shard, top=k)
    args = (dynamic_fake(3), dynamic_fake(2), dynamic_fake(2, torch.int32), Int32(0), Int32(0))
    return cute.compile(kernel, *args, make_fake_stream())


@cache
def compile_select_pool(slots, k, world, pool):
    kernel = ClusterSelect(mode="pool", slots=slots, k=k, n=world * k, top=pool, world=world)
    args = (dynamic_fake(2), dynamic_fake(2, torch.int32), dynamic_fake(3), dynamic_fake(2, torch.int64))
    return cute.compile(kernel, *args, make_fake_stream())


def _d(t, align=16):
    return to_cute(t, align).mark_layout_dynamic(leading_dim=t.ndim - 1)


def select_rank(logits: torch.Tensor, row: torch.Tensor, keys=None, *, num_org: int,
                vocab_start: int, k: int) -> None:
    """``logits`` [bs, slots, shard] BF16 (contiguous) -> ``row`` [bs, (slots + 2) k] BF16."""
    bs, slots, shard = logits.shape
    code = compile_select_rank(slots, k, shard)
    code(_d(logits), _d(row), _d(row.view(torch.int32), 4), Int32(num_org), Int32(vocab_start),
         stream(logits.device))


def select_pool(gathered: torch.Tensor, base: torch.Tensor, cand: torch.Tensor, keys=None, *,
                world: int, slots: int, k: int, pool: int) -> None:
    """``gathered`` [bs, >= world (slots + 2) k] BF16 rows -> ``base`` [bs, slots, pool]
    BF16 and ``cand`` [bs, pool] int64."""
    code = compile_select_pool(slots, k, world, pool)
    code(_d(gathered), _d(gathered.view(torch.int32), 4), _d(base), _d(cand, 8), stream(gathered.device))
