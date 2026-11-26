# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""MoE front: the weight-stationary [router shard; down shard] GEMM publishes logits
and the latent shard into a multicast mailbox row; the routing kernel polls all 896
logits, ranks the top16 (sigmoid + bias, renormalized) and Lamport-copies the latent."""

import functools

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, stream, to_cute
from ..common.mailbox import (
    poll,
    rearm,
    rearm_fence,
    rearm_fence_end,
)
from ..common.policy import batch_table
from ..common.primitives import (
    alloc,
    asm,
    bits_float,
    float_bits,
    launch,
    redux,
    store_words,
    view,
)
from ..gemm.projection import PreparedProjection
from ..gemm.ws_gemm import WsGemm
from .experts import PLAN_BYTES, plan_b8, plan_chunk
from .experts_runtime import claimed_pairs
from .projection import Fp32FrontGemm
from .routing import router_add
from .routing import router_sigmoid as sigmoid
from .routing import router_weight
from .shared import compile_down, compile_shared, situ, weight_maps
from .tail_runtime import CAP


@asm(Int32)
def shared_add(address, value):
    code = "atom.shared.add.u32 $0,[$1],$2;"
    return code, "=r,r,r,~{memory}", (address, Int32(value))


@cute.jit
def ordered(score):
    """Stock monotone key: NaNs become -1e30 and signed zeros share a key."""
    score = score if score == score else c.Float32(-1e30)
    score = c.Float32(0) if score == 0 else score
    bits = Uint32(float_bits(score))
    key = ~bits if (bits & Uint32(0x80000000)) != 0 else bits | Uint32(0x80000000)
    return key


class RouteSitu:
    def __init__(
        self, batch, shared, renorm, early, roles, polled, plan=False, deadline_ns=0,
        bounded=False, fp32=False,
    ):  # fmt: skip
        # B>8: few registers, so routing CTAs co-reside with the front and the fused
        # shared expert, and polled logits skip the front's completion wait.
        self.fp32 = fp32
        self.lean = batch > 8
        self.batch, self.shared, self.experts, self.renorm = batch, shared, 896, renorm
        # early: release the persistent experts at entry (safe once down drains first);
        # polled: logits arrive as FP32 words in mailbox columns [3584, 5376) (Lamport);
        # plan: the copy role also writes the latent as MXFP8 into the experts' plan.
        self.early, self.polled, self.plan = early, polled, plan
        self.deadline_ns = deadline_ns
        self.bounded = bounded and polled
        self.roles = tuple(r for r, on in zip(("route", "copy", "situ"), roles) if on)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, len(self.roles) * self.batch, 256)

    @cute.kernel
    def kernel(self, args):
        logits, bias, ids, weights, mailbox, latent, gate_up, hidden = args[0:8]
        scale, beta, linear_beta = args[8:11]
        plan = args[11] if self.plan else None
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        token, role = cta % self.batch, cta // self.batch
        if c.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        for r in c.range_constexpr(len(self.roles)):
            if role == r:
                if c.const_expr(self.roles[r] == "route"):
                    self.route(logits, bias, ids, weights, scale, token, tid, mailbox)
                elif c.const_expr(self.roles[r] == "copy"):
                    # Lamport: no dependency wait; the sentinel poll is the barrier.
                    base = (
                        mailbox.iterator
                        + token * mailbox.shape[2]
                        + tid * (16 if self.fp32 else 8)
                    )
                    if tid < 192:
                        self.copy(base, latent, token, tid, 2, plan)
                    else:
                        self.copy(base, latent, token, tid, 1, plan)
                else:
                    cute.arch.griddepcontrol_wait()
                    rounds = (self.shared + 255) // 256  # issue every load first
                    pair = cute.make_rmem_tensor((rounds, 2), c.Float32)
                    for i in c.range_constexpr(rounds):
                        if tid + 256 * i < self.shared:
                            pair[i, 0] = gate_up[token, tid + 256 * i]
                            pair[i, 1] = gate_up[token, self.shared + tid + 256 * i]
                    for i in c.range_constexpr(rounds):
                        if tid + 256 * i < self.shared:
                            gate, up = pair[i, 0], pair[i, 1]
                            value = situ(gate, up, beta, linear_beta)
                            hidden[token, tid + 256 * i] = c.BFloat16(value)
        # Late release: the persistent experts must not take SMs from the down GEMM.
        if c.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def select(self, key, threshold, buffers):
        """B>8 candidates (keys at or above ``threshold``) append to ``dense`` at a
        per-warp offset from the shared count, then rank themselves: 8 threads per
        candidate (4 past 32 candidates) each count their share of the candidates above
        it (key, then lower expert). Ranks below 16 store the expert and its sigmoid."""
        dense, sig, chosen, picked, found, counts = buffers
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        packed = cute.make_rmem_tensor(4, Uint64)
        ballots = cute.make_rmem_tensor(4, Uint32)
        total = Int32(0)
        for i in c.range_constexpr(4):  # packed 0: not a candidate
            expert = self.expert(tid, i)
            hit = (expert < self.experts) & (key[i] >= threshold)
            ballots[i] = cute.arch.vote_ballot_sync(hit)
            packed[i] = Uint64(0)
            if hit:
                packed[i] = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
            total += cute.arch.popc(ballots[i])
        offset = Int32(0)
        if (lane == 0) & (total > 0):
            offset = shared_add(found.iterator, total)
        offset = cute.arch.shuffle_sync(offset, 0)
        below = (Uint32(1) << lane) - Uint32(1)
        for i in c.range_constexpr(4):
            if packed[i] != Uint64(0):
                dense[offset + cute.arch.popc(ballots[i] & below)] = packed[i]
            offset += cute.arch.popc(ballots[i])
        cute.arch.sync_threads()
        n = found[0]
        large = Int32(0)
        if c.const_expr(self.bounded):
            large = Int32(n > 64)
            if large != 0:
                self.radix(key, sig, chosen, picked, counts)
        if large == 0:
            if n <= 32:  # usually: 8 threads per candidate, 4 slots each
                part, index = tid % 8, tid // 8
                mine, rank = Uint64(0), Int32(0)
                if index < n:
                    mine = Uint64(dense[index])
                for k in c.range_constexpr(4):  # slots past n do not count
                    j = part + 8 * k
                    rank += Int32((j < n) & (Uint64(dense[j]) > mine))
                for shift in c.range_constexpr(3):
                    rank += cute.arch.shuffle_sync_bfly(rank, 1 << shift)
                if (part == 0) & (index < n) & (rank < 16):
                    expert = Int32(~Uint32(mine))
                    chosen[rank], picked[rank] = expert, sig[expert]
            else:
                part = tid % 4
                for first in c.range(0, n, 64, unroll=1):
                    index = first + tid // 4
                    mine, rank = Uint64(0), Int32(0)
                    if index < n:
                        mine = Uint64(dense[index])
                    if n <= 64:  # every load issues at once; slots past n do not count
                        for k in c.range_constexpr(16):
                            j = part + 4 * k
                            rank += Int32((j < n) & (Uint64(dense[j]) > mine))
                    else:
                        for j in c.range(part, n, 4, unroll=2):
                            rank += Int32(Uint64(dense[j]) > mine)
                    rank += cute.arch.shuffle_sync_bfly(rank, 1)
                    rank += cute.arch.shuffle_sync_bfly(rank, 2)
                    if (part == 0) & (index < n) & (rank < 16):
                        expert = Int32(~Uint32(mine))
                        chosen[rank], picked[rank] = expert, sig[expert]
        cute.arch.sync_threads()

    @cute.jit
    def radix(self, key, sig, chosen, picked, counts):
        """Bound the large-candidate fallback: exact 32-bit radix selection.

        Polled rows give each thread four consecutive expert ids. Equal scores
        select lower ids; selected rows publish in expert-id order. The normal
        <=64-candidate path retains its existing ranking and rounding.
        """
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        prefix, mask, left = Uint32(0), Uint32(0), Int32(16)
        for j in c.range(32, unroll=1):
            bit, total = Uint32(1) << (31 - j), Int32(0)
            for i in c.range_constexpr(4):
                active = (4 * tid + i < 896) & ((key[i] & mask) == prefix)
                votes = cute.arch.vote_ballot_sync(active & ((key[i] & bit) != 0))
                total += Int32(cute.arch.popc(votes))
            if lane == 0:
                counts[warp] = total
            cute.arch.sync_threads()
            total = Int32(0)
            for w in c.range_constexpr(8):
                total += counts[w]
            if total >= left:
                prefix |= bit
            else:
                left -= total
            mask |= bit
            cute.arch.sync_threads()

        equal, selected = (cute.make_rmem_tensor(4, Int32) for _ in range(2))
        local = Int32(0)
        for i in c.range_constexpr(4):
            equal[i] = Int32((4 * tid + i < 896) & (key[i] == prefix))
            local += equal[i]
        scan = local
        for shift in c.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(scan, 1 << shift)
            if lane >= 1 << shift:
                scan += other
        if lane == 31:
            counts[warp] = scan
        cute.arch.sync_threads()
        before = scan - local
        for w in c.range_constexpr(7):
            if warp > w:
                before += counts[w]
        total = Int32(0)
        for i in c.range_constexpr(4):
            keep = (4 * tid + i < 896) & (
                (key[i] > prefix) | ((equal[i] != 0) & (before < left))
            )
            selected[i] = Int32(keep)
            before += equal[i]
            total += selected[i]
        # All readers retire before the same warp-count storage is reused.
        cute.arch.sync_threads()
        scan = total
        for shift in c.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(scan, 1 << shift)
            if lane >= 1 << shift:
                scan += other
        if lane == 31:
            counts[warp] = scan
        cute.arch.sync_threads()
        slot = scan - total
        for w in c.range_constexpr(7):
            if warp > w:
                slot += counts[w]
        for i in c.range_constexpr(4):
            if selected[i] != 0:
                expert = 4 * tid + i
                chosen[slot], picked[slot] = expert, sig[expert]
            slot += selected[i]
        cute.arch.sync_threads()

    @cute.jit
    def publish(self, chosen, picked, ids, weights, scale, token):
        """Warp 0: the 16 ids by rank and their sigmoids renormalized (lane r holds
        rank r; the butterfly sums in the same order for every lane)."""
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        if tid < 32:
            value = c.Float32(0)
            if lane < 16:
                ids[token, lane] = chosen[lane]
                value = picked[lane]
            total = value
            for shift in c.range_constexpr(4):
                total += cute.arch.shuffle_sync_bfly(total, 1 << shift)
            if lane < 16:
                value = router_weight(value, total, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)

    def expert(self, tid, i):
        return tid * 4 + i if self.polled else tid + i * 256

    @cute.jit
    def copy(self, base, latent, token, tid, count: c.Constexpr[int], plan=None):
        stride: c.Constexpr = 4096 if self.fp32 else 2048
        got = poll(base, stride, count, self.deadline_ns)
        hi = poll(base + 8, stride, count, self.deadline_ns) if self.fp32 else got
        for i in c.range_constexpr(count):
            dst = latent.iterator + token * latent.stride[0] + (tid + 256 * i) * 8
            words = [got[i, k] for k in range(4)]
            if c.const_expr(self.fp32):
                words += [hi[i, k] for k in range(4)]
                store_words(dst + 4, words[4:])
            store_words(dst, words[:4])
            rearm(base + i * stride)
            if c.const_expr(self.fp32):
                rearm(base + i * stride + 8)
            if c.const_expr(plan is not None):
                plan_chunk(plan, token, tid + 256 * i, words, fp32=self.fp32)
        rearm_fence()

    @cute.jit
    def route(self, logits, bias, ids, weights, scale, token, tid, mailbox):
        """Exact top16 by threads [0, 256): candidates at or above the 16th largest
        lane-group maximum are compacted and ranked by an unrolled 64-way compare."""
        warp, lane = tid // 32, tid % 32
        smem = c.utils.SmemAllocator()
        km = alloc(smem, Uint32, (8, 32))
        cand, dense = (alloc(smem, Uint64, shape) for shape in ((8, 128), 64))
        sig = alloc(smem, c.Float32, 1024)
        counts = alloc(smem, Int32, 8)
        cutoff = alloc(smem, Uint32, 1)
        chosen = alloc(smem, Int32, 16)
        if c.const_expr(self.lean or self.bounded):
            found, picked = alloc(smem, Int32, 1), alloc(smem, c.Float32, 16)
        # Thread t owns experts t + 256 i, or 4 t + i when polling 16-byte chunks.
        offsets = cute.make_rmem_tensor(4, c.Float32)
        for i in c.range_constexpr(4):  # bias is a weight: load before the wait
            offsets[i] = c.Float32(0)
            if self.expert(tid, i) < self.experts:
                offsets[i] = bias[self.expert(tid, i)]
        raw = cute.make_rmem_tensor(4, c.Float32)
        key, top = cute.make_rmem_tensor(4, Uint32), Uint32(0)
        for i in c.range_constexpr(4):
            key[i] = Uint32(0)
        if c.const_expr(self.polled):
            if tid < 224:
                cell = (
                    mailbox.iterator
                    + token * mailbox.shape[2]
                    + (7168 if self.fp32 else 3584)
                    + tid * 8
                )
                got = poll(cell, 0, 1, self.deadline_ns)
                rearm(cell)  # fenced once top16 is published (late_fence)
                for i in c.range_constexpr(4):
                    raw[i] = bits_float(got[0, i])
                if c.const_expr(self.lean):  # all four experts: one block, no branches
                    scores = [sigmoid(raw[i]) for i in range(4)]
                    for i in c.range_constexpr(4):
                        sig[4 * tid + i] = scores[i]
                        key[i] = ordered(router_add(scores[i], offsets[i]))
            if c.const_expr(not self.lean):
                cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
            for i in c.range_constexpr(4):
                if self.expert(tid, i) < self.experts:
                    raw[i] = logits[token, self.expert(tid, i)]
        for i in c.range_constexpr(4):
            expert = self.expert(tid, i)
            if c.const_expr(not (self.lean and self.polled)):  # noqa: SIM102
                if expert < self.experts:
                    score = sigmoid(raw[i])
                    sig[expert] = score
                    key[i] = ordered(router_add(score, offsets[i]))
            top = max(top, key[i])
        km[warp, lane] = top
        if c.const_expr(self.lean):  # noqa: SIM102
            if tid == 0:
                found[0] = Int32(0)
        cute.arch.sync_threads()
        if warp == 0:
            group = km[0, lane]
            for w in c.range_constexpr(1, 8):
                group = max(group, km[w, lane])
            km[0, lane] = group
            cute.arch.sync_warp()
            rank = Int32(0)
            for j in c.range_constexpr(32):
                rank += Int32(km[0, j] > group)
            low = redux(group if rank < 16 else Uint32(0xFFFFFFFF))
            if lane == 0:
                cutoff[0] = low
        cute.arch.sync_threads()
        if c.const_expr(self.lean):
            dense = view(cand.iterator, 0, Uint64, (1024,))
            self.select(key, cutoff[0], (dense, sig, chosen, picked, found, counts))
            self.publish(chosen, picked, ids, weights, scale, token)
            self.late_fence()
            return
        threshold, offset = cutoff[0], Int32(0)
        for i in c.range_constexpr(4):
            expert = self.expert(tid, i)
            hit = (expert < self.experts) & (key[i] >= threshold)
            ballot = cute.arch.vote_ballot_sync(hit)
            if hit:
                below = cute.arch.popc(ballot & ((Uint32(1) << lane) - Uint32(1)))
                packed = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
                cand[warp, offset + below] = packed
            offset += cute.arch.popc(ballot)
        if lane == 0:
            counts[warp] = offset
        cute.arch.sync_threads()
        large = Int32(0)
        if c.const_expr(self.bounded):
            candidates = Int32(0)
            for w in c.range_constexpr(8):
                candidates += counts[w]
            large = Int32(candidates > 64)
            if large != 0:
                self.radix(key, sig, chosen, picked, counts)
                self.publish(chosen, picked, ids, weights, scale, token)
        if large == 0:
            if warp == 0:
                n = Int32(0)
                for v in c.range_constexpr(8):
                    n += counts[v]
                for half in c.range_constexpr(2):  # compact the regions densely
                    index = lane + 32 * half
                    rest, region = Int32(index), Int32(0)
                    for v in c.range_constexpr(8):
                        if (region == v) & (rest >= counts[v]):
                            rest -= counts[v]
                            region += 1
                    value = Uint64(0)
                    if index < n:
                        value = cand[region, rest]
                    dense[index] = value
                cute.arch.sync_warp()
                if n <= 64:
                    for half in c.range_constexpr(2):
                        mine, rank = dense[lane + 32 * half], Int32(0)
                        for j in c.range_constexpr(64):
                            rank += Int32(dense[j] > mine)
                        if (lane + 32 * half < n) & (rank < 16):
                            chosen[rank] = Int32(~Uint32(mine))
                else:  # rare: rank every candidate against all regions
                    for q in range(lane, n, 32):
                        rest, region = Int32(q), Int32(0)
                        for v in c.range_constexpr(8):
                            if (region == v) & (rest >= counts[v]):
                                rest -= counts[v]
                                region += 1
                        mine, rank = cand[region, rest], Int32(0)
                        for v in c.range_constexpr(8):
                            for j in range(counts[v]):
                                rank += Int32(cand[v, j] > mine)
                        if rank < 16:
                            chosen[rank] = Int32(~Uint32(mine))
                cute.arch.sync_warp()
                expert, value = chosen[lane % 16], c.Float32(0)
                if lane < 16:
                    ids[token, lane] = expert
                    value = sig[expert]
                total = value
                for shift in c.range_constexpr(4):
                    total += cute.arch.shuffle_sync_bfly(total, 1 << shift)
                if lane < 16:
                    value = router_weight(value, total, scale, renorm=self.renorm)
                    weights[token, lane] = c.BFloat16(value)
        self.late_fence()

    @cute.jit
    def late_fence(self):
        """The logits re-arm's fence after the top16, off the poll -> rank chain; the slot's next
        remote write is the next MoE layer's front GEMM."""
        if c.const_expr(self.polled):
            rearm_fence_end()


# Front GEMM geometry "ks.kb.tg.rt.ch" per batch, by packed rows (TP8 560, TP16 288),
# from GB300 sweeps. ks: cluster K-split; kb: 32-wide
# K blocks per warp, so a row tile takes 224 / (ks * kb) warps (at most 16); tg: tokens
# per group (0: the single-pass path); rt: 16-row tiles per CTA; ch: accumulator chains
# per 8-token tile (0: 4 / tiles per group).
FRONT = {
    560: "1-4:4.14.0.1.0,5-32:16.7.16.5.2,33-64:16.14.16.5.2",
    288: "1-4:4.14.0.1.0,5-64:16.7.16.3.2",
}
# Batches whose shared expert is the fused kernel (``SharedUmma``), not the split-K
# chain; of those, split batches run gate/up + SiTU beside the front and the down rows
# (``SharedDown``) on SPLIT SMs beside the routed experts (0: fused).
FUSED, SPLIT = "9-64:1", "9-12:6,13-24:4,25-64:2"
# Per-TP overrides of SPLIT entries, (q = 1, verify steps): on real prompts (GB300
# SPEED-Bench 8k mixed) SharedDown on 2 SMs outlasts the experts at M32 (TP8
# q=1 B32: 3 SMs, -5.4% step). Verify steps (q > 1) share experts among a request's q
# tokens: TP8 DL7 M16/32/64 -5.9/-12.9/-1.1%, TP16 M32 -5.9%. TP8 verify 9-12 rows (two
# requests at q = 5): on 6 SMs (~43 us) SharedDown outlasts the routed experts (25-61
# us per layer) on many layers, and the MoE tail waits for it; on 8 SMs (~33 us) it
# ends inside them.
SPLITS = {8: ("25-32:3", "9-12:8,13-16:6,25-32:4,33-64:3"), 16: ("", "25-32:3")}
# Per TP for (q = 1, verify steps): split batches whose routed experts run the claimed
# work list (``experts_runtime.CLAIMED``) with SharedDown on more SMs than SPLITS gives
# it. The work list ends ~5 us sooner, and SharedDown on 4 SMs (~65 us at 20 rows) then
# ends after it, so the MoE tail waits; on 6 persistent SMs it ends inside the experts.
# The experts launch on the SMs left and keep SPLITS' grid as their FC1 K split
# (``PersistentExperts.cuts``), so their outputs do not change.
CLAIMED_SPLITS = {8: ("", "17-24:6"), 16: ("", "")}
# Split batches whose front GEMM rows join the gate/up kernel as extra M-tiles (one
# kernel instead of two that slow each other ~2x side by side).
MERGED = {8: "41-64:1", 16: "33-64:1"}
# Shared-expert split-K tactics (M tile, N tile, split, stages) by width (TP8 768, TP16
# 384): gate_up, then down.
SHARED_TACTICS = {
    768: (
        "1-8:128.8.4.6,9-16:64.16.4.10,17-32:64.32.4.8,33-64:64.64.4.5",
        "1-8:128.8.1.6,9-16:64.16.1.6,17-32:64.32.1.6,33-64:64.64.1.6",
    ),
    384: (
        "1-16:64.8.4.8,17-32:64.16.4.10,33-64:64.32.4.8",
        "1-8:128.8.1.3,9-16:64.16.1.3,17-32:64.32.1.3,33-64:64.64.1.3",
    ),
}


# Batches whose routing kernel releases the persistent routed experts at entry
# (``RouteSitu.early``), per TP for (q = 1, verify steps); B<=2 always do. Their launch
# and prologue (mbarriers, tensor maps, TMEM, a routeless pass of the grouping) overlap
# the cross-rank logit wait and the ranking, and their dependency wait returns as the
# routing kernel ends. Verify 9-40 rows then group the routes in the experts kernel
# (``experts_runtime.CLAIMED``), and skip the gate/up join (``prepared.JOIN``),
# so nothing serializes between routing and the experts. TP8 verify 5-8 rows (the
# split-K shared chain) gain nothing: the early experts lengthen routing as much.
EARLY_ROUTE = {8: ("", "9-40:1"), 16: ("", "")}
# Split-K shared-expert batches (B<=8) whose chain runs on the urgent side stream and
# whose tail does not join it (``PreparedMoE.finish``): the tail Lamport-polls the
# shared rows the chain's last kernel pushes, so it keeps its single programmatic
# dependency on the routed experts and launches as their CTAs exit.
GATED = {8: ("", "5-8:1"), 16: ("", "")}


def route_early(tp, q, batch):
    """Whether ``batch``'s routing kernel releases the persistent experts at entry, for a
    deployment whose steps carry ``q`` rows per request (q > 1: verify)."""
    return batch <= 2 or bool(batch_table(EARLY_ROUTE[tp][q > 1]).get(batch))


def shared_gated(tp, q, batch):
    """Whether ``batch``'s split-K shared chain runs on the urgent side stream with no
    tail join (B<=8: the fused shared expert takes every wider batch)."""
    return batch <= 8 and bool(batch_table(GATED[tp][q > 1]).get(batch))


def down_sms(tp, q):
    """Per batch, the SMs a split batch's ``SharedDown`` takes from the routed experts'
    grid, for a deployment whose steps carry ``q`` rows per request (q > 1: verify)."""
    return batch_table(f"{SPLIT},{SPLITS[tp][q > 1]}")


@functools.cache
def front_table(n):
    return batch_table(FRONT.get(n, ""))


def front_ks(batch, n):
    return front_table(n).get(batch, (4,))[0]


def front_geometry(batch, n, ks, kb=None, tg=None, rt=None, ch=None):
    """(rt, kq, staged, tg, ch) of the front GEMM over ``n`` rows. Unset arguments come
    from the table when ``ks`` is its K-split, else from the single pass; token groups
    whose x slice does not fit in SMEM fall back to the single pass."""
    entry = front_table(n).get(batch, ())
    table = entry[1:] if entry[:1] == (ks,) else (14, 0, 1, 0)
    kb, tg, rt, ch = (t if v is None else v for v, t in zip((kb, tg, rt, ch), table))
    kq = min(16, 224 // (ks * kb))
    kb, nt = 224 // (ks * kq), -(-batch // 8)
    staged = max(kb - 8, 0) if kq == 16 else 0
    used = (
        rt * kq * (nt * 544 + max(staged, 1) * 1024) + -(-nt * rt // ks) * ks * kq * 512
    )
    if nt * 8 * (7168 // ks * 2 + 64) > 220 * 1024 - used:
        tg = 0
    return rt, kq, staged, tg, ch


@functools.cache
def compile_route(
    batch,
    shared,
    renorm,
    roles,
    device,
    polled=False,
    plan=False,
    deadline_ns=0,
    bounded=False,
    fp32=False,
    early=False,
):
    """``early``: release the persistent experts at entry (B<=2 always do)."""
    kernel = RouteSitu(
        batch,
        shared,
        renorm,
        batch <= 2 or early,
        roles,
        polled,
        plan,
        deadline_ns,
        bounded,
        fp32,
    )
    f32 = c.Float32
    args: tuple = (fake((batch, 896), None, f32), fake((896,), None, f32))
    width = (7168 if fp32 else 3584) + 2 * 896
    dtype = f32 if fp32 else c.BFloat16
    args += (fake((batch, 16), None, c.Int32), fake((batch, 16)), fake((1, 64, width)))
    args += (fake((batch, 3584), None, dtype), fake((batch, 2 * shared), None, f32))
    args += (fake((batch, shared)), *(f32(v) for v in (1, 4, 25)))
    args += (fake((PLAN_BYTES,), None, c.Uint8),) * plan + (make_fake_stream(),)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args)


@functools.cache
def compile_publish(n, split, valid, batch, device, ks, geometry=None):
    """Front GEMM that only publishes; routing then runs in the polled kernel."""
    rt, kq, staged, tg, ch = geometry or front_geometry(batch, n, ks)
    fp32 = n == 560
    core = Fp32FrontGemm if fp32 else WsGemm
    kernel = core(n, 7168, batch, rt, kq, staged, split, valid, ks, tg, ch)
    width = (7168 if fp32 else 3584) + 2 * 896
    args: tuple = (fake((batch, 7168)), fake((n, 7168)), fake((1, 64, width)))
    args += (c.Int64(0), c.Int32(0), c.Int32(0), fake((batch, 896), None, c.Float32))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


class SharedFront:
    def __init__(
        self, moe, packed, box, storage, batches, beta, linear_beta, plan=None,
        counters=None, q=1, deadline_ns=0,
    ):  # fmt: skip
        """``plan``: the experts' plan buffer, written by the routing kernel at B>8;
        ``counters``: the fused shared expert's model-owned barrier counters; ``q``: the
        deployment's verify length (its SPLITS entries)."""
        experts = moe.shared_experts
        gate_up, down = experts.gate_up_proj.weight, experts.down_proj.weight
        self.shared = shared = gate_up.shape[0] // 2
        tp = 6144 // shared
        shard, valid = 3584 // tp, 896 // tp
        self.device, self.packed, self.storage = packed.device, to_cute(packed), storage
        gu, dn = map(batch_table, SHARED_TACTICS[shared])
        self.gate_up = PreparedProjection(
            gate_up, {b: gu[b] for b in batches}, output_dtype=torch.float32
        ).prepare()
        self.down = PreparedProjection(down, {b: dn[b] for b in batches}).prepare()
        scale, renorm = moe.routed_scaling_factor, moe.moe_renormalize
        self.scalars = tuple(map(c.Float32, (scale, beta, linear_beta)))
        self.box: tuple = (to_cute(box.buffer), c.Int64(box.mc))
        self.box += (c.Int32(box.rank * valid), c.Int32(box.rank * shard))
        bias = to_cute(moe.gate.e_score_correction_bias)
        dev, n = packed.device.index, packed.shape[0]
        fused = batch_table(FUSED)
        fused = {b for b in batches if b > 8 and counters is not None and fused.get(b)}
        split, verify = down_sms(tp, q), q > 1
        # The static engine's down SMs: the claimed experts' FC1 K split keeps them.
        self.cut = {b: split[b] for b in fused if split.get(b)}
        wider = batch_table(CLAIMED_SPLITS[tp][verify])
        self.split = {  # down SMs
            b: wider.get(b, s) if claimed_pairs(tp, b, verify) else s
            for b, s in self.cut.items()
        }
        if fused:  # TMA maps and counters of the fused kernel
            self.maps = weight_maps(gate_up, down)
            self.fused = to_cute(self.maps, 64), to_cute(counters)
        merged = batch_table(MERGED[tp])
        self.merged = {b for b in self.split if merged.get(b)}
        if self.merged:  # gate/up, down and front maps; unused RS arguments
            self.merged_maps = weight_maps(gate_up, down, front=packed)
            # Kept alive here: a CuTe view does not hold its tensor.
            self.unused = torch.zeros(tp, dtype=torch.int64, device=packed.device)
            self.merged_args = to_cute(self.merged_maps, 64), to_cute(self.unused)
            geometry = (n, n - shard, valid, box.buffer.shape[-1])
        self.plans: dict[int, tuple] = {}
        self.verify = q > 1
        self.released = {b for b in batches if route_early(tp, q, b)}
        self.gated_batches = {
            b for b in batches if shared_gated(tp, q, b) and b not in fused
        }
        for b in batches:
            views = tuple(t[:b] for t in storage)
            logits, gate, ids, weights, h, _, latent = map(to_cute, views)
            front = compile_publish(n, n - shard, valid, b, dev, front_ks(b, n))
            planned = plan is not None and (b > 8 or plan_b8(tp, b))
            roles = (True, True, False)
            route = compile_route(
                b,
                shared,
                renorm,
                roles,
                dev,
                True,
                planned,
                deadline_ns,
                bounded=q > 1 and b in (8, 16),
                fp32=tp == 8,
                early=b in self.released,
            )
            situ = compile_route(
                b,
                shared,
                renorm,
                (False, False, True),
                dev,
                deadline_ns=deadline_ns,
                fp32=tp == 8,
            )
            args = (logits, bias, ids, weights, self.box[0], latent, gate, h)
            extra = (to_cute(plan),) if planned else ()
            code = None
            if b in self.merged:
                gate = compile_shared(tp, b, dev, True, geometry)
                code = gate, compile_down(tp, b, dev, self.split[b], verify=verify)
            elif b in self.split:
                gate = compile_shared(tp, b, dev, gate=True)
                code = gate, compile_down(tp, b, dev, self.split[b], verify=verify)
            elif b in fused:
                code = compile_shared(tp, b, dev)
            self.plans[b] = views, front, route, situ, args + self.scalars, extra, code

    def route(self, x):
        """Router logits + published down shard, then top16 and the latent copy (and
        at B>8 the experts' MXFP8 plan). Merged batches publish them from the gate/up
        kernel, which also leaves h for ``shared_expert``'s down rows."""
        views, front, route, _, args, extra, code = self.plans[x.shape[0]]
        s = stream(self.device)
        if x.shape[0] in self.merged:
            maps, unused = self.merged_args
            work = (to_cute(x), maps, args[7], self.fused[1], unused)
            work += (Int32(0), Int32(0), Int32(CAP), *self.scalars[1:], *self.box[1:])
            code[0](*work, s)
        else:
            front(to_cute(x), self.packed, *self.box, args[0], s)
        route(*args, *extra, s)
        return views[2], views[3], views[6]

    def merged_batch(self, batch):
        return batch in self.merged

    def gated(self, batch):
        """``GATED`` batches: their split-K shared expert runs on the urgent side
        stream and their tail does not join it (``PreparedMoE.finish``)."""
        return batch in self.gated_batches

    def chained(self, batch):
        """Whether ``batch``'s shared expert is the split-K chain (not a fused kernel)."""
        return self.plans[batch][6] is None

    def planned(self, batch):
        return bool(self.plans[batch][5])

    def shared_expert(self, x, tail):
        """The shared expert's rows into the tail's RS mailboxes (``tail.push``); the
        fused kernel peer-stores them itself and leaves the returned rows unwritten.
        Returns (rows, the split's down launch to run beside the experts, or None)."""
        views, _, _, situ, args, _, code = self.plans[x.shape[0]]
        s = stream(self.device)
        if code is not None:
            maps, counters = self.fused
            mailbox = (tail.peers, *tail.ring, Int32(CAP))
            front = (to_cute(x), maps, args[7], counters, *mailbox, *self.scalars[1:])
            if x.shape[0] not in self.split:
                code(*front, s)
                return views[5], None
            gate, down = code
            if x.shape[0] not in self.merged:  # merged: h comes from ``route``
                gate(*front, s)
            return views[5], lambda: down(args[7], maps, *mailbox, stream(self.device))
        self.gate_up.run(x, views[1])
        situ(*args, s)
        shared = self.down.run(views[4], views[5])
        tail.push(shared)
        return shared, None

    def shared_halves(self, x, tail):
        """The split-K chain of a chained batch in two launches, each on the stream current
        when it is called: gate/up + SiTU (leaves h), then down + ``tail.push``. Returns
        (rows, gate launch, down launch); the same kernels as ``shared_expert``."""
        views, _, _, situ, args, _, _ = self.plans[x.shape[0]]

        def gate():
            self.gate_up.run(x, views[1])
            situ(*args, stream(self.device))

        def down():
            tail.push(self.down.run(views[4], views[5]))

        return views[5], gate, down
