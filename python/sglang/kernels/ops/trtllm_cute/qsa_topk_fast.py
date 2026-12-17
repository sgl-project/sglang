# SPDX-License-Identifier: Apache-2.0
"""TOPK1: QSA decode/verify block top-k in one CuTe DSL launch, a cluster of 8 CTAs a row (TOPK1 rig: slower than or
level with the served kernel, killed against its 3.5 us line; kept for reference, default off).

Same selection and output as `qsa_topk_expand_cluster` (its block output only): per row the `k` largest of
`scores[row, :row_ends[row]]` viewed as int32 with negatives clamped to 0, ties at the k-th value to the higher block,
ids in ascending block order, -1 padded. The token selection is not built (`cluster_topk.block_topk` discards it).

`algo="sbi"` (`_SbiKernel`): one cluster barrier; keys dealt round robin over the cluster by 4-key groups, each CTA's
local top bins sent to every CTA, every CTA selects the top-k of that union itself; served rounds as exact fallback.
`algo="tk1"` (`_Tk1Kernel`): the served round 1, then the threshold-bin candidates to every CTA (two barriers).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.trtllm_cute.utils import make_ptr

KPT = 4
_PASSES = ((19, 12), (8, 11), (0, 8))
_HIST = 1 << 12
MAX_ROWS = 12
MIN_WIDTH = 4096 + KPT
MAX_WIDTH = (8192 + 128) * 32 // 4
_MAX_THREADS = 1024
_MIN_THREADS = 128


@dsl_user_op
def _tk1_red_add_cluster(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.cluster.shared::cluster.add.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tk1_st_cluster(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tk1_st_cluster_v2(addr, a, b, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(a).ir_value(loc=loc, ip=ip),
         cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tk1_atom_add(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.shared.add.u32 $0, [$1], $2;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _tk1_shfl_idx(val, src, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(val).ir_value(loc=loc, ip=ip), cutlass.Int32(src).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _tk1_popc(x, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _tk1_scan_add(x, delta: int, *, loc=None, ip=None):
    """One step of a warp inclusive scan: `x + x[lane - delta]` for lanes >= delta, else `x`."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 y;\n\t.reg .pred p;\n\t"
        f"shfl.sync.up.b32 y|p, $1, {delta}, 0, 0xffffffff;\n\t"
        "@p add.s32 y, y, $1;\n\t@!p mov.b32 y, $1;\n\tmov.b32 $0, y;\n\t}",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _bx_push(dst, mbar, src, rank, nbytes, *, loc=None, ip=None):
    """BX: cp.async.bulk of `nbytes` from this CTA's shared memory `src` to `dst` in cluster CTA `rank`, completing
    transaction bytes on that CTA's mbarrier `mbar` (dst / mbar are this CTA's offsets, mapped; MOEC route front)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (dst, mbar, src, rank, nbytes)],
        "{\n\t.reg .b32 rd, rb;\n\tmapa.shared::cluster.u32 rd, $0, $3;\n\tmapa.shared::cluster.u32 rb, $1, $3;\n\t"
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [rd], [$2], $4, [rb];\n\t}",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bx_wait(mbar, phase, *, loc=None, ip=None):
    """Bounded mbarrier parity wait: traps instead of spinning forever (lane rule: no unbounded GPU spins)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(mbar).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred P; .reg .b32 n; mov.b32 n, 0; LAB_W: mbarrier.try_wait.parity.shared::cta.b64 P, [$0], $1; "
        "@P bra LAB_D; add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_W; trap; LAB_D: }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bx_arrive_relaxed(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _dsmem(ptr, rank):
    return cutlass.Int32(cute.arch.map_dsmem_ptr(ptr, rank).toint())


def _saddr(ptr):
    return cutlass.Int32(ptr.toint())


def geometry(width: int, cluster: int, threads: int = 0) -> tuple[int, int]:
    """`(threads, groups)`: a CTA's `ceil(width / 4 / cluster)` groups of 4 keys over `threads` threads (0: the served
    kernel's choice, the fewest groups 1024 threads allow)."""
    q4 = -(-(-(-width // KPT)) // cluster)
    if threads:
        return threads, max(1, -(-q4 // threads))
    groups = max(1, -(-q4 // _MAX_THREADS))
    t = max(_MIN_THREADS, -(-(-(-q4 // groups)) // 32) * 32)
    return t, groups


class _Tk1Kernel:
    def __init__(self, *, width, key_stride, k, cluster, threads, cap_per, pdl, stop=0, opt=0):
        self.width, self.key_stride, self.k, self.C, self.pdl = width, key_stride, k, cluster, pdl
        self.threads, self.groups = geometry(width, cluster, threads)
        assert _MIN_THREADS <= self.threads <= _MAX_THREADS and self.threads % 32 == 0, self.threads
        self.warps = self.threads // 32
        self.cap_per = int(cap_per)
        #: Most threshold-bin candidates the local ranking takes (one per thread in its scan).
        self.cap = min(self.threads, self.C * self.cap_per)
        #: Timing ablations only (wrong output): 1 = return after the key load, 2 = after round 1, 3 = after the
        #: candidate exchange barrier.
        self.stop = int(stop)
        #: opt & 1: candidates as (value, block id) pairs, one v2 store a peer from precomputed peer bases.
        self.opt = int(opt)

    def smem_bytes(self) -> int:
        cp = self.C * self.cap_per
        words = (_HIST + sum(1 << b for _, b in _PASSES) + 32 + 32 + 32 * self.groups + 16 + 2 * 16
                 + 3 * cp + 4 * self.cap + 8)
        return words * 4 + 16 * 128

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, end_ptr: cute.Pointer, topk_ptr: cute.Pointer, rows: cutlass.Int32,
                 stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        mEnd = cute.make_tensor(end_ptr, cute.make_layout((rows,), stride=(1,)))
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT)
        self.kernel(mKeys, mEnd, mTopk, ld_keys).launch(
            grid=[rows * self.C, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.C, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _exclusive_scan(self, own, warp, lane, wsum):
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wsum[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wsum[lane]
        return cute.arch.warp_reduction_sum(above) + incl - own

    @cute.jit
    def _narrow(self, hist, tidx, warp, lane, wsum, state, shift: cutlass.Constexpr, bits: cutlass.Constexpr):
        nbins: cutlass.Constexpr = 1 << bits
        per: cutlass.Constexpr = -(-nbins // self.threads)
        prefix = state[0]
        mask = state[1]
        need = state[2]
        h = cute.make_rmem_tensor(cute.make_layout((per,), stride=(1,)), cutlass.Int32)
        own = cutlass.Int32(0)
        for j in cutlass.range_constexpr(per):
            b = nbins - 1 - (tidx * per + j)
            hv = cutlass.Int32(0)
            if b >= 0:
                hv = hist[b]
            h[j] = hv
            own = own + hv
        before = self._exclusive_scan(own, warp, lane, wsum)
        if before < need:
            if need <= before + own:
                run = before
                for j in cutlass.range_constexpr(per):
                    if run < need:
                        if need <= run + h[j]:
                            b = nbins - 1 - (tidx * per + j)
                            rem = need - run
                            state[0] = prefix | (b << shift)
                            state[1] = mask | ((nbins - 1) << shift)
                            state[2] = rem
                            state[3] = h[j]
                            state[4] = cutlass.Int32(cutlass.select_((h[j] == rem) | (shift == 0), 1, 0))
                    run = run + h[j]
        cute.arch.sync_threads()

    @cute.jit
    def _pass(self, keys, tidx, warp, lane, local, merged, wsum, state, shift: cutlass.Constexpr,
              bits: cutlass.Constexpr, q4):
        nbins: cutlass.Constexpr = 1 << bits
        if state[4] == 0:
            prefix = state[0]
            mask = state[1]
            for j in cutlass.range_constexpr(self.groups):
                if j * self.threads < q4:
                    for c in cutlass.range_constexpr(KPT):
                        kv = keys[c, j]
                        if kv >= 0:
                            if (kv & mask) == prefix:
                                cute.arch.atomic_add(local.iterator + ((kv >> shift) & (nbins - 1)),
                                                     cutlass.Int32(1), scope="cta")
            cute.arch.sync_threads()
            for b in cutlass.range_constexpr(-(-nbins // self.threads)):
                i = tidx + b * self.threads
                if i < nbins:
                    v = local[i]
                    if v != 0:
                        local[i] = cutlass.Int32(0)
                        for r in cutlass.range_constexpr(self.C):
                            _tk1_red_add_cluster(_dsmem(merged.iterator + i, r), v)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            self._narrow(merged, tidx, warp, lane, wsum, state, shift, bits)

    @cute.jit
    def _resolve(self, mTopk, keys, pre, hdr, cv, ci, dv, di, sflag, spre, wsum, tidx, warp, lane, rank, row, q4,
                 g_lo, prefix, mask, need, c_tot, off_me, above_before):
        """Steps 4-5 of the fast path: the candidates packed in their CTAs' block order, ranked by (value, block id)
        (selected = rank < need), then this CTA's selected blocks written at their positions."""
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        CP: cutlass.Constexpr = self.cap_per
        for t in cutlass.range(tidx, C * CP, nt):
            s = t // CP
            jj = t - s * CP
            if jj < ((hdr[s] >> 16) & 0xFFFF):
                off = cutlass.Int32(0)
                for ss in cutlass.range_constexpr(C):
                    if ss < s:
                        off = off + ((hdr[ss] >> 16) & 0xFFFF)
                if const_expr(self.opt & 1):
                    dv[off + jj] = cv[2 * t]
                    di[off + jj] = cv[2 * t + 1]
                else:
                    dv[off + jj] = cv[t]
                    di[off + jj] = ci[t]
        cute.arch.sync_threads()
        if const_expr(self.stop == 6):
            if tidx == 0:
                mTopk[row, rank] = dv[0] + di[c_tot - 1]
        else:
            for x in cutlass.range(warp, c_tot, nw):
                vx = dv[x]
                ix = di[x]
                cnt = cutlass.Int32(0)
                for y in cutlass.range(lane, c_tot, 32):
                    vy = dv[y]
                    iy = di[y]
                    if (vy > vx) | ((vy == vx) & (iy > ix)):
                        cnt = cnt + 1
                tot = cute.arch.warp_reduction_sum(cnt)
                if lane == 0:
                    sflag[x] = cutlass.Int32(cutlass.select_(tot < need, 1, 0))
            cute.arch.sync_threads()
            if const_expr(self.stop == 7):
                if tidx == 0:
                    mTopk[row, rank] = sflag[0] + sflag[c_tot - 1]
            else:
                own = cutlass.Int32(0)
                if tidx < c_tot:
                    own = sflag[tidx]
                excl = self._exclusive_scan(own, warp, lane, wsum)
                if tidx < c_tot:
                    spre[tidx] = excl
                if tidx == c_tot - 1:
                    spre[c_tot] = excl + own
                cute.arch.sync_threads()
                if const_expr(self.stop == 8):
                    if tidx == 0:
                        mTopk[row, rank] = spre[c_tot]
                else:
                    sbase = spre[off_me]
                    base = above_before + sbase
                    for j in cutlass.range_constexpr(G):
                        if j * nt < q4:
                            gl = g_lo + j * nt + tidx
                            ab = pre[j] & 0xFFFF
                            cb = (pre[j] >> 16) & 0xFFFF
                            for c in cutlass.range_constexpr(KPT):
                                kv = keys[c, j]
                                if kv >= 0:
                                    mk = kv & mask
                                    if mk > prefix:
                                        mTopk[row, base + ab + (spre[off_me + cb] - sbase)] = gl * KPT + c
                                        ab = ab + 1
                                    if mk == prefix:
                                        if sflag[off_me + cb] != 0:
                                            mTopk[row, base + ab + (spre[off_me + cb] - sbase)] = gl * KPT + c
                                        cb = cb + 1

    @cute.jit
    def _counts(self, keys, pre, wtot, tidx, warp, lane, q4, prefix, mask):
        """Each (thread, slot)'s keys above and in the class, packed (above + class << 16), as its exclusive prefix in
        block order within the CTA; returns the CTA's packed totals (the served kernel's step 3)."""
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.groups
        pre.fill(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                a = cutlass.Int32(0)
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        mk = kv & mask
                        if mk > prefix:
                            a = a + 1
                        if mk == prefix:
                            a = a + (1 << 16)
                incl = a
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                if lane == 31:
                    wtot[j * 32 + warp] = incl
                pre[j] = incl - a
        cute.arch.sync_threads()
        run = cutlass.Int32(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                v = cutlass.Int32(0)
                if lane < nw:
                    v = wtot[j * 32 + lane]
                above = cutlass.Int32(0)
                if lane < warp:
                    above = v
                pre[j] = pre[j] + run + cute.arch.warp_reduction_sum(above)
                run = run + cute.arch.warp_reduction_sum(v)
        return run

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, ld_keys: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        CP: cutlass.Constexpr = self.cap_per
        CAP: cutlass.Constexpr = self.cap
        smem = cutlass.utils.SmemAllocator()
        local = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_HIST,), stride=(1,)), byte_alignment=128)
        merged0 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[0][1],), stride=(1,)), byte_alignment=128)
        merged1 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[1][1],), stride=(1,)), byte_alignment=128)
        merged2 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[2][1],), stride=(1,)), byte_alignment=128)
        ex = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128)
        wsum = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128)
        wtot = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32 * G,), stride=(1,)), byte_alignment=128)
        state = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,), stride=(1,)), byte_alignment=128)
        hdr = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128)
        cv = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2 * C * CP,), stride=(1,)), byte_alignment=128)
        ci = smem.allocate_tensor(cutlass.Int32, cute.make_layout((C * CP,), stride=(1,)), byte_alignment=128)
        dv = smem.allocate_tensor(cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=128)
        di = smem.allocate_tensor(cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=128)
        sflag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((CAP,), stride=(1,)), byte_alignment=128)
        spre = smem.allocate_tensor(cutlass.Int32, cute.make_layout((CAP + 8,), stride=(1,)), byte_alignment=128)

        row = bidx // C
        # 0. Histograms zeroed, the row's length read before the wait; the arrive releases the zeroed copies.
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                local[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[2][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[2][1]):
                merged2[tidx + b * nt] = cutlass.Int32(0)
        n = mEnd[row]
        if tidx == 0:
            state[0] = cutlass.Int32(0)
            state[1] = cutlass.Int32(0)
            state[2] = cutlass.min(n, cutlass.Int32(k))
            state[3] = n
            state[4] = cutlass.Int32(cutlass.select_(n <= k, 1, 0))
        cute.arch.cluster_arrive()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # 1. This CTA's slice: groups [g_lo, g_hi), group g_lo + j * nt + tidx in slot j; -1 past the window.
        n4 = (n + (KPT - 1)) // KPT
        q4 = (n4 + (C - 1)) // C
        g_lo = rank * q4
        g_hi = cutlass.min(g_lo + q4, n4)
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT, G), stride=(1, KPT)), cutlass.Int32)
        keys.fill(-1)
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            if gl < g_hi:
                cute.copy(ld_keys, gK[row, (None, gl)], keys[None, j])
            for c in cutlass.range_constexpr(KPT):
                v = cutlass.max(keys[c, j], cutlass.Int32(0))
                if (gl >= g_hi) | (gl * KPT + c >= n):
                    v = cutlass.Int32(-1)
                keys[c, j] = v
        cute.arch.cluster_wait()
        if const_expr(self.stop == 1):
            acc = cutlass.Int32(0)
            for j in cutlass.range_constexpr(G):
                for c in cutlass.range_constexpr(KPT):
                    acc = acc + keys[c, j]
            if acc == cutlass.Int32(12345):
                mTopk[row, 0] = acc
        else:
            bufs = (local, merged0, merged1, merged2, ex, wsum, wtot, state, hdr, cv, ci, dv, di, sflag, spre)
            self._rest(mTopk, bufs, keys, tidx, warp, lane, rank, row, n, q4, g_lo)

    @cute.jit
    def _rest(self, mTopk, bufs, keys, tidx, warp, lane, rank, row, n, q4, g_lo):
        local, merged0, merged1, merged2, ex, wsum, wtot, state, hdr, cv, ci, dv, di, sflag, spre = bufs
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        k: cutlass.Constexpr = self.k
        CP: cutlass.Constexpr = self.cap_per
        CAP: cutlass.Constexpr = self.cap
        # 2. Round 1 (the served kernel's first round).
        self._pass(keys, tidx, warp, lane, local, merged0, wsum, state, _PASSES[0][0], _PASSES[0][1], q4)
        prefix = state[0]
        mask = state[1]
        need = state[2]
        pre = cute.make_rmem_tensor(cute.make_layout((G,), stride=(1,)), cutlass.Int32)
        pre.fill(0)
        fast = cutlass.Int32(0)
        if state[4] == 0:
            if state[3] <= CAP:
                fast = cutlass.Int32(1)
        if const_expr(self.stop == 2):
            if tidx == 0:
                mTopk[row, rank] = prefix + fast
        else:
            ovf = cutlass.Int32(0)
            off_me = cutlass.Int32(0)
            above_before = cutlass.Int32(0)
            c_tot = cutlass.Int32(0)
            if fast == 1:
                # 3. The threshold bin's keys and the counts to every CTA, then one cluster barrier.
                run = self._counts(keys, pre, wtot, tidx, warp, lane, q4, prefix, mask)
                if const_expr(self.stop != 4 and self.stop != 5):
                    if const_expr(self.opt & 1):
                        pb = cute.make_rmem_tensor(cute.make_layout((C,), stride=(1,)), cutlass.Int32)
                        for r in cutlass.range_constexpr(C):
                            pb[r] = _dsmem(cv.iterator, r)
                        for j in cutlass.range_constexpr(G):
                            if j * nt < q4:
                                gl = g_lo + j * nt + tidx
                                cb = (pre[j] >> 16) & 0xFFFF
                                for c in cutlass.range_constexpr(KPT):
                                    kv = keys[c, j]
                                    if kv >= 0:
                                        if (kv & mask) == prefix:
                                            if cb < CP:
                                                o = ((rank * CP + cb) * 2) * 4
                                                for r in cutlass.range_constexpr(C):
                                                    _tk1_st_cluster_v2(pb[r] + o, kv, gl * KPT + c)
                                            cb = cb + 1
                    else:
                        for j in cutlass.range_constexpr(G):
                            if j * nt < q4:
                                gl = g_lo + j * nt + tidx
                                cb = (pre[j] >> 16) & 0xFFFF
                                for c in cutlass.range_constexpr(KPT):
                                    kv = keys[c, j]
                                    if kv >= 0:
                                        if (kv & mask) == prefix:
                                            if cb < CP:
                                                for r in cutlass.range_constexpr(C):
                                                    _tk1_st_cluster(_dsmem(cv.iterator + (rank * CP + cb), r), kv)
                                                    _tk1_st_cluster(_dsmem(ci.iterator + (rank * CP + cb), r),
                                                                    gl * KPT + c)
                                            cb = cb + 1
                if const_expr(self.stop != 4):
                    if tidx < C:
                        _tk1_st_cluster(_dsmem(hdr.iterator + rank, tidx), run)
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                else:
                    if tidx < C:
                        hdr[tidx] = run
                    cute.arch.sync_threads()
                for s in cutlass.range_constexpr(C):
                    hs = hdr[s]
                    cs = (hs >> 16) & 0xFFFF
                    if cs > CP:
                        ovf = cutlass.Int32(1)
                    if s < rank:
                        off_me = off_me + cs
                        above_before = above_before + (hs & 0xFFFF)
                    c_tot = c_tot + cs
            if const_expr(self.stop == 3 or self.stop == 4 or self.stop == 5):
                if tidx == 0:
                    mTopk[row, rank] = c_tot + ovf + off_me + above_before
            else:
                if (fast == 1) & (ovf == 0):
                    self._resolve(mTopk, keys, pre, hdr, cv, ci, dv, di, sflag, spre, wsum, tidx, warp, lane, rank,
                                  row, q4, g_lo, prefix, mask, need, c_tot, off_me, above_before)
                else:
                    # 4'. The served kernel's rounds 2-3, counts exchange and write (any bin, any ties).
                    self._pass(keys, tidx, warp, lane, local, merged1, wsum, state, _PASSES[1][0], _PASSES[1][1], q4)
                    self._pass(keys, tidx, warp, lane, local, merged2, wsum, state, _PASSES[2][0], _PASSES[2][1], q4)
                    prefix2 = state[0]
                    mask2 = state[1]
                    need2 = state[2]
                    run2 = self._counts(keys, pre, wtot, tidx, warp, lane, q4, prefix2, mask2)
                    base2 = cutlass.Int32(0)
                    skip = cutlass.Int32(0)
                    if tidx < C:
                        _tk1_st_cluster(_dsmem(ex.iterator + rank, tidx), run2)
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    later = cutlass.Int32(0)
                    for rr in cutlass.range_constexpr(C):
                        r = C - 1 - rr
                        tot2 = ex[r]
                        e_r = (tot2 >> 16) & 0xFFFF
                        take = cutlass.max(cutlass.min(need2 - later, e_r), cutlass.Int32(0))
                        later = later + e_r
                        if r < rank:
                            base2 = base2 + (tot2 & 0xFFFF) + take
                        if r == rank:
                            skip = e_r - take
                    for j in cutlass.range_constexpr(G):
                        if j * nt < q4:
                            gl = g_lo + j * nt + tidx
                            ab = pre[j] & 0xFFFF
                            cb = (pre[j] >> 16) & 0xFFFF
                            for c in cutlass.range_constexpr(KPT):
                                kv = keys[c, j]
                                if kv >= 0:
                                    mk = kv & mask2
                                    if mk > prefix2:
                                        mTopk[row, base2 + ab + cutlass.max(cb - skip, cutlass.Int32(0))] = gl * KPT + c
                                        ab = ab + 1
                                    if mk == prefix2:
                                        if cb >= skip:
                                            mTopk[row, base2 + ab + cb - skip] = gl * KPT + c
                                        cb = cb + 1
                # 6. The block list's -1 padding over the cluster's threads.
                total = cutlass.min(n, cutlass.Int32(k))
                for b in cutlass.range_constexpr(-(-k // (C * nt))):
                    slot = (b * C + rank) * nt + tidx
                    if slot < k:
                        if slot >= total:
                            mTopk[row, slot] = cutlass.Int32(-1)


class _SbiKernel(_Tk1Kernel):
    """SBI: one cluster barrier. A row's 4-key groups are dealt round robin over the cluster (group g to CTA g % C),
    which spreads a local run of high scores over every CTA. Each CTA sends its keys in the 12-bit bins >= b_s
    (b_s: the lowest bin with at most `cps` of its keys at or above it) with their ids to every CTA, then every CTA
    selects the top-k of that union U by (value, id) itself and writes its own sent keys at their ranks by id.
    U holds every key at or above the k-th when the threshold bin of U is >= every b_s (checked); otherwise the
    served algorithm runs on contiguous slices (rounds 1-3), so the output is exact for any input."""

    def __init__(self, *, width, key_stride, k, cluster, pdl, stop=0, opt=0):
        super().__init__(width=width, key_stride=key_stride, k=k, cluster=cluster, threads=_MAX_THREADS,
                         cap_per=_MAX_THREADS // cluster, pdl=pdl, stop=stop)
        assert self.threads == _MAX_THREADS
        self.cps = _MAX_THREADS // cluster
        self.nb = -(-width // 32)
        self.wpt = -(-self.nb // self.threads)
        #: opt & 2 (BX, QSA8 B1): the candidate exchange as one local block a CTA (header + CPS (key, id) pairs),
        #: bulk-copied to every CTA (cp.async.bulk shared::cta -> shared::cluster) and completed on one local
        #: mbarrier, instead of per-thread DSMEM stores and a cluster barrier.
        self.opt = int(opt)
        #: BX block: 4 header words (b_s, cnt_s, 0, 0), then CPS (key, id) pairs; 16-byte multiple.
        self.bxw = 4 + 2 * self.cps
        assert (self.bxw * 4) % 16 == 0

    def smem_bytes(self) -> int:
        words = (3 * _HIST + 2048 + 2 * 256 + self.nb + 2 * self.C * self.cps + 32 + 64 + self.threads
                 + 32 * 3 + 32 * self.groups + 3 * 16)
        if self.opt & 2:
            words += self.bxw * (self.C + 1) + 2
        if self.opt & 4:
            words += 64
        return words * 4 + 24 * 128

    @cute.jit
    def _narrow_w12(self, hist, coarse, tidx, lane, state, shift: cutlass.Constexpr):
        """NW (QSA8 B2): `_narrow` for 4096 bins with no block scan. Every thread sums its 4 bins (descending order, as
        `_narrow`); half-warp butterflies give the 64 coarse sums (64 bins each); then warp 0 alone scans the coarse
        sums and the chosen coarse bin's 64 fine bins (2 a lane each). Same state as `_narrow` (bin, remainder, its
        count, done flag), written by one lane; unchanged when the histogram holds fewer than `need` keys."""
        own = cutlass.Int32(0)
        for j in cutlass.range_constexpr(4):
            own = own + hist[_HIST - 1 - (tidx * 4 + j)]
        for m in (8, 4, 2, 1):
            own = own + cute.arch.shuffle_sync_bfly(own, offset=m)
        if (lane & 15) == 0:
            coarse[tidx >> 4] = own
        cute.arch.sync_threads()
        wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if wu == 0:
            prefix = state[0]
            mask = state[1]
            need = state[2]
            a = coarse[2 * lane]
            c2 = a + coarse[2 * lane + 1]
            incl = c2
            for d in (1, 2, 4, 8, 16):
                incl = _tk1_scan_add(incl, d)
            # need > 0 as in `_narrow` (before < need): a zero need leaves the state as it is.
            bal = cutlass.Int32(cute.arch.vote_ballot_sync((incl >= need) & (need > 0)))
            if bal != 0:
                f = _tk1_popc((bal & (cutlass.Int32(0) - bal)) - 1)
                exf = _tk1_shfl_idx(incl - c2, f)
                af = _tk1_shfl_idx(a, f)
                cst = 2 * f
                before = exf
                if exf + af < need:
                    cst = cst + 1
                    before = exf + af
                need2 = need - before
                d0 = _HIST - 1 - (cst * 64 + 2 * lane)
                f0 = hist[d0]
                f1 = hist[d0 - 1]
                g2 = f0 + f1
                incl2 = g2
                for d in (1, 2, 4, 8, 16):
                    incl2 = _tk1_scan_add(incl2, d)
                bal2 = cutlass.Int32(cute.arch.vote_ballot_sync(incl2 >= need2))
                f2 = _tk1_popc((bal2 & (cutlass.Int32(0) - bal2)) - 1)
                if lane == f2:
                    ex2 = incl2 - g2
                    b = d0
                    hb = f0
                    rem = need2 - ex2
                    if ex2 + f0 < need2:
                        b = d0 - 1
                        hb = f1
                        rem = need2 - ex2 - f0
                    state[0] = prefix | (b << shift)
                    state[1] = mask | ((_HIST - 1) << shift)
                    state[2] = rem
                    state[3] = hb
                    state[4] = cutlass.Int32(cutlass.select_((hb == rem) | (shift == 0), 1, 0))
        cute.arch.sync_threads()

    @cute.jit
    def _narrow_w8(self, hist, lane, state, shift: cutlass.Constexpr):
        """NW (QSA8 B2): `_narrow` for 256 bins by warp 0 alone: 8 bins a lane (descending), one warp scan, the
        crossing lane walks its 8 bins. Same state as `_narrow`."""
        wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if wu == 0:
            prefix = state[0]
            mask = state[1]
            need = state[2]
            h = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Int32)
            own = cutlass.Int32(0)
            for j in cutlass.range_constexpr(8):
                h[j] = hist[255 - (lane * 8 + j)]
                own = own + h[j]
            incl = own
            for d in (1, 2, 4, 8, 16):
                incl = _tk1_scan_add(incl, d)
            bal = cutlass.Int32(cute.arch.vote_ballot_sync((incl >= need) & (need > 0)))
            if bal != 0:
                f = _tk1_popc((bal & (cutlass.Int32(0) - bal)) - 1)
                if lane == f:
                    run = incl - own
                    for j in cutlass.range_constexpr(8):
                        if run < need:
                            if need <= run + h[j]:
                                b = 255 - (lane * 8 + j)
                                rem = need - run
                                state[0] = prefix | (b << shift)
                                state[1] = mask | (255 << shift)
                                state[2] = rem
                                state[3] = h[j]
                                state[4] = cutlass.Int32(cutlass.select_((h[j] == rem) | (shift == 0), 1, 0))
                        run = run + h[j]
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, ld_keys: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        CPS: cutlass.Constexpr = self.cps
        NB: cutlass.Constexpr = self.nb
        smem = cutlass.utils.SmemAllocator()

        def buf(n):
            return smem.allocate_tensor(cutlass.Int32, cute.make_layout((n,), stride=(1,)), byte_alignment=128)

        hist = buf(_HIST)
        uh1 = buf(_HIST)
        merged0 = buf(_HIST)
        merged1 = buf(1 << _PASSES[1][1])
        uh2 = buf(256)
        merged2 = buf(1 << _PASSES[2][1])
        bmp = buf(NB)
        cv = buf(2 * C * CPS)
        hdr = buf(32)
        sub = buf(64)
        bpre = buf(nt)
        ex = buf(32)
        wsum = buf(32)
        wtot = buf(32 * G)
        stc = buf(16)
        stu = buf(16)
        stf = buf(16)
        sbx = hist
        rbx = hist
        mbar = hist
        cw = hist
        if const_expr(self.opt & 4):
            cw = buf(64)
        if const_expr(self.opt & 2):
            sbx = buf(self.bxw)
            rbx = buf(C * self.bxw)
            mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,), stride=(1,)), byte_alignment=8)
            # The receive mbarrier (one phase: C blocks), armed before the start arrive, which releases it to the
            # peers' copies (they issue them only after their matching wait).
            wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if wu == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mbar.iterator, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, C * self.bxw * 4)
                cute.arch.mbarrier_init_fence()

        row = bidx // C
        # 0. Zeroed counts and bitmap, the row's length, before the wait; the arrive releases the zeroed counts
        # (only the fallback's peers add into merged0-2).
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
                uh1[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        if tidx < 256:
            uh2[tidx] = cutlass.Int32(0)
            merged2[tidx] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-NB // nt)):
            if tidx + b * nt < NB:
                bmp[tidx + b * nt] = cutlass.Int32(0)
        n = mEnd[row]
        kk = cutlass.min(n, cutlass.Int32(k))
        if tidx == 0:
            stc[0] = cutlass.Int32(0)
            stc[1] = cutlass.Int32(0)
            stc[2] = cutlass.Int32(CPS + 1)
            stc[3] = cutlass.Int32(-1)
            stc[4] = cutlass.Int32(0)
            stc[8] = cutlass.Int32(0)
            stu[0] = cutlass.Int32(0)
            stu[1] = cutlass.Int32(0)
            stu[2] = kk
            stu[3] = cutlass.Int32(0)
            stu[4] = cutlass.Int32(cutlass.select_(kk == 0, 1, 0))
            stu[8] = cutlass.Int32(0)
            stf[0] = cutlass.Int32(0)
            stf[1] = cutlass.Int32(0)
            stf[2] = kk
            stf[3] = n
            stf[4] = cutlass.Int32(cutlass.select_(n <= k, 1, 0))
        cute.arch.cluster_arrive()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # 1. Group (j * nt + tidx) * C + rank in slot j; -1 past the window.
        n4 = (n + (KPT - 1)) // KPT
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT, G), stride=(1, KPT)), cutlass.Int32)
        keys.fill(-1)
        for j in cutlass.range_constexpr(G):
            gi = (j * nt + tidx) * C + rank
            if gi < n4:
                cute.copy(ld_keys, gK[row, (None, gi)], keys[None, j])
            for c in cutlass.range_constexpr(KPT):
                v = cutlass.max(keys[c, j], cutlass.Int32(0))
                if (gi >= n4) | (gi * KPT + c >= n):
                    v = cutlass.Int32(-1)
                keys[c, j] = v
        cute.arch.cluster_wait()
        if const_expr(self.stop == 1):
            acc = cutlass.Int32(0)
            for j in cutlass.range_constexpr(G):
                for c in cutlass.range_constexpr(KPT):
                    acc = acc + keys[c, j]
            if acc == cutlass.Int32(12345):
                mTopk[row, 0] = acc
        else:
            bufs = (hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu,
                    stf, sbx, rbx, mbar, cw)
            self._sbi(mKeys, mTopk, ld_keys, bufs, keys, tidx, warp, lane, rank, row, n, n4, kk)

    @cute.jit
    def _sbi(self, mKeys, mTopk, ld_keys, bufs, keys, tidx, warp, lane, rank, row, n, n4, kk):
        hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu, stf, sbx, rbx, mbar, cw = (
            bufs)
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        CPS: cutlass.Constexpr = self.cps
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
        # 2. Local 12-bit histogram; b_s above the bin of this CTA's (CPS + 1)-th key (0: it has <= CPS keys).
        for j in cutlass.range_constexpr(G):
            for c in cutlass.range_constexpr(KPT):
                kv = keys[c, j]
                if kv >= 0:
                    cute.arch.atomic_add(hist.iterator + (kv >> 19), cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
        if const_expr(self.opt & 4):
            self._narrow_w12(hist, cw, tidx, lane, stc, 19)
        else:
            self._narrow(hist, tidx, warp, lane, wsum, stc, 19, 12)
        ng = cutlass.Int32(0)
        if n4 > rank:
            ng = (n4 - rank + (C - 1)) // C
        cnt_s = ng * KPT
        if ng > 0:
            if (n4 - 1) % C == rank:
                cnt_s = cnt_s - (n4 * KPT - n)
        b_s = cutlass.Int32(0)
        if stc[3] >= 0:
            b_s = (stc[0] >> 19) + 1
            cnt_s = CPS + 1 - stc[2]
        if const_expr(self.stop == 2):
            if tidx == 0:
                mTopk[row, rank] = b_s + cnt_s
        else:
            # 3. This CTA's keys in bins >= b_s as (key, id) to slots [rank * CPS, + cnt_s) of every CTA (any
            # order), the header (b_s, cnt_s) to every CTA, one cluster barrier.
            own = cutlass.Int32(0)
            for j in cutlass.range_constexpr(G):
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        if (kv >> 19) >= b_s:
                            own = own + 1
            incl = own
            for d in (1, 2, 4, 8, 16):
                incl = _tk1_scan_add(incl, d)
            base = cutlass.Int32(0)
            if lane == 31:
                if incl > 0:
                    base = _tk1_atom_add(_saddr(stc.iterator + 8), incl)
            slot = _tk1_shfl_idx(base, 31) + incl - own
            BXW: cutlass.Constexpr = self.bxw
            if const_expr(self.opt & 2):
                # BX: compact into this CTA's block, then one thread bulk-copies it to every CTA's slot `rank`;
                # every CTA waits only for its own C blocks (no cluster barrier on the path).
                if own > 0:
                    for j in cutlass.range_constexpr(G):
                        gi = (j * nt + tidx) * C + rank
                        for c in cutlass.range_constexpr(KPT):
                            kv = keys[c, j]
                            if kv >= 0:
                                if (kv >> 19) >= b_s:
                                    sbx[4 + 2 * slot] = kv
                                    sbx[5 + 2 * slot] = gi * KPT + c
                                    slot = slot + 1
                if tidx == 0:
                    sbx[0] = b_s
                    sbx[1] = cnt_s
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
                if wu == 0:
                    with cute.arch.elect_one():
                        for r in cutlass.range_constexpr(C):
                            _bx_push(_saddr(rbx.iterator) + rank * (BXW * 4), _saddr(mbar.iterator),
                                     _saddr(sbx.iterator), r, BXW * 4)
                _bx_wait(_saddr(mbar.iterator), 0)
                # This CTA has every block, so no peer copy still writes here; the matching wait (before the exit
                # or the fallback's barriers) keeps this CTA's own block alive until every peer has it.
                _bx_arrive_relaxed()
            else:
                if own > 0:
                    pb = cute.make_rmem_tensor(cute.make_layout((C,), stride=(1,)), cutlass.Int32)
                    for r in cutlass.range_constexpr(C):
                        pb[r] = _dsmem(cv.iterator, r)
                    for j in cutlass.range_constexpr(G):
                        gi = (j * nt + tidx) * C + rank
                        for c in cutlass.range_constexpr(KPT):
                            kv = keys[c, j]
                            if kv >= 0:
                                if (kv >> 19) >= b_s:
                                    o = (rank * CPS + slot) * 8
                                    for r in cutlass.range_constexpr(C):
                                        _tk1_st_cluster_v2(pb[r] + o, kv, gi * KPT + c)
                                    slot = slot + 1
                if tidx < C:
                    _tk1_st_cluster_v2(_dsmem(hdr.iterator, tidx) + rank * 8, b_s, cnt_s)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            # 4. U, one entry a thread: slot tidx % CPS of source tidx // CPS.
            s_t = tidx // CPS
            usz = cutlass.Int32(0)
            maxb = cutlass.Int32(0)
            cnt_t = cutlass.Int32(0)
            v = cutlass.Int32(-1)
            vid = cutlass.Int32(0)
            if const_expr(self.opt & 2):
                for s in cutlass.range_constexpr(C):
                    cs = rbx[s * BXW + 1]
                    usz = usz + cs
                    maxb = cutlass.max(maxb, rbx[s * BXW])
                    if s_t == s:
                        cnt_t = cs
                jt = tidx - s_t * CPS
                if jt < cnt_t:
                    v = rbx[s_t * BXW + 4 + 2 * jt]
                    vid = rbx[s_t * BXW + 5 + 2 * jt]
            else:
                for s in cutlass.range_constexpr(C):
                    cs = hdr[2 * s + 1]
                    usz = usz + cs
                    maxb = cutlass.max(maxb, hdr[2 * s])
                    if s_t == s:
                        cnt_t = cs
                if tidx - s_t * CPS < cnt_t:
                    v = cv[2 * tidx]
                    vid = cv[2 * tidx + 1]
            if const_expr(self.stop == 3):
                if tidx == 0:
                    mTopk[row, rank] = usz + maxb + v + vid
                if const_expr(self.opt & 2):
                    cute.arch.cluster_wait()
            else:
                self._sbi_select(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4, kk, v, vid, s_t,
                                 usz, maxb)
                # 8. The block list's -1 padding over the cluster's threads.
                for b in cutlass.range_constexpr(-(-k // (C * nt))):
                    pslot = (b * C + rank) * nt + tidx
                    if pslot < k:
                        if pslot >= kk:
                            mTopk[row, pslot] = cutlass.Int32(-1)

    @cute.jit
    def _sbi_select(self, mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4, kk, v, vid, s_t, usz,
                    maxb):
        hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu, stf, sbx, rbx, mbar, cw = (
            bufs)
        nt: cutlass.Constexpr = self.threads
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
        # 5. U's threshold bin (12 bits), then inside it 8 more bits, then its last few keys ranked by one warp:
        # the k-th largest (value, id) of U is (vT, idT) (idT = -1: the whole sub-bin is taken).
        if v >= 0:
            cute.arch.atomic_add(uh1.iterator + (v >> 19), cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
        if const_expr(self.opt & 4):
            self._narrow_w12(uh1, cw, tidx, lane, stu, 19)
        else:
            self._narrow(uh1, tidx, warp, lane, wsum, stu, 19, 12)
        p1 = stu[0]
        m1 = stu[1]
        complete = cutlass.Int32(0)
        if usz >= kk:
            if (p1 >> 19) >= maxb:
                complete = cutlass.Int32(1)
        vt = p1
        idt = cutlass.Int32(-1)
        if const_expr(self.stop == 4):
            if tidx == 0:
                mTopk[row, rank] = p1 + complete
            if const_expr(self.opt & 2):
                cute.arch.cluster_wait()
        else:
            if complete == 1:
                if stu[4] == 0:
                    if v >= 0:
                        if (v & m1) == p1:
                            cute.arch.atomic_add(uh2.iterator + ((v >> 11) & 255), cutlass.Int32(1), scope="cta")
                    cute.arch.sync_threads()
                    if const_expr(self.opt & 8):
                        self._narrow_w8(uh2, lane, stu, 11)
                    else:
                        self._narrow(uh2, tidx, warp, lane, wsum, stu, 11, 8)
                    p2 = stu[0]
                    m2 = stu[1]
                    vt = p2
                    if stu[4] == 0:
                        if v >= 0:
                            if (v & m2) == p2:
                                sl = _tk1_atom_add(_saddr(stu.iterator + 8), 1)
                                if sl < 32:
                                    sub[2 * sl] = v
                                    sub[2 * sl + 1] = vid
                        cute.arch.sync_threads()
                        m = stu[8]
                        if m > 32:
                            complete = cutlass.Int32(0)
                        else:
                            if warp == 0:
                                rem2 = stu[2]
                                xv = cutlass.Int32(-1)
                                xi = cutlass.Int32(0)
                                if lane < m:
                                    xv = sub[2 * lane]
                                    xi = sub[2 * lane + 1]
                                cnt = cutlass.Int32(0)
                                for jj in cutlass.range(m):
                                    yv = _tk1_shfl_idx(xv, jj)
                                    yi = _tk1_shfl_idx(xi, jj)
                                    if (yv > xv) | ((yv == xv) & (yi > xi)):
                                        cnt = cnt + 1
                                if lane < m:
                                    if cnt == rem2 - 1:
                                        stu[10] = xv
                                        stu[11] = xi
                            cute.arch.sync_threads()
                            vt = stu[10]
                            idt = stu[11]
            if const_expr(self.stop == 5):
                if tidx == 0:
                    mTopk[row, rank] = vt + idt + complete
                if const_expr(self.opt & 2):
                    cute.arch.cluster_wait()
            else:
                if complete == 1:
                    # 6. Bitmap of the selected ids (each id once: add = or), prefix popcounts over WPT words a
                    # thread; 7. this CTA's own selected keys written at their rank by id.
                    sel = cutlass.Int32(0)
                    if v >= 0:
                        if (v > vt) | ((v == vt) & (vid >= idt)):
                            sel = cutlass.Int32(1)
                    if sel == 1:
                        cute.arch.atomic_add(bmp.iterator + (vid >> 5), cutlass.Int32(1) << (vid & 31), scope="cta")
                    cute.arch.sync_threads()
                    pc = cutlass.Int32(0)
                    for w in cutlass.range_constexpr(WPT):
                        if tidx * WPT + w < NB:
                            pc = pc + _tk1_popc(bmp[tidx * WPT + w])
                    bpre[tidx] = self._exclusive_scan(pc, warp, lane, wsum)
                    cute.arch.sync_threads()
                    if const_expr(self.stop == 6):
                        if tidx == 0:
                            mTopk[row, rank] = bpre[nt - 1]
                    else:
                        if sel == 1:
                            if s_t == rank:
                                wd = vid >> 5
                                t0 = wd // WPT
                                pos = bpre[t0]
                                for w in cutlass.range_constexpr(WPT):
                                    if t0 * WPT + w < wd:
                                        pos = pos + _tk1_popc(bmp[t0 * WPT + w])
                                pos = pos + _tk1_popc(bmp[wd] & ((cutlass.Int32(1) << (vid & 31)) - 1))
                                mTopk[row, pos] = vid
                if const_expr(self.opt & 2):
                    # Pairs with the relaxed arrive after the exchange: every peer has this CTA's block (and the
                    # fallback's cluster barriers start a fresh phase).
                    cute.arch.cluster_wait()
                if const_expr(self.stop == 0):
                    if complete == 0:
                        self._fallback(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4)

    @cute.jit
    def _fallback(self, mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4):
        """The served algorithm (rounds 1-3, counts exchange, write) on contiguous slices, keys loaded again."""
        hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu, stf, sbx, rbx, mbar, cw = (
            bufs)
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
        q4 = (n4 + (C - 1)) // C
        g_lo = rank * q4
        g_hi = cutlass.min(g_lo + q4, n4)
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT, G), stride=(1, KPT)), cutlass.Int32)
        keys.fill(-1)
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            if gl < g_hi:
                cute.copy(ld_keys, gK[row, (None, gl)], keys[None, j])
            for c in cutlass.range_constexpr(KPT):
                v = cutlass.max(keys[c, j], cutlass.Int32(0))
                if (gl >= g_hi) | (gl * KPT + c >= n):
                    v = cutlass.Int32(-1)
                keys[c, j] = v
        cute.arch.sync_threads()
        self._pass(keys, tidx, warp, lane, hist, merged0, wsum, stf, _PASSES[0][0], _PASSES[0][1], q4)
        self._pass(keys, tidx, warp, lane, hist, merged1, wsum, stf, _PASSES[1][0], _PASSES[1][1], q4)
        self._pass(keys, tidx, warp, lane, hist, merged2, wsum, stf, _PASSES[2][0], _PASSES[2][1], q4)
        prefix2 = stf[0]
        mask2 = stf[1]
        need2 = stf[2]
        pre = cute.make_rmem_tensor(cute.make_layout((G,), stride=(1,)), cutlass.Int32)
        run2 = self._counts(keys, pre, wtot, tidx, warp, lane, q4, prefix2, mask2)
        base2 = cutlass.Int32(0)
        skip = cutlass.Int32(0)
        if tidx < C:
            _tk1_st_cluster(_dsmem(ex.iterator + rank, tidx), run2)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        later = cutlass.Int32(0)
        for rr in cutlass.range_constexpr(C):
            r = C - 1 - rr
            tot2 = ex[r]
            e_r = (tot2 >> 16) & 0xFFFF
            take = cutlass.max(cutlass.min(need2 - later, e_r), cutlass.Int32(0))
            later = later + e_r
            if r < rank:
                base2 = base2 + (tot2 & 0xFFFF) + take
            if r == rank:
                skip = e_r - take
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                gl = g_lo + j * nt + tidx
                ab = pre[j] & 0xFFFF
                cb = (pre[j] >> 16) & 0xFFFF
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        mk = kv & mask2
                        if mk > prefix2:
                            mTopk[row, base2 + ab + cutlass.max(cb - skip, cutlass.Int32(0))] = gl * KPT + c
                            ab = ab + 1
                        if mk == prefix2:
                            if cb >= skip:
                                mTopk[row, base2 + ab + cb - skip] = gl * KPT + c
                            cb = cb + 1


class _Tk1Floor:
    """Chain floor: a PDL launch of rows * ctas CTAs (clusters of `cluster`, 0 = no cluster) that waits, optionally
    loads one 16-byte group a thread of its row slice, and exits."""

    def __init__(self, *, width, key_stride, ctas, cluster, threads, load):
        self.width, self.key_stride, self.ctas, self.C, self.threads, self.load = (
            width, key_stride, ctas, cluster, threads, load)

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, out_ptr: cute.Pointer, rows: cutlass.Int32, stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        mOut = cute.make_tensor(out_ptr, cute.make_layout((rows, 512), stride=(512, 1)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT)
        if const_expr(self.C > 0):
            self.kernel(mKeys, mOut, ld_keys).launch(grid=[rows * self.ctas, 1, 1], block=[self.threads, 1, 1],
                                                     cluster=[self.C, 1, 1], smem=1024, stream=stream, use_pdl=True)
        else:
            self.kernel(mKeys, mOut, ld_keys).launch(grid=[rows * self.ctas, 1, 1], block=[self.threads, 1, 1],
                                                     smem=1024, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mKeys, mOut, ld_keys: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = bidx // self.ctas
        part = bidx - row * self.ctas
        if const_expr(self.C > 0):
            cute.arch.cluster_arrive()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT,), stride=(1,)), cutlass.Int32)
        keys.fill(0)
        if const_expr(self.load):
            cute.copy(ld_keys, gK[row, (None, part * self.threads + tidx)], keys)
        if const_expr(self.C > 0):
            cute.arch.cluster_wait()
        acc = keys[0] + keys[1] + keys[2] + keys[3]
        if acc == cutlass.Int32(12345):
            mOut[row, 0] = acc
        if tidx == 0:
            mOut[row, part] = part


_COMPILED: dict = {}


def launch_floor(scores, out, ctas=8, cluster=8, threads=1024, load=True):
    rows, width = scores.shape
    keys = scores.view(torch.int32)
    key = ("floor", width, scores.stride(0), ctas, cluster, threads, bool(load))
    fn = _COMPILED.get(key)
    if fn is None:
        kern = _Tk1Floor(width=width, key_stride=scores.stride(0), ctas=ctas, cluster=cluster, threads=threads,
                         load=bool(load))
        fn = _COMPILED[key] = cute.compile(
            kern,
            from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn(keys, out.data_ptr(), rows)
    return out


def cluster_for(rows: int) -> int:
    return 8


def supports(scores, k: int = 512) -> bool:
    rows, width = scores.shape
    return (0 < rows <= MAX_ROWS and width % KPT == 0 and MIN_WIDTH <= width <= MAX_WIDTH
            and scores.dtype == torch.float32 and scores.stride(1) == 1 and scores.stride(0) % KPT == 0
            and k <= 4096)


def launch(scores, row_ends, topk_indices, cluster=0, threads=0, cap_per=128, stop=0, opt=0, algo="sbi"):
    """Writes `topk_indices` ([rows, k] int32) from `scores` ([rows, width] fp32) and `row_ends` (int32).
    `algo`: "sbi" (one cluster barrier, `_SbiKernel`) or "tk1" (two barriers, `_Tk1Kernel`)."""
    rows, width = scores.shape
    if rows == 0:
        return topk_indices
    k = topk_indices.shape[1]
    C = int(cluster) or cluster_for(rows)
    keys = scores.view(torch.int32)
    key = (algo, width, scores.stride(0), k, C, int(threads), int(cap_per), int(stop), int(opt))
    fn = _COMPILED.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        if algo == "sbi":
            kern = _SbiKernel(width=width, key_stride=scores.stride(0), k=k, cluster=C, pdl=True, stop=int(stop),
                              opt=int(opt))
        else:
            kern = _Tk1Kernel(width=width, key_stride=scores.stride(0), k=k, cluster=C, threads=int(threads),
                              cap_per=int(cap_per), pdl=True, stop=int(stop), opt=int(opt))
        fn = _COMPILED[key] = cute.compile(
            kern,
            from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, row_ends.data_ptr(), gm, assumed_align=4),
            make_ptr(cutlass.Int32, topk_indices.data_ptr(), gm, assumed_align=4),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn(keys, row_ends.data_ptr(), topk_indices.data_ptr(), rows)
    return topk_indices
