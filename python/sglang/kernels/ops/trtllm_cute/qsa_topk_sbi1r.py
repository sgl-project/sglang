# SPDX-License-Identifier: Apache-2.0
"""SBI1 S1R: the served SBI block top-k (`qsa_topk_fast._SbiKernel`, opt 2 = BX exchange) with a one-round selection.

Same front as the served kernel (interleaved 4-key groups, local 12-bit cut b_s, BX bulk exchange of each CTA's keys
in bins >= b_s). Each CTA's BX header also carries the max and the min of the keys it sent (words 2 and 3).

Selection on U (one key a thread), replacing the served 12-bit narrow + 8-bit narrow + <= 32-key warp rank + bitmap
scan:
  1. One 4096-bin histogram over the window [lo, hi]: lo = max(max_s b_s << 19, min sent key), hi = max sent key,
     bin = (key - lo) >> s with s the fewest bits that fit hi - lo in 12. Any monotone binning is exact; this one is
     at least as fine as the served 20-bit prefix whenever hi - lo < 2^23.
  2. One block narrow (the served `_narrow`) -> threshold bin T, its count h and how many of it to take (rem).
     Complete (U holds the global top-k) iff U has >= k keys at or above lo, the served rule restated.
  3. Keys in bins > T set their bit in the id bitmap; if the whole bin T is taken its keys do too, otherwise bin T's
     h <= capc keys are compacted and 4. ranked by (value, id) (ties to the higher block), the top rem set their bit.
  5. One warp scan of the bitmap popcounts; the per-warp sums are scanned by every warp after the barrier, so each
     CTA writes its own selected ids at their rank by id after one barrier instead of two.
Rows that are not complete (or whose bin T holds more than capc keys and is not taken whole) run the served fallback,
so the output is the served output for any input: same ids, same order, same -1 padding."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as TK
from sglang.kernels.ops.trtllm_cute.qsa_topk_fast import (
    _HIST,
    _PASSES,
    KPT,
    _bx_arrive_relaxed,
    _bx_push,
    _bx_wait,
    _saddr,
    _tk1_atom_add,
    _tk1_popc,
    _tk1_scan_add,
    _tk1_shfl_idx,
)
from sglang.kernels.ops.trtllm_cute.utils import make_ptr

_I32_MAX = 0x7FFFFFFF


@dsl_user_op
def _s1r_redux(x, op: str, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], f"redux.sync.{op}.s32 $0, $1, -1;", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _s1r_clz(x, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], "clz.b32 $0, $1;", "=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _s1r_red_shared(addr, val, op: str, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        f"red.shared.{op}.s32 [$0], $1;", "r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class _Sbi1rKernel(TK._SbiKernel):
    """`_SbiKernel` opt 2 with the one-round selection (module docstring). `capc`: most keys of bin T ranked in
    place; `dbg`: also write one word a row (bit 0 complete, bit 1 bin T taken whole, bits 4-15 h, bits 16-20 s,
    bit 21 window valid)."""

    def __init__(self, *, width, key_stride, k, cluster, pdl, capc=64, dbg=False):
        super().__init__(width=width, key_stride=key_stride, k=k, cluster=cluster, pdl=pdl, stop=0, opt=2)
        self.capc = int(capc)
        assert 1 <= self.capc <= self.C * self.cps, self.capc
        self.dbg = bool(dbg)

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, end_ptr: cute.Pointer, topk_ptr: cute.Pointer, dbg_ptr: cute.Pointer,
                 rows: cutlass.Int32, stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        mEnd = cute.make_tensor(end_ptr, cute.make_layout((rows,), stride=(1,)))
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mDbg = cute.make_tensor(dbg_ptr, cute.make_layout((rows,), stride=(1,)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT)
        self.kernel(mKeys, mEnd, mTopk, mDbg, ld_keys).launch(
            grid=[rows * self.C, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.C, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, mDbg, ld_keys: cute.CopyAtom):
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

        # Same buffers as the served kernel (opt 2); cv (unused by BX) holds bin T's keys.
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
        cw = hist
        sbx = buf(self.bxw)
        rbx = buf(C * self.bxw)
        mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,), stride=(1,)), byte_alignment=8)
        wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if wu == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar.iterator, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, C * self.bxw * 4)
            cute.arch.mbarrier_init_fence()

        row = bidx // C
        # 0. Zeroed counts and bitmap, the row's length, before the wait (as served); BX header max / min seeds.
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
                uh1[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        if tidx < 256:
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
            sbx[2] = cutlass.Int32(-1)
            sbx[3] = cutlass.Int32(_I32_MAX)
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
        bufs = (hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu, stf, sbx,
                rbx, mbar, cw)
        self._s1r(mKeys, mTopk, mDbg, ld_keys, bufs, keys, tidx, warp, lane, rank, row, n, n4, kk)

    @cute.jit
    def _s1r(self, mKeys, mTopk, mDbg, ld_keys, bufs, keys, tidx, warp, lane, rank, row, n, n4, kk):
        hist, uh1, merged0, merged1, uh2, merged2, bmp, cv, hdr, sub, bpre, ex, wsum, wtot, stc, stu, stf, sbx, rbx, mbar, cw = (
            bufs)
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        CPS: cutlass.Constexpr = self.cps
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
        BXW: cutlass.Constexpr = self.bxw
        CAPC: cutlass.Constexpr = self.capc
        # 2. Local 12-bit histogram; b_s above the bin of this CTA's (CPS + 1)-th key (served).
        for j in cutlass.range_constexpr(G):
            for c in cutlass.range_constexpr(KPT):
                kv = keys[c, j]
                if kv >= 0:
                    cute.arch.atomic_add(hist.iterator + (kv >> 19), cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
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
        # 3. BX (served): this CTA's keys in bins >= b_s compacted into its block, bulk-copied to every CTA. The
        # header also gets the max and min key sent (warp redux, one shared red a warp; seeded before the wait).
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
        tmax = cutlass.Int32(-1)
        tmin = cutlass.Int32(_I32_MAX)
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
                            tmax = cutlass.max(tmax, kv)
                            tmin = cutlass.min(tmin, kv)
        wmax = _s1r_redux(tmax, "max")
        wmin = _s1r_redux(tmin, "min")
        if lane == 0:
            if wmax >= 0:
                _s1r_red_shared(_saddr(sbx.iterator + 2), wmax, "max")
                _s1r_red_shared(_saddr(sbx.iterator + 3), wmin, "min")
        if tidx == 0:
            sbx[0] = b_s
            sbx[1] = cnt_s
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        wu = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if wu == 0:
            with cute.arch.elect_one():
                for r in cutlass.range_constexpr(C):
                    _bx_push(_saddr(rbx.iterator) + rank * (BXW * 4), _saddr(mbar.iterator), _saddr(sbx.iterator), r,
                             BXW * 4)
        _bx_wait(_saddr(mbar.iterator), 0)
        _bx_arrive_relaxed()

        # 4. U, one entry a thread (slot tidx % CPS of source tidx // CPS); lanes 0..C-1 read the C headers and the
        # warp reduces them (|U|, max b_s, max key, min key) with no barrier.
        s_t = tidx // CPS
        hb = cutlass.Int32(0)
        hc = cutlass.Int32(0)
        hx = cutlass.Int32(-1)
        hn = cutlass.Int32(_I32_MAX)
        if lane < C:
            hb = rbx[lane * BXW]
            hc = rbx[lane * BXW + 1]
            hx = rbx[lane * BXW + 2]
            hn = rbx[lane * BXW + 3]
        usz = _s1r_redux(hc, "add")
        maxb = _s1r_redux(hb, "max")
        hi = _s1r_redux(hx, "max")
        umin = _s1r_redux(hn, "min")
        cnt_t = _tk1_shfl_idx(hc, s_t)
        jt = tidx - s_t * CPS
        v = cutlass.Int32(-1)
        vid = cutlass.Int32(0)
        if jt < cnt_t:
            v = rbx[s_t * BXW + 4 + 2 * jt]
            vid = rbx[s_t * BXW + 5 + 2 * jt]

        # 5. The window [lo, hi] in 4096 bins of 2^s: lo bounds the k-th from below whenever U is complete.
        lo = cutlass.max(cutlass.min(maxb, cutlass.Int32(_HIST - 1)) << 19, umin)
        win = cutlass.Int32(0)
        if maxb < _HIST:
            if hi >= lo:
                if kk > 0:
                    win = cutlass.Int32(1)
        span = cutlass.max(hi - lo, cutlass.Int32(0))
        sh = cutlass.Int32(0)
        if span >= _HIST:
            sh = 20 - _s1r_clz(span)
        b = cutlass.Int32(-1)
        if win == 1:
            if v >= lo:
                b = cutlass.min((v - lo) >> sh, cutlass.Int32(_HIST - 1))
                cute.arch.atomic_add(uh1.iterator + b, cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
        self._narrow(uh1, tidx, warp, lane, wsum, stu, 19, 12)
        tb = stu[0] >> 19
        rem = stu[2]
        hcnt = stu[3]
        whole = stu[4]
        complete = cutlass.Int32(0)
        if kk == 0:
            complete = cutlass.Int32(1)
        if hcnt > 0:
            if (whole == 1) | (hcnt <= CAPC):
                complete = cutlass.Int32(1)
        if const_expr(self.dbg):
            if rank == 0:
                if tidx == 0:
                    mDbg[row] = (complete | (whole << 1) | (cutlass.min(hcnt, cutlass.Int32(4095)) << 4)
                                 | (sh << 16) | (win << 21))
        if complete == 1:
            if kk > 0:
                # 6. Bits of the keys above bin T (and of bin T when it is taken whole); bin T's keys compacted.
                sel = cutlass.Int32(0)
                if b > tb:
                    sel = cutlass.Int32(1)
                if b == tb:
                    if whole == 1:
                        sel = cutlass.Int32(1)
                    else:
                        sl = _tk1_atom_add(_saddr(stu.iterator + 8), 1)
                        cv[2 * sl] = v
                        cv[2 * sl + 1] = vid
                if sel == 1:
                    cute.arch.atomic_add(bmp.iterator + (vid >> 5), cutlass.Int32(1) << (vid & 31), scope="cta")
                cute.arch.sync_threads()
                if whole == 0:
                    # 7. Bin T's h keys ranked by (value, id), ties to the higher block: the top rem set their bits.
                    if tidx < hcnt:
                        xv = cv[2 * tidx]
                        xi = cv[2 * tidx + 1]
                        cnt = cutlass.Int32(0)
                        for y in cutlass.range(hcnt):
                            yv = cv[2 * y]
                            yi = cv[2 * y + 1]
                            if (yv > xv) | ((yv == xv) & (yi > xi)):
                                cnt = cnt + 1
                        if cnt < rem:
                            cute.arch.atomic_add(bmp.iterator + (xi >> 5), cutlass.Int32(1) << (xi & 31), scope="cta")
                    cute.arch.sync_threads()
                # 8. Popcounts of WPT bitmap words a thread, one warp scan, warp totals to smem; one barrier.
                pc = cutlass.Int32(0)
                for w in cutlass.range_constexpr(WPT):
                    if tidx * WPT + w < NB:
                        pc = pc + _tk1_popc(bmp[tidx * WPT + w])
                pin = pc
                for d in (1, 2, 4, 8, 16):
                    pin = _tk1_scan_add(pin, d)
                bpre[tidx] = pin - pc
                if lane == 31:
                    wsum[warp] = pin
                cute.arch.sync_threads()
                # 9. Every warp scans the warp totals; each CTA writes its own selected keys at their rank by id.
                ws = wsum[lane]
                wsc = ws
                for d in (1, 2, 4, 8, 16):
                    wsc = _tk1_scan_add(wsc, d)
                wd = cutlass.max(vid, cutlass.Int32(0)) >> 5
                t0 = wd // WPT
                wbase = _tk1_shfl_idx(wsc - ws, (t0 >> 5) & 31)
                if b >= tb:
                    if s_t == rank:
                        word = bmp[wd]
                        if ((word >> (vid & 31)) & 1) != 0:
                            pos = wbase + bpre[t0]
                            for w in cutlass.range_constexpr(WPT):
                                if t0 * WPT + w < wd:
                                    pos = pos + _tk1_popc(bmp[t0 * WPT + w])
                            pos = pos + _tk1_popc(word & ((cutlass.Int32(1) << (vid & 31)) - 1))
                            mTopk[row, pos] = vid
        # Pairs with the relaxed arrive after the exchange (served).
        cute.arch.cluster_wait()
        if complete == 0:
            self._fallback(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4)
        # 10. The block list's -1 padding over the cluster's threads.
        for bb in cutlass.range_constexpr(-(-k // (C * nt))):
            pslot = (bb * C + rank) * nt + tidx
            if pslot < k:
                if pslot >= kk:
                    mTopk[row, pslot] = cutlass.Int32(-1)


_COMPILED: dict = {}


def supports(scores, k: int = 512) -> bool:
    return TK.supports(scores, k)


def launch(scores, row_ends, topk_indices, capc=64, dbg=None):
    """`qsa_topk_fast.launch(..., opt=2)` with the S1R selection: the same `topk_indices` ([rows, k] int32).
    `dbg`: optional [rows] int32 tensor, one word a row (see `_Sbi1rKernel`); a separate compiled variant."""
    rows, width = scores.shape
    if rows == 0:
        return topk_indices
    k = topk_indices.shape[1]
    C = TK.cluster_for(rows)
    keys = scores.view(torch.int32)
    key = ("s1r", width, scores.stride(0), k, C, int(capc), dbg is not None)
    fn = _COMPILED.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        kern = _Sbi1rKernel(width=width, key_stride=scores.stride(0), k=k, cluster=C, pdl=True, capc=int(capc),
                            dbg=dbg is not None)
        fn = _COMPILED[key] = cute.compile(
            kern,
            from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, row_ends.data_ptr(), gm, assumed_align=4),
            make_ptr(cutlass.Int32, topk_indices.data_ptr(), gm, assumed_align=4),
            make_ptr(cutlass.Int32, (dbg if dbg is not None else row_ends).data_ptr(), gm, assumed_align=4),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn(keys, row_ends.data_ptr(), topk_indices.data_ptr(), (dbg if dbg is not None else row_ends).data_ptr(), rows)
    return topk_indices


def q38_preflight():
    """ovlpre hook: compile S1R at 4 rows x 65536 and check its ids bitwise against the served SBI (opt 2)."""
    g = torch.Generator(device="cuda").manual_seed(1)
    lens = torch.tensor([23250, 23249, 600, 50000], dtype=torch.int32, device="cuda")
    for s in (torch.randn(4, 65536, generator=g, device="cuda").exp(),
              torch.randint(0, 8, (4, 65536), generator=g, device="cuda").float()):
        ref = torch.full((4, 512), -7, dtype=torch.int32, device="cuda")
        out = ref.clone()
        TK.launch(s, lens, ref, opt=2)
        launch(s, lens, out)
        assert torch.equal(out, ref), "qsa_topk_sbi1r: ids differ from the served SBI"
