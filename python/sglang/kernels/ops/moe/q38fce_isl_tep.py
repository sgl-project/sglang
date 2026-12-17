# SPDX-License-Identifier: Apache-2.0
# MOEC3: the Qwen3.8-Flash-Next decode MoE block of one TEP4 rank (router over all 512 experts, top-10, this rank's
# 128 local experts FC1 + FC2, this rank's TP4 shard of the shared expert, the shared gate) in one persistent launch
# on VR200, M <= 8 rows (MTP verify B1 = 4 rows). Port of LLMOE1's island v1 (q38fce_island.py, TP1) whose FC core is
# D3 (q38fce_tcg_moe.py, the port of vLLM PR #72606's TcGemm, Apache-2.0), unchanged.
"""Per CTA (one per SM, 256 threads). Before griddepcontrol.wait: router rows / gate vector (warps 4-6), shared
gate_up pair rows (warp 0 of CTAs < 160) and shared-down rows (warps 0-3) into registers. After the wait:

P1  x [M, 2560] -> smem (bulk copy). warps 4-6: router rows -> lbuf (bf16), item 512 = shared gate: sigmoid(x . wg)
    -> gate (fp32, Triton's sigmoid). warp 7: NVFP4 quant of x -> xq / xsf. CTA arrives on counter R.
    warp 0 (CTAs < 160): shared gate_up pair j -> act[m, j] = bf16(silu(bf16 g) * bf16 u). CTA arrives on counter S.
P2  warps 4-7: wait R; top-10 + RenormalizeNaive per row over all 512 logits (bitwise q38_fused_routing); keep the
    experts in [eoff, eoff + 128); one tile of <= nb rows per local expert; tables in smem; CTA 0 publishes
    e2p (-1 = other rank's expert) / weights / ids. Then D3's MMA, staging and producer roles.
P3  warps 0-3: wait S; shared-down rows [b H / G, (b + 1) H / G) -> sh (bf16, this rank's partial); then D3's
    epilogues -> g2 (bf16 FC2 rows at the permuted positions).
Output = the served finalize-AR inputs (g2, e2p, weights, sh, gate): moe_finalize_shared_gate_all_reduce runs
unchanged as the next PDL kernel (D3's producer triggers dependents once it is out of jobs). This is the FC2-output
hand-off point for AR1's publish / reduce-only finalize.
Every spin is bounded (20 ms) and traps.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm  # noqa: F401
from cutlass.cutlass_dsl import T, dsl_user_op  # noqa: F401

from . import q38fce_island as isl
from . import q38fce_tcg_moe as d3
from .q38fce_island import (CPL, NR, QB, SPIN_NS, _RT_BAR, _TAB_BAR, as_f32, bar_arrive, bar_sync, f32_bits,
                            fma_f32, hi_f, ld_global_cg, ld_global_v4, ld_shared_v4, lo_f, max_u32, popc,
                            red_shared_or, redux_max_u32, sel_eq, shfl_bfly, shfl_up, sigmoid_tl, st_global_u16,
                            st_global_u32, twiddle_in, twiddle_out, add_ftz, sub_ftz, expf_fast, div_approx_ftz)
from .q38fce_tcg_moe import (DONE, E, EPI_WARPS, FC1_JOBS, FP, H, MMA_WARP, NVMAX, PROD_WARP, STG_WARP, THREADS,
                         TMEM_COLS, TOPK, TS_SLOTS, _asm, _fence_after, _fence_before, _gtimer, _ldg, _smem,
                         _smid, bf16_bits_from_f32, gptr, max_f32, sptr)

IS = 160                 # shared-expert intermediate per TP4 rank (640 / 4)
NPT = IS                 # shared gate_up pairs per rank (gate row j, up row IS + j)
DCH_T = IS * 2 // 16     # 16-byte chunks per shared-down row (K = 160): 20
NLOC = 128               # local experts per EP4 rank
C_R, C_S, C_ERR = 4, 8, 24
PMAX_T = 64              # tiles per launch (M * TOPK <= 80 local slots)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "~{memory}", loc, ip)


class IslTep(isl.IslandMoE):
    """One TEP4 rank's MoE block, M rows (constexpr), one persistent launch; `ts` adds per-CTA stamps."""

    def __init__(self, grid, smem_cap, M, nb=8, ts=False, opts=()):
        super().__init__(grid, smem_cap, M, nb=nb)
        self.ts = ts
        # decomposition probes (timing only, results wrong): nox = no x copy / router dots / pairs / quant;
        # nodot = no router dots; nobar = top-k without waiting for counter R; fw = unbounded mbarrier waits (D3's)
        self.opts = frozenset(opts)
        self.nox, self.nodot = "nox" in self.opts, "nodot" in self.opts or "nox" in self.opts
        self.nobar, self.fw = "nobar" in self.opts, "fw" in self.opts
        assert NPT <= grid and M * TOPK <= 32 * 4

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
                 xq: Int64, xsf: Int64, act: Int64, sh: Int64, gout: Int64, eout: Int64, wout: Int64, hq: Int64,
                 hs: Int64, g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, tsb: Int64, eoff: Int32,
                 stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, gsc, x, wr, wgu, wd, wg, lsrc, lbuf, xq, xsf, act,
                    sh, gout, eout, wout, hq, hs, g2, wfl, ctrl, sm_die, tsb, eoff).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream, use_pdl=True)

    # --------------------------------------------------------------------------------------------- bounded waits
    @cute.jit
    def _wait(self, bar, parity):
        if cutlass.const_expr(self.fw):
            while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
                pass
        else:
            t0 = _gtimer()
            while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
                if _gtimer() - t0 > Int32(SPIN_NS):
                    _trap()

    @cute.jit
    def _spin(self, addr, target, ctrl):
        t0 = _gtimer()
        ok = Int32(0)
        while ok == Int32(0):
            v = cute.arch.load(gptr(addr), Int32, sem="acquire", scope="gpu")
            if v - target >= 0:
                ok = Int32(1)
            else:
                if _gtimer() - t0 > Int32(SPIN_NS):
                    _trap()

    @cute.jit
    def _stage_fc2(self, v, s, nn, hq, hs, wfl, tag, base):
        """D3's FC2 staging with a bounded FC1-flag poll."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        _, start, cnt = self._info(base, v)
        fl = gptr(wfl + (v * FC1_JOBS + lane % FC1_JOBS) * 4)
        ok = Int32(0)
        t0 = _gtimer()
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
            if ok == Int32(0):
                if _gtimer() - t0 > Int32(SPIN_NS):
                    _trap()
        cute.arch.sync_warp()
        pos = Int64(start + cutlass.min(lane, cnt - 1))
        b = self._load_b(hq + pos * d3.I_ROW, hs + pos * d3.IS_ROW)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                sh_ = s + h
                if sh_ >= ns:
                    self._wait(self._bar(base, ns + sh_ % ns), ((sh_ // ns) + 1) & 1)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                self._store_b(b, lane, cnt, base + ((s + h) % ns) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            if h < nn:
                self._publish(s + h, base)
        return Int32(0), Int32(0)

    # --------------------------------------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
               xq: Int64, xsf: Int64, act: Int64, sh: Int64, gout: Int64, eout: Int64, wout: Int64, hq: Int64,
               hs: Int64, g2: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, tsb: Int64, eoff: Int32):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
                self._tsv(tsb, TS_SLOTS + 14, _smid())
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        ns = L.nstages
        xbar = sptr(base + L.xbar, Int64, 8)
        xbar_a = base + L.xbar
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(d3.NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + d3.NACC + a), EPI_WARPS)
            cute.arch.mbarrier_init(xbar, 1)
            misc[d3._M_QLEN] = Int32(0)
            misc[d3._M_NU0] = Int32(0)
            d = _ldg(sm_die + Int64(_smid()) * 4)
            if d < 0:
                d = bidx % 2
            misc[d3._M_DIE] = d
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + d3._M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        # static weights into registers before the PDL wait
        wv = cute.make_rmem_tensor((4, 2 * CPL), Int32)
        dv = cute.make_rmem_tensor((4, 4), Int32)
        for zz in cutlass.range_constexpr(4):
            for kk in cutlass.range_constexpr(4):
                dv[zz, kk] = Int32(0)
        item = Int32(-1)
        if warp < EPI_WARPS:
            item = bidx + self.G * warp
            if item < NPT:
                for i in cutlass.range_constexpr(CPL):
                    qg = ld_global_v4(wgu + Int64(item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    qu = ld_global_v4(wgu + Int64(NPT + item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    for z in cutlass.range_constexpr(4):
                        wv[z, i] = qg[z]
                        wv[z, CPL + i] = qu[z]
            h0 = bidx * H // self.G
            h1 = (bidx + 1) * H // self.G
            for i in cutlass.range_constexpr(4):
                hr = h0 + warp + 4 * i
                if hr < h1:
                    if lane < DCH_T:
                        q = ld_global_v4(wd + Int64(hr) * (IS * 2) + lane * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            dv[z, i] = q[z]
        else:
            if warp < 7:
                item = bidx + self.G * (warp - 4)
                if item <= NR:
                    src = wr + Int64(item) * (H * 2)
                    if item == NR:
                        src = wg
                    for i in cutlass.range_constexpr(CPL):
                        qr = ld_global_v4(src + (lane + 32 * i) * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            wv[z, i] = qr[z]
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if tidx == 0:
            misc[d3._M_TAG] = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if cutlass.const_expr(not self.nox):
            if tidx == 4 * 32:
                cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                d3.bulk_g2s(base + L.xs, x, self.M * H * 2, xbar_a)
        cute.arch.barrier()
        tag = misc[d3._M_TAG]
        if cutlass.const_expr(not self.nox):
            self._wait(xbar, 0)
        if warp < EPI_WARPS:
            if cutlass.const_expr(not self.nox):
                if item < NPT:
                    self._pair(wv, item, base, act)
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            if tidx == 0:
                cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(1), sem="release", scope="gpu")
            self._sdown_epi(dv, a1, a2, norm, hq, hs, g2, wfl, act, sh, ctrl, base, tag, tsb)
        else:
            if cutlass.const_expr(not self.nodot):
                if warp < 7:
                    if item <= NR:
                        self._router_row(wv, item, base, lbuf, gout)
            if cutlass.const_expr(not self.nox):
                if warp == 7:
                    self._quant(base, gsc, xq, xsf)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            if tidx == 128:
                cute.arch.atomic_add(gptr(ctrl + C_R * 4), Int32(1), sem="release", scope="gpu")
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 9)
                if cutlass.const_expr(not self.nobar):
                    self._spin(ctrl + C_R * 4, tag * self.G, ctrl)
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 10)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            self._route_t(lsrc, base, eoff, eout, wout)
            if cutlass.const_expr(self.ts):
                if tidx == 128:
                    self._ts(tsb, 2)
            bar_arrive(_TAB_BAR, THREADS)
            nu = misc[d3._M_NV]
            nu0 = misc[d3._M_NU0]
            if warp == MMA_WARP:
                self._mma(base, nu, nu0, tsb)
            if warp == STG_WARP or warp == STG_WARP + 1:
                self._stage_i(xq, xsf, hq, hs, wfl, base, nu, nu0)
            if warp == PROD_WARP:
                self._produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0, tsb, Int32(0))
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + d3._M_TMEM), TMEM_COLS)

    # --------------------------------------------------------------------------------------------- P1
    @cute.jit
    def _pair(self, wv, j, base, act):
        """Warp: gate row j and up row IS + j for all rows -> act[m, j] = bf16(silu(bf16 g) * bf16 u)."""
        lane = cute.arch.lane_idx()
        ag = [Float32(0.0)] * self.M
        au = [Float32(0.0)] * self.M
        ag = self._dots(wv, 0, base, ag)
        au = self._dots(wv, CPL, base, au)
        sel_g = Int32(0)
        sel_u = Int32(0)
        for m in cutlass.range_constexpr(self.M):
            sel_g = sel_eq(lane, Int32(m), f32_bits(self._wsum(ag[m])), sel_g)
            sel_u = sel_eq(lane, Int32(m), f32_bits(self._wsum(au[m])), sel_u)
        sel_g = as_f32(sel_g)
        sel_u = as_f32(sel_u)
        if lane < self.M:
            gb = as_f32(bf16_bits_from_f32(sel_g) << 16)
            ub = as_f32(bf16_bits_from_f32(sel_u) << 16)
            st_global_u16(act + (Int64(lane) * IS + j) * 2, bf16_bits_from_f32(isl.silu_mul(gb, ub)))

    @cute.jit
    def _router_row(self, wv, n, base, lbuf, gout):
        """Warp: router row n (logits[m, n] = bf16(x[m] . Wr[n])); n == 512: gate[m] = sigmoid(x[m] . wg) (fp32)."""
        lane = cute.arch.lane_idx()
        acc = [Float32(0.0)] * self.M
        acc = self._dots(wv, 0, base, acc)
        sel = Int32(0)
        for m in cutlass.range_constexpr(self.M):
            sel = sel_eq(lane, Int32(m), f32_bits(self._wsum(acc[m])), sel)
        sel = as_f32(sel)
        if lane < self.M:
            if n < NR:
                st_global_u16(lbuf + (Int64(lane) * NR + n) * 2, bf16_bits_from_f32(sel))
            else:
                cute.arch.store(gptr(gout + Int64(lane) * 4, Float32), sigmoid_tl(sel))

    # --------------------------------------------------------------------------------------------- P2
    @cute.jit
    def _route_t(self, lsrc, base, eoff, eout, wout):
        """Warps 4-7: top-10 + RenormalizeNaive per row over all 512 experts (q38_fused_routing, bitwise), masks of
        the local experts [eoff, eoff + 128), one tile per present local expert, the tables D3 reads, e2p (-1 for
        another rank's expert). CTA 0 publishes e2p [M * 10] int32, ids [M * 10] int32 (eout) and weights (wout)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        t4 = tidx - 128
        wi = t4 // 32
        mask = _smem(base + L.mask, E)
        poff = _smem(base + L.poff, E)
        ids = _smem(base + L.ids, 8 * TOPK)
        wts = _smem(base + L.wts, 8 * TOPK)
        e2p = _smem(base + L.e2p, 8 * TOPK)
        p2t = _smem(base + L.p2t, 8 * TOPK * self.nb)
        vinfo = _smem(base + L.vinfo, NVMAX)
        iw = self._iw(base)
        misc = self._misc(base)
        mask[t4] = Int32(0)
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        t = wi
        while t < self.M:
            r0 = ld_global_v4(lsrc + Int64(t) * (NR * 2) + lane * 32)
            r1 = ld_global_v4(lsrc + Int64(t) * (NR * 2) + lane * 32 + 16)
            w = [r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3]]
            keys = []
            for i in cutlass.range_constexpr(8):
                for hf in cutlass.range_constexpr(2):
                    bits = (w[i] >> (16 * hf)) & Int32(0xFFFF)
                    keys.append((twiddle_in(bits) << 16) | (Int32(65535) - (lane * 16 + 2 * i + hf)))
            mine = Int32(0)
            for r in cutlass.range_constexpr(TOPK):
                lm = keys[0]
                for i in cutlass.range_constexpr(1, 16):
                    lm = max_u32(lm, keys[i])
                top = redux_max_u32(lm)
                for i in cutlass.range_constexpr(16):
                    keys[i] = sel_eq(keys[i], top, Int32(0), keys[i])
                mine = sel_eq(lane, Int32(r), top, mine)
            expert = Int32(65535) - (mine & Int32(0xFFFF))
            si = as_f32(twiddle_out((mine >> 16) & Int32(0xFFFF)) << 16)
            mx = as_f32(Int32(-8388608))  # -inf
            if lane < TOPK:
                mx = si
            for mk in cutlass.range_constexpr(5):
                mx = max_f32(mx, as_f32(shfl_bfly(f32_bits(mx), 16 >> mk)))
            ns_ = Float32(0.0)
            if lane < TOPK:
                ns_ = expf_fast(sub_ftz(si, mx))
            sm = ns_
            for mk in cutlass.range_constexpr(5):
                sm = add_ftz(sm, as_f32(shfl_bfly(f32_bits(sm), 16 >> mk)))
            if lane < TOPK:
                wb = bf16_bits_from_f32(div_approx_ftz(ns_, sm))
                ids[t * TOPK + lane] = expert
                wts[t * TOPK + lane] = wb
                le = expert - eoff
                if (le >> 7) == Int32(0):
                    red_shared_or((base + L.mask + le * 4), Int32(1) << t)
            t += 4
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        # one tile per present local expert (M <= nb): exclusive scan, one local expert per thread
        cj = popc(mask[t4])
        pres = cutlass.min(cj, Int32(1))
        inc = pres
        for k in cutlass.range_constexpr(5):
            nv = shfl_up(inc, 1 << k)
            if lane >= (1 << k):
                inc = inc + nv
        if lane == 31:
            iw[wi] = inc
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        excl = inc - pres
        for k in cutlass.range_constexpr(3):
            if wi > k:
                excl = excl + iw[k]
        if cj > 0:
            poff[t4] = excl * self.nb
            vinfo[excl] = t4 | ((excl * self.nb) << 9) | (cj << 25)
        if t4 == NLOC // 2:
            misc[d3._M_NU0] = excl
        if t4 == NLOC - 1:
            misc[d3._M_NV] = excl + pres
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        if t4 < self.M * TOPK:
            tt = t4 // TOPK
            e = ids[t4]
            le = e - eoff
            pos = Int32(-1)
            if (le >> 7) == Int32(0):
                pos = poff[le] + popc(mask[le] & ((Int32(1) << tt) - 1))
                p2t[pos] = tt
            e2p[t4] = pos
            if bidx == 0:
                st_global_u32(eout + Int64(t4) * 4, pos)
                st_global_u32(eout + Int64(self.M * TOPK + t4) * 4, e)
                st_global_u16(wout + Int64(t4) * 2, wts[t4])
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)

    # --------------------------------------------------------------------------------------------- P3
    @cute.jit
    def _sdown_epi(self, dv, a1, a2, norm, hq, hs, g2, wfl, act, sh, ctrl, base, tag, tsb):
        """Warps 0-3: once every shared act column is in (S), this CTA's shared-down rows -> sh; then D3's
        epilogues (FC1 SwiGLU + NVFP4 -> hq / hs + flags; FC2 bf16 rows -> g2)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tidx // 32
        h0 = bidx * H // self.G
        h1 = (bidx + 1) * H // self.G
        if tidx == 0:
            self._spin(ctrl + C_S * 4, tag * self.G, ctrl)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        acts_t = _smem(base + L.acts, self.M * IS // 2)
        q = tidx
        while q < self.M * DCH_T:
            v = ld_global_v4(act + Int64(q) * 16)
            for z in cutlass.range_constexpr(4):
                acts_t[q * 4 + z] = v[z]
            q += EPI_WARPS * 32
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        ch = cutlass.min(lane, Int32(DCH_T - 1))
        for i in cutlass.range_constexpr(4):
            hr = h0 + warp + 4 * i
            if hr < h1:
                acc = [Float32(0.0)] * self.M
                for m in cutlass.range_constexpr(self.M):
                    av = ld_shared_v4(base + L.acts + m * (IS * 2) + ch * 16)
                    for z in cutlass.range_constexpr(4):
                        w = dv[z, i]
                        acc[m] = fma_f32(lo_f(w), lo_f(av[z]), acc[m])
                        acc[m] = fma_f32(hi_f(w), hi_f(av[z]), acc[m])
                sel = Int32(0)
                for m in cutlass.range_constexpr(self.M):
                    sel = sel_eq(lane, Int32(m), f32_bits(self._wsum(acc[m])), sel)
                sel = as_f32(sel)
                if lane < self.M:
                    st_global_u16(sh + (Int64(lane) * H + hr) * 2, bf16_bits_from_f32(sel))
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._tsv(tsb, TS_SLOTS + 15, _gtimer())
        bar_sync(_TAB_BAR, THREADS)
        misc = self._misc(base)
        nu = misc[d3._M_NV]
        nu0 = misc[d3._M_NU0]
        self._epilogue(a1, a2, norm, hq, hs, g2, wfl, base, nu, nu0, tsb, tsb)


# ------------------------------------------------------------------------------------------------- host
class IslTepRunner:
    """Buffers, descriptors and the compiled TEP4 island for one device and row count M. Outputs (the served
    finalize-AR inputs): g2 [P, 2560] bf16 rows at e2p, e2p [M * 10] int32 (-1 = other rank), wts [M, 10] bf16,
    sh [M, 2560] bf16 (this rank's shared partial, pre-gate), gate [M] fp32 (sigmoid applied)."""

    def __init__(self, dev, M, smid_die, a1, a2, norm, gsc, nb=8, smem_cap=0, ts=False, nts=1, opts=()):
        props = torch.cuda.get_device_properties(dev)
        self.k = IslTep(props.multi_processor_count, smem_cap or props.shared_memory_per_block_optin, M, nb=nb,
                        ts=ts, opts=opts)
        self.M = M
        self.smid_die = smid_die.to(dev, torch.int32).contiguous()
        self.a1, self.a2, self.norm, self.gsc = (t.to(dev, torch.float32).reshape(-1).contiguous()
                                                 for t in (a1, a2, norm, gsc))
        P = PMAX_T * nb
        self.ctrl = torch.zeros(d3.C_WORDS, dtype=torch.int32, device=dev)
        self.wfl = torch.zeros(NVMAX * FC1_JOBS, dtype=torch.int32, device=dev)
        self.hq = torch.zeros(P, d3.I // 2, dtype=torch.uint8, device=dev)
        self.hs = torch.zeros(P, d3.I // 16, dtype=torch.uint8, device=dev)
        self.g2 = torch.zeros(P, H, dtype=torch.bfloat16, device=dev)
        self.lbuf = torch.zeros(M, NR, dtype=torch.bfloat16, device=dev)
        self.xq = torch.zeros(M, H // 2, dtype=torch.uint8, device=dev)
        self.xsf = torch.zeros(M, H // 16, dtype=torch.uint8, device=dev)
        self.act = torch.zeros(M, IS, dtype=torch.bfloat16, device=dev)
        self.sh = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        self.gate = torch.zeros(M, dtype=torch.float32, device=dev)
        self.eout = torch.zeros(2 * M * TOPK, dtype=torch.int32, device=dev)
        self.e2p = self.eout[: M * TOPK]
        self.ids = self.eout[M * TOPK:]
        self.wts = torch.zeros(M, TOPK, dtype=torch.bfloat16, device=dev)
        self.nts = nts
        self.tsb = torch.zeros(nts, self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "M": self.M, "nb": self.k.nb, "nstages": L.nstages, "stage_bytes": L.stage,
                "smem": L.smem, "ts": self.k.ts, "opts": sorted(self.k.opts)}

    def __call__(self, w1, s1, w2, s2, x, lsrc, wr, wgu, wd, wg, eoff=0, ts_slot=0, a1=None, a2=None):
        """x [M, 2560] bf16; lsrc: the logits top-k reads ([M, 512] bf16: self.lbuf for the island's own router, or
        fixed logits); wr [512, 2560], wgu [320, 2560] ([gate; up] TP4 shard), wd [2560, 160], wg [2560] (bf16);
        w1 / s1 / w2 / s2: this rank's 128 local experts (trtllm-gen layout); eoff: first global expert id."""
        assert x.shape[0] == self.M and x.is_contiguous() and lsrc.is_contiguous()
        assert wgu.shape == (2 * IS, H) and wd.shape == (H, IS) and w1.shape[0] == NLOC
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (d3.tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), d3.ROWS, d3.KC // 128),
                               d3.tensor_map(w2.view(torch.uint8).reshape(-1, d3.I // 2), d3.ROWS, d3.I // 128))
        t13, t2 = self.tmaps[key]
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        a1 = self.a1 if a1 is None else a1
        a2 = self.a2 if a2 is None else a2
        args = [P(t13), P(s1), P(t2), P(s2), P(a1), P(a2), P(self.norm), P(self.gsc), P(x), P(wr), P(wgu), P(wd),
                P(wg), P(lsrc), P(self.lbuf), P(self.xq), P(self.xsf), P(self.act), P(self.sh), P(self.gate),
                P(self.eout), P(self.wts), P(self.hq), P(self.hs), P(self.g2), P(self.wfl), P(self.ctrl),
                P(self.smid_die), Int64(self.tsb[ts_slot % self.nts].data_ptr()), Int32(eoff)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2

    def stamps(self):
        """Per launch slot: int64 globaltimer stamps [nts, G, 16] (low 32 bits unwrapped against slot 1)."""
        t = self.tsb.view(self.nts, self.k.G, 2, TS_SLOTS)[:, :, 0, :].long().cpu()
        return t
