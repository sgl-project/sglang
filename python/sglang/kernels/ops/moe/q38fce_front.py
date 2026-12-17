# SPDX-License-Identifier: Apache-2.0
# MOEC5 (MOEC4 prologue item 2b): FC engine E4 (q38fce_tep.FceTep, opts tmpf.w2mid.xu) as the PDL dependent of the
# served MoeDecodeFront on a TEP4 rank (Qwen3.8-Flash-Next decode, VR200, M <= 6 verify rows).
"""Per CTA (one per SM, 256 threads). Reads the front's tables after griddepcontrol.wait instead of routing itself:
nct (tiles), cta -> local expert, cta -> row limit, p2t (token order inside a tile, as the front writes it), the
front's NVFP4 x (linear scales). FC2 rows go to g2 at the front's permuted positions (8 y + rank of the token in
tile y), so the served finalize all-reduce reads them through the front's e2p.

Shared expert (this rank's TP4 shard): gate_up pairs on warps 0-3 of CTAs 0-39 (one pair per warp; x copied to those
40 CTAs only), act -> global, counter S; every CTA runs its shared-down rows between its FC1 and FC2 epilogues
(sh only feeds the finalize). The shared gate (sigmoid(x . wg)) stays the served kernel.
Roles otherwise as FceTep: warps 4 UMMA, 5 x staging + poll, 6 poll, 7 TMA producer. Spins bounded (trap)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from . import q38fce_tcg_moe as d3
from . import q38fce_tep as fe
from .q38fce_isl_tep import C_S, DCH_T, IS, NLOC, NPT, PMAX_T
from . import q38fce_island as isl
from .q38fce_island import CPL, _RT_BAR, _TAB_BAR, bar_arrive, bar_sync, ld_global_v4
from .q38fce_tcg_moe import (E, EPI_WARPS, H, MMA_WARP, PROD_WARP, STG_WARP, THREADS, TMEM_COLS, TS_SLOTS,
                             _fence_after, _fence_before, _ldg, _smem, _smid, gptr, sptr)
from .q38fce_tep import (BAC1, BAC2, BB2, J1E, J2E, NBAR, NBLK, TS_FC2W, prefetch_tmap)

NPC = NPT // EPI_WARPS        # CTAs holding the shared gate_up pairs (40)
TILE = 8                      # the front's tile (trtllm-gen t128x8: one tile per present local expert at M <= 8)
OPTS = ("tmpf", "w2mid", "xu")
XOPTS = ("pl", "np", "ph", "pq")  # pl: pairs after this CTA's FC1 epilogues; np: no shared expert (timing probe);
                              # ph: pairs on the last NPC CTAs; pq: one pair per CTA (0..159), K split over its 4
                              # epilogue warps (a warp's dot chain is ~4x shorter; partials summed in smem)
KQ = H * 2 // 16 // EPI_WARPS  # 16 B chunks of a pair row per warp in pq (80)
QPL = (KQ + 31) // 32         # chunk slots per lane in pq (3)


class FceFront(fe.FceTep):
    """Engine E4 behind the served front. maxt: the front's table capacity (cta -> expert / limit entries)."""

    def __init__(self, grid, M, maxt, ts=False, opts=OPTS):
        super().__init__(grid, 232448, M, nb=TILE, ts=ts, opts=[o for o in opts if o not in XOPTS])
        assert NPC * EPI_WARPS == NPT and NPC <= grid and maxt <= NLOC and maxt * TILE <= PMAX_T * TILE
        self.maxt = maxt
        self.opts = frozenset(opts)
        self.pl = "pl" in self.opts
        self.np = "np" in self.opts
        self.pq = "pq" in self.opts
        self.npc = NPT if self.pq else NPC                  # pair CTAs
        self.p0 = grid - self.npc if "ph" in self.opts else 0   # first pair CTA
        assert self.p0 >= 0

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 x: Int64, wgu: Int64, wd: Int64, p2t: Int64, cte: Int64, ctl: Int64, nct: Int64, xq: Int64,
                 xsf: Int64, act: Int64, sh: Int64, lines: Int64, g2: Int64, ctrl: Int64, tsb: Int64, xrow: Int32,
                 stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, x, wgu, wd, p2t, cte, ctl, nct, xq, xsf, act, sh,
                    lines, g2, ctrl, tsb, xrow).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               x: Int64, wgu: Int64, wd: Int64, p2t: Int64, cte: Int64, ctl: Int64, nct: Int64, xq: Int64,
               xsf: Int64, act: Int64, sh: Int64, lines: Int64, g2: Int64, ctrl: Int64, tsb: Int64, xrow: Int32):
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
        xbar = sptr(base + L.xbar, Int64, 8)
        xbar_a = base + L.xbar
        if tidx == 0:
            for i in cutlass.range_constexpr(NBAR):
                cnt = 1
                if i == BB2 or i == BB2 + 1:
                    cnt = 2
                cute.arch.mbarrier_init(self._fb(base, i), cnt)
            cute.arch.mbarrier_init(xbar, 1)
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + d3._M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        # static weights into registers before the PDL wait: pair rows (CTAs < NPC), shared-down rows (every CTA)
        wv = cute.make_rmem_tensor((4, 2 * CPL), Int32)
        dv = cute.make_rmem_tensor((4, 4), Int32)
        for zz in cutlass.range_constexpr(4):
            for kk in cutlass.range_constexpr(4):
                dv[zz, kk] = Int32(0)
        item = (bidx - self.p0) * EPI_WARPS + warp
        if cutlass.const_expr(self.pq):
            item = bidx - self.p0
        if warp < EPI_WARPS:
            if cutlass.const_expr(self.pq):
                if bidx >= self.p0 and bidx < self.p0 + self.npc:
                    for i in cutlass.range_constexpr(QPL):
                        cc = lane + 32 * i
                        keep = ((Int32(KQ - 1) - cc) >> 31) ^ Int32(-1)    # all ones for a valid chunk
                        cq = cutlass.min(cc, Int32(KQ - 1)) + KQ * warp
                        qg = ld_global_v4(wgu + Int64(item) * (H * 2) + cq * 16, nc=True)
                        qu = ld_global_v4(wgu + Int64(NPT + item) * (H * 2) + cq * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            wv[z, i] = qg[z] & keep
                            wv[z, QPL + i] = qu[z] & keep
            elif bidx >= self.p0 and bidx < self.p0 + NPC:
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
        if cutlass.const_expr(self.tmpf):
            if tidx == PROD_WARP * 32:
                prefetch_tmap(tmap13)
                prefetch_tmap(tmap2)
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if tidx == 0:
            misc[d3._M_TAG] = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if cutlass.const_expr(not self.np):
            if bidx >= self.p0 and bidx < self.p0 + self.npc:
                if tidx == 4 * 32:
                    cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                    for m in cutlass.range_constexpr(self.M):
                        d3.bulk_g2s(base + L.xs + m * (H * 2), x + Int64(xrow) * (2 * m), H * 2, xbar_a)
        cute.arch.barrier()
        tag = misc[d3._M_TAG]
        if warp < EPI_WARPS:
            if cutlass.const_expr(not self.pl and not self.np):
                self._pairs_f(wv, item, base, act, ctrl, xbar, tsb)
            bar_sync(_TAB_BAR, THREADS)
            self._e_epi_f(a1, a2, norm, lines, g2, base, misc[d3._M_NV], tag, dv, wv, item, xbar, act, sh, ctrl, tsb)
        else:
            self._front_tables(p2t, cte, ctl, nct, base)
            if cutlass.const_expr(self.ts):
                if tidx == 128:
                    self._ts(tsb, 2)
            bar_arrive(_TAB_BAR, THREADS)
            nv = misc[d3._M_NV]
            if warp == MMA_WARP:
                self._e_mma(base, nv, tsb)
            if warp == STG_WARP:
                self._e_stage_x(xq, xsf, base, nv)
            if warp == STG_WARP or warp == STG_WARP + 1:
                self._e_poll(lines, base, nv, tag)
            if warp == PROD_WARP:
                self._e_produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nv, tag, tsb)
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + d3._M_TMEM), TMEM_COLS)

    @cute.jit
    def _front_tables(self, p2t, cte, ctl, nct, base):
        """Warps 4-7: the front's tables in one round of independent loads -> vinfo[y] = local expert of tile y,
        mask[e] = tokens routed to e (bit m), misc NV = tiles."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        t4 = tidx - 128
        mask = _smem(base + L.mask, E)
        vinfo = _smem(base + L.vinfo, NLOC)
        misc = self._misc(base)
        tt = cutlass.min(t4, Int32(self.maxt - 1))
        nv = _ldg(nct)
        e = _ldg(cte + Int64(tt) * 4)
        lim = _ldg(ctl + Int64(tt) * 4) - tt * TILE
        pv = [_ldg(p2t + Int64(tt * TILE + k) * 4) for k in range(TILE)]  # p2t is 8 B aligned at 5 rows
        if t4 < nv:
            mk = Int32(0)
            for k in cutlass.range_constexpr(TILE):
                pk = pv[k]
                if Int32(k) < lim:
                    mk = mk | (Int32(1) << pk)
            vinfo[t4] = e
            mask[e] = mk
        if t4 == 0:
            misc[d3._M_NV] = nv
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)

    @cute.jit
    def _pairs_f(self, wv, item, base, act, ctrl, xbar, tsb):
        """Warps 0-3 of CTAs < NPC: one shared gate_up pair per warp (x from this CTA's bulk copy), then count S."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx >= self.p0 and bidx < self.p0 + self.npc:
            self._wait(xbar, 0)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._tsv(tsb, TS_SLOTS + 0, fe._gtimer())     # x ready (overwrites the entry clock)
            if cutlass.const_expr(self.pq):
                self._pair_q(wv, item, base, act)
            else:
                self._pair(wv, item, base, act)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._tsv(tsb, TS_SLOTS + 1, fe._gtimer())     # warp 0's pair done (overwrites the wait clock)
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            if tidx == 0:
                cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(1), sem="release", scope="gpu")
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 9)

    @cute.jit
    def _pair_q(self, wv, j, base, act):
        """pq: warp q's quarter of gate row j and up row IS + j (chunks KQ q ..) for all rows -> fp32 partials in smem
        (the acts region, free until this CTA's shared down); warp 0 sums the 4 in warp order and stores
        act[m, j] = bf16(silu(bf16 g) * bf16 u)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        ag = [Float32(0.0)] * self.M
        au = [Float32(0.0)] * self.M
        for i in cutlass.range_constexpr(QPL):
            cq = cutlass.min(lane + 32 * i, Int32(KQ - 1)) + KQ * warp
            for m in cutlass.range_constexpr(self.M):
                xv = isl.ld_shared_v4(base + L.xs + m * (H * 2) + cq * 16)
                for z in cutlass.range_constexpr(4):
                    wg = wv[z, i]
                    wu = wv[z, QPL + i]
                    xl = isl.lo_f(xv[z])
                    xh = isl.hi_f(xv[z])
                    ag[m] = isl.fma_f32(isl.lo_f(wg), xl, ag[m])
                    ag[m] = isl.fma_f32(isl.hi_f(wg), xh, ag[m])
                    au[m] = isl.fma_f32(isl.lo_f(wu), xl, au[m])
                    au[m] = isl.fma_f32(isl.hi_f(wu), xh, au[m])
        sel_g = Int32(0)
        sel_u = Int32(0)
        for m in cutlass.range_constexpr(self.M):
            sel_g = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(ag[m])), sel_g)
            sel_u = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(au[m])), sel_u)
        pt = _smem(base + L.acts, 2 * EPI_WARPS * 8, Float32)
        if lane < self.M:
            pt[(2 * warp) * 8 + lane] = isl.as_f32(sel_g)
            pt[(2 * warp + 1) * 8 + lane] = isl.as_f32(sel_u)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if warp == 0:
            if lane < self.M:
                g = isl.add_rn(isl.add_rn(isl.add_rn(pt[lane], pt[16 + lane]), pt[32 + lane]), pt[48 + lane])
                u = isl.add_rn(isl.add_rn(isl.add_rn(pt[8 + lane], pt[24 + lane]), pt[40 + lane]), pt[56 + lane])
                gb = isl.as_f32(d3.bf16_bits_from_f32(g) << 16)
                ub = isl.as_f32(d3.bf16_bits_from_f32(u) << 16)
                isl.st_global_u16(act + (Int64(lane) * IS + j) * 2, d3.bf16_bits_from_f32(isl.silu_mul(gb, ub)))

    @cute.jit
    def _sdown_f(self, dv, act, sh, ctrl, base, tag, tsb):
        """FceTep._sdown with the act-ready counter over the NPC pair CTAs."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tidx // 32
        h0 = bidx * H // self.G
        h1 = (bidx + 1) * H // self.G
        if tidx == 0:
            self._spin(ctrl + C_S * 4, tag * self.npc, ctrl)
            if cutlass.const_expr(self.ts):
                self._ts(tsb, 10)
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
                    av = fe.ld_shared_v4(base + L.acts + m * (IS * 2) + ch * 16)
                    for z in cutlass.range_constexpr(4):
                        w = dv[z, i]
                        acc[m] = fe.fma_f32(fe.lo_f(w), fe.lo_f(av[z]), acc[m])
                        acc[m] = fe.fma_f32(fe.hi_f(w), fe.hi_f(av[z]), acc[m])
                sel = Int32(0)
                for m in cutlass.range_constexpr(self.M):
                    sel = fe.sel_eq(lane, Int32(m), fe.f32_bits(self._wsum(acc[m])), sel)
                sel = fe.as_f32(sel)
                if lane < self.M:
                    fe.st_global_u16(sh + (Int64(lane) * H + hr) * 2, fe.bf16_bits_from_f32(sel))
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._tsv(tsb, TS_SLOTS + 15, fe._gtimer())

    @cute.jit
    def _e_epi_f(self, a1, a2, norm, lines, g2, base, nv, tag, dv, wv, item, xbar, act, sh, ctrl, tsb):
        """Warps 0-3: FC1 jobs -> LL lines; this CTA's shared-down rows; FC2 units -> g2 rows (FceTep._e_epi)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        tl = self._misc(base)[d3._M_TMEM] + ((warp * 32) << 16)
        nc = _ldg(norm, Float32)
        tb = base + L.tbuf + warp * (32 * (self.nb + 1) * 4)
        vinfo = _smem(base + L.vinfo, NLOC)
        mask = _smem(base + L.mask, E)
        j1n = nv * J1E
        j2n = nv * J2E
        i = Int32(0)
        j = bidx
        while j < j1n:
            v = j // J1E
            r = j - v * J1E
            if (warp >> 1) == (r & 1):
                e = vinfo[v] & 511
                self._wait(self._fb(base, BAC1 + i), 0)
                _fence_after()
                if cutlass.const_expr(self.ts):
                    if i == 0 and lane == 0 and (warp & 1) == 0:
                        self._ts(tsb, 6)
                blk = (r >> 1) * 4 + warp
                self._fc1_ll(tl + fe.ACC1 + 8 * i, _ldg(a1 + Int64(e) * 4, Float32), nc, tb,
                             lines + Int64((v * NBLK + blk) * self.M) * 32, tag)
                if cutlass.const_expr(self.ts):
                    if lane == 0:
                        self._ts(tsb, 7)
            i += 1
            j += self.G
        if cutlass.const_expr(self.pl and not self.np):
            self._pairs_f(wv, item, base, act, ctrl, xbar, tsb)
        if cutlass.const_expr(not self.np):
            self._sdown_f(dv, act, sh, ctrl, base, tag, tsb)
        i = Int32(0)
        j = self._f2(bidx)
        while j < j2n:
            v = j // J2E
            u = j - v * J2E
            e = vinfo[v] & 511
            self._wait(self._fb(base, BAC2 + i), 0)
            _fence_after()
            if cutlass.const_expr(self.ts):
                if i == 0 and tidx == 0:
                    self._ts(tsb, 8)
            self._fc2_g2(tl + fe.ACC2 + 8 * i, u, _ldg(a2 + Int64(e) * 4, Float32), v, mask[e], g2)
            i += 1
            j += self.G
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 12)


class FceFrontRunner:
    """Buffers and the compiled FceFront for one device, M rows and front table capacity. Outputs: g2 [maxt * 8, 2560]
    bf16 rows at the front's e2p, sh [M, 2560] bf16 (this rank's shared partial, pre-gate)."""

    def __init__(self, dev, M, maxt, ts=False, nts=1, opts=OPTS):
        assert all(o in OPTS + XOPTS for o in opts), opts
        props = torch.cuda.get_device_properties(dev)
        self.k = FceFront(props.multi_processor_count, M, maxt, ts=ts, opts=opts)
        self.M = M
        self.ctrl = torch.zeros(d3.C_WORDS, dtype=torch.int32, device=dev)
        self.lines = torch.zeros(PMAX_T * NBLK * M * 4, dtype=torch.int64, device=dev)
        self.g2 = torch.zeros(maxt * TILE, H, dtype=torch.bfloat16, device=dev)
        self.act = torch.zeros(M, IS, dtype=torch.bfloat16, device=dev)
        self.sh = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        self.nts = nts
        self.tsb = torch.zeros(nts, self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "M": self.M, "maxt": self.k.maxt, "smem": L.smem, "opts": sorted(self.k.opts),
                "ts": self.k.ts, "engine": "E4/2b"}

    def ready(self, w1) -> bool:
        return self.compiled is not None and w1.data_ptr() in self.tmaps

    def __call__(self, w1, s1, w2, s2, a1, a2, norm, x, wgu, wd, p2t, cte, ctl, nct, xq, xsf, ts_slot=0):
        """w1 / s1 / w2 / s2: the rank's 128 local experts (trtllm-gen layout); a1 / a2: per local expert alphas (fp32);
        norm: the FC2 input scale (fp32 [1]); x [M, 2560] bf16 rows (row stride x.stride(0)); wgu [320, 2560],
        wd [2560, 160] bf16 (TP4 shard); p2t / cte / ctl / nct: the front's tables; xq / xsf: the front's NVFP4 x."""
        assert x.shape == (self.M, H) and x.stride(1) == 1 and x.stride(0) % 8 == 0
        assert wgu.shape == (2 * IS, H) and wd.shape == (H, IS) and w1.shape[0] == NLOC
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (d3.tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), 64, 5),
                               d3.tensor_map(w2.view(torch.uint8).reshape(-1, d3.I // 2), 128, 5))
        t13, t2 = self.tmaps[key]
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        args = [P(t13), P(s1), P(t2), P(s2), P(a1), P(a2), P(norm), P(x), P(wgu), P(wd), P(p2t), P(cte), P(ctl),
                P(nct), P(xq), P(xsf), P(self.act), P(self.sh), P(self.lines), P(self.g2), P(self.ctrl),
                Int64(self.tsb[ts_slot % self.nts].data_ptr()), Int32(x.stride(0))]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2, self.sh
