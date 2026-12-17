# SPDX-License-Identifier: Apache-2.0
# LLMOE1: the Qwen3.8-Flash-Next decode MoE block (router, top-10, NVFP4 quant, FC1 + FC2, shared expert, gated
# finalize) in one persistent launch on VR200, for M <= 8 rows (MTP verify B1 = 4 rows, B2 = 8). The FC1 / FC2 core
# is D3 (q38fce_tcg_moe.py, the port of vLLM PR #72606's TcGemm, Apache-2.0), unchanged; this file adds the phases
# around it and moves the routing tables from the trtllm-gen metadata into shared memory.
"""Per CTA (one per SM, 256 threads), after griddepcontrol.wait:

P1  warps 4-6: router rows (item i -> CTA i % G, warp 4 + i // G; item 512 = the shared-expert gate dot),
    warp 7: NVFP4 quant of x blocks (CuTe-DSL fp4_quantize recipe, bitwise to q38_fused_routing); then CTA arrives
    on counter R.  warps 0-3: shared gate_up pairs (gate row j, up row 640 + j) -> silu(g) * u -> act; CTA arrives
    on counter S.  CUDA-core GEMVs, FP32 accumulation (summation order differs from the chain: Q2).
P2  warps 4-7: wait R; top-10 + RenormalizeNaive per token (q38_fused_routing / FlashInfer, bitwise), per-expert
    token masks, one tile of <= nb tokens per expert, tables in smem (vinfo, p2t, e2p, weights); then D3's MMA,
    staging and producer roles.
P3  warps 0-3: wait S; shared down rows [b H / G, (b + 1) H / G) -> sh; arrive on the column-slice counters F[p]
    (p = 256-column slice); then D3's epilogues. Every FC2 job (expert tile v, slice p) arrives on F[p]; the arrival
    that completes F[p] (nu tiles + SHC[p] shared-down CTAs) finalizes slice p: the FP32 FMA chain over the top-10
    slots (fma.rn.ftz, slot order), bf16, + sigmoid(gate dot) * sh -> out (bf16).
Counters R / S grow by G per launch (target tag * G, int32 wrap); F[p] is reset by its finalizer. Spin waits are
bounded (20 ms, then ctrl[C_ERR] = 1 and the kernel finishes with wrong results instead of hanging).
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import q38fce_tcg_moe as d3
from .q38fce_tcg_moe import (A_BYTES, B_OFF, CHUNKS, DIE_SHIFT, DONE, E, EPI_WARPS, FC1_JOBS, FC2_UNITS, FP, H, I,
                         MMA_WARP, NACC, NVMAX, PROD_WARP, SLICE, SLICE_SF, STG_WARP, TB_WARP, THREADS, TMEM_COLS,
                         TOPK, TS_SLOTS, X_BYTES, XS_BYTES, _asm, _f, _f32, _fence_after, _fence_before, _gmem,
                         _gtimer, _i32, _ldg, _smem, _smid, abs_f32, as_f32, bf16_bits_from_f32, bulk_g2s,
                         cvt_e2m1x2, gptr, max_f32, mul_f32, rcp_approx, sptr)

NR = 512                     # router rows
NPAIR = I                    # shared gate_up pairs (gate row j, up row I + j)
KW = H // 2                  # 32-bit words per BF16 row of K = 2560
KCH = H * 2 // 16            # 16-byte chunks per BF16 row (320)
CPL = KCH // 32              # chunks per lane (10)
DW = I // 2                  # words per shared-down row (K = 640)
DCH = I * 2 // 16            # 16-byte chunks per down row (80)
SLICES = H // 256            # finalize column slices (one per FC2 job)
QB = H // 16                 # NVFP4 blocks per row (160)
C_R, C_S, C_F, C_ERR = 4, 8, 12, 24
_RT_BAR, _TAB_BAR = 3, 4     # named barriers: warps 4-7 (128); tables ready (warps 4-7 arrive, 0-3 sync; 256)
SPIN_NS = 20_000_000
LOG2E_BITS = 0x3FB8AA3B


def shared_rows(b, G):
    return b * H // G, (b + 1) * H // G


def shc_table(G):
    """CTAs whose shared-down rows touch each 256-column slice."""
    c = [0] * SLICES
    for b in range(G):
        h0, h1 = shared_rows(b, G)
        if h1 > h0:
            for p in range(h0 // 256, (h1 - 1) // 256 + 1):
                c[p] += 1
    return c


# ------------------------------------------------------------------------------------------------- inline PTX
@dsl_user_op
def ld_shared_v4(addr, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_i32(addr, loc, ip)],
               "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r,~{memory}", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_global_v4(addr, nc: bool = False, *, loc=None, ip=None):
    """16 bytes at global `addr`: .nc for weights, .cg (L2) for data other CTAs wrote in this launch."""
    q = "nc" if nc else "cg"
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [Int64(addr).ir_value(loc=loc, ip=ip)],
               f"ld.global.{q}.v4.u32 {{$0, $1, $2, $3}}, [$4];", "=r,=r,=r,=r,l,~{memory}", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def ld_global_cg(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.global.cg.u32 $0, [$1];",
                      "=r,l,~{memory}", loc, ip))


@dsl_user_op
def st_global_u16(addr, v, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), _i32(v, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }", "l,r,~{memory}", loc, ip)


@dsl_user_op
def st_global_u32(addr, v, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), _i32(v, loc, ip)], "st.global.u32 [$0], $1;",
         "l,r,~{memory}", loc, ip)


@dsl_user_op
def st_global_v2(addr, a, b, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), _i32(a, loc, ip), _i32(b, loc, ip)],
         "st.global.v2.u32 [$0], {$1, $2};", "l,r,r,~{memory}", loc, ip)


@dsl_user_op
def st_global_u8(addr, v, *, loc=None, ip=None):
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), _i32(v, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.u8 [$0], t; }", "l,r,~{memory}", loc, ip)


@dsl_user_op
def red_shared_or(addr, v, *, loc=None, ip=None):
    _asm(None, [_i32(addr, loc, ip), _i32(v, loc, ip)], "red.shared.or.b32 [$0], $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def bar_arrive(bar_id: int, n: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {n};", "~{memory}", loc, ip)


@dsl_user_op
def bar_sync(bar_id: int, n: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {n};", "~{memory}", loc, ip)


@dsl_user_op
def shfl_bfly(x, m: int, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], f"shfl.sync.bfly.b32 $0, $1, {m}, 0x1f, 0xffffffff;", "=r,r",
                      loc, ip))


@dsl_user_op
def shfl_up(x, d: int, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], f"shfl.sync.up.b32 $0, $1, {d}, 0, 0xffffffff;", "=r,r", loc, ip))


@dsl_user_op
def redux_max_u32(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r", loc, ip))


@dsl_user_op
def max_u32(a, b, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "max.u32 $0, $1, $2;", "=r,r,r", loc, ip,
                      side=False))


@dsl_user_op
def popc(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(x, loc, ip)], "popc.b32 $0, $1;", "=r,r", loc, ip, side=False))


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None):
    return Int32(llvm.bitcast(T.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def fma_f32(a, b, c, *, loc=None, ip=None):
    return _f("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def fma_ftz(a, b, c, *, loc=None, ip=None):
    return _f("fma.rn.ftz.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def add_ftz(a, b, *, loc=None, ip=None):
    return _f("add.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def sub_ftz(a, b, *, loc=None, ip=None):
    return _f("sub.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def expf_fast(a, *, loc=None, ip=None):
    """nvcc --use_fast_math expf: ex2.approx.ftz(x * log2(e))."""
    return _f("{ .reg .f32 t; mul.ftz.f32 t, $1, 0f3FB8AA3B; ex2.approx.ftz.f32 $0, t; }", a, loc=loc, ip=ip)


@dsl_user_op
def div_approx_ftz(a, b, *, loc=None, ip=None):
    return _f("div.approx.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def silu_mul(g, u, *, loc=None, ip=None):
    """act_and_mul_kernel's silu(g) * u under --use_fast_math (sm107_shared_expert_act.SILU_MUL_PTX)."""
    return _f("{ .reg .f32 ar_t, ar_e, ar_d, ar_s; mul.ftz.f32 ar_t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 ar_e, ar_t; "
              "add.ftz.f32 ar_d, ar_e, 0f3F800000; div.approx.ftz.f32 ar_s, $1, ar_d; mul.ftz.f32 $0, ar_s, $2; }",
              g, u, loc=loc, ip=ip)


@dsl_user_op
def sigmoid_tl(x, *, loc=None, ip=None):
    """tl.sigmoid(x) = 1 / (1 + exp(-x)) (Triton: ex2.approx of x * log2e, div.rn)."""
    return _f("{ .reg .f32 t, e, d; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 e, t; add.f32 d, e, 0f3F800000; "
              "div.rn.f32 $0, 0f3F800000, d; }", x, loc=loc, ip=ip)


@dsl_user_op
def bmax_bf16x2(a, b, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip)], "max.bf16x2 $0, $1, $2;", "=r,r,r", loc, ip,
                      side=False))


@dsl_user_op
def bf16x2_hmax(v, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_i32(v, loc, ip)],
                        "{ .reg .b32 lo, hi; .reg .f32 f0, f1; and.b32 lo, $1, 0xFFFF; shr.b32 hi, $1, 16; "
                        "shl.b32 lo, lo, 16; shl.b32 hi, hi, 16; mov.b32 f0, lo; mov.b32 f1, hi; max.f32 $0, f0, f1; }",
                        "=f,r", loc, ip, side=False))


@dsl_user_op
def e4m3_of(a, *, loc=None, ip=None):
    """cvt.rn.satfinite.e4m3x2.f32 pair, 0, a: the scale byte (q38_fused_routing cvt_f32_to_e4m3 & 0xFF)."""
    return Int32(_asm(T.i32(), [_f32(a, loc, ip)],
                      "{ .reg .b16 pair; .reg .f32 zero; mov.f32 zero, 0f00000000; "
                      "cvt.rn.satfinite.e4m3x2.f32 pair, zero, $1; cvt.u32.u16 $0, pair; and.b32 $0, $0, 255; }",
                      "=r,f", loc, ip, side=False))


@dsl_user_op
def nvfp4_out_scale(fp8, gs, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_i32(fp8, loc, ip), _f32(gs, loc, ip)],
                        "{ .reg .pred pz; .reg .b16 p8, hl, hh; .reg .b32 h2; .reg .f32 sf, rg, pr, rs; "
                        "cvt.u16.u32 p8, $1; cvt.rn.f16x2.e4m3x2 h2, p8; mov.b32 {hl, hh}, h2; cvt.f32.f16 sf, hl; "
                        "rcp.approx.ftz.f32 rg, $2; mul.f32 pr, sf, rg; rcp.approx.ftz.f32 rs, pr; "
                        "setp.eq.f32 pz, sf, 0f00000000; selp.f32 $0, 0f00000000, rs, pz; }",
                        "=f,r,f", loc, ip, side=False))


@dsl_user_op
def sel_eq(a, b, x, y, *, loc=None, ip=None):
    """(a == b) ? x : y (32-bit)."""
    return Int32(_asm(T.i32(), [_i32(a, loc, ip), _i32(b, loc, ip), _i32(x, loc, ip), _i32(y, loc, ip)],
                      "{ .reg .pred p; setp.eq.u32 p, $1, $2; selp.b32 $0, $3, $4, p; }", "=r,r,r,r,r", loc, ip,
                      side=False))


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None):
    return _f("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


def twiddle_in(bits):
    """cub TwiddleIn for bf16 bits: bits ^ (sign ? 0xFFFF : 0x8000)."""
    return bits ^ (Int32(0x8000) | (((bits >> 15) & Int32(1)) * Int32(0x7FFF)))


def twiddle_out(bits):
    """cub TwiddleOut: bits ^ (sign ? 0x8000 : 0xFFFF)."""
    return bits ^ (Int32(0x8000) | ((Int32(1) - ((bits >> 15) & Int32(1))) * Int32(0x7FFF)))


def lo_f(w):
    return as_f32(w << 16)


def hi_f(w):
    return as_f32(w & Int32(-65536))


# ------------------------------------------------------------------------------------------------- layout
class _IslLayout(d3._Layout):
    """D3's smem layout plus the island's: x rows (bf16), shared-down act rows (bf16), expert masks and tile offsets,
    the top-10 (ids, weights, permuted positions), the token map, the x-copy mbarrier and a few words."""

    def __init__(self, nb, smem_cap, M):
        self.M = M
        self.nbv = nb
        super().__init__(nb, smem_cap, grp=False)

    def _place(self, ns):
        end = super()._place(ns)
        o = d3._round_up(end, 128)
        self.xs = o
        o += self.M * H * 2
        self.acts = o
        o += self.M * I * 2
        self.mask = o
        o += E * 4
        self.poff = o
        o += E * 4
        self.ids = o
        o += 8 * TOPK * 4
        self.wts = o
        o += 8 * TOPK * 4
        self.e2p = o
        o += 8 * TOPK * 4
        self.p2t = o
        o += 8 * TOPK * self.nbv * 4
        self.iw = o          # [0, 8) scan partials, [8] finalize-slice mask, [9] tag copy
        o += 16 * 4
        o = d3._round_up(o, 8)
        self.xbar = o
        o += 8
        self.smem = o
        return o


class IslandMoE(d3.TcgMoE):
    """The MoE block of one decode layer, M rows (constexpr), in one persistent launch."""

    def __init__(self, grid, smem_cap, M, nb=8, steal=True, evict_first=True, fin_fma=True):
        assert 1 <= M <= nb <= 32 and nb in (8, 16, 32)
        super().__init__(grid, smem_cap, epi=0, steal=steal, evict_first=evict_first, nb=nb)
        self.M = M
        self.fin_fma = fin_fma  # finalize gate * s + f as one fma (Triton fp fusion) or mul then add
        self.L = _IslLayout(nb, smem_cap, M)
        self.text = d3._stage_ptx(nb, self.L.sfb_off, self.L.sfb_pitch)
        assert NR + 1 <= 3 * grid and NPAIR <= EPI_WARPS * grid and M * QB <= 32 * grid
        self.shc = shc_table(grid)

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
                 xq: Int64, xsf: Int64, act: Int64, sh: Int64, gd: Int64, hq: Int64, hs: Int64, g2: Int64,
                 out: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, rdbg: Int64, stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, gsc, x, wr, wgu, wd, wg, lsrc, lbuf, xq, xsf, act,
                    sh, gd, hq, hs, g2, out, wfl, ctrl, sm_die, rdbg).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream, use_pdl=True)

    @cute.jit
    def _iw(self, base):
        return _smem(base + self.L.iw, 16)

    @cute.jit
    def _spin(self, addr, target, ctrl):
        """One thread: acquire-poll the int32 at `addr` until (value - target) >= 0 (wrapping); bounded."""
        t0 = _gtimer()
        ok = Int32(0)
        while ok == Int32(0):
            v = cute.arch.load(gptr(addr), Int32, sem="acquire", scope="gpu")
            if v - target >= 0:
                ok = Int32(1)
            else:
                if _gtimer() - t0 > Int32(SPIN_NS):
                    cute.arch.store(gptr(ctrl + C_ERR * 4), Int32(1), sem="relaxed", scope="gpu")
                    ok = Int32(1)

    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               gsc: Int64, x: Int64, wr: Int64, wgu: Int64, wd: Int64, wg: Int64, lsrc: Int64, lbuf: Int64,
               xq: Int64, xsf: Int64, act: Int64, sh: Int64, gd: Int64, hq: Int64, hs: Int64, g2: Int64,
               out: Int64, wfl: Int64, ctrl: Int64, sm_die: Int64, rdbg: Int64):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = cute.arch.lane_idx()
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        misc = self._misc(base)
        ns = L.nstages
        xbar = sptr(base + L.xbar, Int64, 8)
        xbar_a = base + L.xbar
        iw0 = self._iw(base)
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + NACC + a), EPI_WARPS)
            cute.arch.mbarrier_init(xbar, 1)
            iw0[8] = Int32(0)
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
        # weight rows of this warp's P1 item into registers before the PDL wait (weights are static)
        wv = cute.make_rmem_tensor((4, 2 * CPL), Int32)
        item = Int32(-1)
        if warp < EPI_WARPS:
            item = bidx + self.G * warp
            if item < NPAIR:
                for i in cutlass.range_constexpr(CPL):
                    qg = ld_global_v4(wgu + Int64(item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    qu = ld_global_v4(wgu + Int64(NPAIR + item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    for z in cutlass.range_constexpr(4):
                        wv[z, i] = qg[z]
                        wv[z, CPL + i] = qu[z]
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
        if tidx == 0:
            misc[d3._M_TAG] = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu") + 1
        if tidx == 4 * 32:
            cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
            bulk_g2s(base + L.xs, x, self.M * H * 2, xbar_a)
        cute.arch.barrier()
        tag = misc[d3._M_TAG]
        # ---------------------------------------------------------------- P1
        self._wait(xbar, 0)
        if warp < EPI_WARPS:
            if item < NPAIR:
                self._pair(wv, item, base, act)
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            if tidx == 0:
                cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(1), sem="release", scope="gpu")
            self._shared_down_and_epilogue(a1, a2, norm, hq, hs, g2, wfl, wd, act, sh, gd, out, ctrl, base, tag)
        else:
            if warp < 7:
                if item <= NR:
                    self._router_row(wv, item, base, lbuf, gd)
            if warp == 7:
                self._quant(base, gsc, xq, xsf)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            if tidx == 128:
                cute.arch.atomic_add(gptr(ctrl + C_R * 4), Int32(1), sem="release", scope="gpu")
            # ------------------------------------------------------------ P2
            if tidx == 128:
                self._spin(ctrl + C_R * 4, tag * self.G, ctrl)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
            self._route(lsrc, base, rdbg)
            bar_arrive(_TAB_BAR, THREADS)
            nu = misc[d3._M_NV]
            nu0 = misc[d3._M_NU0]
            if warp == MMA_WARP:
                self._mma(base, nu, nu0, base)
            if warp == STG_WARP or warp == STG_WARP + 1:
                self._stage_i(xq, xsf, hq, hs, wfl, base, nu, nu0)
            if warp == PROD_WARP:
                self._produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nu, nu0, base, Int32(0))
        _fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + d3._M_TMEM), TMEM_COLS)

    # ------------------------------------------------------------------------------------------------- P1 pieces
    def _dots(self, wv, c0, base, acc):
        """acc[m] += row(wv[:, c0 : c0 + CPL]) . x[m] over this lane's chunks (lane + 32 i). Plain Python, traced
        inline (trace-time loops only)."""
        lane = cute.arch.lane_idx()
        for i in range(CPL):
            for m in range(self.M):
                xv = ld_shared_v4(base + self.L.xs + m * (H * 2) + (lane + 32 * i) * 16)
                for q in range(4):
                    w = wv[q, c0 + i]
                    acc[m] = fma_f32(lo_f(w), lo_f(xv[q]), acc[m])
                    acc[m] = fma_f32(hi_f(w), hi_f(xv[q]), acc[m])
        return acc

    def _wsum(self, v):
        """Butterfly sum of a warp's f32 values (every lane gets the sum). Plain Python, traced inline."""
        for mk in range(5):
            v = add_rn(v, as_f32(shfl_bfly(f32_bits(v), 16 >> mk)))
        return v

    @cute.jit
    def _pair(self, wv, j, base, act):
        """Warp: gate row j and up row I + j for all rows -> act[m, j] = bf16(silu(bf16 g) * bf16 u)."""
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
            st_global_u16(act + (Int64(lane) * I + j) * 2, bf16_bits_from_f32(silu_mul(gb, ub)))

    @cute.jit
    def _router_row(self, wv, n, base, lbuf, gd):
        """Warp: router row n (logits[m, n] = bf16(x[m] . Wr[n])), or for n == 512 the gate dot (fp32)."""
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
                cute.arch.store(gptr(gd + Int64(lane) * 4, Float32), sel)

    @cute.jit
    def _quant(self, base, gsc, xq, xsf):
        """Warp 7: NVFP4 blocks j = b + G * lane of x (q38_fused_routing quantize_block, bitwise)."""
        lane = cute.arch.lane_idx()
        bidx, _, _ = cute.arch.block_idx()
        j = bidx + self.G * lane
        if j < self.M * QB:
            row = j // QB
            col = j - row * QB
            a = ld_shared_v4(base + self.L.xs + row * (H * 2) + col * 32)
            b = ld_shared_v4(base + self.L.xs + row * (H * 2) + col * 32 + 16)
            h = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
            mk = Int32(0x7FFF7FFF)
            m01 = bmax_bf16x2(h[0] & mk, h[1] & mk)
            m23 = bmax_bf16x2(h[2] & mk, h[3] & mk)
            m45 = bmax_bf16x2(h[4] & mk, h[5] & mk)
            m67 = bmax_bf16x2(h[6] & mk, h[7] & mk)
            bmx = bf16x2_hmax(bmax_bf16x2(bmax_bf16x2(m01, m23), bmax_bf16x2(m45, m67)))
            gs = _ldg(gsc, Float32)
            sf = mul_f32(gs, mul_f32(bmx, rcp_approx(Float32(6.0))))
            fp8 = e4m3_of(sf)
            osc = nvfp4_out_scale(fp8, gs)
            s = []
            for i in cutlass.range_constexpr(8):
                s.append(mul_f32(lo_f(h[i]), osc))
                s.append(mul_f32(hi_f(h[i]), osc))
            wlo = Int32(0)
            whi = Int32(0)
            for k in cutlass.range_constexpr(4):
                wlo = wlo | (cvt_e2m1x2(s[2 * k + 1], s[2 * k]) << (8 * k))
                whi = whi | (cvt_e2m1x2(s[2 * k + 9], s[2 * k + 8]) << (8 * k))
            st_global_v2(xq + Int64(row) * X_BYTES + col * 8, wlo, whi)
            st_global_u8(xsf + Int64(row) * XS_BYTES + col, fp8)

    # ------------------------------------------------------------------------------------------------- P2
    @cute.jit
    def _route(self, lsrc, base, rdbg):
        """Warps 4-7: top-10 + RenormalizeNaive per row (q38_fused_routing select / renormalize_naive), the expert
        masks, one tile per routed expert (expert order, rows in token order) and the tables D3 reads."""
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
        for j in cutlass.range_constexpr(4):
            mask[4 * t4 + j] = Int32(0)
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
                red_shared_or((base + L.mask + expert * 4), Int32(1) << t)
            t += 4
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        # one tile per routed expert (M <= nb): exclusive scan of the 512 present flags, 4 experts per thread
        c = []
        pres = Int32(0)
        for j in cutlass.range_constexpr(4):
            cj = popc(mask[4 * t4 + j])
            c.append(cj)
            pres = pres + cutlass.min(cj, Int32(1))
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
        tl = excl
        for j in cutlass.range_constexpr(4):
            e = 4 * t4 + j
            if c[j] > 0:
                poff[e] = tl * self.nb
                vinfo[tl] = e | ((tl * self.nb) << 9) | (c[j] << 25)
                tl += 1
        if t4 == 64:
            misc[d3._M_NU0] = excl
        if t4 == 127:
            misc[d3._M_NV] = tl
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        if t4 < self.M * TOPK:
            tt = t4 // TOPK
            e = ids[t4]
            pos = poff[e] + popc(mask[e] & ((Int32(1) << tt) - 1))
            e2p[t4] = pos
            p2t[pos] = tt
            if bidx == 0:
                cute.arch.store(gptr(rdbg + Int64(t4) * 4), e)
                cute.arch.store(gptr(rdbg + Int64(80 + t4) * 4), wts[t4])
                cute.arch.store(gptr(rdbg + Int64(160 + t4) * 4), pos)
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)

    # ------------------------------------------------------------------------------------------------- P3
    @cute.jit
    def _stage_i(self, x, xsf, hq, hs, wfl, base, nu, nu0):
        """D3's _stage with the token map in smem."""
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        ns = self.L.nstages
        tag = self._misc(base)[d3._M_TAG]
        p2t = _smem(base + self.L.p2t, 8 * TOPK * self.nb)
        s = Int32(0)
        k = Int32(0)
        f2 = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v, _ = self._fc1_dec(base, voff, c)
                    _, start, cnt = self._info(base, v)
                    row = Int64(p2t[start + cutlass.min(lane, cnt - 1)])
                    q = kw
                    while q < d3.FC1_STAGES:
                        sq = s + q
                        b = self._load_b(x + row * X_BYTES + q * SLICE, xsf + row * XS_BYTES + q * SLICE_SF)
                        if sq >= ns:
                            self._wait(self._bar(base, ns + sq % ns), ((sq // ns) + 1) & 1)
                        self._store_b(b, lane, cnt, base + (sq % ns) * self.L.stage)
                        self._publish(sq, base)
                        q += 2
                    s += d3.FC1_STAGES
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    if f2 % 2 == kw:
                        v, _ = self._fc2_unit(base, voff, u0)
                        self._stage_fc2(v, s, nn, hq, hs, wfl, tag, base)
                    s += nn
                    f2 += 1
            k += 1

    @cute.jit
    def _arrive_slice(self, ctrl, p, nu, base):
        """Thread 0 of the epilogue group: one arrival on F[p]; marks slice p for finalize if it completes F[p]."""
        old = cute.arch.atomic_add(gptr(ctrl + (C_F + p) * 4), Int32(1), sem="acq_rel", scope="gpu")
        tgt = nu
        for q in cutlass.range_constexpr(SLICES):
            if p == q:
                tgt = nu + self.shc[q]
        if old == tgt - 1:
            cute.arch.store(gptr(ctrl + (C_F + p) * 4), Int32(0), sem="relaxed", scope="gpu")
            iw = self._iw(base)
            iw[8] = iw[8] | (Int32(1) << p)

    @cute.jit
    def _finalize_marked(self, base, g2, sh, gd, out):
        """Epilogue group (128 threads): finalize every slice marked in iw[8], then clear the marks."""
        tidx, _, _ = cute.arch.thread_idx()
        iw = self._iw(base)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        mk = iw[8]
        if mk != Int32(0):
            p = Int32(0)
            while p < SLICES:
                if ((mk >> p) & Int32(1)) != Int32(0):
                    self._finalize(p, base, g2, sh, gd, out)
                p += 1
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if tidx == 0:
            iw[8] = Int32(0)

    @cute.jit
    def _finalize(self, p, base, g2, sh, gd, out):
        """Slice p (256 columns) of every row: thread t owns columns 256 p + 2 t, + 1."""
        tidx, _, _ = cute.arch.thread_idx()
        L = self.L
        e2p = _smem(base + L.e2p, 8 * TOPK)
        wts = _smem(base + L.wts, 8 * TOPK)
        col = p * 256 + 2 * tidx
        for m in cutlass.range_constexpr(self.M):
            gate = sigmoid_tl(as_f32(ld_global_cg(gd + Int64(m) * 4)))
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            for k in cutlass.range_constexpr(TOPK):
                pos = e2p[m * TOPK + k]
                sc = as_f32(wts[m * TOPK + k] << 16)
                v = ld_global_cg(g2 + (Int64(pos) * H + col) * 2)
                a0 = fma_ftz(sc, lo_f(v), a0)
                a1 = fma_ftz(sc, hi_f(v), a1)
            f0 = as_f32(bf16_bits_from_f32(a0) << 16)
            f1 = as_f32(bf16_bits_from_f32(a1) << 16)
            sv = ld_global_cg(sh + (Int64(m) * H + col) * 2)
            r0 = Float32(0.0)
            r1 = Float32(0.0)
            if cutlass.const_expr(self.fin_fma):
                r0 = fma_f32(gate, lo_f(sv), f0)
                r1 = fma_f32(gate, hi_f(sv), f1)
            else:
                r0 = add_rn(mul_f32(gate, lo_f(sv)), f0)
                r1 = add_rn(mul_f32(gate, hi_f(sv)), f1)
            st_global_u32(out + (Int64(m) * H + col) * 2, bf16_bits_from_f32(r0) | (bf16_bits_from_f32(r1) << 16))

    @cute.jit
    def _shared_down_and_epilogue(self, a1, a2, norm, hq, hs, g2, wfl, wd, act, sh, gd, out, ctrl, base, tag):
        """Warps 0-3 after their gate_up pair: shared down rows of this CTA, then D3's epilogues with the slice
        arrivals and the finalize of completed slices."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tidx // 32
        h0 = bidx * H // self.G
        h1 = (bidx + 1) * H // self.G
        # Wd rows h0 + warp + 4 i into registers (lane chunks lane, lane + 32, lane + 64 < 80)
        dv = cute.make_rmem_tensor((4, 3 * 4), Int32)
        for zz in cutlass.range_constexpr(4):
            for kk in cutlass.range_constexpr(12):
                dv[zz, kk] = Int32(0)
        for i in cutlass.range_constexpr(4):
            h = h0 + warp + 4 * i
            if h < h1:
                for c in cutlass.range_constexpr(3):
                    if lane + 32 * c < DCH:
                        q = ld_global_v4(wd + (Int64(h) * I * 2) + (lane + 32 * c) * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            dv[z, 3 * i + c] = q[z]
        if tidx == 0:
            self._spin(ctrl + C_S * 4, tag * self.G, ctrl)
            self._spin(ctrl + C_R * 4, tag * self.G, ctrl)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        # act rows -> smem (M x 80 chunks)
        acts_t = _smem(base + L.acts, self.M * DW)
        q = tidx
        while q < self.M * DCH:
            v = ld_global_v4(act + Int64(q) * 16)
            for z in cutlass.range_constexpr(4):
                acts_t[q * 4 + z] = v[z]
            q += EPI_WARPS * 32
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        for i in cutlass.range_constexpr(4):
            h = h0 + warp + 4 * i
            if h < h1:
                acc = [Float32(0.0)] * self.M
                for c in cutlass.range_constexpr(3):
                    # chunk lane + 64 >= 80 for lanes >= 16: weights stay 0, the act read is clamped in range
                    ch = cutlass.min(lane + 32 * c, DCH - 1)
                    for m in cutlass.range_constexpr(self.M):
                        av = ld_shared_v4(base + L.acts + m * (I * 2) + ch * 16)
                        for z in cutlass.range_constexpr(4):
                            w = dv[z, 3 * i + c]
                            acc[m] = fma_f32(lo_f(w), lo_f(av[z]), acc[m])
                            acc[m] = fma_f32(hi_f(w), hi_f(av[z]), acc[m])
                sel = Int32(0)
                for m in cutlass.range_constexpr(self.M):
                    sel = sel_eq(lane, Int32(m), f32_bits(self._wsum(acc[m])), sel)
                sel = as_f32(sel)
                if lane < self.M:
                    st_global_u16(sh + (Int64(lane) * H + h) * 2, bf16_bits_from_f32(sel))
        bar_sync(_TAB_BAR, THREADS)
        misc = self._misc(base)
        nu = misc[d3._M_NV]
        nu0 = misc[d3._M_NU0]
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if tidx == 0:
            p = h0 // 256
            while p <= (h1 - 1) // 256:
                self._arrive_slice(ctrl, p, nu, base)
                p += 1
        self._finalize_marked(base, g2, sh, gd, out)
        self._epilogue_i(a1, a2, norm, hq, hs, g2, wfl, sh, gd, out, ctrl, base, nu, nu0)

    @cute.jit
    def _epilogue_i(self, a1, a2, norm, hq, hs, g2, wfl, sh, gd, out, ctrl, base, nu, nu0):
        """D3's _epilogue (epi 0, no stamps) plus one F[p] arrival per FC2 job and the finalize it may complete."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        misc = self._misc(base)
        tag = misc[d3._M_TAG]
        nc = _ldg(norm, Float32)
        tl = misc[d3._M_TMEM] + ((warp * 32) << 16) + L.acc_col
        tb = base + L.tbuf + warp * L.tb_warp
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            xj = self._job(base, k)
            if xj == Int32(DONE):
                done = Int32(1)
            else:
                d = xj >> DIE_SHIFT
                c = xj & ((1 << DIE_SHIFT) - 1)
                nud = nu0 + d * (nu - 2 * nu0)
                voff = d * nu0
                if c < nud * FC1_JOBS:
                    v, jb = self._fc1_dec(base, voff, c)
                    e, start, cnt = self._info(base, v)
                    ta = self._acc_wait(base, tl, ka)
                    al = _ldg(a1 + Int64(e) * 4, Float32)
                    self._fc1_out(ta, cnt, start, jb * 4 + warp, al, al, nc, hq, hs, tb, hq)
                    self._acc_free(base, ka)
                    cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
                    if tidx == 0:
                        cute.arch.store(gptr(wfl + (v * FC1_JOBS + jb) * 4), tag, sem="release", scope="gpu")
                    ka += 1
                else:
                    u0, nn = self._fc2_job(nud, c - nud * FC1_JOBS)
                    v, blk0 = self._fc2_unit(base, voff, u0)
                    e, start, cnt = self._info(base, v)
                    al = _ldg(a2 + Int64(e) * 4, Float32)
                    for h in cutlass.range_constexpr(FP):
                        if h < nn:
                            _, blk = self._fc2_unit(base, voff, u0 + h)
                            ta = self._acc_wait(base, tl, ka)
                            self._fc2_out(ta, cnt, start, blk, al, g2)
                            self._acc_free(base, ka)
                            ka += 1
                    cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
                    if tidx == 0:
                        self._arrive_slice(ctrl, blk0 // 2, nu, base)
                    self._finalize_marked(base, g2, sh, gd, out)
            k += 1


# ------------------------------------------------------------------------------------------------- host
class IslandRunner:
    """Buffers, descriptors and the compiled island for one device and row count M."""

    def __init__(self, dev, M, smid_die, a1, a2, norm, gsc, nb=8, smem_cap=0, fin_fma=True, nslot=1):
        props = torch.cuda.get_device_properties(dev)
        self.k = IslandMoE(props.multi_processor_count, smem_cap or props.shared_memory_per_block_optin, M, nb=nb,
                           fin_fma=fin_fma)
        self.M = M
        self.nslot = nslot
        self.smid_die = smid_die.to(dev, torch.int32).contiguous()
        self.a1, self.a2, self.norm, self.gsc = (t.to(dev, torch.float32).reshape(-1).contiguous()
                                                 for t in (a1, a2, norm, gsc))
        P = NVMAX * nb
        self.ctrl = torch.zeros(nslot, d3.C_WORDS, dtype=torch.int32, device=dev)
        self.wfl = torch.zeros(nslot, NVMAX * FC1_JOBS, dtype=torch.int32, device=dev)
        self.hq = torch.zeros(P, I // 2, dtype=torch.uint8, device=dev)
        self.hs = torch.zeros(P, I // 16, dtype=torch.uint8, device=dev)
        self.g2 = torch.zeros(P, H, dtype=torch.bfloat16, device=dev)
        self.lbuf = torch.zeros(M, NR, dtype=torch.bfloat16, device=dev)
        self.xq = torch.zeros(M, H // 2, dtype=torch.uint8, device=dev)
        self.xsf = torch.zeros(M, H // 16, dtype=torch.uint8, device=dev)
        self.act = torch.zeros(M, I, dtype=torch.bfloat16, device=dev)
        self.sh = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        self.gd = torch.zeros(8, dtype=torch.float32, device=dev)
        self.rdbg = torch.zeros(240, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "M": self.M, "nb": self.k.nb, "nstages": L.nstages, "stage_bytes": L.stage,
                "smem": L.smem, "shc": self.k.shc, "fin_fma": self.k.fin_fma}

    def err(self):
        return int(self.ctrl[:, C_ERR].max().item())

    def __call__(self, w1, s1, w2, s2, x, lsrc, wr, wgu, wd, wg, out=None, slot=0):
        """x [M, 2560] bf16; lsrc: the logits top-k reads ([M, 512] bf16: self.lbuf for the island's own router, or
        captured logits); wr / wgu / wd / wg: router, shared gate_up ([gate; up]), shared down, gate vector (bf16)."""
        assert x.shape[0] == self.M and x.is_contiguous() and lsrc.is_contiguous()
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (d3.tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), d3.ROWS, d3.KC // 128),
                               d3.tensor_map(w2.view(torch.uint8).reshape(-1, I // 2), d3.ROWS, I // 128))
        t13, t2 = self.tmaps[key]
        if out is None:
            out = torch.empty(self.M, H, dtype=torch.bfloat16, device=x.device)
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        args = [P(t13), P(s1), P(t2), P(s2), P(self.a1), P(self.a2), P(self.norm), P(self.gsc), P(x), P(wr), P(wgu),
                P(wd), P(wg), P(lsrc), P(self.lbuf), P(self.xq), P(self.xsf), P(self.act), P(self.sh), P(self.gd),
                P(self.hq), P(self.hs), P(self.g2), P(out), P(self.wfl[slot]), P(self.ctrl[slot]), P(self.smid_die),
                P(self.rdbg)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return out
