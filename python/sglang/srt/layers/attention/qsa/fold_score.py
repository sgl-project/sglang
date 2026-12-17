"""QSA4 FS: the TEP4 target-verify index prologue fold and the rows4 scorer in one launch (CuTe DSL + PTX).

Replaces ``qsa_index_prologue_fold`` (q_prep + k_compress) followed by ``_verify_score_rows4_kernel``
for one or more 4-row verify groups. Grid (requests, C = 128) of 256 threads, PDL-launched after the
index projection; it releases its dependents (the cluster top-k) at entry, as the scorer does. Each CTA
scores two 128-key tiles per pass (warps 0..3: tile 2c, warps 4..7: tile 2c + 1), so ~91 CTAs cover a
23k-key row: the grid fits on the SMs the qkv GEMM (227 KB smem per CTA, 112 CTAs) leaves free (fs2:
the one-tile, 182-CTA form lost 3 of its 3.9 us chain saving to that).

* every thread reads its key row (page lookup + 128 B e4m3) before ``griddepcontrol.wait`` and puts it
  in tensor memory (A operand, D zeroed); per tile D 16 + A 32 columns, tiles 64 columns apart.
* after the wait, warps 4..7 run q_prep for token 4g + w - 4 (gemma norm, neox MRoPE, e4m3) straight
  into the 16 x 128 B operand of the MMA (SW128, K-major): the index Q never goes to global memory.
  Warps 0..3 compress group 4g + w when its write slot is live and this CTA needs the row (CTA 0, a
  patched key, or a later pass); a key whose physical slot is that write slot takes the compressed row
  from shared memory (the scorer re-read keys from len[0] - 2 after the fold).
* the score is the scorer's instruction sequence per tile: two kind::f8f6f4 MMAs (A in TMEM, B SW128,
  idesc 0x28040010) into a zeroed D, relu, ((h0 + h1) + (h2 + h3)), div.full by scale, masked store.
* CTA (g, 0) also does the fold's other stores: the raw-K ring rows and RoPE coordinates of its
  four tokens, and the compressed rows of the live groups. Groups whose write slot is 0 (graph rows
  that close no group) are not compressed (the fold writes slot 0, the padding slot).

Numerics follow the fold (nvcc, no fast-math, FMA contraction) and the Triton scorer op by op:
fma sum of squares in flashinfer's 8-element layout, xor-butterfly reduce, rsqrt.approx, bf16 roundings
of the eager chain, cvt.rn.satfinite e4m3; logits bit-identical by construction (checked in mb_fs.py).
"""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

THREADS = 256
C_DEFAULT = 128  # CTAs per 4-row group
TPC_DEFAULT = 4  # 128-key tiles per CTA pass (fs4: 46 CTAs at 23k keys fit beside the qkv GEMM)
BN = 128
TW = 64  # TMEM columns per tile: D 16 + A 32, padded
D = 128
RD = 64  # rotary dims (neox, half 32)
RATIO = 4
IDESC = 0x28040010
DESC_HI = 0x40004040  # SBO 1024, version 1, SWIZZLE_128B
SMEM_BYTES = 1024 + 2048 + 512 + 64

_TY = {"i32": (T.i32, cutlass.Int32), "f32": (T.f32, cutlass.Float32), "i64": (T.i64, cutlass.Int64)}


@dsl_user_op
def _x(text, cons, args, rets=(), side=False, *, loc=None, ip=None):
    irs = [a.ir_value(loc=loc, ip=ip) for a in args]
    if not rets:
        llvm.inline_asm(None, irs, text, cons, has_side_effects=True, is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
        return None
    tys = [_TY[r][0]() for r in rets]
    rty = tys[0] if len(tys) == 1 else llvm.StructType.get_literal(tys)
    res = llvm.inline_asm(rty, irs, text, cons, has_side_effects=side, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    if len(tys) == 1:
        return _TY[rets[0]][1](res)
    return [_TY[r][1](llvm.extractvalue(t, res, [i], loc=loc, ip=ip)) for i, (r, t) in enumerate(zip(rets, tys))]


def I32(v):
    return cutlass.Int32(v)


def I64(v):
    return cutlass.Int64(v)


def F32(v):
    return cutlass.Float32(v)


def sel(c, a, b):
    """Typed select (a and b of one DSL type)."""
    return type(a)(cutlass.select_(c, a, b))


def b2i(p):
    return I32(cutlass.select_(p, I32(1), I32(0)))


# ---------------------------------------------------------------- global / shared memory (coherent)
def ld32(a, p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.b32 $0, 0; @q ld.global.b32 $0, [$1]; }",
              "=r,l,r", [I64(a), b2i(p)], ("i32",), True)


def ld64(a, p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.b64 $0, 0; @q ld.global.b64 $0, [$1]; }",
              "=l,l,r", [I64(a), b2i(p)], ("i64",), True)


def ldf(a, p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.b32 $0, 0f00000000; @q ld.global.f32 $0, [$1]; }",
              "=f,l,r", [I64(a), b2i(p)], ("f32",), True)


def ldv2(a, p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0; "
              "@q ld.global.v2.b32 {$0, $1}, [$2]; }", "=r,=r,l,r", [I64(a), b2i(p)], ("i32",) * 2, True)


def ldv4(a, p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
              "@q ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }", "=r,=r,=r,=r,l,r", [I64(a), b2i(p)],
              ("i32",) * 4, True)


def st32(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.global.b32 [$0], $1; }", "l,r,r", [I64(a), I32(v), b2i(p)])


def st64(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.global.b64 [$0], $1; }", "l,l,r", [I64(a), I64(v), b2i(p)])


def stv2(a, v0, v1, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $3, 0; @q st.global.v2.b32 [$0], {$1, $2}; }", "l,r,r,r",
       [I64(a), I32(v0), I32(v1), b2i(p)])


def stf(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.global.f32 [$0], $1; }", "l,f,r", [I64(a), F32(v), b2i(p)])


def sts32(sa, v):
    _x("st.shared.b32 [$0], $1;", "r,r", [I32(sa), I32(v)])


def lds32(sa):
    return _x("ld.shared.b32 $0, [$1];", "=r,r", [I32(sa)], ("i32",), True)


def ldsv4(sa):
    return _x("ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", [I32(sa)], ("i32",) * 4, True)


# ---------------------------------------------------------------- fp32 math, one instruction each
def fma(a, b, c):
    return _x("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [F32(a), F32(b), F32(c)], ("f32",))


def mul(a, b):
    return _x("mul.rn.f32 $0, $1, $2;", "=f,f,f", [F32(a), F32(b)], ("f32",))


def add(a, b):
    return _x("add.rn.f32 $0, $1, $2;", "=f,f,f", [F32(a), F32(b)], ("f32",))


def sub(a, b):
    return _x("sub.rn.f32 $0, $1, $2;", "=f,f,f", [F32(a), F32(b)], ("f32",))


def rsq(a):
    return _x("rsqrt.approx.f32 $0, $1;", "=f,f", [F32(a)], ("f32",))


def rbf(a):
    """Round to bf16 and back (one eager bf16 op)."""
    return _x("{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", "=f,f", [F32(a)], ("f32",))


def pk(f0, f1):
    """bf16x2 word: f0 low half, f1 high half."""
    return _x("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [F32(f0), F32(f1)], ("i32",))


def blo(w):
    return _x("{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }", "=f,r", [I32(w)], ("f32",))


def bhi(w):
    return _x("{ .reg .b32 t; and.b32 t, $1, -65536; mov.b32 $0, t; }", "=f,r", [I32(w)], ("f32",))


def e4x4(o0, o1, o2, o3):
    return _x("{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; "
              "mov.b32 $0, {l, h}; }", "=r,f,f,f,f", [F32(o0), F32(o1), F32(o2), F32(o3)], ("i32",))


def relu(a):
    return _x("max.f32 $0, $1, 0f00000000;", "=f,f", [F32(a)], ("f32",))


def divf(a, b):
    return _x("div.full.f32 $0, $1, $2;", "=f,f,f", [F32(a), F32(b)], ("f32",))


# ---------------------------------------------------------------- warp / CTA
def shf(v, m):
    return _x(f"shfl.sync.bfly.b32 $0, $1, {m}, 31, -1;", "=f,f", [F32(v)], ("f32",), True)


def shi(v, m):
    return _x(f"shfl.sync.bfly.b32 $0, $1, {m}, 31, -1;", "=r,r", [I32(v)], ("i32",), True)


def shidx(v, src):
    return _x("shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r", [I32(v), I32(src)], ("i32",), True)


def ballot(p):
    return _x("{ .reg .pred q; setp.ne.b32 q, $1, 0; vote.sync.ballot.b32 $0, q, -1; }", "=r,r", [b2i(p)],
              ("i32",), True)


def vany(p):
    return _x("{ .reg .pred q, r; setp.ne.b32 q, $1, 0; vote.sync.any.pred r, q, -1; selp.b32 $0, 1, 0, r; }",
              "=r,r", [b2i(p)], ("i32",), True)


def clz(v):
    return _x("clz.b32 $0, $1;", "=r,r", [I32(v)], ("i32",))


def bar_or(p):
    return _x("{ .reg .pred q, r; setp.ne.b32 q, $1, 0; bar.red.or.pred r, 0, q; selp.b32 $0, 1, 0, r; }",
              "=r,r", [b2i(p)], ("i32",), True)


def bar():
    _x("bar.sync 0;", "", [])


# ---------------------------------------------------------------- tcgen05
def t_alloc(slot, cols):
    _x(f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {cols};", "r", [I32(slot)])


def t_relinquish():
    _x("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "", [])


def t_dealloc(taddr, cols):
    _x(f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {cols};", "r", [I32(taddr)])


def gtime():
    return _x("mov.u64 $0, %globaltimer;", "=l", [], ("i64",), True)


def smid():
    return _x("mov.u32 $0, %smid;", "=r", [], ("i32",), True)


def t_st16z(taddr):
    z = ", ".join(["z"] * 16)
    _x("{ .reg .b32 z; mov.b32 z, 0; tcgen05.st.sync.aligned.32x32b.x16.b32 [$0], {" + z + "}; }", "r",
       [I32(taddr)])


def t_st32(taddr, regs):
    ops = ", ".join(f"${i + 1}" for i in range(32))
    _x("tcgen05.st.sync.aligned.32x32b.x32.b32 [$0], {" + ops + "};", "r" + ",r" * 32,
       [I32(taddr)] + [I32(r) for r in regs])


def t_wait_st():
    _x("tcgen05.wait::st.sync.aligned;", "", [])


def t_ld16(taddr):
    outs = ", ".join(f"${i}" for i in range(16))
    return _x("tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + outs + "}, [$16]; tcgen05.wait::ld.sync.aligned;",
              "=f," * 16 + "r", [I32(taddr)], ("f32",) * 16, True)


def t_ld32(taddr):
    outs = ", ".join(f"${i}" for i in range(32))
    return _x("tcgen05.ld.sync.aligned.32x32b.x32.b32 {" + outs + "}, [$32]; tcgen05.wait::ld.sync.aligned;",
              "=r," * 32 + "r", [I32(taddr)], ("i32",) * 32, True)


def t_fence_before():
    _x("tcgen05.fence::before_thread_sync;", "", [])


def t_fence_after():
    _x("tcgen05.fence::after_thread_sync;", "", [])


def t_mma(dt, at, bdesc):
    _x("{ .reg .pred p; mov.pred p, -1; tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], $2, $3, p; }",
       "r,r,l,r", [I32(dt), I32(at), I64(bdesc), I32(IDESC)])


def t_commit(mbar):
    _x("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];", "r", [I32(mbar)])


def mbar_init(mbar):
    _x("mbarrier.init.shared::cta.b64 [$0], 1; fence.mbarrier_init.release.cluster;", "r", [I32(mbar)])


def mbar_wait(mbar, phase):
    # Bounded: traps instead of spinning forever (lane rule: no unbounded GPU spins).
    _x("{ .reg .pred P; .reg .b32 n; mov.b32 n, 0; LAB_W: mbarrier.try_wait.parity.shared::cta.b64 P, [$0], $1; "
       "@P bra LAB_D; add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_W; trap; LAB_D: }", "r,r",
       [I32(mbar), I32(phase)])


def fence_proxy_async():
    _x("fence.proxy.async.shared::cta;", "", [])


# ---------------------------------------------------------------- the fold's per-row math (one warp, 4 dims a lane)
def rope_cs(cs, amap, pos3, lane, pred):
    """bf16-rounded cos / sin of this lane's four dims (lanes 0..15; d < RD): pair p = d mod 32, axis
    axis_map[p], row cos_sin_cache[pos[axis]]."""
    on = pred & (lane < 16)
    p0 = (lane % 8) * 4
    ax = ldv4(amap + I64(p0) * 4, on)
    cc, ss = [], []
    for i in range(4):
        pos = sel(ax[i] == 0, pos3[0], sel(ax[i] == 1, pos3[1], pos3[2]))
        row = cs + pos * (RD * 4)
        cc.append(rbf(ldf(row + I64(p0 + i) * 4, on)))
        ss.append(rbf(ldf(row + I64(RD // 2 + p0 + i) * 4, on)))
    return cc, ss


def bsum8(words, lane):
    """flashinfer RMSNorm partial: thread t < 16 sums squares of elements [8t, 8t + 8) in order (fma)."""
    s = F32(0.0)
    for w in words:
        s = fma(blo(w), blo(w), s)
        s = fma(bhi(w), bhi(w), s)
    s = sel(lane < 16, s, F32(0.0))
    for m in (16, 8, 4, 2, 1):
        s = add(s, shf(s, m))
    return s


def norm_apply(xf, s, eps, wf):
    """bf16(x * rsqrt(ss / 128 + eps) * (1 + w)) as floats (exact bf16 values)."""
    nf = rsq(add(mul(s, 0.0078125), eps))
    return [rbf(mul(mul(xf[i], nf), add(F32(1.0), wf[i]))) for i in range(4)]


def rope_e4(yf, cc, ss, lane):
    """neox MRoPE on the normed bf16 row (partner dims d +- 32 live in lane ^ 8), then e4m3 x4."""
    w0, w1 = pk(yf[0], yf[1]), pk(yf[2], yf[3])
    p0, p1 = shi(w0, 8), shi(w1, 8)
    pf = [blo(p0), bhi(p0), blo(p1), bhi(p1)]
    o = []
    for i in range(4):
        a = rbf(mul(yf[i], cc[i]))
        b = rbf(mul(pf[i], ss[i]))
        v = sel(lane < 8, sub(a, b), sel(lane < 16, add(a, b), yf[i]))
        o.append(rbf(v))
    return e4x4(o[0], o[1], o[2], o[3])


def bf4(w2):
    return [blo(w2[0]), bhi(w2[0]), blo(w2[1]), bhi(w2[1])]


@cute.kernel
def _fs_kernel(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], TPC: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    g, cta, _ = cute.arch.block_idx()
    BNC = BN * TPC
    RPT = TPC // 2  # key rows per thread
    tsa = tsp + (I64(g) * C + I64(cta)) * 64
    if cutlass.const_expr(TS):
        if tidx == 0:
            st64(tsa, gtime(), tidx >= 0)
            st64(tsa + 48, I64(smid()), tidx >= 0)
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    # KAUD1 (MOEC7 finding): warp-uniform hints, so ptxas issues the TMEM ld/st/alloc and MMAs without a waterfall
    warp = cute.arch.make_warp_uniform(tidx // 32)
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    sB = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=1024)
    sC = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((512,)), byte_alignment=128)
    sW = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=16)
    bB = I32(sB.iterator.toint())
    bC = I32(sC.iterator.toint())
    bW = I32(sW.iterator.toint())  # [0]: TMEM base, [8]: mbarrier
    bM = bW + 8

    base = g * 4
    L = [ld32(lenp + I64(base + r) * 4, tidx >= 0) for r in range(4)]
    glen = L[3]
    fresh = L[0] - 2
    score_on = (glen > min_scored) & (cta * BNC < glen)
    side = cta == 0
    if score_on | side:
        is_c = warp < 4  # compress warps after the wait
        is_q = warp >= 4  # q_prep warps after the wait
        # ------------------------------------------------ before the wait
        if score_on:
            if warp == 0:
                t_alloc(bW, TW * TPC)
        wl = [ld32(wlocs + I64(base + j) * 4, (base + j) < n_grp) for j in range(4)]
        # key columns of this thread: row k is column cta * BNC + k * 256 + tidx (tile 2k + warp // 4)
        cols, pjs, keyrows = [], [], []
        for kr in cutlass.range_constexpr(RPT):
            col = cta * BNC + kr * 256 + tidx
            kvalid = score_on & (col < glen)
            pg = cutlass.min(col // 16, max_pages - 1)
            pidx = I64(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg)) * 4, kvalid))
            kaddr = kc + pidx * 2048 + I64(col % 16) * 128
            keys = []
            for q in cutlass.range_constexpr(8):
                keys += ldv4(kaddr + q * 16, kvalid)
            phys = pidx * 16 + I64(col % 16)
            pj = I32(-1)
            for j in cutlass.range_constexpr(4):
                hit = kvalid & (col >= fresh) & (wl[j] != 0) & (phys == I64(wl[j])) & (pj < 0)
                pj = sel(hit, I32(j), pj)
            cols.append(col)
            pjs.append(pj)
            keyrows.append(keys)
        anyp = pjs[0] >= 0
        for kr in cutlass.range_constexpr(1, RPT):
            anyp = anyp | (pjs[kr] >= 0)
        # k_compress inputs of group base + warp (compress warps)
        wlm = sel(warp == 0, wl[0], sel(warp == 1, wl[1], sel(warp == 2, wl[2], wl[3])))
        live_c = is_c & (wlm != 0)
        gi = base + warp
        slot = sel(lane < n_tok, ld64(cloc + I64(lane) * 8, live_c & (lane < n_tok)), I64(-1))
        locs, match, rk = [], [], []
        for r in cutlass.range_constexpr(RATIO):
            lr = ld32(glocs + I64(gi * RATIO + r) * 4, live_c)
            hm = ballot(slot == I64(lr))
            mr = sel(hm != 0, 31 - clz(hm), I32(-1))
            locs.append(lr)
            match.append(mr)
            rk.append(ldv2(ring + (I64(lr) * D + I64(lane * 4)) * 2, live_c & (mr < 0)))
        pos0 = []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            pa = ld64(posp + (I64(ax) * I64(pos_sr) + I64(match[0])) * 8, live_c & (match[0] >= 0))
            pb = ld64(ropeb + (I64(locs[0]) * 3 + a) * 8, live_c & (match[0] < 0))
            pos0.append(sel(match[0] >= 0, pa, pb))
        kcc, kss = rope_cs(cs, amap, pos0, lane, live_c)
        kw = bf4(ldv2(kwp + I64(lane * 4) * 2, live_c))
        # q_prep inputs of token base + warp - 4 (q warps)
        tq = base + sel(is_q, warp - 4, I32(0))
        posq = []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            posq.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(tq)) * 8, is_q))
        qcc, qss = rope_cs(cs, amap, posq, lane, is_q & score_on)
        qw = bf4(ldv2(qwp + I64(lane * 4) * 2, is_q & score_on))
        clq = ld64(cloc + I64(tq) * 8, is_q & side)
        if score_on:
            if tidx == 0:
                mbar_init(bM)
        cta_patch = bar_or(anyp)
        taddr = cute.arch.make_warp_uniform(lds32(bW))
        toff = (warp // 4) * TW + (warp % 4) * (32 << 16)  # tile 0 / 1 columns and TMEM lanes; row k at + 2k TW
        npair = (glen + BNC - 1) // BNC
        # the compressed rows are needed where a key is patched (later passes: not known here) and by CTA 0
        need_c = (cta_patch != 0) | side | ((cta + C) < npair)
        if score_on:
            if warp == 0:
                t_relinquish()
            for kr in cutlass.range_constexpr(RPT):
                t_st16z(taddr + toff + 2 * kr * TW)
                t_st32(taddr + toff + 2 * kr * TW + 16, keyrows[kr])
            t_wait_st()
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 8, gtime(), tidx >= 0)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 16, gtime(), tidx >= 0)
        # ------------------------------------------------ after the wait
        if warp >= 4:
            qrow = qk + I64(tq) * I64(qk_sr) * 2
            if score_on:
                n0 = (warp - 4) * 4
                for h in cutlass.range_constexpr(4):
                    xw = ldv2(qrow + I64(h * D + lane * 4) * 2, tidx >= 0)
                    xs = ldv4(qrow + I64(h * D + lane * 8) * 2, lane < 16)
                    sq = bsum8(xs, lane)
                    yq = norm_apply(bf4(xw), sq, qeps, qw)
                    wq = rope_e4(yq, qcc, qss, lane)
                    n = n0 + h
                    off = (n // 8) * 1024 + (n % 8) * 128 + (((lane // 4) ^ (n % 8)) * 16) + (lane % 4) * 4
                    sts32(bB + off, wq)
                    if cutlass.const_expr(DBG):
                        st32(dbgq + (I64(tq) * 4 + h) * D + I64(lane * 4), wq, side)
                fence_proxy_async()
            if side:
                kr = ldv2(qrow + I64(4 * D + lane * 4) * 2, tidx >= 0)
                stv2(ring + (clq * D + I64(lane * 4)) * 2, kr[0], kr[1], tidx >= 0)
                for aq in cutlass.range_constexpr(3):
                    st64(ropeb + (clq * 3 + aq) * 8, posq[aq], lane == aq)
        if warp < 4:
            if live_c & need_c:
                rv = []
                for rr in cutlass.range_constexpr(RATIO):
                    mk = match[rr]
                    ins = ldv2(qk + (I64(cutlass.max(mk, I32(0))) * I64(qk_sr) + I64(4 * D + lane * 4)) * 2, mk >= 0)
                    rv.append([sel(mk >= 0, ins[0], rk[rr][0]), sel(mk >= 0, ins[1], rk[rr][1])])
                acc = bf4(rv[0])
                for rr in cutlass.range_constexpr(1, RATIO):
                    fk = bf4(rv[rr])
                    acc = [add(acc[i], fk[i]) for i in range(4)]
                mf = [rbf(mul(acc[i], 0.25)) for i in range(4)]
                mw0, mw1 = pk(mf[0], mf[1]), pk(mf[2], mf[3])
                src = (lane * 2) % 32
                e = [shidx(mw0, src), shidx(mw1, src), shidx(mw0, src + 1), shidx(mw1, src + 1)]
                sk = bsum8(e, lane)
                yk = norm_apply(mf, sk, keps, kw)
                wk = rope_e4(yk, kcc, kss, lane)
                sts32(bC + warp * 128 + lane * 4, wk)
                st32(ckb + I64(wlm) * D + I64(lane * 4), wk, side)
                if cutlass.const_expr(DBG):
                    st32(dbgk + I64(gi) * D + I64(lane * 4), wk, side)
        # ------------------------------------------------ score tiles 2 cta, 2 cta + 1
        if score_on:
            t_fence_before()
            bar()
            if cta_patch != 0:
                for kr in cutlass.range_constexpr(RPT):
                    if vany(pjs[kr] >= 0) != 0:
                        _patch_row(taddr + toff + 2 * kr * TW + 16, pjs[kr], bC)
                t_fence_before()
                bar()
            t_fence_after()
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 24, gtime(), tidx >= 0)
            bdesc = (I64((bB >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            if tidx == 0:
                for t in cutlass.range_constexpr(TPC):
                    t_mma(taddr + t * TW, taddr + t * TW + 16, bdesc)
                    t_mma(taddr + t * TW, taddr + t * TW + 32, bdesc + 4)
                t_commit(bM)
            mbar_wait(bM, I32(0))
            for kr in cutlass.range_constexpr(RPT):
                _epilogue(taddr + toff + 2 * kr * TW, cols[kr], L, base, outp, o_sr, scale)
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 32, gtime(), tidx >= 0)
            # passes cta + C, cta + 2C, ... (rows longer than C * 256 keys)
            for tp in cutlass.range(cta + C, npair, C, unroll=1):
                for kr2 in cutlass.range_constexpr(RPT):
                    c2 = tp * BNC + kr2 * 256 + tidx
                    v2 = c2 < glen
                    pg2 = cutlass.min(c2 // 16, max_pages - 1)
                    px2 = I64(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg2)) * 4, v2))
                    ka2 = kc + px2 * 2048 + I64(c2 % 16) * 128
                    ph2 = px2 * 16 + I64(c2 % 16)
                    pj2 = I32(-1)
                    for jj in cutlass.range_constexpr(4):
                        hit2 = v2 & (c2 >= fresh) & (wl[jj] != 0) & (ph2 == I64(wl[jj])) & (pj2 < 0)
                        pj2 = sel(hit2, I32(jj), pj2)
                    pc2 = bC + cutlass.max(pj2, I32(0)) * 128
                    k2 = []
                    for q2 in cutlass.range_constexpr(8):
                        vk = ldv4(ka2 + q2 * 16, v2)
                        pv = ldsv4(pc2 + q2 * 16)
                        for i2 in cutlass.range_constexpr(4):
                            k2.append(sel(pj2 >= 0, pv[i2], vk[i2]))
                    t_st16z(taddr + toff + 2 * kr2 * TW)
                    t_st32(taddr + toff + 2 * kr2 * TW + 16, k2)
                t_wait_st()
                t_fence_before()
                bar()
                t_fence_after()
                if tidx == 0:
                    for t2 in cutlass.range_constexpr(TPC):
                        t_mma(taddr + t2 * TW, taddr + t2 * TW + 16, bdesc)
                        t_mma(taddr + t2 * TW, taddr + t2 * TW + 32, bdesc + 4)
                    t_commit(bM)
                mbar_wait(bM, ((tp - cta) // C) & 1)
                for kr3 in cutlass.range_constexpr(RPT):
                    _epilogue(taddr + toff + 2 * kr3 * TW, tp * BNC + kr3 * 256 + tidx, L, base, outp, o_sr, scale)
            t_fence_before()
            bar()
            if warp == 0:
                t_dealloc(taddr, TW * TPC)


def _patch_row(ta, pj, bC):
    """Lanes whose key slot is a live write slot take the compressed row from shared memory."""
    old = t_ld32(ta)
    pc = bC + cutlass.max(pj, I32(0)) * 128
    nk = []
    for q in range(8):
        vp = ldsv4(pc + q * 16)
        for i in range(4):
            nk.append(sel(pj >= 0, vp[i], old[4 * q + i]))
    t_st32(ta, nk)
    t_wait_st()


def _epilogue(tl, col, L, base, outp, o_sr, scale):
    R = [relu(v) for v in t_ld16(tl)]
    for r in range(4):
        v = add(add(R[4 * r], R[4 * r + 1]), add(R[4 * r + 2], R[4 * r + 3]))
        stf(outp + (I64(base + r) * I64(o_sr) + I64(col)) * 4, divf(v, scale), col < L[r])



@cute.jit
def _fs_launch(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    stream: cuda.CUstream,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], TPC: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
):
    _fs_kernel(qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, lenp, outp, dbgq, dbgk,
               tsp, scale, qeps, keps, qk_sr, pos_sr, pt_sr, o_sr, max_pages, min_scored, n_tok, n_grp,
               C, PDL, NAX, DBG, TPC, TS).launch(grid=(n_tok // 4, C, 1), block=(THREADS, 1, 1), smem=SMEM_BYTES,
                                       stream=stream, use_pdl=PDL)


@functools.lru_cache(maxsize=None)
def _compiled(device_index: int, C: int, pdl: bool, nax: int, dbg: bool, tpc: int, ts: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    p = I64(1 << 20)
    i = I32(1)
    f = cutlass.Float32(1.0)
    return cute.compile(_fs_launch, *([p] * 19), f, f, f, *([i] * 8), make_fake_stream(), C, pdl, nax, dbg, tpc, ts,
                        options="--enable-tvm-ffi")


def warm(device_index: int, ctas: int = C_DEFAULT, tpc: int = TPC_DEFAULT):
    """Compile the served variants (1-axis and 3-axis RoPE positions) ahead of graph capture."""
    for nax in (1, 3):
        _compiled(device_index, int(ctas), True, nax, False, int(tpc), False)


def _checks(qk, positions, cos_sin_cache, axis_map, cache_loc, key_state_buffer, rope_position_buffer,
            group_locs, write_locs, compressed_k_buffer, k_cache, page_table, context_lens, logits,
            rotary_dim, num_q_heads, compress_ratio, is_neox_style, min_scored_len):
    n = qk.shape[0]
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    return (
        ("qk", qk.dtype == torch.bfloat16 and qk.dim() == 2 and qk.shape[1] >= (num_q_heads + 1) * D
         and qk.stride(1) == 1),
        ("model", num_q_heads == 4 and compress_ratio == RATIO and rotary_dim == RD and bool(is_neox_style)),
        ("rows", 0 < n <= 32 and n % 4 == 0),
        ("positions", positions.dtype == torch.int64 and positions.dim() == 2 and positions.shape[0] in (1, 3)
         and positions.stride(1) == 1),
        ("cos_sin", cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
         and cos_sin_cache.shape[1] == RD),
        ("axis_map", axis_map.dtype == torch.int32 and axis_map.numel() == RD // 2 and axis_map.is_contiguous()
         and axis_map.data_ptr() % 16 == 0),
        ("cache_loc", cache_loc.dtype == torch.int64 and cache_loc.numel() >= n and cache_loc.is_contiguous()),
        ("ring", key_state_buffer.dtype == torch.bfloat16 and key_state_buffer.is_contiguous()
         and key_state_buffer.shape[-1] == D),
        ("rope_buf", rope_position_buffer.dtype == torch.int64 and rope_position_buffer.is_contiguous()),
        ("group_locs", group_locs.dtype == torch.int32 and group_locs.is_contiguous()
         and tuple(group_locs.shape) == (n, RATIO)),
        ("write_locs", write_locs.dtype == torch.int32 and write_locs.is_contiguous()
         and tuple(write_locs.shape) == (n,)),
        ("compressed", compressed_k_buffer.dtype == torch.float8_e4m3fn and compressed_k_buffer.is_contiguous()
         and compressed_k_buffer.shape[-1] == D),
        ("k_cache", k_cache.dtype == torch.float8_e4m3fn and k_cache.data_ptr() == compressed_k_buffer.data_ptr()
         and k_cache.stride(0) == 16 * D and k_cache.stride(1) == D and k_cache.shape[1] == 16),
        ("page_table", page_table.dtype == torch.int32 and page_table.stride(1) == 1 and page_table.shape[0] >= n),
        ("context_lens", context_lens.dtype == torch.int32 and context_lens.is_contiguous()
         and context_lens.numel() >= n),
        ("logits", logits is None or (logits.dtype == torch.float32 and logits.stride(1) == 1
                                      and logits.shape[0] >= n)),
        ("min_scored_len", int(min_scored_len) >= 0),
    )


def applies(*args) -> bool:
    """Layouts the kernel addresses directly (logits None: checked by the caller's allocation). Same arguments as
    _checks: qk, positions, cos_sin_cache, axis_map, cache_loc, key_state_buffer, rope_position_buffer, group_locs,
    write_locs, compressed_k_buffer, k_cache, page_table, context_lens, logits, rotary_dim, num_q_heads,
    compress_ratio, is_neox_style, min_scored_len."""
    return all(ok for _, ok in _checks(*args))


def reasons(*args):
    """Names of the failed applies() checks (for the caller's fallback log)."""
    return [name for name, ok in _checks(*args) if not ok]


def fold_score(qk, positions, cos_sin_cache, axis_map, q_weight, cache_loc, key_state_buffer,
               rope_position_buffer, q_eps, group_locs, k_weight, write_locs, compressed_k_buffer, k_eps,
               k_cache, page_table, context_lens, logits, scale, min_scored_len, pdl=True, ctas=C_DEFAULT,
               dbg_q=None, dbg_k=None, tpc=TPC_DEFAULT, ts=None):
    """ts: optional int64 [requests * ctas * 8] per-CTA %globaltimer marks (entry, keys in TMEM, after the
    wait, before the MMA, after the first epilogue; slot 6 = %smid)."""
    """The fold's ring / RoPE / compressed stores and the rows4 scorer's logits, one launch."""
    n = qk.shape[0]
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    dbg = dbg_q is not None
    fn = _compiled(qk.device.index, int(ctas), bool(pdl), int(positions.shape[0]), dbg, int(tpc), ts is not None)
    fn(qk.data_ptr(), cos_sin_cache.data_ptr(), axis_map.data_ptr(), positions.data_ptr(), cache_loc.data_ptr(),
       key_state_buffer.data_ptr(), rope_position_buffer.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
       group_locs.data_ptr(), write_locs.data_ptr(), compressed_k_buffer.data_ptr(), k_cache.data_ptr(),
       page_table.data_ptr(), context_lens.data_ptr(), logits.data_ptr(),
       dbg_q.data_ptr() if dbg else 0, dbg_k.data_ptr() if dbg else 0, ts.data_ptr() if ts is not None else 0,
       float(scale), float(q_eps), float(k_eps),
       qk.stride(0), positions.stride(0), page_table.stride(0), logits.stride(0), page_table.shape[1],
       int(min_scored_len), n, write_locs.shape[0],
       torch.cuda.current_stream(qk.device).cuda_stream)
    return logits
