"""QSA12 QKF: the q/k GemmaRMSNorm + NeoX RoPE + new-K/V store folded into pool_decode_e4m3's split-K.

Default off (`SGLANG_QSA12_QKF`, read per call). With it, the qk-norm launch (fused_qk_gemma_rmsnorm_rope_gate with
kv_write, one PDL boundary between GEMM b and the attention) is skipped at the TEP E4M3 sites (target verify, MTP
draft extend, MTP draft decode). Each split-K CTA, after its PDL wait, normalizes its row's query heads and the
k rows of every new token from the raw qkv output, with the qk-norm kernel's exact op order (the PTX of the served
Triton variant: per 64-element quarter fma(x0, x0, x1 * x1) and a lane butterfly 16..1, quarters summed
(W0 + W2) + (W1 + W3), fma(1/256, S, eps), rsqrt.approx.ftz, bf16((inv * x) * (w + 1)), RoPE
fma(cos, a, -(sin * b)) / fma(a, sin, cos * b), bf16 out, e4m3 satfinite), so q, the new K/V bytes and the output are
bitwise the stock ones. A token-table entry whose slot is a new token's write slot reads that token's K/V from the
CTA's own shared memory (no pool read of a slot written this step); CTA (row r, KV head h, split 0) stores token
r's K/V into the pool. The merge reads the output gate straight from q_gate, after its wait.
"""

from __future__ import annotations

import functools
import math
import os

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as pde
from sglang.srt.layers.attention.qsa.pool_decode_e4m3 import (
    CAP,
    HEAD_DIM,
    M,
    RAW_PITCH,
    SLOT,
    THREADS,
    WARPS,
    _asm,
    _cp16z,
    _dl,
    _ir,
    _MergeKernel,
    _ptr,
    _r128,
    _SplitKKernel,
    _unpack_i32,
)

#: Most rows (new tokens) a fold launch serves: every CTA computes all of them.
MAX_ROWS = 8
#: Rotary dims (NeoX, pairs j and j + 32).
ROT = 64
#: Entry code of a table slot patched from new token r: PATCH - r (<= -16; -1 masked, -2 zeros).
PATCH = -16


def enabled() -> bool:
    return os.environ.get("SGLANG_QSA12_QKF", "0") == "1"


# inline PTX: the qk-norm kernel's instructions


@dsl_user_op
def _ldg_b32(gaddr, *, loc=None, ip=None):
    res = _asm(T.i32(), [_ir(gaddr, cutlass.Int64, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip, side=True)
    return cutlass.Int32(res)


@dsl_user_op
def _ldg_f32(gaddr, *, loc=None, ip=None):
    res = _asm(T.f32(), [_ir(gaddr, cutlass.Int64, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, side=True)
    return cutlass.Float32(res)


@dsl_user_op
def _ldg_b64(gaddr, *, loc=None, ip=None):
    res = _asm(T.i64(), [_ir(gaddr, cutlass.Int64, loc, ip)], "ld.global.b64 $0, [$1];", "=l,l", loc, ip, side=True)
    return cutlass.Int64(res)


@dsl_user_op
def _bf16x2_f32(word, *, loc=None, ip=None):
    """bf16 pair (low half first) -> two f32 (exact)."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_ir(word, cutlass.Int32, loc, ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.f32.bf16 $0, lo; cvt.f32.bf16 $1, hi; }",
        "=f,=f,r",
        loc,
        ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _sq2(x0, x1, *, loc=None, ip=None):
    """A thread's share of the sum of squares: fma(x0, x0, x1 * x1) (mul.f32 + fma.rn.f32.bf16 in the stock PTX)."""
    res = _asm(
        T.f32(),
        [_ir(x0, cutlass.Float32, loc, ip), _ir(x1, cutlass.Float32, loc, ip)],
        "{ .reg .f32 t; mul.rn.f32 t, $2, $2; fma.rn.f32 $0, $1, $1, t; }",
        "=f,f,f",
        loc,
        ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _bfly_add(v, off: int, *, loc=None, ip=None):
    res = _asm(
        T.f32(),
        [_ir(v, cutlass.Float32, loc, ip)],
        "{ .reg .f32 o; shfl.sync.bfly.b32 o, $1, %d, 31, -1; add.rn.f32 $0, $1, o; }" % off,
        "=f,f",
        loc,
        ip,
        side=True,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _shfl_bfly(v, off: int, *, loc=None, ip=None):
    res = _asm(
        T.f32(),
        [_ir(v, cutlass.Float32, loc, ip)],
        "shfl.sync.bfly.b32 $0, $1, %d, 31, -1;" % off,
        "=f,f",
        loc,
        ip,
        side=True,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    res = _asm(T.f32(), [_ir(a, cutlass.Float32, loc, ip), _ir(b, cutlass.Float32, loc, ip)],
               "add.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    return cutlass.Float32(res)


@dsl_user_op
def _inv_rms(s, eps, *, loc=None, ip=None):
    """rsqrt.approx.ftz(fma(div.approx(1, 256), S, eps)), as the stock PTX."""
    res = _asm(
        T.f32(),
        [_ir(s, cutlass.Float32, loc, ip), _ir(eps, cutlass.Float32, loc, ip)],
        "{ .reg .f32 one, d, r, v; mov.b32 one, 0f3F800000; mov.b32 d, 0f43800000; div.approx.f32 r, one, d; "
        "fma.rn.f32 v, r, $1, $2; rsqrt.approx.ftz.f32 $0, v; }",
        "=f,f,f",
        loc,
        ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _norm(inv, x, w, *, loc=None, ip=None):
    """bf16((inv * x) * (w + 1)) as f32."""
    res = _asm(
        T.f32(),
        [_ir(inv, cutlass.Float32, loc, ip), _ir(x, cutlass.Float32, loc, ip), _ir(w, cutlass.Float32, loc, ip)],
        "{ .reg .f32 a, b, c; .reg .b16 h; mul.rn.f32 a, $1, $2; add.rn.f32 b, $3, 0f3F800000; "
        "mul.rn.f32 c, b, a; cvt.rn.bf16.f32 h, c; cvt.f32.bf16 $0, h; }",
        "=f,f,f,f",
        loc,
        ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _rope_first(cos, sin, a, b, *, loc=None, ip=None):
    """bf16(fma(cos, a, -(sin * b))) as f32: a = dim j, b = dim j + 32 (both already bf16-rounded)."""
    res = _asm(
        T.f32(),
        [_ir(x, cutlass.Float32, loc, ip) for x in (cos, sin, a, b)],
        "{ .reg .f32 p, o; .reg .b16 h; mul.rn.f32 p, $2, $4; neg.f32 p, p; fma.rn.f32 o, $1, $3, p; "
        "cvt.rn.bf16.f32 h, o; cvt.f32.bf16 $0, h; }",
        "=f,f,f,f,f",
        loc,
        ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _rope_second(cos, sin, a, b, *, loc=None, ip=None):
    """bf16(fma(a, sin, cos * b)) as f32: a = dim j, b = dim j + 32."""
    res = _asm(
        T.f32(),
        [_ir(x, cutlass.Float32, loc, ip) for x in (cos, sin, a, b)],
        "{ .reg .f32 p, o; .reg .b16 h; mul.rn.f32 p, $1, $4; fma.rn.f32 o, $3, $2, p; "
        "cvt.rn.bf16.f32 h, o; cvt.f32.bf16 $0, h; }",
        "=f,f,f,f,f",
        loc,
        ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _pack_bf16x2(f0, f1, *, loc=None, ip=None):
    """Two bf16-exact f32 -> one b32, f0 in the low half."""
    res = _asm(T.i32(), [_ir(f0, cutlass.Float32, loc, ip), _ir(f1, cutlass.Float32, loc, ip)],
               "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip)
    return cutlass.Int32(res)


@dsl_user_op
def _e4m3x2(f0, f1, *, loc=None, ip=None):
    """e4m3 satfinite of two f32 -> b32 with byte 0 = f0, byte 1 = f1 (the stock store's pair)."""
    res = _asm(
        T.i32(),
        [_ir(f0, cutlass.Float32, loc, ip), _ir(f1, cutlass.Float32, loc, ip)],
        "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $2, $1; cvt.u32.u16 $0, h; }",
        "=r,f,f",
        loc,
        ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _sts16(saddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, cutlass.Int32, loc, ip), _ir(v, cutlass.Int32, loc, ip)],
         "{ .reg .b16 h; cvt.u16.u32 h, $2; st.shared.b16 [$1], h; mov.u32 $0, 0; }", "=r,r,r", loc, ip, side=True)


@dsl_user_op
def _sts32(saddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, cutlass.Int32, loc, ip), _ir(v, cutlass.Int32, loc, ip)],
         "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }", "=r,r,r", loc, ip, side=True)


@dsl_user_op
def _stsf(saddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, cutlass.Int32, loc, ip), _ir(v, cutlass.Float32, loc, ip)],
         "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }", "=r,r,f", loc, ip, side=True)


@dsl_user_op
def _ldsf(saddr, *, loc=None, ip=None):
    res = _asm(T.f32(), [_ir(saddr, cutlass.Int32, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, side=True)
    return cutlass.Float32(res)


@dsl_user_op
def _lds128(saddr, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(saddr, cutlass.Int32, loc, ip)],
               "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc, ip, side=True)
    return _unpack_i32(res, 4, loc, ip)


@dsl_user_op
def _sts128(saddr, a, b, c, d, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, cutlass.Int32, loc, ip)] + [_ir(x, cutlass.Int32, loc, ip) for x in (a, b, c, d)],
         "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }", "=r,r,r,r,r,r", loc, ip, side=True)


@dsl_user_op
def _stg128(gaddr, a, b, c, d, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(gaddr, cutlass.Int64, loc, ip)] + [_ir(x, cutlass.Int32, loc, ip) for x in (a, b, c, d)],
         "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }", "=r,l,r,r,r,r", loc, ip, side=True)


def _addr(t, crd):
    return (t.iterator + cute.crd2idx(crd, t.layout)).toint()


class _SplitKFoldKernel(_SplitKKernel):
    """_SplitKKernel with the q/k norm-rope and the new-K/V store folded in (see the module notes)."""

    def __init__(self, *, rows, heads, eps, mrope, diag=0, **kw):
        assert 1 <= rows <= MAX_ROWS
        self.rows, self.heads, self.eps, self.mrope = rows, heads, float(eps), bool(mrope)
        self.diag = int(diag)  # timing bisection only (wrong output): 1 no norm math, 2 no cos/sin, 4 no x/v, 8 no patch
        self.nr = kw["group"] + rows  # norm rows: the CTA's query heads, then every new token's k row
        super().__init__(**kw)

    def smem_bytes(self) -> int:
        nr = self.nr
        return pde.smem_bytes(self.tps) + _r128(4 * nr * 4) + 2 * _r128(self.rows * HEAD_DIM) + 128

    @cute.jit
    def __call__(self, mQG, mKR, mVR, mWq, mWk, mCS, mPos, mAx, pK, pV, mMap, mIdx, mReq, mLen, mQpos, mLoc,
                 mLreq, mCap, mLqpos, pPart, mLse, stream: cuda_drv.CUstream):
        kv_heads = self.heads // self.group
        st = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
        self.kernel(mQG, mKR, mVR, mWq, mWk, mCS, mPos, mAx, pK, pV, mMap, mIdx, mReq, mLen, mQpos, mLoc, mLreq,
                    mCap, mLqpos, pPart, mLse, st).launch(
            grid=[self.rows * kv_heads * self.splits, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=2,
        )

    @cute.jit
    def _mark(self, ent, ok, slot, locs):
        """The entry code: a new token's write slot -> PATCH - r."""
        for r in cutlass.range_constexpr(self.rows):
            hit = ok & (cutlass.Int64(slot) == locs[r]) & (locs[r] != 0)
            ent = cutlass.Int32(cutlass.select_(hit, cutlass.Int32(PATCH - r), ent))
        return ent

    @cute.jit
    def _resolve_blocks_f(self, mMap, mIdx, mReq, mLen, mQpos, mLoc, sTok, tidx, row, t0, locs, hook):
        """_resolve_blocks with the new-token marks; hook() runs between the block-index loads and the map loads."""
        ib: cutlass.Constexpr = self.ib
        ratio: cutlass.Constexpr = self.ratio
        tps: cutlass.Constexpr = self.tps
        req = mReq[row]
        safe_req = cutlass.min(cutlass.max(req, 0), cute.size(mMap, mode=[0]) - 1)
        length = mLen[row]
        qpos = mQpos[row]
        active = mLoc[row] != 0
        n_blk = cutlass.min(length // ratio, ib) * ratio
        tail_start = (qpos + 1) // ratio * ratio
        tail_cnt = cutlass.max(cutlass.min(qpos + 1, length) - tail_start, 0)
        count = n_blk + tail_cnt
        nti: cutlass.Constexpr = -(-(tps * CAP) // THREADS)
        bv = cute.make_rmem_tensor(cute.make_layout((nti,), stride=(1,)), cutlass.Int32)
        for ti in cutlass.range_constexpr(nti):
            col = t0 * CAP + tidx + ti * THREADS
            if const_expr(self.tok_in):
                bv[ti] = cutlass.Int32(mIdx[row, ratio * cutlass.min(col // ratio, ib - 1)])
            else:
                bv[ti] = cutlass.Int32(mIdx[row, cutlass.min(col // ratio, ib - 1)])
        hook()
        for ti in cutlass.range_constexpr(nti):
            cl = tidx + ti * THREADS
            col = t0 * CAP + cl
            if const_expr(self.tok_in):
                tb = bv[ti]
                blk = cutlass.Int32(cutlass.select_(tb >= 0, tb // ratio, cutlass.Int32(-1)))
            else:
                blk = bv[ti]
            toff = col - n_blk
            tail = tail_start + toff
            pos = cutlass.Int32(cutlass.select_(
                (col < n_blk) & (blk >= 0),
                blk * ratio + col % ratio,
                cutlass.Int32(cutlass.select_(
                    (col >= n_blk) & (toff < ratio - 1) & (tail < qpos + 1), tail, cutlass.Int32(-1)
                )),
            ))
            ok = active & (pos >= 0) & (pos < length) & (pos < self.map_width) & (col < count)
            slot = mMap[safe_req, cutlass.min(cutlass.max(pos, 0), self.map_width - 1)]
            ok = ok & (slot >= 0) & (slot < self.num_slots)
            ent = cutlass.Int32(cutlass.select_(
                ok, slot, cutlass.Int32(cutlass.select_(col < count, cutlass.Int32(-2), cutlass.Int32(-1)))
            ))
            ent = self._mark(ent, ok, slot, locs)
            if cl < tps * CAP:
                sTok[cl] = ent

    @cute.jit
    def _resolve_lookup_f(self, mMap, mIdx, mReq, mLen, mLoc, mLreq, mCap, mLqpos, sTok, sStat, tidx, warp_i,
                          lane, row, t0, locs, hook):
        """_resolve_lookup with the new-token marks; hook() runs once the row's first-level loads are issued."""
        tps: cutlass.Constexpr = self.tps
        width: cutlass.Constexpr = self.width
        req = cutlass.Int32(mReq[row])
        safe_req = cutlass.min(cutlass.max(req, 0), cute.size(mMap, mode=[0]) - 1)
        length = mLen[row]
        active = mLoc[row] != 0
        lreq = cutlass.min(cutlass.max(cutlass.Int32(mLreq[row]), 0), cute.size(mIdx, mode=[0]) - 1)
        lq = cutlass.Int32(mLqpos[row])
        hook()
        base = cutlass.Int32(mCap[lreq])
        cnt = cutlass.Float32(0.0)
        for ci in cutlass.range_constexpr(-(-width // THREADS)):
            c = tidx + ci * THREADS
            p = self._lookup_pos(mIdx, lreq, base, lq, c)
            cnt = cnt + cutlass.Float32(cutlass.select_(
                (c < width) & (p >= 0) & (p < length), cutlass.Float32(1.0), cutlass.Float32(0.0)))
        cnt = cute.arch.warp_reduction_sum(cnt)
        if lane == 0:
            sStat[warp_i, 3] = cnt
        cute.arch.sync_threads()
        tot = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(WARPS):
            tot = tot + sStat[wi, 3]
        count = cutlass.Int32(tot)
        for ti in cutlass.range_constexpr(-(-(tps * CAP) // THREADS)):
            cl = tidx + ti * THREADS
            col = t0 * CAP + cl
            pos = self._lookup_pos(mIdx, lreq, base, lq, col)
            ok = active & (pos >= 0) & (pos < length) & (pos < self.map_width) & (col < count)
            slot = mMap[safe_req, cutlass.min(cutlass.max(pos, 0), self.map_width - 1)]
            ok = ok & (slot >= 0) & (slot < self.num_slots)
            ent = cutlass.Int32(cutlass.select_(
                ok, slot, cutlass.Int32(cutlass.select_(col < count, cutlass.Int32(-2), cutlass.Int32(-1)))
            ))
            ent = self._mark(ent, ok, slot, locs)
            if cl < tps * CAP:
                sTok[cl] = ent

    @cute.jit
    def _issue_f(self, j, warp_i, lane, kvh, sTok, raw, k_base, v_base, nk, nv, defer: cutlass.Constexpr = False):
        """_issue; a new token's entry stores its K/V chunk from shared memory (nk / nv) instead of the cp.async
        (with defer, not yet: _patch0 stores it once the norm has written nk)."""
        ks0, ks1 = self.k_strides
        vs0, vs1 = self.v_strides
        tpw: cutlass.Constexpr = CAP // WARPS
        ch = lane % 16
        for i in cutlass.range_constexpr(tpw // 2):
            t = warp_i * tpw + 2 * i + lane // 16
            ent = sTok[j * CAP + t]
            slot = raw + (j & 1) * SLOT
            ks = slot + t * RAW_PITCH + 16 * ch
            vs = slot + CAP * RAW_PITCH + t * RAW_PITCH + 16 * ch
            if ent <= PATCH:
                if const_expr(not defer):
                    src = (PATCH - ent) * HEAD_DIM + 16 * ch
                    kw = _lds128(nk + src)
                    _sts128(ks, kw[0], kw[1], kw[2], kw[3])
                    vw = _lds128(nv + src)
                    _sts128(vs, vw[0], vw[1], vw[2], vw[3])
            else:
                n = cutlass.Int32(cutlass.select_(ent >= 0, cutlass.Int32(16), cutlass.Int32(0)))
                e = cutlass.Int64(cutlass.max(ent, 0))
                ko = e * ks0 + cutlass.Int64(kvh * ks1 + 16 * ch)
                vo = e * vs0 + cutlass.Int64(kvh * vs1 + 16 * ch)
                _cp16z(ks, k_base + ko, n)
                _cp16z(vs, v_base + vo, n)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_cs(self, mCS, posv, cs, warp_i, lane):
        """cos / sin of the rotary lanes (pair j at column j, its sine at j + 32) at their positions."""
        spw: cutlass.Constexpr = -(-4 * self.nr // WARPS)
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            if const_expr(not (self.diag & 2)):
                if s < self.nr:
                    for h in cutlass.range_constexpr(2):
                        ca = _addr(mCS, (posv[2 * si + h], (2 * lane + h) % 32))
                        cs[4 * si + h] = _ldg_f32(ca)
                        cs[4 * si + 2 + h] = _ldg_f32(ca + 4 * 32)

    @cute.jit
    def _patch0(self, warp_i, lane, sTok, raw, nk, nv):
        """Tile 0's new-token entries (skipped by _issue_f(0, defer=True)), by the threads _issue_f maps them to."""
        tpw: cutlass.Constexpr = CAP // WARPS
        ch = lane % 16
        for i in cutlass.range_constexpr(tpw // 2):
            t = warp_i * tpw + 2 * i + lane // 16
            ent = sTok[t]
            if ent <= PATCH:
                src = (PATCH - ent) * HEAD_DIM + 16 * ch
                kw = _lds128(nk + src)
                _sts128(raw + t * RAW_PITCH + 16 * ch, kw[0], kw[1], kw[2], kw[3])
                vw = _lds128(nv + src)
                _sts128(raw + CAP * RAW_PITCH + t * RAW_PITCH + 16 * ch, vw[0], vw[1], vw[2], vw[3])

    @cute.kernel
    def kernel(self, mQG, mKR, mVR, mWq, mWk, mCS, mPos, mAx, pK, pV, mMap, mIdx, mReq, mLen, mQpos, mLoc, mLreq,
               mCap, mLqpos, pPart, mLse, st: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        group: cutlass.Constexpr = self.group
        splits: cutlass.Constexpr = self.splits
        tps: cutlass.Constexpr = self.tps
        n_tiles: cutlass.Constexpr = self.n_tiles
        ld: cutlass.Constexpr = self.ld
        dim: cutlass.Constexpr = HEAD_DIM
        tpw: cutlass.Constexpr = CAP // WARPS
        heads: cutlass.Constexpr = self.heads
        rows: cutlass.Constexpr = self.rows
        nr: cutlass.Constexpr = self.nr
        nseg: cutlass.Constexpr = 4 * nr
        spw: cutlass.Constexpr = -(-nseg // WARPS)
        vseg: cutlass.Constexpr = 4 * rows
        vpw: cutlass.Constexpr = -(-vseg // WARPS)
        kv_heads: cutlass.Constexpr = heads // group
        row = bidx // (kv_heads * splits)
        kvh = (bidx // splits) % kv_heads
        split = bidx % splits
        t0 = split * tps
        n_t = cutlass.min(tps, n_tiles - t0)

        smem = cutlass.utils.SmemAllocator()
        sK = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, dim), stride=(ld, 1)), byte_alignment=128
        )
        sQ = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, dim), stride=(ld, 1)), byte_alignment=128
        )
        sP = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, CAP), stride=(CAP + pde.PAD, 1)), byte_alignment=128
        )
        sStat = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M, 4), stride=(4, 1)), byte_alignment=128
        )
        sTok = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((tps * CAP,), stride=(1,)), byte_alignment=128
        )
        sRaw = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((2 * SLOT,), stride=(1,)), byte_alignment=128
        )
        sPart = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((nseg,), stride=(1,)), byte_alignment=128
        )
        sNewK = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((rows * dim,), stride=(1,)), byte_alignment=128
        )
        sNewV = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((rows * dim,), stride=(1,)), byte_alignment=128
        )
        sS = cute.make_tensor(
            cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
            cute.make_layout((M, CAP), stride=(CAP + 4, 1)),
        )
        raw = cutlass.Int32(sRaw.iterator.toint())
        sp_addr = cutlass.Int32(sP.iterator.toint())
        sq_addr = cutlass.Int32(sQ.iterator.toint())
        part_addr = cutlass.Int32(sPart.iterator.toint())
        nk_addr = cutlass.Int32(sNewK.iterator.toint())
        nv_addr = cutlass.Int32(sNewV.iterator.toint())

        if const_expr(self.map_pf):
            self._prefetch_map(mMap, mReq, mLen, tidx, row, split)
        # 0. Before the wait: the norm weights of this thread's segments and the rotary lanes' position axes (both
        # static), the zero MMA rows of q.
        # Segment s (warp s % 8, its (s // 8)-th) = norm row s % nr, quarter s // nr: the 64 elements a 32-lane warp
        # of the stock 128-thread program holds, lane l the elements 64 q + 2 l, + 1.
        wv = cute.make_rmem_tensor(cute.make_layout((2 * spw,), stride=(1,)), cutlass.Float32)
        axv = cute.make_rmem_tensor(cute.make_layout((2 * spw,), stride=(1,)), cutlass.Int32)
        axv.fill(0)
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            n = s % nr
            e = cutlass.min(s // nr, 3) * 64 + 2 * lane  # a spare segment (s >= 4 nr) reads quarter 3 and drops it
            wq = _addr(mWq, (e,))
            wk = _addr(mWk, (e,))
            wa = cutlass.Int64(cutlass.select_(n < group, wq, wk))
            wpair = _bf16x2_f32(_ldg_b32(wa))
            wv[2 * si] = wpair[0]
            wv[2 * si + 1] = wpair[1]
            if const_expr(self.mrope):
                if s < nr:
                    for h in cutlass.range_constexpr(2):
                        axv[2 * si + h] = cutlass.Int32(mAx[(2 * lane + h) % 32])
        for zi in cutlass.range_constexpr((M - group) * dim // THREADS):
            ze = tidx + zi * THREADS
            sQ[group + ze // dim, ze % dim] = cutlass.BFloat16(0.0)
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # 1. After the wait, every independent load first: the rotary lanes' positions, the raw q heads of this
        # row and k / v rows of every new token (GEMM b's output), the new tokens' write slots.
        posv = cute.make_rmem_tensor(cute.make_layout((2 * spw,), stride=(1,)), cutlass.Int32)
        posv.fill(0)
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            n = s % nr
            if const_expr(not (self.diag & 2)):
                if s < nr:  # quarter 0 = the rotary dims
                    tok = cutlass.select_(n < group, row, cutlass.min(cutlass.max(n - group, 0), rows - 1))
                    for h in cutlass.range_constexpr(2):
                        posv[2 * si + h] = cutlass.Int32(_ldg_b64(_addr(mPos, (axv[2 * si + h], tok))))
        xv = cute.make_rmem_tensor(cute.make_layout((2 * spw,), stride=(1,)), cutlass.Float32)
        xr = cute.make_rmem_tensor(cute.make_layout((spw,), stride=(1,)), cutlass.Int32)
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            n = s % nr
            e = cutlass.min(s // nr, 3) * 64 + 2 * lane
            qa = _addr(mQG, (row, (kvh * group + cutlass.min(n, group - 1)) * (2 * dim) + e))
            ka = _addr(mKR, (cutlass.min(cutlass.max(n - group, 0), rows - 1), kvh * dim + e))
            xa = cutlass.Int64(cutlass.select_(n < group, qa, ka))
            x2 = cutlass.Int32(0)
            if const_expr(not (self.diag & 4)):
                if s < nseg:
                    x2 = _ldg_b32(xa)
            xr[si] = x2
        vr = cute.make_rmem_tensor(cute.make_layout((vpw,), stride=(1,)), cutlass.Int32)
        for si in cutlass.range_constexpr(vpw):
            s = warp_i + si * WARPS
            t = cutlass.min(s // 4, rows - 1)
            e = (s % 4) * 64 + 2 * lane
            v2 = cutlass.Int32(0)
            if const_expr(not (self.diag & 4)):
                if s < vseg:
                    v2 = _ldg_b32(_addr(mVR, (t, kvh * dim + e)))
            vr[si] = v2
        locs = cute.make_rmem_tensor(cute.make_layout((rows,), stride=(1,)), cutlass.Int64)
        for r in cutlass.range_constexpr(rows):
            locs[r] = cutlass.Int64(mLoc[r])

        # 2. The split's tokens (new tokens' slots marked), as the stock kernel resolves them; between its first-level
        # loads and its dependent ones, cos / sin of the rotary lanes (their positions land with the first level).
        cs = cute.make_rmem_tensor(cute.make_layout((4 * spw,), stride=(1,)), cutlass.Float32)
        cs.fill(0.0)
        load_cs = functools.partial(self._load_cs, mCS, posv, cs, warp_i, lane)

        if const_expr(self.tail > 0):
            self._resolve_lookup_f(mMap, mIdx, mReq, mLen, mLoc, mLreq, mCap, mLqpos, sTok, sStat, tidx, warp_i,
                                   lane, row, t0, locs, load_cs)
        else:
            self._resolve_blocks_f(mMap, mIdx, mReq, mLen, mQpos, mLoc, sTok, tidx, row, t0, locs, load_cs)
        cute.arch.sync_threads()

        # 3. Tile 0's pool rows in flight (new-token entries deferred); meanwhile each segment's sum of squares (the
        # stock lane tree) and v of every new token cast to e4m3 into sNewV.
        k_base = pK.toint()
        v_base = pV.toint()
        self._issue_f(0, warp_i, lane, kvh, sTok, raw, k_base, v_base, nk_addr, nv_addr, True)
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            xf = _bf16x2_f32(xr[si])
            xv[2 * si] = xf[0]
            xv[2 * si + 1] = xf[1]
            if const_expr(not (self.diag & 1)):
                p = _sq2(xf[0], xf[1])
                p = _bfly_add(p, 16)
                p = _bfly_add(p, 8)
                p = _bfly_add(p, 4)
                p = _bfly_add(p, 2)
                p = _bfly_add(p, 1)
                if (lane == 0) & (s < nseg):
                    _stsf(part_addr + 4 * s, p)
        for si in cutlass.range_constexpr(vpw):
            s = warp_i + si * WARPS
            t = cutlass.min(s // 4, rows - 1)
            e = (s % 4) * 64 + 2 * lane
            if s < vseg:
                vf = _bf16x2_f32(vr[si])
                _sts16(nv_addr + t * dim + e, _e4m3x2(vf[0], vf[1]))
        cute.arch.sync_threads()

        # 4. Normalize, RoPE, round: q heads into sQ, new k rows into sNewK (e4m3).
        for si in cutlass.range_constexpr(spw):
            s = warp_i + si * WARPS
            n = s % nr
            qq = s // nr
            e = qq * 64 + 2 * lane
            b0 = xv[2 * si]
            b1 = xv[2 * si + 1]
            if const_expr(not (self.diag & 1)):
                sn = cutlass.min(s, nseg - 1) % nr
                pw0 = _ldsf(part_addr + 4 * sn)
                pw1 = _ldsf(part_addr + 4 * (sn + nr))
                pw2 = _ldsf(part_addr + 4 * (sn + 2 * nr))
                pw3 = _ldsf(part_addr + 4 * (sn + 3 * nr))
                inv = _inv_rms(_add_rn(_add_rn(pw0, pw2), _add_rn(pw1, pw3)), cutlass.Float32(self.eps))
                b0 = _norm(inv, xv[2 * si], wv[2 * si])
                b1 = _norm(inv, xv[2 * si + 1], wv[2 * si + 1])
            o0 = b0
            o1 = b1
            rot = s < nr
            if const_expr(self.diag & 1):
                rot = s < 0
            if rot:
                p0 = _shfl_bfly(b0, 16)
                p1 = _shfl_bfly(b1, 16)
                if lane < 16:
                    o0 = _rope_first(cs[4 * si], cs[4 * si + 2], b0, p0)
                    o1 = _rope_first(cs[4 * si + 1], cs[4 * si + 3], b1, p1)
                else:
                    o0 = _rope_second(cs[4 * si], cs[4 * si + 2], p0, b0)
                    o1 = _rope_second(cs[4 * si + 1], cs[4 * si + 3], p1, b1)
            if s < nseg:
                if n < group:
                    _sts32(sq_addr + (n * ld + e) * 2, _pack_bf16x2(o0, o1))
                else:
                    _sts16(nk_addr + (n - group) * dim + e, _e4m3x2(o0, o1))
        cute.arch.sync_threads()

        # 5. Tile 0's new-token entries from sNewK / sNewV (the tile loop's first barrier publishes them); split 0
        # stores this row's new K/V (head kvh) at its write slot (no entry of this launch reads it there).
        if const_expr(not (self.diag & 8)):
            self._patch0(warp_i, lane, sTok, raw, nk_addr, nv_addr)
        ks0, ks1 = self.k_strides
        vs0, vs1 = self.v_strides
        if const_expr(not (self.diag & 8)):
            if (split == 0) & (tidx < 32):
                lr = cutlass.Int64(mLoc[row])
                if lr != 0:
                    c = tidx % 16
                    src = row * dim + 16 * c
                    if tidx < 16:
                        kq = _lds128(nk_addr + src)
                        _stg128(k_base + lr * ks0 + cutlass.Int64(kvh * ks1 + 16 * c), kq[0], kq[1], kq[2], kq[3])
                    else:
                        vq = _lds128(nv_addr + src)
                        _stg128(v_base + lr * vs0 + cutlass.Int64(kvh * vs1 + 16 * c), vq[0], vq[1], vq[2], vq[3])

        # The rest is _SplitKKernel.kernel's steps 3..6 unchanged (scores, softmax, P V, partial store).
        accd = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), cutlass.Float32)
        accd.fill(0.0)
        tq = lane % 4
        h0 = lane // 4
        neg_inf = cutlass.Float32(-math.inf)
        run = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Float32)
        run[0] = neg_inf
        run[1] = cutlass.Float32(0.0)
        qa = cute.make_rmem_tensor(
            cute.make_layout((2 * (HEAD_DIM // 16),), stride=(1,)), cutlass.Int32
        )
        sc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        qb = sq_addr + (h0 * ld + 2 * tq) * 2
        for kb in cutlass.range_constexpr(HEAD_DIM // 16):
            qa[2 * kb] = pde._lds1(qb + 32 * kb)
            qa[2 * kb + 1] = pde._lds1(qb + 32 * kb + 16)
        zero = cutlass.Int32(0)

        for j in cutlass.range(n_t):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if j + 1 < n_t:
                self._issue_f(j + 1, warp_i, lane, kvh, sTok, raw, k_base, v_base, nk_addr, nv_addr)
            sc.fill(0.0)
            kr = raw + (j & 1) * SLOT + (warp_i * tpw + h0) * RAW_PITCH + 2 * tq
            for kb in cutlass.range_constexpr(HEAD_DIM // 16):
                kw = pde._lds16x2(kr + 16 * kb, kr + 16 * kb + 8)
                bb = pde._e4m3x4_bf16(kw)
                d4 = pde._mma16816(
                    qa[2 * kb], zero, qa[2 * kb + 1], zero, bb[0], bb[1], sc[0], sc[1], sc[2], sc[3]
                )
                sc[0] = d4[0]
                sc[1] = d4[1]
                sc[2] = d4[2]
                sc[3] = d4[3]
            for cc in cutlass.range_constexpr(2):
                stk = warp_i * tpw + 2 * tq + cc
                tent = sTok[j * CAP + stk]
                sS[h0, stk] = cutlass.Float32(
                    cutlass.select_(tent != -1, sc[cc] * self.scale, neg_inf)
                )
            cute.arch.sync_threads()
            wh = warp_i
            sa = sS[wh, lane]
            sb = sS[wh, lane + 32]
            tmx = cute.arch.warp_reduction_max(cute.arch.fmax(sa, sb))
            nm = cute.arch.fmax(run[0], tmx)
            safe_mx = cutlass.Float32(cutlass.select_(nm == neg_inf, cutlass.Float32(0.0), nm))
            keep = wh < group
            pa = cutlass.Float32(
                cutlass.select_(keep, cute.math.exp2(sa - safe_mx), cutlass.Float32(0.0))
            )
            pb = cutlass.Float32(
                cutlass.select_(keep, cute.math.exp2(sb - safe_mx), cutlass.Float32(0.0))
            )
            tden = cute.arch.warp_reduction_sum(pa + pb)
            if const_expr(tps > 1):
                corr = cute.math.exp2(run[0] - safe_mx)
                tden = run[1] * corr + tden
                if lane == 0:
                    sStat[wh, 2] = corr
            sP[wh, lane] = pa.to(cutlass.BFloat16)
            sP[wh, lane + 32] = pb.to(cutlass.BFloat16)
            if lane == 0:
                sStat[wh, 0] = nm
                sStat[wh, 1] = tden
            run[0] = nm
            run[1] = tden
            cute.arch.sync_threads()
            if const_expr(tps > 1):
                cr0 = sStat[h0, 2]
                for c4 in cutlass.range_constexpr(4):
                    accd[4 * c4] = accd[4 * c4] * cr0
                    accd[4 * c4 + 1] = accd[4 * c4 + 1] * cr0
            pbase = sp_addr + (h0 * (CAP + pde.PAD) + 2 * tq) * 2
            vb = (
                raw + (j & 1) * SLOT + CAP * RAW_PITCH + (2 * tq) * RAW_PITCH + 32 * warp_i + 4 * h0
            )
            for kb in cutlass.range_constexpr(CAP // 16):
                p_lo = pde._lds1(pbase + 32 * kb)
                p_hi = pde._lds1(pbase + 32 * kb + 16)
                w0 = pde._lds1(vb + (16 * kb) * RAW_PITCH)
                w1 = pde._lds1(vb + (16 * kb + 1) * RAW_PITCH)
                w2 = pde._lds1(vb + (16 * kb + 8) * RAW_PITCH)
                w3 = pde._lds1(vb + (16 * kb + 9) * RAW_PITCH)
                for jn in cutlass.range_constexpr(4):
                    y01 = pde._prmt(w0, w1, jn | ((jn + 4) << 4))
                    y23 = pde._prmt(w2, w3, jn | ((jn + 4) << 4))
                    bb = pde._e4m3x4_bf16(pde._prmt(y01, y23, 0x5410))
                    d4 = pde._mma16816(
                        p_lo, zero, p_hi, zero, bb[0], bb[1],
                        accd[4 * jn], accd[4 * jn + 1], accd[4 * jn + 2], accd[4 * jn + 3],
                    )  # fmt: skip
                    accd[4 * jn] = d4[0]
                    accd[4 * jn + 1] = d4[1]
                    accd[4 * jn + 2] = d4[2]
                    accd[4 * jn + 3] = d4[3]

        sOut = cute.make_tensor(
            cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
            cute.make_layout((group, dim), stride=(dim, 1)),
        )
        d0 = sStat[h0, 1]
        r0 = cutlass.Float32(0.0)
        if d0 > 0.0:
            r0 = 1.0 / d0
        if h0 < group:
            for jn in cutlass.range_constexpr(4):
                for cc in cutlass.range_constexpr(2):
                    sOut[h0, 32 * warp_i + 4 * (2 * tq + cc) + jn] = accd[4 * jn + cc] * r0
        cute.arch.sync_threads()
        base = ((cutlass.Int64(split) * rows + row) * heads + kvh * group) * dim
        out_ptr = pPart.toint() + base * 4
        so_vec = cute.make_tensor(
            sOut.iterator, cute.make_layout((group * dim // 4, 4), stride=(4, 1))
        )
        reg = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        for oi in cutlass.range_constexpr(-(-(group * dim // 4) // THREADS)):
            oc = tidx + oi * THREADS
            if oc < group * dim // 4:
                cute.autovec_copy(so_vec[oc, None], reg)
                dst = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32,
                        out_ptr + cutlass.Int64(oc * 16),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((4,), stride=(1,)),
                )
                cute.copy(st, reg, dst)
        if tidx < group:
            fmx = sStat[tidx, 0]
            fden = sStat[tidx, 1]
            lse = neg_inf
            if fden > 0.0:
                lse = fmx + cute.math.log2(fden)
            mLse[split, row, kvh * group + tidx] = lse


class _MergeFoldKernel(_MergeKernel):
    """_MergeKernel with the gate read from q_gate (head h's gate at h * 2 * dim + dim) after the wait."""

    @cute.kernel
    def kernel(self, mPart, mLse, mGate, mOut, ld: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        per_row: cutlass.Constexpr = self.heads * self.chunks
        spw: cutlass.Constexpr = self.spw
        row = bidx // per_row
        head = (bidx % per_row) // self.chunks
        c0 = (bidx % self.chunks) * pde.CHUNK
        red = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_layout((self.warps, pde.CHUNK), stride=(pde.CHUNK, 1)),
            byte_alignment=16,
        )
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        # The gate comes from GEMM b's output (q_gate), which may still be in flight before the wait.
        g = cutlass.Float32(0.0)
        if tidx < pde.CHUNK:
            g = mGate[row, head * 2 * self.dim + self.dim + c0 + tidx].to(cutlass.Float32)
        neg_inf = cutlass.Float32(-math.inf)
        l0 = neg_inf
        l1 = neg_inf
        if lane < self.splits:
            l0 = mLse[lane, row, head]
        if lane + 32 < self.splits:
            l1 = mLse[lane + 32, row, head]
        part_vec = cute.logical_divide(mPart, (None, None, None, 4))
        p = cute.make_rmem_tensor(cute.make_layout((spw, 4), stride=(4, 1)), cutlass.Float32)
        for j in cutlass.range_constexpr(spw):
            sidx = cutlass.min(warp_i * spw + j, self.splits - 1)
            cute.copy(ld, part_vec[sidx, row, head, (None, (c0 + 4 * lane) // 4)], p[j, None])
        mx = cute.arch.warp_reduction_max(cute.arch.fmax(l0, l1))
        w0 = cutlass.Float32(0.0)
        w1 = cutlass.Float32(0.0)
        if mx > neg_inf:
            w0 = cute.math.exp2(l0 - mx)
            w1 = cute.math.exp2(l1 - mx)
        den = cute.arch.warp_reduction_sum(w0 + w1)
        acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        acc.fill(0.0)
        for j in cutlass.range_constexpr(spw):
            sidx = warp_i * spw + j
            wa = cute.arch.shuffle_sync(w0, sidx % 32)
            wb = cute.arch.shuffle_sync(w1, sidx % 32)
            w = cutlass.Float32(cutlass.select_(sidx < 32, wa, wb))
            w = cutlass.Float32(cutlass.select_(sidx < self.splits, w, cutlass.Float32(0.0)))
            for e in cutlass.range_constexpr(4):
                acc[e] = w * p[j, e] + acc[e]
        for e in cutlass.range_constexpr(4):
            red[warp_i, 4 * lane + e] = acc[e]
        cute.arch.sync_threads()
        if tidx < pde.CHUNK:
            tot = cutlass.Float32(0.0)
            for w_ in cutlass.range_constexpr(self.warps):
                tot = tot + red[w_, tidx]
            merged = cutlass.Float32(0.0)
            if den > 0.0:
                merged = tot / den
            att = merged.to(cutlass.BFloat16).to(cutlass.Float32)
            merged = att * (1.0 / (1.0 + cute.math.exp(-g)))
            mOut[row, head, c0 + tidx] = merged.to(mOut.element_type)


@functools.lru_cache(maxsize=None)
def _zero_axis(device_index: int) -> torch.Tensor:
    return torch.zeros(ROT // 2, dtype=torch.int64, device=f"cuda:{device_index}")


def _pos2(positions: torch.Tensor) -> torch.Tensor:
    return positions.view(1, -1) if positions.dim() == 1 else positions


def _compile_args(qf, rows):
    pos = _pos2(qf.positions)
    return (qf.q_gate.shape, qf.q_gate.stride(), qf.k.shape, qf.k.stride(), qf.v.shape, qf.v.stride(),
            qf.cos_sin_cache.shape, qf.cos_sin_cache.stride(), pos.shape, pos.stride(), pos.dtype)


@functools.lru_cache(maxsize=None)
def _compiled_splitk_f(rows, heads, group, width, n_splits, tps, scale, ib, ratio, map_shape, num_slots, k_strides,
                       v_strides, pdl, lookup, tok_in, map_pf, eps, mrope, cargs, diag=0):
    kern = _SplitKFoldKernel(rows=rows, heads=heads, eps=eps, mrope=mrope, diag=diag, group=group, width=width,
                             splits=n_splits, tps=tps, scale=scale, ib=ib, ratio=ratio, map_width=map_shape[1],
                             num_slots=num_slots, k_strides=k_strides, v_strides=v_strides, pdl=pdl,
                             tail=0 if lookup is None else lookup[0], tok_in=tok_in, q_post=True, map_pf=map_pf)
    dev = "cuda"
    qg_shape, qg_stride, k_shape, k_stride, v_shape, v_stride, cs_shape, cs_stride, p_shape, p_stride, p_dtype = cargs
    big = max(qg_stride[0] * qg_shape[0], k_stride[0] * k_shape[0], v_stride[0] * v_shape[0]) + 8192
    buf = torch.empty(big, dtype=torch.bfloat16, device=dev)
    qg = torch.as_strided(buf, qg_shape, qg_stride)
    kr = torch.as_strided(buf, k_shape, k_stride)
    vr = torch.as_strided(buf, v_shape, v_stride)
    w = torch.empty(HEAD_DIM, dtype=torch.bfloat16, device=dev)
    csc = torch.empty_strided(cs_shape, cs_stride, dtype=torch.float32, device=dev)
    pos = torch.empty_strided(p_shape, p_stride, dtype=p_dtype, device=dev)
    ax = torch.empty(ROT // 2, dtype=torch.int64, device=dev)
    kv = torch.empty(64, dtype=torch.uint8, device=dev)
    mp = torch.empty(map_shape, dtype=torch.int32, device=dev)
    i32 = torch.empty(rows, dtype=torch.int32, device=dev)
    loc = torch.empty(rows, dtype=torch.int64, device=dev)
    part = torch.empty(64, dtype=torch.float32, device=dev)
    lse = torch.empty(n_splits, rows, heads, dtype=torch.float32, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    if lookup is None:
        idx = torch.empty(rows, ib * ratio + ratio - 1 if tok_in else ib, dtype=torch.int32, device=dev)
        req = lreq = cap = lq = i32
    else:
        _, idx_shape, req_dtype, lreq_dtype, cap_len, lq_dtype = lookup
        idx = torch.empty(idx_shape, dtype=torch.int32, device=dev)
        req = torch.empty(rows, dtype=req_dtype, device=dev)
        lreq = torch.empty(rows, dtype=lreq_dtype, device=dev)
        cap = torch.empty(cap_len, dtype=torch.int32, device=dev)
        lq = torch.empty(rows, dtype=lq_dtype, device=dev)
    return cute_ext.compile(kern, _dl(qg, 4), _dl(kr, 4), _dl(vr, 4), _dl(w, 4), _dl(w, 4), _dl(csc, 4),
                            _dl(pos, 8), _dl(ax), _ptr(kv, cutlass.Uint8), _ptr(kv, cutlass.Uint8), _dl(mp), _dl(idx),
                            _dl(req), _dl(i32), _dl(i32), _dl(loc, 8), _dl(lreq), _dl(cap), _dl(lq),
                            _ptr(part, cutlass.Float32), _dl(lse), stream)


@functools.lru_cache(maxsize=None)
def _compiled_merge_f(rows, heads, dim, n_splits, gate_shape, gate_stride, dtype, pdl):
    kern = _MergeFoldKernel(heads=heads, dim=dim, splits=n_splits, gated=True, pdl=pdl)
    dev = "cuda"
    part = torch.empty(n_splits, rows, heads, dim, dtype=torch.float32, device=dev)
    lse = torch.empty(n_splits, rows, heads, dtype=torch.float32, device=dev)
    gate = torch.empty(gate_stride[0] * rows + 8, dtype=dtype, device=dev).as_strided(gate_shape, gate_stride)
    out = torch.empty(rows, heads, dim, dtype=dtype, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(kern, _dl(part, 16), _dl(lse), _dl(gate, 2), _dl(out, 2), stream)


class QkfArgs:
    """What the skipped qk-norm launch would have read (qwen4_exp builds it; the backend consumes it once)."""

    __slots__ = ("q_gate", "k", "v", "q_weight", "k_weight", "cos_sin_cache", "positions", "axis_map", "eps",
                 "heads", "kv_heads", "kc", "vc", "loc", "q_out", "k_out", "gate_out", "used")

    def __init__(self, q_gate, k, v, q_weight, k_weight, cos_sin_cache, positions, axis_map, eps, heads, kv_heads,
                 kc, vc, loc, q_out, k_out, gate_out):
        self.q_gate, self.k, self.v = q_gate, k, v
        self.q_weight, self.k_weight = q_weight, k_weight
        self.cos_sin_cache, self.positions, self.axis_map, self.eps = cos_sin_cache, positions, axis_map, eps
        self.heads, self.kv_heads, self.kc, self.vc, self.loc = heads, kv_heads, kc, vc, loc
        self.q_out, self.k_out, self.gate_out = q_out, k_out, gate_out
        self.used = False


def admits(q_gate, k, v, q_weight, k_weight, cos_sin_cache, positions, axis_map, heads, kv_heads, head_dim,
           rotary_dim, kc, loc) -> bool:
    """The shapes the fold serves (anything else keeps the qk-norm launch)."""
    rows = q_gate.shape[0]
    return (
        1 <= rows <= MAX_ROWS
        and head_dim == HEAD_DIM
        and rotary_dim == ROT
        and q_gate.dtype == k.dtype == v.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16
        and q_gate.shape[1] == heads * 2 * HEAD_DIM
        and k.shape[1] == v.shape[1] == kv_heads * HEAD_DIM
        and kc.shape[1] == kv_heads
        and heads % kv_heads == 0
        and heads // kv_heads <= pde.MAX_GROUP
        and q_gate.stride(1) == k.stride(1) == v.stride(1) == 1
        and q_gate.data_ptr() % 4 == 0 and k.data_ptr() % 4 == 0 and v.data_ptr() % 4 == 0
        and q_gate.stride(0) % 2 == 0 and k.stride(0) % 2 == 0 and v.stride(0) % 2 == 0
        and q_weight.is_contiguous() and k_weight.is_contiguous()
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == ROT
        and cos_sin_cache.stride(1) == 1
        and positions.dtype == torch.int64
        and (positions.dim() == 1 or (positions.dim() == 2 and positions.shape[0] == 3 and positions.stride(1) == 1))
        and positions.shape[-1] == rows
        and (positions.dim() == 1 or (axis_map is not None and axis_map.dtype == torch.int64
                                      and axis_map.shape == (ROT // 2,) and axis_map.is_contiguous()))
        and loc.dtype == torch.int64
        and loc.numel() == rows
    )


def materialize(qf: QkfArgs):
    """The stock qk-norm launch from the same arguments (for any path that does not take the fold)."""
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import fused_qk_gemma_rmsnorm_rope_gate

    qf.used = True
    q, k, g = fused_qk_gemma_rmsnorm_rope_gate(
        qf.q_gate, qf.k, qf.q_weight, qf.k_weight, qf.cos_sin_cache, qf.positions, qf.eps, qf.heads, qf.kv_heads,
        HEAD_DIM, ROT, has_gate=True, mrope_axis_map=qf.axis_map if qf.positions.dim() == 2 else None,
        kv_write=(qf.kc, qf.vc, qf.v, qf.loc),
    )
    qf.q_out.copy_(q.view(qf.q_out.shape))
    qf.k_out.copy_(k.view(qf.k_out.shape))
    qf.gate_out.copy_(g.reshape(qf.gate_out.shape))


def _diag() -> int:
    return int(os.environ.get("SGLANG_QSA12_QKF_DIAG", "0"))


def _fold_inputs(qf: QkfArgs):
    pos = _pos2(qf.positions)
    mrope = qf.positions.dim() == 2
    dev = qf.q_gate.device
    ax = qf.axis_map if mrope else _zero_axis(dev.index if dev.index is not None else 0)
    return pos, ax, mrope


def sparse_decode_e4m3_qkf(qf: QkfArgs, k_cache, v_cache, req_to_token, row_requests, block_indices, sequence_lens,
                           query_positions, loc, scale, ratio=4, pdl=True, token_indices=False, map_pf=False):
    """pde.sparse_decode_e4m3 (gated, q_post) with the qk-norm launch folded in: returns [rows, QH * 256]."""
    qf.used = True
    rows, ib = block_indices.shape
    tok_in = bool(token_indices)
    if tok_in:
        ib = (ib - ratio + 1) // ratio
    heads, kv_heads = qf.heads, k_cache.shape[1]
    width = ib * ratio + ratio - 1
    n_splits, tps = pde.plan(rows, kv_heads, width)
    dev = qf.q_gate.device
    pos, ax, mrope = _fold_inputs(qf)
    out = torch.empty((rows, heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    part = torch.empty((n_splits, rows, heads, HEAD_DIM), dtype=torch.float32, device=dev)
    lse = torch.empty((n_splits, rows, heads), dtype=torch.float32, device=dev)
    fn = _compiled_splitk_f(rows, heads, heads // kv_heads, width, n_splits, tps, float(scale), ib, ratio,
                            tuple(req_to_token.shape), k_cache.shape[0], tuple(k_cache.stride()[:2]),
                            tuple(v_cache.stride()[:2]), bool(pdl), None, tok_in, bool(map_pf), float(qf.eps), mrope,
                            _compile_args(qf, rows), _diag())
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(_dl(qf.q_gate, 4), _dl(qf.k, 4), _dl(qf.v, 4), _dl(qf.q_weight, 4), _dl(qf.k_weight, 4),
       _dl(qf.cos_sin_cache, 4), _dl(pos, 8), _dl(ax), _ptr(k_cache, cutlass.Uint8), _ptr(v_cache, cutlass.Uint8),
       _dl(req_to_token), _dl(block_indices), _dl(row_requests), _dl(sequence_lens), _dl(query_positions),
       _dl(loc, 8), _dl(row_requests), _dl(sequence_lens), _dl(query_positions),
       _ptr(part, cutlass.Float32), _dl(lse), stream)
    mfn = _compiled_merge_f(rows, heads, HEAD_DIM, n_splits, tuple(qf.q_gate.shape), tuple(qf.q_gate.stride()),
                            torch.bfloat16, bool(pdl))
    mfn(_dl(part, 16), _dl(lse), _dl(qf.q_gate, 2), _dl(out, 2), stream)
    return out.view(rows, heads * HEAD_DIM)


def sparse_decode_e4m3_lookup_qkf(qf: QkfArgs, k_cache, v_cache, req_to_token, row_requests, look, sequence_lens,
                                  loc, scale, pdl=True, map_pf=False):
    """pde.sparse_decode_e4m3_lookup (gated, q_post) with the qk-norm launch folded in."""
    qf.used = True
    rows = look.requests.numel()
    idx = look.indices
    width = idx.shape[1]
    heads, kv_heads = qf.heads, k_cache.shape[1]
    n_splits, tps = pde.plan(rows, kv_heads, width)
    dev = qf.q_gate.device
    pos, ax, mrope = _fold_inputs(qf)
    out = torch.empty((rows, heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    part = torch.empty((n_splits, rows, heads, HEAD_DIM), dtype=torch.float32, device=dev)
    lse = torch.empty((n_splits, rows, heads), dtype=torch.float32, device=dev)
    lookup = (look.tail_width, tuple(idx.shape), row_requests.dtype, look.requests.dtype, look.captured_len.shape[0],
              look.positions.dtype)
    fn = _compiled_splitk_f(rows, heads, heads // kv_heads, width, n_splits, tps, float(scale), width, 1,
                            tuple(req_to_token.shape), k_cache.shape[0], tuple(k_cache.stride()[:2]),
                            tuple(v_cache.stride()[:2]), bool(pdl), lookup, False, bool(map_pf), float(qf.eps),
                            mrope, _compile_args(qf, rows), _diag())
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(_dl(qf.q_gate, 4), _dl(qf.k, 4), _dl(qf.v, 4), _dl(qf.q_weight, 4), _dl(qf.k_weight, 4),
       _dl(qf.cos_sin_cache, 4), _dl(pos, 8), _dl(ax), _ptr(k_cache, cutlass.Uint8), _ptr(v_cache, cutlass.Uint8),
       _dl(req_to_token), _dl(idx), _dl(row_requests), _dl(sequence_lens), _dl(sequence_lens), _dl(loc, 8),
       _dl(look.requests), _dl(look.captured_len), _dl(look.positions),
       _ptr(part, cutlass.Float32), _dl(lse), stream)
    mfn = _compiled_merge_f(rows, heads, HEAD_DIM, n_splits, tuple(qf.q_gate.shape), tuple(qf.q_gate.stride()),
                            torch.bfloat16, bool(pdl))
    mfn(_dl(part, 16), _dl(lse), _dl(qf.q_gate, 2), _dl(out, 2), stream)
    return out.view(rows, heads * HEAD_DIM)
