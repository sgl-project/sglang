"""QSAV4 TK1: top-512 of QSA verify rows (decode rows start at column 0) with fast_topk's exact output.

Same indices in the same slots as fast_topk<512> / qsa_prefill_topk (the served `SGLANG_QSA_VERIFY_TOPK=sampled`):
the 512 largest ordered keys, ties at the cutoff taken by smallest index, emitted in fast_topk's walk order
(rows > 4096: warp / lane / word-round / bit over words warp*R*32 + r*32 + lane; rows <= 4096: emit_short's
thread / item order; rows <= 512: 0..n-1 then -1).

One 1024-thread CTA per row (n <= 65536):
  A. every thread's max over its elements (id = j*1024 + t), registers only.
  B. floor F = min over warps of the 16th largest thread max in the warp: 32 x 16 lanes each own a distinct element
     >= F, so #(x >= F) >= 512 (exact floor, no sampling).
  D. candidate bitmap: one ballot (x >= F) per 32 ids.  E. compaction of the candidate ids (cap 4096).
  F. exact rank-512 range over the candidate keys: radix passes of 2048 bins on (key - lo); result [lo*, hi*] and
     need* (keys in [lo*, hi*] taken smallest index first). lo* >= F, so every key >= lo* is a candidate.
  G. a / e bitmaps (key > hi*, key in [lo*, hi*]).  H. fast_topk's emission over (a, e).
Generic path (NaN in the row, F = -inf, > 4096 candidates): F over every element read from global memory.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute, utils
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import dsl_user_op

_T = 1024
_TOPK = 512
_CAP = 4096
_BINS = 2048
_MAXW = 2048  # bitmap words for n <= 65536
_NINF_KEY = -2139095041  # skey(-inf) = 0xff800000 ^ 0x7fffffff
_NS = 16  # stamp slots per row
#: QSAV6 (`bm`): each row's chosen ids also as a bitmap, [rows, BM_STRIDE] int32: bit b of word w = id 32 w + b
#: chosen (words from ceil(n / 32) to _MAXW zero), word _MAXW = the row's length n.
BM_STRIDE = _MAXW + 4


def _asm(ret, args, text, cons, side=False, loc=None, ip=None):
    args = [cutlass.Int32(a) if isinstance(a, int) else a for a in args]
    return _llvm.inline_asm(ret, [a.ir_value(loc=loc, ip=ip) for a in args], text, cons, has_side_effects=side,
                            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _ldf(base: cutlass.Int64, idx: cutlass.Int32, n: cutlass.Int32, *, loc=None, ip=None):
    """fp32 at base[idx] if idx < n, else -inf."""
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [base, idx, n],
        "{ .reg .pred p; .reg .s64 o; .reg .u64 a; setp.lt.s32 p, $2, $3; mul.wide.s32 o, $2, 4; "
        "add.s64 a, $1, o; mov.f32 $0, 0fFF800000; @p ld.global.f32 $0, [a]; }",
        "=f,l,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _fmaxn(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(_asm(cutlass.Float32.mlir_type, [a, b], "max.NaN.f32 $0, $1, $2;", "=f,f,f",
                                loc=loc, ip=ip))


@dsl_user_op
def _fmin(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(_asm(cutlass.Float32.mlir_type, [a, b], "min.f32 $0, $1, $2;", "=f,f,f", loc=loc, ip=ip))


@dsl_user_op
def _fmax(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(_asm(cutlass.Float32.mlir_type, [a, b], "max.f32 $0, $1, $2;", "=f,f,f", loc=loc, ip=ip))


@dsl_user_op
def _skey(value: cutlass.Float32, *, loc=None, ip=None):
    """Signed-order int32 key of an fp32: deterministic_topk's ordered_key with the top bit flipped (-0 -> +0)."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [value],
        "{ .reg .b32 b, f; .reg .pred z, n; mov.b32 b, $1; and.b32 f, b, 0x7fffffff; setp.eq.u32 z, f, 0; "
        "selp.b32 b, 0, b, z; setp.lt.s32 n, b, 0; xor.b32 f, b, 0x7fffffff; selp.b32 $0, f, b, n; }",
        "=r,f", loc=loc, ip=ip))


@dsl_user_op
def _kval(key: cutlass.Int32, *, loc=None, ip=None):
    """fp32 whose skey is `key` (inverse of _skey)."""
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [key],
        "{ .reg .b32 f; .reg .pred n; setp.lt.s32 n, $1, 0; xor.b32 f, $1, 0x7fffffff; selp.b32 f, f, $1, n; "
        "mov.b32 $0, f; }", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def _isnan_ballot(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x],
                              "{ .reg .pred p; setp.nan.f32 p, $1, $1; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
                              "=r,f", side=True, loc=loc, ip=ip))


@dsl_user_op
def _ball_ge(v: cutlass.Float32, f: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [v, f],
                              "{ .reg .pred p; setp.ge.f32 p, $1, $2; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
                              "=r,f,f", side=True, loc=loc, ip=ip))


@dsl_user_op
def _ball(pred: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [pred],
                              "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
                              "=r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _shfl_bfly_f(x: cutlass.Float32, m: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [x, m],
        "{ .reg .b32 v; mov.b32 v, $1; shfl.sync.bfly.b32 v, v, $2, 31, 0xffffffff; mov.b32 $0, v; }",
        "=f,f,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _shfl_f(x: cutlass.Float32, src: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [x, src],
        "{ .reg .b32 v; mov.b32 v, $1; shfl.sync.idx.b32 v, v, $2, 31, 0xffffffff; mov.b32 $0, v; }",
        "=f,f,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _shfl_i(x: cutlass.Int32, src: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x, src],
                              "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;", "=r,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _popc(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "popc.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _lowbit(x: cutlass.Int32, *, loc=None, ip=None):
    """Index of the lowest set bit of x (x != 0)."""
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x],
                              "{ .reg .b32 n; neg.s32 n, $1; and.b32 n, n, $1; bfind.u32 $0, n; }", "=r,r",
                              loc=loc, ip=ip))


@dsl_user_op
def _clz(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "clz.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _bin(key: cutlass.Int32, lo: cutlass.Int32, s: cutlass.Int32, *, loc=None, ip=None):
    """(key - lo) >> s, unsigned."""
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [key, lo, s],
                              "{ .reg .b32 d; sub.s32 d, $1, $2; shr.b32 $0, d, $3; }", "=r,r,r,r", loc=loc, ip=ip))


@dsl_user_op
def _wsum(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.add.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wmax(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.max.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wmin(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.min.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wor(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.or.b32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wscan(x: cutlass.Int32, *, loc=None, ip=None):
    """Inclusive warp prefix sum."""
    body = "{ .reg .s32 t; .reg .pred p; .reg .u32 l; mov.u32 l, %laneid; mov.b32 $0, $1; "
    for d in (1, 2, 4, 8, 16):
        body += f"shfl.sync.up.b32 t, $0, {d}, 0, 0xffffffff; setp.ge.u32 p, l, {d}; @p add.s32 $0, $0, t; "
    body += "}"
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], body, "=&r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _red_add_s(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "{ .reg .u32 a; cvt.u32.u64 a, $0; red.shared.add.u32 [a], $1; }", "l,r", side=True,
         loc=loc, ip=ip)


@dsl_user_op
def _red_or_s(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "{ .reg .u32 a; cvt.u32.u64 a, $0; red.shared.or.b32 [a], $1; }", "l,r", side=True,
         loc=loc, ip=ip)


@dsl_user_op
def _sts_if(addr: cutlass.Int64, val: cutlass.Int32, pred: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [addr, val, pred],
         "{ .reg .u32 a; .reg .pred p; setp.ne.s32 p, $2, 0; cvt.u32.u64 a, $0; @p st.shared.b32 [a], $1; }",
         "l,r,r", side=True, loc=loc, ip=ip)


@dsl_user_op
def _stg(base: cutlass.Int64, idx: cutlass.Int32, val: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [base, idx, val],
         "{ .reg .s64 o; .reg .u64 a; mul.wide.s32 o, $1, 4; add.s64 a, $0, o; st.global.b32 [a], $2; }",
         "l,r,r", side=True, loc=loc, ip=ip)


@dsl_user_op
def _gtime(*, loc=None, ip=None):
    return cutlass.Int64(_asm(cutlass.Int64.mlir_type, [], "mov.u64 $0, %globaltimer;", "=l", side=True,
                              loc=loc, ip=ip))


@dsl_user_op
def _lowest_bits(bits: cutlass.Int32, take: cutlass.Int32, *, loc=None, ip=None):
    """The `take` lowest set bits of bits (fast_topk's lowest_bits); take <= 0 -> 0, take >= popc -> bits."""
    body = ("{ .reg .b32 rem, idx, tk, low, c, m; .reg .pred r, p, q; popc.b32 c, $1; setp.le.s32 p, $2, 0; "
            "setp.ge.s32 q, $2, c; mov.b32 rem, $1; mov.b32 idx, 0; mov.b32 tk, $2; ")
    for st in (16, 8, 4, 2, 1):
        body += (f"and.b32 low, rem, {(1 << st) - 1}; popc.b32 c, low; setp.gt.s32 r, tk, c; @r add.s32 idx, idx, {st}; "
                 f"@r shr.b32 rem, rem, {st}; @r sub.s32 tk, tk, c; @!r mov.b32 rem, low; ")
    body += ("sub.s32 idx, 31, idx; shr.b32 m, 0xffffffff, idx; and.b32 m, m, $1; selp.b32 m, $1, m, q; "
             "selp.b32 $0, 0, m, p; }")
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [bits, take], body, "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def _bitonic(x: cutlass.Float32, k: int, j: int, *, loc=None, ip=None):
    """One bitonic compare-exchange step across lanes (ascending over the warp at the last stage)."""
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [x],
        "{ .reg .b32 v, y, l, t1, t2; .reg .f32 fy, mn, mx; .reg .pred pu, pl, pe; mov.b32 v, $1; "
        f"shfl.sync.bfly.b32 y, v, {j}, 31, 0xffffffff; mov.b32 fy, y; min.f32 mn, $1, fy; max.f32 mx, $1, fy; "
        f"mov.u32 l, %laneid; and.b32 t1, l, {k}; setp.eq.u32 pu, t1, 0; and.b32 t2, l, {j}; setp.eq.u32 pl, t2, 0; "
        "xor.pred pe, pu, pl; selp.f32 $0, mx, mn, pe; }",
        "=f,f", side=True, loc=loc, ip=ip))


_BITONIC = [(2 << kk, j) for kk in range(5) for j in [(2 << kk) >> (1 + q) for q in range(kk + 1)]]


@dsl_user_op
def _imin(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [a, b], "min.s32 $0, $1, $2;", "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def _imax(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [a, b], "max.s32 $0, $1, $2;", "=r,r,r", loc=loc, ip=ip))


@dsl_user_op
def _lds_lt(addr: cutlass.Int64, i: cutlass.Int32, lim: cutlass.Int32, *, loc=None, ip=None):
    """shared int32 at addr if i < lim, else 0."""
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr, i, lim],
                              "{ .reg .u32 a; .reg .pred p; setp.lt.s32 p, $2, $3; cvt.u32.u64 a, $1; mov.b32 $0, 0; "
                              "@p ld.shared.b32 $0, [a]; }", "=r,l,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _sel(pred: cutlass.Int32, a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None):
    """pred != 0 ? a : b."""
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [pred, a, b],
                              "{ .reg .pred p; setp.ne.s32 p, $1, 0; selp.b32 $0, $2, $3, p; }", "=r,r,r,r",
                              loc=loc, ip=ip))


@dsl_user_op
def _ldj(rb: cutlass.Int64, jn: cutlass.Int32, j: int, *, loc=None, ip=None):
    """fp32 at rb + j*4096 if j < jn, else -inf (chunk j of a 32-chunk batch; rb = row base + (batch id0 + t)*4)."""
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [rb, jn],
        f"{{ .reg .pred p; setp.gt.s32 p, $2, {j}; mov.f32 $0, 0fFF800000; @p ld.global.f32 $0, [$1+{j * 4096}]; }}",
        "=f,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _stsf(a: cutlass.Int32, v: cutlass.Float32, j: int, *, loc=None, ip=None):
    """st.shared.f32 [a + j*4096] = v."""
    _asm(None, [a, v], f"st.shared.f32 [$0+{j * 4096}], $1;", "r,f", side=True, loc=loc, ip=ip)


@dsl_user_op
def _ldsf(a: cutlass.Int32, j: int, *, loc=None, ip=None):
    """ld.shared.f32 [a + j*4096]."""
    return cutlass.Float32(_asm(cutlass.Float32.mlir_type, [a], f"ld.shared.f32 $0, [$1+{j * 4096}];", "=f,r",
                                side=True, loc=loc, ip=ip))


@dsl_user_op
def _dball(v: cutlass.Float32, f: cutlass.Float32, aw: cutlass.Int32, l0: cutlass.Int32, j: int, *, loc=None, ip=None):
    """ballot(v >= f) stored by lane 0 at shared [aw + j*128] (word of chunk j)."""
    _asm(None, [v, f, aw, l0],
         "{ .reg .pred p, q; .reg .b32 r; setp.ge.f32 p, $0, $1; vote.sync.ballot.b32 r, p, 0xffffffff; "
         f"setp.ne.s32 q, $3, 0; @q st.shared.b32 [$2+{j * 128}], r; }}", "f,f,r,r", side=True, loc=loc, ip=ip)


@dsl_user_op
def _ldj2(rb: cutlass.Int64, jn: cutlass.Int32, i: int, *, loc=None, ip=None):
    """fp32 at rb + i*8192 if i < jn, else -inf (split rows: chunk 2i + rank of the row)."""
    return cutlass.Float32(_asm(
        cutlass.Float32.mlir_type, [rb, jn],
        f"{{ .reg .pred p; setp.gt.s32 p, $2, {i}; mov.f32 $0, 0fFF800000; @p ld.global.f32 $0, [$1+{i * 8192}]; }}",
        "=f,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _dball_c(v: cutlass.Float32, f: cutlass.Float32, aw: cutlass.Int32, l0: cutlass.Int32, i: int, *, loc=None,
             ip=None):
    """ballot(v >= f) stored by lane 0 at cluster-shared [aw + i*256] (rank 0's word of chunk 2i + rank)."""
    _asm(None, [v, f, aw, l0],
         "{ .reg .pred p, q; .reg .b32 r; setp.ge.f32 p, $0, $1; vote.sync.ballot.b32 r, p, 0xffffffff; "
         f"setp.ne.s32 q, $3, 0; @q st.shared::cluster.b32 [$2+{i * 256}], r; }}", "f,f,r,r,~{{memory}}", side=True,
         loc=loc, ip=ip)


@dsl_user_op
def _mapa(addr: cutlass.Int32, rank: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr, rank], "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r",
                              loc=loc, ip=ip))


@dsl_user_op
def _st_cluster(addr: cutlass.Int32, val: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "st.shared::cluster.b32 [$0], $1;", "r,r,~{memory}", side=True, loc=loc, ip=ip)


@dsl_user_op
def _cluster_sync(*, loc=None, ip=None):
    _asm(None, [], "barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;", "~{memory}",
         side=True, loc=loc, ip=ip)


@dsl_user_op
def _sreg(name: str, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [], f"mov.u32 $0, %{name};", "=r", loc=loc, ip=ip))


@dsl_user_op
def _bit_below(x: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None):
    """popc(x & ((1 << b) - 1))."""
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x, b],
                              "{ .reg .b32 m; shl.b32 m, 1, $2; sub.s32 m, m, 1; and.b32 m, m, $1; popc.b32 $0, m; }",
                              "=r,r,r", loc=loc, ip=ip))


class TopK512RS:
    """Kernel object; `stamps` adds %globaltimer phase stamps (slots 0-9) and diagnostics (10-15) per row."""

    def __init__(self, stamps: bool = False, pdl: bool = True, v2: bool = True, v3: bool = False, split: bool = False,
                 stash: bool = False, gb: bool = False, bm: bool = False):
        self.bm = bm and not split
        self.gb = gb and not split  # TK6: ballot only the 1024-id chunks below n (uniform branch per 4 chunks)
        if self.gb:
            v3 = True
        self.stash = stash and not split  # TK5: chunks of ids >= 32768 kept in shared memory for the ballot pass
        if self.stash:
            v3 = True
        self.split = split  # TK4: a 2-CTA cluster per row (chunks 2i + rank each); rank 0 finishes the row
        if split:
            v3 = True
        self.stamps = stamps
        self.pdl = pdl
        self.v3 = v3  # TK3: the first 32 chunks (ids < 32768) stay in registers from the max pass to the ballot pass
        self.v2 = v2 or v3  # TK2: immediate-offset predicated loads, one-asm ballot+store, no tie prefix without ties

    @cute.jit
    def __call__(self, logits: cute.Tensor, lengths: cute.Tensor, out: cute.Tensor, stamps: cute.Tensor,
                 bmo: cute.Tensor, stride: cutlass.Int32, rows: cutlass.Int32, stream: cuda.CUstream):
        if cutlass.const_expr(self.split):
            self.kernel(logits, lengths, out, stamps, bmo, stride).launch(
                grid=(rows * 2, 1, 1), block=(_T, 1, 1), cluster=[2, 1, 1], stream=stream, min_blocks_per_mp=1,
                use_pdl=self.pdl)
        else:
            self.kernel(logits, lengths, out, stamps, bmo, stride).launch(
                grid=(rows, 1, 1), block=(_T, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=self.pdl)

    # ------------------------------------------------------------------------------------------------- helpers
    @cute.jit
    def _stamp(self, stamps: cute.Tensor, row: cutlass.Int32, t: cutlass.Int32, k: cutlass.Constexpr):
        if cutlass.const_expr(self.stamps):
            if t == 0:
                stamps[row, k] = _gtime()

    @cute.jit
    def _block_excl(self, x: cutlass.Int32, sWrow: cutlass.Int64, lane: cutlass.Int32, warp: cutlass.Int32):
        """(exclusive CTA prefix of x in thread order, CTA total). One barrier; sWrow = 32 ints of scratch."""
        incl = _wscan(x)
        _sts_if(sWrow + cutlass.Int64(warp * 4), incl, cutlass.Int32(lane == 31))
        cute.arch.sync_threads()
        pw = _lds(sWrow + cutlass.Int64(lane * 4))
        before = cutlass.Int32(0)
        if lane < warp:
            before = pw
        return _wsum(before) + incl - x, _wsum(pw)

    # -------------------------------------------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, logits: cute.Tensor, lengths: cute.Tensor, out: cute.Tensor, stamps: cute.Tensor,
               bmo: cute.Tensor, stride: cutlass.Int32):
        t, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.split):
            row = _sreg("clusterid.x")
            rank = _sreg("cluster_ctarank")
        else:
            row, _, _ = cute.arch.block_idx()
            rank = cutlass.Int32(0)
        tst = t + rank * 4096  # stamps / single-writer sites: rank 0 only
        warp = cute.arch.make_warp_uniform(t // 32)
        lane = cute.arch.lane_idx()
        self._stamp(stamps, row, tst, 0)

        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAXW,)), 16)
        sE = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAXW,)), 16)
        sC = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAXW,)), 16)
        sId = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_CAP,)), 16)
        sH = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2 * _BINS,)), 16)
        sW = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8 * 32,)), 16)
        sM = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        aBt = cutlass.Int32(0)
        if cutlass.const_expr(self.stash):
            sB = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32768,)), 16)
            aBt = cutlass.Int32(sB.iterator.toint() + cutlass.Int64(t * 4))
        aA = sA.iterator.toint()
        aE = sE.iterator.toint()
        aC = sC.iterator.toint()
        aH = sH.iterator.toint()
        aW = sW.iterator.toint()

        # lengths are written before the score kernel (which only reads them): safe ahead of the PDL wait
        n = lengths[row]
        for k in cutlass.range_constexpr(2):
            sA[k * _T + t] = cutlass.Int32(0)
            sE[k * _T + t] = cutlass.Int32(0)
            sH[k * _T + t] = cutlass.Int32(0)
        cute.arch.griddepcontrol_wait()
        self._stamp(stamps, row, tst, 1)

        base = logits.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(stride) * cutlass.Int64(4)
        obase = out.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(_TOPK * 4)
        bmb = bmo.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(BM_STRIDE * 4)
        if cutlass.const_expr(self.bm):
            if t == 0:
                _stg(bmb, cutlass.Int32(_MAXW), n)
            # words past the row's own are zeros, so a reader may load the whole row
            wds = (_imax(n, cutlass.Int32(0)) + 31) // 32
            for k in cutlass.range_constexpr(2):
                if k * _T + t >= wds:
                    _stg(bmb, k * _T + t, cutlass.Int32(0))

        if n <= _TOPK:
            if tst < _TOPK:
                v = cutlass.Int32(-1)
                if t < n:
                    v = t
                _stg(obase, t, v)
                if cutlass.const_expr(self.bm):
                    bal = _ball(cutlass.Int32(t < n))
                    if lane == 0:
                        if warp * 32 < n:
                            _stg(bmb, warp, bal)
        else:
            nb = (n + 32767) // 32768
            # ---- A: thread max over registers
            m = cutlass.Float32(float("-inf"))
            vals0 = []
            if cutlass.const_expr(self.split):
                rbs = base + cutlass.Int64((rank * 1024 + t) * 4)
                jns = (n - rank * 1024 - t + 2047) >> 11
                vals0 = [_ldj2(rbs, jns, i) for i in range(32)]
                for i in cutlass.range_constexpr(32):
                    m = _fmaxn(m, vals0[i])
            elif cutlass.const_expr(self.v3):
                rb0 = base + cutlass.Int64(t * 4)
                jn0 = (n - t + 1023) >> 10
                vals0 = [_ldj(rb0, jn0, j) for j in range(32)]
                for j in cutlass.range_constexpr(32):
                    m = _fmaxn(m, vals0[j])
                if nb == 2:
                    rb1 = base + cutlass.Int64((32768 + t) * 4)
                    jn1 = (n - 32768 - t + 1023) >> 10
                    if cutlass.const_expr(self.stash):
                        vals1 = [_ldj(rb1, jn1, j) for j in range(32)]
                        for j in cutlass.range_constexpr(32):
                            m = _fmaxn(m, vals1[j])
                            _stsf(aBt, vals1[j], j)
                    else:
                        for j in cutlass.range_constexpr(32):
                            m = _fmaxn(m, _ldj(rb1, jn1, j))
            elif cutlass.const_expr(self.v2):
                for b in cutlass.range(nb, unroll=1):
                    rb = base + cutlass.Int64((b * 32768 + t) * 4)
                    jn = (n - b * 32768 - t + 1023) >> 10
                    vals = [_ldj(rb, jn, j) for j in range(32)]
                    for j in cutlass.range_constexpr(32):
                        m = _fmaxn(m, vals[j])
            else:
                for b in cutlass.range(nb, unroll=1):
                    vals = [_ldf(base, (b * 32 + j) * _T + t, n) for j in range(32)]
                    for j in cutlass.range_constexpr(32):
                        m = _fmaxn(m, vals[j])
            # ---- B: floor
            nanb = _isnan_ballot(m)
            x = m
            for p in cutlass.range_constexpr(len(_BITONIC)):
                x = _bitonic(x, _BITONIC[p][0], _BITONIC[p][1])
            fw = _shfl_f(x, cutlass.Int32(16))  # ascending: lane 16 = 16th largest
            wmx = _shfl_f(x, cutlass.Int32(31))
            if lane == 0:
                sW[warp] = _skey(fw)
                sW[32 + warp] = _skey(wmx)
                sW[64 + warp] = nanb
            cute.arch.sync_threads()
            self._stamp(stamps, row, tst, 2)
            Fk = _wmin(sW[lane])
            Kk = _wmax(sW[32 + lane])
            anynan = _wor(sW[64 + lane])
            if cutlass.const_expr(self.split):
                aX = cutlass.Int32(sM.iterator.toint() + cutlass.Int64((4 + rank * 4) * 4))
                if t < 6:
                    xv = _sel(cutlass.Int32(t % 3 == 0), Fk, _sel(cutlass.Int32(t % 3 == 1), Kk, anynan))
                    _st_cluster(_mapa(aX + (t % 3) * 4, cutlass.Int32(t // 3)), xv)
                _cluster_sync()
                Fk = _imax(sM[4], sM[8])
                Kk = _imax(sM[5], sM[9])
                anynan = sM[6] | sM[10]
            F = _kval(Fk)
            generic = cutlass.Int32(0)
            if anynan != 0:
                generic = cutlass.Int32(1)
            if Fk == _NINF_KEY:
                generic = cutlass.Int32(1)

            words = (n + 31) // 32
            R = (words + 1023) // 1024
            W0 = warp * R * 32 + lane
            W1 = W0 + 32
            C = cutlass.Int32(0)
            if generic == 0:
                # ---- D: candidate bitmap, one ballot per 32 ids
                if cutlass.const_expr(self.split):
                    l0 = cutlass.Int32(lane == 0)
                    awc = _mapa(cutlass.Int32(aC + cutlass.Int64((rank * 32 + warp) * 4)), cutlass.Int32(0))
                    for i in cutlass.range_constexpr(32):
                        _dball_c(vals0[i], F, awc, l0, i)
                elif cutlass.const_expr(self.gb):
                    l0 = cutlass.Int32(lane == 0)
                    aw0 = cutlass.Int32(aC + cutlass.Int64(warp * 4))
                    jb0 = (n + 1023) >> 10
                    for c in cutlass.range_constexpr(8):
                        if jb0 > 4 * c:
                            for q in cutlass.range_constexpr(4):
                                _dball(vals0[4 * c + q], F, aw0, l0, 4 * c + q)
                    if nb == 2:
                        rb1 = base + cutlass.Int64((32768 + t) * 4)
                        jn1 = (n - 32768 - t + 1023) >> 10
                        jb1 = (n - 32768 + 1023) >> 10
                        aw1 = cutlass.Int32(aC + cutlass.Int64((1024 + warp) * 4))
                        vals1 = [_ldj(rb1, jn1, j) for j in range(32)]
                        for c in cutlass.range_constexpr(8):
                            if jb1 > 4 * c:
                                for q in cutlass.range_constexpr(4):
                                    _dball(vals1[4 * c + q], F, aw1, l0, 4 * c + q)
                elif cutlass.const_expr(self.v3):
                    l0 = cutlass.Int32(lane == 0)
                    aw0 = cutlass.Int32(aC + cutlass.Int64(warp * 4))
                    for j in cutlass.range_constexpr(32):
                        _dball(vals0[j], F, aw0, l0, j)
                    if nb == 2:
                        rb1 = base + cutlass.Int64((32768 + t) * 4)
                        jn1 = (n - 32768 - t + 1023) >> 10
                        aw1 = cutlass.Int32(aC + cutlass.Int64((1024 + warp) * 4))
                        if cutlass.const_expr(self.stash):
                            for j in cutlass.range_constexpr(32):
                                _dball(_ldsf(aBt, j), F, aw1, l0, j)
                        else:
                            for j in cutlass.range_constexpr(32):
                                _dball(_ldj(rb1, jn1, j), F, aw1, l0, j)
                elif cutlass.const_expr(self.v2):
                    l0 = cutlass.Int32(lane == 0)
                    for b in cutlass.range(nb, unroll=1):
                        rb = base + cutlass.Int64((b * 32768 + t) * 4)
                        jn = (n - b * 32768 - t + 1023) >> 10
                        aw = cutlass.Int32(aC + cutlass.Int64((b * 1024 + warp) * 4))
                        for j in cutlass.range_constexpr(32):
                            _dball(_ldj(rb, jn, j), F, aw, l0, j)
                else:
                    for b in cutlass.range(nb, unroll=1):
                        for j in cutlass.range_constexpr(32):
                            v = _ldf(base, (b * 32 + j) * _T + t, n)
                            bal = _ball_ge(v, F)
                            _sts_if(aC + cutlass.Int64(((b * 32 + j) * 32 + warp) * 4), bal, cutlass.Int32(lane == 0))
                if cutlass.const_expr(self.split):
                    _cluster_sync()
                else:
                    cute.arch.sync_threads()
                self._stamp(stamps, row, tst, 3)
                if rank == 0:
                    # ---- E: compaction (thread owns fast_topk's words W0, W1)
                    c0 = cutlass.Int32(0)
                    c1 = cutlass.Int32(0)
                    if W0 < words:
                        c0 = sC[W0]
                    if R == 2:
                        if W1 < words:
                            c1 = sC[W1]
                    cnt = _popc(c0) + _popc(c1)
                    slot, C = self._block_excl(cnt, aW + cutlass.Int64(96 * 4), lane, warp)
                    if C > _CAP:
                        generic = cutlass.Int32(1)
                    else:
                        bits = c0
                        while bits != 0:
                            sId[slot] = W0 * 32 + _lowbit(bits)
                            slot = slot + 1
                            bits = bits & (bits - 1)
                        bits = c1
                        while bits != 0:
                            sId[slot] = W1 * 32 + _lowbit(bits)
                            slot = slot + 1
                            bits = bits & (bits - 1)
                    cute.arch.sync_threads()
            self._stamp(stamps, row, tst, 4)

            if rank == 0:
                # ---- F: exact rank-512 range
                lo = Fk
                hi = Kk
                if generic != 0:
                    lmin = cutlass.Int32(2147483647)
                    lmax = cutlass.Int32(-2147483648)
                    for i in cutlass.range(t, n, _T, unroll=1):
                        key = _skey(_ldf(base, i, n))
                        lmin = _imin(lmin, key)
                        lmax = _imax(lmax, key)
                    lmin = _wmin(lmin)
                    lmax = _wmax(lmax)
                    if lane == 0:
                        sW[128 + warp] = lmin
                        sW[160 + warp] = lmax
                    cute.arch.sync_threads()
                    lo = _wmin(sW[128 + lane])
                    hi = _wmax(sW[160 + lane])
                # fast mode: up to 4 candidates per thread in registers
                Ce = _sel(generic, cutlass.Int32(0), C)
                aId = sId.iterator.toint()
                ck = []
                ci = []
                for k in cutlass.range_constexpr(4):
                    i = k * _T + t
                    cid = _lds_lt(aId + cutlass.Int64(i * 4), i, Ce)
                    ci.append(cid)
                    ck.append(_skey(_ldf(base, cid, _sel(cutlass.Int32(i < Ce), n, cutlass.Int32(0)))))
                need = cutlass.Int32(_TOPK)
                ties = cutlass.Int32(1)
                done = cutlass.Int32(0)
                it = cutlass.Int32(0)
                if hi == lo:
                    done = cutlass.Int32(1)
                while done == 0:
                    cur = aH + cutlass.Int64((it % 2) * _BINS * 4)
                    oth = (it + 1) % 2
                    u = hi - lo
                    s = _imax(cutlass.Int32(0), 21 - _clz(u))
                    sH[oth * _BINS + t] = cutlass.Int32(0)
                    sH[oth * _BINS + _T + t] = cutlass.Int32(0)
                    if generic == 0:
                        for k in cutlass.range_constexpr(4):
                            if ck[k] >= lo:
                                if ck[k] <= hi:
                                    _red_add_s(cur + cutlass.Int64(_bin(ck[k], lo, s) * 4), cutlass.Int32(1))
                    else:
                        for i in cutlass.range(t, n, _T, unroll=1):
                            key = _skey(_ldf(base, i, n))
                            if key >= lo:
                                if key <= hi:
                                    _red_add_s(cur + cutlass.Int64(_bin(key, lo, s) * 4), cutlass.Int32(1))
                    cute.arch.sync_threads()
                    h0 = _lds(cur + cutlass.Int64((_BINS - 1 - 2 * t) * 4))
                    h1 = _lds(cur + cutlass.Int64((_BINS - 2 - 2 * t) * 4))
                    s2 = h0 + h1
                    excl, _tot = self._block_excl(s2, aW + cutlass.Int64(192 * 4), lane, warp)
                    if excl < need:
                        if need <= excl + h0:
                            sM[0] = _BINS - 1 - 2 * t
                            sM[1] = h0
                            sM[2] = need - excl
                        else:
                            if need <= excl + s2:
                                sM[0] = _BINS - 2 - 2 * t
                                sM[1] = h1
                                sM[2] = need - excl - h0
                    cute.arch.sync_threads()
                    bn = sM[0]
                    bc = sM[1]
                    need = sM[2]
                    ties = _sel(cutlass.Int32(bc == need), cutlass.Int32(0), cutlass.Int32(1))
                    nlo = lo + (bn << s)
                    top = cutlass.Int64(nlo) + cutlass.Int64((cutlass.Int32(1) << s) - 1)
                    if top < cutlass.Int64(hi):
                        hi = cutlass.Int32(top)
                    lo = nlo
                    it = it + 1
                    if bc == need:
                        done = cutlass.Int32(1)
                    if s == 0:
                        done = cutlass.Int32(1)
                self._stamp(stamps, row, tst, 5)

                # ---- G: a / e bitmaps
                if generic == 0:
                    for k in cutlass.range_constexpr(4):
                        if ck[k] >= lo:
                            bit = cutlass.Int32(1) << (ci[k] & 31)
                            wa = cutlass.Int64((ci[k] >> 5) * 4)
                            if ck[k] > hi:
                                _red_or_s(aA + wa, bit)
                            else:
                                _red_or_s(aE + wa, bit)
                else:
                    nj = (n + _T - 1) // _T
                    for j in cutlass.range(nj, unroll=1):
                        i = j * _T + t
                        key = _skey(_ldf(base, i, n))
                        pa = cutlass.Int32(0)
                        pe = cutlass.Int32(0)
                        if i < n:
                            if key > hi:
                                pa = cutlass.Int32(1)
                            else:
                                if key >= lo:
                                    pe = cutlass.Int32(1)
                        ba = _ball(pa)
                        be = _ball(pe)
                        _sts_if(aA + cutlass.Int64((j * 32 + warp) * 4), ba, cutlass.Int32(lane == 0))
                        _sts_if(aE + cutlass.Int64((j * 32 + warp) * 4), be, cutlass.Int32(lane == 0))
                cute.arch.sync_threads()
                self._stamp(stamps, row, tst, 6)

                # ---- H: emission
                if n > 4096:
                    a0 = cutlass.Int32(0)
                    e0 = cutlass.Int32(0)
                    a1 = cutlass.Int32(0)
                    e1 = cutlass.Int32(0)
                    if W0 < words:
                        a0 = sA[W0]
                        e0 = sE[W0]
                    if R == 2:
                        if W1 < words:
                            a1 = sA[W1]
                            e1 = sE[W1]
                    tie_path = cutlass.Int32(1)
                    if cutlass.const_expr(self.v2):
                        tie_path = ties
                    if tie_path == 0:
                        a0 = a0 | e0
                        a1 = a1 | e1
                    else:
                        eqc = _popc(e0) + _popc(e1)
                        eq_before, _eqt = self._block_excl(_wsum(eqc) * cutlass.Int32(lane == 0), aW + cutlass.Int64(224 * 4),
                                                           lane, warp)
                        eq_before = _shfl_i(eq_before, cutlass.Int32(0))
                        # round 0
                        c = _popc(e0)
                        prior = _wscan(c) - c
                        a0 = a0 | _lowest_bits(e0, need - (eq_before + prior))
                        eq_before = eq_before + _shfl_i(prior + c, cutlass.Int32(31))
                        if R == 2:
                            c1e = _popc(e1)
                            prior1 = _wscan(c1e) - c1e
                            a1 = a1 | _lowest_bits(e1, need - (eq_before + prior1))
                        cute.arch.sync_threads()  # scratch row reuse
                    if cutlass.const_expr(self.bm):
                        if W0 < words:
                            _stg(bmb, W0, a0)
                        if R == 2:
                            if W1 < words:
                                _stg(bmb, W1, a1)
                    chosen = _popc(a0) + _popc(a1)
                    slot, _tot2 = self._block_excl(chosen, aW + cutlass.Int64(224 * 4), lane, warp)
                    bits = a0
                    while bits != 0:
                        _stg(obase, slot, W0 * 32 + _lowbit(bits))
                        slot = slot + 1
                        bits = bits & (bits - 1)
                    bits = a1
                    while bits != 0:
                        _stg(obase, slot, W1 * 32 + _lowbit(bits))
                        slot = slot + 1
                        bits = bits & (bits - 1)
                else:
                    # emit_short order: thread t, items id = i*1024 + t; ties = smallest ids (e prefix over <= 128 words)
                    ew = cutlass.Int32(0)
                    if t < 128:
                        ew = sE[t]
                    epre, _et = self._block_excl(_popc(ew), aW + cutlass.Int64(224 * 4), lane, warp)
                    if t < 128:
                        sC[t] = epre
                    cute.arch.sync_threads()
                    chosen = cutlass.Int32(0)
                    for i in cutlass.range_constexpr(4):
                        idv = i * _T + t
                        if idv < n:
                            wd = idv >> 5
                            bt = idv & 31
                            aw = sA[wd]
                            ewd = sE[wd]
                            if ((aw >> bt) & 1) != 0:
                                chosen = chosen | (1 << i)
                            else:
                                if ((ewd >> bt) & 1) != 0:
                                    if sC[wd] + _bit_below(ewd, bt) < need:
                                        chosen = chosen | (1 << i)
                    if cutlass.const_expr(self.bm):
                        for i in cutlass.range_constexpr(4):
                            bal = _ball((chosen >> i) & 1)
                            if lane == 0:
                                if i * 32 + warp < words:
                                    _stg(bmb, i * 32 + warp, bal)
                    slot, _tot3 = self._block_excl(_popc(chosen), aW + cutlass.Int64(0), lane, warp)
                    for i in cutlass.range_constexpr(4):
                        if ((chosen >> i) & 1) != 0:
                            _stg(obase, slot, i * _T + t)
                            slot = slot + 1
                if cutlass.const_expr(self.stamps):
                    if t == 0:
                        stamps[row, 10] = cutlass.Int64(C)
                        stamps[row, 11] = cutlass.Int64(it)
                        stamps[row, 12] = cutlass.Int64(generic)
                        stamps[row, 13] = cutlass.Int64(need)
        self._stamp(stamps, row, tst, 7)
        cute.arch.griddepcontrol_launch_dependents()


@dsl_user_op
def _lds(addr: cutlass.Int64, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr],
                              "{ .reg .u32 a; cvt.u32.u64 a, $1; ld.shared.b32 $0, [a]; }", "=r,l", side=True,
                              loc=loc, ip=ip))


# ------------------------------------------------------------------------------------------------- host side
_COMPILED: dict = {}


def _meta(tensor, leading_dim: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(tensor, assumed_align=4).mark_layout_dynamic(leading_dim=leading_dim)


def topk512(logits, lengths, out, stamps=None, pdl: bool = True, v2: bool = True, v3: bool = True, split=False,
            stash: bool = False, gb: bool = True, bm_out=None):
    """out[r, :] <- fast_topk(logits[r, :lengths[r]], 512) for decode rows (row start 0). logits fp32 [rows, width]
    with unit column stride and width <= 65536; lengths int32 [rows]; out int32 [rows, 512]. bm_out (int32
    [rows, BM_STRIDE], contiguous): the chosen ids as a bitmap too (BM_STRIDE)."""
    import torch

    rows = logits.shape[0]
    assert logits.dtype == torch.float32 and logits.stride(1) == 1 and logits.shape[1] <= 65536
    assert lengths.dtype == torch.int32 and out.dtype == torch.int32 and out.shape[1] == _TOPK
    st = stamps is not None
    if stamps is None:
        stamps = _dummy_stamps(logits.device)
    if split is None:
        split = rows * 2 <= _nsm(logits.device)
    split = bool(split) and v3
    stash = bool(stash) and not split
    gb = bool(gb) and not split
    bm = bm_out is not None
    if bm:
        assert not split and bm_out.dtype == torch.int32 and bm_out.is_contiguous()
        assert bm_out.shape[0] >= rows and bm_out.shape[1] == BM_STRIDE
    else:
        bm_out = _dummy_bm(logits.device)
    key = (logits.device.index, st, pdl, v2, v3, split, stash, gb, bm)
    fn = _COMPILED.get(key)
    if fn is None:
        op = TopK512RS(stamps=st, pdl=pdl, v2=v2, v3=v3, split=split, stash=stash, gb=gb, bm=bm)
        fn = cute.compile(op, _meta(logits, 1), _meta(lengths, 0), _meta(out, 1), _meta(stamps, 1),
                          _meta(bm_out, 1), 1, 1, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--enable-tvm-ffi --opt-level 3")
        _COMPILED[key] = fn
    fn(logits, lengths, out, stamps, bm_out, int(logits.stride(0)), int(rows))
    return out


_DUMMY: dict = {}
_NSM: dict = {}


def _nsm(device):
    import torch

    d = device.index if device.index is not None else torch.cuda.current_device()
    if d not in _NSM:
        _NSM[d] = torch.cuda.get_device_properties(d).multi_processor_count
    return _NSM[d]


def _dummy_bm(device):
    import torch

    d = _DUMMY.get(("bm", device))
    if d is None:
        d = torch.zeros(1, BM_STRIDE, dtype=torch.int32, device=device)
        _DUMMY[("bm", device)] = d
    return d


def _dummy_stamps(device):
    import torch

    d = _DUMMY.get(device)
    if d is None:
        d = torch.zeros(1, _NS, dtype=torch.int64, device=device)
        _DUMMY[device] = d
    return d
