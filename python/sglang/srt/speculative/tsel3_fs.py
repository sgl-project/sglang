# SPDX-License-Identifier: Apache-2.0
"""One-warp-a-row top-20 select (sharded_topk_race.tail1_top20 runs it by default on Rubin TEP): _t1_select_kernel as one warp a row,
no block barriers, the same output bits (the row's top-20 non-NaN keys, descending, FLOOR after; keys are unique, so
any exact selection gives the same words), pushed in the _s1_push layout or stored to out.

Bucket phase: lane l holds the bucket keys 64 v + 2 l + {0, 1} (v < 16); T0 = the 20th largest of the 32 lane maxima
(<= the 20th bucket key); the buckets >= T0 (<= 64 of them on real logits) are ranked by counting into TB, the 20
largest bucket keys. Column phase: the 20 buckets' 1280 columns, 8 a lane-chunk; a value prefilter (bf16 value >=
value of T = TB[19]) keeps a superset of the keys >= T, whose exact keys are ranked by counting into RS. Either phase
falls back to 20 rounds of warp max when more than 64 entries pass (dense ties; exact, slower).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

K, KP, NBP = 20, 32, 1024
_FL = "0x8000000000000000"
# shared memory (bytes): lane maxima, candidates (64), top buckets, result, lane-chunk words (5 x 32 x 16), cols
_LM, _CB, _TB, _RS, _W, _C, _END = 0, 256, 768, 1024, 1280, 3840, 4480


def _a(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(res, ops, text, cons, loc, ip):
    return llvm.inline_asm(res, ops, text, cons, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _bfly(v):
    s = ""
    for m in (1, 2, 4, 8, 16):
        s += (f"mov.b64 {{lo, hi}}, {v};\nshfl.sync.bfly.b32 lo2, lo, {m}, 31, -1;\n"
              f"shfl.sync.bfly.b32 hi2, hi, {m}, 31, -1;\nmov.b64 o, {{lo2, hi2}};\nmax.s64 {v}, {v}, o;\n")
    return s


def _scan(cnt):
    """inc = inclusive warp scan of cnt, ex = exclusive, tot = warp total"""
    s = f"mov.b32 inc, {cnt};\n"
    for d in (1, 2, 4, 8, 16):
        s += f"shfl.sync.up.b32 y32|p, inc, {d}, 0, -1;\n@p add.s32 inc, inc, y32;\n"
    return s + f"sub.s32 ex, inc, {cnt};\nshfl.sync.idx.b32 tot, inc, 31, 31, -1;\n"


def _rank_place(tag, src, dst):
    """entries src[0..64) (FLOOR-padded past tot): lane l ranks src[l] (and src[l + 32] when tot > 32) by counting;
    a non-FLOOR entry with rank r < K lands at dst[r]. Needs sa = sm + 8 l, smb = sm, w = FLOOR, tot."""
    s = (f"ld.shared.b64 c0, [sa+{src}];\nmov.b32 r0, 0;\nsetp.gt.s32 p, tot, 32;\n@p bra {tag}_2;\n")
    for j in range(16):
        s += (f"ld.shared.v2.b64 {{x, y}}, [smb+{src + 16 * j}];\n"
              "setp.gt.s64 p, x, c0;\n@p add.u32 r0, r0, 1;\nsetp.gt.s64 p, y, c0;\n@p add.u32 r0, r0, 1;\n")
    s += f"bra {tag}_P;\n{tag}_2:\nld.shared.b64 c1, [sa+{src + 256}];\nmov.b32 r1, 0;\n"
    for j in range(32):
        s += (f"ld.shared.v2.b64 {{x, y}}, [smb+{src + 16 * j}];\n"
              "setp.gt.s64 p, x, c0;\n@p add.u32 r0, r0, 1;\nsetp.gt.s64 p, y, c0;\n@p add.u32 r0, r0, 1;\n"
              "setp.gt.s64 p, x, c1;\n@p add.u32 r1, r1, 1;\nsetp.gt.s64 p, y, c1;\n@p add.u32 r1, r1, 1;\n")
    s += (f"setp.ne.s64 p, c1, w;\nsetp.lt.u32 q, r1, {K};\nand.pred p, p, q;\n"
          f"shl.b32 r1, r1, 3;\nadd.u32 r1, r1, smb;\n@p st.shared.b64 [r1+{dst}], c1;\n"
          f"{tag}_P:\nsetp.ne.s64 p, c0, w;\nsetp.lt.u32 q, r0, {K};\nand.pred p, p, q;\n"
          f"shl.b32 r0, r0, 3;\nadd.u32 r0, r0, smb;\n@p st.shared.b64 [r0+{dst}], c0;\n")
    return s


def _slow_rounds(tag, regs, dst):
    """20 rounds of warp max over the lane's keys `regs` (pre-masked to FLOOR); round t takes the largest key below
    the previous winner (keys unique) and lane 0 stores it at dst[t]"""
    s = (f"mov.b64 prev, 0x7FFFFFFFFFFFFFFF;\nmov.b32 j, 0;\nmov.u32 r0, %laneid;\nsetp.eq.u32 q, r0, 0;\n"
         f"mov.b32 r1, smb;\n{tag}:\nmov.b64 m, w;\n")
    for r in regs:
        s += f"setp.lt.s64 p, {r}, prev;\n@p max.s64 m, m, {r};\n"
    s += _bfly("m")
    s += (f"@q st.shared.b64 [r1+{dst}], m;\nmov.b64 prev, m;\nadd.u32 r1, r1, 8;\nadd.u32 j, j, 1;\n"
          f"setp.lt.u32 p, j, {K};\n@p bra {tag};\n")
    return s


_DECL = (".reg .b64 w, x, y, o, c0, c1, m, prev, t0;\n"
         ".reg .b32 lo, hi, lo2, hi2, y32, inc, ex, tot, sa, smb, r0, r1, j;\n.reg .pred p, q;\n")


@dsl_user_op
def _bucket_phase(bkrow: Int64, nbr: Int32, sm: Int32, lane: Int32, *, loc=None, ip=None) -> None:
    """TB[0..20) = the row's 20 largest bucket keys, descending (FLOOR-padded); also fills CB / RS with FLOOR"""
    s = "{\n" + _DECL + ".reg .b64 k<32>, u<16>, a;\n.reg .b32 b, cnt, mask, bal, src, d;\n.reg .pred pt;\n"
    s += (f"mov.b64 w, {_FL};\nmov.b32 smb, $2;\nshl.b32 sa, $3, 3;\nadd.u32 sa, sa, smb;\n"
          f"st.shared.b64 [sa+{_CB}], w;\nst.shared.b64 [sa+{_CB + 256}], w;\nst.shared.b64 [sa+{_TB}], w;\n"
          f"st.shared.b64 [sa+{_RS}], w;\n"
          "cvt.u64.u32 a, $3;\nshl.b64 a, a, 4;\nadd.s64 a, a, $0;\nshl.b32 b, $3, 1;\n")
    for v in range(16):
        s += (f"mov.b64 k{2 * v}, w;\nmov.b64 k{2 * v + 1}, w;\nsetp.lt.s32 p, b, $1;\n"
              f"@p ld.global.cg.v2.b64 {{k{2 * v}, k{2 * v + 1}}}, [a+{512 * v}];\nadd.s32 b, b, 64;\n")
    # lane max (tree), the 20th largest lane max T0 (rank by counting, then ballot + shfl)
    for i in range(16):
        s += f"max.s64 u{i}, k{2 * i}, k{2 * i + 1};\n"
    n = 16
    while n > 1:
        for i in range(n // 2):
            s += f"max.s64 u{i}, u{2 * i}, u{2 * i + 1};\n"
        n //= 2
    s += f"st.shared.b64 [sa+{_LM}], u0;\nbar.warp.sync -1;\nmov.b32 r0, 0;\n"
    for j in range(16):
        s += (f"ld.shared.v2.b64 {{x, y}}, [smb+{_LM + 16 * j}];\n"
              "setp.gt.s64 p, x, u0;\n@p add.u32 r0, r0, 1;\nsetp.gt.s64 p, y, u0;\n@p add.u32 r0, r0, 1;\n")
    s += (f"setp.eq.u32 p, r0, {K - 1};\nvote.sync.ballot.b32 bal, p, -1;\nsetp.ne.u32 pt, bal, 0;\n"
          "bfind.u32 src, bal;\nand.b32 src, src, 31;\nmov.b64 {lo, hi}, u0;\n"
          "shfl.sync.idx.b32 lo2, lo, src, 31, -1;\nshfl.sync.idx.b32 hi2, hi, src, 31, -1;\n"
          "mov.b64 t0, {lo2, hi2};\n@!pt mov.b64 t0, w;\nmov.b64 x, 0x8000000000000001;\nmax.s64 t0, t0, x;\n"
          "mov.b32 mask, 0;\n")
    for i in range(32):
        s += f"setp.ge.s64 p, k{i}, t0;\n@p or.b32 mask, mask, 0x{1 << i:08X};\n"
    s += "popc.b32 cnt, mask;\n" + _scan("cnt")
    s += "setp.gt.s32 p, tot, 64;\n@p bra FS3_A_SLOW;\n"
    s += f"shl.b32 r0, ex, 3;\nadd.u32 r0, r0, smb;\n"
    for i in range(32):
        s += (f"and.b32 d, mask, 0x{1 << i:08X};\nsetp.ne.u32 p, d, 0;\n@p st.shared.b64 [r0+{_CB}], k{i};\n"
              "@p add.u32 r0, r0, 8;\n")
    s += "bar.warp.sync -1;\n" + _rank_place("FS3_AR", _CB, _TB) + "bra FS3_A_END;\nFS3_A_SLOW:\n"
    for i in range(32):
        s += f"setp.lt.s64 p, k{i}, t0;\n@p mov.b64 k{i}, w;\n"
    s += _slow_rounds("FS3_AS", [f"k{i}" for i in range(32)], _TB)
    s += "FS3_A_END:\nbar.warp.sync -1;\n}\n"
    _asm(None, [_a(bkrow, loc, ip), _a(nbr, loc, ip), _a(sm, loc, ip), _a(lane, loc, ip)], s, "l,r,r,r", loc, ip)


def _key_text(out, b, g):
    """order-preserving key of the bf16 bits in the low half of b with id g (sharded_topk_race._key; -0 -> +0,
    NaN -> FLOOR); clobbers b, kt, kh, kl, pn, pz, pg"""
    return (f"and.b32 kt, {b}, 0x7FFF;\nsetp.gt.u32 pn, kt, 0x7F80;\nsetp.eq.u32 pz, {b}, 0x8000;\n"
            f"selp.b32 {b}, 0, {b}, pz;\nshl.b32 kh, {b}, 16;\nsetp.lt.s32 pg, kh, 0;\nxor.b32 kt, kh, 0x7FFFFFFF;\n"
            f"selp.b32 kh, kt, kh, pg;\nnot.b32 kl, {g};\nmov.b64 {out}, {{kl, kh}};\n@pn mov.b64 {out}, w;\n")


@dsl_user_op
def _column_phase(xrow: Int64, S: Int32, start: Int32, sm: Int32, lane: Int32, *, loc=None, ip=None) -> None:
    """RS[0..20) = the row's 20 largest keys, descending (FLOOR-padded), from the columns of the TB buckets"""
    s = "{\n" + _DECL + (".reg .b64 T, t, a, mask, bit, kk, q<40>;\n"
                         ".reg .b32 v<20>, col<5>, cnt, e, ci, eo, b, g, kt, kh, kl, wl, cl, pa, p8, sb, fb;\n"
                         ".reg .f32 tf, f;\n.reg .pred pn, pz, pg, pv;\n")
    s += (f"mov.b64 w, {_FL};\nmov.b32 smb, $3;\nshl.b32 sa, $4, 3;\nadd.u32 sa, sa, smb;\n"
          f"ld.shared.b64 T, [smb+{_TB + 8 * (K - 1)}];\nmov.b64 {{lo, hi}}, T;\nsetp.lt.s32 p, hi, 0;\n"
          "xor.b32 fb, hi, 0x7FFFFFFF;\nselp.b32 fb, fb, hi, p;\nmov.b32 tf, fb;\nsetp.eq.s64 p, T, w;\n"
          "@p mov.f32 tf, 0fFF800000;\n"
          "shr.u32 sb, $4, 3;\nshl.b32 sb, sb, 3;\nadd.u32 sb, sb, smb;\nand.b32 p8, $4, 7;\nshl.b32 p8, p8, 3;\n")
    for i in range(5):
        s += (f"ld.shared.b64 t, [sb+{_TB + 32 * i}];\nmov.b64 {{lo, hi}}, t;\nnot.b32 b, lo;\nsub.s32 b, b, $2;\n"
              f"and.b32 b, b, 0xFFFFFFC0;\nadd.s32 col{i}, b, p8;\nsetp.ne.s64 pv, t, w;\nsetp.lt.s32 p, col{i}, $1;\n"
              "and.pred pv, pv, p;\n" + "".join(f"mov.b32 v{4 * i + j}, -1;\n" for j in range(4))
              + f"mul.wide.s32 a, col{i}, 2;\nadd.s64 a, a, $0;\n"
              f"@pv ld.global.v4.b32 {{v{4 * i}, v{4 * i + 1}, v{4 * i + 2}, v{4 * i + 3}}}, [a];\n")
    # lane-chunk words and first columns to smem (the fast path reads them back by bit index)
    s += f"shl.b32 wl, $4, 4;\nadd.u32 wl, wl, smb;\nshl.b32 cl, $4, 2;\nadd.u32 cl, cl, smb;\n"
    for i in range(5):
        s += (f"st.shared.v4.b32 [wl+{_W + 512 * i}], {{v{4 * i}, v{4 * i + 1}, v{4 * i + 2}, v{4 * i + 3}}};\n"
              f"st.shared.b32 [cl+{_C + 128 * i}], col{i};\n")
    # prefilter: bit 8 i + e set when column col_i + e's value >= value(T) (NaN fails)
    s += "mov.b64 mask, 0;\n"
    for i in range(5):
        for jw in range(4):
            e = 2 * jw
            s += (f"shl.b32 fb, v{4 * i + jw}, 16;\nmov.b32 f, fb;\nsetp.ge.f32 p, f, tf;\n"
                  f"@p or.b64 mask, mask, 0x{1 << (8 * i + e):016X};\n"
                  f"and.b32 fb, v{4 * i + jw}, 0xFFFF0000;\nmov.b32 f, fb;\nsetp.ge.f32 p, f, tf;\n"
                  f"@p or.b64 mask, mask, 0x{1 << (8 * i + e + 1):016X};\n")
    s += "popc.b64 cnt, mask;\n" + _scan("cnt")
    s += "setp.gt.s32 p, tot, 64;\n@p bra FS3_B_SLOW;\n"
    s += (f"st.shared.b64 [sa+{_CB}], w;\nst.shared.b64 [sa+{_CB + 256}], w;\nbar.warp.sync -1;\n"
          f"shl.b32 pa, ex, 3;\nadd.u32 pa, pa, smb;\n"
          "FS3_B_L:\nsetp.eq.u64 p, mask, 0;\n@p bra FS3_B_LE;\n"
          "neg.s64 bit, mask;\nand.b64 bit, bit, mask;\nxor.b64 mask, mask, bit;\nbfind.u64 e, bit;\n"
          "shr.u32 ci, e, 3;\nand.b32 eo, e, 7;\n"
          "shl.b32 r0, ci, 9;\nadd.u32 r0, r0, wl;\nshl.b32 r1, eo, 1;\nadd.u32 r0, r0, r1;\n"
          f"ld.shared.u16 b, [r0+{_W}];\n"
          f"shl.b32 r0, ci, 7;\nadd.u32 r0, r0, cl;\nld.shared.b32 g, [r0+{_C}];\nadd.s32 g, g, eo;\nadd.s32 g, g, $2;\n"
          + _key_text("kk", "b", "g")
          + f"setp.lt.s64 p, kk, T;\n@p mov.b64 kk, w;\nst.shared.b64 [pa+{_CB}], kk;\nadd.u32 pa, pa, 8;\n"
          "bra FS3_B_L;\nFS3_B_LE:\nbar.warp.sync -1;\n"
          + _rank_place("FS3_BR", _CB, _RS) + "bra FS3_B_END;\nFS3_B_SLOW:\n")
    for i in range(5):
        for e in range(8):
            jw = e // 2
            s += ((f"and.b32 b, v{4 * i + jw}, 0xFFFF;\n" if e % 2 == 0 else f"shr.b32 b, v{4 * i + jw}, 16;\n")
                  + f"add.s32 g, col{i}, {e};\nadd.s32 g, g, $2;\n" + _key_text(f"q{8 * i + e}", "b", "g")
                  + f"setp.lt.s64 p, q{8 * i + e}, T;\n@p mov.b64 q{8 * i + e}, w;\n")
    s += _slow_rounds("FS3_BS", [f"q{i}" for i in range(40)], _RS)
    s += "FS3_B_END:\nbar.warp.sync -1;\n}\n"
    _asm(None, [_a(xrow, loc, ip), _a(S, loc, ip), _a(start, loc, ip), _a(sm, loc, ip), _a(lane, loc, ip)], s,
         "l,r,r,r,r", loc, ip)


@dsl_user_op
def _ld_epoch(state: Int64, push: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_a(state, loc, ip), _a(push, loc, ip)],
                      "{\n.reg .pred p;\nmov.b32 $0, 0;\nsetp.ne.s32 p, $2, 0;\n@p ld.volatile.global.b32 $0, [$1];\n}\n",
                      "=r,l,r", loc, ip))


@dsl_user_op
def _emit(sm: Int32, lane: Int32, row: Int32, out: Int64, epoch: Int32, push: Int32, rev: Int32, rank: Int32,
          nr: Int32, words: Int32, p0: Int64, p1: Int64, p2: Int64, p3: Int64, *, loc=None, ip=None) -> None:
    """word `lane` of the row: out[row * KP + lane], or (push) the _s1_push words to every rank's slot epoch & 1"""
    s = ("{\n.reg .b64 k, tg, lo64, hi64, off, a;\n.reg .b32 lo, hi, m, e;\n.reg .pred p, q;\n"
         f"shl.b32 e, $1, 3;\nadd.u32 e, e, $0;\nld.shared.b64 k, [e+{_RS}];\nsetp.ne.s32 p, $5, 0;\n@p bra FS3_C_PUSH;\n"
         "shl.b32 m, $2, 5;\nadd.u32 m, m, $1;\nmul.wide.u32 a, m, 8;\nadd.s64 a, a, $3;\nst.global.b64 [a], k;\n"
         "bra FS3_C_END;\nFS3_C_PUSH:\n"
         "cvt.u64.u32 tg, $4;\nshl.b64 tg, tg, 32;\nmov.b64 {lo, hi}, k;\ncvt.u64.u32 lo64, lo;\ncvt.u64.u32 hi64, hi;\n"
         "or.b64 lo64, lo64, tg;\nor.b64 hi64, hi64, tg;\n"
         "setp.ne.s32 q, $6, 0;\nneg.s32 e, $1;\nadd.s32 e, e, 31;\nselp.b32 e, e, $1, q;\nshl.b32 m, $2, 5;\nadd.u32 m, m, e;\n"
         "and.b32 e, $4, 1;\nmul.lo.u32 e, e, $8;\nadd.u32 e, e, $7;\nmul.lo.u32 e, e, $9;\nshl.b32 m, m, 1;\n"
         "add.u32 e, e, m;\nmul.wide.u32 off, e, 8;\n"
         "add.s64 a, off, $10;\nst.global.v2.b64 [a], {lo64, hi64};\n")
    for r in (1, 2, 3):
        s += f"setp.gt.s32 q, $8, {r};\nadd.s64 a, off, ${10 + r};\n@q st.global.v2.b64 [a], {{lo64, hi64}};\n"
    s += "FS3_C_END:\n}\n"
    ops = [sm, lane, row, out, epoch, push, rev, rank, nr, words, p0, p1, p2, p3]
    _asm(None, [_a(o, loc, ip) for o in ops], s, "r,r,r,l,r,r,r,r,r,r,l,l,l,l", loc, ip)


@cute.kernel
def _fs_kernel(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
               p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
               words: Int32):
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    sm = cute.arch.alloc_smem(Int64, _END // 8, alignment=16).toint()
    epoch = _ld_epoch(state, push)
    _bucket_phase(bk + Int64(row) * Int64(NBP * 8), nbr, sm, lane)
    _column_phase(x + Int64(row) * Int64(ld) * Int64(2), S, start, sm, lane)
    _emit(sm, lane, row, out, epoch, push, rev, rank, nr, words, p0, p1, p2, p3)


@cute.jit
def _fs_launch(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
               p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
               words: Int32, rows: Int32, stream: cuda.CUstream):
    _fs_kernel(x, ld, S, start, bk, nbr, out, state, p0, p1, p2, p3, push, rev, rank, nr, words).launch(
        grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)


@cute.kernel
def _fsp_kernel(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
                p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
                words: Int32):
    # TSEL5 PDL (SGLANG_TSEL5_PDL): _fs_kernel launched programmatic after the bucket. The epoch (written by the
    # previous step's K1) loads before the wait; the early-launched K1 bumps it only after this grid's push.
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    sm = cute.arch.alloc_smem(Int64, _END // 8, alignment=16).toint()
    epoch = _ld_epoch(state, push)
    cute.arch.griddepcontrol_wait()
    _bucket_phase(bk + Int64(row) * Int64(NBP * 8), nbr, sm, lane)
    _column_phase(x + Int64(row) * Int64(ld) * Int64(2), S, start, sm, lane)
    _emit(sm, lane, row, out, epoch, push, rev, rank, nr, words, p0, p1, p2, p3)


@cute.jit
def _fsp_launch(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
                p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
                words: Int32, rows: Int32, stream: cuda.CUstream):
    _fsp_kernel(x, ld, S, start, bk, nbr, out, state, p0, p1, p2, p3, push, rev, rank, nr, words).launch(
        grid=(rows, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True)


_FN = {}


def compile_fs(pdl=False):
    """the compiled launcher (one per process and form; every shape / push parameter is a runtime argument). The stream
    is an explicit argument (no TVM-FFI env stream: the call carries no tensor to take the caller's stream from)."""
    fn = _FN.get(bool(pdl))
    if fn is None:
        z, zi = Int64(0), Int32(0)
        fn = _FN[bool(pdl)] = cute.compile(_fsp_launch if pdl else _fs_launch, z, zi, zi, zi, z, zi, z, z, z, z, z, z,
                                           zi, zi, zi, zi, zi, zi, make_fake_stream())
    return fn


def takes(x, nranks=1):
    """FS serves bf16 rows (unit column stride, 16-byte aligned rows) of a shard with S % 8 == 0, <= 4 ranks"""
    import torch

    rows, S = x.shape
    return (x.dtype is torch.bfloat16 and x.stride(1) == 1 and x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0
            and S % 8 == 0 and 0 < rows and nranks <= 4)


def launch(x, start, bk, nbr, out, push=None, peers=None, pdl=False):
    """FS for x [rows, S] (takes(x)) with bucket keys bk ([rows, NBP] int64, _t1_bucket_kernel's) into out
    [rows, KP] int64, or (push = KeyGather) into every rank's exchange slot; peers = push's buffer base addresses"""
    import torch

    rows, S = x.shape
    fn = compile_fs(pdl)
    if push is None:
        pa, state, flags = (0, 0, 0, 0), 0, (0, 0, 0, 1, 0)
    else:
        pa = tuple(int(p) for p in peers) + (0,) * (4 - len(peers))
        state = push.state.data_ptr()
        flags = (1, int(push.nranks > 1 and push.rank % 2 == 0), push.rank, push.nranks, push.words)
    a = [x.data_ptr(), x.stride(0), S, start, bk.data_ptr(), nbr, out.data_ptr(), state, *pa, *flags, rows]
    fn(*a, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
