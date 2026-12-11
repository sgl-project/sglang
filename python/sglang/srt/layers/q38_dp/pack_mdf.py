# Vendored from TRT-LLM (tensorrt_llm/_torch/kernels/blackwell/moe_decode_front.py, dashboard image), Apache-2.0.
# L47: helpers only (lines 1-641; MoeDecodeFrontKernel and its low_m_mma_gemm import dropped).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch MoE decode front (M <= 32 tokens, 512 experts, top-10).

Router GEMM + top-k routing + trtllm-gen pre-routed tables + NVFP4 quantization of the MoE input. Outputs are
bitwise those of the low-M router GEMM + ``RouteTables``, except the row order inside an expert's block (token
order here; the expert GEMM rows are independent and the finalize gathers by expanded index).

* GEMM CTAs (``num_experts / 8``): :class:`LowMMmaGemmKernel`'s BF16 router with the same tactic, so the logits
  are bit-identical. Each also writes its logits as valid-tagged words (``0x10000 | bf16``) into a persistent
  staging buffer that must be all zero between launches.
* Router CTA (block 0): polls its token rows (``ld.volatile``) until every word carries the tag, then zeroes them.
  Keys are ``twiddled bf16 << 16 | 65535 - expert`` (ties -> smaller expert, as ``reduceTopK``); renormalization
  copies the Triton route kernel's arithmetic (FTZ libdevice ``expf``, its summation tree, ``div.rn.ftz``).
* Quant CTAs: NVFP4 quantization of x (linear scale layout), ``fp4_quantize`` arithmetic.

PDL: before ``griddepcontrol.wait`` only static data (router weights, global scale) is read and nothing global
is written; every CTA triggers after a CTA barrier that follows its last global access. Above 32 tokens use
:mod:`moe_route_front`.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:  # older CuTe DSL
    from cutlass.utils import SmemAllocator as _SmemAllocator


def _asm(
    res, operands, text: str, constraints: str, side_effects: bool = True, *, loc=None, ip=None
):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc=None, ip=None):
    return x.ir_value(loc=loc, ip=ip)


def _i32(x, loc=None, ip=None):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc=None, ip=None):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _struct(n: int):
    return llvm.StructType.get_literal([T.i32()] * n)


def _unpack(out, n: int, loc=None, ip=None):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(n))


# PDL ops clobber memory so no memory access moves across them.
@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _ld_v4(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct(4),
        [_i64(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 4, loc, ip)


@dsl_user_op
def _ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_b32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(value, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_b16(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(value, loc, ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u8(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(value, loc, ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.u8 [$0], h;\n\t}",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(w0, loc, ip), _i32(w1, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _smem_addr(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _ld_shared(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared(addr: Int32, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(value, loc, ip)],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_or_shared(addr: Int32, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(value, loc, ip)],
        "red.shared.or.b32 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _redux_max_u32(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_u32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(a, loc, ip), _i32(b, loc, ip)],
            "max.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sel_eq(x: Int32, y: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """``a if x == y else b``."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip), _i32(y, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.eq.b32 p, $1, $2;\n\tselp.b32 $0, $3, $4, p;\n\t}",
            "=r,r,r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sel_eq_f(x: Int32, y: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """``a if x == y else b`` (FP32 operands)."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(x, loc, ip), _i32(y, loc, ip), _f32(a, loc, ip), _f32(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.eq.b32 p, $1, $2;\n\tselp.f32 $0, $3, $4, p;\n\t}",
            "=f,r,r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sel_lt(x: Int32, y: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """``a if x < y else b`` (unsigned compare: a negative x is never below y)."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip), _i32(y, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
            "{\n\t.reg .pred p;\n\tsetp.lt.u32 p, $1, $2;\n\tselp.b32 $0, $3, $4, p;\n\t}",
            "=r,r,r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_i32(x, loc, ip)], "popc.b32 $0, $1;", "=r,r", False, loc=loc, ip=ip)
    )


@dsl_user_op
def _bit(t: Int32, *, loc=None, ip=None) -> Int32:
    """``1 << t`` (t in [0, 31])."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(t, loc, ip)],
            "{\n\t.reg .b32 one;\n\tmov.b32 one, 1;\n\tshl.b32 $0, one, $1;\n\t}",
            "=r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _below(t: Int32, *, loc=None, ip=None) -> Int32:
    """``(1 << t) - 1`` as a bit mask (t in [0, 31]): the tokens before t."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(t, loc, ip)],
            "{\n\t.reg .b32 a;\n\tmov.b32 a, 0xffffffff;\n\tshl.b32 a, a, $1;\n\t"
            "not.b32 $0, a;\n\t}",
            "=r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scan_add(x: Int32, delta: int, *, loc=None, ip=None) -> Int32:
    """One step of a warp inclusive scan: ``x + x[lane - delta]`` for lanes >= delta, else ``x``."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip)],
            "{\n\t.reg .b32 y;\n\t.reg .pred p;\n\t"
            f"shfl.sync.up.b32 y|p, $1, {delta}, 0, 0xffffffff;\n\t"
            "@p add.s32 y, y, $1;\n\t@!p mov.b32 y, $1;\n\tmov.b32 $0, y;\n\t}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


# Routing arithmetic: bitwise that of the Triton route kernel.
@dsl_user_op
def _key_val(key: Int32, *, loc=None, ip=None) -> Float32:
    """The FP32 value of a key's BF16 logit (inverse twiddle)."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(key, loc, ip)],
            "{\n\t.reg .b32 tw, m;\n\t.reg .pred p;\n\tshr.u32 tw, $1, 16;\n\t"
            "and.b32 m, tw, 32768;\n\tsetp.ne.u32 p, m, 0;\n\tselp.b32 m, 32768, 65535, p;\n\t"
            "xor.b32 tw, tw, m;\n\tshl.b32 tw, tw, 16;\n\tmov.b32 $0, tw;\n\t}",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _exp_tr(x: Float32, *, loc=None, ip=None) -> Float32:
    """libdevice ``__nv_expf`` with FTZ, as Triton compiles ``libdevice.exp`` (route kernel PTX)."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "{\n\t.reg .b32 t, j, k, r, e, s, c0, c1, c2, c3, c4, c5, c6;\n\t"
            "mov.b32 c0, 0f3BBB989D;\n\tmov.b32 c1, 0f3F000000;\n\t"
            "mov.b32 c2, 0f437C0000;\n\tmov.b32 c3, 0f4B400001;\n\t"
            "mov.b32 c4, 0fCB40007F;\n\tmov.b32 c5, 0f3FB8AA3B;\n\tmov.b32 c6, 0f32A57060;\n\t"
            "fma.rn.ftz.f32 t, $1, c0, c1;\n\t"
            "cvt.ftz.sat.f32.f32 t, t;\n\t"
            "fma.rm.ftz.f32 j, t, c2, c3;\n\t"
            "add.f32 k, j, c4;\n\t"
            "neg.f32 k, k;\n\t"
            "fma.rn.ftz.f32 r, $1, c5, k;\n\t"
            "fma.rn.ftz.f32 r, $1, c6, r;\n\t"
            "shl.b32 s, j, 23;\n\t"
            "ex2.approx.ftz.f32 e, r;\n\t"
            "mul.f32 $0, e, s;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sub(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "sub.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "add.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_bf16(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    """BF16 bits of ``a / b`` (``div.rn.ftz.f32``, then round to nearest even)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "{\n\t.reg .b32 q;\n\t.reg .b16 h;\n\tdiv.rn.ftz.f32 q, $1, $2;\n\t"
            "cvt.rn.bf16.f32 h, q;\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nvfp4_block(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    gs: Float32,
    *,
    loc=None,
    ip=None,
):
    """NVFP4 quantization of one 16-element BF16 block (element 2i in the low half of word i): the 8 packed
    E2M1 bytes as two words (byte j = elements 2j | 2j + 1 << 4) and the E4M3 scale byte. Arithmetic of
    ``_nvfp4_quant_row`` (route kernel PTX): vmax = max |x|, sf = e4m3(gs * (vmax * rcp(6))),
    scale = rcp(f32(sf) * rcp(gs)) (0 if vmax == 0), cvt.rn.satfinite.e2m1x2(x * scale)."""
    unpack = []
    for i in range(8):
        unpack.append(f"shl.b32 f{2 * i}, ${3 + i}, 16;")
        unpack.append(f"and.b32 f{2 * i + 1}, ${3 + i}, 0xffff0000;")
    amax = ["abs.f32 m, f0;"]
    for j in range(1, 16):
        amax.append(f"abs.f32 a, f{j};")
        amax.append("max.f32 m, m, a;")
    pack = []
    for j in range(8):
        word = "u" if j < 4 else "v"
        pack.append(f"mul.f32 y0, osc, f{2 * j};")
        pack.append(f"mul.f32 y1, osc, f{2 * j + 1};")
        pack.append("cvt.rn.satfinite.e2m1x2.f32 q, y1, y0;")
        pack.append("cvt.u16.u8 hq, q;")
        pack.append("cvt.u32.u16 c, hq;")
        if j % 4 == 0:
            pack.append(f"mov.b32 {word}, c;")
        else:
            pack.append(f"shl.b32 c, c, {8 * (j % 4)};")
            pack.append(f"or.b32 {word}, {word}, c;")
    text = "\n\t".join(
        [
            "{",
            ".reg .b32 " + ", ".join(f"f{j}" for j in range(16)) + ";",
            ".reg .b32 a, m, t, s, r6, rg, sff, osc, y0, y1, c, u, v, sfw;",
            ".reg .b16 sfh, h0, h1, hq;",
            ".reg .b8 q;",
            ".reg .pred nz;",
        ]
        + unpack
        + amax
        + [
            "mov.b32 r6, 0f40C00000;",
            "rcp.approx.ftz.f32 r6, r6;",
            "mul.f32 t, r6, m;",
            "mul.f32 s, t, $11;",
            "cvt.rn.satfinite.e4m3x2.f32 sfh, 0f00000000, s;",
            "cvt.rn.f16x2.e4m3x2 sfw, sfh;",
            "mov.b32 {h0, h1}, sfw;",
            "cvt.f32.f16 sff, h0;",
            "rcp.approx.ftz.f32 rg, $11;",
            "mul.f32 t, rg, sff;",
            "rcp.approx.ftz.f32 osc, t;",
            "setp.neu.f32 nz, m, 0f00000000;",
            "selp.f32 osc, osc, 0f00000000, nz;",
        ]
        + pack
        + ["mov.b32 $0, u;", "mov.b32 $1, v;", "cvt.u32.u16 c, sfh;", "and.b32 $2, c, 255;", "}"]
    )
    out = _asm(
        _struct(3),
        [_i32(w, loc, ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)] + [_f32(gs, loc, ip)],
        text,
        "=r,=r,=r,r,r,r,r,r,r,r,r,f",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 3, loc, ip)


@dsl_user_op
def _min_u32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(a, loc, ip), _i32(b, loc, ip)],
            "min.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _key1(word: Int32, idx: Int32, *, loc=None, ip=None) -> Int32:
    """Top-k key of the BF16 logit in the low half of ``word`` (expert ``idx``): ``twiddle(bits) << 16 |
    (65535 - expert)``, unsigned order = value order, ties -> smaller expert. twiddle: negative -> bits ^ 0xFFFF,
    else bits | 0x8000."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(word, loc, ip), _i32(idx, loc, ip)],
            "{\n\t.reg .b32 bv, t, m;\n\t.reg .pred p;\n\t"
            "and.b32 bv, $1, 65535;\n\t"
            "and.b32 t, bv, 32768;\n\tsetp.ne.u32 p, t, 0;\n\tselp.b32 m, 65535, 32768, p;\n\t"
            "xor.b32 bv, bv, m;\n\tshl.b32 bv, bv, 16;\n\t"
            "mov.b32 t, 65535;\n\tsub.u32 t, t, $2;\n\tor.b32 $0, bv, t;\n\t}",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_all_bit16(x: Int32, *, loc=None, ip=None) -> Int32:
    """1 if bit 16 of ``x`` is set in every lane of the warp, else 0."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(x, loc, ip)],
            "{\n\t.reg .b32 a;\n\t.reg .pred p, q;\n\tand.b32 a, $1, 65536;\n\tsetp.ne.u32 p, a, 0;\n\t"
            "vote.sync.all.pred q, p, 0xffffffff;\n\tselp.u32 $0, 1, 0, q;\n\t}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_volatile_v4(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct(4),
        [_i64(addr, loc, ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 4, loc, ip)


@dsl_user_op
def _st_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip)] + [_i32(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tagged_bf16(x: Float32, *, loc=None, ip=None) -> Int32:
    """Staging word of a logit: ``0x10000 | bf16_rn(x)`` (bit 16 = written in this launch)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(x, loc, ip)],
            "{\n\t.reg .b16 h;\n\t.reg .b32 w;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 w, h;\n\t"
            "or.b32 $0, w, 65536;\n\t}",
            "=r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


def _bitonic_pairs(n: int):
    """Compare-exchange stages of a descending bitonic sort of n (power of two) values: (i, j, i_gets_max)."""
    pairs = []
    k = 2
    while k <= n:
        j = k // 2
        while j > 0:
            for i in range(n):
                partner = i ^ j
                if partner > i:
                    pairs.append((i, partner, (i & k) == 0))
            j //= 2
        k *= 2
    return pairs


_SORT16 = _bitonic_pairs(16)


def max_num_tiles(num_tokens: int, top_k: int, num_local_experts: int, tile: int) -> int:
    """Mirror of getMaxNumCgasInBatchDim (trtllmGen blockScaleMoe runner.h)."""
    remaining = num_tokens * top_k
    filled = min(num_local_experts, remaining)
    remaining -= filled
    tiles = filled
    if remaining > 0:
        tiles += remaining // tile
    return tiles


