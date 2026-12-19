# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's vllm/models/minimax_m3/nvidia/specialized_decode/attention/ptx.py.
"""PTX building blocks of the low-batch sparse attention kernels.

An NVFP4 page decodes the way the MSA-v1 Q8KV4 kernels read it: an E2M1 code
times its E4M3 block scale, rounded to E4M3 (saturating), four codes an
instruction (QMUL4, ``mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4``; SM100, SM103).

The warp MMA is ``mma.sync`` m16n8k16 on F16 operands (every E4M3 value is
exact in F16) with FP32 accumulation. With ``g = lane // 4``, ``t = lane % 4``:
an A register holds row ``g`` (or ``g + 8``), columns ``2t, 2t + 1`` (or
``8 + 2t ..``); a B register holds column ``g``, rows ``2t, 2t + 1`` (or
``8 + 2t ..``); the accumulator holds rows ``g`` and ``g + 8``, columns ``2t``
and ``2t + 1``.

Loads of memory an earlier kernel wrote are marked side-effecting so the
compiler keeps them behind the grid dependency wait.
"""

from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(result, operands, text, constraints, loc, ip, side_effects=False):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ir(value, loc, ip):
    return value.ir_value(loc=loc, ip=ip)


def _tuple_of(ty, count):
    return llvm.StructType.get_literal([ty] * count)


def _fields(result, ty, count, loc, ip):
    return [llvm.extractvalue(ty, result, [i], loc=loc, ip=ip) for i in range(count)]


def _load(space, address, vector, wrap, loc, ip, cache=""):
    """``ld.<space>[.cg].v<vector>`` of 32-bit words, as ``wrap`` values."""
    is_float = wrap is Float32
    ty = T.f32() if is_float else T.i32()
    kind = "f32" if is_float else "b32"
    reg = "=f" if is_float else "=r"
    where = "l" if space == "global" else "r"
    if vector == 1:
        text = f"ld.{space}{cache}.{kind} $0, [$1];"
        return wrap(_asm(ty, [address], text, f"{reg},{where}", loc, ip, True))
    outs = ", ".join(f"${i}" for i in range(vector))
    text = f"ld.{space}{cache}.v{vector}.{kind} {{{outs}}}, [${vector}];"
    res = _asm(
        _tuple_of(ty, vector),
        [address],
        text,
        ",".join([reg] * vector + [where]),
        loc,
        ip,
        True,
    )
    return [wrap(w) for w in _fields(res, ty, vector, loc, ip)]


# ---------------------------------------------------------------------------
# Global memory
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_u32(address: Int64, *, loc=None, ip=None) -> Uint32:
    return _load("global", _ir(Int64(address), loc, ip), 1, Uint32, loc, ip)


@dsl_user_op
def ld_s32(address: Int64, *, loc=None, ip=None) -> Int32:
    return _load("global", _ir(Int64(address), loc, ip), 1, Int32, loc, ip)


@dsl_user_op
def ld_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    return _load("global", _ir(Int64(address), loc, ip), 1, Float32, loc, ip)


@dsl_user_op
def ld_u32x2(address: Int64, *, loc=None, ip=None):
    return _load("global", _ir(Int64(address), loc, ip), 2, Uint32, loc, ip)


@dsl_user_op
def ld_s32x2(address: Int64, *, loc=None, ip=None):
    return _load("global", _ir(Int64(address), loc, ip), 2, Int32, loc, ip)


@dsl_user_op
def ld_u32x4(address: Int64, *, loc=None, ip=None):
    return _load("global", _ir(Int64(address), loc, ip), 4, Uint32, loc, ip)


@dsl_user_op
def ld_cg_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    """A float other CTAs of this grid wrote (read from L2)."""
    return _load("global", _ir(Int64(address), loc, ip), 1, Float32, loc, ip, ".cg")


@dsl_user_op
def ld_cg_f32x4(address: Int64, *, loc=None, ip=None):
    return _load("global", _ir(Int64(address), loc, ip), 4, Float32, loc, ip, ".cg")


@dsl_user_op
def ld_u16(address: Int64, *, loc=None, ip=None) -> Uint32:
    text = "ld.global.u16 $0, [$1];"
    return Uint32(
        _asm(T.i32(), [_ir(Int64(address), loc, ip)], text, "=r,l", loc, ip, True)
    )


@dsl_user_op
def ld_u8x4_every8(address: Int64, *, loc=None, ip=None) -> Uint32:
    """The bytes at ``address``, ``+ 8``, ``+ 16`` and ``+ 24`` as one word
    (lowest address in the low byte): one dim group's E4M3 scale of four
    consecutive tokens in the linear ``[token, 8]`` scale layout."""
    text = (
        "{\n.reg .b32 b0, b1, b2, b3;\n"
        "ld.global.u8 b0, [$1];\nld.global.u8 b1, [$1+8];\n"
        "ld.global.u8 b2, [$1+16];\nld.global.u8 b3, [$1+24];\n"
        "shl.b32 b1, b1, 8;\nshl.b32 b2, b2, 16;\nshl.b32 b3, b3, 24;\n"
        "or.b32 b0, b0, b1;\nor.b32 b2, b2, b3;\nor.b32 $0, b0, b2;\n}"
    )
    return Uint32(
        _asm(T.i32(), [_ir(Int64(address), loc, ip)], text, "=r,l", loc, ip, True)
    )


@dsl_user_op
def ld_f32_s32(address: Int64, *, loc=None, ip=None):
    """A float and an int32 stored side by side."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [_ir(Int64(address), loc, ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=f,=r,l",
        loc,
        ip,
        True,
    )
    value = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    other = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Float32(value), Int32(other)


@dsl_user_op
def st_f32_s32(address: Int64, value: Float32, other: Int32, *, loc=None, ip=None):
    operands = [_ir(Int64(address), loc, ip), _ir(Float32(value), loc, ip)]
    operands.append(_ir(Int32(other), loc, ip))
    _asm(None, operands, "st.global.v2.b32 [$0], {$1, $2};", "l,f,r", loc, ip, True)


@dsl_user_op
def st_s32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip), _ir(Int32(value), loc, ip)]
    _asm(None, operands, "st.global.b32 [$0], $1;", "l,r", loc, ip, True)


@dsl_user_op
def st_u32(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip), _ir(Uint32(value), loc, ip)]
    _asm(None, operands, "st.global.b32 [$0], $1;", "l,r", loc, ip, True)


@dsl_user_op
def st_s32x2(address: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip), _ir(Int32(a), loc, ip)]
    operands.append(_ir(Int32(b), loc, ip))
    _asm(None, operands, "st.global.v2.b32 [$0], {$1, $2};", "l,r,r", loc, ip, True)


@dsl_user_op
def st_u8(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip), _ir(Uint32(value), loc, ip)]
    text = "{\n.reg .b16 b;\ncvt.u16.u32 b, $1;\nst.global.u8 [$0], b;\n}"
    _asm(None, operands, text, "l,r", loc, ip, True)


@dsl_user_op
def st_f32(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip), _ir(Float32(value), loc, ip)]
    _asm(None, operands, "st.global.f32 [$0], $1;", "l,f", loc, ip, True)


@dsl_user_op
def st_f32x4(address: Int64, a, b, c, d, *, loc=None, ip=None) -> None:
    operands = [_ir(Int64(address), loc, ip)]
    operands += [_ir(Float32(x), loc, ip) for x in (a, b, c, d)]
    text = "st.global.v4.f32 [$0], {$1, $2, $3, $4};"
    _asm(None, operands, text, "l,f,f,f,f", loc, ip, True)


@dsl_user_op
def arrive_count(address: Int64, *, loc=None, ip=None) -> Int32:
    """Add 1 to the int32 at ``address`` (acquire-release, GPU scope);
    returns the old value."""
    text = "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;"
    return Int32(
        _asm(T.i32(), [_ir(Int64(address), loc, ip)], text, "=r,l", loc, ip, True)
    )


# ---------------------------------------------------------------------------
# TMA unit
# ---------------------------------------------------------------------------


@dsl_user_op
def bulk_copy(
    smem: Int32, address: Int64, size: Int32, mbar: Int32, *, loc=None, ip=None
):
    """Copy ``size`` bytes (a multiple of 16) from global to shared memory,
    completing on the shared memory barrier ``mbar``."""
    text = (
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];"
    )
    operands = [_ir(Int32(smem), loc, ip), _ir(Int64(address), loc, ip)]
    operands += [_ir(Int32(size), loc, ip), _ir(Int32(mbar), loc, ip)]
    _asm(None, operands, text, "r,l,r,r", loc, ip, True)


@dsl_user_op
def prefetch_l2(address: Int64, size: Int32, *, loc=None, ip=None):
    """Prefetch ``size`` bytes (a multiple of 16) into L2."""
    operands = [_ir(Int64(address), loc, ip), _ir(Int32(size), loc, ip)]
    text = "cp.async.bulk.prefetch.L2.global [$0], $1;"
    _asm(None, operands, text, "l,r", loc, ip, True)


# ---------------------------------------------------------------------------
# Shared memory
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_shared_u32(smem: Int32, *, loc=None, ip=None) -> Uint32:
    return _load("shared", _ir(Int32(smem), loc, ip), 1, Uint32, loc, ip)


@dsl_user_op
def ld_shared_u32x4(smem: Int32, *, loc=None, ip=None):
    return _load("shared", _ir(Int32(smem), loc, ip), 4, Uint32, loc, ip)


@dsl_user_op
def ld_shared_f32x4(smem: Int32, *, loc=None, ip=None):
    return _load("shared", _ir(Int32(smem), loc, ip), 4, Float32, loc, ip)


@dsl_user_op
def st_shared_f32(smem: Int32, value: Float32, *, loc=None, ip=None) -> None:
    operands = [_ir(Int32(smem), loc, ip), _ir(Float32(value), loc, ip)]
    _asm(None, operands, "st.shared.f32 [$0], $1;", "r,f", loc, ip, True)


@dsl_user_op
def st_shared_f32x4(smem: Int32, a, b, c, d, *, loc=None, ip=None) -> None:
    operands = [_ir(Int32(smem), loc, ip)]
    operands += [_ir(Float32(x), loc, ip) for x in (a, b, c, d)]
    text = "st.shared.v4.f32 [$0], {$1, $2, $3, $4};"
    _asm(None, operands, text, "r,f,f,f,f", loc, ip, True)


@dsl_user_op
def atom_add_shared(smem: Int32, value: Int32, *, loc=None, ip=None) -> Int32:
    """Add ``value`` to the int32 at shared address ``smem``; returns the old
    value."""
    operands = [_ir(Int32(smem), loc, ip), _ir(Int32(value), loc, ip)]
    text = "atom.shared.add.u32 $0, [$1], $2;"
    return Int32(_asm(T.i32(), operands, text, "=r,r,r", loc, ip, True))


# ---------------------------------------------------------------------------
# Conversions, ranking, MMA
# ---------------------------------------------------------------------------


@dsl_user_op
def prmt(a: Uint32, b: Uint32, selector: int, *, loc=None, ip=None) -> Uint32:
    operands = [_ir(Uint32(a), loc, ip), _ir(Uint32(b), loc, ip)]
    text = f"prmt.b32 $0, $1, $2, {selector:#x};"
    return Uint32(_asm(T.i32(), operands, text, "=r,r,r", loc, ip))


def scales_x4(scales: Uint32, count: int):
    """The first ``count`` E4M3 bytes of ``scales``, each repeated four times
    (QMUL4's scale operand)."""
    return [prmt(scales, Uint32(0), 0x1111 * i) for i in range(count)]


@dsl_user_op
def nvfp4_f16x8(code: Uint32, scale: Uint32, *, loc=None, ip=None):
    """Eight E2M1 codes times the E4M3 ``scale`` (one byte repeated four
    times), each rounded to E4M3 (QMUL4), as four F16 pairs (codes 2i and
    2i + 1 in word i)."""
    text = (
        "{\n.reg .b16 lo, hi, a0, a1, b0, b1;\n.reg .b32 a, b;\n"
        "mov.b32 {lo, hi}, $4;\n"
        "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 a, lo, $5;\n"
        "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 b, hi, $5;\n"
        "mov.b32 {a0, a1}, a;\nmov.b32 {b0, b1}, b;\n"
        "cvt.rn.f16x2.e4m3x2 $0, a0;\ncvt.rn.f16x2.e4m3x2 $1, a1;\n"
        "cvt.rn.f16x2.e4m3x2 $2, b0;\ncvt.rn.f16x2.e4m3x2 $3, b1;\n}"
    )
    operands = [_ir(Uint32(code), loc, ip), _ir(Uint32(scale), loc, ip)]
    res = _asm(_tuple_of(T.i32(), 4), operands, text, "=r,=r,=r,=r,r,r", loc, ip)
    return [Uint32(w) for w in _fields(res, T.i32(), 4, loc, ip)]


@dsl_user_op
def e4m3x4_f16(word: Uint32, *, loc=None, ip=None):
    """Four E4M3 bytes as two F16 pairs (bytes 0-1, then 2-3)."""
    text = (
        "{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, $2;\n"
        "cvt.rn.f16x2.e4m3x2 $0, lo;\ncvt.rn.f16x2.e4m3x2 $1, hi;\n}"
    )
    res = _asm(
        _tuple_of(T.i32(), 2), [_ir(Uint32(word), loc, ip)], text, "=r,=r,r", loc, ip
    )
    return [Uint32(w) for w in _fields(res, T.i32(), 2, loc, ip)]


@dsl_user_op
def e4m3_byte(value: Float32, *, loc=None, ip=None) -> Uint32:
    """``value`` as an E4M3 byte (round to nearest, saturating)."""
    text = (
        "{\n.reg .b16 b;\ncvt.rn.satfinite.e4m3x2.f32 b, 0f00000000, $1;\n"
        "cvt.u32.u16 $0, b;\nand.b32 $0, $0, 255;\n}"
    )
    return Uint32(_asm(T.i32(), [_ir(Float32(value), loc, ip)], text, "=r,f", loc, ip))


@dsl_user_op
def block_scale(amax: Float32, *, loc=None, ip=None) -> Uint32:
    """The MXFP8 block scale of a block whose largest magnitude is ``amax``:
    UE8M0 of amax / 448, rounded up (0 for a zero block)."""
    text = (
        "{\n.reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n"
        ".reg .u32 bits, exp_biased, mantissa, bump, result;\n"
        ".reg .f32 value;\nmul.f32 value, $1, 0f3B124925;\n"
        "setp.le.f32 p_zero, value, 0f00000000;\n"
        "mov.b32 bits, value;\nshr.b32 exp_biased, bits, 23;\n"
        "and.b32 exp_biased, exp_biased, 255;\n"
        "and.b32 mantissa, bits, 0x7FFFFF;\n"
        "setp.ne.u32 p_has_mant, mantissa, 0;\nselp.u32 bump, 1, 0, p_has_mant;\n"
        "setp.eq.u32 p_exp_zero, exp_biased, 0;\n"
        "setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
        "and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n"
        "@p_tiny_sub mov.u32 bump, 0;\nadd.u32 result, exp_biased, bump;\n"
        "setp.gt.u32 p_ovf, result, 254;\nselp.u32 result, 254, result, p_ovf;\n"
        "selp.u32 $0, 0, result, p_zero;\n}"
    )
    return Uint32(_asm(T.i32(), [_ir(Float32(amax), loc, ip)], text, "=r,f", loc, ip))


@dsl_user_op
def inverse_scale(code: Uint32, *, loc=None, ip=None) -> Float32:
    """2^(127 - code), or 0 for code 0."""
    text = (
        "{\n.reg .s32 new_exp;\n.reg .b32 float_bits;\n.reg .pred p_zero;\n"
        "setp.eq.u32 p_zero, $1, 0;\nsub.s32 new_exp, 254, $1;\n"
        "max.s32 new_exp, new_exp, 0;\nshl.b32 float_bits, new_exp, 23;\n"
        "mov.b32 $0, float_bits;\n@p_zero mov.b32 $0, 0;\n}"
    )
    return Float32(_asm(T.f32(), [_ir(Uint32(code), loc, ip)], text, "=f,r", loc, ip))


@dsl_user_op
def f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    operands = [_ir(Float32(lo), loc, ip), _ir(Float32(hi), loc, ip)]
    text = "cvt.rn.f16x2.f32 $0, $2, $1;"
    return Uint32(_asm(T.i32(), operands, text, "=r,f,f", loc, ip))


@dsl_user_op
def ranks_before(
    v: Float32, j: Int32, other_v: Float32, other_j: Int32, *, loc=None, ip=None
) -> Int32:
    """1 when (``other_v``, ``other_j``) ranks before (``v``, ``j``) (by
    value, ties to the lower index), else 0; branch-free."""
    text = (
        "{\n.reg .pred p, e, q;\nsetp.gt.f32 p, $3, $1;\nsetp.eq.f32 e, $3, $1;\n"
        "setp.lt.s32 q, $4, $2;\nand.pred q, q, e;\nor.pred p, p, q;\n"
        "selp.u32 $0, 1, 0, p;\n}"
    )
    operands = [_ir(Float32(v), loc, ip), _ir(Int32(j), loc, ip)]
    operands += [_ir(Float32(other_v), loc, ip), _ir(Int32(other_j), loc, ip)]
    return Int32(_asm(T.i32(), operands, text, "=r,f,r,f,r", loc, ip))


@dsl_user_op
def mma_f16(a, b, c, *, loc=None, ip=None):
    """D = A B + C, m16n8k16, F16 operands, FP32 accumulators."""
    operands = [_ir(Uint32(x), loc, ip) for x in (*a, *b)]
    operands += [_ir(Float32(x), loc, ip) for x in c]
    text = (
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, "
        "{$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};"
    )
    res = _asm(
        _tuple_of(T.f32(), 4),
        operands,
        text,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return [Float32(x) for x in _fields(res, T.f32(), 4, loc, ip)]


@dsl_user_op
def st_peer_f32(
    smem: Int32, mbar: Int32, peer: Int32, value: Float32, *, loc=None, ip=None
) -> None:
    """Store ``value`` at shared address ``smem`` of cluster CTA ``peer`` (the
    same offset as a local address), completing 4 bytes on that CTA's
    mbarrier at ``mbar``."""
    text = (
        "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, $0, $2;\n"
        "mapa.shared::cluster.u32 rb, $1, $2;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rb];\n}"
    )
    operands = [_ir(Int32(x), loc, ip) for x in (smem, mbar, peer)]
    operands.append(_ir(Float32(value), loc, ip))
    _asm(None, operands, text, "r,r,r,f", loc, ip, True)


@dsl_user_op
def st_peer_s32(
    smem: Int32, mbar: Int32, peer: Int32, value: Int32, *, loc=None, ip=None
) -> None:
    """``st_peer_f32`` of an int32."""
    text = (
        "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, $0, $2;\n"
        "mapa.shared::cluster.u32 rb, $1, $2;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rb];\n}"
    )
    operands = [_ir(Int32(x), loc, ip) for x in (smem, mbar, peer, value)]
    _asm(None, operands, text, "r,r,r,r", loc, ip, True)
