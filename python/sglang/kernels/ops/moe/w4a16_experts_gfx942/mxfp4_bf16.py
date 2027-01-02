"""MXFP4 weights as BF16 MFMA operands on gfx942, which has no FP4 conversion.

The weights are read where the W4A16 fallback keeps them (triton_kernels' strided
layout): row-major fp4x2 bytes ``[E, N, K / 2]``, the low nibble the even K, and E8M0
scale codes ``[E, N, K / 32]``. A lane takes 16 bytes of one row: 32 K under one scale.

The codes become BF16 through byte tables: ``v_perm_b32`` reads a byte out of eight by
a selector byte, and an E2M1 magnitude is three bits. The BF16 of magnitude index
``m >= 1`` (0.5, 1, 1.5, 2, 3, 4, 6) under scale code ``s`` is ``(s << 7) + OFF[m]``,
``OFF = (-0x80, 0, 0x40, 0x80, 0xC0, 0x100, 0x140)``, and index 0 is zero. With
``s = 2 (h + 1) + p`` the high byte is ``h`` plus 0, 1 or 2 and the low byte one of
four constants, both by ``m`` and the parity ``p``. The conversion is exact for the
codes in ``SCALE_CODES`` (no subnormal, no infinity).
"""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from ._isa import CM_NT, ld_i32, ld_vec


def _i32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


# Entry m of a table is byte m % 4 of word m // 4; the index is the scale's parity.
_LO = {0: (0x40008000, 0x4000C080), 1: (0xC0800000, 0xC0804000)}
# What the high byte adds to h (entry 0, zero, apart).
_HI = {0: (0x01010000, 0x02020101), 1: (0x01010100, 0x02020202)}
# Byte selectors that interleave (lo, hi) byte vectors into two BF16.
_EVEN_BYTES = 0x05010400
_ODD_BYTES = 0x07030602


# v_perm_b32: selector bytes 0-3 take a byte of lo, 4-7 one of hi.
def perm(hi, lo, sel):
    return fx.Int32(rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


# The lane's 16 weight bytes: K ``128 step + 32 q ..`` of a row of k_bytes bytes.
def weight_load(w, row, k_bytes, q, step):
    return ld_vec(w, row * (k_bytes // 4) + 16 * step + 4 * q, 4, CM_NT)


# The same 16 bytes in AITER's preshuffled layout (shuffle_weight 16 x 16): a tile of 16
# rows x 128 K is a KiB, 32 K of all 16 rows after another, so a wave reads it in order.
def preshuffled_weight_load(w, row, k_bytes, q, step):
    tile = (row // 16) * (4 * k_bytes)
    return ld_vec(w, tile + 256 * step + 64 * q + 4 * (row % 16), 4, CM_NT)


# The row's scale codes for K ``128 step + 32 q ..`` of steps ``first .. first + n - 1``
# as (dword, bit offset of the code), from either layout. The preshuffled one
# (e8m0_shuffle) keeps 32 rows x 256 K in 64 dwords: a dword has 2 steps of 2 tiles.
def scale_codes(s, row, steps, q, first, n, preshuffled):
    if not preshuffled:
        words = ld_vec(s, row * steps + first, n, CM_NT)
        return [(words[i], q * 8) for i in range(n)]
    pair_rows = (row // 32) * (64 * ((steps + 1) // 2)) + 16 * q + row % 16
    tile = (row // 16) % 2
    pairs = range(first // 2, (first + n + 1) // 2)
    words = {h: ld_i32(s, pair_rows + 64 * h, CM_NT) for h in pairs}
    return [
        (words[st // 2], (2 * (st % 2) + tile) * 8) for st in range(first, first + n)
    ]


# The byte tables of one of those codes.
def code_tables(code):
    word, shift = code
    return tables((fx.Int32(word) >> shift) & 0xFF)


# The lane's byte tables under an E8M0 code: (lo0, lo1, hi0, hi1).
def tables(code):
    odd = (code & 1) != 0
    h = (code >> 1) - 1
    rep = h * 0x01010101
    lo = [
        odd.select(fx.Int32(_i32(_LO[1][i])), fx.Int32(_i32(_LO[0][i])))
        for i in range(2)
    ]
    add = [odd.select(fx.Int32(_HI[1][i]), fx.Int32(_HI[0][i])) for i in range(2)]
    return lo[0], lo[1], rep - h + add[0], rep + add[1]


# One fp4x2 dword (8 K) as two MFMA operands of 4 BF16: its even K, then its odd K.
def dequant(word, tab):
    lo0, lo1, hi0, hi1 = tab
    word = fx.Int32(word)
    out = []
    for codes, sign in (
        (word & 0x07070707, (word & 0x08080808) << 4),
        ((word >> 4) & 0x07070707, word & _i32(0x80808080)),
    ):
        lo = perm(lo1, lo0, codes)
        hi = perm(hi1, hi0, codes) | sign
        out.append(
            fx.Vector.from_elements(
                [perm(hi, lo, _EVEN_BYTES), perm(hi, lo, _ODD_BYTES)], fx.Int32
            )
        )
    return out


# acc plus the 16x16x16 BF16 product; a and b are 4 BF16 a lane and acc 4 f32,
# lane % 16 the row or the column and lane // 16 the 4 K.
def mfma16(a, b, acc):
    return fx.Vector(
        rocdl.mfma_f32_16x16x16bf16_1k(
            T.vec(4, T.f32),
            [a.bitcast(fx.Int16), b.bitcast(fx.Int16), acc, 0, 0, 0],
        )
    )


# One 128-K step of 16 rows x 16 columns: weight dwords wv times activations xs.
# The even and the odd K keep an accumulator each, so the MFMAs do not chain.
def step_mfma(accs, wv, tab, xs):
    for d in range(4):
        even, odd = dequant(wv[d], tab)
        x = xs[d]
        accs[0] = mfma16(even, fx.Vector.from_elements([x[0], x[1]], fx.Int32), accs[0])
        accs[1] = mfma16(odd, fx.Vector.from_elements([x[2], x[3]], fx.Int32), accs[1])
    return accs
