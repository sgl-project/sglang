"""Exact MXFP4 (e2m1 + ue8m0 per 32) weight decode from raw bytes, for SM80.

Two decoders with the same values. ``load_fp4_block`` gives float32 with integer
ops only: an e2m1 code's three magnitude bits placed at fp16 bits [11:9], with
its sign at bit 15, are exactly ``value * 2**-14``, subnormals (0 and 0.5)
included, and the ``2**14`` is folded into the power-of-two scale.
``fp4_bf16`` gives BF16 with packed PTX: about half the instructions, but it
needs every ue8m0 scale code to be at most 128 (``fp4_scales_fit``).
"""

import torch
import triton
import triton.language as tl


def fp4_scales_fit(scales: torch.Tensor) -> bool:
    """Whether ``fp4_bf16`` applies: every ue8m0 code at most 128 (syncs)."""
    return bool((scales.view(torch.uint8) <= 128).all())


@triton.jit
def fp4_codes(
    s_ptr,
    scale_base,
    row,
    row_ok,
    first_k,
    width,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """The ue8m0 codes of rows x columns [first_k, first_k + COLS), int32
    [ROWS, COLS // 32]; ``width`` is the row length in values."""
    return tl.load(
        s_ptr
        + scale_base
        + (
            row[:, None] * (width // 32)
            + (first_k // 32 + tl.arange(0, COLS // 32))[None, :]
        ).to(tl.int64),
        mask=row_ok[:, None],
        other=127,
    ).to(tl.int32)


@triton.jit
def fp4_bytes(
    w_ptr,
    base,
    row,
    row_ok,
    first_k,
    width,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """The packed e2m1 bytes of the same block, [ROWS, COLS // 2]; the low
    nibble is the even element."""
    return tl.load(
        w_ptr
        + base
        + (
            row[:, None] * (width // 2)
            + (first_k // 2 + tl.arange(0, COLS // 2))[None, :]
        ).to(tl.int64),
        mask=row_ok[:, None],
        other=0,
    )


@triton.jit
def load_fp4_block(
    w_ptr,
    s_ptr,
    base,
    scale_base,
    row,
    row_ok,
    first_k,
    width,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Decoded float32 [ROWS, COLS], exact for every byte and scale code."""
    byte = fp4_bytes(w_ptr, base, row, row_ok, first_k, width, ROWS, COLS).to(tl.int32)
    code = fp4_codes(s_ptr, scale_base, row, row_ok, first_k, width, ROWS, COLS)
    # ue8m0 code c is 2**(c - 127); times 2**14 is exponent field c + 14 (code
    # 0, 2**-127, lands on 2**-113 the same way).
    scale = ((code + 14) << 23).to(tl.float32, bitcast=True)
    low = ((byte & 7) << 9) | ((byte & 8) << 12)
    high = ((byte & 0x70) << 5) | ((byte & 0x80) << 8)
    pair = tl.join(
        low.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32),
        high.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32),
    )
    value = tl.reshape(pair, (ROWS, COLS // 32, 32)) * scale[:, :, None]
    return tl.reshape(value, (ROWS, COLS))


# Four weight bytes -> eight BF16 values: $0/$1 the low nibbles (even elements),
# $2/$3 the high ones. A code's magnitude bits at BF16 bits [8:6] and its sign at
# bit 15 are exactly value * 2**-126 (a subnormal for 0 and 0.5), so one packed
# multiply by 2**(c - 1), the scale times 2**126, gives the exact value. That needs
# c <= 128 (BF16 has no 2**128). Adding -0 keeps a zero code's sign. The bits come
# from a byte lookup: nibble n (sign s, magnitude m2 m1 m0) becomes the prmt
# selector (n & 3) | (4 | n >> 2) << 4, whose low half picks (m1 m0) << 6 from
# bytes 0-3 of {0xC0804000, 0x81800100} and whose high half picks s << 7 | m2 from
# bytes 4-7, so one prmt makes two BF16 weights.
_FP4_BF16_ASM = tl.constexpr("""
{
.reg .b32 e, o, t, sa, sb, z, tlo, thi;
mov.b32 z, 0x80008000;
mov.b32 tlo, 0xC0804000;
mov.b32 thi, 0x81800100;
prmt.b32 sa, $5, $6, 0x5410;
prmt.b32 sb, $7, $8, 0x5410;
shl.b32 t, $4, 2;
lop3.b32 t, t, 0x30303030, 0x40404040, 0xEA;
lop3.b32 e, $4, 0x03030303, t, 0xEA;
shr.b32 o, $4, 2;
lop3.b32 t, o, 0x30303030, 0x40404040, 0xEA;
shr.b32 o, $4, 4;
lop3.b32 o, o, 0x03030303, t, 0xEA;
prmt.b32 t, tlo, thi, e;
fma.rn.bf16x2 $0, t, sa, z;
shr.b32 e, e, 16;
prmt.b32 t, tlo, thi, e;
fma.rn.bf16x2 $1, t, sb, z;
prmt.b32 t, tlo, thi, o;
fma.rn.bf16x2 $2, t, sa, z;
shr.b32 o, o, 16;
prmt.b32 t, tlo, thi, o;
fma.rn.bf16x2 $3, t, sb, z;
}
""")


@triton.jit
def fp4_bf16(byte, code, ROWS: tl.constexpr, COLS: tl.constexpr):
    """``fp4_bytes`` and ``fp4_codes`` to BF16 [ROWS, COLS]: the same values as
    ``load_fp4_block(...).to(tl.bfloat16)``. Scale codes must be at most 128."""
    # BF16 bits of 2**(c - 1) (exponent field c + 126), one per byte; 16 bytes
    # share a scale.
    mult = tl.reshape(
        tl.broadcast_to(((code + 126) << 7)[:, :, None], (ROWS, COLS // 32, 16)),
        (ROWS, COLS // 2),
    )
    lo, hi = tl.inline_asm_elementwise(
        _FP4_BF16_ASM,
        "=r,=r,=r,=r,r,r,r,r,r",
        [byte, mult],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=4,
    )
    return tl.reshape(tl.join(lo, hi), (ROWS, COLS))
