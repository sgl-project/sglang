"""FP8 e4m3 (OCP ``e4m3fn``) conversion in integer ops only.

A ``.to(tl.float8e4nv)`` of an FP32 value lowers on gfx950 to ``v_cvt_pk_fp8_f32`` behind an
``s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1`` (FP16_OVFL, for the convert's saturation) that stays set for
the rest of the wave, so it changes the overflow behaviour of every later FP16 / FP8 op of the launch. This
module's conversion writes no mode bits: it rounds the FP32 bits to e4m3 with integer ops.

Only ``triton`` and ``triton.language`` are imported, so the Triton CPU interpreter can run it.
"""

import triton
import triton.language as tl


@triton.jit
def e4m3_bits(x):
    """FP32 ``x`` as e4m3fn bits (uint8): rounded to nearest even, saturated to +-448 (0x7E / 0xFE, infinities
    too), NaN to 0x7F, zero keeping its sign; subnormals (below 2**-6) in steps of 2**-9. On a BF16-rounded ``x``
    these are the bits of SGLang's ``x.clamp(-448, 448).to(torch.float8_e4m3fn)``."""
    b = x.to(tl.uint32, bitcast=True)
    sign = (b >> 31) << 7
    mag = b & 0x7FFFFFFF
    e = (mag >> 23).to(tl.int32)  # the FP32 biased exponent
    m = mag & 0x7FFFFF
    # normal e4m3 (e >= 121: |x| >= 2**-6): exponent e - 120, the mantissa's top 3 bits, RNE on the 20 below
    qn = ((e - 120) << 3) | (m >> 20).to(tl.int32)
    rn = m & 0xFFFFF
    qn += ((rn > 0x80000) | ((rn == 0x80000) & ((qn & 1) == 1))).to(tl.int32)
    # subnormal: |x| / 2**-9 = significand >> (141 - e), RNE (shifts past 25 leave 0: the significand is < 2**24)
    s = m | 0x800000
    sh = tl.maximum(tl.minimum(141 - e, 25), 1).to(tl.uint32)  # >= 1: the normal lanes too (unused there)
    qs = (s >> sh).to(tl.int32)
    rs = s & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    qs += ((rs > half) | ((rs == half) & ((qs & 1) == 1))).to(tl.int32)
    q = tl.minimum(tl.where(e >= 121, qn, qs), 0x7E)
    q = tl.where(mag > 0x7F800000, 0x7F, q)
    return (q | sign.to(tl.int32)).to(tl.uint8)
