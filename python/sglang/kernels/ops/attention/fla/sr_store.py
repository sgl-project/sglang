"""Stochastic-rounding (SR) store helpers for the GDN Triton kernels.

Conventions (fixed, so the rounding is reproducible):
  * bf16: y = (bits >> 16) + (r < (bits & 0xFFFF)), r in [0, 2^16). Finite overflow saturates to +-bf16 max.
  * fp16: exact 24-bit rule incl. subnormals, k in [0, 2^24): |x| >= 2^-14 rounds up iff (k >> 11) < low13(bits);
    |x| < 2^-14 rounds q = |x| 2^24 = n + f up iff k 2^-24 < f (exact in fp32). Finite |x| > 65504 -> +-65504.
  * Random bits: tl.philox(key64, c0, c1, c2, c3, ROUNDS) with key64 = (request key << 32) | server seed,
    c0 = element group (e >> 3 for bf16, e >> 2 for fp16), c1 = token position, c2 = layer id, c3 = 0.
    e = hv_global*V*K + v*K + k on the [HV, V, K] state layout (K contiguous).
  * Lane map: bf16 element e uses Philox word (e & 7) >> 1, half (e & 1) (half 0 = low 16 bits);
    fp16 element e uses word (e & 3), low 24 bits.
  * RAND_FROM_PTR (tests only): bits are loaded from memory at the element index e.
"""

import triton
import triton.language as tl

SR_OFF, SR_BF16, SR_FP16 = 0, 2, 4


def _as_int32(x: int) -> int:
    """Low 32 bits of x as a signed int32, so a launch scalar stays 32-bit in Triton (same bits)."""
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


@triton.jit
def round_sr_bf16(x, r):
    """x fp32 tile, r integer tile in [0, 2^16) -> bf16 tile."""
    bits = x.to(tl.uint32, bitcast=True)
    hi = bits >> 16
    up = (r.to(tl.uint32) < (bits & 0xFFFF)).to(tl.uint32)
    y = hi + up
    x_finite = (bits & 0x7F800000) != 0x7F800000
    y_inf = (y & 0x7FFF) == 0x7F80
    # carry from +-max into inf: saturate (hi is +-max then)
    y = tl.where(x_finite & y_inf, hi, y)
    x_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    # keep NaN even if the payload lived only in the low half
    y = tl.where(x_nan, hi | 0x0040, y)
    return (y & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def round_sr_fp16(x, k):
    """x fp32 tile, k integer tile in [0, 2^24) -> fp16 tile (exact 24-bit rule incl. subnormals)."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 16) & 0x8000
    a = bits & 0x7FFFFFFF
    is_nan = a > 0x7F800000
    is_inf = a == 0x7F800000
    # finite saturation to 65504 (inf/nan overridden below)
    a = tl.where(a > 0x477FE000, 0x477FE000, a)
    ku = k.to(tl.uint32)
    # fp16-normal branch, |x| >= 2^-14
    h_norm = (a >> 13) - 0x1C000
    up_norm = ((ku >> 11) < (a & 0x1FFF)).to(tl.uint32)
    y_norm = h_norm + up_norm
    # subnormal branch, |x| < 2^-14: q = |x| * 2^24 is exact in fp32 (power-of-two
    # scale; fp32-subnormal x becomes normal), n = floor(q) < 1024 and f = q - n are exact, and k * 2^-24 is exact
    # (k < 2^24). The exact 24-bit rule on this branch is up iff k * 2^-24 < (|x| - lo) / 2^-24 = f, so this is the same
    # decision with no int64. Normal-branch lanes are clamped so the unused conversion stays in range.
    af = tl.minimum(a, 0x38800000).to(tl.float32, bitcast=True)
    q = af * 16777216.0
    n = tl.floor(q)
    f = q - n
    up_sub = (k.to(tl.float32) * 5.9604644775390625e-08 < f).to(tl.uint32)
    y_sub = n.to(tl.uint32) + up_sub
    y = tl.where(a < 0x38800000, y_sub, y_norm)
    y = tl.where(is_inf, 0x7C00, y)
    y = tl.where(is_nan, 0x7E00, y)
    y = y | sign
    return (y & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def philox4(key_req, seed_srv, c0, pos, layer, ROUNDS: tl.constexpr):
    """Four 32-bit words per counter; key64 = (request key << 32) | server seed."""
    c0u = c0.to(tl.uint32)
    z = c0u * 0
    kq = tl.to_tensor(key_req).to(tl.uint32, bitcast=True).to(tl.uint64)
    ks = tl.to_tensor(seed_srv).to(tl.uint32, bitcast=True).to(tl.uint64)
    key64 = (kq << 32) | ks
    c1 = z + tl.to_tensor(pos).to(tl.uint32)
    c2 = z + tl.to_tensor(layer).to(tl.uint32)
    return tl.philox(key64, c0u, c1, c2, z, ROUNDS)


@triton.jit
def rand_tile(
    e_row,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    key_req,
    seed_srv,
    pos,
    layer,
    rptr,
    IS_FP16: tl.constexpr,
    ROUNDS: tl.constexpr,
    RAND_FROM_PTR: tl.constexpr,
):
    """Random integers for a [ROWS, COLS] tile whose element index is e = e_row[:, None] + arange(COLS)[None, :]
    (COLS contiguous; e_row multiples of 8). Returns uint32 in [0, 2^16) (bf16) or [0, 2^24) (fp16)."""
    o_c = tl.arange(0, COLS)
    if RAND_FROM_PTR:
        e = e_row[:, None] + o_c[None, :]
        r = tl.load(rptr + e).to(tl.uint32)
    else:
        if IS_FP16:
            G: tl.constexpr = COLS // 4
            g = (e_row[:, None] >> 2) + tl.arange(0, G)[None, :]
            w0, w1, w2, w3 = philox4(key_req, seed_srv, g, pos, layer, ROUNDS)
            # lane L = 2*b1 + b0 -> word L; inner join index is the more significant one
            r = tl.join(tl.join(w0, w2), tl.join(w1, w3))
            r = tl.reshape(r, (ROWS, COLS)) & 0xFFFFFF
        else:
            G: tl.constexpr = COLS // 8
            g = (e_row[:, None] >> 3) + tl.arange(0, G)[None, :]
            w0, w1, w2, w3 = philox4(key_req, seed_srv, g, pos, layer, ROUNDS)
            # lane L = 4*b2 + 2*b1 + b0 -> word (L >> 1) = 2*b2 + b1, half b0
            lo = tl.join(
                tl.join(w0 & 0xFFFF, w2 & 0xFFFF), tl.join(w1 & 0xFFFF, w3 & 0xFFFF)
            )
            hi = tl.join(tl.join(w0 >> 16, w2 >> 16), tl.join(w1 >> 16, w3 >> 16))
            r = tl.reshape(tl.join(lo, hi), (ROWS, COLS))
    return r


@triton.jit
def sr_convert_tile(
    b_h,
    e_row,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    key_req,
    seed_srv,
    pos,
    layer,
    rptr,
    STORE_MODE: tl.constexpr,
    ROUNDS: tl.constexpr,
    RAND_FROM_PTR: tl.constexpr,
):
    """SR-convert an fp32 [ROWS, COLS] tile (STORE_MODE SR_BF16=2 or SR_FP16=4); bf16 = 8 lanes per Philox call, fp16 = 4."""
    if STORE_MODE == 2:
        r = rand_tile(
            e_row,
            ROWS,
            COLS,
            key_req,
            seed_srv,
            pos,
            layer,
            rptr,
            False,
            ROUNDS,
            RAND_FROM_PTR,
        )
        y = round_sr_bf16(b_h, r)
    else:
        r = rand_tile(
            e_row,
            ROWS,
            COLS,
            key_req,
            seed_srv,
            pos,
            layer,
            rptr,
            True,
            ROUNDS,
            RAND_FROM_PTR,
        )
        y = round_sr_fp16(b_h, r)
    return y
