"""Exact e4m3fn decode from raw bytes, for GPUs without FP8 types.

Triton's ``tl.float8e4nv`` loads and casts need SM89 or newer, so kernels that
read fp8 e4m3 payloads (KV caches, embedding tables) cannot run on SM80 as they
are. ``e4m3_from_byte`` gives the same float32 for every byte with integer ops
only: e4m3 and fp16 share the mantissa layout and their exponent biases differ
by 8, so the byte's seven exponent/mantissa bits placed at fp16 bits [13:7],
with its sign at bit 15, are exactly ``value * 2**-8``, subnormals included.
"""

import functools

import triton
import triton.language as tl

from sglang.kernels.arch import current_arch


@functools.cache
def fp8_loads_from_bytes() -> bool:
    """True on CUDA GPUs whose Triton has no FP8 types (before SM89). Cached: the
    kernels' wrappers call it on every launch, decode included."""
    cuda = current_arch().cuda
    return cuda is not None and not cuda.is_sm_at_least(8, 9)


@triton.jit
def e4m3_scaled_from_byte(code):
    """e4m3fn byte (0-255, any integer dtype) -> float32 ``value * 2**-8``, exact
    for every code but the two NaNs."""
    c = code.to(tl.int32)
    bits = ((c & 0x7F) << 7) | ((c & 0x80) << 8)
    return bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def e4m3_from_byte(code):
    """e4m3fn byte (any integer dtype) -> float32, bit-exact with
    ``torch.float8_e4m3fn``; 0x7F and 0xFF are NaN."""
    c = code.to(tl.int32) & 0xFF
    value = e4m3_scaled_from_byte(c) * 256.0
    return tl.where((c & 0x7F) == 0x7F, float("nan"), value)


@triton.jit
def block32_scale_codes(s_ptr, row, row_ok, first_k, width, COLS: tl.constexpr):
    """The ue8m0 codes (int32 [ROWS, COLS // 32]) of ``row``'s [32, 32] block scales
    over columns [first_k, first_k + COLS) of a ``width``-wide weight.

    ``s_ptr`` is the float32 scale [cdiv(rows, 32), width // 32] read as int32. Every
    scale is a power of two, so its exponent field is the code; 2**-127 is the
    subnormal 0x00400000, whose exponent field is 0, also its code.
    """
    bits = tl.load(
        s_ptr
        + (row // 32)[:, None] * (width // 32)
        + (first_k // 32 + tl.arange(0, COLS // 32))[None, :],
        mask=row_ok[:, None],
        other=127 << 23,
    )
    return (bits >> 23) & 0xFF


@triton.jit
def load_fp8_block32(
    w_ptr,
    s_ptr,
    row,
    row_ok,
    first_k,
    width,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Rows of an e4m3 weight with [32, 32] power-of-two block scales, decoded to
    float32 over columns [first_k, first_k + COLS). Masked rows are 0.

    The decode's 2**-8 is folded into the scale: code c is 2**(c - 127), times 2**8
    is exponent field c + 8 (code 0 lands on 2**-119 the same way), so codes up to
    246. Each product is the exact float32 of decoding and scaling separately.
    """
    code = tl.load(
        w_ptr + row[:, None] * width + (first_k + tl.arange(0, COLS))[None, :],
        mask=row_ok[:, None],
        other=0,
    )
    code_s = block32_scale_codes(s_ptr, row, row_ok, first_k, width, COLS)
    scale = ((code_s + 8) << 23).to(tl.float32, bitcast=True)
    value = tl.reshape(e4m3_scaled_from_byte(code), (ROWS, COLS // 32, 32))
    return tl.reshape(value * scale[:, :, None], (ROWS, COLS))


# Four e4m3 bytes -> four BF16 values, in order. prmt puts byte i in the low byte of a
# half and its sign, replicated, in the high byte; << 4 and the mask leave the seven
# exponent/mantissa bits at BF16 bits [10:4] and the sign at bit 15. That is exactly
# value * 2**-120 for every non-NaN code, subnormals included (e4m3 and BF16 mantissas
# line up, the exponent biases differ by 120). One fma.rn.bf16x2 per pair by
# 2**(c - 7), the ue8m0 scale times 2**120, is then the correctly rounded
# value * 2**(c - 127): the same BF16 as load_fp8_block32(...).to(bf16). Needs
# c <= 134, so that 2**(c - 7) is a BF16. Adding -0 keeps a zero code's sign.
_FP8_BF16_ASM = tl.constexpr("""
{
.reg .b32 q, z;
mov.b32 z, 0x80008000;
prmt.b32 q, $2, 0, 0x9180;
shl.b32 q, q, 4;
and.b32 q, q, 0x87F087F0;
fma.rn.bf16x2 $0, q, $3, z;
prmt.b32 q, $2, 0, 0xB3A2;
shl.b32 q, q, 4;
and.b32 q, q, 0x87F087F0;
fma.rn.bf16x2 $1, q, $5, z;
}
""")


@triton.jit
def load_fp8_block32_bf16(
    w_ptr,
    s_ptr,
    row,
    row_ok,
    first_k,
    width,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """``load_fp8_block32(...).to(tl.bfloat16)`` with a packed decode: the same
    values in fewer instructions. Every scale must be at most 2**7 (code 134)."""
    code = tl.load(
        w_ptr + row[:, None] * width + (first_k + tl.arange(0, COLS))[None, :],
        mask=row_ok[:, None],
        other=0,
    )
    code_s = block32_scale_codes(s_ptr, row, row_ok, first_k, width, COLS)
    # BF16 bits of 2**(c - 7) (exponent field c + 120) in both halves of a word.
    pair = ((code_s + 120) << 7) * 0x10001
    mult = tl.reshape(
        tl.broadcast_to(pair[:, :, None], (ROWS, COLS // 32, 32)), (ROWS, COLS)
    )
    return tl.inline_asm_elementwise(
        _FP8_BF16_ASM,
        "=r,=r,r,r,r,r,r",
        [code, mult],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )
