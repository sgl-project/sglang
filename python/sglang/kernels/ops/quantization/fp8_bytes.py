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
def e4m3_from_byte(code):
    """e4m3fn byte (any integer dtype) -> float32, bit-exact with
    ``torch.float8_e4m3fn``; 0x7F and 0xFF are NaN."""
    c = code.to(tl.int32) & 0xFF
    bits = ((c & 0x7F) << 7) | ((c & 0x80) << 8)
    value = bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((c & 0x7F) == 0x7F, float("nan"), value)


@triton.jit
def e4m3_bytes_to_bf16(x):
    """Decode E4M3FN bytes (``torch.float8_e4m3fn``) to bf16 by hand.

    SM80-SM88 have no FP8 tensor-core types, so checkpoint bytes are loaded as
    uint8 and mapped explicitly. Finite E4M3FN values are ``(1 + m/8) *
    2**(e-7)`` with subnormals ``m * 2**-9``; both map exactly onto bf16
    (3 -> 7 mantissa bits). The two NaN encodings (0x7F / 0xFF) come out as
    +-480, matching the original dense block-FP8 decoder.
    """
    byte = x.to(tl.uint32)
    sign = (byte & 0x80) << 8
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 0x7

    # Normal: bf16 exponent is e - 7 + 127 = e + 120, mantissa m << 4.
    normal = sign | ((exponent + 120) << 7) | (mantissa << 4)

    # Subnormal: renormalize m * 2**-9 onto m's leading bit.
    leading = tl.where(mantissa >= 4, 2, tl.where(mantissa >= 2, 1, 0))
    fraction = tl.maximum(mantissa, 1) - (1 << leading)
    subnormal = sign | ((leading + 118) << 7) | (fraction << (7 - leading))
    subnormal = tl.where(mantissa == 0, sign, subnormal)

    bits = tl.where(exponent == 0, subnormal, normal)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
