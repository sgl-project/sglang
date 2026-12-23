"""Exact e4m3fn decode and encode through raw bytes, for GPUs without FP8 types.

Triton's ``tl.float8e4nv`` loads, stores and casts need SM89 or newer, so kernels
that read or write fp8 e4m3 payloads (KV caches, embedding tables, quantized
activations) cannot run on SM80 as they are.

``e4m3_from_byte`` gives the same float32 for every byte with integer ops
only: e4m3 and fp16 share the mantissa layout and their exponent biases differ
by 8, so the byte's seven exponent/mantissa bits placed at fp16 bits [13:7],
with its sign at bit 15, are exactly ``value * 2**-8``, subnormals included.

``e4m3_to_byte`` is the other direction: the byte the float32 -> e4m3 cast
writes, rounding to nearest with ties to even. ``store_e4m3`` picks between the
native store and the byte store from the pointer it is given, and
``e4m3_store_view`` hands a kernel the matching view, so a kernel that only
stores e4m3 needs no flag of its own.
"""

import functools

import torch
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
def e4m3_to_byte(x):
    """float32 in [-448, 448] (callers clamp first) -> e4m3fn byte as uint8,
    bit-exact with the float32 -> ``torch.float8_e4m3fn`` cast for those values.

    Round to nearest, ties to even. Normals keep 3 mantissa bits of the float32
    (a carry rolls into the exponent) and rebias the exponent from 127 to 7.
    Below 2**-6 the code is the value in units of 2**-9, rounded; 8 units is the
    smallest normal, whose code is also 8. The sign bit is copied, so -0.0 and a
    negative underflow give 0x80 as the cast does. NaN is not handled.
    """
    sign = (x.to(tl.int32, bitcast=True) >> 24) & 0x80
    a = tl.abs(x)
    abits = a.to(tl.int32, bitcast=True)
    normal = ((abits + 0x7FFFF + ((abits >> 20) & 1)) >> 20) - (120 << 3)
    units = a * 512.0
    whole = units.to(tl.int32)
    rest = units - whole.to(tl.float32)
    whole += ((rest > 0.5) | ((rest == 0.5) & ((whole & 1) == 1))).to(tl.int32)
    code = tl.where(a < 0.015625, whole, normal)
    return (code | sign).to(tl.uint8)


@triton.jit
def store_e4m3(ptr, value, mask=None):
    """Store float32 ``value``, already clamped to [-448, 448], as e4m3.

    A ``float8e4nv`` pointer takes the value and Triton casts it, as before. A
    ``uint8`` pointer, which ``e4m3_store_view`` passes where Triton has no FP8
    types, takes the byte from ``e4m3_to_byte``. The branch is resolved at
    compile time from the pointer type.
    """
    if ptr.dtype.element_ty == tl.uint8:
        tl.store(ptr, e4m3_to_byte(value), mask=mask)
    else:
        tl.store(ptr, value, mask=mask)


def e4m3_store_view(buf: torch.Tensor) -> torch.Tensor:
    """The view of an e4m3 buffer (``float8_e4m3fn`` or its raw ``uint8`` bytes)
    to pass to a kernel that writes it with ``store_e4m3`` or copies it bytewise:
    ``uint8`` where Triton has no FP8 types, ``float8_e4m3fn`` elsewhere."""
    if fp8_loads_from_bytes():
        return buf.view(torch.uint8)
    return buf.view(torch.float8_e4m3fn)
