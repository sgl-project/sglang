"""Bit-exact rounding helpers shared by the XPU DeepSeek-V4.1 Triton
quantizers (V4.1 KV store, wo_a MXFP8 quant, low-ratio compressor). They work on
the fp32 bits, so the results match torch independent of how a backend lowers
casts."""

import triton
import triton.language as tl


@triton.jit
def round_half_even(v):
    """Round non-negative fp32 to the nearest integer, ties to even (torch.round)."""
    r = tl.floor(v + 0.5)
    tie_to_odd = ((r - v) == 0.5) & ((r - 2.0 * tl.floor(r * 0.5)) == 1.0)
    return tl.where(tie_to_odd, r - 1.0, r)


@triton.jit
def round_to_bf16(v):
    """fp32 -> bf16 -> fp32 with round-to-nearest-even on the bits (finite v), like
    ``v.to(torch.bfloat16).float()``."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + (((bits >> 16) & 1) + 0x7FFF)) & -65536
    return bits.to(tl.float32, bitcast=True)
