"""High-precision oracles for the DeepSeek-V4.1 MXFP4 KV format.

``quantize_mxfp4_reference`` / ``dequantize_mxfp4_reference`` are float64 codec
oracles for the production stores and readers. ``ds_mla_nope_bytes`` is an
independent restatement of the block encoder merged in sgl-project/sglang#54178,
and ``ds_mla_codec_cases`` builds rows that hit its edge cases.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    _validate_packed,
    require_logical_width,
)

MXFP4_UE8M0_NAN = 255
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


class MXFP4ReferenceTensor(NamedTuple):
    payload: torch.Tensor
    scales: torch.Tensor
    logical_width: int


def quantize_mxfp4_reference(values: torch.Tensor) -> MXFP4ReferenceTensor:
    if values.ndim < 1 or not values.is_floating_point() or values.stride(-1) != 1:
        raise ValueError("MXFP4 source needs floating, stride-one logical rows")
    width = values.shape[-1]
    require_logical_width(width)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("MXFP4 serialization requires finite values")
    blocks = values.to(torch.float64).reshape(*values.shape[:-1], width // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    raw = torch.where(amax > 0, amax / 6, torch.ones_like(amax))
    scales = torch.ceil(torch.log2(raw)).to(torch.int64) + 127
    # All-zero blocks and scales below 2^-30 store code 127 and zero values;
    # a row with any scale above 2^30 is stored as all zeros.
    flush = (scales < 97) | (scales > 157).any(-1, keepdim=True)
    scales = torch.where(flush, 127, scales).to(torch.uint8)
    normalized = blocks / torch.exp2(scales.to(torch.float64) - 127).unsqueeze(-1)
    normalized = torch.where(flush.unsqueeze(-1), 0.0, normalized)
    magnitudes = normalized.abs().clamp(max=6)
    codes = torch.zeros_like(magnitudes, dtype=torch.uint8)
    for lower, midpoint in enumerate(E2M1_MIDPOINTS):
        increment = (magnitudes > midpoint) | (
            (magnitudes == midpoint) & bool(lower % 2)
        )
        codes += increment.to(torch.uint8)
    # A negative value keeps its sign bit, also when it rounds to E2M1 zero
    # (code 8), unless value / scale underflows FP32 to -0 (below 2^-150).
    codes |= (normalized < -(2.0**-150)).to(torch.uint8) << 3
    codes = codes.reshape(*values.shape[:-1], width)
    payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return MXFP4ReferenceTensor(payload, scales.contiguous(), width)


def dequantize_mxfp4_reference(payload, scales, *, logical_width: int) -> torch.Tensor:
    _validate_packed(payload, scales, logical_width)
    if bool((scales == MXFP4_UE8M0_NAN).any()):
        raise ValueError("UE8M0 byte 255 is NaN and is not a valid cache scale")
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2)
    magnitudes = torch.tensor(
        E2M1_MAGNITUDES, device=payload.device, dtype=torch.float64
    )
    decoded = magnitudes[(codes & 7).long()]
    decoded = torch.where((codes & 8) != 0, -decoded, decoded)
    blocks = decoded.reshape(*payload.shape[:-1], logical_width // 32, 32)
    scale = torch.exp2(scales.to(torch.float64) - 127).unsqueeze(-1)
    return (blocks * scale).flatten(-2).to(torch.float32)


def ds_mla_nope_bytes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent restatement of the DSA writer contract merged in #54178.

    The upstream writer encodes all 512 NoPE values; this helper applies the
    same per-block rules to DeepSeek-V4.1's 448-value NoPE space.

    The same per-block math applies to both layouts: scale exponent
    ceil(log2(amax / 6)) in FP32, all-zero and below-2^-30 blocks stored as
    code 127 with zero values, E2M1 round-half-even with the sign of
    ``value / scale`` always kept, and low nibble first. A row with a
    non-finite value or a scale exponent above 30 is all zeros (payload 0,
    scales 127); the RoPE half of that check is the store's.
    """
    x = values.float().reshape(*values.shape[:-1], -1, 32)
    amax = x.abs().amax(-1)
    ratio = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
    bits = ratio.view(torch.int32)
    exponent = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).int()
    flush = (amax > 0) & (exponent < -30)
    encoded = torch.where((amax == 0) | flush, 127, exponent + 127)
    x = torch.where(flush[..., None], 0.0, x)
    signed = x / (encoded << 23).view(torch.float32)[..., None]
    a = signed.abs()
    q = (a > 0.25).int()
    q = torch.where(a >= 0.75, 2, q)
    q = torch.where(a > 1.25, 3, q)
    q = torch.where(a >= 1.75, 4, q)
    q = torch.where(a > 2.5, 5, q)
    q = torch.where(a >= 3.5, 6, q)
    q = torch.where(a > 5.0, 7, q)
    q = (q | ((signed < 0).int() << 3)).reshape(*values.shape[:-1], -1, 2)
    payload = (q[..., 0] | (q[..., 1] << 4)).to(torch.uint8)
    row_ok = (torch.isfinite(values.float()).all(-1) & (exponent <= 30).all(-1))[
        ..., None
    ]
    payload = torch.where(row_ok, payload, 0).to(torch.uint8)
    return payload, torch.where(row_ok, encoded, 127).to(torch.uint8)


def ds_mla_codec_cases(generator: torch.Generator, rows: int = 257) -> torch.Tensor:
    """BF16 [rows, 448] NoPE rows hitting every E2M1 tie, saturation, negative
    zero, an all-zero block, a below-2^-30 block, a tiny element next to a
    large one and a row whose scale exceeds 2^30, at scales 2^-20..2^19."""
    scale = torch.exp2(torch.randint(-20, 20, (rows, 14, 1), generator=generator))
    grid = torch.tensor(
        [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 0.1]
    )
    pick = torch.randint(0, 16, (rows, 14, 32), generator=generator)
    sign = torch.where(torch.rand((rows, 14, 32), generator=generator) < 0.5, -1, 1)
    values = sign * grid[pick] * scale
    values[..., 0] = 6.0 * scale[..., 0]  # pin amax so the scale is exact
    values[1, 0] = 0.0
    values[2, 1] = 1e-12
    values[3, 2, 1] = -0.1 * scale[3, 2, 0]
    values[4, 3, 0], values[4, 3, 1] = 2.0**100, -(2.0**-120)
    return values.reshape(rows, 448).bfloat16()
