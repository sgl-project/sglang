"""Store E4M3 keys and packed E2M1 values with E4M3 block scales."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.quantization.fp4_indexer_quant import _fp4_e2m1_code_rne
from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)


@triton.jit
def _e4m3_byte(value, SOFTWARE: tl.constexpr):
    """Saturate and round to nearest even, including the 2**-9 subnormal grid."""
    value = tl.clamp(value, -448.0, 448.0)
    if not SOFTWARE:
        return value.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    bits = tl.abs(value).to(tl.int32, bitcast=True)
    rounded = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    normal = rounded - ((127 - 7) << 3)
    subnormal = libdevice.rint(tl.abs(value) * 512.0).to(tl.int32)
    magnitude = tl.where(tl.abs(value) < 2.0**-6, subnormal, normal)
    sign = (value.to(tl.int32, bitcast=True) >> 24) & 128
    return (magnitude | sign).to(tl.uint8)


@triton.jit
def _layer_scale(scale):
    if scale.dtype.is_ptr():
        return tl.load(scale).to(tl.float32)
    else:
        return scale


@triton.jit
def _store_kernel(
    Keys,
    Values,
    Slots,
    KeyCache,
    ValueCache,
    KeyScale,
    ValueScale,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SOFTWARE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = tl.load(Slots + token).to(tl.int64) * HEADS + head
    cols = tl.arange(0, DIM)
    keys = tl.load(Keys + token * stride_kt + head * stride_kh + cols).to(tl.float32)
    values = tl.load(Values + token * stride_vt + head * stride_vh + cols).to(
        tl.float32
    )
    # Approximate division can move a midpoint across an E4M3 or E2M1 rounding boundary.
    key_bytes = _e4m3_byte(tl.div_rn(keys, _layer_scale(KeyScale)), SOFTWARE)
    tl.store(KeyCache + row * DIM + cols, key_bytes)

    blocks = values.reshape(DIM // 16, 16)
    global_scale = _layer_scale(ValueScale)
    scales = tl.div_rn(tl.max(tl.abs(blocks), 1), 6.0 * global_scale)
    scale_bytes = _e4m3_byte(scales, SOFTWARE)
    if SOFTWARE:
        factors = e4m3_from_byte(scale_bytes)
    else:
        factors = scale_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    inv = tl.where(factors != 0, tl.div_rn(1.0, factors * global_scale), 0.0)
    normalized = blocks * inv[:, None]
    codes = _fp4_e2m1_code_rne(normalized) | ((normalized < 0).to(tl.uint8) << 3)
    low, high = tl.split(codes.reshape(DIM // 2, 2))
    dst = ValueCache + row * (DIM // 2 + DIM // 16)
    tl.store(dst + tl.arange(0, DIM // 2), low | (high << 4))
    tl.store(dst + DIM // 2 + tl.arange(0, DIM // 16), scale_bytes)


def store_fp8k_fp4v(
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale=None,
    v_scale=None,
) -> None:
    """Write [tokens, heads, 64 or 128] to flat CUDA SM86+ slot rows."""
    tokens, heads, dim = keys.shape
    if not tokens:
        return
    if dim not in (64, 128) or keys.shape != values.shape or slots.numel() != tokens:
        raise ValueError(
            "fp8k_fp4v needs matching K/V rows of size 64 or 128 and one slot per token."
        )
    assert keys.stride(-1) == values.stride(-1) == 1
    assert key_cache.is_contiguous() and value_cache.is_contiguous()
    assert key_cache.shape[1:] == (heads, dim)
    assert value_cache.shape[1:] == (heads, dim // 2 + dim // 16)
    _store_kernel[(tokens, heads)](
        keys,
        values,
        slots.contiguous(),
        key_cache,
        value_cache,
        1.0 if k_scale is None else k_scale,
        1.0 if v_scale is None else v_scale,
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        HEADS=heads,
        DIM=dim,
        SOFTWARE=fp8_loads_from_bytes(),
        num_warps=1,
    )
