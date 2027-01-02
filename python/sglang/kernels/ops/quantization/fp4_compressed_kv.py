from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def fp4_quant_blocks(
    v,
    D: tl.constexpr,
    BLK: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    COMPRESSED_KV: tl.constexpr,
):
    vb = tl.reshape(v, (D // BLK, BLK))
    amax = tl.max(tl.abs(vb), axis=1)
    if COMPRESSED_KV:
        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
        s = tl.div_rn(vb, scale[:, None])
    else:
        amax = tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)
        # ceil_pow2 on the IEEE bits, exact at powers of two
        bits = amax.to(tl.int32, bitcast=True)
        expo = ((bits >> 23) & 0xFF) - 127
        expo = expo + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = ((expo + 127) << 23).to(tl.float32, bitcast=True)
        s = vb / scale[:, None]
    s = tl.minimum(tl.maximum(s, -6.0), 6.0)
    mag = tl.abs(s)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    # torch.round is round-half-to-even; torch.sign(0) is 0
    sgn = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))
    q = libdevice.rint(mag / step) * step * sgn
    return q, scale


@triton.jit
def _maximum_with_nan(x, y):
    return tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _store_fp4_row(
    x_ptr, codes_ptr, scales_ptr, src, dst, D: tl.constexpr, MX_BLOCK16: tl.constexpr
):
    v = tl.load(x_ptr + src + tl.arange(0, D)).to(tl.float32)
    if MX_BLOCK16:
        blocks = tl.reshape(v, (D // 16, 16))
        # torch.max propagates NaNs to the entire block, unlike tl.max.
        amax = tl.reduce(tl.abs(blocks), 1, _maximum_with_nan)
        exponent = tl.ceil(tl.log2(_maximum_with_nan(amax / 6.0, 1e-10)))
        q = tl.reshape(blocks / tl.exp2(exponent)[:, None], (D,))
        scale_byte = (exponent + 127).to(tl.uint8)
    else:
        q, scale = fp4_quant_blocks(v, D, 16, 0.0, True)
        scale_byte = scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    a = tl.abs(q)
    mag = tl.where(a < 2.0, a * 2.0, tl.where(a < 4.0, a + 2.0, a * 0.5 + 4.0))
    if MX_BLOCK16:
        # FP4-MX rounds midpoint magnitudes up and keeps the sign of tiny negatives.
        mag = tl.where(a == a, mag + 0.5, 0.0)
    code = mag.to(tl.int32) | tl.where(q < 0, 8, 0)
    lo, hi = tl.split(tl.reshape(code, (D // 2, 2)))
    tl.store(
        codes_ptr + dst * (D // 2) + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8)
    )
    tl.store(scales_ptr + dst * (D // 16) + tl.arange(0, D // 16), scale_byte)


@triton.jit
def _store_compressed_kv_fp4_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_codes_ptr,
    k_scales_ptr,
    v_codes_ptr,
    v_scales_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_V: tl.constexpr,
    MX_BLOCK16: tl.constexpr = False,
    num_slots=None,
):
    r = tl.program_id(0)
    t = (r // H).to(tl.int64)
    h = r % H
    slot = tl.load(loc_ptr + t).to(tl.int64)
    if MX_BLOCK16:
        # Preserve negative indexing from the tensor scatter.
        slot = tl.where(slot < 0, slot + num_slots, slot)
        invalid = (slot < 0) | (slot >= num_slots)
        tl.device_assert(~invalid, "FP4-MX KV slot out of bounds")
        if invalid:
            return
    dst = slot * H + h
    _store_fp4_row(
        k_ptr,
        k_codes_ptr,
        k_scales_ptr,
        t * k_stride_t + h * k_stride_h,
        dst,
        D,
        MX_BLOCK16,
    )
    if HAS_V:
        _store_fp4_row(
            v_ptr,
            v_codes_ptr,
            v_scales_ptr,
            t * v_stride_t + h * v_stride_h,
            dst,
            D,
            MX_BLOCK16,
        )


def _check_store(x, loc, codes, scales):
    t, h, d = x.shape
    assert x.stride(2) == 1 and d % 16 == 0 and d & (d - 1) == 0
    assert loc.numel() == t and codes.dtype == scales.dtype == torch.uint8
    assert codes.is_contiguous() and scales.is_contiguous()
    assert codes.shape[1:] == (h, d // 2) and scales.shape[1:] == (h, d // 16)


def store_compressed_kv_fp4(
    x: torch.Tensor, loc: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    _check_store(x, loc, codes, scales)
    t, h, d = x.shape
    if t == 0:
        return
    _store_compressed_kv_fp4_kernel[(t * h,)](
        x,
        x,
        loc,
        codes,
        scales,
        codes,
        scales,
        x.stride(0),
        x.stride(1),
        x.stride(0),
        x.stride(1),
        H=h,
        D=d,
        HAS_V=False,
        num_warps=4,
    )


def store_compressed_kv_fp4_pair(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    *,
    mx_block16: bool = False,
) -> None:
    _check_store(k, loc, k_codes, k_scales)
    _check_store(v, loc, v_codes, v_scales)
    assert k.shape == v.shape
    t, h, d = k.shape
    if t == 0:
        return
    _store_compressed_kv_fp4_kernel[(t * h,)](
        k,
        v,
        loc,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        H=h,
        D=d,
        HAS_V=True,
        MX_BLOCK16=mx_block16,
        num_slots=k_codes.shape[0] if mx_block16 else None,
        num_warps=2 if mx_block16 else 4,
    )


@triton.jit
def dequant_compressed_kv_fp4(byte, high, scale_byte):
    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))
    )
    scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return tl.where((nib & 8) != 0, -mag, mag) * scale


@triton.jit
def _dequantize_compressed_kv_fp4_kernel(
    codes_ptr, scales_ptr, out_ptr, D: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    byte = tl.load(codes_ptr + row * (D // 2) + cols // 2, mask=mask, other=0)
    scale_byte = tl.load(scales_ptr + row * (D // 16) + cols // 16, mask=mask, other=0)
    value = dequant_compressed_kv_fp4(byte, (cols % 2) == 1, scale_byte)
    tl.store(out_ptr + row * D + cols, value, mask=mask)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_compressed_kv_fp4(
    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    codes = codes.view(torch.uint8)
    if codes.is_cuda:
        dim = codes.shape[-1] * 2
        assert scales.shape[:-1] == codes.shape[:-1] and scales.shape[-1] * 16 == dim
        out = torch.empty((*codes.shape[:-1], dim), dtype=dtype, device=codes.device)
        rows = out.numel() // dim
        if rows:
            _dequantize_compressed_kv_fp4_kernel[(rows,)](
                codes.reshape(rows, dim // 2).contiguous(),
                scales.view(torch.uint8).reshape(rows, dim // 16).contiguous(),
                out,
                D=dim,
                BLOCK=triton.next_power_of_2(dim),
            )
        return out
    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2).long()
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    values = table[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (values * scale).to(dtype)
