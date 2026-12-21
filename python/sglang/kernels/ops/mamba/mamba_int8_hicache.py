"""Fused Triton pack/unpack kernels for HiCache int8 Mamba/GDN temporal states."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _quant_pack_int8_kernel(
    src_ptr,
    dst_ptr,
    H: tl.constexpr,
    dv: tl.constexpr,
    dk: tl.constexpr,
    packed_layer_bytes: tl.constexpr,
    scale_offset: tl.constexpr,
    IS_FP32_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0)
    kb = tl.program_id(1)
    ln = g // H
    h = g % H
    k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < dk
    v_offs = tl.arange(0, dv)

    src_base = src_ptr + g.to(tl.int64) * (dv * dk)
    x = tl.load(
        src_base + v_offs[:, None] * dk + k_offs[None, :],
        mask=k_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8)
    scale_f32 = amax / 127.0
    if IS_FP32_SCALE:
        scale_rounded = scale_f32
    else:
        scale_rounded = scale_f32.to(tl.bfloat16).to(tl.float32)

    q = tl.clamp(
        libdevice.rint(tl.div_rn(x, scale_rounded[None, :])),
        -127.0,
        127.0,
    ).to(tl.int8)

    row_base = dst_ptr + ln.to(tl.int64) * packed_layer_bytes
    q_base = row_base.to(tl.pointer_type(tl.int8)) + h.to(tl.int64) * (dv * dk)
    tl.store(
        q_base + v_offs[:, None] * dk + k_offs[None, :],
        q,
        mask=k_mask[None, :],
    )
    if IS_FP32_SCALE:
        s_base = (row_base + scale_offset).to(tl.pointer_type(tl.float32)) + h.to(
            tl.int64
        ) * dk
        tl.store(s_base + k_offs, scale_f32, mask=k_mask)
    else:
        s_base = (row_base + scale_offset).to(tl.pointer_type(tl.bfloat16)) + h.to(
            tl.int64
        ) * dk
        tl.store(s_base + k_offs, scale_f32.to(tl.bfloat16), mask=k_mask)


@triton.jit
def _dequant_unpack_int8_kernel(
    src_ptr,
    dst_ptr,
    H: tl.constexpr,
    dv: tl.constexpr,
    dk: tl.constexpr,
    packed_layer_bytes: tl.constexpr,
    scale_offset: tl.constexpr,
    IS_FP32_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0)
    kb = tl.program_id(1)
    ln = g // H
    h = g % H
    k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < dk
    v_offs = tl.arange(0, dv)

    row_base = src_ptr + ln.to(tl.int64) * packed_layer_bytes
    q_base = row_base.to(tl.pointer_type(tl.int8)) + h.to(tl.int64) * (dv * dk)
    if IS_FP32_SCALE:
        s_base = (row_base + scale_offset).to(tl.pointer_type(tl.float32)) + h.to(
            tl.int64
        ) * dk
    else:
        s_base = (row_base + scale_offset).to(tl.pointer_type(tl.bfloat16)) + h.to(
            tl.int64
        ) * dk
    scale = tl.load(s_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
    q = tl.load(
        q_base + v_offs[:, None] * dk + k_offs[None, :],
        mask=k_mask[None, :],
        other=0,
    ).to(tl.float32)
    out = q * scale[None, :]
    dst_base = dst_ptr + g.to(tl.int64) * (dv * dk)
    if IS_FP32_SCALE:
        tl.store(
            dst_base + v_offs[:, None] * dk + k_offs[None, :],
            out,
            mask=k_mask[None, :],
        )
    else:
        tl.store(
            dst_base + v_offs[:, None] * dk + k_offs[None, :],
            out.to(tl.bfloat16),
            mask=k_mask[None, :],
        )


def can_use_triton_mamba_int8(
    device: torch.device, dtype: torch.dtype, d_v: int
) -> bool:
    return (
        device.type == "cuda"
        and dtype in (torch.float32, torch.bfloat16)
        and d_v > 0
        and (d_v & (d_v - 1)) == 0
        and d_v <= 256
    )


def can_use_triton_mamba_int8_ckpt(
    device: torch.device, scale_dtype: torch.dtype, d_v: int
) -> bool:
    return (
        device.type == "cuda"
        and scale_dtype.itemsize in (2, 4)
        and d_v > 0
        and (d_v & (d_v - 1)) == 0
        and d_v <= 256
    )


@triton.jit
def _pack_int8_ckpt_kernel(
    qdata_ptr,
    scale_ptr,
    slot_indices_ptr,
    packed_out_ptr,
    N,
    q_stride_l,
    q_stride_s,
    s_stride_l,
    s_stride_s,
    H: tl.constexpr,
    dv: tl.constexpr,
    dk: tl.constexpr,
    packed_layer_bytes: tl.constexpr,
    scale_offset: tl.constexpr,
    IS_4B_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0)
    kb = tl.program_id(1)
    ln = g // H
    h = g % H
    l = ln // N
    n = ln % N
    k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < dk
    v_offs = tl.arange(0, dv)

    slot = tl.load(slot_indices_ptr + n).to(tl.int64)
    q_src = (
        qdata_ptr
        + l.to(tl.int64) * q_stride_l
        + slot * q_stride_s
        + h.to(tl.int64) * (dv * dk)
    )
    q = tl.load(
        q_src + v_offs[:, None] * dk + k_offs[None, :],
        mask=k_mask[None, :],
        other=0,
    )

    row_base = packed_out_ptr + ln.to(tl.int64) * packed_layer_bytes
    q_dst = row_base.to(tl.pointer_type(tl.int8)) + h.to(tl.int64) * (dv * dk)
    tl.store(
        q_dst + v_offs[:, None] * dk + k_offs[None, :],
        q,
        mask=k_mask[None, :],
    )

    s_src = (
        scale_ptr
        + l.to(tl.int64) * s_stride_l
        + slot * s_stride_s
        + h.to(tl.int64) * dk
    )
    s = tl.load(s_src + k_offs, mask=k_mask, other=0)
    if IS_4B_SCALE:
        s_dst = (row_base + scale_offset).to(tl.pointer_type(tl.int32)) + h.to(
            tl.int64
        ) * dk
    else:
        s_dst = (row_base + scale_offset).to(tl.pointer_type(tl.int16)) + h.to(
            tl.int64
        ) * dk
    tl.store(s_dst + k_offs, s, mask=k_mask)


@triton.jit
def _unpack_int8_ckpt_kernel(
    packed_ptr,
    dst_qdata_ptr,
    dst_scale_ptr,
    slot_indices_ptr,
    q_stride_s,
    s_stride_s,
    H: tl.constexpr,
    dv: tl.constexpr,
    dk: tl.constexpr,
    packed_layer_bytes: tl.constexpr,
    scale_offset: tl.constexpr,
    IS_4B_SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0)
    kb = tl.program_id(1)
    n = g // H
    h = g % H
    k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < dk
    v_offs = tl.arange(0, dv)

    slot = tl.load(slot_indices_ptr + n).to(tl.int64)
    row_base = packed_ptr + n.to(tl.int64) * packed_layer_bytes
    q_src = row_base.to(tl.pointer_type(tl.int8)) + h.to(tl.int64) * (dv * dk)
    q = tl.load(
        q_src + v_offs[:, None] * dk + k_offs[None, :],
        mask=k_mask[None, :],
        other=0,
    )
    q_dst = dst_qdata_ptr + slot * q_stride_s + h.to(tl.int64) * (dv * dk)
    tl.store(
        q_dst + v_offs[:, None] * dk + k_offs[None, :],
        q,
        mask=k_mask[None, :],
    )

    if IS_4B_SCALE:
        s_src = (row_base + scale_offset).to(tl.pointer_type(tl.int32)) + h.to(
            tl.int64
        ) * dk
    else:
        s_src = (row_base + scale_offset).to(tl.pointer_type(tl.int16)) + h.to(
            tl.int64
        ) * dk
    s = tl.load(s_src + k_offs, mask=k_mask, other=0)
    s_dst = dst_scale_ptr + slot * s_stride_s + h.to(tl.int64) * dk
    tl.store(s_dst + k_offs, s, mask=k_mask)


def triton_pack_int8_ckpt(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    slot_indices: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    H: int,
    d_v: int,
    d_k: int,
    packed_layer_bytes: int,
    scale_offset: int,
) -> None:
    """Gather and pack pre-quantized checkpoint slots ``[L, S, H, d_v, d_k]``
    + ``[L, S, H, 1, d_k]`` directly into ``[L, N, packed_layer_bytes]`` uint8
    with zero floating-point conversion."""
    num_layers = qdata.shape[0]
    n = int(slot_indices.numel())
    if n == 0:
        return
    is_4b = scale.element_size() == 4
    scale_raw = scale.view(torch.int32 if is_4b else torch.int16)
    idx_i64 = slot_indices.to(device=qdata.device, dtype=torch.int64, non_blocking=True)
    block_k = 32 if d_k >= 32 else 16
    grid = (num_layers * n * H, triton.cdiv(d_k, block_k))
    _pack_int8_ckpt_kernel[grid](
        qdata,
        scale_raw,
        idx_i64,
        packed_out,
        N=n,
        q_stride_l=qdata.stride(0),
        q_stride_s=qdata.stride(1),
        s_stride_l=scale_raw.stride(0),
        s_stride_s=scale_raw.stride(1),
        H=H,
        dv=d_v,
        dk=d_k,
        packed_layer_bytes=packed_layer_bytes,
        scale_offset=scale_offset,
        IS_4B_SCALE=is_4b,
        BLOCK_K=block_k,
    )


def triton_unpack_int8_ckpt(
    packed: torch.Tensor,
    dst_qdata_layer: torch.Tensor,
    dst_scale_layer: torch.Tensor,
    slot_indices: torch.Tensor,
    *,
    H: int,
    d_v: int,
    d_k: int,
    packed_layer_bytes: int,
    scale_offset: int,
) -> None:
    """Unpack ``[N, packed_layer_bytes]`` uint8 directly into scattered per-layer
    checkpoint slots ``dst_qdata_layer[slot_indices]`` and ``dst_scale_layer[slot_indices]``
    with zero floating-point conversion."""
    n = int(slot_indices.numel())
    if n == 0:
        return
    is_4b = dst_scale_layer.element_size() == 4
    scale_raw = dst_scale_layer.view(torch.int32 if is_4b else torch.int16)
    idx_i64 = slot_indices.to(
        device=dst_qdata_layer.device, dtype=torch.int64, non_blocking=True
    )
    block_k = 32 if d_k >= 32 else 16
    grid = (n * H, triton.cdiv(d_k, block_k))
    _unpack_int8_ckpt_kernel[grid](
        packed,
        dst_qdata_layer,
        scale_raw,
        idx_i64,
        q_stride_s=dst_qdata_layer.stride(0),
        s_stride_s=scale_raw.stride(0),
        H=H,
        dv=d_v,
        dk=d_k,
        packed_layer_bytes=packed_layer_bytes,
        scale_offset=scale_offset,
        IS_4B_SCALE=is_4b,
        BLOCK_K=block_k,
    )


def triton_quant_pack_int8(
    src: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    H: int,
    d_v: int,
    d_k: int,
    packed_layer_bytes: int,
    scale_offset: int,
) -> None:
    """Quantize contiguous `[L, N, H, d_v, d_k]` into packed `[L, N, packed_layer_bytes]` uint8."""
    src_c = src.contiguous()
    n_groups = src_c.shape[0] * src_c.shape[1] * H
    block_k = 32 if d_k >= 32 else 16
    grid = (n_groups, triton.cdiv(d_k, block_k))
    _quant_pack_int8_kernel[grid](
        src_c,
        packed_out,
        H=H,
        dv=d_v,
        dk=d_k,
        packed_layer_bytes=packed_layer_bytes,
        scale_offset=scale_offset,
        IS_FP32_SCALE=(src_c.dtype == torch.float32),
        BLOCK_K=block_k,
    )


def triton_dequant_unpack_int8(
    packed: torch.Tensor,
    out: torch.Tensor,
    *,
    H: int,
    d_v: int,
    d_k: int,
    packed_layer_bytes: int,
    scale_offset: int,
) -> None:
    """Dequantize packed `[N, packed_layer_bytes]` uint8 into `[N, H, d_v, d_k]`."""
    n_groups = packed.shape[0] * H
    block_k = 32 if d_k >= 32 else 16
    grid = (n_groups, triton.cdiv(d_k, block_k))
    _dequant_unpack_int8_kernel[grid](
        packed,
        out,
        H=H,
        dv=d_v,
        dk=d_k,
        packed_layer_bytes=packed_layer_bytes,
        scale_offset=scale_offset,
        IS_FP32_SCALE=(out.dtype == torch.float32),
        BLOCK_K=block_k,
    )
