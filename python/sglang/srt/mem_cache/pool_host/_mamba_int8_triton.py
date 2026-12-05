"""Fused Triton pack/unpack kernels for HiCache int8 Mamba/GDN temporal states.

Reduces 30-layer FP32 GDN state quantize/dequantize from ~3.6 ms / 1.7 ms
(eager multi-pass PyTorch) to ~0.73 ms / 0.43 ms (~185 GB/s on GB10) while
matching `Int8CheckpointStore` bit-for-bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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
        tl.extra.cuda.libdevice.rint(tl.div_rn(x, scale_rounded[None, :])),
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
    """Quantize contiguous `[L, N, H, d_v, d_k]` -> packed `[L, N, packed_layer_bytes]` uint8."""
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
    """Dequantize packed `[N, packed_layer_bytes]` uint8 -> `[N, H, d_v, d_k]`."""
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
