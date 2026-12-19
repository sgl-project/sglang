# SPDX-License-Identifier: Apache-2.0
"""Pure-GPU async Triton kernels for active <-> NVFP4 checkpoint encode/decode.

Zero CPU-GPU synchronization (.item()/.nonzero()) and CUDA-graph safe.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache._nvfp4_checkpoint import (
    decode_nvfp4_e2m1,
    store_nvfp4_full_k_tile,
    store_nvfp4_tile,
)


@triton.jit(do_not_specialize=["active_bs", "BUFFER_BS"])
def nvfp4_encode_active_masked_amax_kernel(
    S,
    Mask,
    SrcSlots,
    DstSlots,
    AmaxI32,
    active_bs,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BUFFER_BS,
    LAYER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
):
    lb, vt, kt = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = lb // (BUFFER_BS * HV)
    bh = lb % (BUFFER_BS * HV)
    batch, head = bh // HV, bh % HV
    if batch >= active_bs:
        return
    m = tl.load(Mask + batch)
    src = tl.load(SrcSlots + batch).to(tl.int64)
    dst = tl.load(DstSlots + batch).to(tl.int64)
    if (m == 0) | (src < 0) | (dst < 0):
        return

    v = vt * BV + tl.arange(0, BV)
    k = kt * BK + tl.arange(0, BK)
    mask_vk = (v[:, None] < DV) & (k[None, :] < DK)
    ptr = (
        S
        + layer.to(tl.int64) * LAYER_STRIDE
        + src * SLOT_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_vk, 0.0).to(tl.float32)
    tile_amax = tl.max(tl.abs(vals))
    tl.atomic_max(
        AmaxI32 + layer * BUFFER_BS + batch,
        tile_amax.to(tl.int32, bitcast=True),
    )


@triton.jit(do_not_specialize=["active_bs", "BUFFER_BS"])
def nvfp4_encode_active_masked_pack_kernel(
    S,
    Packed,
    Mask,
    SrcSlots,
    DstSlots,
    AmaxI32,
    active_bs,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    BUFFER_BS,
    LAYER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PACKED_LAYER_STRIDE: tl.constexpr,
    PACKED_SLOT_STRIDE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    lb, vt, kt = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = lb // (BUFFER_BS * HV)
    bh = lb % (BUFFER_BS * HV)
    batch, head = bh // HV, bh % HV
    if batch >= active_bs:
        return
    m = tl.load(Mask + batch)
    src = tl.load(SrcSlots + batch).to(tl.int64)
    dst = tl.load(DstSlots + batch).to(tl.int64)
    if (m == 0) | (src < 0) | (dst < 0):
        return

    v = vt * BV + tl.arange(0, BV)
    k = kt * 16 + tl.arange(0, 16)
    mask_vk = (v[:, None] < DV) & (k[None, :] < DK)
    ptr = (
        S
        + layer.to(tl.int64) * LAYER_STRIDE
        + src * SLOT_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_vk, 0.0).to(tl.float32)
    amax_i32 = tl.load(AmaxI32 + layer * BUFFER_BS + batch)
    amax = amax_i32.to(tl.float32, bitcast=True)
    global_scale = tl.maximum(amax, 1e-20) / 2688.0

    base = Packed + layer.to(tl.int64) * PACKED_LAYER_STRIDE + dst * PACKED_SLOT_STRIDE
    store_nvfp4_tile(
        base, vals, global_scale, v, vt, kt, head, BV, DV, DK, DATA_BYTES, SCALE_BYTES
    )


@triton.jit(do_not_specialize=["active_bs", "BUFFER_BS"])
def nvfp4_encode_active_masked_pack_full_k_kernel(
    S,
    Packed,
    Mask,
    SrcSlots,
    DstSlots,
    AmaxI32,
    active_bs,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    BUFFER_BS,
    LAYER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PACKED_LAYER_STRIDE: tl.constexpr,
    PACKED_SLOT_STRIDE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    lb, vt = tl.program_id(0), tl.program_id(1)
    layer = lb // (BUFFER_BS * HV)
    bh = lb % (BUFFER_BS * HV)
    batch, head = bh // HV, bh % HV
    if batch >= active_bs:
        return
    m = tl.load(Mask + batch)
    src = tl.load(SrcSlots + batch).to(tl.int64)
    dst = tl.load(DstSlots + batch).to(tl.int64)
    if (m == 0) | (src < 0) | (dst < 0):
        return

    v = vt * BV + tl.arange(0, BV)
    k = tl.arange(0, DK)
    mask_v = v[:, None] < DV
    ptr = (
        S
        + layer.to(tl.int64) * LAYER_STRIDE
        + src * SLOT_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_v, 0.0).to(tl.float32)
    amax_i32 = tl.load(AmaxI32 + layer * BUFFER_BS + batch)
    amax = amax_i32.to(tl.float32, bitcast=True)
    global_scale = tl.maximum(amax, 1e-20) / 2688.0

    base = Packed + layer.to(tl.int64) * PACKED_LAYER_STRIDE + dst * PACKED_SLOT_STRIDE
    store_nvfp4_full_k_tile(
        base, vals, global_scale, v, vt, head, BV, DV, DK, DATA_BYTES, SCALE_BYTES
    )


def encode_active_masked_to_nvfp4(
    src_temporal: torch.Tensor,
    packed: torch.Tensor,
    mask: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    data_bytes: int,
    scale_bytes: int,
    amax_buf: torch.Tensor,
) -> None:
    """Asynchronously encode masked rows of ``src_temporal`` into ``packed``."""
    num_layers, _, hv, dv, dk = src_temporal.shape
    assert dk % 16 == 0, f"NVFP4 requires DK divisible by 16, got {dk}"
    active_bs = int(mask.shape[0])
    if active_bs == 0:
        return
    buffer_bs = int(amax_buf.shape[1])
    assert active_bs <= buffer_bs, (active_bs, buffer_bs)
    amax_buf.zero_()

    full_k = (dk & (dk - 1)) == 0 and dk <= 256
    bk_amax = dk if full_k else 32
    bv_amax = 16 if (full_k and dk >= 128) else 32
    grid_amax = (
        num_layers * buffer_bs * hv,
        triton.cdiv(dv, bv_amax),
        triton.cdiv(dk, bk_amax),
    )
    nvfp4_encode_active_masked_amax_kernel[grid_amax](
        src_temporal,
        mask,
        src_slots,
        dst_slots,
        amax_buf,
        active_bs,
        HV=hv,
        DV=dv,
        DK=dk,
        BK=bk_amax,
        BV=bv_amax,
        BUFFER_BS=buffer_bs,
        LAYER_STRIDE=src_temporal.stride(0),
        SLOT_STRIDE=src_temporal.stride(1),
        num_warps=4,
        num_stages=1,
    )

    if full_k:
        bv_pack = 16 if dk >= 128 else 32
        grid_pack = (num_layers * buffer_bs * hv, triton.cdiv(dv, bv_pack))
        nvfp4_encode_active_masked_pack_full_k_kernel[grid_pack](
            src_temporal,
            packed,
            mask,
            src_slots,
            dst_slots,
            amax_buf,
            active_bs,
            HV=hv,
            DV=dv,
            DK=dk,
            BV=bv_pack,
            BUFFER_BS=buffer_bs,
            LAYER_STRIDE=src_temporal.stride(0),
            SLOT_STRIDE=src_temporal.stride(1),
            PACKED_LAYER_STRIDE=packed.stride(0),
            PACKED_SLOT_STRIDE=packed.stride(1),
            DATA_BYTES=data_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=4,
            num_stages=1,
        )
    else:
        grid_pack = (
            num_layers * buffer_bs * hv,
            triton.cdiv(dv, 32),
            dk // 16,
        )
        nvfp4_encode_active_masked_pack_kernel[grid_pack](
            src_temporal,
            packed,
            mask,
            src_slots,
            dst_slots,
            amax_buf,
            active_bs,
            HV=hv,
            DV=dv,
            DK=dk,
            BV=32,
            BUFFER_BS=buffer_bs,
            LAYER_STRIDE=src_temporal.stride(0),
            SLOT_STRIDE=src_temporal.stride(1),
            PACKED_LAYER_STRIDE=packed.stride(0),
            PACKED_SLOT_STRIDE=packed.stride(1),
            DATA_BYTES=data_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=4,
            num_stages=1,
        )


@triton.jit(do_not_specialize=["n_items"])
def nvfp4_decode_to_active_full_k_kernel(
    Packed,
    Dst,
    SrcSlots,
    DstSlots,
    n_items,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    PACKED_LAYER_STRIDE: tl.constexpr,
    PACKED_SLOT_STRIDE: tl.constexpr,
    DST_LAYER_STRIDE: tl.constexpr,
    DST_SLOT_STRIDE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    lh, vt = tl.program_id(0), tl.program_id(1)
    layer = lh // (n_items * HV)
    nh = lh % (n_items * HV)
    item, head = nh // HV, nh % HV
    src = tl.load(SrcSlots + item).to(tl.int64)
    dst = tl.load(DstSlots + item).to(tl.int64)
    if (src < 0) | (dst < 0):
        return

    base = Packed + layer.to(tl.int64) * PACKED_LAYER_STRIDE + src * PACKED_SLOT_STRIDE
    gs_ptr = base + DATA_BYTES + SCALE_BYTES
    b0 = tl.load(gs_ptr + 0).to(tl.uint32)
    b1 = tl.load(gs_ptr + 1).to(tl.uint32)
    b2 = tl.load(gs_ptr + 2).to(tl.uint32)
    b3 = tl.load(gs_ptr + 3).to(tl.uint32)
    g_scale = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.float32, bitcast=True)

    v = vt * BV + tl.arange(0, BV)
    v_mask = v[:, None] < DV

    NUM_BLOCKS: tl.constexpr = DK // 16
    pair_offs = tl.arange(0, DK // 2)
    data_ptr = base + (head * DV + v[:, None]) * (DK // 2) + pair_offs[None, :]
    raw = tl.load(data_ptr, mask=v_mask, other=0).to(tl.uint32)

    scale_offs = tl.arange(0, NUM_BLOCKS)
    scale_ptr = (
        base + DATA_BYTES + (head * DV + v[:, None]) * NUM_BLOCKS + scale_offs[None, :]
    )
    b_scale_nb = (
        tl.load(scale_ptr, mask=v_mask, other=0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * g_scale
    )
    b_scale = tl.reshape(
        tl.broadcast_to(b_scale_nb[:, :, None], (BV, NUM_BLOCKS, 8)),
        (BV, DK // 2),
    )
    lo = decode_nvfp4_e2m1(raw & 15) * b_scale
    hi = decode_nvfp4_e2m1((raw >> 4) & 15) * b_scale
    out = tl.interleave(lo, hi).to(tl.bfloat16)

    k_offs = tl.arange(0, DK)
    dst_ptr = (
        Dst
        + layer.to(tl.int64) * DST_LAYER_STRIDE
        + dst * DST_SLOT_STRIDE
        + (head * DV + v[:, None]) * DK
        + k_offs[None, :]
    )
    tl.store(dst_ptr, out, mask=v_mask)


def decode_nvfp4_to_active(
    packed: torch.Tensor,
    dst_temporal: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    data_bytes: int,
    scale_bytes: int,
) -> bool:
    """Zero-allocation multi-layer Triton decode from ``packed[:, src_slots]``
    directly into ``dst_temporal[:, dst_slots]``. Returns False if shape is unsupported."""
    num_layers, _, hv, dv, dk = dst_temporal.shape
    if (dk & (dk - 1)) != 0 or dk > 256 or dk % 16 != 0:
        return False
    if (
        dst_temporal.dtype != torch.bfloat16
        or dst_temporal.stride(4) != 1
        or dst_temporal.stride(3) != dk
        or dst_temporal.stride(2) != dv * dk
    ):
        return False
    n_items = int(src_slots.numel())
    if n_items == 0:
        return True
    bv = 16 if dk >= 128 else 32
    grid = (num_layers * n_items * hv, triton.cdiv(dv, bv))
    nvfp4_decode_to_active_full_k_kernel[grid](
        packed,
        dst_temporal,
        src_slots,
        dst_slots,
        n_items,
        HV=hv,
        DV=dv,
        DK=dk,
        BV=bv,
        PACKED_LAYER_STRIDE=packed.stride(0),
        PACKED_SLOT_STRIDE=packed.stride(1),
        DST_LAYER_STRIDE=dst_temporal.stride(0),
        DST_SLOT_STRIDE=dst_temporal.stride(1),
        DATA_BYTES=data_bytes,
        SCALE_BYTES=scale_bytes,
        num_warps=4,
        num_stages=1,
    )
    return True


@triton.jit(do_not_specialize=["active_bs", "BUFFER_BS"])
def _masked_copy_slot_rows_kernel(
    Src,
    Dst,
    Mask,
    SrcSlots,
    DstSlots,
    active_bs,
    ROW_ELEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BUFFER_BS,
    SRC_LAYER_STRIDE: tl.constexpr,
    SRC_SLOT_STRIDE: tl.constexpr,
    DST_LAYER_STRIDE: tl.constexpr,
    DST_SLOT_STRIDE: tl.constexpr,
):
    lb, tile = tl.program_id(0), tl.program_id(1)
    layer = lb // BUFFER_BS
    batch = lb % BUFFER_BS
    if batch >= active_bs:
        return
    m = tl.load(Mask + batch)
    src = tl.load(SrcSlots + batch).to(tl.int64)
    dst = tl.load(DstSlots + batch).to(tl.int64)
    if (m == 0) | (src < 0) | (dst < 0):
        return
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    omask = offs < ROW_ELEMS
    vals = tl.load(
        Src + layer.to(tl.int64) * SRC_LAYER_STRIDE + src * SRC_SLOT_STRIDE + offs,
        omask,
        0,
    )
    tl.store(
        Dst + layer.to(tl.int64) * DST_LAYER_STRIDE + dst * DST_SLOT_STRIDE + offs,
        vals.to(Dst.dtype.element_ty),
        omask,
    )


def copy_active_conv_masked(
    src_conv: torch.Tensor,
    dst_conv: torch.Tensor,
    mask: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
) -> None:
    """Asynchronously copy masked conv state rows [L, S, ...] without CPU-GPU sync."""
    active_bs = int(mask.shape[0])
    if active_bs == 0:
        return
    num_layers = src_conv.shape[0]
    row_elems = src_conv[0, 0].numel()
    src_flat = src_conv.reshape(num_layers, src_conv.shape[1], row_elems)
    dst_flat = dst_conv.reshape(num_layers, dst_conv.shape[1], row_elems)
    block_size = 256
    grid = (num_layers * active_bs, triton.cdiv(row_elems, block_size))
    _masked_copy_slot_rows_kernel[grid](
        src_flat,
        dst_flat,
        mask,
        src_slots,
        dst_slots,
        active_bs,
        ROW_ELEMS=row_elems,
        BLOCK_SIZE=block_size,
        BUFFER_BS=active_bs,
        SRC_LAYER_STRIDE=src_flat.stride(0),
        SRC_SLOT_STRIDE=src_flat.stride(1),
        DST_LAYER_STRIDE=dst_flat.stride(0),
        DST_SLOT_STRIDE=dst_flat.stride(1),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["n_items"])
def nvfp4_encode_layer_amax_kernel(
    Src,
    DstSlots,
    AmaxI32,
    n_items,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SRC_ITEM_STRIDE: tl.constexpr,
):
    vt, kt, ih = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    item, head = ih // HV, ih % HV
    if item >= n_items:
        return
    dst = tl.load(DstSlots + item).to(tl.int64)
    if dst < 0:
        return
    v = vt * BV + tl.arange(0, BV)
    k = kt * BK + tl.arange(0, BK)
    mask_vk = (v[:, None] < DV) & (k[None, :] < DK)
    ptr = (
        Src
        + item.to(tl.int64) * SRC_ITEM_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_vk, 0.0).to(tl.float32)
    tile_amax = tl.max(tl.abs(vals))
    tl.atomic_max(AmaxI32 + item, tile_amax.to(tl.int32, bitcast=True))


@triton.jit(do_not_specialize=["n_items", "layer"])
def nvfp4_encode_layer_pack_kernel(
    Src,
    Packed,
    DstSlots,
    AmaxI32,
    n_items,
    layer,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    SRC_ITEM_STRIDE: tl.constexpr,
    PACKED_LAYER_STRIDE: tl.constexpr,
    PACKED_SLOT_STRIDE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    vt, kt, ih = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    item, head = ih // HV, ih % HV
    if item >= n_items:
        return
    dst = tl.load(DstSlots + item).to(tl.int64)
    if dst < 0:
        return
    v = vt * BV + tl.arange(0, BV)
    k = kt * 16 + tl.arange(0, 16)
    mask_vk = (v[:, None] < DV) & (k[None, :] < DK)
    ptr = (
        Src
        + item.to(tl.int64) * SRC_ITEM_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_vk, 0.0).to(tl.float32)
    amax = tl.load(AmaxI32 + item).to(tl.float32, bitcast=True)
    global_scale = tl.maximum(amax, 1e-20) / 2688.0

    base = Packed + layer.to(tl.int64) * PACKED_LAYER_STRIDE + dst * PACKED_SLOT_STRIDE
    store_nvfp4_tile(
        base, vals, global_scale, v, vt, kt, head, BV, DV, DK, DATA_BYTES, SCALE_BYTES
    )


@triton.jit(do_not_specialize=["n_items", "layer"])
def nvfp4_encode_layer_pack_full_k_kernel(
    Src,
    Packed,
    DstSlots,
    AmaxI32,
    n_items,
    layer,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    SRC_ITEM_STRIDE: tl.constexpr,
    PACKED_LAYER_STRIDE: tl.constexpr,
    PACKED_SLOT_STRIDE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    vt, ih = tl.program_id(0), tl.program_id(1)
    item, head = ih // HV, ih % HV
    if item >= n_items:
        return
    dst = tl.load(DstSlots + item).to(tl.int64)
    if dst < 0:
        return
    v = vt * BV + tl.arange(0, BV)
    k = tl.arange(0, DK)
    mask_v = v[:, None] < DV
    ptr = (
        Src
        + item.to(tl.int64) * SRC_ITEM_STRIDE
        + (head * DV + v[:, None]) * DK
        + k[None, :]
    )
    vals = tl.load(ptr, mask_v, 0.0).to(tl.float32)
    amax = tl.load(AmaxI32 + item).to(tl.float32, bitcast=True)
    global_scale = tl.maximum(amax, 1e-20) / 2688.0

    base = Packed + layer.to(tl.int64) * PACKED_LAYER_STRIDE + dst * PACKED_SLOT_STRIDE
    store_nvfp4_full_k_tile(
        base, vals, global_scale, v, vt, head, BV, DV, DK, DATA_BYTES, SCALE_BYTES
    )


def encode_layer_states_to_nvfp4(
    src_states: torch.Tensor,
    packed: torch.Tensor,
    layer: int,
    dst_slots: torch.Tensor,
    data_bytes: int,
    scale_bytes: int,
    amax_buf: torch.Tensor,
) -> None:
    """Zero-allocation per-layer Triton encode from ``src_states [N, HV, DV, DK]``
    straight into ``packed[layer, dst_slots]``."""
    n_items, hv, dv, dk = src_states.shape
    if n_items == 0:
        return
    assert dk % 16 == 0, f"NVFP4 requires DK divisible by 16, got {dk}"
    if (
        src_states.stride(3) != 1
        or src_states.stride(2) != dk
        or src_states.stride(1) != dv * dk
    ):
        src_states = src_states.contiguous()
    dst_s = dst_slots.to(device=packed.device, dtype=torch.int64).contiguous()
    amax_slice = amax_buf[:n_items]
    amax_slice.zero_()

    full_k = (dk & (dk - 1)) == 0 and dk <= 256
    bk_amax = dk if full_k else 32
    bv_amax = 16 if (full_k and dk >= 128) else 32
    grid_amax = (triton.cdiv(dv, bv_amax), triton.cdiv(dk, bk_amax), n_items * hv)
    nvfp4_encode_layer_amax_kernel[grid_amax](
        src_states,
        dst_s,
        amax_slice,
        n_items,
        HV=hv,
        DV=dv,
        DK=dk,
        BK=bk_amax,
        BV=bv_amax,
        SRC_ITEM_STRIDE=src_states.stride(0),
        num_warps=4,
        num_stages=1,
    )

    if full_k:
        bv_pack = 16 if dk >= 128 else 32
        grid_pack = (triton.cdiv(dv, bv_pack), n_items * hv)
        nvfp4_encode_layer_pack_full_k_kernel[grid_pack](
            src_states,
            packed,
            dst_s,
            amax_slice,
            n_items,
            layer,
            HV=hv,
            DV=dv,
            DK=dk,
            BV=bv_pack,
            SRC_ITEM_STRIDE=src_states.stride(0),
            PACKED_LAYER_STRIDE=packed.stride(0),
            PACKED_SLOT_STRIDE=packed.stride(1),
            DATA_BYTES=data_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=4,
            num_stages=1,
        )
    else:
        grid_pack = (triton.cdiv(dv, 32), dk // 16, n_items * hv)
        nvfp4_encode_layer_pack_kernel[grid_pack](
            src_states,
            packed,
            dst_s,
            amax_slice,
            n_items,
            layer,
            HV=hv,
            DV=dv,
            DK=dk,
            BV=32,
            SRC_ITEM_STRIDE=src_states.stride(0),
            PACKED_LAYER_STRIDE=packed.stride(0),
            PACKED_SLOT_STRIDE=packed.stride(1),
            DATA_BYTES=data_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=4,
            num_stages=1,
        )
