# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Storage helpers for TRT-LLM GenMHA's native NVFP4 KV layout.

Packed K/V data stays in SGLang's slot-major NHD pool.  TRT-LLM permits the
outer data strides to be non-contiguous, so the backend can expose an HND view
without copying it.  Scale factors are stricter: the page/token and block-scale
dimensions must be contiguous, and V scales use a four-token interleave.  The
kernels below create and maintain that native scale view while preserving an
optional linear scale view used by FlashInfer's FP8-prefill compatibility path.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _row_offsets(row, head, columns, strides: tl.constexpr):
    return row * strides[0] + head * strides[1] + columns * strides[2]


@triton.jit
def _native_offsets(
    slot,
    head,
    scale,
    heads: tl.constexpr,
    page_size: tl.constexpr,
    scale_dim: tl.constexpr,
):
    page = slot // page_size
    token = slot % page_size
    base = (page * heads + head) * page_size * scale_dim
    # V interleaves the same scale from four consecutive tokens.
    k_offset = base + token * scale_dim + scale
    v_offset = base + (token // 4) * (4 * scale_dim) + scale * 4 + token % 4
    return k_offset, v_offset


def _validate_native_layout(k, v, page_size, scale_dim):
    if page_size <= 0 or page_size % 4 or scale_dim <= 0 or scale_dim % 4:
        raise ValueError(
            "Native NVFP4 page_size and scale_dim must be positive multiples of 4."
        )
    if not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Native NVFP4 scale buffers must be contiguous.")


@triton.jit
def _store_nvfp4_kv_kernel(
    k_src,
    v_src,
    k_scale_src,
    v_scale_src,
    loc,
    k_dst,
    v_dst,
    k_scale_linear_dst,
    v_scale_linear_dst,
    k_scale_native_dst,
    v_scale_native_dst,
    num_slots,
    loc_stride: tl.constexpr,
    src_strides: tl.constexpr,
    dst_strides: tl.constexpr,
    num_heads: tl.constexpr,
    packed_dim: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_PACKED: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
    STORE_LINEAR: tl.constexpr,
    STORE_NATIVE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    slot = tl.load(loc + token * loc_stride).to(tl.int64)
    valid = (slot >= 0) & (slot < num_slots)

    packed = tl.arange(0, BLOCK_PACKED).to(tl.int64)
    packed_mask = packed < packed_dim
    k = tl.load(
        k_src + _row_offsets(token, head, packed, src_strides[0]), mask=packed_mask
    )
    v = tl.load(
        v_src + _row_offsets(token, head, packed, src_strides[1]), mask=packed_mask
    )
    tl.store(
        k_dst + _row_offsets(slot, head, packed, dst_strides[0]),
        k,
        mask=valid & packed_mask,
    )
    tl.store(
        v_dst + _row_offsets(slot, head, packed, dst_strides[1]),
        v,
        mask=valid & packed_mask,
    )

    scale = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    mask = scale < scale_dim
    k_scale = tl.load(
        k_scale_src + _row_offsets(token, head, scale, src_strides[2]), mask=mask
    )
    v_scale = tl.load(
        v_scale_src + _row_offsets(token, head, scale, src_strides[3]), mask=mask
    )
    if STORE_LINEAR:
        tl.store(
            k_scale_linear_dst + _row_offsets(slot, head, scale, dst_strides[2]),
            k_scale,
            mask=valid & mask,
        )
        tl.store(
            v_scale_linear_dst + _row_offsets(slot, head, scale, dst_strides[3]),
            v_scale,
            mask=valid & mask,
        )

    if STORE_NATIVE:
        k_offset, v_offset = _native_offsets(
            slot, head, scale, num_heads, page_size, scale_dim
        )
        tl.store(k_scale_native_dst + k_offset, k_scale, mask=valid & mask)
        tl.store(v_scale_native_dst + v_offset, v_scale, mask=valid & mask)


def store_nvfp4_kv_cache(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    k_scale_src: torch.Tensor,
    v_scale_src: torch.Tensor,
    loc: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    k_scale_linear_dst: Optional[torch.Tensor],
    v_scale_linear_dst: Optional[torch.Tensor],
    k_scale_native_dst: Optional[torch.Tensor],
    v_scale_native_dst: Optional[torch.Tensor],
    page_size: int,
) -> None:
    """Scatter one layer of quantized K/V and both selected scale layouts."""
    if (k_scale_linear_dst is None) != (v_scale_linear_dst is None):
        raise ValueError("Linear NVFP4 K/V scale buffers must be provided together.")
    if (k_scale_native_dst is None) != (v_scale_native_dst is None):
        raise ValueError("Native NVFP4 K/V scale buffers must be provided together.")
    store_linear = k_scale_linear_dst is not None
    store_native = k_scale_native_dst is not None
    if not (store_linear or store_native):
        raise ValueError("At least one NVFP4 scale layout must be selected.")

    num_tokens, num_heads, packed_dim = k_src.shape
    scale_dim = k_scale_src.shape[-1]
    num_slots = k_dst.shape[0]
    if k_dst.shape != (num_slots, num_heads, packed_dim) or k_dst.shape != v_dst.shape:
        raise ValueError("Expected matching slot-major NVFP4 data buffers.")
    if store_linear:
        linear_shape = (num_slots, num_heads, scale_dim)
        if (
            k_scale_linear_dst.shape != linear_shape
            or v_scale_linear_dst.shape != linear_shape
        ):
            raise ValueError("Unexpected linear NVFP4 scale shape.")
    if store_native:
        _validate_native_layout(
            k_scale_native_dst, v_scale_native_dst, page_size, scale_dim
        )
        shape = (triton.cdiv(num_slots, page_size), num_heads, page_size, scale_dim)
        if k_scale_native_dst.shape != shape or v_scale_native_dst.shape != shape:
            raise ValueError("Unexpected native NVFP4 scale shape.")
    expected_data_shape = (num_tokens, num_heads, packed_dim)
    expected_scale_shape = (num_tokens, num_heads, scale_dim)
    if v_src.shape != expected_data_shape:
        raise ValueError(f"K/V packed shapes differ: {k_src.shape} vs {v_src.shape}.")
    if (
        k_scale_src.shape != expected_scale_shape
        or v_scale_src.shape != expected_scale_shape
    ):
        raise ValueError(
            "Unexpected NVFP4 scale shapes: "
            f"K={k_scale_src.shape}, V={v_scale_src.shape}, expected={expected_scale_shape}."
        )
    if loc.ndim != 1 or loc.numel() != num_tokens:
        raise ValueError(f"loc has {loc.numel()} entries for {num_tokens} KV rows.")

    if num_tokens == 0 or num_heads == 0:
        return

    # Compile-time-false branches do not dereference these placeholder pointers.
    linear_k = k_scale_linear_dst if store_linear else k_dst
    linear_v = v_scale_linear_dst if store_linear else v_dst
    native_k = k_scale_native_dst if store_native else k_dst
    native_v = v_scale_native_dst if store_native else v_dst
    _store_nvfp4_kv_kernel[(num_tokens, num_heads)](
        k_src,
        v_src,
        k_scale_src,
        v_scale_src,
        loc,
        k_dst,
        v_dst,
        linear_k,
        linear_v,
        native_k,
        native_v,
        num_slots,
        loc_stride=loc.stride(0),
        src_strides=(
            k_src.stride(),
            v_src.stride(),
            k_scale_src.stride(),
            v_scale_src.stride(),
        ),
        dst_strides=(
            k_dst.stride(),
            v_dst.stride(),
            linear_k.stride(),
            linear_v.stride(),
        ),
        num_heads=num_heads,
        packed_dim=packed_dim,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_PACKED=triton.next_power_of_2(packed_dim),
        BLOCK_SCALE=triton.next_power_of_2(scale_dim),
        STORE_LINEAR=store_linear,
        STORE_NATIVE=store_native,
        num_warps=1,
    )


@triton.jit
def _move_nvfp4_native_scales_kernel(
    k_scale,
    v_scale,
    tgt_loc,
    src_loc,
    scratch,
    count,
    num_slots,
    tgt_stride: tl.constexpr,
    src_stride: tl.constexpr,
    heads: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK: tl.constexpr,
    SCATTER: tl.constexpr,
):
    # A head/scale column is disjoint from every other column even in V.
    column = tl.program_id(1)
    head = column // scale_dim
    scale = column % scale_dim
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(src_loc + row * src_stride, mask=row < count, other=-1).to(tl.int64)
    tgt = tl.load(tgt_loc + row * tgt_stride, mask=row < count, other=-1).to(tl.int64)
    valid = (src >= 0) & (src < num_slots) & (tgt >= 0) & (tgt < num_slots)
    if scratch is not None:
        temp = column.to(tl.int64) * count + row
        plane = count.to(tl.int64) * heads * scale_dim
    if SCATTER:
        k = tl.load(scratch + temp, mask=valid)
        v = tl.load(scratch + plane + temp, mask=valid)
    else:
        sk, sv = _native_offsets(src, head, scale, heads, page_size, scale_dim)
        k = tl.load(k_scale + sk, mask=valid)
        v = tl.load(v_scale + sv, mask=valid)

    if scratch is not None and not SCATTER:
        tl.store(scratch + temp, k, mask=valid)
        tl.store(scratch + plane + temp, v, mask=valid)
    else:
        if scratch is None:
            tl.debug_barrier()
        dk, dv = _native_offsets(tgt, head, scale, heads, page_size, scale_dim)
        tl.store(k_scale + dk, k, mask=valid)
        tl.store(v_scale + dv, v, mask=valid)


def move_nvfp4_native_scales(
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
) -> None:
    """Copy from a snapshot of the source slots. Valid targets must be unique."""
    if tgt_loc.ndim != 1 or tgt_loc.shape != src_loc.shape:
        raise ValueError("Expected equally sized source and target slot vectors.")
    if (
        k_scale.shape != v_scale.shape
        or k_scale.ndim != 4
        or k_scale.dtype != v_scale.dtype
    ):
        raise ValueError("Expected matching [pages, heads, page, scales] tensors.")
    pages, heads, page_size, scale_dim = k_scale.shape
    _validate_native_layout(k_scale, v_scale, page_size, scale_dim)
    count = tgt_loc.numel()
    if not count or not heads:
        return

    # One CTA can synchronize all reads of a short column. Longer moves
    # need a kernel boundary between gathering and scattering.
    block = min(triton.next_power_of_2(count), 1024)
    grid = (triton.cdiv(count, block), heads * scale_dim)
    scratch = None
    if count > block:
        scratch = k_scale.new_empty((2, heads, scale_dim, count))
    passes = (False, True) if scratch is not None else (False,)
    for scatter in passes:
        _move_nvfp4_native_scales_kernel[grid](
            k_scale,
            v_scale,
            tgt_loc,
            src_loc,
            scratch,
            count,
            pages * page_size,
            tgt_loc.stride(0),
            src_loc.stride(0),
            heads,
            scale_dim,
            page_size,
            block,
            scatter,
            num_warps=min(8, max(1, block // 32)),
        )
