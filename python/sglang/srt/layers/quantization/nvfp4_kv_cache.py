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


def _flatten_1d_indices(indices: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 1-D index tensor and its element stride without copying 1-D views."""
    if indices.ndim == 1:
        return indices, indices.stride(0)
    flat = indices.reshape(-1)
    return flat, flat.stride(0)


def _extract_kv_dst_strides(
    tensor: torch.Tensor, num_heads: int, dim: int, name: str
) -> tuple[int, int]:
    """Extract (slot_stride, head_stride) for a KV destination buffer."""
    if tensor.ndim == 3:
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} last dimension must be contiguous, got stride={tensor.stride(-1)}."
            )
        return tensor.stride(0), tensor.stride(1)
    if not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous when ndim != 3, "
            f"got shape={tuple(tensor.shape)}, stride={tensor.stride()}."
        )
    return num_heads * dim, dim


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
    loc_stride,
    k_dst_stride_s,
    k_dst_stride_h,
    v_dst_stride_s,
    v_dst_stride_h,
    num_heads: tl.constexpr,
    packed_dim: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_PACKED: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
    STORE_LINEAR: tl.constexpr,
    STORE_NATIVE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    slot = tl.load(loc + token_idx * loc_stride).to(tl.int64)
    if slot < 0:
        return

    packed_offsets = tl.arange(0, BLOCK_PACKED).to(tl.int64)
    packed_mask = packed_offsets < packed_dim
    src_packed_base = (token_idx * num_heads + head_idx) * packed_dim
    k_dst_base = slot * k_dst_stride_s + head_idx * k_dst_stride_h
    v_dst_base = slot * v_dst_stride_s + head_idx * v_dst_stride_h
    k_packed = tl.load(k_src + src_packed_base + packed_offsets, mask=packed_mask)
    v_packed = tl.load(v_src + src_packed_base + packed_offsets, mask=packed_mask)
    tl.store(k_dst + k_dst_base + packed_offsets, k_packed, mask=packed_mask)
    tl.store(v_dst + v_dst_base + packed_offsets, v_packed, mask=packed_mask)

    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    scale_mask = scale_offsets < scale_dim
    src_scale_base = (token_idx * num_heads + head_idx) * scale_dim
    k_scale = tl.load(k_scale_src + src_scale_base + scale_offsets, mask=scale_mask)
    v_scale = tl.load(v_scale_src + src_scale_base + scale_offsets, mask=scale_mask)

    if STORE_LINEAR:
        dst_scale_base = (slot * num_heads + head_idx) * scale_dim
        tl.store(
            k_scale_linear_dst + dst_scale_base + scale_offsets,
            k_scale,
            mask=scale_mask,
        )
        tl.store(
            v_scale_linear_dst + dst_scale_base + scale_offsets,
            v_scale,
            mask=scale_mask,
        )

    if STORE_NATIVE:
        page = slot // page_size
        token_offset = slot % page_size
        native_page_head_base = (page * num_heads + head_idx) * (page_size * scale_dim)

        k_native_offset = (
            native_page_head_base + token_offset * scale_dim + scale_offsets
        )
        tl.store(k_scale_native_dst + k_native_offset, k_scale, mask=scale_mask)

        scale_group = scale_dim // 4
        swizzled_token = (token_offset // 4) * 4 + scale_offsets // scale_group
        swizzled_scale = (scale_offsets % scale_group) * 4 + token_offset % 4
        v_native_offset = (
            native_page_head_base + swizzled_token * scale_dim + swizzled_scale
        )
        tl.store(v_scale_native_dst + v_native_offset, v_scale, mask=scale_mask)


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

    if k_src.ndim != 3:
        raise ValueError(f"Expected 3-D k_src [tokens, heads, dim], got {k_src.shape}.")
    num_tokens, num_heads, packed_dim = k_src.shape
    scale_dim = k_scale_src.shape[-1]
    if store_linear and (
        not k_scale_linear_dst.is_contiguous() or not v_scale_linear_dst.is_contiguous()
    ):
        raise ValueError("Linear NVFP4 K/V scale buffers must be contiguous.")
    if store_native:
        if page_size <= 0 or page_size % 4 != 0:
            raise ValueError(
                f"Native NVFP4 requires positive page_size divisible by 4, got {page_size}."
            )
        if scale_dim <= 0 or scale_dim % 4 != 0:
            raise ValueError(
                "Native NVFP4 requires head_dim divisible by 64; "
                f"got scale_dim={scale_dim} (head_dim={scale_dim * 16})."
            )
        if (
            not k_scale_native_dst.is_contiguous()
            or not v_scale_native_dst.is_contiguous()
        ):
            raise ValueError("Native NVFP4 K/V scale buffers must be contiguous.")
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
    if loc.numel() != num_tokens:
        raise ValueError(f"loc has {loc.numel()} entries for {num_tokens} KV rows.")

    k_dst_stride_s, k_dst_stride_h = _extract_kv_dst_strides(
        k_dst, num_heads, packed_dim, "k_dst"
    )
    v_dst_stride_s, v_dst_stride_h = _extract_kv_dst_strides(
        v_dst, num_heads, packed_dim, "v_dst"
    )

    if num_tokens == 0 or num_heads == 0 or packed_dim == 0 or scale_dim == 0:
        return

    if not k_src.is_contiguous():
        k_src = k_src.contiguous()
    if not v_src.is_contiguous():
        v_src = v_src.contiguous()
    if not k_scale_src.is_contiguous():
        k_scale_src = k_scale_src.contiguous()
    if not v_scale_src.is_contiguous():
        v_scale_src = v_scale_src.contiguous()
    loc_1d, loc_stride = _flatten_1d_indices(loc)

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
        loc_1d,
        k_dst,
        v_dst,
        linear_k,
        linear_v,
        native_k,
        native_v,
        loc_stride,
        k_dst_stride_s,
        k_dst_stride_h,
        v_dst_stride_s,
        v_dst_stride_h,
        num_heads=num_heads,
        packed_dim=packed_dim,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_PACKED=triton.next_power_of_2(packed_dim),
        BLOCK_SCALE=triton.next_power_of_2(scale_dim),
        STORE_LINEAR=store_linear,
        STORE_NATIVE=store_native,
        num_warps=4,
    )


@triton.jit
def _gather_nvfp4_native_scales_kernel(
    k_scale,
    v_scale,
    k_tmp,
    v_tmp,
    tgt_loc,
    src_loc,
    tgt_stride,
    src_stride,
    num_heads: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    move_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    target = tl.load(tgt_loc + move_idx * tgt_stride).to(tl.int64)
    source = tl.load(src_loc + move_idx * src_stride).to(tl.int64)
    if target < 0 or source < 0:
        return

    source_page, source_token = source // page_size, source % page_size
    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    mask = scale_offsets < scale_dim
    source_base = (source_page * num_heads + head_idx) * (page_size * scale_dim)
    tmp_base = (move_idx * num_heads + head_idx) * scale_dim

    k_values = tl.load(
        k_scale + source_base + source_token * scale_dim + scale_offsets, mask=mask
    )
    tl.store(k_tmp + tmp_base + scale_offsets, k_values, mask=mask)

    scale_group = scale_dim // 4
    source_swizzled_token = (source_token // 4) * 4 + scale_offsets // scale_group
    source_swizzled_scale = (scale_offsets % scale_group) * 4 + source_token % 4
    v_values = tl.load(
        v_scale
        + source_base
        + source_swizzled_token * scale_dim
        + source_swizzled_scale,
        mask=mask,
    )
    tl.store(v_tmp + tmp_base + scale_offsets, v_values, mask=mask)


@triton.jit
def _scatter_nvfp4_native_scales_kernel(
    k_scale,
    v_scale,
    k_tmp,
    v_tmp,
    tgt_loc,
    src_loc,
    tgt_stride,
    src_stride,
    num_heads: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    move_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    target = tl.load(tgt_loc + move_idx * tgt_stride).to(tl.int64)
    source = tl.load(src_loc + move_idx * src_stride).to(tl.int64)
    if target < 0 or source < 0:
        return

    target_page, target_token = target // page_size, target % page_size
    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    mask = scale_offsets < scale_dim
    target_base = (target_page * num_heads + head_idx) * (page_size * scale_dim)
    tmp_base = (move_idx * num_heads + head_idx) * scale_dim

    k_values = tl.load(k_tmp + tmp_base + scale_offsets, mask=mask)
    tl.store(
        k_scale + target_base + target_token * scale_dim + scale_offsets,
        k_values,
        mask=mask,
    )

    scale_group = scale_dim // 4
    target_swizzled_token = (target_token // 4) * 4 + scale_offsets // scale_group
    target_swizzled_scale = (scale_offsets % scale_group) * 4 + target_token % 4
    v_values = tl.load(v_tmp + tmp_base + scale_offsets, mask=mask)
    tl.store(
        v_scale
        + target_base
        + target_swizzled_token * scale_dim
        + target_swizzled_scale,
        v_values,
        mask=mask,
    )


def move_nvfp4_native_scales(
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
) -> None:
    """Move logical token scale rows between native HND/swizzled slots.

    Uses a two-pass gather-then-scatter so overlapping ``src_loc`` and
    ``tgt_loc`` (e.g., speculative-decoding slot compaction) never race across
    concurrent CTAs.
    """
    if k_scale.shape != v_scale.shape or k_scale.ndim != 4:
        raise ValueError(
            f"Expected matching [pages, heads, page, scales] tensors, got "
            f"{k_scale.shape} and {v_scale.shape}."
        )
    if not k_scale.is_contiguous() or not v_scale.is_contiguous():
        raise ValueError("Native NVFP4 K/V scale buffers must be contiguous.")
    _, num_heads, page_size, scale_dim = k_scale.shape
    if page_size <= 0 or page_size % 4 != 0:
        raise ValueError(
            f"Native NVFP4 requires positive page_size divisible by 4, got {page_size}."
        )
    if scale_dim <= 0 or scale_dim % 4 != 0:
        raise ValueError(
            f"Native NVFP4 requires positive scale_dim divisible by 4, got {scale_dim}."
        )
    if tgt_loc.numel() != src_loc.numel():
        raise ValueError(
            f"tgt_loc ({tgt_loc.numel()}) and src_loc ({src_loc.numel()}) "
            "must have the same number of elements."
        )
    num_moves = tgt_loc.numel()
    if num_moves == 0 or num_heads == 0:
        return

    tgt_1d, tgt_stride = _flatten_1d_indices(tgt_loc)
    src_1d, src_stride = _flatten_1d_indices(src_loc)
    tmp = torch.empty(
        (2, num_moves, num_heads, scale_dim),
        dtype=k_scale.dtype,
        device=k_scale.device,
    )
    k_tmp, v_tmp = tmp[0], tmp[1]
    block_scale = triton.next_power_of_2(scale_dim)
    grid = (num_moves, num_heads)
    _gather_nvfp4_native_scales_kernel[grid](
        k_scale,
        v_scale,
        k_tmp,
        v_tmp,
        tgt_1d,
        src_1d,
        tgt_stride,
        src_stride,
        num_heads=num_heads,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_SCALE=block_scale,
        num_warps=1,
    )
    _scatter_nvfp4_native_scales_kernel[grid](
        k_scale,
        v_scale,
        k_tmp,
        v_tmp,
        tgt_1d,
        src_1d,
        tgt_stride,
        src_stride,
        num_heads=num_heads,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_SCALE=block_scale,
        num_warps=1,
    )
