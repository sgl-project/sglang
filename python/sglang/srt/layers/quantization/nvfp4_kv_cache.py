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
    k_src_stride_t,
    k_src_stride_h,
    v_src_stride_t,
    v_src_stride_h,
    k_scale_src_stride_t,
    k_scale_src_stride_h,
    v_scale_src_stride_t,
    v_scale_src_stride_h,
    k_dst_stride_t,
    k_dst_stride_h,
    v_dst_stride_t,
    v_dst_stride_h,
    k_scale_linear_stride_t,
    k_scale_linear_stride_h,
    v_scale_linear_stride_t,
    v_scale_linear_stride_h,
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
    k_src_base = token_idx * k_src_stride_t + head_idx * k_src_stride_h
    v_src_base = token_idx * v_src_stride_t + head_idx * v_src_stride_h
    k_dst_base = slot * k_dst_stride_t + head_idx * k_dst_stride_h
    v_dst_base = slot * v_dst_stride_t + head_idx * v_dst_stride_h
    k_packed = tl.load(k_src + k_src_base + packed_offsets, mask=packed_mask)
    v_packed = tl.load(v_src + v_src_base + packed_offsets, mask=packed_mask)
    tl.store(k_dst + k_dst_base + packed_offsets, k_packed, mask=packed_mask)
    tl.store(v_dst + v_dst_base + packed_offsets, v_packed, mask=packed_mask)

    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    scale_mask = scale_offsets < scale_dim
    k_scale_src_base = (
        token_idx * k_scale_src_stride_t + head_idx * k_scale_src_stride_h
    )
    v_scale_src_base = (
        token_idx * v_scale_src_stride_t + head_idx * v_scale_src_stride_h
    )
    k_scale = tl.load(k_scale_src + k_scale_src_base + scale_offsets, mask=scale_mask)
    v_scale = tl.load(v_scale_src + v_scale_src_base + scale_offsets, mask=scale_mask)

    if STORE_LINEAR:
        k_scale_dst_base = (
            slot * k_scale_linear_stride_t + head_idx * k_scale_linear_stride_h
        )
        v_scale_dst_base = (
            slot * v_scale_linear_stride_t + head_idx * v_scale_linear_stride_h
        )
        tl.store(
            k_scale_linear_dst + k_scale_dst_base + scale_offsets,
            k_scale,
            mask=scale_mask,
        )
        tl.store(
            v_scale_linear_dst + v_scale_dst_base + scale_offsets,
            v_scale,
            mask=scale_mask,
        )

    if STORE_NATIVE:
        page = slot // page_size
        token_offset = slot % page_size
        native_page_head_base = ((page * num_heads + head_idx) * page_size) * scale_dim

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


def _check_last_dim_contiguous(tensor: torch.Tensor, name: str) -> None:
    if tensor.shape[-1] > 1 and tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along the last dimension, got "
            f"shape={tuple(tensor.shape)}, stride={tensor.stride()}."
        )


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

    if k_src.ndim != 3 or v_src.ndim != 3:
        raise ValueError(
            f"Expected 3D packed K/V sources, got {k_src.shape} and {v_src.shape}."
        )
    if k_scale_src.ndim != 3 or v_scale_src.ndim != 3:
        raise ValueError(
            "Expected 3D NVFP4 K/V scale sources, got "
            f"{k_scale_src.shape} and {v_scale_src.shape}."
        )
    if k_dst.ndim != 3 or v_dst.ndim != 3:
        raise ValueError(
            f"Expected 3D packed K/V destinations, got {k_dst.shape} and {v_dst.shape}."
        )
    if loc.ndim != 1:
        raise ValueError(f"Expected 1D loc tensor, got shape {tuple(loc.shape)}.")

    num_tokens, num_heads, packed_dim = k_src.shape
    scale_dim = k_scale_src.shape[-1]
    if store_native:
        if page_size <= 0 or page_size % 4 != 0:
            raise ValueError(
                f"Native NVFP4 requires positive page_size divisible by 4, got {page_size}."
            )
        if scale_dim <= 0 or scale_dim % 4 != 0:
            raise ValueError(
                "Native NVFP4 requires positive head_dim divisible by 64; "
                f"got scale_dim={scale_dim} (head_dim={scale_dim * 16})."
            )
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
    if k_dst.shape[1:] != (num_heads, packed_dim) or v_dst.shape[1:] != (
        num_heads,
        packed_dim,
    ):
        raise ValueError(
            "Unexpected K/V destination shapes: "
            f"K={k_dst.shape}, V={v_dst.shape}, expected trailing={(num_heads, packed_dim)}."
        )
    if loc.numel() != num_tokens:
        raise ValueError(f"loc has {loc.numel()} entries for {num_tokens} KV rows.")

    _check_last_dim_contiguous(k_src, "k_src")
    _check_last_dim_contiguous(v_src, "v_src")
    _check_last_dim_contiguous(k_scale_src, "k_scale_src")
    _check_last_dim_contiguous(v_scale_src, "v_scale_src")
    _check_last_dim_contiguous(k_dst, "k_dst")
    _check_last_dim_contiguous(v_dst, "v_dst")

    if store_linear:
        assert k_scale_linear_dst is not None and v_scale_linear_dst is not None
        if k_scale_linear_dst.ndim != 3 or v_scale_linear_dst.ndim != 3:
            raise ValueError(
                "Expected 3D linear NVFP4 K/V scale destinations, got "
                f"{k_scale_linear_dst.shape} and {v_scale_linear_dst.shape}."
            )
        if k_scale_linear_dst.shape[1:] != (
            num_heads,
            scale_dim,
        ) or v_scale_linear_dst.shape[1:] != (num_heads, scale_dim):
            raise ValueError(
                "Unexpected linear NVFP4 scale destination shapes: "
                f"K={k_scale_linear_dst.shape}, V={v_scale_linear_dst.shape}, "
                f"expected trailing={(num_heads, scale_dim)}."
            )
        _check_last_dim_contiguous(k_scale_linear_dst, "k_scale_linear_dst")
        _check_last_dim_contiguous(v_scale_linear_dst, "v_scale_linear_dst")

    if store_native:
        assert k_scale_native_dst is not None and v_scale_native_dst is not None
        if (
            k_scale_native_dst.ndim != 4
            or k_scale_native_dst.shape != v_scale_native_dst.shape
            or k_scale_native_dst.shape[1:] != (num_heads, page_size, scale_dim)
        ):
            raise ValueError(
                "Expected matching contiguous [pages, heads, page_size, scale_dim] "
                f"native scale buffers with trailing={(num_heads, page_size, scale_dim)}, "
                f"got K={k_scale_native_dst.shape}, V={v_scale_native_dst.shape}."
            )
        if (
            not k_scale_native_dst.is_contiguous()
            or not v_scale_native_dst.is_contiguous()
        ):
            raise ValueError(
                "Native NVFP4 K/V scale destination buffers must be contiguous."
            )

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
        loc_stride=loc.stride(0),
        k_src_stride_t=k_src.stride(0),
        k_src_stride_h=k_src.stride(1),
        v_src_stride_t=v_src.stride(0),
        v_src_stride_h=v_src.stride(1),
        k_scale_src_stride_t=k_scale_src.stride(0),
        k_scale_src_stride_h=k_scale_src.stride(1),
        v_scale_src_stride_t=v_scale_src.stride(0),
        v_scale_src_stride_h=v_scale_src.stride(1),
        k_dst_stride_t=k_dst.stride(0),
        k_dst_stride_h=k_dst.stride(1),
        v_dst_stride_t=v_dst.stride(0),
        v_dst_stride_h=v_dst.stride(1),
        k_scale_linear_stride_t=linear_k.stride(0) if store_linear else 0,
        k_scale_linear_stride_h=linear_k.stride(1) if store_linear else 0,
        v_scale_linear_stride_t=linear_v.stride(0) if store_linear else 0,
        v_scale_linear_stride_h=linear_v.stride(1) if store_linear else 0,
        num_heads=num_heads,
        packed_dim=packed_dim,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_PACKED=max(1, triton.next_power_of_2(packed_dim)),
        BLOCK_SCALE=max(1, triton.next_power_of_2(scale_dim)),
        STORE_LINEAR=store_linear,
        STORE_NATIVE=store_native,
        num_warps=4,
    )


@triton.jit
def _gather_nvfp4_native_scales_kernel(
    k_scale,
    v_scale,
    k_stage,
    v_stage,
    tgt_loc,
    src_loc,
    tgt_loc_stride,
    src_loc_stride,
    num_heads: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    move_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    target = tl.load(tgt_loc + move_idx * tgt_loc_stride).to(tl.int64)
    source = tl.load(src_loc + move_idx * src_loc_stride).to(tl.int64)
    if (target < 0) | (source < 0):
        return

    source_page = source // page_size
    source_token = source % page_size

    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    mask = scale_offsets < scale_dim
    source_base = ((source_page * num_heads + head_idx) * page_size) * scale_dim
    stage_base = (move_idx * num_heads + head_idx) * scale_dim

    k_values = tl.load(
        k_scale + source_base + source_token * scale_dim + scale_offsets, mask=mask
    )
    tl.store(k_stage + stage_base + scale_offsets, k_values, mask=mask)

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
    tl.store(v_stage + stage_base + scale_offsets, v_values, mask=mask)


@triton.jit
def _scatter_nvfp4_native_scales_kernel(
    k_scale,
    v_scale,
    k_stage,
    v_stage,
    tgt_loc,
    src_loc,
    tgt_loc_stride,
    src_loc_stride,
    num_heads: tl.constexpr,
    scale_dim: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    move_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    target = tl.load(tgt_loc + move_idx * tgt_loc_stride).to(tl.int64)
    source = tl.load(src_loc + move_idx * src_loc_stride).to(tl.int64)
    if (target < 0) | (source < 0):
        return

    target_page = target // page_size
    target_token = target % page_size

    scale_offsets = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    mask = scale_offsets < scale_dim
    target_base = ((target_page * num_heads + head_idx) * page_size) * scale_dim
    stage_base = (move_idx * num_heads + head_idx) * scale_dim

    k_values = tl.load(k_stage + stage_base + scale_offsets, mask=mask)
    tl.store(
        k_scale + target_base + target_token * scale_dim + scale_offsets,
        k_values,
        mask=mask,
    )

    scale_group = scale_dim // 4
    target_swizzled_token = (target_token // 4) * 4 + scale_offsets // scale_group
    target_swizzled_scale = (scale_offsets % scale_group) * 4 + target_token % 4
    v_values = tl.load(v_stage + stage_base + scale_offsets, mask=mask)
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
    """Move logical token scale rows between native HND/swizzled slots."""
    if tgt_loc.ndim != 1 or src_loc.ndim != 1:
        raise ValueError(
            "Expected 1D tgt_loc and src_loc tensors, got "
            f"{tuple(tgt_loc.shape)} and {tuple(src_loc.shape)}."
        )
    if tgt_loc.numel() != src_loc.numel():
        raise ValueError(
            f"tgt_loc and src_loc must have matching lengths, got "
            f"{tgt_loc.numel()} and {src_loc.numel()}."
        )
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
            "Native NVFP4 requires positive head_dim divisible by 64; "
            f"got scale_dim={scale_dim} (head_dim={scale_dim * 16})."
        )

    num_moves = tgt_loc.numel()
    if num_moves == 0 or num_heads == 0:
        return

    # Stage logical rows before scattering so overlapping tgt_loc/src_loc moves
    # (e.g., speculative-decoding compaction or slot permutations) never race.
    k_stage = torch.empty(
        (num_moves, num_heads, scale_dim),
        dtype=k_scale.dtype,
        device=k_scale.device,
    )
    v_stage = torch.empty(
        (num_moves, num_heads, scale_dim),
        dtype=v_scale.dtype,
        device=v_scale.device,
    )
    block_scale = triton.next_power_of_2(scale_dim)
    grid = (num_moves, num_heads)
    _gather_nvfp4_native_scales_kernel[grid](
        k_scale,
        v_scale,
        k_stage,
        v_stage,
        tgt_loc,
        src_loc,
        tgt_loc_stride=tgt_loc.stride(0),
        src_loc_stride=src_loc.stride(0),
        num_heads=num_heads,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_SCALE=block_scale,
        num_warps=1,
    )
    _scatter_nvfp4_native_scales_kernel[grid](
        k_scale,
        v_scale,
        k_stage,
        v_stage,
        tgt_loc,
        src_loc,
        tgt_loc_stride=tgt_loc.stride(0),
        src_loc_stride=src_loc.stride(0),
        num_heads=num_heads,
        scale_dim=scale_dim,
        page_size=page_size,
        BLOCK_SCALE=block_scale,
        num_warps=1,
    )
