import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.paged_rows import (
    head_offset,
    kernel_page_size,
    page_and_row_stride,
    paged_row_offset,
)
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()

if _is_cpu:
    from sgl_kernel import copy_all_layer_kv_cache_cpu


@triton.jit
def set_kv_buffer_prefix_valid_tiled(
    src_k_ptr,
    src_v_ptr,
    dst_k_ptr,
    dst_v_ptr,
    loc_2d_ptr,
    commit_len_ptr,
    src_k_row_stride,
    src_v_row_stride,
    dst_k_page_stride,
    dst_v_page_stride,
    block_size,
    ROW_BYTES: tl.constexpr,
    BYTES_PER_TILE: tl.constexpr,
    # Token loc's head h lands at (loc // PAGE) * page_stride
    # + (loc % PAGE) * TOKEN_STRIDE + h * HEAD_STRIDE, in bytes.
    PAGE: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
    HEAD_BYTES: tl.constexpr = 1,
    HEAD_STRIDE: tl.constexpr = 1,
):
    bid = tl.program_id(0)
    row = tl.program_id(1)
    tid = tl.program_id(2)

    commit_len = tl.load(commit_len_ptr + bid)
    if row >= commit_len:
        return

    byte_off = tid * BYTES_PER_TILE + tl.arange(0, BYTES_PER_TILE)
    mask_byte = byte_off < ROW_BYTES
    tl.multiple_of(byte_off, 16)

    src_row = bid * block_size + row
    # int64 slot offsets: an int32 loc overflows past 2 GiB of the per-layer pool.
    loc = tl.load(loc_2d_ptr + src_row).to(tl.int64)

    src_k_ptr = tl.cast(src_k_ptr, tl.pointer_type(tl.uint8))
    src_v_ptr = tl.cast(src_v_ptr, tl.pointer_type(tl.uint8))
    dst_k_ptr = tl.cast(dst_k_ptr, tl.pointer_type(tl.uint8))
    dst_v_ptr = tl.cast(dst_v_ptr, tl.pointer_type(tl.uint8))

    dst_off = (
        head_offset(byte_off // HEAD_BYTES, HEAD_STRIDE)
        + byte_off % HEAD_BYTES
        + (loc % PAGE) * TOKEN_STRIDE
    )
    loc = loc // PAGE

    src_k_row_ptr = src_k_ptr + src_row * src_k_row_stride + byte_off
    src_v_row_ptr = src_v_ptr + src_row * src_v_row_stride + byte_off
    dst_k_row_ptr = dst_k_ptr + loc * dst_k_page_stride + dst_off
    dst_v_row_ptr = dst_v_ptr + loc * dst_v_page_stride + dst_off

    k_val = tl.load(src_k_row_ptr, mask=mask_byte, other=0)
    v_val = tl.load(src_v_row_ptr, mask=mask_byte, other=0)
    tl.store(dst_k_row_ptr, k_val, mask=mask_byte)
    tl.store(dst_v_row_ptr, v_val, mask=mask_byte)


@triton.jit
def _saturate_to_fp8_range(val, FP8_MAX: tl.constexpr, DTYPE: tl.constexpr):
    """Clamp into the FP8 range, leaving NaN untouched.

    Mirrors ``saturate_to_fp8_range`` on the eager side. Comparisons against
    NaN are false, so a NaN input falls through both ``tl.where`` arms and
    still converts to the FP8 NaN encoding.

    Each arm casts back to ``DTYPE`` because the FP8_MAX literal is FP32 and
    would otherwise widen the result. Keeping the value in the source dtype
    matters: the final cast to FP8 must start from the same type it did before
    this clamp existed, or it can lower to a different conversion with its own
    tie-breaking in the FP8 subnormal range. The limit itself is exact in
    BF16/FP16/FP32, so the round trip loses nothing.
    """
    val = tl.where(val > FP8_MAX, FP8_MAX, val).to(DTYPE)
    return tl.where(val < -FP8_MAX, -FP8_MAX, val).to(DTYPE)


@triton.jit
def set_kv_buffer_prefix_valid_tiled_fp8(
    src_k_ptr,
    src_v_ptr,
    dst_k_ptr,
    dst_v_ptr,
    loc_2d_ptr,
    commit_len_ptr,
    k_scale,
    v_scale,
    src_k_row_stride,
    src_v_row_stride,
    dst_k_page_stride,
    dst_v_page_stride,
    block_size,
    ROW_ELEMS: tl.constexpr,
    ELEMS_PER_TILE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr = False,
    V_SCALE_IS_TENSOR: tl.constexpr = False,
    # As set_kv_buffer_prefix_valid_tiled's address, in elements.
    PAGE: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
    HEAD_ELEMS: tl.constexpr = 1,
    HEAD_STRIDE: tl.constexpr = 1,
):
    bid = tl.program_id(0)
    row = tl.program_id(1)
    tid = tl.program_id(2)

    commit_len = tl.load(commit_len_ptr + bid)
    if row >= commit_len:
        return

    elem_off = tid * ELEMS_PER_TILE + tl.arange(0, ELEMS_PER_TILE)
    mask_elem = elem_off < ROW_ELEMS

    src_row = bid * block_size + row
    # int64 slot offsets: an int32 loc overflows past 2 GiB of the per-layer pool.
    loc = tl.load(loc_2d_ptr + src_row).to(tl.int64)

    dst_off = (
        head_offset(elem_off // HEAD_ELEMS, HEAD_STRIDE)
        + elem_off % HEAD_ELEMS
        + (loc % PAGE) * TOKEN_STRIDE
    )
    loc = loc // PAGE

    src_k_row_ptr = src_k_ptr + src_row * src_k_row_stride + elem_off
    src_v_row_ptr = src_v_ptr + src_row * src_v_row_stride + elem_off
    dst_k_row_ptr = dst_k_ptr + loc * dst_k_page_stride + dst_off
    dst_v_row_ptr = dst_v_ptr + loc * dst_v_page_stride + dst_off

    # Tensor division rounds the divisor first and uses correctly rounded division.
    k_val = tl.load(src_k_row_ptr, mask=mask_elem, other=0).to(tl.float32)
    if K_SCALE_IS_TENSOR:
        k_scale = k_scale.to(src_k_ptr.dtype.element_ty).to(tl.float32)
        k_val = tl.div_rn(k_val, k_scale)
    else:
        # Eager host-scalar division multiplies by a rounded FP32 reciprocal.
        k_val = k_val * tl.div_rn(1.0, k_scale)
    k_val = k_val.to(src_k_ptr.dtype.element_ty)
    k_val = _saturate_to_fp8_range(k_val, FP8_MAX, src_k_ptr.dtype.element_ty)
    k_val = k_val.to(dst_k_ptr.dtype.element_ty)

    v_val = tl.load(src_v_row_ptr, mask=mask_elem, other=0).to(tl.float32)
    if V_SCALE_IS_TENSOR:
        v_scale = v_scale.to(src_v_ptr.dtype.element_ty).to(tl.float32)
        v_val = tl.div_rn(v_val, v_scale)
    else:
        v_val = v_val * tl.div_rn(1.0, v_scale)
    v_val = v_val.to(src_v_ptr.dtype.element_ty)
    v_val = _saturate_to_fp8_range(v_val, FP8_MAX, src_v_ptr.dtype.element_ty)
    v_val = v_val.to(dst_v_ptr.dtype.element_ty)

    tl.store(dst_k_row_ptr, k_val, mask=mask_elem)
    tl.store(dst_v_row_ptr, v_val, mask=mask_elem)


@triton.jit
def copy_all_layer_kv_cache_tiled(
    data_ptrs,
    strides,
    tgt_loc_ptr,
    src_loc_ptr,
    num_locs,
    num_locs_upper: tl.constexpr,
    BYTES_PER_TILE: tl.constexpr,
):
    """2D tiled kernel. Safe for in-place copy."""
    bid = tl.program_id(0)
    tid = tl.program_id(1)

    stride = tl.load(strides + bid).to(tl.int64)
    base_ptr = tl.load(data_ptrs + bid)
    base_ptr = tl.cast(base_ptr, tl.pointer_type(tl.uint8))

    byte_off = tid * BYTES_PER_TILE + tl.arange(0, BYTES_PER_TILE)
    mask_byte = byte_off < stride
    tl.multiple_of(byte_off, 16)

    loc_idx = tl.arange(0, num_locs_upper)
    mask_loc = loc_idx < num_locs

    # int64 offsets: a per-layer pool past 2 GiB overflows int32 slot offsets.
    src = tl.load(src_loc_ptr + loc_idx, mask=mask_loc, other=0).to(tl.int64)
    tgt = tl.load(tgt_loc_ptr + loc_idx, mask=mask_loc, other=0).to(tl.int64)

    src_ptr = base_ptr + src[:, None] * stride + byte_off[None, :]
    tgt_ptr = base_ptr + tgt[:, None] * stride + byte_off[None, :]

    mask = mask_loc[:, None] & mask_byte[None, :]
    vals = tl.load(src_ptr, mask=mask)
    tl.store(tgt_ptr, vals, mask=mask)


def copy_all_layer_kv_cache_func(
    data_ptrs: torch.Tensor,
    strides: torch.Tensor,
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
    num_locs: int,
    num_locs_upper: int,
    kv_copy_config: dict,
):
    if num_locs == 0:
        return
    if _is_cpu:
        copy_all_layer_kv_cache_cpu(
            data_ptrs,
            strides,
            tgt_loc[:num_locs],
            src_loc[:num_locs],
        )
        return
    grid = (data_ptrs.numel(), kv_copy_config["byte_tiles"])
    copy_all_layer_kv_cache_tiled[grid](
        data_ptrs,
        strides,
        tgt_loc,
        src_loc,
        num_locs,
        num_locs_upper,
        BYTES_PER_TILE=kv_copy_config["bytes_per_tile"],
        num_warps=kv_copy_config["num_warps"],
        num_stages=2,
    )


@triton.jit
def masked_set_kv_buffer_kernel(
    k_ptr,
    v_ptr,
    k_buffer_ptr,
    v_buffer_ptr,
    loc_ptr,
    mask_ptr,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    k_stride_B: tl.constexpr,
    k_stride_H: tl.constexpr,
    v_stride_B: tl.constexpr,
    v_stride_H: tl.constexpr,
    k_buffer_stride: tl.constexpr,
    v_buffer_stride: tl.constexpr,
    # Head h of token loc lands at paged_row_offset(loc, ...) + h * head_stride.
    k_buffer_head_stride: tl.constexpr,
    v_buffer_head_stride: tl.constexpr,
    k_buffer_page_stride: tl.constexpr,
    v_buffer_page_stride: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    do_write = tl.load(mask_ptr + pid) != 0
    if not do_write:
        return

    loc = tl.load(loc_ptr + pid)
    k_row_ptr = k_buffer_ptr + paged_row_offset(
        loc, k_buffer_page_stride, k_buffer_stride, PAGE_SIZE
    )
    v_row_ptr = v_buffer_ptr + paged_row_offset(
        loc, v_buffer_page_stride, v_buffer_stride, PAGE_SIZE
    )
    total = H * D
    num_chunks = tl.cdiv(total, CHUNK)

    for c in range(num_chunks):
        offs = tl.arange(0, CHUNK)
        idx = c * CHUNK + offs
        mask = idx < total
        row = idx // D
        col = idx % D

        key = tl.load(k_ptr + pid * k_stride_B + row * k_stride_H + col, mask=mask)
        k_head = head_offset(row, k_buffer_head_stride)
        tl.store(k_row_ptr + k_head + col, key, mask=mask)

        value = tl.load(v_ptr + pid * v_stride_B + row * v_stride_H + col, mask=mask)
        v_head = head_offset(row, v_buffer_head_stride)
        tl.store(v_row_ptr + v_head + col, value, mask=mask)


def masked_set_kv_buffer(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    loc: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Store ``cache_k[i]`` and ``cache_v[i]`` (``[n, heads, dim]``) at token
    ``loc[i]`` of ``k_buffer`` and ``v_buffer`` where ``mask[i]`` is set. The
    buffers are ``[slots, heads, dim]`` or ``[pages, page_size, heads, dim]``,
    their heads any stride apart (an HND pool's pages in token order)."""
    n, h, d = cache_k.shape
    page_size = kernel_page_size(k_buffer, v_buffer)
    k_page_stride, k_row_stride = page_and_row_stride(k_buffer, page_size)
    v_page_stride, v_row_stride = page_and_row_stride(v_buffer, page_size)
    masked_set_kv_buffer_kernel[(n,)](
        cache_k,
        cache_v,
        k_buffer,
        v_buffer,
        loc,
        mask,
        n,
        h,
        d,
        128,
        cache_k.stride(0),
        cache_k.stride(1),
        cache_v.stride(0),
        cache_v.stride(1),
        k_row_stride,
        v_row_stride,
        k_buffer.stride(-2),
        v_buffer.stride(-2),
        k_page_stride,
        v_page_stride,
        PAGE_SIZE=page_size,
    )
