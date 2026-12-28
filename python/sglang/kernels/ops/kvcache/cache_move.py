from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_cpu
from sglang.srt.utils.custom_op import register_custom_op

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
    dst_k_row_stride,
    dst_v_row_stride,
    block_size,
    ROW_BYTES: tl.constexpr,
    BYTES_PER_TILE: tl.constexpr,
    PAGE: tl.constexpr = 1,
    HEAD_BYTES: tl.constexpr = 1,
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

    # HND pages [pages, heads, PAGE, head]; PAGE == 1 is the slot-row layout.
    dst_off = (
        (byte_off // HEAD_BYTES) * (PAGE * HEAD_BYTES)
        + byte_off % HEAD_BYTES
        + (loc % PAGE) * HEAD_BYTES
    )
    loc = loc // PAGE

    src_k_row_ptr = src_k_ptr + src_row * src_k_row_stride + byte_off
    src_v_row_ptr = src_v_ptr + src_row * src_v_row_stride + byte_off
    dst_k_row_ptr = dst_k_ptr + loc * dst_k_row_stride + dst_off
    dst_v_row_ptr = dst_v_ptr + loc * dst_v_row_stride + dst_off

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
def _to_fp8_keep_nan_sign(val, FP8_DTYPE: tl.constexpr):
    """Cast to FP8 with eager torch's NaN bytes, 0x7F for +NaN and 0xFF for -NaN;
    gfx1250's convert writes 0xFF for both."""
    bits = val.to(FP8_DTYPE).to(tl.uint8, bitcast=True)
    if val.dtype.primitive_bitwidth == 32:
        sign = (val.to(tl.uint32, bitcast=True) >> 31).to(tl.uint8)
    else:
        sign = (val.to(tl.uint16, bitcast=True) >> 15).to(tl.uint8)
    bits = tl.where(val != val, (sign << 7) | 0x7F, bits)
    return bits.to(FP8_DTYPE, bitcast=True)


@triton.jit
def _div_kv_scale(
    val,
    scale,
    SCALE_IS_TENSOR: tl.constexpr,
    DTYPE: tl.constexpr,
    IS_GFX1250: tl.constexpr = False,
):
    """``val`` (of dtype ``DTYPE``) divided as eager ``val.div_(scale)`` does.

    A 0-dim device tensor is rounded to ``DTYPE`` first and the division is
    correctly rounded; a host scalar multiplies by its rounded FP32 reciprocal,
    which is exact at 1.0 (no scale).
    """
    val = val.to(tl.float32)
    if SCALE_IS_TENSOR:
        val = tl.div_rn(val, scale.to(DTYPE).to(tl.float32))
    else:
        val = val * tl.div_rn(1.0, scale)
    if IS_GFX1250:
        # An opaque copy. LLVM otherwise folds the multiply and the BF16/FP16 round
        # into one v_fma_mixlo, which rounds once where eager rounds twice.
        val = tl.inline_asm_elementwise(
            "v_mov_b32 $0, $1", "=v,v", [val], dtype=tl.float32, is_pure=True, pack=1
        )
    return val.to(DTYPE)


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
    dst_k_row_stride,
    dst_v_row_stride,
    block_size,
    ROW_ELEMS: tl.constexpr,
    ELEMS_PER_TILE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr = False,
    V_SCALE_IS_TENSOR: tl.constexpr = False,
    PAGE: tl.constexpr = 1,
    HEAD_ELEMS: tl.constexpr = 1,
    IS_GFX1250: tl.constexpr = False,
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

    # HND pages [pages, heads, PAGE, head]; PAGE == 1 is the slot-row layout.
    dst_off = (
        (elem_off // HEAD_ELEMS) * (PAGE * HEAD_ELEMS)
        + elem_off % HEAD_ELEMS
        + (loc % PAGE) * HEAD_ELEMS
    )
    loc = loc // PAGE

    src_k_row_ptr = src_k_ptr + src_row * src_k_row_stride + elem_off
    src_v_row_ptr = src_v_ptr + src_row * src_v_row_stride + elem_off
    dst_k_row_ptr = dst_k_ptr + loc * dst_k_row_stride + dst_off
    dst_v_row_ptr = dst_v_ptr + loc * dst_v_row_stride + dst_off

    k_val = tl.load(src_k_row_ptr, mask=mask_elem, other=0)
    k_val = _div_kv_scale(
        k_val, k_scale, K_SCALE_IS_TENSOR, src_k_ptr.dtype.element_ty, IS_GFX1250
    )
    k_val = _saturate_to_fp8_range(k_val, FP8_MAX, src_k_ptr.dtype.element_ty)
    if IS_GFX1250:
        k_val = _to_fp8_keep_nan_sign(k_val, dst_k_ptr.dtype.element_ty)
    else:
        k_val = k_val.to(dst_k_ptr.dtype.element_ty)
    v_val = tl.load(src_v_row_ptr, mask=mask_elem, other=0)
    v_val = _div_kv_scale(
        v_val, v_scale, V_SCALE_IS_TENSOR, src_v_ptr.dtype.element_ty, IS_GFX1250
    )
    v_val = _saturate_to_fp8_range(v_val, FP8_MAX, src_v_ptr.dtype.element_ty)
    if IS_GFX1250:
        v_val = _to_fp8_keep_nan_sign(v_val, dst_v_ptr.dtype.element_ty)
    else:
        v_val = v_val.to(dst_v_ptr.dtype.element_ty)

    tl.store(dst_k_row_ptr, k_val, mask=mask_elem)
    tl.store(dst_v_row_ptr, v_val, mask=mask_elem)


# debug=True keeps the slot bound check in normal builds, as in store_cache.
@triton.jit(debug=True)
def _store_cache_fp8_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    loc_ptr,
    k_scale,
    v_scale,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    k_cache_stride,
    v_cache_stride,
    size_limit,
    HEADS: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    K_IS_SCALED: tl.constexpr,
    V_IS_SCALED: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
):
    """``HEADS`` heads of one token per program (see store_cache_fp8)."""
    # int64 row offsets: in int32, a long prompt's K/V rows (views into a wide qkv
    # row) and slots past 2 GiB of the per-layer pool overflow.
    t = tl.program_id(0).to(tl.int64)
    loc = tl.load(loc_ptr + t).to(tl.int64)
    tl.device_assert(
        loc >= 0 and loc < size_limit, "store_cache_fp8: slot out of range"
    )
    if loc == 0:
        return
    if K_SCALE_IS_TENSOR:
        k_scale = tl.load(k_scale)
    if V_SCALE_IS_TENSOR:
        v_scale = tl.load(v_scale)

    # No clamp before the casts: Triton's e4m3 cast saturates on CUDA, as eager's.
    h = (tl.program_id(1) * HEADS + tl.arange(0, HEADS))[:, None]
    dk = tl.arange(0, DK)[None, :]
    k = tl.load(k_ptr + t * k_stride_t + h * k_stride_h + dk)
    if K_IS_SCALED:
        k = _div_kv_scale(k, k_scale, K_SCALE_IS_TENSOR, k_ptr.dtype.element_ty)
    tl.store(
        k_cache_ptr + loc * k_cache_stride + h * DK + dk,
        k.to(k_cache_ptr.dtype.element_ty),
    )
    dv = tl.arange(0, DV)[None, :]
    v = tl.load(v_ptr + t * v_stride_t + h * v_stride_h + dv)
    if V_IS_SCALED:
        v = _div_kv_scale(v, v_scale, V_SCALE_IS_TENSOR, v_ptr.dtype.element_ty)
    tl.store(
        v_cache_ptr + loc * v_cache_stride + h * DV + dv,
        v.to(v_cache_ptr.dtype.element_ty),
    )


# A custom op, so torch.compile sees K/V cache writes: traced as a raw Triton
# launch, functionalization clones both caches on every call.
@register_custom_op(mutates_args=["k_cache", "v_cache"])
def store_cache_fp8(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    *,
    k_scale_host: float = 1.0,
    v_scale_host: float = 1.0,
    size_limit: int = 0,
) -> None:
    """``store_cache`` for an e4m3 cache fed BF16/FP16 K/V: divide by the scale,
    cast and scatter in one launch, byte-identical to the eager
    ``x.div_(scale).to(float8_e4m3fn)`` followed by ``store_cache``.

    Coverage: CUDA SM89+ (Triton has no FP8 conversion below), e4m3 only (an
    eager e5m2 cast overflows to inf, this one saturates), token-major slot rows,
    power-of-two head dims. ``set_kv_buffer_prefix_valid_tiled_fp8`` is the
    variant for a padded [batch, block] slot table; it has no padding slot,
    bounds check, strided source or asymmetric K/V width.

    Args:
        k (torch.Tensor): Keys [tokens, heads, DK], contiguous in the last dim.
        v (torch.Tensor): Values [tokens, heads, DV], contiguous in the last dim.
        k_cache (torch.Tensor): Key cache rows [slots, ...], one byte an element.
        v_cache (torch.Tensor): Value cache rows [slots, ...].
        indices (torch.Tensor): Slot of each token, contiguous. Slot 0 is the
            reserved padding slot: writes to it are skipped.
        k_scale (torch.Tensor): 0-dim CUDA key scale; ``k_scale_host`` when None.
        v_scale (torch.Tensor): 0-dim CUDA value scale; ``v_scale_host`` when None.
        k_scale_host (float): Host key scale, 1.0 for no scale.
        v_scale_host (float): Host value scale, 1.0 for no scale.
        size_limit (int): Valid slot bound, the cache row count when 0. A slot
            outside [0, size_limit) fails a device assert.
    """
    n, h, dk = k.shape
    dv = v.shape[-1]
    if n == 0:
        return
    # The largest power of two that divides the head count, in blocks of at most
    # 1024 elements: larger ones slow down small decode batches (few programs, each
    # with more to do), smaller ones long prefills (launch overhead).
    heads = min(h & -h, max(1, 1024 // max(dk, dv)))
    # Typed here, not by the caller: given a dtype view as the mutated argument,
    # torch.compile clones the cache again.
    k_cache = k_cache.view(torch.float8_e4m3fn)
    v_cache = v_cache.view(torch.float8_e4m3fn)
    _store_cache_fp8_kernel[(n, h // heads)](
        k,
        v,
        k_cache,
        v_cache,
        indices,
        k_scale_host if k_scale is None else k_scale,
        v_scale_host if v_scale is None else v_scale,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_cache.stride(0),
        v_cache.stride(0),
        size_limit or k_cache.shape[0],
        HEADS=heads,
        DK=dk,
        DV=dv,
        K_IS_SCALED=k_scale is not None or k_scale_host != 1.0,
        V_IS_SCALED=v_scale is not None or v_scale_host != 1.0,
        K_SCALE_IS_TENSOR=k_scale is not None,
        V_SCALE_IS_TENSOR=v_scale is not None,
        num_warps=4,
    )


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
