from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


@triton.jit
def reshape_and_cache_shuffle_5d(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    swa_slot_mapping_ptr,
    k_scale_ptr,
    v_scale_ptr,
    k_scale,
    v_scale,
    fp8_max,
    key_stride_token,
    key_stride_head,
    value_stride_token,
    value_stride_head,
    slot_mapping_stride,
    swa_slot_mapping_stride,
    num_heads,
    head_size,
    block_size,
    X: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SWA: tl.constexpr,
    QUANT: tl.constexpr,
    K_SCALE_IS_PTR: tl.constexpr,
    V_SCALE_IS_PTR: tl.constexpr,
):
    """Scatter per-token (num_tokens, num_heads, head_size) K/V into the
    SHUFFLE 5D "vectorized" KV cache layout used by aiter CK
    `mha_batch_prefill_func` and aiter `pa_decode_gluon`.

    K cache shape: (num_blocks, num_heads, head_size // X, block_size, X)
    V cache shape: (num_blocks, num_heads, block_size // X, head_size, X)
    where X = 16 // element_size (=8 for bf16/fp16, =16 for fp8).
    block_size must be divisible by X, and head_size must be divisible by X.

    With QUANT, the caches are fp8 and K/V are not: each value is divided by
    its per-tensor scale in fp32, saturated to +-fp8_max and cast as it is
    written. A scale is read from its pointer when *_SCALE_IS_PTR, else taken
    as the value given.

    Each program handles one token and a HEAD_BLOCK-wide slice of heads.
    """
    token_idx = tl.program_id(0).to(tl.int64)
    head_block_idx = tl.program_id(1).to(tl.int64)

    slot_idx = tl.load(slot_mapping_ptr + token_idx * slot_mapping_stride).to(tl.int64)
    if slot_idx < 0:
        return
    if HAS_SWA:
        slot_idx = tl.load(
            swa_slot_mapping_ptr + slot_idx * swa_slot_mapping_stride
        ).to(tl.int64)
        if slot_idx < 0:
            return

    block_size_i64 = tl.cast(block_size, tl.int64)
    head_size_i64 = tl.cast(head_size, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    block_idx = slot_idx // block_size_i64
    slot_in_page = slot_idx % block_size_i64
    page_outer = slot_in_page // X
    page_inner = slot_in_page % X

    head_idx = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK).to(tl.int64)
    head_mask = head_idx < num_heads_i64
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d < head_size_i64
    d_outer = d // X
    d_inner = d % X

    src_off = (
        token_idx * key_stride_token + head_idx[:, None] * key_stride_head + d[None, :]
    )
    src_mask = head_mask[:, None] & d_mask[None, :]
    k = tl.load(key_ptr + src_off, mask=src_mask, other=0.0)
    src_off_v = (
        token_idx * value_stride_token
        + head_idx[:, None] * value_stride_head
        + d[None, :]
    )
    v = tl.load(value_ptr + src_off_v, mask=src_mask, other=0.0)
    if QUANT:
        if K_SCALE_IS_PTR:
            k_scale = tl.load(k_scale_ptr).to(tl.float32)
        if V_SCALE_IS_PTR:
            v_scale = tl.load(v_scale_ptr).to(tl.float32)
        k = tl.clamp(k.to(tl.float32) / k_scale, -fp8_max, fp8_max)
        v = tl.clamp(v.to(tl.float32) / v_scale, -fp8_max, fp8_max)
    k = k.to(key_cache_ptr.dtype.element_ty)
    v = v.to(value_cache_ptr.dtype.element_ty)

    head_stride = head_size_i64 * block_size_i64
    layer_stride = num_heads_i64 * head_stride

    k_tgt = (
        block_idx * layer_stride
        + head_idx[:, None] * head_stride
        + d_outer[None, :] * block_size_i64 * X
        + slot_in_page * X
        + d_inner[None, :]
    )
    tl.store(key_cache_ptr + k_tgt, k, mask=src_mask)

    v_tgt = (
        block_idx * layer_stride
        + head_idx[:, None] * head_stride
        + page_outer * head_size_i64 * X
        + d[None, :] * X
        + page_inner
    )
    tl.store(value_cache_ptr + v_tgt, v, mask=src_mask)


def _scale_arg(
    scale: Optional[Union[float, torch.Tensor]], dummy: torch.Tensor
) -> Tuple[torch.Tensor, float, bool]:
    """(pointer, value, read from the pointer) for a per-tensor scale: a device
    tensor is read in the kernel, so no host sync breaks graph capture; a host
    tensor, a float or None (1.0) is passed by value."""
    if isinstance(scale, torch.Tensor) and scale.device.type != "cpu":
        return scale, 1.0, True
    value = 1.0 if scale is None else float(scale)
    return dummy, value, False


def launch_reshape_and_cache_shuffle_5d(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    swa_slot_mapping=None,
    k_scale: Optional[Union[float, torch.Tensor]] = None,
    v_scale: Optional[Union[float, torch.Tensor]] = None,
):
    """Launcher for reshape_and_cache_shuffle_5d.

    Args:
        key/value: (num_tokens, num_heads, head_size) source tensors
        key_cache: (num_blocks, num_heads, head_size//X, block_size, X)
        value_cache: (num_blocks, num_heads, block_size//X, head_size, X)
        slot_mapping: per-token destination slot in [0, num_blocks*block_size)
        k_scale/v_scale: per-tensor scales, used when the caches are fp8 and
            key/value are not: key / k_scale and value / v_scale are written,
            saturated to the fp8 range. A float, a one-element tensor or None (1.0).
    """
    assert key.dim() == 3 and value.dim() == 3, "K/V must be 3D (T, H, D)"
    num_tokens, num_heads, head_size = key.shape
    assert value.shape == key.shape, "K/V must share token-major shape"
    assert key.stride(-1) == 1 and value.stride(-1) == 1, (
        "K/V last dimension must be contiguous"
    )
    assert key_cache.dim() == 5 and value_cache.dim() == 5
    assert key_cache.is_contiguous() and value_cache.is_contiguous(), (
        "5D KV caches must be contiguous"
    )
    assert slot_mapping.dim() == 1 and slot_mapping.numel() == num_tokens, (
        f"slot_mapping must be 1D with {num_tokens} entries, got {slot_mapping.shape}"
    )
    if swa_slot_mapping is not None:
        assert swa_slot_mapping.dim() == 1, (
            f"swa_slot_mapping must be 1D, got {swa_slot_mapping.shape}"
        )
    num_blocks, kc_H, kc_D_over_X, block_size, X = key_cache.shape
    assert kc_H == num_heads and kc_D_over_X * X == head_size
    vb_blocks, vc_H, vc_page_over_X, vc_D, vc_X = value_cache.shape
    assert (
        vc_H == num_heads
        and vc_page_over_X * X == block_size
        and vc_D == head_size
        and vc_X == X
    )
    assert block_size % X == 0 and head_size % X == 0

    if num_tokens == 0 or num_heads == 0 or head_size == 0:
        return

    HEAD_BLOCK = min(4, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_size)
    grid = (num_tokens, triton.cdiv(num_heads, HEAD_BLOCK))
    quant = key_cache.dtype in _FP8_DTYPES and key.dtype not in _FP8_DTYPES
    k_scale_ptr, k_scale_value, k_scale_is_ptr = _scale_arg(k_scale, slot_mapping)
    v_scale_ptr, v_scale_value, v_scale_is_ptr = _scale_arg(v_scale, slot_mapping)
    fp8_max = torch.finfo(key_cache.dtype).max if quant else 0.0

    reshape_and_cache_shuffle_5d[grid](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        swa_slot_mapping if swa_slot_mapping is not None else slot_mapping,
        k_scale_ptr,
        v_scale_ptr,
        k_scale_value,
        v_scale_value,
        fp8_max,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        slot_mapping.stride(0),
        swa_slot_mapping.stride(0) if swa_slot_mapping is not None else 1,
        num_heads,
        head_size,
        block_size,
        X=X,
        HEAD_BLOCK=HEAD_BLOCK,
        BLOCK_D=BLOCK_D,
        HAS_SWA=(swa_slot_mapping is not None),
        QUANT=quant,
        K_SCALE_IS_PTR=k_scale_is_ptr,
        V_SCALE_IS_PTR=v_scale_is_ptr,
    )


@triton.jit
def gather_shuffle_5d_to_linear(
    key_cache_ptr,
    value_cache_ptr,
    key_out_ptr,  # (T, num_heads, head_size), store dtype
    value_out_ptr,  # (T, num_heads, head_size), store dtype
    slot_mapping_ptr,  # (T,) absolute pool slot id per token
    key_out_stride_token,
    value_out_stride_token,
    slot_mapping_stride,
    num_heads,
    head_size,
    block_size,
    X: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Inverse of :func:`reshape_and_cache_shuffle_5d`.

    Gather one token's K/V from the SHUFFLE 5D paged cache into the
    canonical (T, H, D) layout that aiter's ``mha_batch_prefill_func``
    expects in LINEAR mode. Source addressing is identical to the
    writer kernel so any bit-exact round-trip is guaranteed.
    """
    token_idx = tl.program_id(0).to(tl.int64)
    head_block_idx = tl.program_id(1).to(tl.int64)

    slot_idx = tl.load(slot_mapping_ptr + token_idx * slot_mapping_stride).to(tl.int64)

    block_size_i64 = tl.cast(block_size, tl.int64)
    head_size_i64 = tl.cast(head_size, tl.int64)
    num_heads_i64 = tl.cast(num_heads, tl.int64)

    head_idx = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK).to(tl.int64)
    head_mask = head_idx < num_heads_i64
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d < head_size_i64
    src_mask = head_mask[:, None] & d_mask[None, :]

    dst_k = (
        token_idx * key_out_stride_token
        + head_idx[:, None] * head_size_i64
        + d[None, :]
    )
    dst_v = (
        token_idx * value_out_stride_token
        + head_idx[:, None] * head_size_i64
        + d[None, :]
    )

    if slot_idx < 0:
        zeros_k = tl.zeros((HEAD_BLOCK, BLOCK_D), dtype=tl.float32).to(
            key_out_ptr.dtype.element_ty
        )
        zeros_v = tl.zeros((HEAD_BLOCK, BLOCK_D), dtype=tl.float32).to(
            value_out_ptr.dtype.element_ty
        )
        tl.store(key_out_ptr + dst_k, zeros_k, mask=src_mask)
        tl.store(value_out_ptr + dst_v, zeros_v, mask=src_mask)
        return

    block_idx = slot_idx // block_size_i64
    slot_in_page = slot_idx % block_size_i64
    page_outer = slot_in_page // X
    page_inner = slot_in_page % X

    d_outer = d // X
    d_inner = d % X

    head_stride = head_size_i64 * block_size_i64
    layer_stride = num_heads_i64 * head_stride

    k_src = (
        block_idx * layer_stride
        + head_idx[:, None] * head_stride
        + d_outer[None, :] * block_size_i64 * X
        + slot_in_page * X
        + d_inner[None, :]
    )
    k = tl.load(key_cache_ptr + k_src, mask=src_mask, other=0.0)
    v_src = (
        block_idx * layer_stride
        + head_idx[:, None] * head_stride
        + page_outer * head_size_i64 * X
        + d[None, :] * X
        + page_inner
    )
    v = tl.load(value_cache_ptr + v_src, mask=src_mask, other=0.0)

    tl.store(key_out_ptr + dst_k, k, mask=src_mask)
    tl.store(value_out_ptr + dst_v, v, mask=src_mask)


def launch_gather_shuffle_5d_to_linear(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """Inverse of :func:`launch_reshape_and_cache_shuffle_5d`.

    Returns ``(key_out, value_out)`` each shaped
    ``(T, num_heads, head_size)`` in ``key_cache.dtype`` /
    ``value_cache.dtype``. The caller is responsible for passing the
    right per-tensor descales downstream when ``store_dtype`` is fp8.

    Args:
        key_cache:   (num_blocks, num_heads, head_size // X, block_size, X)
        value_cache: (num_blocks, num_heads, block_size // X, head_size, X)
        slot_mapping: (T,) per-token absolute slot id in
            ``[0, num_blocks * block_size)``
    """
    assert key_cache.dim() == 5 and value_cache.dim() == 5
    assert key_cache.is_contiguous() and value_cache.is_contiguous(), (
        "5D KV caches must be contiguous"
    )
    assert slot_mapping.dim() == 1, f"slot_mapping must be 1D, got {slot_mapping.shape}"
    num_blocks, num_heads, kc_D_over_X, block_size, X = key_cache.shape
    vc_blocks, vc_H, vc_page_over_X, vc_D, vc_X = value_cache.shape
    assert vc_blocks == num_blocks and vc_H == num_heads
    assert vc_page_over_X * X == block_size and vc_X == X
    head_size = kc_D_over_X * X
    assert vc_D == head_size

    num_tokens = slot_mapping.numel()
    key_out = torch.empty(
        (num_tokens, num_heads, head_size),
        dtype=key_cache.dtype,
        device=key_cache.device,
    )
    value_out = torch.empty(
        (num_tokens, num_heads, head_size),
        dtype=value_cache.dtype,
        device=value_cache.device,
    )
    if num_tokens == 0 or num_heads == 0 or head_size == 0:
        return key_out, value_out

    HEAD_BLOCK = min(4, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_size)
    grid = (num_tokens, triton.cdiv(num_heads, HEAD_BLOCK))

    gather_shuffle_5d_to_linear[grid](
        key_cache,
        value_cache,
        key_out,
        value_out,
        slot_mapping,
        key_out.stride(0),
        value_out.stride(0),
        slot_mapping.stride(0),
        num_heads,
        head_size,
        block_size,
        X=X,
        HEAD_BLOCK=HEAD_BLOCK,
        BLOCK_D=BLOCK_D,
    )
    return key_out, value_out
