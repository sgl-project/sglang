"""Fused attention over a short sparse suffix and merge with a prefix state."""

from __future__ import annotations

import ctypes
import itertools
from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _jit_suffix_attention_merge_sm100(use_pdl: bool):
    args = make_cpp_args(use_pdl)
    return load_jit(
        "suffix_attention_merge_sm100",
        *args,
        cuda_files=["attention/suffix_attention_merge_sm100.cuh"],
        cuda_wrappers=[
            (
                "fused_static_mask_suffix_combine_d128",
                f"sglang::suffix_attention_merge_sm100::fused_static_mask_suffix_combine_d128<{args}>",
            ),
        ],
    )


def _is_sm100_cuda() -> bool:
    if torch.version.hip is not None:
        return False
    arch = current_arch()
    return arch.cuda is not None and (arch.cuda.is_sm(10, 0) or arch.cuda.is_sm(10, 3))


def prewarm_suffix_attention_merge() -> bool:
    """Compile and cache the SM100 CUDA suffix-combine module ahead of graph capture."""
    if not _is_sm100_cuda() or not torch.cuda.is_available():
        return False
    try:
        _jit_suffix_attention_merge_sm100(bool(current_arch().supports_pdl))
        return True
    except Exception:
        return False


@lru_cache(maxsize=16)
def _get_device_sm_count_by_index(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _get_device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _get_device_sm_count_by_index(int(idx))


def can_use_fused_suffix_attention_merge(
    *,
    layer,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    extra_kwargs: dict,
) -> bool:
    """Whether attention can use the specialized suffix merge."""
    return bool(
        q.dtype in (torch.float16, torch.bfloat16)
        and key_cache.dtype == q.dtype
        and value_cache.dtype == q.dtype
        and layer.head_dim == layer.v_head_dim
        and not layer.is_cross_attention
        and not layer.logit_cap
        and not extra_kwargs
    )


@triton.jit
def _fused_suffix_attention_merge_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    page_table_ptr,
    suffix_seqlens_ptr,
    prefix_ptr,
    prefix_lse_ptr,
    scale,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    page_stride_t,
    page_stride_s,
    prefix_stride_t,
    prefix_stride_h,
    prefix_stride_d,
    prefix_lse_stride_h,
    prefix_lse_stride_t,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SUFFIX: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    token = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // (NUM_Q_HEADS // NUM_KV_HEADS)

    suffix_offsets = tl.arange(0, BLOCK_SUFFIX)
    suffix_length = tl.load(suffix_seqlens_ptr + token)
    suffix_valid = suffix_offsets < suffix_length
    slots = tl.load(
        page_table_ptr + token * page_stride_t + suffix_offsets * page_stride_s,
        mask=suffix_valid,
        other=0,
    ).to(tl.int64)

    dims = tl.arange(0, BLOCK_D)
    dim_valid = dims < HEAD_DIM
    q = tl.load(
        q_ptr + token * q_stride_t + q_head * q_stride_h + dims * q_stride_d,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        k_cache_ptr
        + slots[:, None] * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=suffix_valid[:, None] & dim_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1) * scale
    scores = tl.where(suffix_valid, scores, -float("inf"))
    suffix_max = tl.max(scores, axis=0)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    prefix_lse = tl.load(
        prefix_lse_ptr + q_head * prefix_lse_stride_h + token * prefix_lse_stride_t
    ).to(tl.float32)
    has_prefix = prefix_lse > -1e30
    global_max = tl.maximum(prefix_lse, suffix_max)
    prefix_weight = tl.where(has_prefix, tl.exp(prefix_lse - global_max), 0.0)
    suffix_weights = tl.exp(scores - global_max)
    denominator = prefix_weight + tl.sum(suffix_weights, axis=0)

    v = tl.load(
        v_cache_ptr
        + slots[:, None] * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=suffix_valid[:, None] & dim_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    suffix_numerator = tl.sum(suffix_weights[:, None] * v, axis=0)
    prefix = tl.load(
        prefix_ptr
        + token * prefix_stride_t
        + q_head * prefix_stride_h
        + dims * prefix_stride_d,
        mask=dim_valid & (prefix_weight > 0.0),
        other=0.0,
    ).to(tl.float32)
    output = (prefix * prefix_weight + suffix_numerator) / denominator
    tl.store(
        prefix_ptr
        + token * prefix_stride_t
        + q_head * prefix_stride_h
        + dims * prefix_stride_d,
        output,
        mask=dim_valid,
    )


def merge_suffix_attention_in_place(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    suffix_page_table: torch.Tensor,
    suffix_cache_seqlens: torch.Tensor,
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Compute a short sparse suffix and merge it into ``prefix`` in place.

    ``prefix_lse`` uses FlashAttention's varlen layout ``[num_q_heads,
    num_queries]``. The suffix page table contains physical token slots, one
    row per query, and only its first ``suffix_cache_seqlens[row]`` entries are
    visible.
    """
    if q.ndim != 3:
        raise ValueError("q must have shape [num_queries, num_q_heads, head_dim]")
    num_queries, num_q_heads, head_dim = q.shape
    if prefix.shape != q.shape:
        raise ValueError("prefix output must have the same shape as q")
    if prefix_lse.shape != (num_q_heads, num_queries):
        raise ValueError("prefix_lse must have shape [num_q_heads, num_queries]")
    if k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("flattened KV caches must have shape [slots, heads, dim]")
    if k_cache.shape != v_cache.shape:
        raise ValueError("K and V caches must have matching shapes")
    num_kv_heads = k_cache.shape[1]
    if k_cache.shape[2] != head_dim:
        raise ValueError("K/V and query head dimensions must match")
    if num_q_heads % num_kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported q dtype {q.dtype}")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype or prefix.dtype != q.dtype:
        raise ValueError("q, k_cache, v_cache, and prefix must have matching dtypes")
    if not prefix_lse.is_floating_point():
        raise ValueError(f"prefix_lse must be floating-point, got {prefix_lse.dtype}")
    if suffix_page_table.ndim != 2 or suffix_page_table.shape[0] != num_queries:
        raise ValueError("suffix page table must have one row per query")
    if suffix_cache_seqlens.numel() != num_queries:
        raise ValueError("suffix cache lengths must have one value per query")
    if suffix_page_table.shape[1] == 0 or num_queries == 0:
        return prefix

    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _fused_suffix_attention_merge_kernel[(num_queries, num_q_heads)](
        q,
        k_cache,
        v_cache,
        suffix_page_table,
        suffix_cache_seqlens,
        prefix,
        prefix_lse,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        suffix_page_table.stride(0),
        suffix_page_table.stride(1),
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        prefix_lse.stride(0),
        prefix_lse.stride(1),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_SUFFIX=triton.next_power_of_2(suffix_page_table.shape[1]),
        BLOCK_D=triton.next_power_of_2(head_dim),
        ENABLE_PDL=use_pdl,
        num_warps=4,
        num_stages=1,
        **pdl_kwargs,
    )
    return prefix


@triton.jit
def _fused_static_mask_suffix_attention_merge_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    mask_ptr,
    prefix_ptr,
    prefix_lse_ptr,
    scale,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    mask_stride_r,
    mask_stride_c,
    prefix_stride_t,
    prefix_stride_h,
    prefix_stride_d,
    prefix_lse_stride_b,
    prefix_lse_stride_h,
    prefix_lse_stride_t,
    W_REQ: tl.constexpr,
    G: tl.constexpr,
    G_PER_CTA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_GW: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    """Static-mask suffix attention merged with prefix (per-head or GQA-packed)."""
    b = tl.program_id(0)
    hg = tl.program_id(1)
    splits_per_kv = G // G_PER_CTA
    kv_head = hg // splits_per_kv
    g_base = (hg % splits_per_kv) * G_PER_CTA
    req_base = b * W_REQ
    gw = tl.arange(0, BLOCK_GW)
    cols = tl.arange(0, BLOCK_W)
    dims = tl.arange(0, BLOCK_D)

    if G_PER_CTA == 1:
        r_idx = gw
        gw_valid = gw < W_REQ
        q_head = kv_head * G + g_base
        q_head_2d = q_head
    else:
        g_idx = gw // W_REQ
        r_idx = gw - g_idx * W_REQ
        gw_valid = gw < (G_PER_CTA * W_REQ)
        q_head = kv_head * G + g_base + g_idx
        q_head_2d = q_head[:, None]
    c_valid = cols < W_REQ
    d_valid = dims < HEAD_DIM

    q = tl.load(
        q_ptr
        + (req_base + r_idx[:, None]) * q_stride_t
        + q_head_2d * q_stride_h
        + dims[None, :] * q_stride_d,
        mask=gw_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k = tl.load(
        k_ptr
        + (req_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

    vis = tl.load(
        mask_ptr + r_idx[:, None] * mask_stride_r + cols[None, :] * mask_stride_c,
        mask=gw_valid[:, None] & c_valid[None, :],
        other=False,
    )
    mask_valid = gw_valid[:, None] & c_valid[None, :] & vis
    scores = tl.where(mask_valid, scores, -float("inf"))
    suffix_max = tl.max(scores, axis=1)
    has_suffix = gw_valid & (suffix_max > -1e30)
    safe_smax = tl.where(has_suffix, suffix_max, 0.0)
    s_weights = tl.where(mask_valid, tl.exp(scores - safe_smax[:, None]), 0.0)
    suffix_denom = tl.sum(s_weights, axis=1)

    v = tl.load(
        v_ptr
        + (req_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    suffix_numerator = tl.dot(s_weights.to(v.dtype), v, out_dtype=tl.float32)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    prefix_lse = tl.load(
        prefix_lse_ptr
        + b * prefix_lse_stride_b
        + q_head * prefix_lse_stride_h
        + r_idx * prefix_lse_stride_t,
        mask=gw_valid,
        other=-float("inf"),
    ).to(tl.float32)
    has_prefix = gw_valid & (prefix_lse > -1e30) & (prefix_lse < float("inf"))
    prefix_lse = tl.where(has_prefix, prefix_lse, -float("inf"))
    global_max = tl.maximum(prefix_lse, suffix_max)
    prefix_weight = tl.where(has_prefix, tl.exp(prefix_lse - global_max), 0.0)
    suffix_scale = tl.where(has_suffix, tl.exp(suffix_max - global_max), 0.0)
    denominator = prefix_weight + suffix_denom * suffix_scale

    load_prefix_mask = gw_valid & (prefix_weight > 0.0)
    prefix = tl.load(
        prefix_ptr
        + (req_base + r_idx[:, None]) * prefix_stride_t
        + q_head_2d * prefix_stride_h
        + dims[None, :] * prefix_stride_d,
        mask=load_prefix_mask[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    safe_denom = tl.where(denominator > 0.0, denominator, 1.0)
    output = (
        prefix * prefix_weight[:, None] + suffix_numerator * suffix_scale[:, None]
    ) / safe_denom[:, None]
    tl.store(
        prefix_ptr
        + (req_base + r_idx[:, None]) * prefix_stride_t
        + q_head_2d * prefix_stride_h
        + dims[None, :] * prefix_stride_d,
        output.to(prefix_ptr.dtype.element_ty),
        mask=gw_valid[:, None] & d_valid[None, :],
    )


@triton.jit
def _fused_static_mask_suffix_combine_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    mask_ptr,
    prefix_ptr,
    prefix_lse_ptr,
    out_part_ptr,
    lse_part_ptr,
    num_splits_dyn_ptr,
    scale,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    mask_stride_r,
    mask_stride_c,
    prefix_stride_t,
    prefix_stride_h,
    prefix_stride_d,
    prefix_lse_stride_b,
    prefix_lse_stride_h,
    prefix_lse_stride_t,
    op_stride_s,
    op_stride_b,
    op_stride_t,
    op_stride_h,
    op_stride_d,
    lp_stride_s,
    lp_stride_b,
    lp_stride_h,
    lp_stride_t,
    num_splits_dyn_stride,
    W_REQ: tl.constexpr,
    G: tl.constexpr,
    G_PER_CTA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_GW: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    HAS_DYN_SPLITS: tl.constexpr,
    DUAL_KV_DIRECT_OUT: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    """GQA-packed static-mask suffix attention fused with split-KV combine."""
    b = tl.program_id(0)
    hg = tl.program_id(1)
    splits_per_kv = G // G_PER_CTA
    kv_head = hg // splits_per_kv
    g_base = (hg % splits_per_kv) * G_PER_CTA
    req_base = b * W_REQ
    gw = tl.arange(0, BLOCK_GW)
    cols = tl.arange(0, BLOCK_W)
    dims = tl.arange(0, BLOCK_D)

    if G_PER_CTA == 1:
        r_idx = gw
        gw_valid = gw < W_REQ
        q_head = kv_head * G + g_base
    else:
        g_idx = gw // W_REQ
        r_idx = gw - g_idx * W_REQ
        gw_valid = gw < (G_PER_CTA * W_REQ)
        q_head = kv_head * G + g_base + g_idx
    c_valid = cols < W_REQ
    d_valid = dims < HEAD_DIM

    if G_PER_CTA == 1:
        q = tl.load(
            q_ptr
            + (req_base + r_idx[:, None]) * q_stride_t
            + q_head * q_stride_h
            + dims[None, :] * q_stride_d,
            mask=gw_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
    else:
        q = tl.load(
            q_ptr
            + (req_base + r_idx[:, None]) * q_stride_t
            + q_head[:, None] * q_stride_h
            + dims[None, :] * q_stride_d,
            mask=gw_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
    k = tl.load(
        k_ptr
        + (req_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

    vis = tl.load(
        mask_ptr + r_idx[:, None] * mask_stride_r + cols[None, :] * mask_stride_c,
        mask=gw_valid[:, None] & c_valid[None, :],
        other=False,
    )
    mask_valid = gw_valid[:, None] & c_valid[None, :] & vis
    scores = tl.where(mask_valid, scores, -float("inf"))
    suffix_max = tl.max(scores, axis=1)
    has_suffix = gw_valid & (suffix_max > -1e30)
    safe_smax = tl.where(has_suffix, suffix_max, 0.0)
    s_weights = tl.where(mask_valid, tl.exp(scores - safe_smax[:, None]), 0.0)
    suffix_denom = tl.sum(s_weights, axis=1)

    v = tl.load(
        v_ptr
        + (req_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    suffix_numerator = tl.dot(s_weights.to(v.dtype), v, out_dtype=tl.float32)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    n_splits = (
        tl.minimum(
            tl.maximum(tl.load(num_splits_dyn_ptr + b * num_splits_dyn_stride), 0),
            MAX_SPLITS,
        )
        if HAS_DYN_SPLITS
        else MAX_SPLITS
    )
    if DUAL_KV_DIRECT_OUT and (n_splits <= 1):
        prefix_lse = tl.load(
            prefix_lse_ptr
            + b * prefix_lse_stride_b
            + q_head * prefix_lse_stride_h
            + r_idx * prefix_lse_stride_t,
            mask=gw_valid,
            other=-float("inf"),
        ).to(tl.float32)
        has_prefix = gw_valid & (prefix_lse > -1e30) & (prefix_lse < float("inf"))
        prefix_lse = tl.where(has_prefix, prefix_lse, -float("inf"))
        global_max = tl.maximum(prefix_lse, suffix_max)
        prefix_weight = tl.where(has_prefix, tl.exp(prefix_lse - global_max), 0.0)
        suffix_scale = tl.where(has_suffix, tl.exp(suffix_max - global_max), 0.0)
        denominator = prefix_weight + suffix_denom * suffix_scale
        load_prefix_mask = gw_valid & (prefix_weight > 0.0)
        if G_PER_CTA == 1:
            prefix = tl.load(
                prefix_ptr
                + (req_base + r_idx[:, None]) * prefix_stride_t
                + q_head * prefix_stride_h
                + dims[None, :] * prefix_stride_d,
                mask=load_prefix_mask[:, None] & d_valid[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            prefix = tl.load(
                prefix_ptr
                + (req_base + r_idx[:, None]) * prefix_stride_t
                + q_head[:, None] * prefix_stride_h
                + dims[None, :] * prefix_stride_d,
                mask=load_prefix_mask[:, None] & d_valid[None, :],
                other=0.0,
            ).to(tl.float32)
        safe_denom = tl.where(denominator > 0.0, denominator, 1.0)
        output = (
            prefix * prefix_weight[:, None] + suffix_numerator * suffix_scale[:, None]
        ) / safe_denom[:, None]
    else:
        lp_base = (
            lse_part_ptr + b * lp_stride_b + q_head * lp_stride_h + r_idx * lp_stride_t
        )
        if G_PER_CTA == 1:
            op_base = (
                out_part_ptr
                + b * op_stride_b
                + r_idx[:, None] * op_stride_t
                + q_head * op_stride_h
                + dims[None, :] * op_stride_d
            )
        else:
            op_base = (
                out_part_ptr
                + b * op_stride_b
                + r_idx[:, None] * op_stride_t
                + q_head[:, None] * op_stride_h
                + dims[None, :] * op_stride_d
            )
        g_max = suffix_max
        for s in range(0, n_splits):
            lse_s = tl.load(
                lp_base + s * lp_stride_s, mask=gw_valid, other=-float("inf")
            ).to(tl.float32)
            valid_s = gw_valid & (lse_s > -1e30) & (lse_s < float("inf"))
            g_max = tl.where(valid_s, tl.maximum(g_max, lse_s), g_max)
        sw = tl.where(has_suffix, tl.exp(suffix_max - g_max), 0.0)
        acc = suffix_numerator * sw[:, None]
        cur_denom = suffix_denom * sw
        for s in range(0, n_splits):
            lse_s = tl.load(
                lp_base + s * lp_stride_s, mask=gw_valid, other=-float("inf")
            ).to(tl.float32)
            valid_s = gw_valid & (lse_s > -1e30) & (lse_s < float("inf"))
            beta = tl.where(valid_s, tl.exp(lse_s - g_max), 0.0)
            part_o = tl.load(
                op_base + s * op_stride_s,
                mask=(valid_s & (beta > 0.0))[:, None] & d_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + part_o * beta[:, None]
            cur_denom = cur_denom + beta
        safe_denom = tl.where(cur_denom > 0.0, cur_denom, 1.0)
        output = acc / safe_denom[:, None]

    if G_PER_CTA == 1:
        tl.store(
            prefix_ptr
            + (req_base + r_idx[:, None]) * prefix_stride_t
            + q_head * prefix_stride_h
            + dims[None, :] * prefix_stride_d,
            output.to(prefix_ptr.dtype.element_ty),
            mask=gw_valid[:, None] & d_valid[None, :],
        )
    else:
        tl.store(
            prefix_ptr
            + (req_base + r_idx[:, None]) * prefix_stride_t
            + q_head[:, None] * prefix_stride_h
            + dims[None, :] * prefix_stride_d,
            output.to(prefix_ptr.dtype.element_ty),
            mask=gw_valid[:, None] & d_valid[None, :],
        )


def merge_static_mask_suffix_attention_in_place(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    custom_mask: torch.Tensor,
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    softmax_scale: float,
    *,
    split_partials: Optional[tuple] = None,
) -> torch.Tensor:
    """Compute static-mask suffix attention on contiguous Q/K/V and merge in place."""
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, v must be 3-D [num_queries, num_heads, head_dim]")
    num_queries, num_q_heads, head_dim = q.shape
    if k.shape[0] != num_queries or v.shape[0] != num_queries:
        raise ValueError("q, k, v must agree on num_queries")
    if k.shape[1] != v.shape[1] or k.shape[2] != head_dim or v.shape[2] != head_dim:
        raise ValueError("k and v must match num_kv_heads and head_dim")
    if num_q_heads % k.shape[1] != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({k.shape[1]})"
        )
    if prefix.shape != q.shape:
        raise ValueError("prefix shape must match q")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported q dtype {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype or prefix.dtype != q.dtype:
        raise ValueError("q, k, v, and prefix must have matching dtypes")
    if not prefix_lse.is_floating_point():
        raise ValueError(f"prefix_lse must be floating-point, got {prefix_lse.dtype}")
    if custom_mask.dtype != torch.bool:
        raise ValueError(f"custom_mask must be bool, got {custom_mask.dtype}")
    if custom_mask.ndim != 2 or custom_mask.shape[0] != custom_mask.shape[1]:
        raise ValueError("custom_mask must be square 2-D [w_req, w_req]")
    w_req = int(custom_mask.shape[0])
    if w_req == 0 or num_queries == 0:
        return prefix
    if num_queries % w_req != 0:
        raise ValueError(
            f"num_queries={num_queries} must be divisible by w_req={w_req}"
        )
    bs = num_queries // w_req
    if prefix_lse.ndim == 2 and prefix_lse.shape == (num_q_heads, num_queries):
        lse_stride_b = w_req * prefix_lse.stride(1)
        lse_stride_h = prefix_lse.stride(0)
        lse_stride_t = prefix_lse.stride(1)
    elif prefix_lse.ndim == 3 and prefix_lse.shape == (bs, num_q_heads, w_req):
        lse_stride_b = prefix_lse.stride(0)
        lse_stride_h = prefix_lse.stride(1)
        lse_stride_t = prefix_lse.stride(2)
    else:
        raise ValueError(
            "prefix_lse shape must be [num_q_heads, num_queries] or [bs, num_q_heads, w_req]"
        )
    num_kv_heads = k.shape[1]
    gqa_ratio = num_q_heads // num_kv_heads
    block_w = max(16, triton.next_power_of_2(w_req))
    block_d = max(16, triton.next_power_of_2(head_dim))

    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    num_sms = _get_device_sm_count(q.device)
    if split_partials is not None:
        if w_req > 64:
            raise ValueError(
                f"split_partials combine supports w_req <= 64, got w_req={w_req}"
            )
        out_partial, lse_partial, num_splits_dyn, dual_kv_direct_out = split_partials
        if (
            out_partial.ndim != 5
            or lse_partial.ndim != 4
            or out_partial.shape[1:] != (bs, w_req, num_q_heads, head_dim)
            or lse_partial.shape != (out_partial.shape[0], bs, num_q_heads, w_req)
        ):
            raise ValueError(
                f"split_partials shapes {tuple(out_partial.shape)} / {tuple(lse_partial.shape)} do not match (max_splits, bs={bs}, w_req={w_req}, num_q_heads={num_q_heads}, head_dim={head_dim})"
            )
        if num_splits_dyn is not None and (
            num_splits_dyn.ndim != 1
            or num_splits_dyn.shape[0] < bs
            or num_splits_dyn.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                f"num_splits_dyn must be 1D int32/int64 with length >= {bs}, got shape={tuple(num_splits_dyn.shape)} dtype={num_splits_dyn.dtype}"
            )
        max_splits = int(out_partial.shape[0])
        aligned_16b = all(
            (t.data_ptr() % 16) == 0
            and all(
                (t.stride(i) * t.element_size()) % 16 == 0 for i in range(t.ndim - 1)
            )
            for t in (q, k, v, prefix, out_partial)
        )
        if (
            _is_sm100_cuda()
            and head_dim == 128
            and 1 <= w_req <= 32
            and max_splits <= 32
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and prefix.dtype == torch.bfloat16
            and out_partial.dtype in (torch.bfloat16, torch.float32)
            and prefix_lse.dtype == torch.float32
            and lse_partial.dtype == torch.float32
            and q.stride(2) == 1
            and k.stride(2) == 1
            and v.stride(2) == 1
            and prefix.stride(2) == 1
            and out_partial.stride(4) == 1
            and aligned_16b
            and (num_splits_dyn is None or num_splits_dyn.dtype == torch.int32)
        ):
            if (
                gqa_ratio >= 2
                and (gqa_ratio % 2) == 0
                and bs * num_q_heads >= 6 * num_sms
            ):
                cuda_g = 2
            else:
                cuda_g = 1
            has_dyn = num_splits_dyn is not None
            ns_arg = (
                num_splits_dyn
                if has_dyn
                else torch.empty(1, dtype=torch.int32, device=q.device)
            )
            _jit_suffix_attention_merge_sm100(
                use_pdl
            ).fused_static_mask_suffix_combine_d128(
                q,
                k,
                v,
                custom_mask.view(torch.uint8),
                prefix,
                prefix_lse,
                out_partial,
                lse_partial,
                ns_arg,
                float(softmax_scale),
                bs,
                w_req,
                num_q_heads,
                gqa_ratio,
                cuda_g,
                max_splits,
                lse_stride_b,
                lse_stride_h,
                lse_stride_t,
                has_dyn,
                bool(dual_kv_direct_out),
            )
            return prefix
        g_per_cta = 1
        if w_req > 16 and gqa_ratio >= 2 and bs * num_q_heads >= 2 * num_sms:
            cand = 2
            while cand * 2 <= gqa_ratio and cand * 2 * w_req <= 64:
                cand *= 2
            if gqa_ratio % cand == 0 and cand * w_req <= 64:
                g_per_cta = cand
        block_gw = max(16, triton.next_power_of_2(g_per_cta * w_req))
        has_dyn = num_splits_dyn is not None
        comb_warps = (
            2
            if (g_per_cta == 1 and block_w <= 16 and bs * num_q_heads >= 4 * num_sms)
            else 4
        )
        _fused_static_mask_suffix_combine_gqa_kernel[(bs, num_q_heads // g_per_cta)](
            q,
            k,
            v,
            custom_mask,
            prefix,
            prefix_lse,
            out_partial,
            lse_partial,
            num_splits_dyn if has_dyn else prefix_lse,
            softmax_scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *custom_mask.stride(),
            *prefix.stride(),
            lse_stride_b,
            lse_stride_h,
            lse_stride_t,
            *out_partial.stride(),
            *lse_partial.stride(),
            num_splits_dyn.stride(0) if has_dyn else 0,
            W_REQ=w_req,
            G=gqa_ratio,
            G_PER_CTA=g_per_cta,
            HEAD_DIM=head_dim,
            BLOCK_W=block_w,
            BLOCK_GW=block_gw,
            BLOCK_D=block_d,
            MAX_SPLITS=int(out_partial.shape[0]),
            HAS_DYN_SPLITS=has_dyn,
            DUAL_KV_DIRECT_OUT=bool(dual_kv_direct_out),
            ENABLE_PDL=use_pdl,
            num_warps=comb_warps,
            num_stages=1,
            **pdl_kwargs,
        )
        return prefix
    use_gqa = (
        gqa_ratio >= 2
        and gqa_ratio * w_req <= 128
        and bs * num_kv_heads >= max(32, num_sms)
    )
    g_per_cta = gqa_ratio if use_gqa else 1
    grid_h = num_kv_heads if use_gqa else num_q_heads
    block_gw = max(16, triton.next_power_of_2(g_per_cta * w_req))
    _fused_static_mask_suffix_attention_merge_gqa_kernel[(bs, grid_h)](
        q,
        k,
        v,
        custom_mask,
        prefix,
        prefix_lse,
        softmax_scale,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *custom_mask.stride(),
        *prefix.stride(),
        lse_stride_b,
        lse_stride_h,
        lse_stride_t,
        W_REQ=w_req,
        G=gqa_ratio,
        G_PER_CTA=g_per_cta,
        HEAD_DIM=head_dim,
        BLOCK_W=block_w,
        BLOCK_GW=block_gw,
        BLOCK_D=block_d,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        num_stages=2,
        **pdl_kwargs,
    )
    return prefix


_LOG2E = 1.4426950408889634


@triton.jit
def _static_mask_suffix_self_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    mask_ptr,
    own_out_ptr,
    own_lse_ptr,
    scale,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    mask_stride_r,
    mask_stride_c,
    own_stride_t,
    own_stride_h,
    own_stride_d,
    own_lse_stride_b,
    own_lse_stride_h,
    own_lse_stride_t,
    W_REQ: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute standalone static-mask suffix attention (own_out, own_lse) for aux-stream overlap."""
    b = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // (NUM_Q_HEADS // NUM_KV_HEADS)

    req_base = b * W_REQ
    rows = tl.arange(0, BLOCK_W)
    cols = tl.arange(0, BLOCK_W)
    dims = tl.arange(0, BLOCK_D)
    r_valid = rows < W_REQ
    c_valid = cols < W_REQ
    d_valid = dims < HEAD_DIM

    q = tl.load(
        q_ptr
        + (req_base + rows[:, None]) * q_stride_t
        + q_head * q_stride_h
        + dims[None, :] * q_stride_d,
        mask=r_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k = tl.load(
        k_ptr
        + (req_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

    vis = tl.load(
        mask_ptr + rows[:, None] * mask_stride_r + cols[None, :] * mask_stride_c,
        mask=r_valid[:, None] & c_valid[None, :],
        other=False,
    )
    mask_valid = r_valid[:, None] & c_valid[None, :] & vis
    scores = tl.where(mask_valid, scores, -float("inf"))
    suffix_max = tl.max(scores, axis=1)
    weights = tl.where(mask_valid, tl.exp(scores - suffix_max[:, None]), 0.0)
    denom = tl.sum(weights, axis=1)

    v = tl.load(
        v_ptr
        + (req_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    num = tl.dot(weights.to(v.dtype), v, out_dtype=tl.float32)
    has_vis = r_valid & (denom > 0.0)
    safe_denom = tl.where(has_vis, denom, 1.0)
    own_out = num / safe_denom[:, None]
    own_lse = tl.where(has_vis, suffix_max + tl.log(safe_denom), -float("inf"))

    tl.store(
        own_out_ptr
        + (req_base + rows[:, None]) * own_stride_t
        + q_head * own_stride_h
        + dims[None, :] * own_stride_d,
        own_out.to(own_out_ptr.dtype.element_ty),
        mask=r_valid[:, None] & d_valid[None, :],
    )
    tl.store(
        own_lse_ptr
        + b * own_lse_stride_b
        + q_head * own_lse_stride_h
        + rows * own_lse_stride_t,
        own_lse,
        mask=r_valid,
    )


@triton.jit
def _static_mask_lse_merge_kernel(
    own_out_ptr,
    own_lse_ptr,
    prefix_ptr,
    prefix_lse_ptr,
    own_stride_t,
    own_stride_h,
    own_stride_d,
    own_lse_stride_b,
    own_lse_stride_h,
    own_lse_stride_t,
    prefix_stride_t,
    prefix_stride_h,
    prefix_stride_d,
    prefix_lse_stride_b,
    prefix_lse_stride_h,
    prefix_lse_stride_t,
    W_REQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    """Merge precomputed static-mask suffix (own_out, own_lse) with (prefix, prefix_lse) in place."""
    b = tl.program_id(0)
    q_head = tl.program_id(1)
    req_base = b * W_REQ
    rows = tl.arange(0, BLOCK_W)
    dims = tl.arange(0, BLOCK_D)
    r_valid = rows < W_REQ
    d_valid = dims < HEAD_DIM

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    own_lse = tl.load(
        own_lse_ptr
        + b * own_lse_stride_b
        + q_head * own_lse_stride_h
        + rows * own_lse_stride_t,
        mask=r_valid,
        other=-float("inf"),
    ).to(tl.float32)
    prefix_lse = tl.load(
        prefix_lse_ptr
        + b * prefix_lse_stride_b
        + q_head * prefix_lse_stride_h
        + rows * prefix_lse_stride_t,
        mask=r_valid,
        other=-float("inf"),
    ).to(tl.float32)
    own = tl.load(
        own_out_ptr
        + (req_base + rows[:, None]) * own_stride_t
        + q_head * own_stride_h
        + dims[None, :] * own_stride_d,
        mask=r_valid[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    prefix = tl.load(
        prefix_ptr
        + (req_base + rows[:, None]) * prefix_stride_t
        + q_head * prefix_stride_h
        + dims[None, :] * prefix_stride_d,
        mask=r_valid[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)

    p_ok = r_valid & (prefix_lse > -float("inf")) & (prefix_lse < float("inf"))
    s_ok = r_valid & (own_lse > -float("inf")) & (own_lse < float("inf"))
    prefix_lse = tl.where(p_ok, prefix_lse, -float("inf"))
    own_lse = tl.where(s_ok, own_lse, -float("inf"))
    gmax = tl.maximum(prefix_lse, own_lse)
    pw = tl.where(p_ok, tl.exp(prefix_lse - gmax), 0.0)
    sw = tl.where(s_ok, tl.exp(own_lse - gmax), 0.0)
    denom = pw + sw
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    prefix_clean = tl.where(p_ok[:, None], prefix, 0.0)
    own_clean = tl.where(s_ok[:, None], own, 0.0)
    merged = (prefix_clean * pw[:, None] + own_clean * sw[:, None]) / safe_denom[
        :, None
    ]
    tl.store(
        prefix_ptr
        + (req_base + rows[:, None]) * prefix_stride_t
        + q_head * prefix_stride_h
        + dims[None, :] * prefix_stride_d,
        merged.to(prefix_ptr.dtype.element_ty),
        mask=r_valid[:, None] & d_valid[None, :],
    )


def launch_static_mask_suffix_self_attn(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    custom_mask: torch.Tensor,
    own_out: torch.Tensor,
    own_lse: torch.Tensor,
    softmax_scale: float,
) -> None:
    """Launch standalone static-mask suffix self-attention into pre-allocated scratch."""
    num_queries, num_q_heads, head_dim = q.shape
    w_req = int(custom_mask.shape[0])
    if w_req == 0 or num_queries == 0:
        return
    if num_queries % w_req != 0:
        raise ValueError(
            f"num_queries ({num_queries}) must be divisible by w_req ({w_req})"
        )
    bs = num_queries // w_req
    num_kv_heads = k.shape[1]
    block_w = max(16, triton.next_power_of_2(w_req))
    block_d = max(16, triton.next_power_of_2(head_dim))
    lse_view = own_lse[:num_queries].view(bs, w_req, num_q_heads)
    _static_mask_suffix_self_attn_kernel[(bs, num_q_heads)](
        q,
        k,
        v,
        custom_mask,
        own_out[:num_queries],
        lse_view,
        softmax_scale,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *custom_mask.stride(),
        *own_out.stride(),
        lse_view.stride(0),
        lse_view.stride(2),
        lse_view.stride(1),
        W_REQ=w_req,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_W=block_w,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )


def merge_precomputed_static_mask_suffix_in_place(
    *,
    own_out: torch.Tensor,
    own_lse: torch.Tensor,
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    w_req: int,
) -> torch.Tensor:
    """Merge precomputed static-mask suffix output into prefix output in place."""
    num_queries, num_q_heads, head_dim = prefix.shape
    if w_req == 0 or num_queries == 0:
        return prefix
    if num_queries % w_req != 0:
        raise ValueError(
            f"num_queries ({num_queries}) must be divisible by w_req ({w_req})"
        )
    bs = num_queries // w_req
    if prefix_lse.ndim == 2 and prefix_lse.shape == (num_q_heads, num_queries):
        lse_stride_b = w_req * prefix_lse.stride(1)
        lse_stride_h = prefix_lse.stride(0)
        lse_stride_t = prefix_lse.stride(1)
    elif prefix_lse.ndim == 3 and prefix_lse.shape == (bs, num_q_heads, w_req):
        lse_stride_b = prefix_lse.stride(0)
        lse_stride_h = prefix_lse.stride(1)
        lse_stride_t = prefix_lse.stride(2)
    else:
        raise ValueError(
            "prefix_lse shape must be [num_q_heads, num_queries] or [bs, num_q_heads, w_req]"
        )
    lse_view = own_lse[:num_queries].view(bs, w_req, num_q_heads)
    block_w = max(16, triton.next_power_of_2(w_req))
    block_d = max(16, triton.next_power_of_2(head_dim))
    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _static_mask_lse_merge_kernel[(bs, num_q_heads)](
        own_out[:num_queries],
        lse_view,
        prefix,
        prefix_lse,
        own_out.stride(0),
        own_out.stride(1),
        own_out.stride(2),
        lse_view.stride(0),
        lse_view.stride(2),
        lse_view.stride(1),
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        lse_stride_b,
        lse_stride_h,
        lse_stride_t,
        W_REQ=w_req,
        HEAD_DIM=head_dim,
        BLOCK_W=block_w,
        BLOCK_D=block_d,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return prefix


@triton.jit
def _pack_tidar_canvas_verify_q_kernel(
    q_in_ptr,
    q_out_ptr,
    in_stride_t,
    in_stride_h,
    in_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    VERIFY_LEN: tl.constexpr,
    CANVAS_LEN: tl.constexpr,
    W_REQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    """Repack [verify (0..V-1), canvas (V..V+C-1)] Q rows to [canvas (0..C-1), verify (C..C+V-1)]."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.arange(0, BLOCK_W)
    d = tl.arange(0, BLOCK_D)
    r_valid = r < W_REQ
    d_valid = d < HEAD_DIM
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    src_r = tl.where(r < CANVAS_LEN, r + VERIFY_LEN, r - CANVAS_LEN)
    base = b * W_REQ
    val = tl.load(
        q_in_ptr
        + (base + src_r[:, None]) * in_stride_t
        + h * in_stride_h
        + d[None, :] * in_stride_d,
        mask=r_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    tl.store(
        q_out_ptr
        + (base + r[:, None]) * out_stride_t
        + h * out_stride_h
        + d[None, :] * out_stride_d,
        val,
        mask=r_valid[:, None] & d_valid[None, :],
    )


def pack_tidar_canvas_verify_q(
    q: torch.Tensor,
    *,
    verify_len: int,
    canvas_len: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Repack TiDAR SF Q from [verify, canvas] to causal [canvas, verify] layout."""
    w_req = verify_len + canvas_len
    if w_req <= 0 or q.shape[0] % w_req != 0:
        raise ValueError(f"q rows ({q.shape[0]}) must be divisible by w_req ({w_req})")
    bs = q.shape[0] // w_req
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    if out is None:
        out = torch.empty_like(q)
    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _pack_tidar_canvas_verify_q_kernel[(bs, num_q_heads)](
        q,
        out,
        *q.stride(),
        *out.stride(),
        VERIFY_LEN=verify_len,
        CANVAS_LEN=canvas_len,
        W_REQ=w_req,
        HEAD_DIM=head_dim,
        BLOCK_W=max(16, triton.next_power_of_2(w_req)),
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _tidar_canvas_tail_self_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    key_cache_ptr,
    value_cache_ptr,
    page_table_ptr,
    prefix_lens_ptr,
    own_out_ptr,
    own_lse_ptr,
    scale_log2,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    kc_stride_p,
    kc_stride_o,
    kc_stride_h,
    kc_stride_d,
    vc_stride_p,
    vc_stride_o,
    vc_stride_h,
    vc_stride_d,
    pt_stride_b,
    pt_stride_p,
    prefix_lens_stride,
    own_stride_t,
    own_stride_h,
    own_stride_d,
    own_lse_stride_t,
    own_lse_stride_h,
    max_pages,
    VERIFY_LEN: tl.constexpr,
    CANVAS_LEN: tl.constexpr,
    W_REQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
    Q_IS_CANVAS_FIRST: tl.constexpr = False,
):
    """Canvas bidirectional self-attention plus missing causal KV-cache tail in log2 space."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_head = h // (NUM_Q_HEADS // NUM_KV_HEADS)

    rows = tl.arange(0, BLOCK_C)
    cols = tl.arange(0, BLOCK_C)
    dims = tl.arange(0, BLOCK_D)
    valid = rows < CANVAS_LEN
    c_valid = cols < CANVAS_LEN
    d_valid = dims < HEAD_DIM

    req_base = b * W_REQ
    canvas_base = req_base + VERIFY_LEN
    q_canvas_base = req_base if Q_IS_CANVAS_FIRST else canvas_base
    q_c = tl.load(
        q_ptr
        + (q_canvas_base + rows[:, None]) * q_stride_t
        + h * q_stride_h
        + dims[None, :] * q_stride_d,
        mask=valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k_c = tl.load(
        k_ptr
        + (canvas_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    v_c = tl.load(
        v_ptr
        + (canvas_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )

    anchor = tl.load(prefix_lens_ptr + b * prefix_lens_stride).to(tl.int64)
    pos = anchor - CANVAS_LEN + 1 + cols.to(tl.int64)
    safe_pos = tl.maximum(pos, 0)
    page_idx = safe_pos // PAGE_SIZE
    page_off = safe_pos % PAGE_SIZE
    in_cache = c_valid & (pos >= 0) & (page_idx < max_pages)
    phys_page = tl.load(
        page_table_ptr + b * pt_stride_b + page_idx * pt_stride_p,
        mask=in_cache,
        other=0,
    ).to(tl.int64)
    tail_k = tl.load(
        key_cache_ptr
        + phys_page[:, None] * kc_stride_p
        + page_off[:, None] * kc_stride_o
        + kv_head * kc_stride_h
        + dims[None, :] * kc_stride_d,
        mask=in_cache[:, None] & d_valid[None, :],
        other=0.0,
    )
    tail_v = tl.load(
        value_cache_ptr
        + phys_page[:, None] * vc_stride_p
        + page_off[:, None] * vc_stride_o
        + kv_head * vc_stride_h
        + dims[None, :] * vc_stride_d,
        mask=in_cache[:, None] & d_valid[None, :],
        other=0.0,
    )

    s = tl.dot(q_c, tl.trans(k_c), out_dtype=tl.float32) * scale_log2
    s_vis = valid[:, None] & c_valid[None, :]
    s = tl.where(s_vis, s, -float("inf"))

    tail_s = tl.dot(q_c, tl.trans(tail_k), out_dtype=tl.float32) * scale_log2
    tail_vis = valid[:, None] & in_cache[None, :] & (cols[None, :] >= rows[:, None])
    tail_s = tl.where(tail_vis, tail_s, -float("inf"))

    m = tl.maximum(tl.max(s, axis=1), tl.max(tail_s, axis=1))
    p = tl.where(s_vis, tl.exp2(s - m[:, None]), 0.0)
    tp = tl.where(tail_vis, tl.exp2(tail_s - m[:, None]), 0.0)
    norm = tl.sum(p, axis=1) + tl.sum(tp, axis=1)
    own = tl.dot(p.to(v_c.dtype), v_c, out_dtype=tl.float32)
    own = tl.dot(tp.to(tail_v.dtype), tail_v, own, out_dtype=tl.float32)
    has_vis = valid & (norm > 0.0)
    safe_norm = tl.where(has_vis, norm, 1.0)
    own = own / safe_norm[:, None]
    own_lse = tl.where(has_vis, m + tl.log2(safe_norm), -float("inf"))

    own_base = b * CANVAS_LEN
    tl.store(
        own_out_ptr
        + (own_base + rows[:, None]) * own_stride_t
        + h * own_stride_h
        + dims[None, :] * own_stride_d,
        own.to(own_out_ptr.dtype.element_ty),
        mask=valid[:, None] & d_valid[None, :],
    )
    tl.store(
        own_lse_ptr + (own_base + rows) * own_lse_stride_t + h * own_lse_stride_h,
        own_lse,
        mask=valid,
    )


@triton.jit
def _tidar_unpack_and_merge_canvas_kernel(
    own_out_ptr,
    own_lse_ptr,
    ctx_out_ptr,
    ctx_lse_ptr,
    out_ptr,
    lse_scale_log2,
    own_stride_t,
    own_stride_h,
    own_stride_d,
    own_lse_stride_t,
    own_lse_stride_h,
    ctx_stride_t,
    ctx_stride_h,
    ctx_stride_d,
    ctx_lse_stride_t,
    ctx_lse_stride_h,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    VERIFY_LEN: tl.constexpr,
    CANVAS_LEN: tl.constexpr,
    W_REQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    """Unpack verify rows and merge precomputed canvas (own_out, own_lse) with causal context."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    is_canvas = tl.program_id(2)
    dims = tl.arange(0, BLOCK_D)
    d_valid = dims < HEAD_DIM
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    req_base = b * W_REQ
    if is_canvas == 0:
        vr = tl.arange(0, BLOCK_V)
        v_valid = vr < VERIFY_LEN
        val = tl.load(
            ctx_out_ptr
            + (req_base + CANVAS_LEN + vr[:, None]) * ctx_stride_t
            + h * ctx_stride_h
            + dims[None, :] * ctx_stride_d,
            mask=v_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        tl.store(
            out_ptr
            + (req_base + vr[:, None]) * out_stride_t
            + h * out_stride_h
            + dims[None, :] * out_stride_d,
            val.to(out_ptr.dtype.element_ty),
            mask=v_valid[:, None] & d_valid[None, :],
        )
        return

    cr = tl.arange(0, BLOCK_C)
    c_valid = cr < CANVAS_LEN
    own_base = b * CANVAS_LEN
    own = tl.load(
        own_out_ptr
        + (own_base + cr[:, None]) * own_stride_t
        + h * own_stride_h
        + dims[None, :] * own_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    own_lse = tl.load(
        own_lse_ptr + (own_base + cr) * own_lse_stride_t + h * own_lse_stride_h,
        mask=c_valid,
        other=-float("inf"),
    ).to(tl.float32)
    ctx = tl.load(
        ctx_out_ptr
        + (req_base + cr[:, None]) * ctx_stride_t
        + h * ctx_stride_h
        + dims[None, :] * ctx_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    ctx_lse = (
        tl.load(
            ctx_lse_ptr + (req_base + cr) * ctx_lse_stride_t + h * ctx_lse_stride_h,
            mask=c_valid,
            other=-float("inf"),
        ).to(tl.float32)
        * lse_scale_log2
    )
    ctx_lse = tl.where(ctx_lse == float("inf"), -float("inf"), ctx_lse)
    own_lse = tl.where(own_lse == float("inf"), -float("inf"), own_lse)
    ctx_ok = c_valid & (ctx_lse > -float("inf"))
    own_ok = c_valid & (own_lse > -float("inf"))
    ml = tl.where(ctx_ok, tl.maximum(own_lse, ctx_lse), own_lse)
    w_own = tl.where(own_ok, tl.exp2(own_lse - ml), 0.0)
    w_ctx = tl.where(ctx_ok, tl.exp2(ctx_lse - ml), 0.0)
    denom = w_own + w_ctx
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    ctx_clean = tl.where(ctx_ok[:, None], ctx, 0.0)
    merged = (own * w_own[:, None] + ctx_clean * w_ctx[:, None]) / safe_denom[:, None]
    tl.store(
        out_ptr
        + (req_base + VERIFY_LEN + cr[:, None]) * out_stride_t
        + h * out_stride_h
        + dims[None, :] * out_stride_d,
        merged.to(out_ptr.dtype.element_ty),
        mask=c_valid[:, None] & d_valid[None, :],
    )


@triton.jit
def _tidar_canvas_tail_merge_and_unpack_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    key_cache_ptr,
    value_cache_ptr,
    page_table_ptr,
    prefix_lens_ptr,
    ctx_out_ptr,
    ctx_lse_ptr,
    out_ptr,
    scale_log2,
    lse_scale_log2,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    kc_stride_p,
    kc_stride_o,
    kc_stride_h,
    kc_stride_d,
    vc_stride_p,
    vc_stride_o,
    vc_stride_h,
    vc_stride_d,
    pt_stride_b,
    pt_stride_p,
    prefix_lens_stride,
    ctx_stride_t,
    ctx_stride_h,
    ctx_stride_d,
    ctx_lse_stride_t,
    ctx_lse_stride_h,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    max_pages,
    VERIFY_LEN: tl.constexpr,
    CANVAS_LEN: tl.constexpr,
    W_REQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
    Q_IS_CANVAS_FIRST: tl.constexpr = False,
):
    """Single-launch fused canvas self-attn + KV tail + causal LSE merge + verify unpack."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    is_canvas = tl.program_id(2)
    dims = tl.arange(0, BLOCK_D)
    d_valid = dims < HEAD_DIM
    req_base = b * W_REQ

    if is_canvas == 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        vr = tl.arange(0, BLOCK_V)
        v_valid = vr < VERIFY_LEN
        val = tl.load(
            ctx_out_ptr
            + (req_base + CANVAS_LEN + vr[:, None]) * ctx_stride_t
            + h * ctx_stride_h
            + dims[None, :] * ctx_stride_d,
            mask=v_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        tl.store(
            out_ptr
            + (req_base + vr[:, None]) * out_stride_t
            + h * out_stride_h
            + dims[None, :] * out_stride_d,
            val.to(out_ptr.dtype.element_ty),
            mask=v_valid[:, None] & d_valid[None, :],
        )
        return

    kv_head = h // (NUM_Q_HEADS // NUM_KV_HEADS)
    rows = tl.arange(0, BLOCK_C)
    cols = tl.arange(0, BLOCK_C)
    valid = rows < CANVAS_LEN
    c_valid = cols < CANVAS_LEN

    canvas_base = req_base + VERIFY_LEN
    q_canvas_base = req_base if Q_IS_CANVAS_FIRST else canvas_base
    if ENABLE_PDL and Q_IS_CANVAS_FIRST:
        tl.extra.cuda.gdc_wait()
    q_c = tl.load(
        q_ptr
        + (q_canvas_base + rows[:, None]) * q_stride_t
        + h * q_stride_h
        + dims[None, :] * q_stride_d,
        mask=valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k_c = tl.load(
        k_ptr
        + (canvas_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    v_c = tl.load(
        v_ptr
        + (canvas_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )

    anchor = tl.load(prefix_lens_ptr + b * prefix_lens_stride).to(tl.int64)
    pos = anchor - CANVAS_LEN + 1 + cols.to(tl.int64)
    safe_pos = tl.maximum(pos, 0)
    page_idx = safe_pos // PAGE_SIZE
    page_off = safe_pos % PAGE_SIZE
    in_cache = c_valid & (pos >= 0) & (page_idx < max_pages)
    phys_page = tl.load(
        page_table_ptr + b * pt_stride_b + page_idx * pt_stride_p,
        mask=in_cache,
        other=0,
    ).to(tl.int64)
    tail_k = tl.load(
        key_cache_ptr
        + phys_page[:, None] * kc_stride_p
        + page_off[:, None] * kc_stride_o
        + kv_head * kc_stride_h
        + dims[None, :] * kc_stride_d,
        mask=in_cache[:, None] & d_valid[None, :],
        other=0.0,
    )
    tail_v = tl.load(
        value_cache_ptr
        + phys_page[:, None] * vc_stride_p
        + page_off[:, None] * vc_stride_o
        + kv_head * vc_stride_h
        + dims[None, :] * vc_stride_d,
        mask=in_cache[:, None] & d_valid[None, :],
        other=0.0,
    )

    s = tl.dot(q_c, tl.trans(k_c), out_dtype=tl.float32) * scale_log2
    s_vis = valid[:, None] & c_valid[None, :]
    s = tl.where(s_vis, s, -float("inf"))

    tail_s = tl.dot(q_c, tl.trans(tail_k), out_dtype=tl.float32) * scale_log2
    tail_vis = valid[:, None] & in_cache[None, :] & (cols[None, :] >= rows[:, None])
    tail_s = tl.where(tail_vis, tail_s, -float("inf"))

    m = tl.maximum(tl.max(s, axis=1), tl.max(tail_s, axis=1))
    p = tl.where(s_vis, tl.exp2(s - m[:, None]), 0.0)
    tp = tl.where(tail_vis, tl.exp2(tail_s - m[:, None]), 0.0)
    norm = tl.sum(p, axis=1) + tl.sum(tp, axis=1)
    own = tl.dot(p.to(v_c.dtype), v_c, out_dtype=tl.float32)
    own = tl.dot(tp.to(tail_v.dtype), tail_v, own, out_dtype=tl.float32)
    has_vis = valid & (norm > 0.0)
    safe_norm = tl.where(has_vis, norm, 1.0)
    own = own / safe_norm[:, None]
    own_lse = tl.where(has_vis, m + tl.log2(safe_norm), -float("inf"))

    if ENABLE_PDL:
        if not Q_IS_CANVAS_FIRST:
            tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    ctx = tl.load(
        ctx_out_ptr
        + (req_base + rows[:, None]) * ctx_stride_t
        + h * ctx_stride_h
        + dims[None, :] * ctx_stride_d,
        mask=valid[:, None] & d_valid[None, :],
        other=0.0,
    ).to(tl.float32)
    ctx_lse = (
        tl.load(
            ctx_lse_ptr + (req_base + rows) * ctx_lse_stride_t + h * ctx_lse_stride_h,
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        * lse_scale_log2
    )
    ctx_lse = tl.where(ctx_lse == float("inf"), -float("inf"), ctx_lse)
    ctx_ok = valid & (ctx_lse > -float("inf"))
    ml = tl.where(ctx_ok, tl.maximum(own_lse, ctx_lse), own_lse)
    w_own = tl.where(has_vis, tl.exp2(own_lse - ml), 0.0)
    w_ctx = tl.where(ctx_ok, tl.exp2(ctx_lse - ml), 0.0)
    denom = w_own + w_ctx
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    ctx_clean = tl.where(ctx_ok[:, None], ctx, 0.0)
    merged = (own * w_own[:, None] + ctx_clean * w_ctx[:, None]) / safe_denom[:, None]
    tl.store(
        out_ptr
        + (canvas_base + rows[:, None]) * out_stride_t
        + h * out_stride_h
        + dims[None, :] * out_stride_d,
        merged.to(out_ptr.dtype.element_ty),
        mask=valid[:, None] & d_valid[None, :],
    )


def launch_tidar_canvas_tail_self_attn(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    own_out: torch.Tensor,
    own_lse: torch.Tensor,
    verify_len: int,
    canvas_len: int,
    softmax_scale: float,
    q_is_canvas_first: bool = False,
) -> None:
    """Launch standalone canvas self-attention plus KV-cache tail into pre-allocated scratch."""
    w_req = verify_len + canvas_len
    if w_req <= 0 or q.shape[0] % w_req != 0:
        raise ValueError(f"q rows ({q.shape[0]}) must be divisible by w_req ({w_req})")
    bs = q.shape[0] // w_req
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k.shape[1]
    page_size = int(key_cache.shape[1])
    _tidar_canvas_tail_self_attn_kernel[(bs, num_q_heads)](
        q,
        k,
        v,
        key_cache,
        value_cache,
        page_table,
        prefix_lens,
        own_out[: bs * canvas_len],
        own_lse[: bs * canvas_len],
        float(softmax_scale) * _LOG2E,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        *page_table.stride(),
        prefix_lens.stride(0),
        *own_out.stride(),
        *own_lse.stride(),
        page_table.shape[1],
        VERIFY_LEN=verify_len,
        CANVAS_LEN=canvas_len,
        W_REQ=w_req,
        PAGE_SIZE=page_size,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_C=max(16, triton.next_power_of_2(canvas_len)),
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
        Q_IS_CANVAS_FIRST=q_is_canvas_first,
        num_warps=4,
        num_stages=2,
    )


def unpack_and_merge_tidar_canvas(
    *,
    own_out: torch.Tensor,
    own_lse: torch.Tensor,
    ctx_out: torch.Tensor,
    ctx_lse: torch.Tensor,
    out: torch.Tensor,
    verify_len: int,
    canvas_len: int,
    lse_scale_log2: float = 1.0,
) -> torch.Tensor:
    """Unpack verify rows and merge precomputed canvas tail with causal context output."""
    w_req = verify_len + canvas_len
    if w_req <= 0 or out.shape[0] % w_req != 0:
        raise ValueError(
            f"out rows ({out.shape[0]}) must be divisible by w_req ({w_req})"
        )
    bs = out.shape[0] // w_req
    num_q_heads, head_dim = out.shape[1], out.shape[2]
    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _tidar_unpack_and_merge_canvas_kernel[(bs, num_q_heads, 2)](
        own_out[: bs * canvas_len],
        own_lse[: bs * canvas_len],
        ctx_out,
        ctx_lse,
        out,
        float(lse_scale_log2),
        *own_out.stride(),
        *own_lse.stride(),
        *ctx_out.stride(),
        *ctx_lse.stride(),
        *out.stride(),
        VERIFY_LEN=verify_len,
        CANVAS_LEN=canvas_len,
        W_REQ=w_req,
        HEAD_DIM=head_dim,
        BLOCK_V=max(16, triton.next_power_of_2(verify_len)),
        BLOCK_C=max(16, triton.next_power_of_2(canvas_len)),
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


def fused_tidar_canvas_tail_merge_and_unpack(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    ctx_out: torch.Tensor,
    ctx_lse: torch.Tensor,
    out: torch.Tensor,
    verify_len: int,
    canvas_len: int,
    softmax_scale: float,
    lse_scale_log2: float = 1.0,
    q_is_canvas_first: bool = False,
) -> torch.Tensor:
    """Single-launch fused canvas self-attn, KV-tail fetch, LSE merge, and verify unpack."""
    w_req = verify_len + canvas_len
    if w_req <= 0 or out.shape[0] % w_req != 0:
        raise ValueError(
            f"out rows ({out.shape[0]}) must be divisible by w_req ({w_req})"
        )
    bs = out.shape[0] // w_req
    num_q_heads, head_dim = out.shape[1], out.shape[2]
    num_kv_heads = k.shape[1]
    page_size = int(key_cache.shape[1])
    use_pdl = bool(current_arch().supports_pdl)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _tidar_canvas_tail_merge_and_unpack_kernel[(bs, num_q_heads, 2)](
        q,
        k,
        v,
        key_cache,
        value_cache,
        page_table,
        prefix_lens,
        ctx_out,
        ctx_lse,
        out,
        float(softmax_scale) * _LOG2E,
        float(lse_scale_log2),
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        *page_table.stride(),
        prefix_lens.stride(0),
        *ctx_out.stride(),
        *ctx_lse.stride(),
        *out.stride(),
        page_table.shape[1],
        VERIFY_LEN=verify_len,
        CANVAS_LEN=canvas_len,
        W_REQ=w_req,
        PAGE_SIZE=page_size,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_V=max(16, triton.next_power_of_2(verify_len)),
        BLOCK_C=max(16, triton.next_power_of_2(canvas_len)),
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
        ENABLE_PDL=use_pdl,
        Q_IS_CANVAS_FIRST=q_is_canvas_first,
        num_warps=4,
        num_stages=2,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _prepare_tidar_verify_aux_metadata_kernel(
    cache_seqlens_ptr,
    joint_kv_lens_ptr,
    fa4_splits_dual_ptr,
    cache_seqlens_stride,
    joint_stride,
    splits_stride,
    n_elements,
    verify_len,
    max_kv_len,
    seqlen_k_per_split,
    max_splits,
    BLOCK_SIZE: tl.constexpr,
    HAS_JOINT_OUT: tl.constexpr = True,
    COMPUTE_SPLITS_FROM_JOINT: tl.constexpr = False,
):
    """Compute TiDAR joint KV lengths and FA4 fixed-chunk dynamic split counts."""
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    seq = tl.load(cache_seqlens_ptr + offs * cache_seqlens_stride, mask=mask, other=0)
    joint = tl.minimum(seq + verify_len, max_kv_len)
    if HAS_JOINT_OUT:
        tl.store(joint_kv_lens_ptr + offs * joint_stride, joint, mask=mask)
    split_len = joint if COMPUTE_SPLITS_FROM_JOINT else seq
    raw_chunks = (split_len + seqlen_k_per_split - 1) // seqlen_k_per_split
    chunks = tl.minimum(tl.maximum(raw_chunks, 1), max_splits)
    tl.store(fa4_splits_dual_ptr + offs * splits_stride, chunks, mask=mask)


@triton.jit
def _prepare_tidar_verify_aux_metadata_worklist_kernel(
    cache_seqlens_ptr,
    joint_kv_lens_ptr,
    fa4_splits_dual_ptr,
    worklist_ptr,
    cache_seqlens_stride,
    joint_stride,
    splits_stride,
    n_elements,
    verify_len,
    max_kv_len,
    seqlen_k_per_split,
    num_kv_heads,
    max_splits,
    BLOCK_B: tl.constexpr,
    HAS_JOINT_OUT: tl.constexpr = True,
    COMPUTE_SPLITS_FROM_JOINT: tl.constexpr = False,
):
    """Compute TiDAR KV lengths, split bounds, and a compact LPT worklist."""
    offs = tl.arange(0, BLOCK_B)
    mask = offs < n_elements
    seq = tl.load(cache_seqlens_ptr + offs * cache_seqlens_stride, mask=mask, other=0)
    joint = tl.minimum(seq + verify_len, max_kv_len)
    if HAS_JOINT_OUT:
        tl.store(joint_kv_lens_ptr + offs * joint_stride, joint, mask=mask)
    split_len = joint if COMPUTE_SPLITS_FROM_JOINT else seq
    raw_chunks = (split_len + seqlen_k_per_split - 1) // seqlen_k_per_split
    chunks = tl.minimum(tl.maximum(raw_chunks, 1), max_splits)
    tl.store(fa4_splits_dual_ptr + offs * splits_stride, chunks, mask=mask)

    cap_tokens = max_splits * seqlen_k_per_split
    has_overflow = mask & (split_len > cap_tokens)
    full_reg = tl.where(
        mask,
        tl.where(
            has_overflow,
            max_splits - 1,
            tl.minimum(max_splits, split_len // seqlen_k_per_split),
        ),
        0,
    )
    has_tail = mask & (full_reg < chunks)
    tail_len = tl.where(has_tail, split_len - full_reg * seqlen_k_per_split, 0)

    cursor = 0
    ov_cnt = tl.sum(has_overflow.to(tl.int32), axis=0)
    if ov_cnt > 0:
        ov_key = tl.where(
            has_overflow,
            (tail_len.to(tl.int64) << 24) | (offs.to(tl.int64) << 8) | (max_splits - 1),
            0,
        )
        ov_sorted = tl.sort(ov_key, descending=True)
        ov_b = ((ov_sorted >> 8) & 0xFFFF).to(tl.int32)
        ov_s = (ov_sorted & 0xFF).to(tl.int32)
        ov_m = offs < ov_cnt
        for h in range(num_kv_heads):
            packed = (ov_b << 16) | (h << 8) | ov_s
            tl.store(
                worklist_ptr + 1 + cursor + offs * num_kv_heads + h,
                packed,
                mask=ov_m,
            )
        cursor += ov_cnt * num_kv_heads

    max_full = tl.max(full_reg, axis=0)
    for s in range(max_full):
        active = mask & (s < full_reg)
        cnt = tl.sum(active.to(tl.int32), axis=0)
        pos = tl.cumsum(active.to(tl.int32), axis=0) - 1
        for h in range(num_kv_heads):
            packed = (offs << 16) | (h << 8) | s
            tl.store(
                worklist_ptr + 1 + cursor + pos * num_kv_heads + h,
                packed,
                mask=active,
            )
        cursor += cnt * num_kv_heads

    part_mask = has_tail & (~has_overflow)
    part_cnt = tl.sum(part_mask.to(tl.int32), axis=0)
    if part_cnt > 0:
        p_key = tl.where(
            part_mask,
            ((tail_len + 1).to(tl.int64) << 24)
            | (offs.to(tl.int64) << 8)
            | full_reg.to(tl.int64),
            0,
        )
        p_sorted = tl.sort(p_key, descending=True)
        p_b = ((p_sorted >> 8) & 0xFFFF).to(tl.int32)
        p_s = (p_sorted & 0xFF).to(tl.int32)
        p_m = offs < part_cnt
        for h in range(num_kv_heads):
            packed = (p_b << 16) | (h << 8) | p_s
            tl.store(
                worklist_ptr + 1 + cursor + offs * num_kv_heads + h,
                packed,
                mask=p_m,
            )
        cursor += part_cnt * num_kv_heads

    tl.store(worklist_ptr, cursor)


def prepare_tidar_verify_aux_metadata(
    *,
    cache_seqlens: torch.Tensor,
    verify_len: int,
    max_kv_len: int,
    out_joint_kv_lens: Optional[torch.Tensor],
    out_fa4_splits_dual: torch.Tensor,
    compute_dual_splits_from_joint: bool = False,
    seqlen_k_per_split: int = 4096,
    out_fa4_split_worklist: Optional[torch.Tensor] = None,
    num_kv_heads: int = 0,
    max_splits: int = 32,
) -> None:
    """Populate per-request joint KV lengths (P + verify_len), split bounds, and optional LPT worklist.

    When ``out_fa4_split_worklist`` is provided and either ``cache_seqlens`` is
    empty or the worklist capacity/shape falls back to the non-worklist kernel,
    ``out_fa4_split_worklist[0]`` is zeroed so callers never observe stale
    descriptor counts from an earlier step.
    """
    n = int(cache_seqlens.numel())
    if out_fa4_splits_dual.ndim != 1 or out_fa4_splits_dual.shape[0] < n:
        raise ValueError(
            f"out_fa4_splits_dual must be 1D with length >= {n}, got shape={tuple(out_fa4_splits_dual.shape)}"
        )
    if out_joint_kv_lens is not None and (
        out_joint_kv_lens.ndim != 1 or out_joint_kv_lens.shape[0] < n
    ):
        raise ValueError(
            f"out_joint_kv_lens must be 1D with length >= {n}, got shape={tuple(out_joint_kv_lens.shape)}"
        )
    if out_fa4_split_worklist is not None and (
        out_fa4_split_worklist.ndim != 1 or not out_fa4_split_worklist.is_contiguous()
    ):
        raise ValueError("out_fa4_split_worklist must be a contiguous 1D tensor")
    if n == 0:
        if out_fa4_split_worklist is not None and out_fa4_split_worklist.numel() > 0:
            out_fa4_split_worklist[:1].zero_()
        return
    has_joint_out = out_joint_kv_lens is not None
    joint_arg = out_joint_kv_lens if has_joint_out else out_fa4_splits_dual
    skps = max(1, int(seqlen_k_per_split))
    ms = max(1, min(255, int(max_splits)))
    if (
        out_fa4_split_worklist is not None
        and 1 <= n <= 1024
        and 1 <= num_kv_heads <= 255
        and out_fa4_split_worklist.numel() >= 1 + n * num_kv_heads * ms
    ):
        block_b = max(16, triton.next_power_of_2(n))
        _prepare_tidar_verify_aux_metadata_worklist_kernel[(1,)](
            cache_seqlens,
            joint_arg,
            out_fa4_splits_dual,
            out_fa4_split_worklist,
            cache_seqlens.stride(0),
            joint_arg.stride(0),
            out_fa4_splits_dual.stride(0),
            n,
            int(verify_len),
            int(max_kv_len),
            skps,
            int(num_kv_heads),
            ms,
            BLOCK_B=block_b,
            HAS_JOINT_OUT=has_joint_out,
            COMPUTE_SPLITS_FROM_JOINT=compute_dual_splits_from_joint,
            num_warps=4,
        )
        return
    if out_fa4_split_worklist is not None and out_fa4_split_worklist.numel() > 0:
        out_fa4_split_worklist[:1].zero_()
    block_size = 256
    grid = (triton.cdiv(n, block_size),)
    _prepare_tidar_verify_aux_metadata_kernel[grid](
        cache_seqlens,
        joint_arg,
        out_fa4_splits_dual,
        cache_seqlens.stride(0),
        joint_arg.stride(0),
        out_fa4_splits_dual.stride(0),
        n,
        int(verify_len),
        int(max_kv_len),
        skps,
        ms,
        BLOCK_SIZE=block_size,
        HAS_JOINT_OUT=has_joint_out,
        COMPUTE_SPLITS_FROM_JOINT=compute_dual_splits_from_joint,
        num_warps=4,
    )


@triton.jit
def _tidar_build_chunk_meta_kernel(
    prefix_lens_ptr,
    prefix_lens_stride,
    chunk_offsets_ptr,
    chunk_k_out_ptr,
    total_chunks_out_ptr,
    window_left,
    bs,
    MIN_CHUNK_K: tl.constexpr,
    MAX_TOTAL_CHUNKS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    CHUNK_ALIGN: tl.constexpr,
    HAS_SWA: tl.constexpr,
):
    """Compute per-request proportional KV chunk offsets bounded by MAX_TOTAL_CHUNKS."""
    b = tl.arange(0, BLOCK_B)
    bmask = b < bs
    p_len = tl.load(prefix_lens_ptr + b * prefix_lens_stride, mask=bmask, other=0).to(
        tl.int32
    )
    win_start = tl.maximum(0, p_len - window_left) if HAS_SWA else 0
    eff = tl.where(bmask, tl.maximum(0, p_len - win_start), 0)
    total_eff = tl.sum(eff, axis=0)
    budget = tl.maximum(1, MAX_TOTAL_CHUNKS - bs)
    min_c_fit = tl.cdiv(total_eff, budget)
    chunk_k = tl.maximum(MIN_CHUNK_K, tl.cdiv(min_c_fit, CHUNK_ALIGN) * CHUNK_ALIGN)
    n_chunks = tl.where(bmask & (eff > 0), tl.cdiv(eff, chunk_k), 0)
    excl = tl.cumsum(n_chunks, axis=0) - n_chunks
    total_chunks = tl.sum(n_chunks, axis=0)
    tl.store(chunk_offsets_ptr + b, excl, mask=bmask)
    tl.store(chunk_offsets_ptr + bs, total_chunks)
    tl.store(chunk_k_out_ptr, chunk_k)
    tl.store(total_chunks_out_ptr, total_chunks)


@triton.jit
def _tidar_build_chunk_table_kernel(
    chunk_offsets_ptr,
    chunk_req_ptr,
    chunk_local_ptr,
    BLOCK_C: tl.constexpr,
):
    """Map each global chunk id to (batch_idx, local_chunk_idx)."""
    b = tl.program_id(0)
    c0 = tl.load(chunk_offsets_ptr + b).to(tl.int32)
    c1 = tl.load(chunk_offsets_ptr + b + 1).to(tl.int32)
    n = c1 - c0
    for off in range(0, n, BLOCK_C):
        idx = off + tl.arange(0, BLOCK_C)
        mask = idx < n
        tl.store(chunk_req_ptr + c0 + idx, b, mask=mask)
        tl.store(chunk_local_ptr + c0 + idx, idx, mask=mask)


@triton.jit
def _tidar_prefix_chunked_part_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    req_to_token_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    pos_offsets_ptr,
    full_to_swa_ptr,
    chunk_req_ptr,
    chunk_local_ptr,
    chunk_k_ptr,
    total_chunks_ptr,
    k_scale_ptr,
    v_scale_ptr,
    part_out_ptr,
    part_lse_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kc_stride_s,
    kc_stride_h,
    kc_stride_d,
    vc_stride_s,
    vc_stride_h,
    vc_stride_d,
    rtt_stride_r,
    rtt_stride_c,
    req_pool_stride,
    prefix_lens_stride,
    pos_offsets_stride,
    swa_map_stride,
    po_stride_c,
    po_stride_w,
    po_stride_h,
    po_stride_d,
    pl_stride_c,
    pl_stride_h,
    pl_stride_w,
    softmax_scale,
    window_left,
    W_REQ: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_M_TILES: tl.constexpr,
    HAS_SWA: tl.constexpr,
    HAS_SWA_MAP: tl.constexpr,
    FP8_KV: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_P_BIAS: tl.constexpr,
    FULL_D: tl.constexpr,
):
    """Coalesced GQA-packed chunk-scheduled prefix attention over uniform KV chunks."""
    c_id = tl.program_id(0)
    total_chunks = tl.load(total_chunks_ptr).to(tl.int32)
    if c_id >= total_chunks:
        return
    hm = tl.program_id(1)
    kv_h = hm // NUM_M_TILES
    m_tile = hm % NUM_M_TILES

    chunk_k = tl.load(chunk_k_ptr).to(tl.int32)
    b = tl.load(chunk_req_ptr + c_id).to(tl.int32)
    local_c = tl.load(chunk_local_ptr + c_id).to(tl.int32)
    p_len = tl.load(prefix_lens_ptr + b * prefix_lens_stride).to(tl.int32)
    win_start = tl.maximum(0, p_len - window_left) if HAS_SWA else 0
    start_k = win_start + local_c * chunk_k
    end_k = tl.minimum(start_k + chunk_k, p_len)

    packed_m = W_REQ * GQA_RATIO
    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    m_valid = m_offs < packed_m
    q_local = m_offs // GQA_RATIO
    q_head = kv_h * GQA_RATIO + (m_offs % GQA_RATIO)
    q_row = b * W_REQ + q_local
    d_offs = tl.arange(0, BLOCK_D)
    d_valid = d_offs < HEAD_DIM

    req_idx = tl.load(req_pool_indices_ptr + b * req_pool_stride).to(tl.int64)
    q_tile = tl.load(
        q_ptr
        + q_row[:, None] * q_stride_t
        + q_head[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d,
        mask=m_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    if HAS_SWA:
        q_pos_off = tl.load(
            pos_offsets_ptr + q_local * pos_offsets_stride, mask=m_valid, other=0
        ).to(tl.int32)
        min_kv_pos = p_len + q_pos_off - window_left
    else:
        min_kv_pos = tl.zeros((BLOCK_M,), dtype=tl.int32)

    scale_log2e = softmax_scale * 1.4426950408889634
    if FP8_KV:
        k_sc = tl.load(k_scale_ptr).to(tl.float32)
        v_sc = tl.load(v_scale_ptr).to(tl.float32)
        q_f32 = q_tile.to(tl.float32)
        q_amax = tl.maximum(tl.max(tl.abs(q_f32), axis=1), 1e-6)
        q_sc = q_amax * (1.0 / FP8_MAX)
        q_in = (q_f32 / q_sc[:, None]).to(k_cache_ptr.dtype.element_ty)
        eff_scale = q_sc * (k_sc * scale_log2e)
    else:
        v_sc = 1.0
        q_in = q_tile
        eff_scale = tl.full((BLOCK_M,), scale_log2e, dtype=tl.float32)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    rtt_row = req_to_token_ptr + req_idx * rtt_stride_r
    kc_h = k_cache_ptr + kv_h * kc_stride_h
    vc_h = v_cache_ptr + kv_h * vc_stride_h

    USE_PAGED_FAST: tl.constexpr = (
        PAGE_SIZE > 1 and (not HAS_SWA) and (not HAS_SWA_MAP) and FULL_D
    )
    USE_UNMASKED_INTERIOR: tl.constexpr = (not HAS_SWA) and FULL_D

    if USE_UNMASKED_INTERIOR:
        full_end = start_k + ((end_k - start_k) // BLOCK_N) * BLOCK_N
        if USE_PAGED_FAST:
            PAGES_PER_TILE: tl.constexpr = BLOCK_N // PAGE_SIZE
            pg_offs = tl.arange(0, PAGES_PER_TILE) * PAGE_SIZE
            in_pg = tl.arange(0, PAGE_SIZE)
        else:
            n_base = tl.arange(0, BLOCK_N)

        k0 = start_k
        while k0 < full_end:
            if USE_PAGED_FAST:
                pg_starts = tl.load(rtt_row + (k0 + pg_offs) * rtt_stride_c).to(
                    tl.int64
                )
                slots = tl.reshape(pg_starts[:, None] + in_pg[None, :], (BLOCK_N,))
            else:
                slots = tl.load(rtt_row + (k0 + n_base) * rtt_stride_c).to(tl.int64)
                if HAS_SWA_MAP:
                    slots = tl.load(full_to_swa_ptr + slots * swa_map_stride).to(
                        tl.int64
                    )

            k_dn = tl.load(kc_h + slots[None, :] * kc_stride_s + d_offs[:, None])
            v_tile = tl.load(vc_h + slots[:, None] * vc_stride_s + d_offs[None, :])
            s = tl.dot(q_in, k_dn, out_dtype=tl.float32)
            m_new = tl.maximum(m_i, tl.max(s, axis=1) * eff_scale)
            alpha = tl.math.exp2(m_i - m_new)
            if FP8_KV:
                p = tl.math.exp2(
                    tl.fma(s, eff_scale[:, None], (FP8_P_BIAS - m_new)[:, None])
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = tl.dot(
                    p.to(v_tile.dtype),
                    v_tile,
                    acc=acc * alpha[:, None],
                    out_dtype=tl.float32,
                )
            else:
                p = tl.math.exp2(tl.fma(s, eff_scale[:, None], -m_new[:, None]))
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = tl.dot(
                    p.to(v_tile.dtype),
                    v_tile,
                    acc=acc * alpha[:, None],
                    out_dtype=tl.float32,
                )
            m_i = m_new
            k0 += BLOCK_N
        tail_start = full_end
    else:
        tail_start = start_k

    for k0 in range(tail_start, end_k, BLOCK_N):
        n_offs = k0 + tl.arange(0, BLOCK_N)
        n_valid = n_offs < end_k
        slots = tl.load(rtt_row + n_offs * rtt_stride_c, mask=n_valid, other=0).to(
            tl.int64
        )
        if HAS_SWA_MAP:
            slots = tl.load(
                full_to_swa_ptr + slots * swa_map_stride, mask=n_valid, other=0
            ).to(tl.int64)

        k_nd = tl.load(
            kc_h + slots[:, None] * kc_stride_s + d_offs[None, :] * kc_stride_d,
            mask=n_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            vc_h + slots[:, None] * vc_stride_s + d_offs[None, :] * vc_stride_d,
            mask=n_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        s = tl.dot(q_in, tl.trans(k_nd), out_dtype=tl.float32) * eff_scale[:, None]
        valid_qk = n_valid[None, :]
        if HAS_SWA:
            valid_qk = valid_qk & (n_offs[None, :] >= min_kv_pos[:, None])
        s = tl.where(valid_qk, s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(m_new > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
        if FP8_KV:
            p = tl.where(
                valid_qk & (m_new[:, None] > -float("inf")),
                tl.math.exp2(s + (FP8_P_BIAS - m_new)[:, None]),
                0.0,
            )
        else:
            p = tl.where(
                valid_qk & (m_new[:, None] > -float("inf")),
                tl.math.exp2(s - m_new[:, None]),
                0.0,
            )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(
            p.to(v_tile.dtype), v_tile, acc=acc * alpha[:, None], out_dtype=tl.float32
        )
        m_i = m_new

    has_any = l_i > 0.0
    inv_l = tl.where(has_any, 1.0 / tl.where(has_any, l_i, 1.0), 0.0)
    out_val = acc * (inv_l[:, None] * v_sc if FP8_KV else inv_l[:, None])
    lse_log2 = tl.where(
        has_any,
        m_i
        + tl.math.log2(tl.where(has_any, l_i, 1.0))
        - (FP8_P_BIAS if FP8_KV else 0.0),
        -float("inf"),
    )

    out_off = (
        c_id * po_stride_c
        + q_local[:, None] * po_stride_w
        + q_head[:, None] * po_stride_h
        + d_offs[None, :] * po_stride_d
    )
    tl.store(
        part_out_ptr + out_off,
        out_val.to(part_out_ptr.dtype.element_ty),
        mask=m_valid[:, None] & d_valid[None, :],
    )
    lse_off = c_id * pl_stride_c + q_head * pl_stride_h + q_local * pl_stride_w
    tl.store(part_lse_ptr + lse_off, lse_log2, mask=m_valid)


@triton.jit
def _tidar_chunked_combine_and_suffix_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    mask_ptr,
    chunk_offsets_ptr,
    part_out_ptr,
    part_lse_ptr,
    out_ptr,
    scale_log2e,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    mask_stride_r,
    mask_stride_c,
    po_stride_c,
    po_stride_h,
    po_stride_w,
    po_stride_d,
    pl_stride_c,
    pl_stride_h,
    pl_stride_w,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    W_REQ: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROW_TILE: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused static-mask suffix attention + pipelined log2 chunk combine + final store."""
    b = tl.program_id(0)
    q_head = tl.program_id(1)
    r_tile = tl.program_id(2)
    kv_head = q_head // (NUM_Q_HEADS // NUM_KV_HEADS)

    req_base = b * W_REQ
    rows = r_tile * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, BLOCK_W)
    dims = tl.arange(0, BLOCK_D)
    r_valid = rows < W_REQ
    c_valid = cols < W_REQ
    d_valid = dims < HEAD_DIM

    q = tl.load(
        q_ptr
        + (req_base + rows[:, None]) * q_stride_t
        + q_head * q_stride_h
        + dims[None, :] * q_stride_d,
        mask=r_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k = tl.load(
        k_ptr
        + (req_base + cols[:, None]) * k_stride_t
        + kv_head * k_stride_h
        + dims[None, :] * k_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2e
    vis = tl.load(
        mask_ptr + rows[:, None] * mask_stride_r + cols[None, :] * mask_stride_c,
        mask=r_valid[:, None] & c_valid[None, :],
        other=False,
    )
    mask_valid = r_valid[:, None] & c_valid[None, :] & vis
    scores = tl.where(mask_valid, scores, -float("inf"))
    m_acc = tl.max(scores, axis=1)

    v = tl.load(
        v_ptr
        + (req_base + cols[:, None]) * v_stride_t
        + kv_head * v_stride_h
        + dims[None, :] * v_stride_d,
        mask=c_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    suffix_w = tl.where(mask_valid, tl.math.exp2(scores - m_acc[:, None]), 0.0)
    z_acc = tl.sum(suffix_w, axis=1)
    o_acc = tl.dot(suffix_w.to(v.dtype), v, out_dtype=tl.float32)

    c_start = tl.load(chunk_offsets_ptr + b).to(tl.int32)
    c_end = tl.load(chunk_offsets_ptr + b + 1).to(tl.int32)
    po_base = (
        q_head * po_stride_h + rows[:, None] * po_stride_w + dims[None, :] * po_stride_d
    )
    pl_base = q_head * pl_stride_h + rows * pl_stride_w

    for c_id in range(c_start, c_end):
        lse_s = tl.load(
            part_lse_ptr + c_id * pl_stride_c + pl_base,
            mask=r_valid,
            other=-float("inf"),
        )
        o_s = tl.load(
            part_out_ptr + c_id * po_stride_c + po_base,
            mask=r_valid[:, None] & d_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        valid_s = r_valid & (lse_s > -1e30)
        m_new = tl.maximum(m_acc, tl.where(valid_s, lse_s, -float("inf")))
        w_old = tl.where(m_acc > -1e30, tl.math.exp2(m_acc - m_new), 0.0)
        w_new = tl.where(valid_s, tl.math.exp2(lse_s - m_new), 0.0)
        o_acc = o_acc * w_old[:, None] + o_s * w_new[:, None]
        z_acc = z_acc * w_old + w_new
        m_acc = m_new

    safe_z = tl.where(z_acc > 0.0, z_acc, 1.0)
    final_o = o_acc / safe_z[:, None]
    tl.store(
        out_ptr
        + (req_base + rows[:, None]) * out_stride_t
        + q_head * out_stride_h
        + dims[None, :] * out_stride_d,
        final_o.to(out_ptr.dtype.element_ty),
        mask=r_valid[:, None] & d_valid[None, :],
    )


@triton.jit
def _ar_decode_chunked_part_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    chunk_req_ptr,
    chunk_local_ptr,
    chunk_k_ptr,
    total_chunks_ptr,
    k_scale_ptr,
    v_scale_ptr,
    part_out_ptr,
    part_lse_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kc_stride_s,
    kc_stride_h,
    kc_stride_d,
    vc_stride_s,
    vc_stride_h,
    vc_stride_d,
    rtt_stride_r,
    rtt_stride_c,
    req_pool_stride,
    seq_lens_stride,
    po_stride_c,
    po_stride_h,
    po_stride_d,
    pl_stride_c,
    pl_stride_h,
    softmax_scale,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FP8_KV: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_P_BIAS: tl.constexpr,
    FULL_D: tl.constexpr,
):
    """Proportional chunk-scheduled GQA-packed AR decode attention (w_req=1)."""
    c_id = tl.program_id(0)
    total_chunks = tl.load(total_chunks_ptr).to(tl.int32)
    if c_id >= total_chunks:
        return
    kv_h = tl.program_id(1)

    chunk_k = tl.load(chunk_k_ptr).to(tl.int32)
    b = tl.load(chunk_req_ptr + c_id).to(tl.int32)
    local_c = tl.load(chunk_local_ptr + c_id).to(tl.int32)
    seq_len = tl.load(seq_lens_ptr + b * seq_lens_stride).to(tl.int32)
    start_k = local_c * chunk_k
    end_k = tl.minimum(start_k + chunk_k, seq_len)

    m_offs = tl.arange(0, BLOCK_M)
    m_valid = m_offs < GQA_RATIO
    q_head = kv_h * GQA_RATIO + m_offs
    d_offs = tl.arange(0, BLOCK_D)
    d_valid = d_offs < HEAD_DIM

    req_idx = tl.load(req_pool_indices_ptr + b * req_pool_stride).to(tl.int64)
    q_tile = tl.load(
        q_ptr
        + b * q_stride_t
        + q_head[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d,
        mask=m_valid[:, None] & d_valid[None, :],
        other=0.0,
    )

    scale_log2e = softmax_scale * 1.4426950408889634
    if FP8_KV:
        k_sc = tl.load(k_scale_ptr).to(tl.float32)
        v_sc = tl.load(v_scale_ptr).to(tl.float32)
        q_f32 = q_tile.to(tl.float32)
        q_amax = tl.maximum(tl.max(tl.abs(q_f32), axis=1), 1e-6)
        q_sc = q_amax * (1.0 / FP8_MAX)
        q_in = (q_f32 / q_sc[:, None]).to(k_cache_ptr.dtype.element_ty)
        eff_scale = q_sc * (k_sc * scale_log2e)
    else:
        v_sc = 1.0
        q_in = q_tile
        eff_scale = tl.full((BLOCK_M,), scale_log2e, dtype=tl.float32)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    rtt_row = req_to_token_ptr + req_idx * rtt_stride_r
    kc_h = k_cache_ptr + kv_h * kc_stride_h
    vc_h = v_cache_ptr + kv_h * vc_stride_h

    USE_PAGED_FAST: tl.constexpr = PAGE_SIZE > 1 and FULL_D
    if FULL_D:
        full_end = start_k + ((end_k - start_k) // BLOCK_N) * BLOCK_N
        if USE_PAGED_FAST:
            PAGES_PER_TILE: tl.constexpr = BLOCK_N // PAGE_SIZE
            pg_offs = tl.arange(0, PAGES_PER_TILE) * PAGE_SIZE
            in_pg = tl.arange(0, PAGE_SIZE)
        else:
            n_base = tl.arange(0, BLOCK_N)
        k0 = start_k
        while k0 < full_end:
            if USE_PAGED_FAST:
                pg_starts = tl.load(rtt_row + (k0 + pg_offs) * rtt_stride_c).to(
                    tl.int64
                )
                slots = tl.reshape(pg_starts[:, None] + in_pg[None, :], (BLOCK_N,))
            else:
                slots = tl.load(rtt_row + (k0 + n_base) * rtt_stride_c).to(tl.int64)
            k_dn = tl.load(kc_h + slots[None, :] * kc_stride_s + d_offs[:, None])
            v_tile = tl.load(vc_h + slots[:, None] * vc_stride_s + d_offs[None, :])
            s = tl.dot(q_in, k_dn, out_dtype=tl.float32)
            m_new = tl.maximum(m_i, tl.max(s, axis=1) * eff_scale)
            alpha = tl.math.exp2(m_i - m_new)
            if FP8_KV:
                p = tl.math.exp2(
                    tl.fma(s, eff_scale[:, None], (FP8_P_BIAS - m_new)[:, None])
                )
            else:
                p = tl.math.exp2(tl.fma(s, eff_scale[:, None], -m_new[:, None]))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = tl.dot(
                p.to(v_tile.dtype),
                v_tile,
                acc=acc * alpha[:, None],
                out_dtype=tl.float32,
            )
            m_i = m_new
            k0 += BLOCK_N
        tail_start = full_end
    else:
        tail_start = start_k

    for k0 in range(tail_start, end_k, BLOCK_N):
        n_offs = k0 + tl.arange(0, BLOCK_N)
        n_valid = n_offs < end_k
        slots = tl.load(rtt_row + n_offs * rtt_stride_c, mask=n_valid, other=0).to(
            tl.int64
        )
        k_nd = tl.load(
            kc_h + slots[:, None] * kc_stride_s + d_offs[None, :] * kc_stride_d,
            mask=n_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            vc_h + slots[:, None] * vc_stride_s + d_offs[None, :] * vc_stride_d,
            mask=n_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        s = tl.dot(q_in, tl.trans(k_nd), out_dtype=tl.float32) * eff_scale[:, None]
        s = tl.where(n_valid[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(m_new > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
        if FP8_KV:
            p = tl.where(
                n_valid[None, :] & (m_new[:, None] > -float("inf")),
                tl.math.exp2(s + (FP8_P_BIAS - m_new)[:, None]),
                0.0,
            )
        else:
            p = tl.where(
                n_valid[None, :] & (m_new[:, None] > -float("inf")),
                tl.math.exp2(s - m_new[:, None]),
                0.0,
            )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(
            p.to(v_tile.dtype), v_tile, acc=acc * alpha[:, None], out_dtype=tl.float32
        )
        m_i = m_new

    has_any = l_i > 0.0
    inv_l = tl.where(has_any, 1.0 / tl.where(has_any, l_i, 1.0), 0.0)
    out_val = acc * (inv_l[:, None] * v_sc if FP8_KV else inv_l[:, None])
    lse_log2 = tl.where(
        has_any,
        m_i
        + tl.math.log2(tl.where(has_any, l_i, 1.0))
        - (FP8_P_BIAS if FP8_KV else 0.0),
        -float("inf"),
    )
    tl.store(
        part_out_ptr
        + c_id * po_stride_c
        + q_head[:, None] * po_stride_h
        + d_offs[None, :] * po_stride_d,
        out_val.to(part_out_ptr.dtype.element_ty),
        mask=m_valid[:, None] & d_valid[None, :],
    )
    tl.store(
        part_lse_ptr + c_id * pl_stride_c + q_head * pl_stride_h,
        lse_log2,
        mask=m_valid,
    )


@triton.jit
def _ar_decode_chunked_combine_kernel(
    chunk_offsets_ptr,
    part_out_ptr,
    part_lse_ptr,
    out_ptr,
    po_stride_c,
    po_stride_h,
    po_stride_d,
    pl_stride_c,
    pl_stride_h,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Combine proportional KV chunks for AR decode (w_req=1)."""
    b = tl.program_id(0)
    q_head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    d_valid = dims < HEAD_DIM

    c_start = tl.load(chunk_offsets_ptr + b).to(tl.int32)
    c_end = tl.load(chunk_offsets_ptr + b + 1).to(tl.int32)

    m_acc = -float("inf")
    z_acc = 0.0
    o_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for c_id in range(c_start, c_end):
        lse_s = tl.load(part_lse_ptr + c_id * pl_stride_c + q_head * pl_stride_h)
        if lse_s > -1e30:
            o_s = tl.load(
                part_out_ptr
                + c_id * po_stride_c
                + q_head * po_stride_h
                + dims * po_stride_d,
                mask=d_valid,
                other=0.0,
            ).to(tl.float32)
            m_new = tl.maximum(m_acc, lse_s)
            w_old = tl.where(m_acc > -1e30, tl.math.exp2(m_acc - m_new), 0.0)
            w_new = tl.math.exp2(lse_s - m_new)
            o_acc = o_acc * w_old + o_s * w_new
            z_acc = z_acc * w_old + w_new
            m_acc = m_new

    safe_z = tl.where(z_acc > 0.0, z_acc, 1.0)
    final_o = o_acc / safe_z
    tl.store(
        out_ptr + b * out_stride_t + q_head * out_stride_h + dims * out_stride_d,
        final_o.to(out_ptr.dtype.element_ty),
        mask=d_valid,
    )


_TIDAR_SPLITKV_WS: dict[tuple, dict[str, torch.Tensor]] = {}
_TIDAR_SPLITKV_META: dict[tuple, dict[str, torch.Tensor]] = {}
_TIDAR_DEFAULT_SCALES: dict[int, torch.Tensor] = {}


def _get_default_one_scale(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _TIDAR_DEFAULT_SCALES.get(dev_idx)
    if t is None:
        t = torch.ones((1,), dtype=torch.float32, device=device)
        _TIDAR_DEFAULT_SCALES[dev_idx] = t
    return t


def _get_tidar_chunked_workspace(
    *,
    device: torch.device,
    max_chunks: int,
    max_bs: int,
    w_req: int,
    num_q_heads: int,
    head_dim: int,
    part_dtype: torch.dtype,
    window_key: int = -1,
    own_meta: bool = False,
) -> dict[str, torch.Tensor]:
    if own_meta or torch.cuda.is_current_stream_capturing():
        return {
            "part_out": torch.empty(
                (max_chunks, num_q_heads, w_req, head_dim),
                dtype=part_dtype,
                device=device,
            ),
            "part_lse": torch.empty(
                (max_chunks, num_q_heads, w_req),
                dtype=torch.float32,
                device=device,
            ),
            "chunk_offsets": torch.empty(
                (max_bs + 1,), dtype=torch.int32, device=device
            ),
            "chunk_req": torch.empty((max_chunks,), dtype=torch.int32, device=device),
            "chunk_local": torch.empty((max_chunks,), dtype=torch.int32, device=device),
            "chunk_k": torch.empty((1,), dtype=torch.int32, device=device),
            "total_chunks": torch.empty((1,), dtype=torch.int32, device=device),
        }
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    ws_key = (dev_idx, stream_id, num_q_heads, head_dim, part_dtype)
    meta_key = (dev_idx, stream_id, window_key)
    ws = _TIDAR_SPLITKV_WS.get(ws_key)
    meta = _TIDAR_SPLITKV_META.get(meta_key)
    need_out = max_chunks * num_q_heads * w_req * head_dim
    need_lse = max_chunks * num_q_heads * w_req
    ws_fits = (
        ws is not None
        and ws["part_out_flat"].numel() >= need_out
        and ws["part_lse_flat"].numel() >= need_lse
    )
    meta_fits = (
        meta is not None
        and meta["chunk_req"].shape[0] >= max_chunks
        and meta["chunk_offsets"].shape[0] >= max_bs + 1
    )
    if not ws_fits:
        cap_out = max(need_out, ws["part_out_flat"].numel() if ws is not None else 0)
        cap_lse = max(need_lse, ws["part_lse_flat"].numel() if ws is not None else 0)
        ws = {
            "part_out_flat": torch.empty((cap_out,), dtype=part_dtype, device=device),
            "part_lse_flat": torch.empty(
                (cap_lse,), dtype=torch.float32, device=device
            ),
        }
        _TIDAR_SPLITKV_WS[ws_key] = ws
    if not meta_fits:
        cap_chunks_m = max(
            max_chunks, meta["chunk_req"].shape[0] if meta is not None else 0
        )
        cap_bs = max(
            max_bs, meta["chunk_offsets"].shape[0] - 1 if meta is not None else 0
        )
        meta = {
            "chunk_offsets": torch.empty(
                (cap_bs + 1,), dtype=torch.int32, device=device
            ),
            "chunk_req": torch.empty((cap_chunks_m,), dtype=torch.int32, device=device),
            "chunk_local": torch.empty(
                (cap_chunks_m,), dtype=torch.int32, device=device
            ),
            "chunk_k": torch.empty((1,), dtype=torch.int32, device=device),
            "total_chunks": torch.empty((1,), dtype=torch.int32, device=device),
        }
        _TIDAR_SPLITKV_META[meta_key] = meta
    return {
        "part_out": ws["part_out_flat"][:need_out].view(
            max_chunks, num_q_heads, w_req, head_dim
        ),
        "part_lse": ws["part_lse_flat"][:need_lse].view(max_chunks, num_q_heads, w_req),
        **meta,
    }


def _get_or_build_chunked_plan(
    *,
    plan_cache: Optional[dict],
    plan_key: tuple,
    lens_1d: torch.Tensor,
    device: torch.device,
    bs: int,
    w_req: int,
    num_q_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    max_chunks: int,
    min_chunk_k: int,
    chunk_align: int,
    sliding_window_size: int,
    has_swa: bool,
    window_key: int,
) -> dict:
    ws = plan_cache.get(plan_key) if plan_cache is not None else None
    if not _plan_ws_valid(
        ws,
        device=device,
        max_chunks=max_chunks,
        bs=bs,
        w_req=w_req,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        dtype=dtype,
    ):
        ws = _get_tidar_chunked_workspace(
            device=device,
            max_chunks=max_chunks,
            max_bs=bs,
            w_req=w_req,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            part_dtype=dtype,
            window_key=window_key,
            own_meta=(plan_cache is not None),
        )
        block_b = max(16, triton.next_power_of_2(bs))
        _tidar_build_chunk_meta_kernel[(1,)](
            lens_1d,
            lens_1d.stride(0),
            ws["chunk_offsets"],
            ws["chunk_k"],
            ws["total_chunks"],
            int(sliding_window_size),
            bs,
            MIN_CHUNK_K=min_chunk_k,
            MAX_TOTAL_CHUNKS=max_chunks,
            BLOCK_B=block_b,
            CHUNK_ALIGN=chunk_align,
            HAS_SWA=has_swa,
            num_warps=4,
        )
        _tidar_build_chunk_table_kernel[(bs,)](
            ws["chunk_offsets"],
            ws["chunk_req"],
            ws["chunk_local"],
            BLOCK_C=64,
            num_warps=2,
        )
        if plan_cache is not None:
            plan_cache[plan_key] = ws
    return ws


def _plan_chunked_split_limits(
    *,
    device: torch.device,
    bs: int,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim: int,
    w_req: int,
    elem_bytes: int,
    fp8_kv: bool,
    workspace_budget_bytes: int = 16 * 1024 * 1024,
) -> tuple[int, int]:
    from sglang.srt.utils.device import get_device_core_count

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    num_cus = max(1, get_device_core_count(dev_idx))
    wave_chunks = max(bs, (2 * num_cus) // max(1, num_kv_heads))
    bytes_per_chunk = max(1, num_q_heads * w_req * (head_dim * elem_bytes + 4))
    budget_chunks = max(2 * bs, workspace_budget_bytes // bytes_per_chunk)
    max_chunks = min(budget_chunks, max(2 * bs, wave_chunks))
    base_k = 128 if fp8_kv else 64
    scale = max(1, (bs + 3) // 4)
    min_chunk_k = min(512, ((base_k * scale + 63) // 64) * 64)
    return max_chunks, min_chunk_k


def _plan_ws_valid(
    ws: Optional[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    max_chunks: int,
    bs: int,
    w_req: int,
    num_q_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> bool:
    if ws is None:
        return False
    po = ws.get("part_out")
    pl = ws.get("part_lse")
    co = ws.get("chunk_offsets")
    return (
        po is not None
        and pl is not None
        and co is not None
        and po.device == device
        and po.dtype == dtype
        and po.shape == (max_chunks, num_q_heads, w_req, head_dim)
        and pl.device == device
        and pl.shape == (max_chunks, num_q_heads, w_req)
        and co.device == device
        and co.shape == (bs + 1,)
    )


_CAPTURE_FALLBACK_NONCE = itertools.count(1)


@lru_cache(maxsize=1)
def _cuda_stream_capture_info_fn():
    if torch.version.hip is not None:
        return None
    try:
        fn = ctypes.CDLL("libcuda.so.1").cuStreamGetCaptureInfo_v2
    except (OSError, AttributeError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def _current_capture_scope(device: torch.device) -> tuple[bool, int, int]:
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    if not torch.cuda.is_current_stream_capturing():
        return (False, stream_ptr, 0)
    fn = _cuda_stream_capture_info_fn()
    if fn is not None:
        st, cid = ctypes.c_int(0), ctypes.c_uint64(0)
        rc = fn(
            ctypes.c_void_p(stream_ptr),
            ctypes.byref(st),
            ctypes.byref(cid),
            None,
            None,
            None,
        )
        if rc == 0 and st.value != 0 and cid.value != 0:
            return (True, stream_ptr, int(cid.value))
    return (True, stream_ptr, -next(_CAPTURE_FALLBACK_NONCE))


def _prepare_chunked_attn_context(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    lens_1d: torch.Tensor,
    bs: int,
    w_req: int,
    num_q_heads: int,
    head_dim: int,
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    plan_cache: Optional[dict],
    page_size: int,
    sliding_window_size: int,
    has_swa: bool,
    plan_tag,
    window_key: int,
):
    device = q.device
    k_flat = k_cache.view(-1, k_cache.shape[-2], head_dim)
    v_flat = v_cache.view(-1, v_cache.shape[-2], head_dim)
    num_kv_heads = int(k_flat.shape[1])
    gqa_ratio = num_q_heads // num_kv_heads
    fp8_kv = k_flat.element_size() == 1 and v_flat.element_size() == 1
    is_fnuz = fp8_kv and k_flat.dtype == torch.float8_e4m3fnuz
    fp8_max = 240.0 if is_fnuz else 448.0
    fp8_p_bias = 7.0 if is_fnuz else 8.0
    max_chunks, min_chunk_k = _plan_chunked_split_limits(
        device=device,
        bs=bs,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        w_req=w_req,
        elem_bytes=q.element_size(),
        fp8_kv=fp8_kv,
    )
    ps = int(page_size)
    eff_page_size = ps if (ps > 1 and (ps & (ps - 1)) == 0 and ps <= 64) else 1
    block_n = 64
    if eff_page_size > 1 and (block_n % eff_page_size) != 0:
        eff_page_size = 1
    chunk_align = max(block_n, eff_page_size)
    plan_key = (
        plan_tag,
        bs,
        w_req,
        num_q_heads,
        head_dim,
        max_chunks,
        min_chunk_k,
        chunk_align,
        q.dtype,
        device,
        *_current_capture_scope(device),
    )
    ws = _get_or_build_chunked_plan(
        plan_cache=plan_cache,
        plan_key=plan_key,
        lens_1d=lens_1d,
        device=device,
        bs=bs,
        w_req=w_req,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        dtype=q.dtype,
        max_chunks=max_chunks,
        min_chunk_k=min_chunk_k,
        chunk_align=chunk_align,
        sliding_window_size=sliding_window_size,
        has_swa=has_swa,
        window_key=window_key,
    )
    block_d = max(16, triton.next_power_of_2(head_dim))
    full_d = head_dim == block_d and k_flat.stride(2) == 1 and v_flat.stride(2) == 1
    one_sc = _get_default_one_scale(device) if fp8_kv else lens_1d
    return {
        "k_flat": k_flat,
        "v_flat": v_flat,
        "num_kv_heads": num_kv_heads,
        "gqa_ratio": gqa_ratio,
        "fp8_kv": fp8_kv,
        "fp8_max": fp8_max,
        "fp8_p_bias": fp8_p_bias,
        "max_chunks": max_chunks,
        "eff_page_size": eff_page_size,
        "block_n": block_n,
        "ws": ws,
        "block_d": block_d,
        "full_d": full_d,
        "k_sc_arg": k_scale if (fp8_kv and k_scale is not None) else one_sc,
        "v_sc_arg": v_scale if (fp8_kv and v_scale is not None) else one_sc,
    }


def tidar_static_mask_attention_fwd(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    custom_mask: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    sliding_window_size: int = -1,
    pos_offsets_int32: Optional[torch.Tensor] = None,
    suffix_mask: Optional[torch.Tensor] = None,
    full_to_swa_map: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    plan_cache: Optional[dict] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Two-stage proportional split-KV TiDAR attention with fused static suffix merge.

    When ``plan_cache`` is supplied, it caches per-step chunk metadata and
    isolated partial buffers for the current ``prefix_lens``. Callers must
    clear or pass a new ``plan_cache`` dict whenever ``prefix_lens`` changes.
    """
    total_q, num_q_heads, head_dim = q.shape
    w_req = int(custom_mask.shape[0])
    device = q.device
    if out is None:
        out = torch.empty(
            (total_q, num_q_heads, head_dim), dtype=q.dtype, device=device
        )
    if total_q == 0:
        return out
    if w_req <= 0:
        raise ValueError(
            f"custom_mask width must be > 0 for total_q={total_q}, got {w_req}"
        )
    if total_q % w_req != 0:
        raise ValueError(
            f"q rows ({total_q}) must be divisible by custom_mask width ({w_req})"
        )
    bs = total_q // w_req
    has_swa = sliding_window_size >= 0
    if has_swa and pos_offsets_int32 is None:
        if w_req == 1:
            pos_offsets_int32 = torch.zeros((1,), dtype=torch.int32, device=device)
        else:
            raise ValueError(
                "pos_offsets_int32 is required when sliding_window_size >= 0 and w_req > 1"
            )
    has_swa_map = has_swa and full_to_swa_map is not None
    pos_arg = pos_offsets_int32 if has_swa else prefix_lens
    swa_map_arg = full_to_swa_map if has_swa_map else prefix_lens
    eff_mask = suffix_mask if suffix_mask is not None else custom_mask
    win_key = int(sliding_window_size) if has_swa else -1
    ctx = _prepare_chunked_attn_context(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        lens_1d=prefix_lens,
        bs=bs,
        w_req=w_req,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        k_scale=k_scale,
        v_scale=v_scale,
        plan_cache=plan_cache,
        page_size=page_size,
        sliding_window_size=sliding_window_size,
        has_swa=has_swa,
        plan_tag=win_key,
        window_key=win_key,
    )
    k_flat, v_flat, ws = ctx["k_flat"], ctx["v_flat"], ctx["ws"]
    packed_m = w_req * ctx["gqa_ratio"]
    block_m = min(128, max(16, triton.next_power_of_2(packed_m)))
    num_m_tiles = triton.cdiv(packed_m, block_m)
    block_w = max(16, triton.next_power_of_2(w_req))
    row_tile = 16 if w_req > 16 else block_w
    num_row_tiles = triton.cdiv(w_req, row_tile)
    part_out, part_lse = ws["part_out"], ws["part_lse"]
    _tidar_prefix_chunked_part_kernel[
        (ctx["max_chunks"], ctx["num_kv_heads"] * num_m_tiles)
    ](
        q,
        k_flat,
        v_flat,
        req_to_token,
        req_pool_indices,
        prefix_lens,
        pos_arg,
        swa_map_arg,
        ws["chunk_req"],
        ws["chunk_local"],
        ws["chunk_k"],
        ws["total_chunks"],
        ctx["k_sc_arg"],
        ctx["v_sc_arg"],
        part_out,
        part_lse,
        *q.stride(),
        *k_flat.stride(),
        *v_flat.stride(),
        *req_to_token.stride(),
        req_pool_indices.stride(0),
        prefix_lens.stride(0),
        pos_arg.stride(0),
        swa_map_arg.stride(0),
        part_out.stride(0),
        part_out.stride(2),
        part_out.stride(1),
        part_out.stride(3),
        *part_lse.stride(),
        float(softmax_scale),
        int(sliding_window_size),
        W_REQ=w_req,
        NUM_KV_HEADS=ctx["num_kv_heads"],
        GQA_RATIO=ctx["gqa_ratio"],
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=ctx["block_n"],
        BLOCK_D=ctx["block_d"],
        PAGE_SIZE=ctx["eff_page_size"],
        NUM_M_TILES=num_m_tiles,
        HAS_SWA=has_swa,
        HAS_SWA_MAP=has_swa_map,
        FP8_KV=ctx["fp8_kv"],
        FP8_MAX=ctx["fp8_max"],
        FP8_P_BIAS=ctx["fp8_p_bias"],
        FULL_D=ctx["full_d"],
        num_warps=4,
        num_stages=2,
    )
    _tidar_chunked_combine_and_suffix_kernel[(bs, num_q_heads, num_row_tiles)](
        q,
        k,
        v,
        eff_mask,
        ws["chunk_offsets"],
        part_out,
        part_lse,
        out,
        float(softmax_scale) * 1.4426950408889634,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *eff_mask.stride(),
        *part_out.stride(),
        *part_lse.stride(),
        *out.stride(),
        W_REQ=w_req,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=ctx["num_kv_heads"],
        HEAD_DIM=head_dim,
        ROW_TILE=row_tile,
        BLOCK_W=block_w,
        BLOCK_D=ctx["block_d"],
        num_warps=4,
        num_stages=3,
    )
    return out


def ar_chunked_decode_attention_fwd(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    plan_cache: Optional[dict] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Two-stage proportional split-KV AR decode attention (w_req=1).

    When ``plan_cache`` is supplied, it caches per-step chunk metadata and
    isolated partial buffers for the current ``seq_lens``. Callers must clear
    or pass a new ``plan_cache`` dict whenever ``seq_lens`` changes.
    """
    bs, num_q_heads, head_dim = q.shape
    device = q.device
    if out is None:
        out = torch.empty((bs, num_q_heads, head_dim), dtype=q.dtype, device=device)
    if bs == 0:
        return out
    ctx = _prepare_chunked_attn_context(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        lens_1d=seq_lens,
        bs=bs,
        w_req=1,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        k_scale=k_scale,
        v_scale=v_scale,
        plan_cache=plan_cache,
        page_size=page_size,
        sliding_window_size=-1,
        has_swa=False,
        plan_tag="ar_decode",
        window_key=-2,
    )
    k_flat, v_flat, ws = ctx["k_flat"], ctx["v_flat"], ctx["ws"]
    part_out = ws["part_out"][:, :, 0]
    part_lse = ws["part_lse"][:, :, 0]
    _ar_decode_chunked_part_kernel[(ctx["max_chunks"], ctx["num_kv_heads"])](
        q,
        k_flat,
        v_flat,
        req_to_token,
        req_pool_indices,
        seq_lens,
        ws["chunk_req"],
        ws["chunk_local"],
        ws["chunk_k"],
        ws["total_chunks"],
        ctx["k_sc_arg"],
        ctx["v_sc_arg"],
        part_out,
        part_lse,
        *q.stride(),
        *k_flat.stride(),
        *v_flat.stride(),
        *req_to_token.stride(),
        req_pool_indices.stride(0),
        seq_lens.stride(0),
        *part_out.stride(),
        *part_lse.stride(),
        float(softmax_scale),
        GQA_RATIO=ctx["gqa_ratio"],
        HEAD_DIM=head_dim,
        BLOCK_M=max(16, triton.next_power_of_2(ctx["gqa_ratio"])),
        BLOCK_N=ctx["block_n"],
        BLOCK_D=ctx["block_d"],
        PAGE_SIZE=ctx["eff_page_size"],
        FP8_KV=ctx["fp8_kv"],
        FP8_MAX=ctx["fp8_max"],
        FP8_P_BIAS=ctx["fp8_p_bias"],
        FULL_D=ctx["full_d"],
        num_warps=4,
        num_stages=2,
    )
    _ar_decode_chunked_combine_kernel[(bs, num_q_heads)](
        ws["chunk_offsets"],
        part_out,
        part_lse,
        out,
        *part_out.stride(),
        *part_lse.stride(),
        *out.stride(),
        HEAD_DIM=head_dim,
        BLOCK_D=ctx["block_d"],
        num_warps=4,
    )
    return out
