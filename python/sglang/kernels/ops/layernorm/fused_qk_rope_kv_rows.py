# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo q/k head RMS norm + interleaved RoPE + K/V cache store (FP8 E4M3 or BF16) with
several tokens per program: extend passes (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV) and
large decode / target-verify batches (SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS).

The cache dtype picks the store: an FP8 E4M3 cache gets `fp8(x * (1 / scale))`, a BF16
cache (a BF16 SWA window sub-pool, SGLANG_OPT_SWA_KV_CACHE_DTYPE) the bf16 values the
unfused path writes (normed, rotated, rounded to bf16; V as loaded), unscaled. Q is
returned in bf16.

`fused_qk_rmsnorm_rope_kv_from_qkv` computes the same thing with one 4-warp program per
head row. At an Ergo TP8 16K-token extend that is 163,840 programs, each a short chain
of dependent loads (position -> cos/sin, token -> cache slot), and runs far below HBM
bandwidth (~110 us a layer for the three-launch path it replaces). Here a program loads
token-major tiles of `rows` tokens (their q heads as one [rows x heads, head_dim] tile,
k and v as [rows, head_dim]) with contiguous loads, and rotates RoPE pairs by split /
join instead of a second load.

Element arithmetic is the per-row kernel's, op for op: `a / rms * w` rounded to bf16,
the RoPE FMA with the other product rounded (`mul_rn_f32`), FP8 through
`_to_fp8_e4m3_satfinite` with an IEEE reciprocal of the scale. What decides
bit-exactness is the fp32 sum of squares per head: `_tree_sum_128` writes out the
per-row kernel's reduction tree as pairwise sums, so the result does not depend on the
tile layout (head_dim 128, one k/v head per rank).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    _pdl_kwargs,
    _to_fp8_e4m3_satfinite,
)


@triton.jit
def _tree_sum_128(sq, LEAD: tl.constexpr):
    """Sum over the last dim (128) of a [LEAD, 128] tile in the per-row kernel's order
    (lane xor 16..1 inside 4 warps of 32, then warps (w, w ^ 2), (w, w ^ 1))."""
    s = tl.sum(tl.reshape(sq, [LEAD, 4, 2, 16]), axis=2)
    s = tl.sum(tl.reshape(s, [LEAD, 4, 2, 8]), axis=2)
    s = tl.sum(tl.reshape(s, [LEAD, 4, 2, 4]), axis=2)
    s = tl.sum(tl.reshape(s, [LEAD, 4, 2, 2]), axis=2)
    s = tl.sum(tl.reshape(s, [LEAD, 4, 2]), axis=2)
    s = tl.sum(tl.reshape(s, [LEAD, 2, 2]), axis=1)
    return tl.sum(s, axis=1)


@triton.jit
def _norm_rope_tile(a, w, cos, sin, rms, LEAD: tl.constexpr, APPLY_ROPE: tl.constexpr):
    """[LEAD, 128] fp32 rows -> bf16-rounded (norm, then interleaved RoPE) values, the
    per-row kernel's element arithmetic. cos / sin: [LEAD, 64]."""
    normed = (a / rms[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
    if APPLY_ROPE:
        e, o = tl.split(tl.reshape(normed, [LEAD, 64, 2]))
        re = tl.fma(e, cos, -mul_rn_f32(o, sin)).to(tl.bfloat16).to(tl.float32)
        ro = tl.fma(o, cos, mul_rn_f32(e, sin)).to(tl.bfloat16).to(tl.float32)
        normed = tl.reshape(tl.join(re, ro), [LEAD, 128])
    return normed


@triton.jit(
    do_not_specialize=[
        "qkv_row_stride",
        "num_tokens",
        "k_cache_row_stride",
        "v_cache_row_stride",
    ]
)
def _qk_rope_kv_tok_kernel(
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    cache_loc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    qkv_row_stride,
    num_tokens,
    k_cache_row_stride,
    v_cache_row_stride,
    eps: tl.constexpr,
    QH: tl.constexpr,
    TOK: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
    STORE_FP8_KV: tl.constexpr = True,
):
    """TOK tokens per program, token-major (q [TOK*QH, 128], k / v [TOK, 128]);
    contiguous loads, no per-element index division; the per-row kernel's sum tree
    spelled out, so the result does not depend on the layout."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    D: tl.constexpr = 128
    t = tl.program_id(axis=0).to(tl.int64) * TOK + tl.arange(0, TOK).to(tl.int64)
    tm = t < num_tokens
    d = tl.arange(0, D)
    hq = tl.arange(0, QH)
    row = qkv_ptr + t * qkv_row_stride
    # q: [TOK, QH, D] -> [TOK * QH, D]
    q_off = hq[None, :, None] * D + d[None, None, :]
    qm = tm[:, None, None] & (q_off < QH * D)
    a_q = tl.load(row[:, None, None] + q_off, mask=qm, other=0.0).to(tl.float32)
    a_q = tl.reshape(a_q, [TOK * QH, D])
    a_k = tl.load(row[:, None] + QH * D + d[None, :], mask=tm[:, None], other=0.0)
    a_k = a_k.to(tl.float32)
    # V raw: a BF16 cache stores it as loaded, an FP8 one scales it in fp32.
    a_v = tl.load(row[:, None] + QH * D + D + d[None, :], mask=tm[:, None], other=0.0)
    loc = tl.load(cache_loc_ptr + t, mask=tm, other=0).to(tl.int64)
    w_q = tl.load(q_weight_ptr + d).to(tl.float32)
    w_k = tl.load(k_weight_ptr + d).to(tl.float32)
    rms_q = tl.sqrt(_tree_sum_128(a_q * a_q, TOK * QH) / D + eps)
    rms_k = tl.sqrt(_tree_sum_128(a_k * a_k, TOK) / D + eps)
    if APPLY_ROPE:
        pos = tl.load(positions_ptr + t, mask=tm, other=0).to(tl.int64)
        p = tl.arange(0, D // 2)
        cs = cos_sin_ptr + (pos * D)[:, None]
        cos = tl.load(cs + p[None, :], mask=tm[:, None], other=0.0)
        sin = tl.load(cs + D // 2 + p[None, :], mask=tm[:, None], other=0.0)
        cos_q = tl.reshape(
            tl.broadcast_to(cos[:, None, :], [TOK, QH, D // 2]), [TOK * QH, D // 2]
        )
        sin_q = tl.reshape(
            tl.broadcast_to(sin[:, None, :], [TOK, QH, D // 2]), [TOK * QH, D // 2]
        )
    else:
        cos = 0.0
        sin = 0.0
        cos_q = 0.0
        sin_q = 0.0
    q = _norm_rope_tile(a_q, w_q, cos_q, sin_q, rms_q, TOK * QH, APPLY_ROPE)
    k = _norm_rope_tile(a_k, w_k, cos, sin, rms_k, TOK, APPLY_ROPE)
    q_st = tl.reshape(q.to(tl.bfloat16), [TOK, QH, D])
    tl.store(q_out_ptr + (t * (QH * D))[:, None, None] + q_off, q_st, mask=qm)
    km = tm[:, None]
    k_dst = k_cache_ptr + (loc * k_cache_row_stride)[:, None] + d[None, :]
    v_dst = v_cache_ptr + (loc * v_cache_row_stride)[:, None] + d[None, :]
    if STORE_FP8_KV:
        inv_k = tl.div_rn(1.0, tl.load(k_scale_ptr))
        inv_v = tl.div_rn(1.0, tl.load(v_scale_ptr))
        tl.store(k_dst, _to_fp8_e4m3_satfinite(k * inv_k), mask=km)
        tl.store(v_dst, _to_fp8_e4m3_satfinite(a_v.to(tl.float32) * inv_v), mask=km)
    else:
        # BF16 cache: the bf16-rounded K (exact) and V as loaded.
        tl.store(k_dst, k.to(tl.bfloat16), mask=km)
        tl.store(v_dst, a_v.to(tl.bfloat16), mask=km)


def fused_qk_rope_kv_rows(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    *,
    q_size: int,
    k_size: int,
    head_dim: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    positions=None,
    cos_sin_cache=None,
    rows: int = 2,
) -> torch.Tensor:
    """`fused_qk_rmsnorm_rope_kv_from_qkv` (same arguments and outputs: bf16 Q; K/V in
    the cache's dtype, FP8 E4M3 scaled or BF16 unscaled) with `rows` tokens per program.
    head_dim 128, one k/v head, a power-of-two number of q heads."""
    assert head_dim == 128
    assert qkv.dim() == 2 and qkv.stride(1) == 1 and qkv.dtype == torch.bfloat16
    assert q_size % head_dim == 0 and k_size == head_dim
    assert q_size + 2 * k_size <= qkv.shape[1]
    num_q_heads = q_size // head_dim
    assert num_q_heads == triton.next_power_of_2(num_q_heads)
    assert q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert k_cache.dtype == v_cache.dtype
    store_fp8_kv = k_cache.dtype == torch.float8_e4m3fn
    assert store_fp8_kv or k_cache.dtype == torch.bfloat16, (
        f"K/V cache {k_cache.dtype}: FP8 E4M3 or BF16"
    )
    assert k_cache.dim() == v_cache.dim() == 2
    assert k_cache.shape[1] == v_cache.shape[1] == k_size
    assert k_cache.stride(1) == v_cache.stride(1) == 1
    if store_fp8_kv:
        assert k_scale.dtype == v_scale.dtype == torch.float32
        assert k_scale.numel() == v_scale.numel() == 1
    elif k_scale is None or v_scale is None:
        # BF16 cache: the scales are never read (STORE_FP8_KV=False).
        k_scale = v_scale = q_weight
    apply_rope = cos_sin_cache is not None
    if apply_rope:
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == head_dim
        assert positions is not None and positions.shape == (qkv.shape[0],)
        assert positions.dtype in (torch.int32, torch.int64)
        assert positions.stride(0) == 1
    num_tokens = qkv.shape[0]
    assert cache_loc.shape == (num_tokens,) and cache_loc.stride(0) == 1
    q_out = torch.empty((num_tokens, q_size), dtype=torch.bfloat16, device=qkv.device)
    if num_tokens == 0:
        return q_out
    _qk_rope_kv_tok_kernel[(triton.cdiv(num_tokens, rows),)](
        q_out,
        k_cache,
        v_cache,
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        cache_loc,
        k_scale,
        v_scale,
        qkv.stride(0),
        num_tokens,
        k_cache.stride(0),
        v_cache.stride(0),
        eps=eps,
        QH=num_q_heads,
        TOK=rows,
        APPLY_ROPE=apply_rope,
        STORE_FP8_KV=store_fp8_kv,
        num_warps=4,
        **_pdl_kwargs(),
    )
    return q_out
