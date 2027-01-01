from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32

# Larger grids contend with the preceding GEMM tail under PDL and regress on both GB300 and SM107.
_TABLE_QK_PDL_MAX_M = 48


@triton.jit
def _table_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    axis_map_ptr,
    pos_stride,
    row_stride,
    q_size,
    k_out_ptr,
    v_out_ptr,
    q_out_ptr,
    NHQ: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    MATCH_CUDA: tl.constexpr,
    BF16_TABLE: tl.constexpr,
    MROPE: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    KV_OUT: tl.constexpr,
    Q_OUT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM)
    if KV_OUT:
        # One head per program; programs past the Q / K heads copy a V head to its own row.
        NHK: tl.constexpr = NH - NHQ
        hv = tl.program_id(1) - NH
        if hv >= 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            d = tl.arange(0, D)
            v = tl.load(qkv_ptr + t * row_stride + q_size + (NHK + hv) * D + d)
            tl.store(v_out_ptr + (t * NHK + hv) * D + d, v)
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)[None, :]
    d_ar = tl.arange(0, D)[None, :]
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if MROPE:
        axis = tl.load(axis_map_ptr + half_ar)
        pos = tl.load(pos_ptr + axis * pos_stride + t).to(tl.int64)
    else:
        pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * D + half_ar)
    sin = tl.load(cos_sin_ptr + pos * D + HALF + half_ar)

    is_q = (heads < NHQ)[:, None]
    # Equal to heads * D, but that form changes Triton's codegen and breaks bit-exactness.
    col0 = tl.where(heads < NHQ, heads * D, q_size + (heads - NHQ) * D).to(tl.int64)
    row = (qkv_ptr + t * row_stride + col0)[:, None]
    mask = (heads < NH)[:, None]

    if MATCH_CUDA:
        lane = tl.arange(0, 32)[None, :]
        part = tl.full((HEADS_PER_PROGRAM, 32), 0, tl.float32)
        for i in tl.static_range(D // 32):
            x = tl.load(row + lane * (D // 32) + i, mask=mask, other=0)
            x = x.to(tl.float32)
            part = tl.fma(x, x, part)
        inv = cuda_rsqrtf(tl.fma(tl.sum(part, 1), 1.0 / D, EPS))[:, None]
    else:
        x = tl.load(row + d_ar, mask=mask, other=0).to(tl.float32)
        ms = tl.sum(x * x, 1) / D
        inv = (1.0 / tl.sqrt(ms + EPS))[:, None]
    w1 = tl.where(
        is_q, tl.load(q_weight_ptr + half_ar), tl.load(k_weight_ptr + half_ar)
    ).to(tl.float32)
    w2 = tl.where(
        is_q,
        tl.load(q_weight_ptr + HALF + half_ar),
        tl.load(k_weight_ptr + HALF + half_ar),
    ).to(tl.float32)
    x1 = tl.load(row + half_ar, mask=mask, other=0).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar, mask=mask, other=0).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16)
    x2 = x2.to(tl.bfloat16)
    if not BF16_TABLE:
        x1 = x1.to(tl.float32)
        x2 = x2.to(tl.float32)
        cos = cos.to(tl.float32)
        sin = sin.to(tl.float32)
    if MATCH_CUDA and not BF16_TABLE:
        o1 = tl.fma(x1, cos, -mul_rn_f32(x2, sin))
        o2 = tl.fma(x2, cos, mul_rn_f32(x1, sin))
    else:
        # A BF16 table uses triton_mrope_fused's expression, so its codegen matches.
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
    if KV_OUT:
        k_row = (k_out_ptr + (t * (NH - NHQ) + heads - NHQ) * D)[:, None]
        row = tl.where(is_q, row, k_row)
    if Q_OUT:
        q_row = (q_out_ptr + (t * NHQ + heads) * D)[:, None]
        row = tl.where(is_q, q_row, row)
    tl.store(row + half_ar, o1.to(tl.bfloat16), mask=mask)
    tl.store(row + HALF + half_ar, o2.to(tl.bfloat16), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def table_qk_norm_rope_(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    head_dim: int,
    eps: float,
    *,
    match_cuda: bool = False,
    axis_map: Optional[torch.Tensor] = None,
    kv_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_out: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
) -> None:
    """In-place QK RMSNorm + table-lookup neox RoPE on the fused QKV tensor.

    Reads cos/sin from the SAME rotary table as the unfused path, so there is
    no large-position angle drift (unlike theta-recompute kernels). V columns
    are untouched.

    ``match_cuda`` preserves the reduction and rounding of the separate CUDA
    QK-norm and RoPE kernels for head dimensions 64/128/256. It requires BF16
    QKV with contiguous columns, contiguous BF16 weights, a contiguous FP32
    or BF16 rotary table, and int32/int64 positions with unit token stride on
    the same CUDA device. Row-strided QKV and MRoPE positions are supported.

    MRoPE passes [3, T] positions and ``MRotaryEmbedding.axis_map``, the axis
    each rotary lane reads its position from. A BF16 table rotates in BF16 to
    match ``triton_mrope_fused``.

    With ``kv_out`` = (k, v), contiguous ``[T, num_k_heads * head_dim]`` each, the normed / roped K and a copy
    of V are written there instead of into ``qkv`` (not with ``match_cuda``). Likewise with ``q_out``,
    contiguous ``[T, num_q_heads * head_dim]``, for the normed / roped Q.
    """
    if match_cuda:
        assert head_dim in (64, 128, 256)
        assert qkv.ndim == 2 and qkv.stride(1) == 1
        assert qkv.shape[1] == (num_q_heads + 2 * num_k_heads) * head_dim
        assert qkv.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16
        assert q_weight.shape == k_weight.shape == (head_dim,)
        assert q_weight.is_contiguous() and k_weight.is_contiguous()
        assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim
        assert cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        assert cos_sin_cache.is_contiguous()
        num_axes = () if axis_map is None else (3,)
        assert positions.shape == (*num_axes, qkv.shape[0])
        assert positions.stride(-1) == 1
        assert positions.dtype in (torch.int32, torch.int64)
        if axis_map is not None:
            assert axis_map.shape == (head_dim // 2,) and axis_map.is_contiguous()
            assert axis_map.dtype == torch.int64
        assert qkv.is_cuda and all(
            t.device == qkv.device
            for t in (positions, q_weight, k_weight, cos_sin_cache, axis_map)
            if t is not None
        )
    T = qkv.shape[0]
    if T == 0:
        return
    num_heads = num_q_heads + num_k_heads
    # Measured on B300: one head per program wins up to ~1k (token, head) rows,
    # eight heads over four warps above that.
    if not match_cuda:
        heads_per_program, num_warps = 1, 4
    elif T * num_heads <= 1024:
        heads_per_program, num_warps = 1, 1
    else:
        heads_per_program, num_warps = 8, 4
    k_out, v_out = kv_out if kv_out is not None else (None, None)
    if kv_out is not None:
        assert not match_cuda and heads_per_program == 1
        grid = (T, num_heads + num_k_heads)
    else:
        grid = (T, triton.cdiv(num_heads, heads_per_program))
    launch_pdl = use_pdl and is_arch_support_pdl() and T <= _TABLE_QK_PDL_MAX_M
    pdl = {"USE_PDL": True, "launch_pdl": True} if launch_pdl else {}
    _table_qk_norm_rope_kernel[grid](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        axis_map,
        positions.stride(0),
        qkv.stride(0),
        num_q_heads * head_dim,
        k_out,
        v_out,
        q_out,
        NHQ=num_q_heads,
        NH=num_heads,
        D=head_dim,
        EPS=eps,
        MATCH_CUDA=match_cuda,
        BF16_TABLE=cos_sin_cache.dtype == torch.bfloat16,
        MROPE=axis_map is not None,
        HEADS_PER_PROGRAM=heads_per_program,
        KV_OUT=kv_out is not None,
        Q_OUT=q_out is not None,
        num_warps=num_warps,
        **pdl,
    )


@triton.jit
def _to_fp8_e4m3_satfinite(x):
    x = tl.where(x > 448.0, 448.0, x)
    x = tl.where(x < -448.0, -448.0, x)
    return x.to(tl.float8e4nv)


@triton.jit
def _table_qk_norm_rope_fp8_kv_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    row_stride,
    q_size,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    loc_ptr,
    k_scale_ptr,
    v_scale_ptr,
    k_cache_stride,
    v_cache_stride,
    NHQ: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    heads = head + tl.arange(0, 1)
    NHK: tl.constexpr = NH - NHQ
    hv = head - NH
    if hv >= 0:
        d = tl.arange(0, D)
        v = tl.load(qkv_ptr + t * row_stride + q_size + (NHK + hv) * D + d)
        inv_v = tl.div_rn(1.0, tl.load(v_scale_ptr))
        v8 = _to_fp8_e4m3_satfinite(v.to(tl.float32) * inv_v)
        # Slot 0 is reserved for CUDA-graph padding; predicate K/V stores on slot > 0.
        loc = tl.load(loc_ptr + t).to(tl.int64)
        valid_kv = loc > 0
        safe_loc = tl.where(valid_kv, loc, 0)
        tl.store(
            v_cache_ptr + safe_loc * v_cache_stride + hv * D + d,
            v8,
            mask=valid_kv,
        )
        return

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)[None, :]
    d_ar = tl.arange(0, D)[None, :]
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * D + half_ar)
    sin = tl.load(cos_sin_ptr + pos * D + HALF + half_ar)

    is_q = (heads < NHQ)[:, None]
    col0 = tl.where(heads < NHQ, heads * D, q_size + (heads - NHQ) * D).to(tl.int64)
    row = (qkv_ptr + t * row_stride + col0)[:, None]
    mask = (heads < NH)[:, None]

    x = tl.load(row + d_ar, mask=mask, other=0).to(tl.float32)
    ms = tl.sum(x * x, 1) / D
    inv = (1.0 / tl.sqrt(ms + EPS))[:, None]
    w1 = tl.where(
        is_q, tl.load(q_weight_ptr + half_ar), tl.load(k_weight_ptr + half_ar)
    ).to(tl.float32)
    w2 = tl.where(
        is_q,
        tl.load(q_weight_ptr + HALF + half_ar),
        tl.load(k_weight_ptr + HALF + half_ar),
    ).to(tl.float32)
    x1 = tl.load(row + half_ar, mask=mask, other=0).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar, mask=mask, other=0).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16)
    x2 = x2.to(tl.bfloat16)
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    cos = cos.to(tl.float32)
    sin = sin.to(tl.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    o1 = o1.to(tl.bfloat16).to(tl.float32)
    o2 = o2.to(tl.bfloat16).to(tl.float32)

    q_row = (q_out_ptr + t * q_size + heads * D)[:, None]
    tl.store(q_row + half_ar, _to_fp8_e4m3_satfinite(o1), mask=mask & is_q)
    tl.store(q_row + HALF + half_ar, _to_fp8_e4m3_satfinite(o2), mask=mask & is_q)
    loc = tl.load(loc_ptr + t, mask=head >= NHQ, other=0).to(tl.int64)
    valid_kv = loc > 0
    safe_loc = tl.where(valid_kv, loc, 0)
    k_head = tl.where(heads >= NHQ, heads - NHQ, 0)
    inv_k = tl.div_rn(1.0, tl.load(k_scale_ptr))
    k_row = (k_cache_ptr + safe_loc * k_cache_stride + k_head * D)[:, None]
    is_k = mask & (heads >= NHQ)[:, None] & valid_kv
    tl.store(k_row + half_ar, _to_fp8_e4m3_satfinite(o1 * inv_k), mask=is_k)
    tl.store(k_row + HALF + half_ar, _to_fp8_e4m3_satfinite(o2 * inv_k), mask=is_k)


def table_qk_norm_rope_fp8_kv(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    head_dim: int,
    eps: float,
    *,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> torch.Tensor:
    T = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_k_heads * head_dim
    if not (qkv.ndim == 2 and qkv.stride(1) == 1 and (qkv.dtype == torch.bfloat16)):
        raise ValueError(
            "Invalid tensor contract: qkv.ndim == 2 and qkv.stride(1) == 1 and (qkv.dtype == torch.bfloat16)"
        )
    if not (qkv.shape[1] >= q_size + 2 * kv_size):
        raise ValueError(
            "Invalid tensor contract: qkv.shape[1] >= q_size + 2 * kv_size"
        )
    if not (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()):
        raise ValueError(
            "Invalid tensor contract: cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()"
        )
    if not (cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim):
        raise ValueError(
            "Invalid tensor contract: cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == head_dim"
        )
    if not (positions.shape == (T,) and positions.stride(0) == 1):
        raise ValueError(
            "Invalid tensor contract: positions.shape == (T,) and positions.stride(0) == 1"
        )
    if not (cache_loc.shape == (T,) and cache_loc.stride(0) == 1):
        raise ValueError(
            "Invalid tensor contract: cache_loc.shape == (T,) and cache_loc.stride(0) == 1"
        )
    if not (k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn):
        raise ValueError(
            "Invalid tensor contract: k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn"
        )
    if not (k_cache.ndim == v_cache.ndim == 2):
        raise ValueError("Invalid tensor contract: k_cache.ndim == v_cache.ndim == 2")
    if not (k_cache.shape[1] == v_cache.shape[1] == kv_size):
        raise ValueError(
            "Invalid tensor contract: k_cache.shape[1] == v_cache.shape[1] == kv_size"
        )
    if not (k_cache.stride(1) == v_cache.stride(1) == 1):
        raise ValueError(
            "Invalid tensor contract: k_cache.stride(1) == v_cache.stride(1) == 1"
        )
    if not (k_scale.dtype == v_scale.dtype == torch.float32):
        raise ValueError(
            "Invalid tensor contract: k_scale.dtype == v_scale.dtype == torch.float32"
        )
    if not (k_scale.numel() == v_scale.numel() == 1):
        raise ValueError(
            "Invalid tensor contract: k_scale.numel() == v_scale.numel() == 1"
        )
    q_out = torch.empty((T, q_size), dtype=torch.float8_e4m3fn, device=qkv.device)
    if T == 0:
        return q_out
    num_heads = num_q_heads + num_k_heads
    _table_qk_norm_rope_fp8_kv_kernel[(T, num_heads + num_k_heads)](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        qkv.stride(0),
        q_size,
        q_out,
        k_cache,
        v_cache,
        cache_loc,
        k_scale,
        v_scale,
        k_cache.stride(0),
        v_cache.stride(0),
        NHQ=num_q_heads,
        NH=num_heads,
        D=head_dim,
        EPS=eps,
        num_warps=4,
    )
    return q_out
