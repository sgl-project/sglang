# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for LingBot-VLA-2.0 6B on Blackwell SM100/SM103.

Targets both the 36-layer Qwen3-VL PrefixModel and the 36-layer x 10-step
sparse MoE ActionModel:

- ``lingbot_vla_qkv_qknorm_rope``: unpacks packed QKV, applies Q/K RMSNorm(128)
  and 3D MRoPE, and writes contiguous Q/K/V directly into the prefix KV cache.
- ``lingbot_vla_prefix_causal_gqa``: BF16 Tensor-Core FlashAttention with
  native GQA and exact padding+causal masking (NaN-safe on padded rows).
- ``lingbot_vla_add_rmsnorm``: fused residual addition and RMSNorm.
- ``lingbot_vla_silu_mul``: fused SiLU and elementwise multiply on packed
  ``[gate | up]`` MLP projections.
- ``lingbot_vla_action_rope_split_gqa_attn``: single-kernel RoPE + split-KV
  GQA FlashAttention (``BLOCK_M=16`` for high SM100 occupancy) reading prefix
  KV and packed suffix QKV without ``cat`` or ``repeat_interleave``.
- ``lingbot_vla_add_adaptive_rmsnorm``: fused residual addition and
  time-conditioned AdaptiveNorm using precomputed ``(gamma, beta)``.
- ``lingbot_vla_router_topk4``: fused Tensor-Core FP32 router projection +
  sigmoid + correction bias + deterministic TopK4 + pairwise normalization.
- ``lingbot_vla_routed_experts_sm100``: fused grouped MoE combining
  ``gate+up+SiLU*up*weight``, ``down_proj``, and
  ``sum_topk4 + shared + residual`` (with optional fused next-layer
  ``AdaptiveNorm``).
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.jit.utils import device_guard
from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32, silu_f32


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# =============================================================================
# 1. PrefixModel LM: Packed QKV -> QK-RMSNorm + MRoPE + KV Cache Store
# =============================================================================
@triton.jit
def _lingbot_vla_qkv_qknorm_rope_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qkv_stride_b,
    qkv_stride_s,
    q_stride_b,
    q_stride_s,
    q_stride_h,
    k_stride_b,
    k_stride_s,
    k_stride_h,
    v_stride_b,
    v_stride_s,
    v_stride_h,
    S,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HALF_D: tl.constexpr,
    ROUND_NORM: tl.constexpr,
):
    tok = tl.program_id(0)
    h_idx = tl.program_id(1)
    b = tok // S
    s = tok % S
    D: tl.constexpr = 2 * HALF_D
    offs_h = tl.arange(0, HALF_D)

    src_base = qkv_ptr + b * qkv_stride_b + s * qkv_stride_s + h_idx * D
    x0 = tl.load(src_base + offs_h).to(tl.float32)
    x1 = tl.load(src_base + HALF_D + offs_h).to(tl.float32)

    if h_idx >= HQ + HKV:
        hv = h_idx - HQ - HKV
        v_base = v_out_ptr + b * v_stride_b + s * v_stride_s + hv * v_stride_h
        tl.store(v_base + offs_h, x0.to(v_out_ptr.dtype.element_ty))
        tl.store(v_base + HALF_D + offs_h, x1.to(v_out_ptr.dtype.element_ty))
        return

    w_ptr = qw_ptr if h_idx < HQ else kw_ptr
    w0 = tl.load(w_ptr + offs_h).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_D + offs_h).to(tl.float32)
    if ROUND_NORM:
        # Preserve the 32-lane reduction of the release's 128-wide RMSNorm.
        lanes = tl.arange(0, 32)
        acc = tl.full((32,), 0.0, tl.float32)
        for group in tl.static_range(4):
            z = tl.load(src_base + group * 32 + lanes).to(tl.float32)
            acc += mul_rn_f32(z, z)
        for i in tl.static_range(5):
            acc += tl.gather(acc, lanes ^ (1 << i), 0)
        mean = tl.sum(tl.where(lanes == 0, acc, 0.0), 0) * (1.0 / 128)
        rstd = cuda_rsqrtf(mean + eps)
        n0 = ((x0 * rstd).to(tl.bfloat16) * w0).to(tl.bfloat16).to(tl.float32)
        n1 = ((x1 * rstd).to(tl.bfloat16) * w1).to(tl.bfloat16).to(tl.float32)
    else:
        mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
        rstd = tl.rsqrt(mean_sq + eps)
        n0 = x0 * rstd * w0
        n1 = x1 * rstd * w1

    cs_base = (b * S + s) * D
    c0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    c1 = tl.load(cos_ptr + cs_base + HALF_D + offs_h).to(tl.float32)
    s0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + HALF_D + offs_h).to(tl.float32)

    r0 = n0 * c0 - n1 * s0
    r1 = n1 * c1 + n0 * s1

    if h_idx < HQ:
        q_base = q_out_ptr + b * q_stride_b + s * q_stride_s + h_idx * q_stride_h
        tl.store(q_base + offs_h, r0.to(q_out_ptr.dtype.element_ty))
        tl.store(q_base + HALF_D + offs_h, r1.to(q_out_ptr.dtype.element_ty))
    else:
        hk = h_idx - HQ
        k_base = k_out_ptr + b * k_stride_b + s * k_stride_s + hk * k_stride_h
        tl.store(k_base + offs_h, r0.to(k_out_ptr.dtype.element_ty))
        tl.store(k_base + HALF_D + offs_h, r1.to(k_out_ptr.dtype.element_ty))


def lingbot_vla_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    round_norm: bool = False,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seqlen, _ = qkv.shape
    if round_norm and (head_dim != 128 or qkv.dtype != torch.bfloat16):
        raise ValueError("Rounded QK normalization requires BF16 and 128-wide heads")
    dtype = torch.float32 if round_norm else qkv.dtype
    if q_out is None:
        q_out = torch.empty(
            (bsz, seqlen, num_heads, head_dim), device=qkv.device, dtype=dtype
        )
    if k_out is None:
        k_out = torch.empty(
            (bsz, seqlen, num_kv_heads, head_dim), device=qkv.device, dtype=dtype
        )
    if v_out is None:
        v_out = torch.empty(
            (bsz, seqlen, num_kv_heads, head_dim), device=qkv.device, dtype=dtype
        )
    with device_guard(qkv):
        grid = (bsz * seqlen, num_heads + 2 * num_kv_heads)
        _lingbot_vla_qkv_qknorm_rope_kernel[grid](
            qkv,
            q_weight,
            k_weight,
            cos.contiguous(),
            sin.contiguous(),
            q_out,
            k_out,
            v_out,
            qkv.stride(0),
            qkv.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            v_out.stride(0),
            v_out.stride(1),
            v_out.stride(2),
            seqlen,
            float(eps),
            HQ=num_heads,
            HKV=num_kv_heads,
            HALF_D=head_dim // 2,
            ROUND_NORM=round_norm,
            num_warps=1 if round_norm else 4,
            enable_fp_fusion=not round_norm,
        )
    return q_out, k_out, v_out


# =============================================================================
# 2. PrefixModel LM: BF16 Tensor-Core Causal GQA Attention (NaN-safe padding)
# =============================================================================
@triton.jit
def _lingbot_vla_prefix_causal_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    valid_ptr,
    out_ptr,
    q_stride_b,
    q_stride_s,
    q_stride_h,
    k_stride_b,
    k_stride_s,
    k_stride_h,
    v_stride_b,
    v_stride_s,
    v_stride_h,
    out_stride_b,
    out_stride_s,
    S,
    sm_scale,
    HQ: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    hq = tl.program_id(1)
    b = tl.program_id(2)
    hkv = hq // GROUPS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S
    offs_d = tl.arange(0, HEAD_DIM)

    q_head_base = q_ptr + b * q_stride_b + hq * q_stride_h
    q = tl.load(
        q_head_base + offs_m[:, None] * q_stride_s + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    q_scaled = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)

    q_valid = tl.load(valid_ptr + b * S + offs_m, mask=mask_m, other=False)
    m_i = tl.full((BLOCK_M,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    k_head_base = k_ptr + b * k_stride_b + hkv * k_stride_h
    v_head_base = v_ptr + b * v_stride_b + hkv * v_stride_h

    max_n = tl.minimum(S, (pid_m + 1) * BLOCK_M)
    for n0 in range(0, max_n, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        k_valid = tl.load(valid_ptr + b * S + offs_n, mask=mask_n, other=False)
        k = tl.load(
            k_head_base + offs_n[:, None] * k_stride_s + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        qk = tl.dot(q_scaled, tl.trans(k), out_dtype=tl.float32)
        allow = (
            q_valid[:, None] & k_valid[None, :] & (offs_n[None, :] <= offs_m[:, None])
        )
        qk = tl.where(allow, qk, -1e30)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(
            v_head_base + offs_n[:, None] * v_stride_s + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_ij

    inv_l = tl.where(q_valid & (l_i > 0.0), 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)
    out_base = (
        out_ptr + b * out_stride_b + offs_m[:, None] * out_stride_s + hq * HEAD_DIM
    )
    tl.store(out_base + offs_d[None, :], out, mask=mask_m[:, None])


def lingbot_vla_prefix_causal_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, seqlen, num_heads, head_dim = q.shape
    num_kv_heads = int(k.shape[2])
    if out is None:
        out = torch.empty(
            (bsz, seqlen, num_heads * head_dim), device=q.device, dtype=q.dtype
        )
    block_m = 64
    block_n = 64
    with device_guard(q):
        grid = (triton.cdiv(seqlen, block_m), num_heads, bsz)
        _lingbot_vla_prefix_causal_gqa_kernel[grid](
            q,
            k,
            v,
            valid.contiguous(),
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            seqlen,
            head_dim**-0.5,
            HQ=num_heads,
            GROUPS=num_heads // num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
    return out


# =============================================================================
# 3. Fused Residual Add + RMSNorm & Fused SiLU * Mul
# =============================================================================
@triton.jit
def _lingbot_vla_add_rmsnorm_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    sum_out_ptr,
    norm_out_ptr,
    n_rows,
    eps,
    W_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_W)
    mask = cols < W_DIM
    offs = row.to(tl.int64) * W_DIM + cols
    vr = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    vd = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s_q = (vr + vd).to(sum_out_ptr.dtype.element_ty)
    tl.store(sum_out_ptr + offs, s_q, mask=mask)

    sf = s_q.to(tl.float32)
    mean_sq = tl.sum(sf * sf, axis=0) / W_DIM
    rstd = tl.rsqrt(mean_sq + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (sf * rstd).to(norm_out_ptr.dtype.element_ty).to(tl.float32) * w
    tl.store(norm_out_ptr + offs, y.to(norm_out_ptr.dtype.element_ty), mask=mask)


def lingbot_vla_add_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    sum_out: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = int(residual.shape[-1])
    n_rows = residual.numel() // width
    if sum_out is None:
        sum_out = torch.empty_like(residual)
    if norm_out is None:
        norm_out = torch.empty_like(residual)
    block_w = _next_pow2(width)
    with device_guard(residual):
        _lingbot_vla_add_rmsnorm_kernel[(n_rows,)](
            residual,
            delta,
            weight,
            sum_out,
            norm_out,
            n_rows,
            float(eps),
            W_DIM=width,
            BLOCK_W=block_w,
            num_warps=4,
        )
    return sum_out, norm_out


@triton.jit
def _lingbot_vla_silu_mul_kernel(
    gu_ptr,
    out_ptr,
    n_rows,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND_SILU: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    if row >= n_rows:
        return
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    row64 = row.to(tl.int64)
    g = tl.load(gu_ptr + row64 * (2 * N) + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row64 * (2 * N) + N + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if ROUND_SILU:
        y = silu_f32(g).to(out_ptr.dtype.element_ty).to(tl.float32) * u
    else:
        y = (g * tl.sigmoid(g) * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row64 * N + cols, y, mask=mask)


def lingbot_vla_silu_mul(
    gate_up: torch.Tensor,
    *,
    round_silu: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    n = int(gate_up.shape[-1]) // 2
    lead = gate_up.shape[:-1]
    n_rows = gate_up.numel() // (2 * n)
    if out is None:
        out = torch.empty((*lead, n), device=gate_up.device, dtype=gate_up.dtype)
    block_n = 512 if n >= 512 else _next_pow2(n)
    with device_guard(gate_up):
        grid = (n_rows, triton.cdiv(n, block_n))
        _lingbot_vla_silu_mul_kernel[grid](
            gate_up,
            out,
            n_rows,
            N=n,
            BLOCK_N=block_n,
            ROUND_SILU=round_silu,
            num_warps=4,
        )
    return out


# =============================================================================
# 4. ActionModel: Fused Residual Add + Precomputed-Time AdaptiveNorm
# =============================================================================
@triton.jit
def _action_rstd(x, eps, N: tl.constexpr, RELEASE: tl.constexpr):
    if RELEASE:
        # Recreate the six 128-element loads of ATen's vectorized 768-wide reduction.
        tl.static_assert(N == 768)
        sq = tl.permute(tl.reshape(mul_rn_f32(x, x), (8, 32, 4)), (1, 2, 0))
        even, odd = tl.split(tl.reshape(sq, (32, 4, 4, 2)))
        low, high = tl.split(tl.reshape(even, (32, 4, 2, 2)))
        low1, high1 = tl.split(tl.reshape(odd, (32, 4, 2, 2)))
        p0, p4 = tl.split(low)
        p1, p5 = tl.split(low1)
        p2, _ = tl.split(high)
        p3, _ = tl.split(high1)
        acc = p0 + p1 + p2 + p3 + p4 + p5
        ev, od = tl.split(tl.reshape(acc, (32, 2, 2)))
        a, c = tl.split(ev)
        b, d = tl.split(od)
        partial = a + b + c + d
        lanes = tl.arange(0, 32)
        for i in tl.static_range(5):
            partial += tl.gather(partial, lanes ^ (1 << i), 0)
        mean_sq = tl.sum(tl.where(lanes == 0, partial, 0.0), 0) * (1.0 / N)
        return cuda_rsqrtf(mean_sq + eps)
    else:
        return tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)


@triton.jit
def _lingbot_vla_add_adaptive_rmsnorm_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    gamma_ptr,
    beta_ptr,
    sum_out_ptr,
    norm_out_ptr,
    n_rows,
    eps,
    HAS_DELTA: tl.constexpr,
    RELEASE: tl.constexpr,
    W_DIM: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_W)
    mask = cols < W_DIM
    offs = row.to(tl.int64) * W_DIM + cols
    vr = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_DELTA:
        vd = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s_q = (vr + vd).to(sum_out_ptr.dtype.element_ty)
        tl.store(sum_out_ptr + offs, s_q, mask=mask)
        sf = s_q.to(tl.float32)
    else:
        sf = vr

    rstd = _action_rstd(sf, eps, W_DIM, RELEASE)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (1.0 + g) * (w * (sf * rstd)) + b
    tl.store(norm_out_ptr + offs, y.to(norm_out_ptr.dtype.element_ty), mask=mask)


def lingbot_vla_add_adaptive_rmsnorm(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    eps: float = 1e-6,
    release_norm: bool = False,
    sum_out: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = int(residual.shape[-1])
    n_rows = residual.numel() // width
    has_delta = delta is not None
    if has_delta:
        if sum_out is None:
            sum_out = torch.empty_like(residual)
    else:
        sum_out = residual
    if norm_out is None:
        norm_out = torch.empty_like(residual)
    block_w = _next_pow2(width)
    with device_guard(residual):
        _lingbot_vla_add_adaptive_rmsnorm_kernel[(n_rows,)](
            residual,
            delta if delta is not None else residual,
            weight,
            gamma,
            beta,
            sum_out,
            norm_out,
            n_rows,
            float(eps),
            HAS_DELTA=has_delta,
            W_DIM=width,
            BLOCK_W=block_w,
            RELEASE=release_norm,
            enable_fp_fusion=not release_norm,
            num_warps=1 if release_norm else 4,
        )
    return sum_out, norm_out


# =============================================================================
# 5. ActionModel: Single-Kernel RoPE + Split-KV GQA FlashAttention (BM=16!)
# =============================================================================
@triton.jit
def _lingbot_vla_action_rope_split_gqa_kernel(
    qkv_ptr,
    pk_ptr,
    pv_ptr,
    valid_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    qkv_stride_b,
    qkv_stride_s,
    pk_stride_b,
    pk_stride_s,
    pk_stride_h,
    pv_stride_b,
    pv_stride_s,
    pv_stride_h,
    out_stride_b,
    out_stride_s,
    S_p,
    S_q,
    sm_scale,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    GROUPS: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SQ: tl.constexpr,
):
    pid_m = tl.program_id(0)
    hq = tl.program_id(1)
    b = tl.program_id(2)
    hkv = hq // GROUPS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S_q
    offs_h = tl.arange(0, HALF_D)
    D: tl.constexpr = 2 * HALF_D

    q_base = qkv_ptr + b * qkv_stride_b + offs_m[:, None] * qkv_stride_s + hq * D
    q0 = tl.load(q_base + offs_h[None, :], mask=mask_m[:, None], other=0.0).to(
        tl.float32
    )
    q1 = tl.load(q_base + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0.0).to(
        tl.float32
    )

    cs_m = b * S_q * D + offs_m[:, None] * D
    c0_m = tl.load(
        cos_ptr + cs_m + offs_h[None, :], mask=mask_m[:, None], other=1.0
    ).to(tl.float32)
    c1_m = tl.load(
        cos_ptr + cs_m + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=1.0
    ).to(tl.float32)
    s0_m = tl.load(
        sin_ptr + cs_m + offs_h[None, :], mask=mask_m[:, None], other=0.0
    ).to(tl.float32)
    s1_m = tl.load(
        sin_ptr + cs_m + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0.0
    ).to(tl.float32)

    qr0 = ((q0 * c0_m - q1 * s0_m) * sm_scale).to(tl.bfloat16)
    qr1 = ((q1 * c1_m + q0 * s1_m) * sm_scale).to(tl.bfloat16)

    m_i = tl.full((BLOCK_M,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

    # Phase 1: Prefix KV [0 .. S_p)
    pk_head_base = pk_ptr + b * pk_stride_b + hkv * pk_stride_h
    pv_head_base = pv_ptr + b * pv_stride_b + hkv * pv_stride_h
    for n0 in range(0, S_p, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S_p
        vld = tl.load(valid_ptr + b * S_p + offs_n, mask=mask_n, other=False)
        k0 = tl.load(
            pk_head_base + offs_n[:, None] * pk_stride_s + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        k1 = tl.load(
            pk_head_base + offs_n[:, None] * pk_stride_s + HALF_D + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        qk = tl.dot(qr0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(
            qr1, tl.trans(k1), out_dtype=tl.float32
        )
        qk = tl.where(vld[None, :], qk, -1e30)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        p_bf = p.to(tl.bfloat16)
        v0 = tl.load(
            pv_head_base + offs_n[:, None] * pv_stride_s + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        v1 = tl.load(
            pv_head_base + offs_n[:, None] * pv_stride_s + HALF_D + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, v1, out_dtype=tl.float32)
        m_i = m_ij

    # Phase 2: Suffix KV [0 .. S_q) with on-the-fly RoPE directly from packed qkv
    k_col_base = (HQ + hkv) * D
    v_col_base = (HQ + HKV + hkv) * D
    offs_n = tl.arange(0, BLOCK_SQ)
    mask_n = offs_n < S_q
    sk_base = qkv_ptr + b * qkv_stride_b + offs_n[:, None] * qkv_stride_s + k_col_base
    sv_base = qkv_ptr + b * qkv_stride_b + offs_n[:, None] * qkv_stride_s + v_col_base
    sk0 = tl.load(sk_base + offs_h[None, :], mask=mask_n[:, None], other=0.0).to(
        tl.float32
    )
    sk1 = tl.load(
        sk_base + HALF_D + offs_h[None, :], mask=mask_n[:, None], other=0.0
    ).to(tl.float32)
    cs_n = b * S_q * D + offs_n[:, None] * D
    c0_n = tl.load(
        cos_ptr + cs_n + offs_h[None, :], mask=mask_n[:, None], other=1.0
    ).to(tl.float32)
    c1_n = tl.load(
        cos_ptr + cs_n + HALF_D + offs_h[None, :], mask=mask_n[:, None], other=1.0
    ).to(tl.float32)
    s0_n = tl.load(
        sin_ptr + cs_n + offs_h[None, :], mask=mask_n[:, None], other=0.0
    ).to(tl.float32)
    s1_n = tl.load(
        sin_ptr + cs_n + HALF_D + offs_h[None, :], mask=mask_n[:, None], other=0.0
    ).to(tl.float32)
    skr0 = (sk0 * c0_n - sk1 * s0_n).to(tl.bfloat16)
    skr1 = (sk1 * c1_n + sk0 * s1_n).to(tl.bfloat16)
    qk = tl.dot(qr0, tl.trans(skr0), out_dtype=tl.float32) + tl.dot(
        qr1, tl.trans(skr1), out_dtype=tl.float32
    )
    suf_ok = mask_n[None, :] & ((offs_m[:, None] > 0) | (offs_n[None, :] == 0))
    qk = tl.where(suf_ok, qk, -1e30)

    m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
    p = tl.exp(qk - m_ij[:, None])
    alpha = tl.exp(m_i - m_ij)
    l_i = l_i * alpha + tl.sum(p, axis=1)

    p_bf = p.to(tl.bfloat16)
    sv0 = tl.load(sv_base + offs_h[None, :], mask=mask_n[:, None], other=0.0).to(
        tl.bfloat16
    )
    sv1 = tl.load(
        sv_base + HALF_D + offs_h[None, :], mask=mask_n[:, None], other=0.0
    ).to(tl.bfloat16)
    inv_l = 1.0 / l_i[:, None]
    acc0 = (acc0 * alpha[:, None] + tl.dot(p_bf, sv0, out_dtype=tl.float32)) * inv_l
    acc1 = (acc1 * alpha[:, None] + tl.dot(p_bf, sv1, out_dtype=tl.float32)) * inv_l

    out_base = out_ptr + b * out_stride_b + offs_m[:, None] * out_stride_s + hq * D
    tl.store(
        out_base + offs_h[None, :],
        acc0.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    tl.store(
        out_base + HALF_D + offs_h[None, :],
        acc1.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


def lingbot_vla_action_rope_split_gqa_attn(
    qkv: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, s_q, _ = qkv.shape
    s_p = int(prefix_k.shape[1])
    if out is None:
        out = torch.empty(
            (bsz, s_q, num_heads * head_dim), device=qkv.device, dtype=qkv.dtype
        )
    block_m = 16
    block_sq = _next_pow2(max(s_q, 16))
    with device_guard(qkv):
        grid = (triton.cdiv(s_q, block_m), num_heads, bsz)
        _lingbot_vla_action_rope_split_gqa_kernel[grid](
            qkv,
            prefix_k,
            prefix_v,
            valid.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            out,
            qkv.stride(0),
            qkv.stride(1),
            prefix_k.stride(0),
            prefix_k.stride(1),
            prefix_k.stride(2),
            prefix_v.stride(0),
            prefix_v.stride(1),
            prefix_v.stride(2),
            out.stride(0),
            out.stride(1),
            s_p,
            s_q,
            head_dim**-0.5,
            HQ=num_heads,
            HKV=num_kv_heads,
            GROUPS=num_heads // num_kv_heads,
            HALF_D=head_dim // 2,
            BLOCK_M=block_m,
            BLOCK_N=64,
            BLOCK_SQ=block_sq,
            num_warps=4,
            num_stages=3,
        )
    return out


# =============================================================================
# 6. ActionModel: Fused Tensor-Core Router + Sigmoid + Bias + TopK4
# =============================================================================
@triton.jit
def _lingbot_vla_router_topk4_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    choice_ptr,
    weights_ptr,
    T,
    scale,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = rows < T
    e_offs = tl.arange(0, E)

    acc = tl.zeros((BLOCK_T, E), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        xv = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * K + k_offs[None, :],
            mask=mask_t[:, None] & k_mask[None, :],
            other=0.0,
        )
        wv = tl.load(
            w_ptr + e_offs[:, None].to(tl.int64) * K + k_offs[None, :],
            mask=k_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(xv, tl.trans(wv), out_dtype=tl.float32)

    scores = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + e_offs).to(tl.float32)
    cur = scores + bias[None, :]
    neg_inf = -1e30

    v0 = tl.max(cur, axis=1)
    i0 = tl.min(tl.where(cur == v0[:, None], e_offs[None, :], E), axis=1)
    w0 = tl.sum(tl.where(e_offs[None, :] == i0[:, None], scores, 0.0), axis=1)
    cur = tl.where(e_offs[None, :] == i0[:, None], neg_inf, cur)

    v1 = tl.max(cur, axis=1)
    i1 = tl.min(tl.where(cur == v1[:, None], e_offs[None, :], E), axis=1)
    w1 = tl.sum(tl.where(e_offs[None, :] == i1[:, None], scores, 0.0), axis=1)
    cur = tl.where(e_offs[None, :] == i1[:, None], neg_inf, cur)

    v2 = tl.max(cur, axis=1)
    i2 = tl.min(tl.where(cur == v2[:, None], e_offs[None, :], E), axis=1)
    w2 = tl.sum(tl.where(e_offs[None, :] == i2[:, None], scores, 0.0), axis=1)
    cur = tl.where(e_offs[None, :] == i2[:, None], neg_inf, cur)

    v3 = tl.max(cur, axis=1)
    i3 = tl.min(tl.where(cur == v3[:, None], e_offs[None, :], E), axis=1)
    w3 = tl.sum(tl.where(e_offs[None, :] == i3[:, None], scores, 0.0), axis=1)

    total = (w0 + w1) + (w2 + w3)
    inv = scale / (total + 1e-20)
    out_ty = weights_ptr.dtype.element_ty

    base = rows.to(tl.int64) * 4
    tl.store(choice_ptr + base + 0, i0.to(tl.int32), mask=mask_t)
    tl.store(choice_ptr + base + 1, i1.to(tl.int32), mask=mask_t)
    tl.store(choice_ptr + base + 2, i2.to(tl.int32), mask=mask_t)
    tl.store(choice_ptr + base + 3, i3.to(tl.int32), mask=mask_t)
    tl.store(weights_ptr + base + 0, (w0 * inv).to(out_ty), mask=mask_t)
    tl.store(weights_ptr + base + 1, (w1 * inv).to(out_ty), mask=mask_t)
    tl.store(weights_ptr + base + 2, (w2 * inv).to(out_ty), mask=mask_t)
    tl.store(weights_ptr + base + 3, (w3 * inv).to(out_ty), mask=mask_t)


def lingbot_vla_router_topk4(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tokens, width = x.shape
    num_experts = int(gate_weight.shape[0])
    choice = torch.empty((n_tokens, 4), device=x.device, dtype=torch.int32)
    weights = torch.empty((n_tokens, 4), device=x.device, dtype=x.dtype)
    block_t = 16
    with device_guard(x):
        grid = (triton.cdiv(n_tokens, block_t),)
        _lingbot_vla_router_topk4_kernel[grid](
            x,
            gate_weight,
            correction_bias,
            choice,
            weights,
            n_tokens,
            float(scale),
            K=width,
            E=num_experts,
            BLOCK_T=block_t,
            BLOCK_K=128,
            num_warps=4,
        )
    return choice, weights


# =============================================================================
# 7. ActionModel: Fused Grouped MoE + Sum+Shared+Res (+ Optional Next AdaptiveNorm)
# =============================================================================
@triton.jit
def _lingbot_vla_moe_gate_up_silu_mul_kernel(
    a_ptr,
    w_gate_ptr,
    w_up_ptr,
    w_route_ptr,
    out_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    num_valid,
    N: tl.constexpr,
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tok_ids = tl.load(sorted_ids_ptr + offs_m)
    tok_mask = tok_ids < num_valid
    orig_tok = tok_ids // top_k
    expert_id = tl.load(expert_ids_ptr + pid_m)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    wg_base = w_gate_ptr + expert_id.to(tl.int64) * (N * K) + offs_n[:, None] * K
    wu_base = w_up_ptr + expert_id.to(tl.int64) * (N * K) + offs_n[:, None] * K
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            a_ptr + orig_tok[:, None].to(tl.int64) * K + offs_k[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
        wg = tl.load(wg_base + offs_k[None, :], mask=mask_n[:, None], other=0.0)
        wu = tl.load(wu_base + offs_k[None, :], mask=mask_n[:, None], other=0.0)
        acc_g += tl.dot(a, tl.trans(wg), out_dtype=tl.float32)
        acc_u += tl.dot(a, tl.trans(wu), out_dtype=tl.float32)

    rw = tl.load(w_route_ptr + tok_ids, mask=tok_mask, other=0.0).to(tl.float32)
    act = (acc_g * tl.sigmoid(acc_g) * acc_u * rw[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + tok_ids[:, None].to(tl.int64) * N + offs_n[None, :],
        act,
        mask=tok_mask[:, None] & mask_n[None, :],
    )


@triton.jit
def _lingbot_vla_moe_down_kernel(
    act_ptr,
    w_down_ptr,
    partial_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    num_valid,
    K_out: tl.constexpr,
    N_in: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tok_ids = tl.load(sorted_ids_ptr + offs_m)
    tok_mask = tok_ids < num_valid
    expert_id = tl.load(expert_ids_ptr + pid_m)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < K_out

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    wd_base = (
        w_down_ptr + expert_id.to(tl.int64) * (K_out * N_in) + offs_n[:, None] * N_in
    )
    for k0 in range(0, N_in, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            act_ptr + tok_ids[:, None].to(tl.int64) * N_in + offs_k[None, :],
            mask=tok_mask[:, None],
            other=0.0,
        )
        wd = tl.load(wd_base + offs_k[None, :], mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(wd), out_dtype=tl.float32)
    tl.store(
        partial_ptr + tok_ids[:, None].to(tl.int64) * K_out + offs_n[None, :],
        acc,
        mask=tok_mask[:, None] & mask_n[None, :],
    )


@triton.jit
def _lingbot_vla_sum_topk4_add_shared_res_norm_kernel(
    partial_ptr,
    shared_ptr,
    res_ptr,
    out_ptr,
    next_w_ptr,
    next_g_ptr,
    next_b_ptr,
    next_norm_ptr,
    T,
    eps,
    HAS_SHARED: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_NEXT_NORM: tl.constexpr,
    RELEASE: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    row64 = row.to(tl.int64)
    b = row64 * 4 * K
    p0 = tl.load(partial_ptr + b + 0 * K + cols, mask=mask, other=0.0)
    p1 = tl.load(partial_ptr + b + 1 * K + cols, mask=mask, other=0.0)
    p2 = tl.load(partial_ptr + b + 2 * K + cols, mask=mask, other=0.0)
    p3 = tl.load(partial_ptr + b + 3 * K + cols, mask=mask, other=0.0)
    out_ty = out_ptr.dtype.element_ty
    val = (((p0 + p1) + p2) + p3).to(out_ty).to(tl.float32)
    if HAS_SHARED:
        sh = tl.load(shared_ptr + row64 * K + cols, mask=mask, other=0.0).to(tl.float32)
        val = (val + sh).to(out_ty).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_ptr + row64 * K + cols, mask=mask, other=0.0).to(tl.float32)
        val = (r + val).to(out_ty).to(tl.float32)
    val_q = val.to(out_ty)
    tl.store(out_ptr + row64 * K + cols, val_q, mask=mask)

    if HAS_NEXT_NORM:
        sf = val_q.to(tl.float32)
        rstd = _action_rstd(sf, eps, K, RELEASE)
        w = tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(next_g_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(next_b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (1.0 + g) * (w * (sf * rstd)) + beta
        tl.store(next_norm_ptr + row64 * K + cols, y.to(out_ty), mask=mask)


def lingbot_vla_routed_experts_sm100(
    hidden: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    next_norm_weight: torch.Tensor | None = None,
    next_gamma: torch.Tensor | None = None,
    next_beta: torch.Tensor | None = None,
    eps: float = 1e-6,
    release_norm: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    tokens, width = hidden.shape
    _, top_k = selected.shape
    experts, expert_width, _ = gate.shape
    ids = selected.to(dtype=torch.int32).contiguous()
    weights = weights.contiguous()
    num_valid = ids.numel()
    has_next = (
        next_norm_weight is not None
        and next_gamma is not None
        and next_beta is not None
    )

    with device_guard(hidden):
        sorted_ids, expert_ids, padded_count = moe_align_block_size(ids, 16, experts)
        max_blocks = sorted_ids.shape[0] // 16
        act = hidden.new_empty((num_valid, expert_width), dtype=hidden.dtype)
        _lingbot_vla_moe_gate_up_silu_mul_kernel[
            (max_blocks, triton.cdiv(expert_width, 64))
        ](
            hidden,
            gate,
            up,
            weights.view(-1),
            act,
            sorted_ids,
            expert_ids,
            padded_count,
            num_valid,
            N=expert_width,
            K=width,
            top_k=top_k,
            BLOCK_M=16,
            BLOCK_N=64,
            BLOCK_K=64,
            num_warps=4,
            num_stages=4 if release_norm else 3,
        )
        partial = hidden.new_empty((tokens, top_k, width), dtype=torch.float32)
        _lingbot_vla_moe_down_kernel[(max_blocks, triton.cdiv(width, 64))](
            act,
            down,
            partial.view(-1, width),
            sorted_ids,
            expert_ids,
            padded_count,
            num_valid,
            K_out=width,
            N_in=expert_width,
            BLOCK_M=16,
            BLOCK_N=64,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
        out = hidden.new_empty((tokens, width), dtype=hidden.dtype)
        next_norm_out = (
            hidden.new_empty((tokens, width), dtype=hidden.dtype) if has_next else out
        )
        block_k = _next_pow2(width)
        _lingbot_vla_sum_topk4_add_shared_res_norm_kernel[(tokens,)](
            partial.view(-1),
            shared_out if shared_out is not None else hidden,
            residual if residual is not None else hidden,
            out,
            next_norm_weight if has_next else hidden,
            next_gamma if has_next else hidden,
            next_beta if has_next else hidden,
            next_norm_out,
            tokens,
            float(eps),
            HAS_SHARED=shared_out is not None,
            HAS_RES=residual is not None,
            HAS_NEXT_NORM=has_next,
            RELEASE=release_norm,
            enable_fp_fusion=not release_norm,
            K=width,
            BLOCK_K=block_k,
            num_warps=1 if release_norm and has_next else 4,
        )
        if has_next:
            return out, next_norm_out
        return out
