# SPDX-License-Identifier: Apache-2.0
"""Fused QKV unpack + Q/K RMSNorm + split-half RoPE (+ optional identity) for Vidu S3.

Replaces the eager permute/unbind/FP32-cast/RMSNorm/RoPE/transpose/cat chains in
``RefinerAttention`` and ``DenseAttention`` with a single Triton launch that reads
packed ``[T, H, 3, D]`` QKV once and writes contiguous ``[T, H, D]`` (or
caller-provided slices of a pre-allocated KV buffer) ready for FlashAttention.

Numerical contract (``lossless`` tier):
- FP32 RMSNorm statistics with ``libdevice.rsqrt(mean_sq + 1e-6)`` and FP32 weight.
- Refiner mode (``round_norm_before_rope=False``): keeps Q/K in FP32 from RMSNorm
  through RoPE, rounding once to BF16 on store (matches Refiner reference).
- Dense mode (``round_norm_before_rope=True``): rounds Q/K RMSNorm output to BF16
  before FP32 RoPE (matches Dense reference), optionally emits unrotated K for
  history caching and applies BF16 ``+ identity`` after RoPE.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra.cuda import libdevice
except ImportError:
    libdevice = None


@triton.jit(
    do_not_specialize=[
        "TOKENS",
        "QKV_S0",
        "QKV_S1",
        "QKV_S2",
        "COS_S0",
        "SIN_S0",
        "OQ_S0",
        "OQ_S1",
        "OK_S0",
        "OK_S1",
        "OV_S0",
        "OV_S1",
        "ORAW_S0",
        "ORAW_S1",
    ]
)
def _vidu_qkv_qk_rmsnorm_rope_kernel(
    QKV_ptr,
    QW_ptr,
    KW_ptr,
    COS_ptr,
    SIN_ptr,
    ID_ptr,
    OQ_ptr,
    OK_ptr,
    OV_ptr,
    ORAW_ptr,
    TOKENS,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    QKV_S0,
    QKV_S1,
    QKV_S2,
    COS_S0,
    SIN_S0,
    OQ_S0,
    OQ_S1,
    OK_S0,
    OK_S1,
    OV_S0,
    OV_S1,
    ORAW_S0,
    ORAW_S1,
    WIDTHS: tl.constexpr,
    BROADCAST_ROPE: tl.constexpr,
    ROUND_NORM_BEFORE_ROPE: tl.constexpr,
    HAS_IDENTITY: tl.constexpr,
    WRITE_RAW_K: tl.constexpr,
    EPS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1).to(tl.int64) * BLOCK_H
    heads = head_block + tl.arange(0, BLOCK_H)
    h_mask = heads < HEADS
    d = tl.arange(0, DIM)

    # Compute split-half partner & cos/sin table indices statically from WIDTHS.
    if len(WIDTHS) == 3:
        first_axis = d < WIDTHS[0]
        second_axis = d < WIDTHS[0] + WIDTHS[1]
        axis_start = tl.where(
            first_axis, 0, tl.where(second_axis, WIDTHS[0], WIDTHS[0] + WIDTHS[1])
        )
        width = tl.where(
            first_axis, WIDTHS[0], tl.where(second_axis, WIDTHS[1], WIDTHS[2])
        )
        rotary_width: tl.constexpr = WIDTHS[0] + WIDTHS[1] + WIDTHS[2]
    else:
        axis_start = 0
        width = WIDTHS[0]
        rotary_width: tl.constexpr = WIDTHS[0]

    local = d - axis_start
    first_half = local < width // 2
    rotating = d < rotary_width
    partner = tl.where(first_half, d + width // 2, d - width // 2)
    partner = tl.where(rotating, partner, d)
    table_col = axis_start // 2 + local % (width // 2)

    rope_row = 0 if BROADCAST_ROPE else token
    cos = tl.load(COS_ptr + rope_row * COS_S0 + table_col, mask=rotating, other=1.0).to(
        tl.float32
    )
    sin = tl.load(SIN_ptr + rope_row * SIN_S0 + table_col, mask=rotating, other=0.0).to(
        tl.float32
    )

    qw = tl.load(QW_ptr + d).to(tl.float32)
    qw_p = tl.load(QW_ptr + partner).to(tl.float32)
    kw = tl.load(KW_ptr + d).to(tl.float32)
    kw_p = tl.load(KW_ptr + partner).to(tl.float32)

    if HAS_IDENTITY:
        id_vec = tl.load(ID_ptr + d).to(tl.bfloat16).to(tl.float32)

    base = token * QKV_S0 + heads[:, None] * QKV_S1
    hm2 = h_mask[:, None]

    # --- Q: RMSNorm + RoPE ---
    q_base = base
    q_raw = tl.load(QKV_ptr + q_base + d[None, :], mask=hm2, other=0.0).to(tl.float32)
    q_raw_p = tl.load(QKV_ptr + q_base + partner[None, :], mask=hm2, other=0.0).to(
        tl.float32
    )
    q_inv = libdevice.rsqrt(tl.sum(q_raw * q_raw, axis=1) * (1.0 / DIM) + EPS)[:, None]
    q_norm = (q_raw * q_inv) * qw[None, :]
    q_norm_p = (q_raw_p * q_inv) * qw_p[None, :]
    if ROUND_NORM_BEFORE_ROPE:
        q_norm = q_norm.to(tl.bfloat16).to(tl.float32)
        q_norm_p = q_norm_p.to(tl.bfloat16).to(tl.float32)
    q_signed_p = tl.where(first_half[None, :], -q_norm_p, q_norm_p)
    q_rot = tl.where(
        rotating[None, :],
        q_norm * cos[None, :] + q_signed_p * sin[None, :],
        q_norm,
    )
    q_out = q_rot.to(tl.bfloat16)
    if HAS_IDENTITY:
        q_out = (q_out.to(tl.float32) + id_vec[None, :]).to(tl.bfloat16)
    tl.store(
        OQ_ptr + token * OQ_S0 + heads[:, None] * OQ_S1 + d[None, :],
        q_out,
        mask=hm2,
    )

    # --- K: RMSNorm (+ optional raw K store) + RoPE ---
    k_base = base + QKV_S2
    k_raw = tl.load(QKV_ptr + k_base + d[None, :], mask=hm2, other=0.0).to(tl.float32)
    k_raw_p = tl.load(QKV_ptr + k_base + partner[None, :], mask=hm2, other=0.0).to(
        tl.float32
    )
    k_inv = libdevice.rsqrt(tl.sum(k_raw * k_raw, axis=1) * (1.0 / DIM) + EPS)[:, None]
    k_norm = (k_raw * k_inv) * kw[None, :]
    k_norm_p = (k_raw_p * k_inv) * kw_p[None, :]
    if ROUND_NORM_BEFORE_ROPE:
        k_norm_bf16 = k_norm.to(tl.bfloat16)
        if WRITE_RAW_K:
            tl.store(
                ORAW_ptr + token * ORAW_S0 + heads[:, None] * ORAW_S1 + d[None, :],
                k_norm_bf16,
                mask=hm2,
            )
        k_norm = k_norm_bf16.to(tl.float32)
        k_norm_p = k_norm_p.to(tl.bfloat16).to(tl.float32)
    k_signed_p = tl.where(first_half[None, :], -k_norm_p, k_norm_p)
    k_rot = tl.where(
        rotating[None, :],
        k_norm * cos[None, :] + k_signed_p * sin[None, :],
        k_norm,
    )
    k_out = k_rot.to(tl.bfloat16)
    if HAS_IDENTITY:
        k_out = (k_out.to(tl.float32) + id_vec[None, :]).to(tl.bfloat16)
    tl.store(
        OK_ptr + token * OK_S0 + heads[:, None] * OK_S1 + d[None, :],
        k_out,
        mask=hm2,
    )

    # --- V: direct coalesced copy ---
    v_base = base + 2 * QKV_S2
    v_val = tl.load(QKV_ptr + v_base + d[None, :], mask=hm2, other=0.0).to(tl.bfloat16)
    tl.store(
        OV_ptr + token * OV_S0 + heads[:, None] * OV_S1 + d[None, :],
        v_val,
        mask=hm2,
    )


def vidu_qkv_qk_rmsnorm_rope(
    qkv: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    widths: tuple[int, ...],
    *,
    round_norm_before_rope: bool,
    identity: Tensor | None = None,
    out_q: Tensor | None = None,
    out_k: Tensor | None = None,
    out_v: Tensor | None = None,
    return_raw_k: bool = False,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused QKV unpack + Q/K RMSNorm + RoPE (+ optional raw K & identity).

    ``qkv`` must have shape ``[T, H, 3, D]`` with stride-1 last dim (BF16 CUDA)
    where ``D`` is a power of two (64 or 128). Outputs ``out_q``, ``out_k``,
    ``out_v`` have shape ``[T, H, D]`` with stride-1 last dim; callers may pass
    pre-allocated destination slices (e.g. for zero-cat video+audio or KV prefix
    packing).
    """
    if qkv.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.rope.vidu_s3_qkv_rope_npu_triton import (
                vidu_qkv_qk_rmsnorm_rope_npu,
            )

            return vidu_qkv_qk_rmsnorm_rope_npu(
                qkv,
                q_weight,
                k_weight,
                cos,
                sin,
                widths,
                round_norm_before_rope=round_norm_before_rope,
                identity=identity,
                out_q=out_q,
                out_k=out_k,
                out_v=out_v,
                return_raw_k=return_raw_k,
                eps=eps,
            )
        raise ValueError("vidu_qkv_qk_rmsnorm_rope does not support NPU compile")
    if not qkv.is_cuda or qkv.dtype != torch.bfloat16:
        raise ValueError("vidu_qkv_qk_rmsnorm_rope requires CUDA BF16 qkv")
    if qkv.ndim != 4 or qkv.shape[2] != 3 or qkv.stride(-1) != 1:
        raise ValueError(
            f"Expected [T, H, 3, D] with contiguous last dim, got shape={tuple(qkv.shape)} stride={qkv.stride()}"
        )
    tokens, heads, _, dim = qkv.shape
    if dim not in (64, 128, 256):
        raise ValueError(f"Unsupported head_dim={dim}; expected 64, 128, or 256")
    if len(widths) not in (1, 3) or sum(widths) > dim or sum(widths) % 2:
        raise ValueError(f"Unsupported RoPE widths={widths} for head_dim={dim}")
    if cos.shape != sin.shape or cos.ndim != 2 or cos.shape[0] not in (1, tokens):
        raise ValueError("RoPE cos/sin shape mismatch")
    if cos.stride(-1) != 1 or sin.stride(-1) != 1:
        cos, sin = cos.contiguous(), sin.contiguous()

    shape_thd = (tokens, heads, dim)
    if out_q is None:
        out_q = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    if out_k is None:
        out_k = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    if out_v is None:
        out_v = torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
    if return_raw_k and not round_norm_before_rope:
        raise ValueError(
            "return_raw_k is only defined when round_norm_before_rope=True"
        )
    out_raw_k = (
        torch.empty(shape_thd, device=qkv.device, dtype=torch.bfloat16)
        if return_raw_k
        else out_k
    )
    for t_out in (out_q, out_k, out_v, out_raw_k):
        if t_out.shape != shape_thd or t_out.stride(-1) != 1:
            raise ValueError(
                f"Output tensor must have shape {shape_thd} and stride(-1)==1"
            )

    if tokens > 0 and heads > 0:
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        id_c = qw_c if identity is None else identity.contiguous()
        block_h = 4 if (heads >= 4 and tokens >= 128) else (2 if heads >= 2 else 1)
        num_warps = 4 if block_h * dim <= 512 else 8
        with torch.cuda.device(qkv.device):
            _vidu_qkv_qk_rmsnorm_rope_kernel[(tokens, triton.cdiv(heads, block_h))](
                qkv,
                qw_c,
                kw_c,
                cos,
                sin,
                id_c,
                out_q,
                out_k,
                out_v,
                out_raw_k,
                tokens,
                heads,
                dim,
                block_h,
                qkv.stride(0),
                qkv.stride(1),
                qkv.stride(2),
                cos.stride(0),
                sin.stride(0),
                out_q.stride(0),
                out_q.stride(1),
                out_k.stride(0),
                out_k.stride(1),
                out_v.stride(0),
                out_v.stride(1),
                out_raw_k.stride(0),
                out_raw_k.stride(1),
                widths,
                cos.shape[0] == 1,
                round_norm_before_rope,
                identity is not None,
                return_raw_k,
                eps,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )

    if return_raw_k:
        return out_q, out_k, out_v, out_raw_k
    return out_q, out_k, out_v
