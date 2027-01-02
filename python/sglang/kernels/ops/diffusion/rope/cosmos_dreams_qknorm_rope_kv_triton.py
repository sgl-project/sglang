# SPDX-License-Identifier: Apache-2.0
"""Fused QK-RMSNorm + NeoX RoPE + dynamic-offset KV scatter for Cosmos-Dreams.

Reads packed ``qkv`` ``[1, S, (HQ + 2 * HKV) * D]`` and a 1-element GPU
``int32`` ``write_offset`` scalar, applies exact FP32 QK-RMSNorm and NeoX RoPE,
writes contiguous ``q_out`` ``[1, S, HQ, D]``, and scatters post-norm/post-RoPE
``K`` and null-masked ``V`` directly into a persistent ``[2, 1, CAP, HKV, D]``
KV buffer at ``write_offset + s``.

Because ``write_offset`` and ``null_v_mask`` live on GPU, the entire 36-layer
transformer forward (including KV writes and FA4 ``seqused_k`` attention) can
be captured into a single monolithic zero-break ``torch.cuda.CUDAGraph``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _cosmos_dreams_qknorm_rope_scatter_kv_kernel(
    qkv_ptr,
    wq_ptr,
    wk_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_dst_ptr,
    v_dst_ptr,
    write_offset_ptr,
    null_v_mask_ptr,
    stride_qkv_s,
    stride_qkv_h,
    stride_cs_s,
    stride_qo_s,
    stride_qo_h,
    stride_kv_s,
    stride_kv_h,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HKV_PAD: tl.constexpr,
    Q_GROUP: tl.constexpr,
    NUM_Q_GROUPS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    s = tl.program_id(0)
    g = tl.program_id(1)

    offs_half = tl.arange(0, HALF_D)
    pos = tl.load(pos_ptr + s).to(tl.int64)
    cs_base = pos * stride_cs_s
    cos_v = tl.load(cos_sin_ptr + cs_base + offs_half).to(tl.float32)
    sin_v = tl.load(cos_sin_ptr + cs_base + HALF_D + offs_half).to(tl.float32)

    if g < NUM_Q_GROUPS:
        # Process Q_GROUP query heads
        h_local = tl.arange(0, Q_GROUP)
        h_idx = g * Q_GROUP + h_local
        h_mask = h_idx < HQ

        wq_lo = tl.load(wq_ptr + offs_half).to(tl.float32)
        wq_hi = tl.load(wq_ptr + HALF_D + offs_half).to(tl.float32)

        q_base = s * stride_qkv_s + h_idx[:, None] * stride_qkv_h
        q_lo = tl.load(
            qkv_ptr + q_base + offs_half[None, :], mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        q_hi = tl.load(
            qkv_ptr + q_base + HALF_D + offs_half[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        q_var = tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / (2 * HALF_D)
        q_inv = tl.rsqrt(q_var + eps)[:, None]
        qn_lo = q_lo * q_inv * wq_lo[None, :]
        qn_hi = q_hi * q_inv * wq_hi[None, :]

        qr_lo = qn_lo * cos_v[None, :] - qn_hi * sin_v[None, :]
        qr_hi = qn_hi * cos_v[None, :] + qn_lo * sin_v[None, :]

        qo_base = s * stride_qo_s + h_idx[:, None] * stride_qo_h
        tl.store(
            q_out_ptr + qo_base + offs_half[None, :],
            qr_lo.to(q_out_ptr.dtype.element_ty),
            mask=h_mask[:, None],
        )
        tl.store(
            q_out_ptr + qo_base + HALF_D + offs_half[None, :],
            qr_hi.to(q_out_ptr.dtype.element_ty),
            mask=h_mask[:, None],
        )
    else:
        # Process all HKV key & value heads and scatter into kv_buf at write_offset + s
        write_off = tl.load(write_offset_ptr).to(tl.int64)
        dst_s = write_off + s
        is_null = tl.load(null_v_mask_ptr + s) != 0

        h_kv = tl.arange(0, HKV_PAD)
        kv_mask = h_kv < HKV

        wk_lo = tl.load(wk_ptr + offs_half).to(tl.float32)
        wk_hi = tl.load(wk_ptr + HALF_D + offs_half).to(tl.float32)

        k_base = s * stride_qkv_s + (HQ + h_kv[:, None]) * stride_qkv_h
        k_lo = tl.load(
            qkv_ptr + k_base + offs_half[None, :], mask=kv_mask[:, None], other=0.0
        ).to(tl.float32)
        k_hi = tl.load(
            qkv_ptr + k_base + HALF_D + offs_half[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        k_var = tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / (2 * HALF_D)
        k_inv = tl.rsqrt(k_var + eps)[:, None]
        kn_lo = k_lo * k_inv * wk_lo[None, :]
        kn_hi = k_hi * k_inv * wk_hi[None, :]

        kr_lo = kn_lo * cos_v[None, :] - kn_hi * sin_v[None, :]
        kr_hi = kn_hi * cos_v[None, :] + kn_lo * sin_v[None, :]

        kv_out_base = dst_s * stride_kv_s + h_kv[:, None] * stride_kv_h
        tl.store(
            k_dst_ptr + kv_out_base + offs_half[None, :],
            kr_lo.to(k_dst_ptr.dtype.element_ty),
            mask=kv_mask[:, None],
        )
        tl.store(
            k_dst_ptr + kv_out_base + HALF_D + offs_half[None, :],
            kr_hi.to(k_dst_ptr.dtype.element_ty),
            mask=kv_mask[:, None],
        )

        # V scatter (zeroed when null_v_mask[s] != 0)
        v_base = s * stride_qkv_s + (HQ + HKV + h_kv[:, None]) * stride_qkv_h
        v_lo = tl.load(
            qkv_ptr + v_base + offs_half[None, :], mask=kv_mask[:, None], other=0.0
        )
        v_hi = tl.load(
            qkv_ptr + v_base + HALF_D + offs_half[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        zero_v = tl.zeros((HKV_PAD, HALF_D), dtype=v_lo.dtype)
        v_lo = tl.where(is_null, zero_v, v_lo)
        v_hi = tl.where(is_null, zero_v, v_hi)
        tl.store(
            v_dst_ptr + kv_out_base + offs_half[None, :],
            v_lo,
            mask=kv_mask[:, None],
        )
        tl.store(
            v_dst_ptr + kv_out_base + HALF_D + offs_half[None, :],
            v_hi,
            mask=kv_mask[:, None],
        )


def can_use_cosmos_dreams_qknorm_rope_scatter_kv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    kv_buf: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    if not (
        qkv.is_cuda
        and q_weight.is_cuda
        and k_weight.is_cuda
        and cos_sin_cache.is_cuda
        and positions.is_cuda
        and kv_buf.is_cuda
        and qkv.device
        == q_weight.device
        == k_weight.device
        == cos_sin_cache.device
        == positions.device
        == kv_buf.device
        and qkv.ndim == 3
        and qkv.shape[0] == 1
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and kv_buf.dtype == qkv.dtype
        and q_weight.dtype in (qkv.dtype, torch.float32)
        and k_weight.dtype in (qkv.dtype, torch.float32)
        and cos_sin_cache.dtype in (qkv.dtype, torch.float32)
        and qkv.is_contiguous()
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos_sin_cache.is_contiguous()
        and positions.is_contiguous()
        and kv_buf.is_contiguous()
    ):
        return False
    seq_len = qkv.shape[1]
    if (
        seq_len <= 0
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or num_kv_heads > 32
        or head_dim < 16
        or head_dim > 256
        or (head_dim & (head_dim - 1)) != 0
        or qkv.shape[2] != (num_q_heads + 2 * num_kv_heads) * head_dim
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or positions.shape != (seq_len,)
        or kv_buf.ndim != 5
        or kv_buf.shape[0] != 2
        or kv_buf.shape[1] != 1
        or kv_buf.shape[3] != num_kv_heads
        or kv_buf.shape[4] != head_dim
    ):
        return False
    return True


def cosmos_dreams_qknorm_rope_scatter_kv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    kv_buf: torch.Tensor,
    write_offset: torch.Tensor,
    null_v_mask: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    seq_len = qkv.shape[1]
    if q_out is None:
        q_out = torch.empty(
            (1, seq_len, num_q_heads, head_dim),
            device=qkv.device,
            dtype=qkv.dtype,
        )
    qkv_3d = qkv.view(seq_len, num_q_heads + 2 * num_kv_heads, head_dim)
    qo_3d = q_out.view(seq_len, num_q_heads, head_dim)
    k_dst = kv_buf[0, 0]
    v_dst = kv_buf[1, 0]

    q_group = 8
    num_q_groups = (num_q_heads + q_group - 1) // q_group
    hkv_pad = triton.next_power_of_2(num_kv_heads)
    grid = (seq_len, num_q_groups + 1)
    _cosmos_dreams_qknorm_rope_scatter_kv_kernel[grid](
        qkv_3d,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        qo_3d,
        k_dst,
        v_dst,
        write_offset,
        null_v_mask,
        qkv_3d.stride(0),
        qkv_3d.stride(1),
        cos_sin_cache.stride(0),
        qo_3d.stride(0),
        qo_3d.stride(1),
        k_dst.stride(0),
        k_dst.stride(1),
        float(eps),
        HQ=num_q_heads,
        HKV=num_kv_heads,
        HKV_PAD=hkv_pad,
        Q_GROUP=q_group,
        NUM_Q_GROUPS=num_q_groups,
        HALF_D=head_dim // 2,
        num_warps=4,
    )
    return q_out


@triton.jit
def _cosmos_dreams_silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    stride_in,
    stride_out,
    N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    row_in = row.to(tl.int64) * stride_in
    g = tl.load(x_ptr + row_in + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row_in + N + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    row_out = row.to(tl.int64) * stride_out
    tl.store(
        out_ptr + row_out + offs,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def cosmos_dreams_silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """2D-tiled Triton SiLU(gate) * up for small-token / wide-MLP Blackwell DiTs."""
    last_dim = x.shape[-1]
    half = last_dim // 2
    rows = x.numel() // last_dim
    x_2d = x.reshape(rows, last_dim)
    if out is None:
        out = torch.empty((*x.shape[:-1], half), device=x.device, dtype=x.dtype)
    out_2d = out.reshape(rows, half)
    block = 512
    grid = (rows, triton.cdiv(half, block))
    _cosmos_dreams_silu_and_mul_kernel[grid](
        x_2d,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        half,
        BLOCK=block,
        num_warps=4,
    )
    return out
