"""Fused Triton QKV RoPE + broadcast + V zero-pad for MLA DSpark draft attention.

Replaces the 7-8 separate split / contiguous / pad / dummy_q / rotary_emb / expand /
cat launches per draft layer in ``MistralDSparkMLAAttention`` with a single launch.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _dspark_mla_qkv_rope_pad_kernel(
    q_in_ptr,  # [T, H, D_NOPE + D_ROPE] or unused when HAS_Q=False
    kv_in_ptr,  # [T, H, D_NOPE + D_V]
    k_pe_ptr,  # [T, D_ROPE]
    pos_ptr,  # [T]
    cos_sin_ptr,  # [max_pos, D_ROPE]
    q_out_ptr,  # [T, H, HEAD_DIM] or unused
    k_out_ptr,  # [T, H, HEAD_DIM]
    v_out_ptr,  # [T, H, HEAD_DIM]
    stride_qi_t,
    stride_qi_h,
    stride_kv_t,
    stride_kv_h,
    stride_kpe_t,
    stride_cs_p,
    stride_qo_t,
    stride_qo_h,
    stride_ko_t,
    stride_ko_h,
    stride_vo_t,
    stride_vo_h,
    HAS_Q: tl.constexpr,
    IS_NEOX: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_V_PAD: tl.constexpr,
    PAD_TAIL: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)

    offs_half = tl.arange(0, HALF_ROPE)
    cos = tl.load(cos_sin_ptr + pos * stride_cs_p + offs_half).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * stride_cs_p + HALF_ROPE + offs_half).to(
        tl.float32
    )

    # Rotate shared k_pe
    kpe_row = k_pe_ptr + t * stride_kpe_t
    if IS_NEOX:
        k0 = tl.load(kpe_row + offs_half).to(tl.float32)
        k1 = tl.load(kpe_row + HALF_ROPE + offs_half).to(tl.float32)
    else:
        k0 = tl.load(kpe_row + 2 * offs_half).to(tl.float32)
        k1 = tl.load(kpe_row + 2 * offs_half + 1).to(tl.float32)
    kr0 = k0 * cos - k1 * sin
    kr1 = k0 * sin + k1 * cos

    # Copy k_nope -> k_out[:, :D_NOPE] and rotated k_pe -> k_out[:, D_NOPE:]
    kv_row = kv_in_ptr + t * stride_kv_t + h * stride_kv_h
    ko_row = k_out_ptr + t * stride_ko_t + h * stride_ko_h
    offs_nope = tl.arange(0, D_NOPE_PAD)
    nope_mask = offs_nope < D_NOPE
    k_nope = tl.load(kv_row + offs_nope, mask=nope_mask, other=0.0)
    tl.store(ko_row + offs_nope, k_nope, mask=nope_mask)
    if IS_NEOX:
        tl.store(ko_row + D_NOPE + offs_half, kr0.to(k_nope.dtype))
        tl.store(ko_row + D_NOPE + HALF_ROPE + offs_half, kr1.to(k_nope.dtype))
    else:
        tl.store(ko_row + D_NOPE + 2 * offs_half, kr0.to(k_nope.dtype))
        tl.store(ko_row + D_NOPE + 2 * offs_half + 1, kr1.to(k_nope.dtype))

    # Copy v -> v_out[:, :D_V] and zero-pad v_out[:, D_V:HEAD_DIM]
    vo_row = v_out_ptr + t * stride_vo_t + h * stride_vo_h
    offs_v = tl.arange(0, D_V_PAD)
    v_mask = offs_v < D_V
    v_vals = tl.load(kv_row + D_NOPE + offs_v, mask=v_mask, other=0.0)
    tl.store(vo_row + offs_v, v_vals, mask=v_mask)
    if PAD_TAIL > 0:
        offs_pad = tl.arange(0, PAD_TAIL)
        pad_mask = (D_V + offs_pad) < HEAD_DIM
        tl.store(
            vo_row + D_V + offs_pad,
            tl.zeros([PAD_TAIL], dtype=v_vals.dtype),
            mask=pad_mask,
        )

    # Optionally copy q_nope and rotate q_pe -> q_out
    if HAS_Q:
        qi_row = q_in_ptr + t * stride_qi_t + h * stride_qi_h
        qo_row = q_out_ptr + t * stride_qo_t + h * stride_qo_h
        q_nope = tl.load(qi_row + offs_nope, mask=nope_mask, other=0.0)
        tl.store(qo_row + offs_nope, q_nope, mask=nope_mask)
        if IS_NEOX:
            q0 = tl.load(qi_row + D_NOPE + offs_half).to(tl.float32)
            q1 = tl.load(qi_row + D_NOPE + HALF_ROPE + offs_half).to(tl.float32)
            qr0 = q0 * cos - q1 * sin
            qr1 = q0 * sin + q1 * cos
            tl.store(qo_row + D_NOPE + offs_half, qr0.to(q_nope.dtype))
            tl.store(qo_row + D_NOPE + HALF_ROPE + offs_half, qr1.to(q_nope.dtype))
        else:
            q0 = tl.load(qi_row + D_NOPE + 2 * offs_half).to(tl.float32)
            q1 = tl.load(qi_row + D_NOPE + 2 * offs_half + 1).to(tl.float32)
            qr0 = q0 * cos - q1 * sin
            qr1 = q0 * sin + q1 * cos
            tl.store(qo_row + D_NOPE + 2 * offs_half, qr0.to(q_nope.dtype))
            tl.store(qo_row + D_NOPE + 2 * offs_half + 1, qr1.to(q_nope.dtype))


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def fused_dspark_mla_context_kv(
    kv: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    is_neox_style: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t, h, _ = kv.shape
    head_dim = qk_nope_head_dim + qk_rope_head_dim
    k_out = torch.empty((t, h, head_dim), dtype=kv.dtype, device=kv.device)
    v_out = torch.empty((t, h, head_dim), dtype=kv.dtype, device=kv.device)
    if t == 0:
        return k_out, v_out
    pad_tail = _next_pow2(head_dim - v_head_dim) if head_dim > v_head_dim else 0
    _dspark_mla_qkv_rope_pad_kernel[(t, h)](
        kv,
        kv,
        k_pe,
        positions,
        cos_sin_cache,
        k_out,
        k_out,
        v_out,
        0,
        0,
        kv.stride(0),
        kv.stride(1),
        k_pe.stride(0),
        cos_sin_cache.stride(0),
        0,
        0,
        k_out.stride(0),
        k_out.stride(1),
        v_out.stride(0),
        v_out.stride(1),
        HAS_Q=False,
        IS_NEOX=is_neox_style,
        D_NOPE=qk_nope_head_dim,
        D_ROPE=qk_rope_head_dim,
        D_V=v_head_dim,
        HEAD_DIM=head_dim,
        HALF_ROPE=qk_rope_head_dim // 2,
        D_NOPE_PAD=_next_pow2(qk_nope_head_dim),
        D_V_PAD=_next_pow2(v_head_dim),
        PAD_TAIL=pad_tail,
        num_warps=2,
    )
    return k_out, v_out


def fused_dspark_mla_qkv_rope_pad(
    q_raw: torch.Tensor,
    kv: torch.Tensor,
    k_pe: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    is_neox_style: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, h, head_dim = q_raw.shape
    q_out = torch.empty((t, h, head_dim), dtype=q_raw.dtype, device=q_raw.device)
    k_out = torch.empty((t, h, head_dim), dtype=kv.dtype, device=kv.device)
    v_out = torch.empty((t, h, head_dim), dtype=kv.dtype, device=kv.device)
    if t == 0:
        return q_out, k_out, v_out
    pad_tail = _next_pow2(head_dim - v_head_dim) if head_dim > v_head_dim else 0
    _dspark_mla_qkv_rope_pad_kernel[(t, h)](
        q_raw,
        kv,
        k_pe,
        positions,
        cos_sin_cache,
        q_out,
        k_out,
        v_out,
        q_raw.stride(0),
        q_raw.stride(1),
        kv.stride(0),
        kv.stride(1),
        k_pe.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        v_out.stride(0),
        v_out.stride(1),
        HAS_Q=True,
        IS_NEOX=is_neox_style,
        D_NOPE=qk_nope_head_dim,
        D_ROPE=qk_rope_head_dim,
        D_V=v_head_dim,
        HEAD_DIM=head_dim,
        HALF_ROPE=qk_rope_head_dim // 2,
        D_NOPE_PAD=_next_pow2(qk_nope_head_dim),
        D_V_PAD=_next_pow2(v_head_dim),
        PAD_TAIL=pad_tail,
        num_warps=2,
    )
    return q_out, k_out, v_out
