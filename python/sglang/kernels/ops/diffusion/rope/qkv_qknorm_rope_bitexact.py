# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused packed-QKV QK-RMSNorm + rotate-half RoPE for bf16 ``D=128``.

Replaces the 4-kernel chain

    ``q_norm(q_view) -> k_norm(k_view) -> rope_rotate_half(q) -> rope_rotate_half(k)``

with one Triton kernel that reads strided ``q`` and ``k`` directly from the
packed ``(B, S, (Hq + 2 * Hkv) * D)`` QKV projection and writes contiguous
``q_out`` and ``k_out``.

Each program processes ``H_BLK = 8`` heads across ``num_warps = 2`` (4 rows per
warp), matching the exact warp reduction tree and ``tl.math.rsqrt`` rounding of
``triton_one_pass_rms_norm`` as well as the per-product bf16 rounding of
``fused_rope_rotate_half_bitexact``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _fused_qkv_qknorm_rope_kernel(
    q_out_ptr,
    k_out_ptr,
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    TOKEN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    H_BLK: tl.constexpr,
    Q_BLKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    d_off = tl.arange(0, D)[None, :]
    cols = tl.arange(0, HALF)[None, :]

    c1 = tl.load(cos_ptr + row * D + cols).to(tl.float32)
    c2 = tl.load(cos_ptr + row * D + HALF + cols).to(tl.float32)
    s1 = tl.load(sin_ptr + row * D + cols).to(tl.float32)
    s2 = tl.load(sin_ptr + row * D + HALF + cols).to(tl.float32)

    if blk < Q_BLKS:
        h_off = blk * H_BLK + tl.arange(0, H_BLK)[:, None]
        h_mask = h_off < HQ
        base = row * TOKEN_STRIDE + h_off.to(tl.int64) * D
        x = tl.load(qkv_ptr + base + d_off, mask=h_mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=1, keep_dims=True) / D
        rstd = tl.math.rsqrt(mean_square + EPS)
        w = tl.load(qw_ptr + d_off)
        n = round_bf16_to_fp32(x * rstd * w)
        n_pair = tl.reshape(n, (H_BLK, 2, HALF)).permute(0, 2, 1)
        n1, n2 = tl.split(n_pair)
        o1 = round_bf16_to_fp32(n1 * c1) + round_bf16_to_fp32(-n2 * s1)
        o2 = round_bf16_to_fp32(n2 * c2) + round_bf16_to_fp32(n1 * s2)
        out_base = row * (HQ * D) + h_off.to(tl.int64) * D
        tl.store(q_out_ptr + out_base + cols, o1, mask=h_mask)
        tl.store(q_out_ptr + out_base + HALF + cols, o2, mask=h_mask)
    else:
        kh_off = (blk - Q_BLKS) * H_BLK + tl.arange(0, H_BLK)[:, None]
        h_mask = kh_off < HKV
        base = row * TOKEN_STRIDE + (HQ + kh_off.to(tl.int64)) * D
        x = tl.load(qkv_ptr + base + d_off, mask=h_mask, other=0.0).to(tl.float32)
        mean_square = tl.sum(x * x, axis=1, keep_dims=True) / D
        rstd = tl.math.rsqrt(mean_square + EPS)
        w = tl.load(kw_ptr + d_off)
        n = round_bf16_to_fp32(x * rstd * w)
        n_pair = tl.reshape(n, (H_BLK, 2, HALF)).permute(0, 2, 1)
        n1, n2 = tl.split(n_pair)
        o1 = round_bf16_to_fp32(n1 * c1) + round_bf16_to_fp32(-n2 * s1)
        o2 = round_bf16_to_fp32(n2 * c2) + round_bf16_to_fp32(n1 * s2)
        out_base = row * (HKV * D) + kh_off.to(tl.int64) * D
        tl.store(k_out_ptr + out_base + cols, o1, mask=h_mask)
        tl.store(k_out_ptr + out_base + HALF + cols, o2, mask=h_mask)


def _fake_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    head_dim = q_weight.shape[0]
    return (
        torch.empty(
            (batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        ),
        torch.empty(
            (batch, seq_len, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
        ),
    )


@register_custom_op(
    op_name="triton_fused_qkv_qknorm_rope_bitexact",
    mutates_args=[],
    fake_impl=_fake_qkv_qknorm_rope,
)
@replay_launches
def fused_qkv_qknorm_rope_bitexact(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + rotate-half RoPE reading directly from packed ``qkv``."""
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    head_dim = q_weight.shape[0]
    if head_dim != 128:
        raise ValueError(f"Expected head_dim=128, got {head_dim}")
    q_out = torch.empty(
        (batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_out = torch.empty(
        (batch, seq_len, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    rows = batch * seq_len
    if rows == 0:
        return q_out, k_out
    h_blk = 8
    q_blks = triton.cdiv(num_heads, h_blk)
    k_blks = triton.cdiv(num_kv_heads, h_blk)
    grid = (rows, q_blks + k_blks)
    with torch.get_device_module().device(qkv.device):
        _fused_qkv_qknorm_rope_kernel[grid](
            q_out,
            k_out,
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            TOKEN_STRIDE=qkv.stride(1),
            EPS=eps,
            HQ=num_heads,
            HKV=num_kv_heads,
            D=head_dim,
            HALF=head_dim // 2,
            H_BLK=h_blk,
            Q_BLKS=q_blks,
            num_warps=2,
        )
    return q_out, k_out
