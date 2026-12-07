# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused QKV L2-unit norm + AxialRoPE + circular azimuth pad for Cosmos3-LiDAR.

Replaces the eager post-``qkv_proj`` chain in ``LidarNeighborhoodAttention``:

    ``q, k, v = qkv.unbind(dim=3)``
    ``q, k = _scaled_unit_qk(q, k, scale, eps)``
    ``q, k = rope.rotate(q, theta), rope.rotate(k, theta)``
    ``q, k, v = F.pad(..., (0, 0, 0, 0, pad, pad), mode="circular")``

(~25 eager FP32 kernels and multiple full-tensor DRAM round trips) with a single
Triton kernel reading the packed ``[B, H, W, 3, heads, head_dim]`` projection
directly and writing contiguous padded ``[B, H, W + 2 * pad, heads, head_dim]``
``Q``, ``K``, ``V`` outputs.

Numerical contract (NVIDIA CUDA, FP32, ``head_dim in {16, 32, 64}``):

- L2 norm reproduces ATen's ``reduce_kernel<512, 1, NormTwoOps>`` binary
  shuffle-down tree (``stride head_dim // 2 -> ... -> 1``), followed by
  ``tl.sqrt_rn``, NaN-preserving ``clamp_min(eps)``, IEEE ``div.rn.f32``, and
  separate ``mul.rn.f32`` by ``sqrt_rn(libdevice.exp(clamp_max(scale, log(100))))``.
- Split-half AxialRoPE uses separately rounded ``mul.rn.f32`` products before
  addition/subtraction (``enable_fp_fusion=False``), consuming precomputed
  ``(cos, sin)`` tables matching ``theta.cos()`` / ``theta.sin()``.
- Output satisfies ``torch.equal`` against the eager chain across finite values
  as well as ``NaN``, ``Inf``, ``0.0``, ``-0.0``, and subnormals, verified on
  first sight behind ``BitExactFusionGate`` (``per_signature=True``).
"""

from __future__ import annotations

import math

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from triton.language.extra.cuda import libdevice  # type: ignore

from sglang.kernels.numerics import div_rn_f32, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_SUPPORTED_HEAD_DIMS = (16, 32, 64)
_MAX_LOG_SCALE = math.log(100.0)


@triton.jit
def _fold_sum(x, rows: tl.constexpr, width: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(x, (rows, 2, width)), (0, 2, 1)))
    return a + b


@triton.jit
def _l2_norm_tree(x, ROWS: tl.constexpr, D: tl.constexpr):
    """Exact ATen ``reduce_kernel<512, 1, NormTwoOps>`` order for ``D in {16, 32, 64}``."""
    tl.static_assert(D == 16 or D == 32 or D == 64)
    acc = mul_rn_f32(x, x)
    if D >= 64:
        acc = _fold_sum(acc, ROWS, 32)
    if D >= 32:
        acc = _fold_sum(acc, ROWS, 16)
    acc = _fold_sum(acc, ROWS, 8)
    acc = _fold_sum(acc, ROWS, 4)
    acc = _fold_sum(acc, ROWS, 2)
    acc = _fold_sum(acc, ROWS, 1)
    return tl.sqrt_rn(acc)


@triton.jit(do_not_specialize=["H", "W", "W_PAD", "pad", "coords_batch_stride"])
def _cosmos3_lidar_qknorm_rope_pad_kernel(
    qkv_ptr,
    scale_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    H,
    W,
    W_PAD,
    pad,
    coords_batch_stride,
    eps,
    HEADS: tl.constexpr,
    H_BLOCK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HAS_PAD: tl.constexpr,
    MAX_LOG_SCALE: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    w_blk = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H

    dim: tl.constexpr = HEADS * D
    HALF: tl.constexpr = D // 2
    ROWS: tl.constexpr = BLOCK_W * H_BLOCK

    ws = w_blk * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = ws < W_PAD
    if HAS_PAD:
        w_in = (ws - pad + W) % W
    else:
        w_in = ws

    hs = tl.arange(0, H_BLOCK)
    h_mask = hs < HEADS
    d_cols = tl.arange(0, D)
    half_cols = tl.arange(0, HALF)

    raw_scale = tl.load(scale_ptr + hs, mask=h_mask, other=0.0)
    clamped_scale = tl.where(raw_scale > MAX_LOG_SCALE, MAX_LOG_SCALE, raw_scale)
    factor = tl.sqrt_rn(libdevice.exp(clamped_scale))[None, :, None]

    pixels_in = bh * W + w_in
    in_base = (
        pixels_in[:, None, None] * (3 * dim)
        + hs[None, :, None] * D
        + d_cols[None, None, :]
    )
    m3 = w_mask[:, None, None] & h_mask[None, :, None]

    q = tl.load(qkv_ptr + in_base, mask=m3, other=0.0)
    k = tl.load(qkv_ptr + in_base + dim, mask=m3, other=0.0)
    v = tl.load(qkv_ptr + in_base + 2 * dim, mask=m3, other=0.0)

    q_flat = tl.reshape(q, (ROWS, D))
    k_flat = tl.reshape(k, (ROWS, D))
    qn_raw = tl.reshape(_l2_norm_tree(q_flat, ROWS, D), (BLOCK_W, H_BLOCK, 1))
    kn_raw = tl.reshape(_l2_norm_tree(k_flat, ROWS, D), (BLOCK_W, H_BLOCK, 1))
    q_norm = tl.where(qn_raw < eps, eps, qn_raw)
    k_norm = tl.where(kn_raw < eps, eps, kn_raw)
    qn = mul_rn_f32(div_rn_f32(q, q_norm), factor)
    kn = mul_rn_f32(div_rn_f32(k, k_norm), factor)

    q1, q2 = tl.split(
        tl.permute(tl.reshape(qn, (BLOCK_W, H_BLOCK, 2, HALF)), (0, 1, 3, 2))
    )
    k1, k2 = tl.split(
        tl.permute(tl.reshape(kn, (BLOCK_W, H_BLOCK, 2, HALF)), (0, 1, 3, 2))
    )

    cs_pixels = b * coords_batch_stride + h * W + w_in
    cs_base = (
        cs_pixels[:, None, None] * (HEADS * HALF)
        + hs[None, :, None] * HALF
        + half_cols[None, None, :]
    )
    cos = tl.load(cos_ptr + cs_base, mask=m3, other=0.0)
    sin = tl.load(sin_ptr + cs_base, mask=m3, other=0.0)

    qr1 = mul_rn_f32(q1, cos) - mul_rn_f32(q2, sin)
    qr2 = mul_rn_f32(q1, sin) + mul_rn_f32(q2, cos)
    kr1 = mul_rn_f32(k1, cos) - mul_rn_f32(k2, sin)
    kr2 = mul_rn_f32(k1, sin) + mul_rn_f32(k2, cos)

    out_base = (bh * W_PAD + ws)[:, None, None] * dim + hs[None, :, None] * D
    out_half = out_base + half_cols[None, None, :]
    tl.store(q_out_ptr + out_half, qr1, mask=m3)
    tl.store(q_out_ptr + out_half + HALF, qr2, mask=m3)
    tl.store(k_out_ptr + out_half, kr1, mask=m3)
    tl.store(k_out_ptr + out_half + HALF, kr2, mask=m3)
    tl.store(v_out_ptr + out_base + d_cols[None, None, :], v, mask=m3)


def can_use_cosmos3_lidar_qknorm_rope_pad(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pad: int = 0,
) -> bool:
    """Return True when ``cosmos3_lidar_qknorm_rope_pad`` covers these operands."""
    if (
        not qkv.is_cuda
        or torch.version.hip is not None
        or qkv.dtype is not torch.float32
        or qkv.ndim != 6
        or qkv.shape[3] != 3
        or qkv.numel() == 0
        or not qkv.is_contiguous()
    ):
        return False
    batch, height, width, _, heads, head_dim = qkv.shape
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    if isinstance(pad, bool) or not isinstance(pad, int) or not (0 <= pad <= width):
        return False
    device = qkv.device
    if (
        scale.device != device
        or scale.dtype is not torch.float32
        or not scale.is_contiguous()
        or scale.shape not in ((heads, 1), (heads,))
    ):
        return False
    half_dim = head_dim // 2
    for table in (cos, sin):
        if (
            table.device != device
            or table.dtype is not torch.float32
            or not table.is_contiguous()
            or table.ndim != 5
            or table.shape[0] not in (1, batch)
            or table.shape[1:] != (height, width, heads, half_dim)
        ):
            return False
    if cos.shape[0] != sin.shape[0]:
        return False
    return not (
        torch.is_grad_enabled() and any(t.requires_grad for t in (qkv, scale, cos, sin))
    )


def _fake_cosmos3_lidar_qknorm_rope_pad(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    pad: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del scale, cos, sin, eps
    batch, height, width, _, heads, head_dim = qkv.shape
    out_shape = (batch, height, width + 2 * pad, heads, head_dim)
    return (
        torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype),
        torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype),
        torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype),
    )


@register_custom_op(
    op_name="diffusion_cosmos3_lidar_qknorm_rope_pad",
    mutates_args=[],
    fake_impl=_fake_cosmos3_lidar_qknorm_rope_pad,
)
@replay_launches
def cosmos3_lidar_qknorm_rope_pad(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    pad: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused L2 unit-QK norm + scaled factor + AxialRoPE + circular azimuth pad.

    Covers NVIDIA CUDA (not ROCm): contiguous FP32 ``qkv`` of shape
    ``[B, H, W, 3, heads, head_dim]`` with ``head_dim in {16, 32, 64}``,
    contiguous FP32 ``scale`` of shape ``(heads, 1)`` or ``(heads,)``,
    contiguous FP32 ``cos``/``sin`` of shape ``(1 or B, H, W, heads, head_dim // 2)``,
    finite nonnegative ``eps``, and ``0 <= pad <= W``.
    ``can_use_cosmos3_lidar_qknorm_rope_pad`` rejects anything else, including
    inputs requiring gradients while grad mode is enabled.
    """
    if (
        not can_use_cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, pad)
        or not math.isfinite(eps)
        or eps < 0.0
    ):
        raise ValueError(
            "unsupported Cosmos3 LiDAR QK-norm + AxialRoPE + circular pad input"
        )
    batch, height, width, _, heads, head_dim = qkv.shape
    w_pad = width + 2 * pad
    out_shape = (batch, height, w_pad, heads, head_dim)
    q_out = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)

    h_block = triton.next_power_of_2(heads)
    block_w = max(1, min(4, 512 // (h_block * head_dim)))
    coords_batch_stride = height * width if cos.shape[0] > 1 else 0

    with torch.cuda.device(qkv.device):
        _cosmos3_lidar_qknorm_rope_pad_kernel[
            (batch * height, triton.cdiv(w_pad, block_w))
        ](
            qkv,
            scale,
            cos,
            sin,
            q_out,
            k_out,
            v_out,
            height,
            width,
            w_pad,
            pad,
            coords_batch_stride,
            eps,
            HEADS=heads,
            H_BLOCK=h_block,
            D=head_dim,
            BLOCK_W=block_w,
            HAS_PAD=pad > 0,
            MAX_LOG_SCALE=_MAX_LOG_SCALE,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


__all__ = [
    "can_use_cosmos3_lidar_qknorm_rope_pad",
    "cosmos3_lidar_qknorm_rope_pad",
]
