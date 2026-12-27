# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused interleaved (GPT-J style) RoPE for Wan-Animate-2 (BF16).

``wan_animate_2_block._apply_rope_interleaved`` rotates ``[B, S, H, D]`` q/k
with fp32 ``cos``/``sin`` tables of shape ``[S, D // 2]``.  The eager chain

    x1 = x[..., 0::2].float(); x2 = x[..., 1::2].float()
    o1 = x1 * cos - x2 * sin;  o2 = x2 * cos + x1 * sin
    out = torch.stack([o1, o2], dim=-1).flatten(-2).type_as(x)

materializes four full-width fp32 intermediates (the two strided casts, the two
rotated outputs) and then stacks and casts them back, which is ~40 bytes of
traffic per element over 11 kernels (two q/k calls per block at the 14B 480p
generation grid, 32760 tokens).  One pass reads the partner element directly.

The kernel reproduces the eager fp32 rounding chain exactly: each product is a
correctly rounded fp32 multiply (``mul_rn_f32`` blocks FMA contraction, which
ate the rounding of the second product in aten's elementwise kernels), the
sum/difference rounds once in fp32, and the single fp32 -> bf16 cast on store
matches ``.type_as(x)``.  Request sizes (``seq_len``, ``heads``, ``half``,
``head_dim``) are runtime arguments; only the per-program tile shape is a
``tl.constexpr``.  Output offsets are guarded to fit in int32.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_MAX_OUTPUT_ELEMS = 2**31
_BLOCK_HEADS = 8


@triton.jit(do_not_specialize=["seq_len", "heads", "half", "head_dim"])
def _wan_animate_interleaved_rope_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    heads,
    half,
    head_dim,
    BLOCK_H: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)  # batch * seq_len + s
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    js = tl.arange(0, BLOCK_J)
    s = row % seq_len
    m = (hs[:, None] < heads) & (js[None, :] < half)
    base = (row * heads + hs[:, None].to(tl.int64)) * head_dim + 2 * js[None, :]
    x_even = tl.load(x_ptr + base, mask=m, other=0.0).to(tl.float32)
    x_odd = tl.load(x_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + s * half + js, mask=js < half, other=0.0)
    sn = tl.load(sin_ptr + s * half + js, mask=js < half, other=0.0)
    # Eager chain: x_even * cos - x_odd * sin, x_odd * cos + x_even * sin; each
    # fp32 product rounds separately before the single fp32 add/sub rounding.
    o_even = mul_rn_f32(x_even, c[None, :]) - mul_rn_f32(x_odd, sn[None, :])
    o_odd = mul_rn_f32(x_odd, c[None, :]) + mul_rn_f32(x_even, sn[None, :])
    out_ty = out_ptr.dtype.element_ty
    tl.store(out_ptr + base, o_even.to(out_ty), mask=m)
    tl.store(out_ptr + base + 1, o_odd.to(out_ty), mask=m)


def can_use_fused_wan_animate_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    """Conservative inference-only contract; unsupported inputs stay eager."""
    if not (x.is_cuda and torch.version.hip is None and x.ndim == 4):
        return False
    batch, seq_len, heads, head_dim = x.shape
    half = head_dim // 2
    return (
        x.dtype in (torch.bfloat16, torch.float16)
        and head_dim > 0
        and head_dim % 2 == 0
        and all(n > 0 for n in x.shape)
        and x.is_contiguous()
        and x.numel() < _MAX_OUTPUT_ELEMS
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and cos.shape == (seq_len, half)
        and sin.shape == (seq_len, half)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.device == x.device
        and sin.device == x.device
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or cos.requires_grad or sin.requires_grad)
        )
    )


def _fake_wan_animate_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(x)


@register_custom_op(
    op_name="triton_wan_animate_interleaved_rope",
    mutates_args=[],
    fake_impl=_fake_wan_animate_interleaved_rope,
)
@replay_launches
def fused_wan_animate_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved RoPE on contiguous ``[B, S, H, D]`` x with fp32
    ``[S, D // 2]`` cos/sin; bit-exact with the eager fp32 chain."""
    if not can_use_fused_wan_animate_interleaved_rope(x, cos, sin):
        raise RuntimeError(
            "fused_wan_animate_interleaved_rope expects contiguous CUDA "
            "BF16/FP16 [B, S, H, D] x and contiguous fp32 [S, D // 2] cos/sin"
        )
    batch, seq_len, heads, head_dim = x.shape
    half = head_dim // 2
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _wan_animate_interleaved_rope_kernel[
            (batch * seq_len, triton.cdiv(heads, _BLOCK_HEADS))
        ](
            out,
            x,
            cos,
            sin,
            seq_len,
            heads,
            half,
            head_dim,
            BLOCK_H=_BLOCK_HEADS,
            BLOCK_J=triton.next_power_of_2(half),
        )
    return out
