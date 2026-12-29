# SPDX-License-Identifier: Apache-2.0
"""Bit-exact FP32 rotate-half RoPE for the LingBot-VLA-2.0 Q/K layouts.

Replaces the transformers eager ``apply_rotary_pos_emb`` chain, run once for Q
and once for K per layer,

    ``cos/sin -> unsqueeze -> rotate_half(chunk, neg, cat) -> two muls + add``

with one Triton kernel covering both tensors.  Q and K may carry different
head counts (GQA); ``cos``/``sin`` are the ``(B, S, D)`` FP32 tables shared by
every batch and head (already mirrored to ``D`` columns).  Every FP32 product
is rounded on its own before the addition, which reproduces aten's elementwise
FP32 rounding boundaries bit for bit (no reductions are involved).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


# NQ/NK change with the sequence and batch, so they stay out of the constexprs.
# The head counts and the head width are fixed by the checkpoint.
@triton.jit(do_not_specialize=["NQ", "NK"])
def _lingbot_vla_rope_fp32_kernel(
    Q,
    K,
    Cos,
    Sin,
    OutQ,
    OutK,
    NQ,
    NK,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = offsets % D
    rotated = offsets + tl.where(col < D // 2, D // 2, -D // 2)
    if tl.program_id(1) == 0:
        mask = offsets < NQ
        freq = (offsets // (HQ * D)) * D + col
        x = tl.load(Q + offsets, mask, other=0.0)
        r = tl.load(Q + rotated, mask, other=0.0)
    else:
        mask = offsets < NK
        freq = (offsets // (HK * D)) * D + col
        x = tl.load(K + offsets, mask, other=0.0)
        r = tl.load(K + rotated, mask, other=0.0)
    c = tl.load(Cos + freq, mask, other=0.0)
    s = tl.load(Sin + freq, mask, other=0.0)
    r = tl.where(col < D // 2, -r, r)
    # Packed FP32 lowering can contract despite enable_fp_fusion=False.
    # Keep both products separately rounded before the addition.
    out = mul_rn_f32(x, c) + mul_rn_f32(r, s)
    if tl.program_id(1) == 0:
        tl.store(OutQ + offsets, out, mask)
    else:
        tl.store(OutK + offsets, out, mask)


def can_use_fused_lingbot_vla_rope_fp32(q, k, cos, sin):
    """Conservative inference-only contract; unsupported inputs stay eager."""
    return (
        q.is_cuda
        and torch.version.hip is None
        and q.dtype is torch.float32
        and k.dtype is torch.float32
        and cos.dtype is torch.float32
        and sin.dtype is torch.float32
        and q.ndim == 4
        and k.ndim == 4
        and all(n > 0 for n in (*q.shape, *k.shape))
        and q.shape[-1] == k.shape[-1] == cos.shape[-1] == 128
        and k.shape[:2] == q.shape[:2]
        and cos.shape == sin.shape == (q.shape[0], q.shape[1], q.shape[-1])
        and all(t.device == q.device and t.is_contiguous() for t in (q, k, cos, sin))
        and max(q.numel(), k.numel()) < 2**31
        and not (
            torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, cos, sin))
        )
    )


def fused_lingbot_vla_rope_fp32(q, k, cos, sin):
    """Return fresh FP32 Q/K tensors; never mutate inputs."""
    if not can_use_fused_lingbot_vla_rope_fp32(q, k, cos, sin):
        raise ValueError(
            "Expected contiguous CUDA FP32 Q/K [B,S,H,128] (H from GQA) "
            "and FP32 cos/sin [B,S,128]"
        )
    return _launch_rope(q, k, cos, sin)


# Grad mode is not part of a launch signature. Validate it before replay.
@replay_launches
def _launch_rope(q, k, cos, sin):
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    q_heads, k_heads = q.shape[2], k.shape[2]
    with torch.cuda.device(q.device):
        _lingbot_vla_rope_fp32_kernel[
            (triton.cdiv(max(q.numel(), k.numel()), 1024), 2)
        ](
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
            q.numel(),
            k.numel(),
            q_heads,
            k_heads,
            128,
            BLOCK=1024,
            enable_fp_fusion=False,
        )
    return out_q, out_k
