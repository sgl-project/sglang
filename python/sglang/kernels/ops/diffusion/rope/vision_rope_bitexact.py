# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused vision Q/K RoPE for the diffusion Qwen-VL vision towers.

The diffusion Qwen2.5-VL / Qwen3-VL vision towers build ``VisionAttention`` with
``eager_rotary=True`` so that every layer reproduces transformers' eager
arithmetic:

    x_float = x.float()
    first, second = x_float.chunk(2, dim=-1)
    out = ((x_float * cos) + cat(-second, first) * sin).to(x.dtype)

That eager chain costs ~38 device kernels per layer (cast, mul, neg, cat, mul,
add, cast for q and k, with temporary fp32 tensors): measured on the RTX 5060
Ti it is ~0.29 ms of device time per layer at 1024 tokens and ~2.6 ms at 4096.
The SRT fused Triton vision RoPE (``kernels/ops/attention/vision_rope.py``)
rounds through a single FMA-style pass instead and differs in the last bit on
~0.002% of elements, which is why diffusion bypasses it.

This kernel reproduces the eager chain bit for bit in one launch:
``cos``/``sin`` and ``x`` are promoted to fp32, each of the two products is
separately and correctly rounded (``mul_rn_f32`` keeps the compiler from
contracting them into an FMA), the products are added in fp32 and the sum is
rounded to the output dtype once at the store, like ``.to(x.dtype)``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_MAX_ELEMENTS = 2**31
_MAX_HEAD_DIM = 512


@triton.jit(do_not_specialize=["n_tokens", "hq", "hk"])
def _vision_rope_bitexact_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    hq,
    hk,
    sq_t,
    sq_h,
    sk_t,
    sk_h,
    sc_t,
    ss_t,
    HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HK: tl.constexpr,
):
    # One CTA per token: cos/sin are loaded once and rotate every Q/K head.
    token = tl.program_id(0).to(tl.int64)
    if token >= n_tokens:
        return
    d = tl.arange(0, BLOCK_D)[None, :]
    d_mask = d < HALF
    head_dim: tl.constexpr = 2 * HALF

    cos_row = cos_ptr + token * sc_t
    sin_row = sin_ptr + token * ss_t
    c1 = tl.load(cos_row + d, mask=d_mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_row + HALF + d, mask=d_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_row + d, mask=d_mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_row + HALF + d, mask=d_mask, other=0.0).to(tl.float32)

    out_dtype = q_out_ptr.dtype.element_ty
    q_src_base = q_ptr + token * sq_t
    q_dst_base = q_out_ptr + token * (hq * head_dim)
    for h0 in range(0, hq, BLOCK_HQ):
        hq_idx = h0 + tl.arange(0, BLOCK_HQ)[:, None]
        hm = (hq_idx < hq) & d_mask
        src = q_src_base + hq_idx * sq_h
        x1 = tl.load(src + d, mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(src + HALF + d, mask=hm, other=0.0).to(tl.float32)
        c1b = tl.broadcast_to(c1, x1.shape)
        c2b = tl.broadcast_to(c2, x1.shape)
        s1b = tl.broadcast_to(s1, x1.shape)
        s2b = tl.broadcast_to(s2, x1.shape)
        # Each product is rounded to fp32 like the eager mul; the sum is one
        # fp32 add, rounded to the output dtype once at the store.
        o1 = mul_rn_f32(x1, c1b) - mul_rn_f32(x2, s1b)
        o2 = mul_rn_f32(x2, c2b) + mul_rn_f32(x1, s2b)
        dst = q_dst_base + hq_idx * head_dim
        tl.store(dst + d, o1.to(out_dtype), mask=hm)
        tl.store(dst + HALF + d, o2.to(out_dtype), mask=hm)

    k_src_base = k_ptr + token * sk_t
    k_dst_base = k_out_ptr + token * (hk * head_dim)
    for h0 in range(0, hk, BLOCK_HK):
        hk_idx = h0 + tl.arange(0, BLOCK_HK)[:, None]
        km = (hk_idx < hk) & d_mask
        src = k_src_base + hk_idx * sk_h
        x1 = tl.load(src + d, mask=km, other=0.0).to(tl.float32)
        x2 = tl.load(src + HALF + d, mask=km, other=0.0).to(tl.float32)
        c1b = tl.broadcast_to(c1, x1.shape)
        c2b = tl.broadcast_to(c2, x1.shape)
        s1b = tl.broadcast_to(s1, x1.shape)
        s2b = tl.broadcast_to(s2, x1.shape)
        o1 = mul_rn_f32(x1, c1b) - mul_rn_f32(x2, s1b)
        o2 = mul_rn_f32(x2, c2b) + mul_rn_f32(x1, s2b)
        dst = k_dst_base + hk_idx * head_dim
        tl.store(dst + d, o1.to(out_dtype), mask=km)
        tl.store(dst + HALF + d, o2.to(out_dtype), mask=km)


def can_use_fused_vision_rope_bitexact(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Whether the fused bit-exact kernel reproduces the eager vision RoPE."""
    if not (q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if torch.version.hip is not None:
        return False
    device = q.device
    if device != k.device or device != cos.device or device != sin.device:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype:
        return False
    if cos.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if sin.dtype != cos.dtype:
        return False
    if q.ndim != 3 or k.ndim != 3:
        return False
    n_tokens, hq, head_dim = q.shape
    hk = k.shape[1]
    if (
        n_tokens <= 0
        or hq <= 0
        or hk <= 0
        or head_dim <= 0
        or head_dim % 2
        or head_dim > _MAX_HEAD_DIM
        or tuple(k.shape) != (n_tokens, hk, head_dim)
    ):
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if cos.shape != sin.shape or tuple(cos.shape) != (n_tokens, head_dim):
        return False
    if not (cos.is_contiguous() and sin.is_contiguous()):
        return False
    # 32-bit offset guard: refuse pathological sizes rather than risk a
    # silently overflowing index.
    if n_tokens * max(hq, hk) * head_dim >= _MAX_ELEMENTS:
        return False
    return True


def _fake_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, dtype=q.dtype, device=q.device),
        torch.empty(k.shape, dtype=k.dtype, device=k.device),
    )


@register_custom_op(
    op_name="triton_fused_vision_rope_bitexact",
    mutates_args=[],
    fake_impl=_fake_vision_rope,
)
@replay_launches
def fused_vision_rope_bitexact(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q``/``k`` ``(tokens, heads, head_dim)`` NeoX pairs in one launch.

    ``q``/``k`` may be strided views of an interleaved QKV projection (unit
    last-dim stride); ``cos``/``sin`` are contiguous fp32 ``(tokens, head_dim)``
    rows.  Returns fresh contiguous outputs.  Bit-exact against the eager
    ``x.float() * cos + rotate_half(x.float()) * sin`` chain.
    """
    n_tokens, hq, head_dim = q.shape
    hk = k.shape[1]
    half = head_dim // 2
    block_d = triton.next_power_of_2(half)
    max_block_h = max(1, 2048 // block_d)
    block_hq = min(triton.next_power_of_2(hq), max_block_h)
    block_hk = min(triton.next_power_of_2(hk), max_block_h)
    num_warps = 8 if max(block_hq, block_hk) * block_d >= 1024 else 4
    out_q = torch.empty((n_tokens, hq, head_dim), dtype=q.dtype, device=q.device)
    out_k = torch.empty((n_tokens, hk, head_dim), dtype=k.dtype, device=k.device)
    with torch.cuda.device(q.device):
        _vision_rope_bitexact_kernel[(n_tokens,)](
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
            n_tokens,
            hq,
            hk,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            cos.stride(0),
            sin.stride(0),
            HALF=half,
            BLOCK_D=block_d,
            BLOCK_HQ=block_hq,
            BLOCK_HK=block_hk,
            num_warps=num_warps,
        )
    return out_q, out_k
