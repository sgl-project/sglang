# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused split-3 RoPE for SenseNova-U1's generation attention.

The generation path of ``modeling_qwen3.Qwen3Attention`` rotates three
segments of the concatenated ``head_dim == 128`` layout separately (temporal
``t``: width 64, rotate-half 32; height and width: 32 each, rotate-half 16)
and concatenates them back into the ``[B, H, S, D]`` query/key layout.  In
eager Torch that is, per q and k, two ``chunk`` views plus six
``[B, S, H, *] -> [B, H, S, *]`` transposes materialized inside
``apply_rotary_pos_emb`` (``.contiguous()``), six rotate-half RoPE kernel
launches, and three full-width ``torch.cat`` copies.

This kernel takes the two contiguous normed halves ``t`` and ``hw`` (each
``[B, S, H, 64]``) and the three cos/sin tables and writes the final
``[B, H, S, 128]`` rotation in one launch, reproducing each aten bf16 rounding
boundary exactly:

- ``out[i]  = round(round(x1 * cos1) + round(-x2 * sin1))``
- ``out[i+R] = round(round(x2 * cos2) + round( x1 * sin2))``

with ``R`` the segment's rotate-half width.  Callers verify the first call
against the eager chain (``BitExactFusionGate``) and disable the fast path on
any mismatch.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _split3_rope_kernel(
    out_ptr,
    t_ptr,
    hw_ptr,
    ct_ptr,
    st_ptr,
    ch_ptr,
    sh_ptr,
    cw_ptr,
    sw_ptr,
    seq_len,
    heads,
    H_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)  # one program per (batch, seq) row
    batch_idx = row // seq_len
    s_idx = row - batch_idx * seq_len
    hs = tl.arange(0, H_BLOCK).to(tl.int64)[:, None]
    hmask = hs < heads
    # ``out`` is [B, H, S, 128]; heads are the strided axis.
    out_base = batch_idx * (heads * seq_len * 128) + hs * (seq_len * 128) + s_idx * 128
    # ``t`` and ``hw`` are contiguous [B, S, H, 64].
    in_base = row * (heads * 64) + hs * 64

    c32 = tl.arange(0, 32)[None, :]
    m32 = hmask
    # Temporal segment: width 64, rotate-half 32 -> output columns [0, 64).
    t1 = tl.load(t_ptr + in_base + c32, mask=m32, other=0.0).to(tl.float32)
    t2 = tl.load(t_ptr + in_base + 32 + c32, mask=m32, other=0.0).to(tl.float32)
    ct1 = tl.load(ct_ptr + row * 64 + c32).to(tl.float32)
    ct2 = tl.load(ct_ptr + row * 64 + 32 + c32).to(tl.float32)
    st1 = tl.load(st_ptr + row * 64 + c32).to(tl.float32)
    st2 = tl.load(st_ptr + row * 64 + 32 + c32).to(tl.float32)
    o1 = round_bf16_to_fp32(t1 * ct1) + round_bf16_to_fp32(-t2 * st1)
    o2 = round_bf16_to_fp32(t2 * ct2) + round_bf16_to_fp32(t1 * st2)
    tl.store(out_ptr + out_base + c32, o1, mask=m32)
    tl.store(out_ptr + out_base + 32 + c32, o2, mask=m32)

    c16 = tl.arange(0, 16)[None, :]
    m16 = hmask
    # Height segment: hw columns [0, 32), rotate-half 16 -> output [64, 96).
    h1 = tl.load(hw_ptr + in_base + c16, mask=m16, other=0.0).to(tl.float32)
    h2 = tl.load(hw_ptr + in_base + 16 + c16, mask=m16, other=0.0).to(tl.float32)
    ch1 = tl.load(ch_ptr + row * 32 + c16).to(tl.float32)
    ch2 = tl.load(ch_ptr + row * 32 + 16 + c16).to(tl.float32)
    sh1 = tl.load(sh_ptr + row * 32 + c16).to(tl.float32)
    sh2 = tl.load(sh_ptr + row * 32 + 16 + c16).to(tl.float32)
    ho1 = round_bf16_to_fp32(h1 * ch1) + round_bf16_to_fp32(-h2 * sh1)
    ho2 = round_bf16_to_fp32(h2 * ch2) + round_bf16_to_fp32(h1 * sh2)
    tl.store(out_ptr + out_base + 64 + c16, ho1, mask=m16)
    tl.store(out_ptr + out_base + 80 + c16, ho2, mask=m16)

    # Width segment: hw columns [32, 64), rotate-half 16 -> output [96, 128).
    w1 = tl.load(hw_ptr + in_base + 32 + c16, mask=m16, other=0.0).to(tl.float32)
    w2 = tl.load(hw_ptr + in_base + 48 + c16, mask=m16, other=0.0).to(tl.float32)
    cw1 = tl.load(cw_ptr + row * 32 + c16).to(tl.float32)
    cw2 = tl.load(cw_ptr + row * 32 + 16 + c16).to(tl.float32)
    sw1 = tl.load(sw_ptr + row * 32 + c16).to(tl.float32)
    sw2 = tl.load(sw_ptr + row * 32 + 16 + c16).to(tl.float32)
    wo1 = round_bf16_to_fp32(w1 * cw1) + round_bf16_to_fp32(-w2 * sw1)
    wo2 = round_bf16_to_fp32(w2 * cw2) + round_bf16_to_fp32(w1 * sw2)
    tl.store(out_ptr + out_base + 96 + c16, wo1, mask=m16)
    tl.store(out_ptr + out_base + 112 + c16, wo2, mask=m16)


def _fake_split3_rope(t, hw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w):
    batch, seq_len, heads, _ = t.shape
    return torch.empty(
        (batch, heads, seq_len, 2 * t.shape[-1]), dtype=t.dtype, device=t.device
    )


@register_custom_op(
    op_name="triton_fused_neo_unify_split3_rope",
    mutates_args=[],
    fake_impl=_fake_split3_rope,
)
@replay_launches
def fused_neo_unify_split3_rope(
    t: torch.Tensor,
    hw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
) -> torch.Tensor:
    """Rotate the t/h/w segments of a normalized head and concat in one kernel.

    ``t`` and ``hw`` are contiguous BF16 CUDA ``(B, S, H, 64)`` tensors (the
    two ``chunk(2, dim=-1)`` halves of a ``(B, S, H, 128)`` projection).
    ``cos_t``/``sin_t`` are ``(B * S, 64)`` and ``cos_h``/``sin_h``/``cos_w``/
    ``sin_w`` are ``(B * S, 32)`` contiguous BF16 tables.  Returns the
    ``(B, H, S, 128)`` contiguous rotation, bit-exact against the eager
    per-segment ``apply_rotary_pos_emb`` + ``torch.cat`` chain.
    """
    if not (
        t.is_cuda
        and t.dtype is torch.bfloat16
        and t.ndim == 4
        and t.shape[-1] == 64
        and t.is_contiguous()
        and hw.shape == t.shape
        and hw.dtype is t.dtype
        and hw.device == t.device
        and hw.is_contiguous()
    ):
        raise RuntimeError(
            "split-3 RoPE expects contiguous BF16 CUDA [B, S, H, 64] t and hw"
        )
    batch, seq_len, heads, _ = t.shape
    rows = batch * seq_len
    device = t.device
    for name, tensor, width in (
        ("cos_t", cos_t, 64),
        ("sin_t", sin_t, 64),
        ("cos_h", cos_h, 32),
        ("sin_h", sin_h, 32),
        ("cos_w", cos_w, 32),
        ("sin_w", sin_w, 32),
    ):
        if not (
            tensor.dtype is torch.bfloat16
            and tensor.device == device
            and tensor.shape == (rows, width)
            and tensor.is_contiguous()
        ):
            raise RuntimeError(
                f"{name} must be contiguous BF16 {(rows, width)} with t's device"
            )
    if rows * heads * 128 >= 2**31:
        raise RuntimeError("split-3 RoPE refuses 32-bit output offsets")
    out = torch.empty((batch, heads, seq_len, 128), dtype=t.dtype, device=device)
    with torch.cuda.device(device):
        _split3_rope_kernel[(rows,)](
            out,
            t,
            hw,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            seq_len,
            heads,
            H_BLOCK=triton.next_power_of_2(heads),
        )
    return out
