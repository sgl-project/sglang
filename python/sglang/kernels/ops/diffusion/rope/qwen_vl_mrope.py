# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused M-RoPE for the Qwen-VL text encoders' bf16 q/k.

The diffusion Qwen-VL text encoders (Qwen2.5-VL for Qwen-Image / LongCat-Image
/ Nomas / HunyuanVideo-1.5, Qwen3.5 for MossImage) apply three-axis M-RoPE
through ``MRotaryEmbedding.forward_native`` because the SRT fused kernel rounds
once and changes generated images.  That eager chain costs ~23 kernels per
layer per call:

    ``cos_sin_cache[positions] -> chunk -> section cat (or interleaved clone
    + two lane assigns) -> per q/k: cos/sin .to(bf16) casts -> chunk ->
    mul, mul, sub, mul, mul, add -> cat(o1, o2) -> cat(rot, pass)``

This kernel reproduces the eager arithmetic bit for bit in one launch:

- ``cos``/``sin`` are read from the fp32 cache at the M-RoPE position for each
  rotary lane (``axis_map`` already encodes the section / interleaved layout)
  and rounded to bf16 once, like ``cos.to(x.dtype)``;
- ``o1 = round(x1 * cos) - round(x2 * sin)``,
  ``o2 = round(x2 * cos) + round(x1 * sin)`` with every product rounded to bf16
  before the fp32 add (one final rounding at the store), exactly the aten
  elementwise sequence;
- columns past the rotary span are copied through unchanged.

The caller verifies the first call per signature against the eager chain
(``BitExactFusionGate``) and falls back on any mismatch.
"""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_MAX_ELEMENTS = 2**31


@triton.jit
def _rotate_store(
    x_ptr,
    out_ptr,
    base,
    head_stride,
    heads,
    row,
    half_idx,
    hm,
    cos,
    sin,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
    H_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    hs = tl.arange(0, H_BLOCK)[:, None]
    m = (hs < heads) & hm[None, :]
    cols = half_idx[None, :]
    off1 = base + hs * head_stride + cols
    off2 = off1 + HALF
    x1 = tl.load(x_ptr + off1, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + off2, mask=m, other=0.0).to(tl.float32)
    c = round_bf16_to_fp32(cos)[None, :]
    s = round_bf16_to_fp32(sin)[None, :]
    # Each product rounds to bf16 like the eager mul; the add is fp32 and
    # rounds once at the store, like the eager add.
    o1 = round_bf16_to_fp32(x1 * c) - round_bf16_to_fp32(x2 * s)
    o2 = round_bf16_to_fp32(x2 * c) + round_bf16_to_fp32(x1 * s)
    obase = row * heads * D
    out_cols = hs * D + cols
    tl.store(out_ptr + obase + out_cols, o1, mask=m)
    tl.store(out_ptr + obase + out_cols + HALF, o2, mask=m)
    if ROT < D:
        tc = tl.arange(0, TAIL_BLOCK)[None, :]
        tmask = (hs < heads) & (tc < D - ROT)
        toff = base + hs * head_stride + (ROT + tc)
        tail = tl.load(x_ptr + toff, mask=tmask, other=0.0)
        tl.store(out_ptr + obase + hs * D + ROT + tc, tail, mask=tmask)


@triton.jit
def _qwen_vl_mrope_kernel(
    out_q_ptr,
    out_k_ptr,
    q_ptr,
    k_ptr,
    cache_ptr,
    pos_ptr,
    axis_ptr,
    seq,
    n_tokens,
    hq,
    hk,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    K_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    # One program per (batch * seq) token and per q (axis 0) / k (axis 1).
    row = tl.program_id(0).to(tl.int64)
    b = row // seq
    s = row - b * seq
    half_idx = tl.arange(0, HALF_BLOCK)
    hm = half_idx < HALF
    axes = tl.load(axis_ptr + half_idx, mask=hm, other=0).to(tl.int32)
    n_tok = n_tokens.to(tl.int64)
    tpos = tl.load(pos_ptr + row).to(tl.int64)
    hpos = tl.load(pos_ptr + n_tok + row).to(tl.int64)
    wpos = tl.load(pos_ptr + 2 * n_tok + row).to(tl.int64)
    pos = tl.where(axes == 0, tpos, tl.where(axes == 1, hpos, wpos))
    cos = tl.load(cache_ptr + pos * ROT + half_idx, mask=hm, other=0.0)
    sin = tl.load(cache_ptr + pos * ROT + HALF + half_idx, mask=hm, other=0.0)
    if tl.program_id(1) == 0:
        _rotate_store(
            q_ptr,
            out_q_ptr,
            b * q_sb + s * q_ss,
            q_sh,
            hq,
            row,
            half_idx,
            hm,
            cos,
            sin,
            D,
            ROT,
            HALF,
            Q_BLOCK,
            TAIL_BLOCK,
        )
    else:
        _rotate_store(
            k_ptr,
            out_k_ptr,
            b * k_sb + s * k_ss,
            k_sh,
            hk,
            row,
            half_idx,
            hm,
            cos,
            sin,
            D,
            ROT,
            HALF,
            K_BLOCK,
            TAIL_BLOCK,
        )


def can_use_fused_qwen_vl_mrope(
    rotary_emb: Any,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> bool:
    """Whether the fused bit-exact kernel reproduces ``forward_native`` here."""
    if not (query.is_cuda and key.is_cuda and positions.is_cuda):
        return False
    if query.dtype is not torch.bfloat16 or key.dtype is not torch.bfloat16:
        return False
    if query.ndim != 4 or key.ndim != 4 or positions.ndim != 2:
        return False
    if positions.shape[0] != 3 or positions.dtype is not torch.long:
        return False
    if not positions.is_contiguous():
        return False
    if query.stride(-1) != 1 or key.stride(-1) != 1:
        return False
    if getattr(rotary_emb, "is_neox_style", False) is not True:
        return False
    if not getattr(rotary_emb, "mrope_section", None):
        return False
    batch, hq, seq, head_dim = query.shape
    hk = key.shape[1]
    if key.shape[0] != batch or key.shape[2] != seq or key.shape[3] != head_dim:
        return False
    if positions.shape[1] != batch * seq:
        return False
    rotary_dim = getattr(rotary_emb, "rotary_dim", None)
    if (
        getattr(rotary_emb, "head_size", None) != head_dim
        or rotary_dim is None
        or not 0 < rotary_dim <= head_dim
        or rotary_dim % 2
    ):
        return False
    cache = getattr(rotary_emb, "cos_sin_cache", None)
    axis_map = getattr(rotary_emb, "axis_map", None)
    if not isinstance(cache, torch.Tensor) or not isinstance(axis_map, torch.Tensor):
        return False
    if (
        cache.dtype is not torch.float32
        or cache.device != query.device
        or cache.ndim != 2
        or not cache.is_contiguous()
        or cache.shape[1] != rotary_dim
    ):
        return False
    if (
        axis_map.dtype is not torch.long
        or axis_map.device != query.device
        or axis_map.ndim != 1
        or axis_map.numel() != rotary_dim // 2
        or not axis_map.is_contiguous()
    ):
        return False
    if hq <= 0 or hk <= 0 or batch <= 0 or seq <= 0:
        return False
    # 32-bit offset guard: all loads/stores stay inside int64 indexing, but
    # refuse pathological sizes rather than risk silent overflow.
    if batch * seq * max(hq, hk) * head_dim >= _MAX_ELEMENTS:
        return False
    return True


def _fake_qwen_vl_mrope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    axis_map: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, hq, seq, head_dim = query.shape
    hk = key.shape[1]
    out_q = torch.empty(
        (batch * seq, hq, head_dim), dtype=query.dtype, device=query.device
    )
    out_k = torch.empty(
        (batch * seq, hk, head_dim), dtype=query.dtype, device=query.device
    )
    return out_q, out_k


@register_custom_op(
    op_name="triton_fused_qwen_vl_mrope_bitexact",
    mutates_args=[],
    fake_impl=_fake_qwen_vl_mrope,
)
@replay_launches
def fused_qwen_vl_mrope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    axis_map: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply three-axis M-RoPE to ``query``/``key`` in one launch.

    ``query`` is ``(B, H, S, D)`` and ``key`` is ``(B, HK, S, D)`` with a
    contiguous last dimension; ``positions`` is contiguous ``(3, B * S)``
    int64; ``axis_map[lane]`` names the position axis (0/1/2) of each rotary
    lane.  Returns contiguous ``(B * S, H, D)`` outputs in token-major order.
    """
    batch, hq, seq, head_dim = query.shape
    hk = key.shape[1]
    n_tokens = batch * seq
    q_sb, q_sh, q_ss, _ = query.stride()
    k_sb, k_sh, k_ss, _ = key.stride()
    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    out_q = torch.empty(
        (n_tokens, hq, head_dim), dtype=query.dtype, device=query.device
    )
    out_k = torch.empty(
        (n_tokens, hk, head_dim), dtype=query.dtype, device=query.device
    )
    with torch.cuda.device(query.device):
        _qwen_vl_mrope_kernel[(n_tokens, 2)](
            out_q,
            out_k,
            query,
            key,
            cos_sin_cache,
            positions,
            axis_map,
            seq,
            n_tokens,
            hq,
            hk,
            q_sb,
            q_sh,
            q_ss,
            k_sb,
            k_sh,
            k_ss,
            D=head_dim,
            ROT=rotary_dim,
            HALF=half,
            Q_BLOCK=triton.next_power_of_2(hq),
            K_BLOCK=triton.next_power_of_2(hk),
            HALF_BLOCK=triton.next_power_of_2(half),
            TAIL_BLOCK=triton.next_power_of_2(max(tail, 1)),
        )
    return out_q, out_k
