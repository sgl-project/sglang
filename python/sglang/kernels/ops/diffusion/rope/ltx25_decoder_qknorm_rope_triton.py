# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused Q/K RMSNorm + query scale + LTX-2.5 decoder 3D RoPE.

The decoder's neighborhood attention runs, per block,

    query = self.norm_q(query)        # ATen RMSNorm over head_dim=64
    key = self.norm_k(key)
    query = query * self.scale
    query, key = self.rope.forward_pair(query, key)   # 3-axis rotation

which is three pointwise passes over Q and K.  This kernel merges them while
reproducing every rounding boundary of the eager chain:

* RMSNorm statistics follow ATen's vectorized layer-norm reduction for width
  64: sixteen lanes of four consecutive fp32 squares each, then the descending
  shuffle tree, ``rsqrt(mean + eps)`` via CUDA ``rsqrtf``.
* ATen's RMSNorm multiplies ``gamma * (rstd * x)`` in fp32 and rounds once;
  ``query * scale`` then rounds again before the rotation reads bf16.
* The rotation multiplies each pair in fp32 (no bf16 intermediate, unlike the
  bf16-table rope sites) and matches the eager ``stack([even*cos - odd*sin,
  even*sin + odd*cos])``.

Callers verify the first call per shape against the live eager chain and fall
back permanently on any mismatch.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Match shfl_down: first half + second half, largest offset first.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _rstd64(x, ROWS: tl.constexpr, EPS: tl.constexpr):
    """ATen rstd for a width-64 row: 16 lanes x 4 squares, then the shuffle tree."""
    sq = tl.reshape(mul_rn_f32(x, x), (ROWS, 16, 2, 2))
    even, odd = tl.split(sq)
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    total = _fold_halves(total, ROWS, 8)
    total = _fold_halves(total, ROWS, 4)
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    mean = mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / 64.0)
    return cuda_rsqrtf(mean + EPS)


@triton.jit(
    do_not_specialize=["num_rows", "num_frames", "height", "width", "num_heads"]
)
def _ltx25_decoder_qknorm_rope_kernel(
    q_ptr,
    k_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_t_ptr,
    sin_t_ptr,
    cos_h_ptr,
    sin_h_ptr,
    cos_w_ptr,
    sin_w_ptr,
    q_out_ptr,
    k_out_ptr,
    num_rows,
    num_frames,
    height,
    width,
    num_heads,
    eps: tl.constexpr,
    scale: tl.constexpr,
    ROWS: tl.constexpr,
    T_PAIRS: tl.constexpr,
    H_PAIRS: tl.constexpr,
    W_PAIRS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < num_rows
    cols = tl.arange(0, 64)
    offs = rows[:, None] * 64 + cols[None, :]
    load_mask = row_mask[:, None]

    q = tl.load(q_ptr + offs, mask=load_mask, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + offs, mask=load_mask, other=0.0).to(tl.float32)
    wq = tl.load(q_weight_ptr + cols).to(tl.float32)
    wk = tl.load(k_weight_ptr + cols).to(tl.float32)
    rq = _rstd64(q, ROWS, eps)
    rk = _rstd64(k, ROWS, eps)

    # norm_q -> bf16, then ``query * scale`` -> bf16 (only Q is scaled).
    nq = mul_rn_f32(mul_rn_f32(q, rq[:, None]), wq[None, :])
    nq = mul_rn_f32(nq.to(tl.bfloat16).to(tl.float32), scale)
    nq = nq.to(tl.bfloat16).to(tl.float32)
    nk = mul_rn_f32(mul_rn_f32(k, rk[:, None]), wk[None, :])
    nk = nk.to(tl.bfloat16).to(tl.float32)

    q_even, q_odd = tl.split(tl.reshape(nq, (ROWS, 32, 2)))
    k_even, k_odd = tl.split(tl.reshape(nk, (ROWS, 32, 2)))

    pair = tl.arange(0, 32)
    token = rows // num_heads
    hw = height * width
    frame = (token // hw) % num_frames
    y = (token % hw) // width
    x = token % width
    base = row_mask[:, None]
    t_mask = pair < T_PAIRS
    h_mask = (pair >= T_PAIRS) & (pair < T_PAIRS + H_PAIRS)
    w_mask = pair >= T_PAIRS + H_PAIRS

    t_off = frame[:, None] * T_PAIRS + pair[None, :]
    h_off = y[:, None] * H_PAIRS + (pair[None, :] - T_PAIRS)
    w_off = x[:, None] * W_PAIRS + (pair[None, :] - T_PAIRS - H_PAIRS)
    cos_t = tl.load(cos_t_ptr + t_off, mask=base & t_mask[None, :], other=0.0)
    sin_t = tl.load(sin_t_ptr + t_off, mask=base & t_mask[None, :], other=0.0)
    cos_h = tl.load(cos_h_ptr + h_off, mask=base & h_mask[None, :], other=0.0)
    sin_h = tl.load(sin_h_ptr + h_off, mask=base & h_mask[None, :], other=0.0)
    cos_w = tl.load(cos_w_ptr + w_off, mask=base & w_mask[None, :], other=0.0)
    sin_w = tl.load(sin_w_ptr + w_off, mask=base & w_mask[None, :], other=0.0)
    cos = tl.where(t_mask[None, :], cos_t, tl.where(h_mask[None, :], cos_h, cos_w))
    sin = tl.where(t_mask[None, :], sin_t, tl.where(h_mask[None, :], sin_h, sin_w))

    q_out = tl.reshape(
        tl.join(
            mul_rn_f32(q_even, cos) - mul_rn_f32(q_odd, sin),
            mul_rn_f32(q_even, sin) + mul_rn_f32(q_odd, cos),
        ),
        (ROWS, 64),
    )
    k_out = tl.reshape(
        tl.join(
            mul_rn_f32(k_even, cos) - mul_rn_f32(k_odd, sin),
            mul_rn_f32(k_even, sin) + mul_rn_f32(k_odd, cos),
        ),
        (ROWS, 64),
    )
    tl.store(q_out_ptr + offs, q_out, mask=load_mask)
    tl.store(k_out_ptr + offs, k_out, mask=load_mask)


def _fake_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    dim_t: int,
    dim_h: int,
    eps: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k)


@register_custom_op(
    op_name="triton_fused_ltx25_decoder_qknorm_rope",
    mutates_args=[],
    fake_impl=_fake_qknorm_rope,
)
@replay_launches
def fused_ltx25_decoder_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    dim_t: int,
    dim_h: int,
    eps: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused decoder Q/K RMSNorm + query scale + 3D RoPE (head_dim 64)."""
    if not can_use_ltx25_decoder_qknorm_rope(
        q,
        k,
        q_weight,
        k_weight,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        dim_t,
        dim_h,
    ):
        raise ValueError("Unsupported LTX-2.5 decoder QK-norm + RoPE inputs.")
    head_dim = 64
    num_heads = q.shape[-2]
    num_frames, height, width = q.shape[1], q.shape[2], q.shape[3]
    num_rows = q.numel() // head_dim
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    t_pairs = dim_t // 2
    h_pairs = dim_h // 2
    with torch.cuda.device(q.device):
        _ltx25_decoder_qknorm_rope_kernel[(triton.cdiv(num_rows, 16),)](
            q,
            k,
            q_weight,
            k_weight,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            q_out,
            k_out,
            num_rows,
            num_frames,
            height,
            width,
            num_heads,
            eps=eps,
            scale=scale,
            ROWS=16,
            T_PAIRS=t_pairs,
            H_PAIRS=h_pairs,
            W_PAIRS=32 - t_pairs - h_pairs,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, k_out


def can_use_ltx25_decoder_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    dim_t: int,
    dim_h: int,
) -> bool:
    if not (
        q.is_cuda
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and k.device == q.device
        and q.shape == k.shape
        and q.dim() == 6
        and q.shape[-1] == 64
        and q.is_contiguous()
        and k.is_contiguous()
        and q.numel() > 0
        and q.numel() < 2**31
    ):
        return False
    if not (
        q_weight.is_cuda
        and k_weight.is_cuda
        and q_weight.dtype is torch.bfloat16
        and k_weight.dtype is torch.bfloat16
        and q_weight.shape == (64,)
        and k_weight.shape == (64,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and q_weight.device == q.device
        and k_weight.device == q.device
    ):
        return False
    w_pairs = 32 - dim_t // 2 - dim_h // 2
    if dim_t <= 0 or dim_h <= 0 or w_pairs <= 0:
        return False
    num_frames, height, width = q.shape[1], q.shape[2], q.shape[3]
    expected = (
        ((cos_t, sin_t), (num_frames, dim_t // 2)),
        ((cos_h, sin_h), (height, dim_h // 2)),
        ((cos_w, sin_w), (width, w_pairs)),
    )
    return all(
        t.is_cuda
        and t.dtype is torch.float32
        and tuple(t.shape) == shape
        and t.is_contiguous()
        and t.device == q.device
        for pair, shape in expected
        for t in pair
    )
