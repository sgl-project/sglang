# SPDX-License-Identifier: Apache-2.0
"""Fused ATen-FP32 q/k RMSNorm + half-dim rotate for the MiniMax-H3 DWD refiner.

The Sol-H3 decoder layers of ``minimax_h3_dwd.py`` run, on the packed
``[rows, 32, 3, 64]`` QKV projection of every layer,

    q = F.rms_norm(qkv[:, :, 0].float(), (64,), eps).to(bf16)   # strided cast,
    k = F.rms_norm(qkv[:, :, 1].float(), (64,), eps).to(bf16)   # layer-norm, cast
    _rotate_(q[:N].view(...), rope)                             # 8 kernels each
    _rotate_(k[:N].view(...), rope)

with nine kernels for q (and nine for k) per layer: ``cast`` + ATen's
``vectorized_layer_norm_kernel`` + ``cast`` + four casts of the fp32 rope
table + four in-place rotate kernels.  This replaces all of them with one
kernel that writes the contiguous normalized-and-rotated q and k bit for bit.

The ATen fp32 RMSNorm gives a 64-wide row to sixteen lanes of four
consecutive elements (``vec_size = 4`` for ``float``): lane t adds the squares
of elements ``4t..4t+3`` in order and the lanes fold with ``shfl_down``
offsets 16..1 (16..31 hold zeros and add nothing).  Output is
``x * rstd`` in fp32, rounded once to bf16 by the eager ``.to(bf16)``; the
rotate then reproduces every eager bf16 rounding boundary:

    out[i]       = round(round(y1 * cos) - round(y2 * sin))
    out[i + 24]  = round(round(y2 * cos) + round(y1 * sin))

with ``y = round_bf16(x * rstd)`` and columns 48..63 copied through.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32, round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op

_HEAD_DIM = 64
_HEADS = 32
_ROPE_HALF = 24  # ROPE_DIM (48) // 2
_K_HEAD_DIM = tl.constexpr(_HEAD_DIM)
_K_ROPE_HALF = tl.constexpr(_ROPE_HALF)


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # shfl_down: element i adds element i + WIDTH.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _row_rstd(x, ROWS: tl.constexpr, EPS: tl.constexpr):
    # x: (ROWS, 64) fp32.  ATen vectorized_layer_norm: 16 lanes of 4 consecutive
    # elements add their squares in order, then fold with offsets 8..1.
    even, odd = tl.split(tl.reshape(x, (ROWS, 16, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    acc = x0 * x0
    acc = acc + x1 * x1
    acc = acc + x2 * x2
    acc = acc + x3 * x3
    acc = _fold_halves(acc, ROWS, 8)
    acc = _fold_halves(acc, ROWS, 4)
    acc = _fold_halves(acc, ROWS, 2)
    acc = _fold_halves(acc, ROWS, 1)
    return cuda_rsqrtf(mul_rn_f32(tl.reshape(acc, (ROWS,)), 1.0 / 64) + EPS)


@triton.jit
def _dwd_qk_rmsnorm_rotate_kernel(
    QKV,
    Cos,
    Sin,
    Q,
    K,
    num_rows,
    token_rows,
    rope_rows,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    j = pid * ROWS + tl.arange(0, ROWS)  # row-head index, in [0, R * HEADS)
    valid = j < num_rows
    cols = tl.arange(0, _K_HEAD_DIM)
    in_base = j[:, None] * (3 * _K_HEAD_DIM) + cols[None, :]
    out_base = j[:, None] * _K_HEAD_DIM + cols[None, :]

    xq = tl.load(QKV + in_base, mask=valid[:, None], other=0.0).to(tl.float32)
    rq = _row_rstd(xq, ROWS, EPS)
    xk = tl.load(QKV + in_base + _K_HEAD_DIM, mask=valid[:, None], other=0.0).to(
        tl.float32
    )
    rk = _row_rstd(xk, ROWS, EPS)

    row = j // HEADS
    # token_rows arrives in row-head units (token rows * HEADS)
    is_tok = valid & (j < token_rows)
    rope_row = row % rope_rows
    c = tl.arange(0, 32)
    cmask = c < _K_ROPE_HALF
    cosv = tl.load(
        Cos + rope_row[:, None] * _K_ROPE_HALF + c[None, :],
        mask=is_tok[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    sinv = tl.load(
        Sin + rope_row[:, None] * _K_ROPE_HALF + c[None, :],
        mask=is_tok[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    t = tl.arange(0, 16)

    in_row = j[:, None] * (3 * _K_HEAD_DIM)
    out_row = j[:, None] * _K_HEAD_DIM
    m_half = valid[:, None] & cmask[None, :]
    for slot in tl.static_range(2):
        rstd = rq if slot == 0 else rk
        OUT = Q if slot == 0 else K
        slot_off = slot * _K_HEAD_DIM
        x1 = tl.load(QKV + in_row + c[None, :] + slot_off, mask=m_half, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(
            QKV + in_row + (_K_ROPE_HALF + c)[None, :] + slot_off,
            mask=m_half,
            other=0.0,
        ).to(tl.float32)
        y1 = round_bf16_to_fp32(mul_rn_f32(rstd[:, None], x1))
        y2 = round_bf16_to_fp32(mul_rn_f32(rstd[:, None], x2))
        p1 = round_bf16_to_fp32(mul_rn_f32(y1, cosv))
        p2 = round_bf16_to_fp32(mul_rn_f32(y2, sinv))
        q1 = round_bf16_to_fp32(mul_rn_f32(y2, cosv))
        q2 = round_bf16_to_fp32(mul_rn_f32(y1, sinv))
        o1 = tl.where(is_tok[:, None], p1 - p2, y1)
        o2 = tl.where(is_tok[:, None], q1 + q2, y2)
        ob = out_row + c[None, :]
        tl.store(OUT + ob, o1, mask=m_half)
        tl.store(OUT + ob + _K_ROPE_HALF, o2, mask=m_half)
        # columns 48..63 are copied through unchanged (normalized only)
        xt = tl.load(
            QKV + in_row + (2 * _K_ROPE_HALF + t)[None, :] + slot_off,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        yt = mul_rn_f32(rstd[:, None], xt)
        tl.store(
            OUT + out_row + (2 * _K_ROPE_HALF + t)[None, :], yt, mask=valid[:, None]
        )


def can_use_dwd_qk_rmsnorm_rotate(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    token_rows: int,
    rope_rows: int,
) -> bool:
    return (
        qkv.is_cuda
        and torch.version.hip is None
        and qkv.dtype is torch.bfloat16
        and qkv.ndim == 4
        and qkv.shape[1] == _HEADS
        and qkv.shape[2] == 3
        and qkv.shape[3] == _HEAD_DIM
        and qkv.is_contiguous()
        and 0 < qkv.numel() < 2**31
        and 0 <= token_rows <= rope_rows <= qkv.shape[0]
        and cos.dtype is torch.bfloat16
        and sin.dtype is torch.bfloat16
        and cos.device == qkv.device
        and sin.device == qkv.device
        and cos.shape == (rope_rows, _ROPE_HALF)
        and sin.shape == (rope_rows, _ROPE_HALF)
        and cos.is_contiguous()
        and sin.is_contiguous()
    )


def _fake_dwd_qk_rmsnorm_rotate(qkv, cos, sin, token_rows, rope_rows, eps):
    out = qkv.new_empty((qkv.shape[0], qkv.shape[1], qkv.shape[3]))
    return out, torch.empty_like(out)


@register_custom_op(
    op_name="triton_dwd_qk_rmsnorm_rotate_bitexact",
    mutates_args=[],
    fake_impl=_fake_dwd_qk_rmsnorm_rotate,
)
@replay_launches
def dwd_qk_rmsnorm_rotate_bitexact(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    token_rows: int,
    rope_rows: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous bf16 (q, k) of the ``[rows, 32, 3, 64]`` QKV block.

    The first ``token_rows`` rows are RMSNormed, rounded to bf16, then have
    the leading 48 head dims rotated in place with the same half-dim rotation
    as ``_rotate_``; the remaining rows are RMSNormed only.  Bit-exact vs the
    eager chain.
    """
    if not can_use_dwd_qk_rmsnorm_rotate(qkv, cos, sin, token_rows, rope_rows):
        raise ValueError("Unsupported DWD q/k RMSNorm+rotate inputs")
    rows = qkv.shape[0]
    num_rows = rows * qkv.shape[1]
    q = qkv.new_empty((rows, qkv.shape[1], qkv.shape[3]))
    k = torch.empty_like(q)
    with torch.cuda.device(qkv.device):
        _dwd_qk_rmsnorm_rotate_kernel[(triton.cdiv(num_rows, 8),)](
            qkv,
            cos,
            sin,
            q,
            k,
            num_rows,
            token_rows * qkv.shape[1],
            rope_rows,
            HEADS=qkv.shape[1],
            ROWS=8,
            EPS=eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q, k
