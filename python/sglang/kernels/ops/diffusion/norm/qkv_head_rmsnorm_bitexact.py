# SPDX-License-Identifier: Apache-2.0
"""Split a fused [N, H, 3, 128] QKV and apply ATen FP32 ``F.rms_norm`` to q, k.

Replaces, for each of q and k, ``F.rms_norm(x.float(), (128,), w.float())
.to(bf16)`` on the strided view, plus ``v.contiguous()``, with one kernel that
writes contiguous q, k, v, bit for bit.

ATen's vectorized layer-norm kernel gives a row of 128 to a 32x4 block; only
warp 0 holds data. Lane t adds the squares of elements 4t..4t+3 in order,
lanes fold with shfl_down offsets 16..1, rstd = rsqrtf(sum / 128 + eps) and
the output is ``w * (rstd * x)``. Squares of BF16 values are exact in FP32.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import cuda_rsqrtf, mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_HEAD_DIM = 128


@triton.jit
def _fold_halves(values, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # shfl_down: element i adds element i + WIDTH.
    lo, hi = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, WIDTH)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _head_rmsnorm(x, weight, ROWS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (ROWS, 32, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    acc = x0 * x0
    acc = acc + x1 * x1
    acc = acc + x2 * x2
    acc = acc + x3 * x3
    acc = _fold_halves(acc, ROWS, 16)
    acc = _fold_halves(acc, ROWS, 8)
    acc = _fold_halves(acc, ROWS, 4)
    acc = _fold_halves(acc, ROWS, 2)
    acc = _fold_halves(acc, ROWS, 1)
    rstd = cuda_rsqrtf(mul_rn_f32(tl.reshape(acc, (ROWS,)), 1.0 / 128) + 1e-6)
    out = mul_rn_f32(weight[None, :], mul_rn_f32(rstd[:, None], x))
    return out.to(tl.bfloat16)


@triton.jit
def _qkv_head_rmsnorm_kernel(
    QKV, QWeight, KWeight, Q, K, V, num_rows, ROWS: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = rows[:, None] < num_rows
    cols = tl.arange(0, 128)
    src = QKV + rows[:, None] * 384 + cols[None, :]
    dst = rows[:, None] * 128 + cols[None, :]
    q = tl.load(src, valid, 0).to(tl.float32)
    k = tl.load(src + 128, valid, 0).to(tl.float32)
    v = tl.load(src + 256, valid, 0)
    q_weight = tl.load(QWeight + cols).to(tl.float32)
    k_weight = tl.load(KWeight + cols).to(tl.float32)
    tl.store(Q + dst, _head_rmsnorm(q, q_weight, ROWS), valid)
    tl.store(K + dst, _head_rmsnorm(k, k_weight, ROWS), valid)
    tl.store(V + dst, v, valid)


def can_use_qkv_head_rmsnorm(qkv, q_weight, k_weight) -> bool:
    return (
        qkv.is_cuda
        and torch.version.hip is None
        and qkv.dtype == torch.bfloat16
        and qkv.ndim == 4
        and qkv.shape[2:] == (3, _HEAD_DIM)
        and 0 < qkv.numel() < 2**31
        and qkv.is_contiguous()
        and all(
            w is not None
            and w.device == qkv.device
            and w.dtype == torch.bfloat16
            and w.shape == (_HEAD_DIM,)
            and w.is_contiguous()
            for w in (q_weight, k_weight)
        )
    )


@replay_launches
def qkv_head_rmsnorm_bitexact(
    qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normed q, normed k and v, each a contiguous [N, H, 128]."""
    if not can_use_qkv_head_rmsnorm(qkv, q_weight, k_weight):
        raise ValueError("Unsupported QKV head RMSNorm inputs")
    rows = qkv.shape[0] * qkv.shape[1]
    with torch.cuda.device(qkv.device):
        q = qkv.new_empty((*qkv.shape[:2], _HEAD_DIM))
        k, v = torch.empty_like(q), torch.empty_like(q)
        _qkv_head_rmsnorm_kernel[(triton.cdiv(rows, 32),)](
            qkv,
            q_weight,
            k_weight,
            q,
            k,
            v,
            rows,
            ROWS=32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q, k, v
